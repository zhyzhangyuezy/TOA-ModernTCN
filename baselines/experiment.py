"""V1.2 CPU experiment. Only explicit 'run' performs the four-fold experiment."""
import direct as d
from direct import (ROOT, C, N, GRID, MODELS, NETS, FIXED, FOLDS, checked, require, sha,
                    arrays, classic, network, estimate, Trajectory)
import argparse, json, csv, os, sys, time, tarfile, pickle, hashlib, platform
import shutil, traceback, math, multiprocessing, statistics, itertools
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from importlib.metadata import version
import numpy as np
import torch

PIN="acec752cc92412dd85fd5801deeb56b260531483b6186eaa9e1f9e8b9fad91b7"
OUT=ROOT/"runs/formal"
SEEDS=C["outer_seeds"]
SCREEN=C["inner"]["screen_seeds"]
LIMIT=N["max_epochs"]
PATIENCE=N["patience"]
ACTIONS=("screen","review","final")


def raw_json(path):
    return json.loads(path.read_bytes())


def atomic(path,write):
    tmp=path.with_suffix(path.suffix+".tmp")
    with tmp.open("wb") as stream:
        write(stream)
    tmp.replace(path)


def meta(path,data):
    atomic(path,lambda f:f.write(json.dumps(data,allow_nan=False,indent=2).encode()))


def weights(path,obj):
    atomic(path,lambda f:torch.save(obj,f))


def preflight():
    require(sha(ROOT/"inputs.json")==PIN,"input registry changed")
    checked("protocol.json")
    require(len(GRID)==10 and sum(map(len,GRID.values()))==132,"grid")
    task=C["baseline_task"]
    require(task["fit_label"]=="capacity" and task["inference_inputs"]==["X"] and
            not any(task[k] for k in ("capacity_residual_path","previous_capacity_as_feature","learn_delta","external_addition")),"task")
    for m,opts in GRID.items():
        require(list(opts)==list(range(1,25 if m=="GPR" else 13)),m)
        require(len({json.dumps(p,sort_keys=True) for p in opts.values()})==len(opts),m)
    observed={}
    for b,f in FOLDS.items():
        ref=arrays(b,None,"refit")
        require(len(ref["X"])==f["refit_n"],"refit size")
        for v in f["dev"]:
            a=arrays(b,v,"fit")
            h=arrays(b,v,"val")
            tr,val=set(a["target_id"]),set(h["target_id"])
            require(not tr&val and tr|val==set(ref["target_id"]),"inner keys")
            require(observed.setdefault(v,val)==val,"unequal validation sets")
    require(sum(map(len,observed.values()))==3639,"key count")
    arrays.cache_clear()
    print("PASS 132 candidates, 12 inner folds, 4 refit sets, no test access",flush=True)


def better(x,best):
    return x<best-N["min_delta_Ah"]


def common_stop(trajectories,seeds,maxepochs,patience):
    """Replay cached validation prefixes and extend only when all traces require it."""
    best=math.inf
    winner=0
    means=[]
    require(len(trajectories)==3*len(seeds),"incomplete group")
    for epoch in range(1,maxepochs+1):
        for tr in trajectories:
            if len(tr.history)<epoch:
                require(len(tr.history)==epoch-1,"epoch gap")
                tr.epoch()
        scores=np.array([t.history[epoch-1]["rmse"] for t in trajectories]).reshape(3,len(seeds))
        require(np.isfinite(scores).all(),"invalid score")
        value=float(scores.mean(axis=1).mean())
        means.append(value)
        if better(value,best):
            best,winner=value,epoch
        if epoch-winner>=patience:
            break
    return best,winner,means


def rank(r):
    return r["score"],r["epoch"],r["id"]


def key(m,b,i,stage,seed):
    return f"{stage}_{MODELS.index(m):02d}_{b}_{i:02d}_{seed}"


def inner_net(m,b,i,stage,folder):
    seeds=SCREEN if stage=="screen" else SEEDS
    old={}
    if stage=="review":
        base=folder/key(m,b,i,"screen",-1)
        info=raw_json(base.with_suffix(".json"))
        require(sha(base.with_suffix(".pt"))==info["artifact"],"invalid screen state")
        old=torch.load(base.with_suffix(".pt"),map_location="cpu",weights_only=True)
        require(set(old)=={(v,s) for v in FOLDS[b]["dev"] for s in SCREEN},"missing states")
    tasks={(v,s):Trajectory(m,GRID[m][i],s,arrays(b,v,"fit"),arrays(b,v,"val"),old.get((v,s)))
           for v in FOLDS[b]["dev"] for s in seeds}
    best,epoch,curve=common_stop(list(tasks.values()),seeds,LIMIT,PATIENCE)
    traces={f"{v}_{s}":task.history[:len(curve)] for (v,s),task in tasks.items()}
    result=dict(score=best,epoch=epoch,stop=len(curve),trajectory=curve,traces=traces)
    if stage=="screen":
        path=(folder/key(m,b,i,stage,-1)).with_suffix(".pt")
        weights(path,{k:t.state() for k,t in tasks.items()})
        result["artifact"]=sha(path)
    return result


def inner_classic(m,b,i,stage,folder):
    prior=[]
    if stage=="review":
        prior=raw_json((folder/key(m,b,i,"screen",-1)).with_suffix(".json"))["traces"]
    seeds=[-1] if m in FIXED else (SCREEN if stage=="screen" else C["inner"]["extra_seeds"])
    traces=list(prior)
    for v in FOLDS[b]["dev"]:
        a=arrays(b,v,"fit")
        h=arrays(b,v,"val")
        for seed in seeds:
            obj,mu,sd,detail=classic(m,GRID[m][i],seed,a)
            q=estimate(obj,m,h["X"],mu,sd)
            error=float(np.sqrt(np.mean((q-h["capacity"])**2)))
            traces.append(dict(val=v,seed=seed,rmse=error,detail=detail))
    expected=1 if m in FIXED else (2 if stage=="screen" else 5)
    require(len(traces)==expected*3 and len({(r["val"],r["seed"]) for r in traces})==len(traces),"incomplete classic")
    score=float(np.mean([np.mean([r["rmse"] for r in traces if r["val"]==v]) for v in FOLDS[b]["dev"]]))
    return dict(score=score,epoch=0,stop=0,traces=traces)


def load_fit(path,m,p):
    if m in NETS:
        obj=network(m,p)
        obj.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
        return obj.eval()
    # Only load the locally produced, hash-checked classical model in this private run.
    with path.open("rb") as f:
        return pickle.load(f)


def final_fit(m,b,i,seed,epoch,path):
    a=arrays(b,None,"refit")
    p=GRID[m][i]
    if m in NETS:
        require(1<=epoch<=LIMIT,"invalid epoch")
        tr=Trajectory(m,p,seed,a)
        for _ in range(epoch):
            tr.epoch()
        obj,mu,sd=tr.net,tr.mu,tr.sd
        detail=dict(curve=tr.history,parameters=sum(x.numel() for x in obj.parameters()))
        weights(path,obj.state_dict())
    else:
        obj,mu,sd,detail=classic(m,p,seed,a)
        atomic(path,lambda stream:pickle.dump(obj,stream,protocol=5))
    probe=a["X"][:8]
    gold=estimate(obj,m,probe,mu,sd)
    check=estimate(load_fit(path,m,p),m,probe,mu,sd)
    np.testing.assert_allclose(check,gold,atol=1e-12,rtol=0)
    return dict(epoch=epoch,detail=detail,mu=mu,sd=sd,artifact=sha(path))


def job(task):
    folder,sig,m,b,i,stage,seed,epoch=task
    base=folder/key(m,b,i,stage,seed)
    path=base.with_suffix(".json")
    identity=dict(signature=sig,model=m,cell=b,id=i,stage=stage,seed=seed,params=GRID[m][i],refit_epoch=epoch)
    if path.exists():
        r=raw_json(path)
        require(all(r[k]==v for k,v in identity.items()),path)
        if "artifact" in r:
            require(sha(base.with_suffix(".pt"))==r["artifact"],base)
    else:
        started=time.monotonic()
        if stage=="final":
            stats=final_fit(m,b,i,seed,epoch,base.with_suffix(".pt"))
        else:
            stats=(inner_net if m in NETS else inner_classic)(m,b,i,stage,folder)
        r=dict(**identity,**stats,seconds=time.monotonic()-started)
        meta(path,r)
    return {k:v for k,v in r.items() if k not in ("traces","detail","trajectory")}


def worker_init():
    d.setup()


def group(tasks,pool,workers,cap):
    """Limit simultaneous exact GP fits independently from lighter jobs."""
    from concurrent.futures import wait,FIRST_COMPLETED
    gp=[t for t in tasks if t[2]=="GPR"]
    others=[t for t in tasks if t[2]!="GPR"]
    pending={}
    done=[]
    while gp or others or pending:
        while len(pending)<workers and (others or (gp and sum(pending.values())<cap)):
            t=gp.pop() if gp and sum(pending.values())<cap else others.pop()
            pending[pool.submit(job,t)]=int(t[2]=="GPR")
        for future in wait(pending,return_when=FIRST_COMPLETED).done:
            pending.pop(future)
            done.append(future.result())
            if len(done)%10==0 or len(done)==len(tasks):
                print(time.strftime("%F %T") if os.name!="nt" else time.ctime(),tasks[0][5],len(done),"/",len(tasks),flush=True)
    return done


def plan_stage(out,sig,stage,selected=None):
    tasks=[]
    for b in FOLDS:
        for m in MODELS:
            if stage=="review" and m in FIXED:
                continue
            if stage=="final":
                win=selected[(m,b)][0]
                for s in ([-1] if m in FIXED else SEEDS):
                    tasks.append((out,sig,m,b,win["id"],stage,s,win["epoch"]))
            else:
                ids=GRID[m] if stage=="screen" else [x["id"] for x in selected[(m,b)][:3]]
                tasks.extend((out,sig,m,b,i,stage,-1,0) for i in ids)
    return tasks


def ranked(results,models):
    data={}
    for m in models:
        for b in FOLDS:
            rows=sorted([r for r in results if r["model"]==m and r["cell"]==b],key=rank)
            require(rows and len({r["id"] for r in rows})==len(rows),"ranking")
            data[(m,b)]=rows
    return data

def freeze(path,data):
    if path.exists():
        require(raw_json(path)==data,"lock changed: "+str(path))
    else:
        meta(path,data)


def train_all(out,sig,workers,cap):
    folder=out/"jobs"
    folder.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context("spawn"),
                             initializer=worker_init) as pool:
        screen=group(plan_stage(folder,sig,"screen"),pool,workers,cap)
        first=ranked(screen,MODELS)
        review=group(plan_stage(folder,sig,"review",first),pool,workers,cap)
        second=ranked(review,[m for m in MODELS if m not in FIXED])
        chosen={k:second.get(k,r) for k,r in first.items()}
        require(len(chosen)==40 and len(screen)==528 and len(review)==96,"selection count")
        winners=[r[0] for r in chosen.values()]
        require(sum(r["epoch"]>0 for r in winners)==28,"epochs count")
        freeze(out/"selected.json",winners)
        tasks=plan_stage(folder,sig,"final",chosen)
        final=group(tasks,pool,workers,cap)
    require(len(final)==168,"refit count")
    freeze(out/"fits.lock.json",dict(signature=sig,selected=sha(out/"selected.json"),
           models=sorted(final,key=lambda r:(r["model"],r["cell"],r["seed"]))))


def infer(out,sig):
    lock=raw_json(out/"fits.lock.json")
    require(lock["signature"]==sig and lock["selected"]==sha(out/"selected.json"),"lock")
    expected={(m,b,s) for m in MODELS for b in FOLDS for s in ([-1] if m in FIXED else SEEDS)}
    require(len(lock["models"])==len(expected)==168 and
            {(r["model"],r["cell"],r["seed"]) for r in lock["models"]}==expected,"missing fit")
    paths=[]
    for r in lock["models"]:
        path=(out/"jobs"/key(r["model"],r["cell"],r["id"],"final",r["seed"])).with_suffix(".pt")
        require(sha(path)==r["artifact"] and r["signature"]==sig,path)
        paths.append(path)
    dst=out/"locked_predictions.csv"
    stamp=out/"predictions.lock.json"
    if not stamp.exists():
        arrays.cache_clear()
        tmp=dst.with_suffix(".part")
        with tmp.open("w",newline="",encoding="utf8") as fp:
            writer=csv.writer(fp)
            writer.writerow(["model","cell","target_id","seed","prediction"])
            count=0
            for r,path in zip(lock["models"],paths):
                a=arrays(r["cell"],None,"test")
                obj=load_fit(path,r["model"],r["params"])
                q=estimate(obj,r["model"],a["X"],r["mu"],r["sd"])
                np.testing.assert_array_equal(q,estimate(obj,r["model"],a["X"],r["mu"],r["sd"]))
                for idx,val in zip(a["target_id"],q):
                    writer.writerow([r["model"],r["cell"],idx,r["seed"],float(val)])
                    count+=1
        require(count==152838,"row count")
        tmp.replace(dst)
        freeze(stamp,dict(sig=sig,weights=sha(out/"fits.lock.json"),predictions=sha(dst)))
    require(raw_json(stamp)==dict(sig=sig,weights=sha(out/"fits.lock.json"),predictions=sha(dst)),"predictions changed")


def runtime():
    env={k:version(k) for k in ("numpy","pandas","scipy","scikit-learn","torch","xgboost")}
    env.update(python=sys.version,os=platform.platform(),input_registry=PIN,
               scripts={n:sha(ROOT/n) for n in ("experiment.py","direct.py","report.py")})
    return env


def pack(out,sig):
    files=[f for f in out.iterdir() if f.suffix in (".csv",".json") and f.name!="final_info.json"]
    files.extend(f for f in (out/"jobs").iterdir() if f.suffix==".json" or
                 (f.name.startswith("final_") and f.suffix==".pt"))
    sums={f.relative_to(out).as_posix():sha(f) for f in sorted(files)}
    meta(out/"final_info.json",dict(status="PASS",signature=sig,files=sums,expected=C["expected"]))
    dst=out.parent/"compare_results.tar.gz"
    tmp=dst.with_suffix(".part")
    with tarfile.open(tmp,"w:gz",compresslevel=3) as tf:
        for f in files+[out/"final_info.json"]:
            tf.add(f,arcname="formal/"+f.relative_to(out).as_posix(),recursive=False)
    tmp.replace(dst)
    print("PASS",dst,sha(dst),flush=True)


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("action",nargs="?",default="check",choices=["check","run"])
    cli.add_argument("--workers",type=int,default=4)
    cli.add_argument("--gpr-workers",type=int,default=4)
    args=cli.parse_args()
    require(min(args.workers,args.gpr_workers)>0,"workers")
    d.setup()
    env=runtime()
    print(env,"free GiB",round(shutil.disk_usage(ROOT).free/2**30,2),flush=True)
    preflight()
    if args.action=="check":
        return
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/".lock").open("a+") as guard:
        if sys.platform.startswith("linux"):
            import fcntl
            fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        sig=hashlib.sha256(json.dumps(env,sort_keys=True).encode()).hexdigest()
        freeze(OUT/"environment.json",env)
        freeze(OUT/"protocol.json",C)
        freeze(OUT/"grid.json",json.loads(json.dumps(GRID)))
        start=time.time()
        print("Started",time.ctime(),args,flush=True)
        try:
            train_all(OUT,sig,args.workers,args.gpr_workers)
            infer(OUT,sig)
            import report
            report.run(OUT)
            meta(OUT/"timing.json",dict(start=start,elapsed=time.time()-start,workers=args.workers,
                 gpr_workers=min(args.workers,args.gpr_workers)))
            pack(OUT,sig)
        except BaseException:
            with (OUT/"failure.log").open("a",encoding="utf8") as log:
                traceback.print_exc(file=log)
            raise


if __name__=="__main__":
    main()

