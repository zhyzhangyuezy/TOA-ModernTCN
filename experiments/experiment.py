"""Paired CPU search. Only the parent writes to SQLite."""
import os
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
os.environ["CUDA_VISIBLE_DEVICES"]=""
import argparse, csv, hashlib, json, multiprocessing, platform, shutil, sqlite3
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from contextlib import closing, nullcontext
from datetime import datetime
from pathlib import Path
from statistics import mean,stdev
from tempfile import TemporaryDirectory
import numpy as np
import torch
from inputs import ROOT,LOCK,VERSION,CELLS,load,validate,read,save,table,sha,require
from search import Population,METHODS,N,UPDATES,TRAIN_SEEDS,SEARCH_SEEDS,SCREEN,EXTRA,TOP,Config,encode
from trainer import init_cpu,fit,score,scale
from settings import TRAIN, SMOKE_EPOCHS
from locking import exclusive


def hash_obj(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,allow_nan=False).encode()).hexdigest()


def hash_job(job):
    return hash_obj([*job[:3],job[3].values()])


def say(root,message):
    line = datetime.now().isoformat(timespec="seconds")+" "+message
    print(line,flush=True)
    with (root/"notes.txt").open("a",encoding="utf-8") as stream:
        stream.write(line+"\n")


def disk(root,minimum):
    free = shutil.disk_usage(root).free
    require(free >= minimum*1024**2, f"Low disk space ({free//1024**2} MiB). Free space and resume.")
    if hasattr(os,"statvfs"):
        fs = os.statvfs(root)
        require(not fs.f_files or fs.f_favail>128,"Too few free inodes")
    return free//1024**2


def verify_fit(job,epochs,result,zbytes):
    o,v,i,c = job
    a,b = load(o,v,"fit"),load(o,v,"val")
    mu,sd = scale(a)
    require((result["mu"],result["sd"])==(mu,sd),"Wrong target scaling")
    trace = np.asarray(result["curve"],dtype=float)
    require(trace.shape==(epochs,3) and np.isfinite(trace).all() and (trace>=0).all(),"Incomplete trace")
    floor = TRAIN["eta_min"]
    expected = floor+(c.lr-floor)*(1+np.cos(np.pi*np.arange(epochs)/TRAIN["T_max"]))/2
    require(np.allclose(trace[:,0],expected,rtol=1e-10,atol=1e-15),"Scheduler mismatch")
    rmse = score(b,np.frombuffer(zbytes,dtype="<f4"),mu,sd)
    require(abs(rmse-trace[-1,2])<1e-12,"Last-epoch Ah score mismatch")
    require(0<=result["fit_s"]<float("inf"),"Invalid duration")
    return dict(rmse=rmse,fit_s=result["fit_s"],target_mean=mu,target_sd=sd,
                epochs=epochs,updates=epochs*((len(a["X"])-1)//TRAIN["batch"]+1),
                last_batch=(len(a["X"])-1)%TRAIN["batch"]+1,
                last_train_mse=float(trace[-1,1]),val_change_last5_Ah=float(trace[-1,2]-trace[max(0,epochs-6),2]))


def seal(signature,key,txt,z):
    return hashlib.sha256((signature+key+txt).encode()+z).hexdigest()


def collect(root,jobs,pool,epochs,signature,counter):
    db, executor = pool
    results, pending = {}, {}
    queue = iter(jobs)
    exhausted = False
    while pending or not exhausted:
        while len(pending)<2*counter["workers"] and not exhausted:
            job = next(queue,None)
            if job is None:
                exhausted = True
                break
            key = hash_job(job)
            row = db.execute("SELECT info,z,digest FROM fits WHERE id=?",(key,)).fetchone()
            if row is not None:
                txt,z,digest = row
                require(seal(signature,key,txt,z)==digest,"Corrupt or stale record "+key)
                results[job] = verify_fit(job,epochs,json.loads(txt),z)
                counter["reused"] += 1
            else:
                require(executor is not None,"Missing cached fit "+key)
                pending[executor.submit(fit,job,epochs)] = job
        if not pending:
            continue
        done,_ = wait(pending,return_when=FIRST_COMPLETED)
        for future in done:
            job = pending.pop(future)
            key = hash_job(job)
            try:
                info,z = future.result()
                results[job] = verify_fit(job,epochs,info,z)
                txt = json.dumps(info,allow_nan=False,separators=(",",":"))
                with db:
                    db.execute("INSERT INTO fits VALUES (?,?,?,?)",(key,txt,z,seal(signature,key,txt,z)))
            except Exception as exc:
                raise RuntimeError(f"Fit failed {key} {job!r}") from exc
            counter["trained"] += 1
            if counter["trained"]%50==0:
                say(root,f"{counter} free_MiB={disk(root,256)}")
    return results



def diagnostics(pop,entry,scores):
    outer,seed,method = entry
    key = dict(outer=outer,search_seed=seed,method=method,round=pop.round)
    old = float(pop.scores.min())
    best_i = int(np.argmin(scores))
    first = pop.round==0
    gained = not first and scores[best_i]<old
    actions = [a for _,a,_ in pop.batch]
    rows = []
    for action,attempts in sorted(pop.attempts.items()):
        ids = [i for i,a in enumerate(actions) if a==action]
        improved = sum(scores[i]<pop.scores[i] for i in ids) if not first else 0
        win = gained and best_i in ids
        rows.append(dict(**key,action=action,attempts=attempts,accepted=len(ids),
                         unique_rate=len(ids)/attempts,personal_improvements=int(improved),
                         global_improvements=int(win),global_gain_Ah=old-scores[best_i] if win else 0.,
                         beats_previous_global=sum(scores[i]<old for i in ids) if not first else 0))
    require(sum(r["accepted"] for r in rows)==N,"Inconsistent action counts")
    pos = np.stack([encode(c) for c,_,_ in pop.batch])
    a,b = np.triu_indices(N,k=1)
    return rows,dict(**key,distinct_structures=len({(c.k1,c.k2,c.channels) for c,_,_ in pop.batch}),
                     mean_distance=float(np.linalg.norm(pos[a]-pos[b],axis=1).mean()),
                     best_before=None if first else old,best_after=min(old,min(scores)),
                     idle_before=pop.idle,restart_attempts=pop.attempts["restart"],
                     retries=sum(r for _,_,r in pop.batch))


def compete(root, pool, smoke, signature, counter,stage=None):
    stage = root if stage is None else stage
    mechanisms,diversity = [],[]
    outer_cells = list(CELLS)[:1] if smoke else list(CELLS)
    training = SCREEN
    seeds = SEARCH_SEEDS[:1] if smoke else SEARCH_SEEDS
    updates = 1 if smoke else UPDATES
    epochs = SMOKE_EPOCHS if smoke else TRAIN["epochs"]
    groups = {(o,s,m):Population(o,s,m) for o in outer_cells for s in seeds for m in METHODS}
    history,details = [],[]
    cache = {}

    def evaluate(jobs,phase):
        fresh = [job for job in jobs if job not in cache]
        print(f"{phase} unique fits={len(fresh)}",flush=True)
        measured = collect(root,fresh,pool,epochs,signature,counter)
        for job in fresh:
            o,v,i,c = job
            details.append(dict(stage=phase,outer=o,val=v,seed=i,fit_id=hash_job(job),
                                **c.values(),**measured[job]))
        cache.update(measured)
    for step in range(updates+1):
        jobs = {}
        for (o,s,m),pop in groups.items():
            if step:
                pop.advance()
            for c,_,_ in pop.batch:
                for val in CELLS:
                    if val!=o:
                        for seed in training:
                            jobs[o,val,seed,c] = None
        evaluate(jobs,f"screen_{step}")
        for (outer,seed,method),pop in groups.items():
            scores = []
            for slot,(c,action,retries) in enumerate(pop.batch):
                per_cell = {}
                elapsed = 0.
                for val in CELLS:
                    if val==outer:
                        continue
                    rr = [cache[outer,val,i,c] for i in training]
                    per_cell[val] = mean(r["rmse"] for r in rr)
                    elapsed += sum(r["fit_s"] for r in rr)
                scores.append(mean(per_cell.values()))
                history.append(dict(outer=outer,search_seed=seed,method=method,round=step,
                    slot=slot,fe=step*N+slot+1,action=action,retries=retries,config_id=hash_obj(c.values()),
                    **c.values(),rmse=scores[-1],fit_seconds=elapsed,
                    **{v:per_cell.get(v) for v in CELLS}))
            rows,div = diagnostics(pop,(outer,seed,method),scores)
            mechanisms.extend(rows)
            diversity.append(div)
            pop.tell(scores)
            require(len(pop.seen)==(step+1)*N,"Repeated configuration")
        table(stage/"candidates.csv",history)
        table(stage/"fit_metrics.csv",details)
        save(stage/"progress.json",dict(completed_round=step,n_candidates=len(history),**counter))
    budget = (updates+1)*N
    selected = shortlist(history,groups,budget)
    table(stage/"shortlist.csv",selected)
    extra = {(r["outer"],v,i,config(r)):None for r in selected
             for v in CELLS if v!=r["outer"] for i in EXTRA}
    evaluate(extra,"review")
    table(stage/"fit_metrics.csv",details)
    save(stage/"progress.json",dict(completed_round=updates,stage="review",n_candidates=len(history),
                                  reviewed=len(selected),**counter))
    table(stage/"mechanisms.csv",mechanisms)
    table(stage/"diversity.csv",diversity)
    return report(stage,history,groups,budget,selected,cache)


def config(row):
    return Config(*(row[k] for k in ("k1","k2","channels","lr","dropout")))


def shortlist(history,groups,budget):
    selected = []
    require(len(history)==len(groups)*budget,"Wrong history length")
    for key in groups:
        rows = [r for r in history if (r["outer"],r["search_seed"],r["method"])==key]
        require(len(rows)==len({config(r) for r in rows})==budget,"Incomplete or duplicate screen")
        require(all(hash_obj(config(r).values())==r["config_id"] for r in rows),"Configuration mismatch")
        for rank,row in enumerate(sorted(rows,key=lambda r:(r["rmse"],r["fe"]))[:TOP],1):
            selected.append(dict(row,screen_rank=rank))
    return selected


def review(selected,cache):
    reviewed = []
    for r in selected:
        outer,c = r["outer"],config(r)
        result = dict(r,screen_rmse=r["rmse"],screen_fit_seconds=r["fit_seconds"])
        per_cell = []
        seconds = 0.
        for v in CELLS:
            if v==outer:
                continue
            fits = [cache[outer,v,i,c] for i in TRAIN_SEEDS]
            scores = [f["rmse"] for f in fits]
            require(mean(scores[:len(SCREEN)])==r[v],"Screen result changed")
            require(np.isfinite(scores).all(),"Invalid review")
            result["screen_"+v] = r[v]
            result[v] = mean(scores)
            per_cell.append(result[v])
            seconds += sum(f["fit_s"] for f in fits)
        result["screen_"+outer] = None
        require(len(per_cell)==3,"Missing validation cell")
        result.update(rmse=mean(per_cell),fit_seconds=seconds)
        reviewed.append(result)
    return reviewed


def report(root,history,groups,budget,selected,cache):
    winners,comparisons,curve = [],[],[]
    reviewed = review(selected,cache)
    require(len(reviewed)==TOP*len(groups),"Missing finalists")
    final = {}
    for key in groups:
        finalists = [r for r in reviewed if (r["outer"],r["search_seed"],r["method"])==key]
        require(len(finalists)==TOP,"Incomplete review")
        finalists.sort(key=lambda r:(r["rmse"],r["screen_rank"]))
        for i,row in enumerate(finalists,1):
            row["review_rank"] = i
        final[key] = finalists[0]
    table(root/"review.csv",reviewed)
    for o,s,m in groups:
        rows = [r for r in history if (r["outer"],r["search_seed"],r["method"])==(o,s,m)]
        require(len({r["config_id"] for r in rows})==len(rows)==budget,"Budget mismatch")
        best = final[o,s,m]
        winners.append(best)
        for fe in range(N,budget+1,N):
            curve.append(dict(outer=o,search_seed=s,method=m,fe=fe,
                              best_rmse=min(r["rmse"] for r in rows[:fe])))
        if m=="toa":
            other = [r for r in history if (r["outer"],r["search_seed"],r["method"])==(o,s,"random")]
            require([r["config_id"] for r in rows[:N]]==[r["config_id"] for r in other[:N]]
                    and [r["rmse"] for r in rows[:N]]==[r["rmse"] for r in other[:N]],"Unpaired initial data")
            random_best = final[o,s,"random"]["rmse"]
            comparisons.append(dict(outer=o,search_seed=s,toa=best["rmse"],random=random_best,
                improvement_pct=100*(random_best-best["rmse"])/random_best if random_best else None))
    fold_rows = []
    for o in sorted({r["outer"] for r in comparisons}):
        rr = [r for r in comparisons if r["outer"]==o]
        out = dict(outer=o,pairs=len(rr))
        for m in METHODS:
            vals = [r[m] for r in rr]
            out[m] = mean(vals)
            out[m+"_sd"] = stdev(vals) if len(vals)>1 else None
        out["toa_wins"] = sum(r["toa"]<r["random"] for r in rr)
        fold_rows.append(out)
    for key,rows in (("winners",winners),("paired",comparisons),("convergence",curve),("folds",fold_rows)):
        table(root/(key+".csv"),rows)
    return dict(pairs=len(comparisons),budget=budget,logical_scores=len(history),reviewed=len(reviewed),
                unique_fits=len(cache),screen_seeds=list(SCREEN),extra_seeds=list(EXTRA),
                **{m:mean(r[m] for r in fold_rows) for m in METHODS})



def rows(path):
    with path.open(encoding="utf8",newline="") as stream:
        return list(csv.DictReader(stream))


def handoff(stage,signature,smoke):
    winners = rows(stage/"winners.csv")
    chosen,summary = [],[]
    for o in (list(CELLS)[:1] if smoke else CELLS):
        for m in METHODS:
            pool = [r for r in winners if r["outer"]==o and r["method"]==m]
            require(len(pool)==(1 if smoke else 12),"Incomplete search repetitions")
            best = min(pool,key=lambda r:(float(r["rmse"]),int(r["search_seed"])))
            record = {k:best[k] for k in ("outer","method","search_seed","k1","k2","channels","lr","dropout","config_id")}
            chosen.append(dict(**record,R2_review_RMSE_Ah=best["rmse"],signature=signature))
            lr = [float(r["lr"]) for r in pool]
            summary.append(dict(outer=o,method=m,min_lr=min(lr),max_lr=max(lr),
                                at_lower=sum(v==1e-4 for v in lr),at_upper=sum(v==.01 for v in lr)))
    table(stage/"winner_lr.csv",summary)
    if not smoke:
        table(stage/"selected.csv",[r for r in chosen if r["method"]=="toa"])
        table(stage/"fold_parameters.csv",[dict(groups="A,B,C" if r["method"]=="toa" else "D",**r) for r in chosen])
        save(stage/"handoff.json",dict(version=VERSION,signature=signature,manifest=LOCK,
             training=TRAIN,selection="Minimum 5-seed review mean per fold, tie: smaller search seed",
             files={name:sha(stage/name) for name in ("selected.csv","fold_parameters.csv","winners.csv","paired.csv")}))


def protocol(smoke):
    files = ("settings.py","inputs.py","space.json","search.py","model.py","trainer.py","experiment.py","locking.py")
    return dict(version=VERSION,data=LOCK,smoke=smoke,training=TRAIN,epochs=SMOKE_EPOCHS if smoke else TRAIN["epochs"],
                population=N,updates=1 if smoke else UPDATES,repetitions=1 if smoke else len(SEARCH_SEEDS),
                train_seeds=list(TRAIN_SEEDS),screen=list(SCREEN),extra=list(EXTRA),
                code={f:sha(ROOT/f) for f in files},torch=str(torch.__version__),numpy=np.__version__,
                python=platform.python_version(),platform=platform.system(),cpu=platform.machine())


def run(args):
    smoke = args.mode=="smoke" or args.smoke
    verify = args.mode=="verify"
    root = args.out_dir.resolve()/("smoke" if smoke else "formal")
    meta = protocol(smoke)
    signature = hash_obj(meta)
    if not verify:
        root.mkdir(parents=True,exist_ok=True)
    with exclusive(root,readonly=verify):
        path = root/"protocol.json"
        dbfile = root/"fits.sqlite3"
        if path.exists():
            require(read(path)==meta,"Protocol, data, code or runtime changed. Use a separate --out_dir.")
        else:
            require(not verify and not any(p.name!="run.lock" for p in root.iterdir()),"Unexpected run files")
            save(path,meta)
        if not verify and (root/"final_info.json").exists():
            print("Already complete. Replaying full verification.")
            verify = True
        if verify:
            require(dbfile.is_file() and (root/"final_info.json").exists(),"Incomplete run")
        print("Checking or running paired search",root,signature,flush=True)
        print("Free MiB",disk(root,64 if verify else (256 if smoke else 1024)))
        counter = dict(trained=0,reused=0,workers=args.workers)
        pool = nullcontext(None) if verify else ProcessPoolExecutor(
            max_workers=args.workers,mp_context=multiprocessing.get_context("spawn"),initializer=init_cpu)
        with closing(sqlite3.connect(dbfile)) as db, pool as executor, TemporaryDirectory(dir=root) as name:
            if not verify:
                db.execute("PRAGMA synchronous=FULL")
                db.execute("CREATE TABLE IF NOT EXISTS fits(id TEXT PRIMARY KEY,info TEXT,z BLOB,digest TEXT)")
                say(root,f"Start {signature} workers={args.workers} smoke={smoke}")
            else:
                db.execute("PRAGMA query_only=ON")
            require(db.execute("PRAGMA quick_check").fetchone()==("ok",),"Database damaged")
            stage = Path(name)
            stats = compete(root,(db,executor),smoke,signature,counter,stage)
            require(stats["unique_fits"]==db.execute("SELECT count(*) FROM fits").fetchone()[0],"Extra fit records")
            require((stats["pairs"],stats["logical_scores"],stats["reviewed"])==
                    ((1,48,6) if smoke else (48,10368,288)),"Budget mismatch")
            handoff(stage,signature,smoke)
            # Progress counts depend on how many jobs were resumed, scientific outputs do not.
            outputs = {p.name:sha(p) for p in sorted(stage.iterdir()) if p.name!="progress.json"}
            final = dict(signature=signature,smoke=smoke,outputs=outputs,**stats)
            if verify:
                require(final==read(root/"final_info.json"),"Replay failed")
                for f,digest in outputs.items():
                    require(sha(root/f)==digest,"Output mismatch: "+f)
            else:
                for p in stage.iterdir():
                    p.replace(root/p.name)
                save(root/"final_info.json",final)
                say(root,f"Complete {counter} {stats}")
            print("PASS",counter,stats,flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode",choices=["check","smoke","run","verify"])
    p.add_argument("--out_dir",type=Path,default=ROOT/"runs")
    p.add_argument("--smoke",action="store_true",help="verify the short run only")
    p.add_argument("--workers",type=int,default=2)
    args = p.parse_args()
    require(args.workers>0 and (not args.smoke or args.mode=="verify"),"Invalid arguments")
    print("Checking pinned CALCE inner data",flush=True)
    print("Targets",validate(),"torch",torch.__version__,"numpy",np.__version__,flush=True)
    if args.mode=="check":
        print("PASS 12 inner folds, 24 arrays, model, free MiB",disk(ROOT,0))
    else:
        run(args)


if __name__=="__main__":
    main()

