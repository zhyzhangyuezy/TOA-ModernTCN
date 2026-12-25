"""NASA CPU transfer. check validates the frozen design. run executes all 352 fits."""
import argparse
import hashlib
import json
import multiprocessing as mp
import os
import platform
import tarfile
import time
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import engine as e
from engine import require,sha,read,key,ROOT,TASKS
from locking import exclusive
import analysis_tables as a
import pandas as pd
import numpy as np
import torch
import sklearn
import scipy


def write(path,value):
    tmp=path.with_suffix(".part")
    if isinstance(value,pd.DataFrame):
        value.to_csv(tmp,index=False,encoding="utf-8-sig")
    else:
        tmp.write_text(json.dumps(value,indent=2,allow_nan=False),encoding="utf8")
    tmp.replace(path)


def signature(env):
    return hashlib.sha256(json.dumps(env,sort_keys=True).encode()).hexdigest()


def environment():
    return dict(protocol=e.PIN,design=e.DESIGN,training=e.T,python=platform.python_version(),os=platform.platform(),
                torch=str(torch.__version__),numpy=np.__version__,pandas=pd.__version__,
                sklearn=sklearn.__version__,scipy=scipy.__version__,
                scripts={name:sha(ROOT/name) for name in ("experiment.py","engine.py","../model.py",
                    "../inputs.py","../locking.py","../read_parameters.py","../settings.py","analysis_tables.py")})


def filename(t):
    return "_".join(key(t))+".pt"


def load(path,t,sig,short=None):
    obj=torch.load(path,weights_only=True,map_location="cpu")
    require(obj["signature"]==sig and obj["task"]==key(t) and obj["config_id"]==t["config_id"],path)
    expected=(short or int(t["epochs"])) if t["epochs"] else 0
    require(obj["short"]==short and len(obj["curve"])==expected,"budget or smoke mismatch")
    return obj


def one(out,t,sig,short=None):
    p=out/filename(t)
    marker=p.with_suffix(".json")
    if marker.exists():
        require(read(marker)==dict(signature=sig,sha256=sha(p)),f"corrupt checkpoint {p}")
        obj=load(p,t,sig,short)
        state="reused"
    else:
        obj=e.fit(t,short)
        obj["signature"]=sig
        tmp=p.with_suffix(".partial")
        torch.save(obj,tmp)
        obj=load(tmp,t,sig,short)
        state="trained"
    data=e.arrays(t,True)
    target=data["delta" if t["group"]=="C" else "capacity"]
    a.close(e.stats(target),(obj["mu"],obj["sd"]))
    if t["group"]=="B":
        a.close(e.stats(data["base"]),(obj["base_mean"],obj["base_sd"]))
    probe={k:v[:7] for k,v in data.items() if k in ("X","base")}
    np.testing.assert_allclose(e.standardized(t,obj,probe),obj["probe"].numpy(),atol=1e-9,rtol=1e-9)
    if state=="trained":
        tmp.replace(p)
        write(marker,dict(signature=sig,sha256=sha(p)))
    meta={k:obj[k] for k in ("mu","sd","seconds","loop_seconds","trunk","shuffle","base_mean","base_sd","parameters") if k in obj}
    return dict(**t,**meta,state=state,sha256=sha(p)),obj["curve"]


def pool_results(out,tasks,sig,workers,short=None):
    if workers==1:
        for t in tasks:
            yield t,one(out,t,sig,short)
    else:
        with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context("spawn"),initializer=e.init) as pool:
            futures={pool.submit(one,out,t,sig,short):t for t in tasks}
            for future in as_completed(futures):
                yield futures[future],future.result()


def lock_models(out,sig,workers):
    folder=out/"models"
    folder.mkdir(exist_ok=True)
    hashes,meta,curves={},[],[]
    order=sorted(TASKS,key=lambda t:-int(t["updates"] or 0))
    for t,(m,curve) in pool_results(folder,order,sig,workers):
        hashes[filename(t)]=m["sha256"]
        meta.append(m)
        curves.extend(dict(zip(a.INDEX,key(t)))|r for r in curve)
        print(f'{len(meta)}/{len(TASKS)} {m["state"]} {filename(t)}',flush=True)
    require(len(hashes)==len(TASKS) and len(curves)==sum(int(t["epochs"] or 0) for t in TASKS),
            "training incomplete")
    info=pd.DataFrame(meta)
    for _,r in info[info.group.isin(list("ABC"))].groupby(["held_out","source_config","train_seed"]):
        require(len(r)==3 and r.trunk.nunique()==r.shuffle.nunique()==1,"matched initial state / order")
        count=r.set_index("group").parameters
        require(count.A==count.C==count.B-1,"head")
    write(out/"training_curves.csv",pd.DataFrame(curves).sort_values(a.INDEX+["epoch"]))
    write(out/"fit_info.csv",info.sort_values(["group","held_out","source_config","train_seed"]))
    write(out/"weights.lock.json",dict(signature=sig,files=hashes,
          tables={name:sha(out/name) for name in ["training_curves.csv","fit_info.csv"]}))


def verify_weights(out,sig):
    lock=read(out/"weights.lock.json")
    require(lock["signature"]==sig and set(lock["files"])=={filename(t) for t in TASKS},"missing weights")
    for n,v in lock["files"].items():
        require(sha(out/"models"/n)==v,n)
    for n,v in lock["tables"].items():
        require(sha(out/n)==v,n)


def check_fields(t,inputs):
    expected={"X","h","target_id","features","cell"}
    if t["group"] in "BC":
        expected.add("base")
    require(set(inputs)==expected, f"Unexpected inference fields for {key(t)}: {set(inputs)^expected}")


def frame(t,obj,inputs):
    check_fields(t,inputs)
    g,c,src,s=key(t)
    pred=e.predict(t,obj,inputs)
    np.testing.assert_array_equal(pred,e.predict(t,obj,inputs))
    return pd.DataFrame(dict(group=g,cell=c,profile=src,seed=s,target_id=inputs["target_id"],
                             prediction=pred,base_used=inputs.get("base","")))


def infer(out,sig):
    verify_weights(out,sig)
    path=out/"locked_predictions.csv"
    stamp=out/"predictions.lock.json"
    if not stamp.exists():
        frames=[]
        for t in TASKS:
            obj=load(out/"models"/filename(t),t,sig)
            frames.append(frame(t,obj,e.arrays(t,False)))
        raw=pd.concat(frames,ignore_index=True)
        require(len(raw)==49104 and not raw.duplicated(a.INDEX+["target_id"]).any(),"prediction keys")
        write(path,raw)
        write(stamp,dict(signature=sig,sha256=sha(path),weights=sha(out/"weights.lock.json")))
    require(read(stamp)==dict(signature=sig,sha256=sha(path),weights=sha(out/"weights.lock.json")),"prediction lock")
    return a.csv(path)


def audit_inputs(out,sig,raw):
    """After locking, replay every model with label permutations on separate copies."""
    stamp=read(out/"predictions.lock.json")
    require(stamp["signature"]==sig and stamp["sha256"]==sha(out/"locked_predictions.csv"),
            "Audit requires locked predictions")
    groups={k:v for k,v in raw.groupby(a.INDEX)}
    require(set(groups)=={key(t) for t in TASKS},"Audit task coverage")
    for t in TASKS:
        g,c,_,_=key(t)
        inputs=e.arrays(t,False)
        check_fields(t,inputs)
        locked=groups[key(t)].set_index("target_id",verify_integrity=True)
        expected=locked.loc[inputs["target_id"],"prediction"].to_numpy(float)
        obj=load(out/"models"/filename(t),t,sig)
        # The standard replay omits all labels and, outside B/C, historical capacity.
        np.testing.assert_array_equal(e.predict(t,obj,inputs),expected,err_msg=str(key(t)))
        with np.load(e.checked(c+"_test.npz"),allow_pickle=False) as z:
            np.testing.assert_array_equal(z["target_id"],inputs["target_id"])
            labels={"capacity":np.roll(z["capacity"],1),"delta":np.roll(z["delta"],-1)}
            if g in "BC":
                np.testing.assert_array_equal(inputs["base"],z["base"])
            else:
                labels["base"]=z["base"]
        # Any response to these extra fields invalidates the entire run.
        for field,values in labels.items():
            got=e.predict(t,obj,{**inputs,field:values})
            np.testing.assert_array_equal(got,expected,err_msg=f"{key(t)} used {field}")
    print(f"PASS input isolation and label perturbation: {len(groups)} tasks",flush=True)


def score(out,raw):
    scored=a.align(raw,a.registry())
    write(out/"predictions.csv",scored)
    df=a.csv(out/"predictions.csv")
    tables=a.report(df)
    for name,dt in tables.items():
        write(out/(name+".csv"),dt)
    a.verify(df,out)
    return tables


def pack(out):
    dst=out.parent/(out.name+"_results.tar.gz")
    tmp=dst.with_suffix(".part")
    files=[p for p in out.rglob("*") if p.is_file() and p.suffix in (".json",".csv",".pt")]
    with tarfile.open(tmp,"w:gz",compresslevel=3) as tf:
        for p in sorted(files):
            tf.add(p,arcname="results/"+p.relative_to(out).as_posix())
    tmp.replace(dst)
    print("PASS 352 fits and 49104 predictions",dst,sha(dst),flush=True)


def run(out,workers,verify_only=False):
    start=time.monotonic()
    env=environment()
    sig=signature(env)
    meta=out/"environment.json"
    if meta.exists():
        require(read(meta)==env,"code or environment changed, choose a fresh output directory")
    else:
        require(not verify_only and all(p.name=="run.lock" for p in out.iterdir()),"untracked files")
        write(meta,env)
    done=out/"final_info.json"
    if done.exists():
        final=read(done)
        require(final["status"]=="PASS" and final["signature"]==sig
                and final["fits"]==len(TASKS) and final["rows"]==sum(int(t["test_n"]) for t in TASKS),
                "stale or incomplete results")
        verify_weights(out,sig)
        for name,v in final["files"].items():
            require(sha(out/name)==v,name)
        require((out/"predictions.lock.json").is_file(),"Missing prediction lock")
        raw = infer(out,sig)
        audit_inputs(out,sig,raw)
        scored = a.align(raw,a.registry())
        pd.testing.assert_frame_equal(a.csv(out/"predictions.csv"),scored,
                                      check_exact=False,rtol=1e-13,atol=1e-15)
        a.verify(scored,out)
    else:
        require(not verify_only,"No completed NASA results")
        print("Fixed CALCE profiles on NASA. Primary RMSE contrast B minus C.",flush=True)
        if not (out/"weights.lock.json").exists():
            lock_models(out,sig,workers)
        raw=infer(out,sig)
        audit_inputs(out,sig,raw)
        tables=score(out,raw)
        print(tables["table9"].to_string(index=False))
        print(tables["directions"].to_string(index=False))
        files={p.name:sha(p) for p in out.iterdir() if p.suffix in (".csv",".json")}
        write(done,dict(status="PASS",signature=sig,files=files,rows=len(raw),fits=len(TASKS),
                        workers=workers,last_invocation_seconds=time.monotonic()-start))
    print(f"PASS {len(TASKS)} fits and {sum(int(t['test_n']) for t in TASKS)} forecasts",out,flush=True)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=["run","check","verify"],nargs="?",default="check")
    cli.add_argument("--workers",type=int,default=1)
    cli.add_argument("--out_dir",type=Path,default=ROOT/"runs/nasa")
    cli.add_argument("--pack",action="store_true",help="Create an archive of the completed run")
    args=cli.parse_args()
    require(1<=args.workers<=len(TASKS),"invalid worker count")
    require(not args.pack or args.action!="check","Packing requires run or verify")
    e.init()
    e.preflight()
    if args.action!="check":
        out=args.out_dir.resolve()
        if args.action=="run":
            out.mkdir(parents=True,exist_ok=True)
        else:
            require((out/"final_info.json").is_file(),f"No completed run in {out}")
        with exclusive(out):
            run(out,args.workers,verify_only=args.action=="verify")
            if args.pack:
                pack(out)


if __name__=="__main__":
    main()

