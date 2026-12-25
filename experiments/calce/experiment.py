"""CPU ablation, Window-R2 1.1. No arguments = preflight only."""
import os
for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"

import argparse
import hashlib
import json
import platform
import time
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from read_parameters import formal_folder, read_parameters
from settings import training
from model import ModernTCN
from scoring import require, close
import analysis_tables as tables

ROOT = Path(__file__).resolve().parent
DESIGN = "6928543bd4bc78d9ec8476de1fde69627dd4f1c42842e53162e39108167bb611"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def csv(p, **kwargs):
    return pd.read_csv(p, float_precision="round_trip", **kwargs)


def write(p, value):
    tmp = p.with_suffix(".tmp")
    if isinstance(value, pd.DataFrame):
        value.to_csv(tmp, index=False, encoding="utf-8-sig")
    else:
        tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(p)


require(sha(ROOT/"design.json")==DESIGN,"CALCE design changed")
PLAN = read(ROOT/"design.json")
TRAIN = training("CALCE")
SEEDS = TRAIN["seeds"]
SOURCE = formal_folder()
PARAMS = read_parameters(SOURCE)
RESULT = read(SOURCE/"final_info.json")
PIN = sha(SOURCE/"final_info.json")
FOLDS = {r["test_cell"]:r for r in PLAN["folds"]}
SCOPES = {"main":"C","all":"ABD","core":"AB","transfer":"D"}
ROWS = sum(f["counts"]["S"] for f in FOLDS.values())*len(SEEDS)
for (cell,method),p in PARAMS.items():
    p["config_id"] = hashlib.sha256(json.dumps(p,sort_keys=True).encode()).hexdigest()


def file(name):
    p = ROOT/name
    require(sha(p)==PLAN["files"][name],f"Source mismatch {name}")
    return p


def history():
    p = SOURCE/"winners.csv"
    require(sha(p)==RESULT["outputs"][p.name],"winner table changed")
    return csv(p)


def init():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)


def param(group, cell):
    return PARAMS[cell,PLAN["groups"][group]["parameter_origin"]]


def network(group, cell):
    p = param(group,cell)
    return ModernTCN(group=="B", p["channels"], (p["k1"],p["k2"]), p["dropout"])


def arrays(cell, group, fit):
    f = FOLDS[cell]
    role = "refit" if fit else "test"
    # NPZ members are loaded lazily. No labels at prediction, no base for A.
    keys = ["X","cell","features","h","target_id"]
    if group!="A":
        keys.append("base")
    if fit:
        keys.append(PLAN["groups"][group]["target"])
    with np.load(file(f"{cell}_{role}.npz"),allow_pickle=False) as z:
        a = {k:z[k] for k in keys}
    n = f["refit_n"] if fit else f["counts"]["S"]
    members = set(FOLDS)-{cell} if fit else {cell}
    require(set(a["cell"])==members and len(set(a["target_id"]))==n,"split or duplicated rows")
    require(a["features"].tolist()==PLAN["features"] and a["X"].shape==(n,8,8),"feature layout")
    require(np.isfinite(a["X"]).all() and np.isin(a["h"],np.arange(1,9)).all(),"history")
    np.testing.assert_array_equal(a["X"][:,:,7],np.arange(8)>=8-a["h"][:,None])
    for k in keys:
        if k not in ("features","X"):
            require(a[k].shape==(n,),k)
    require(all(i.startswith(c+"-") for i,c in zip(a["target_id"],a["cell"])),"cell key")
    for k in {"base","capacity","delta"}.intersection(a):
        require(np.isfinite(a[k]).all() and (k=="delta" or (a[k]>0).all()),k)
    return a


def preflight():
    hist = history()
    require(len(hist)==96 and len(PARAMS)==8,"search inventory")
    seen = {}
    for cell,f in FOLDS.items():
        require(set(f["refit_cells"])==set(FOLDS)-{cell},"fold")
        scale = csv(file(cell+"_scaler.csv"))
        require(scale.feature.tolist()==PLAN["features"][:-1] and (scale.scale>0).all(),"scaler")
        a,b,d = (arrays(cell,g,True) for g in "ABD")
        require("base" not in a and "delta" not in b and "capacity" not in d,"input isolation")
        close(a["capacity"],d["base"]+d["delta"])
        for member in f["refit_cells"]:
            ids = set(a["target_id"][a["cell"]==member])
            require(len(ids)==FOLDS[member]["counts"]["S"] and seen.setdefault(member,ids)==ids,"membership")
        for g in "ABCD":
            p = param(g,cell)
            spec = PLAN["groups"][g]
            m = spec["parameter_origin"]
            h = hist[(hist.outer==cell)&(hist.method==m)]
            require(len(h)==h.search_seed.nunique()==12,"search seeds")
            best = h.sort_values(["rmse","search_seed"]).iloc[0]
            require(all(best[k]==v for k,v in p.items()),"winner mismatch")
            require(m==("random" if g=="D" else "toa"),"wrong method")
            with torch.no_grad():
                net = network(g,cell).eval()
                x = torch.tensor(a["X"][:6],dtype=torch.float32)
                u = torch.linspace(-1.,1.,len(x)) if g=="B" else None
                z = net.embed(x.transpose(1,2))
                for block in net.blocks:
                    z = z + block.mix(block.dw(z))
                    z = z + block.ff(z)
                z = z[:,:,-1]
                if g=="B":
                    z = torch.cat([z,u[:,None]],dim=1)
                torch.testing.assert_close(net(x,u),net.head(z).flatten(),rtol=2e-5,atol=2e-6)
        print("PASS",cell,"split, features, search, tasks and forward",flush=True)
    tables.history(hist)
    print("PASS All four groups verified. No test arrays opened.", flush=True)


def stats(values):
    v = values.astype(np.float64)
    mu,sd = float(v.mean()),float(v.std(ddof=0))
    require(np.isfinite([mu,sd]).all() and sd>0,"scaling")
    return mu,sd


def inputs(g,a,obj):
    x = torch.tensor(a["X"],dtype=torch.float32)
    if g=="B":
        b = (a["base"].astype(np.float64)-obj["b_mu"])/obj["b_sd"]
        return x,torch.tensor(b,dtype=torch.float32)
    return x,None


def train(g,cell,seed,a,epochs):
    require(g in "ABCD" and len(g)==1,"unknown group")
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    net = network(g,cell)
    p = param(g,cell)
    trunk = hashlib.sha256()
    for name,t in net.state_dict().items():
        if not name.startswith("head."):
            trunk.update(t.numpy().tobytes())
    target = PLAN["groups"][g]["target"]
    raw = a[target].astype(np.float64)
    mu,sd = stats(raw)
    obj = dict(group=g,cell=cell,seed=seed,target=target,config_id=p["config_id"],mu=mu,sd=sd,
               trunk_init=trunk.hexdigest(),parameters=sum(t.numel() for t in net.parameters()))
    if g=="B":
        obj["b_mu"],obj["b_sd"] = stats(a["base"])
    x,b = inputs(g,a,obj)
    y = torch.tensor((raw-mu)/sd,dtype=torch.float32)
    opt = torch.optim.AdamW(net.parameters(), lr=p["lr"],weight_decay=TRAIN["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,TRAIN["T_max"],eta_min=TRAIN["eta_min"])
    start = time.monotonic()
    curve = []
    shuffle = hashlib.sha256()
    for epoch in range(1,epochs+1):
        net.train()
        total = 0.
        lr = opt.param_groups[0]["lr"]
        order = torch.randperm(len(x),generator=rng)
        shuffle.update(order.numpy().tobytes())
        for j in order.split(TRAIN["batch"]):
            opt.zero_grad(set_to_none=True)
            pred = net(x[j],None if b is None else b[j])
            loss = (pred-y[j]).square().mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),TRAIN["clip"],error_if_nonfinite=True)
            opt.step()
            total += loss.item()*len(j)
        sched.step()
        require(np.isfinite(total),"nonfinite MSE")
        curve.append(dict(epoch=epoch,lr=lr,standardized_mse=total/len(x),last_batch=len(j)))
    obj.update(weights=net.state_dict(),curve=curve,shuffle=shuffle.hexdigest(),seconds=time.monotonic()-start)
    with torch.inference_mode():
        obj["probe"] = net.eval()(x[:5],None if b is None else b[:5]).clone()
    return obj


@torch.inference_mode()
def predict(net,obj,a):
    g = obj["group"]
    x,b = inputs(g,a,obj)
    batch = TRAIN["inference_batch"]
    z = torch.cat([net(x[i:i+batch],None if b is None else b[i:i+batch])
                   for i in range(0,len(x),batch)]).double().numpy()
    value = z*obj["sd"]+obj["mu"]
    pred = a["base"].astype(np.float64)+value if g in "CD" else value
    require(np.isfinite(pred).all(),"invalid prediction")
    return pred


def restore(path,key,sig,epochs,a=None):
    g,c,s = key
    obj = torch.load(path,map_location="cpu",weights_only=True)
    require((obj["group"],obj["cell"],obj["seed"])==key and obj["signature"]==sig,"wrong checkpoint")
    require(obj["config_id"]==param(g,c)["config_id"] and obj["target"]==PLAN["groups"][g]["target"],"config")
    require(len(obj["curve"])==epochs==obj["curve"][-1]["epoch"],"epoch")
    net = network(g,c).eval()
    net.load_state_dict(obj["weights"],strict=True)
    if a is not None:
        close(stats(a[obj["target"]]),[obj["mu"],obj["sd"]])
        if g=="B":
            close(stats(a["base"]),[obj["b_mu"],obj["b_sd"]])
        x,b = inputs(g,a,obj)
        with torch.inference_mode():
            torch.testing.assert_close(net(x[:5],None if b is None else b[:5]),obj["probe"],atol=0,rtol=0)
    return net,obj


def filename(key):
    g,c,s = key
    return f"{g}_{c}_s{s}.pt"


def fit_one(out,key,sig):
    g,c,s = key
    path = out/filename(key)
    marker = path.with_suffix(".json")
    a = arrays(c,g,True)
    if marker.exists():
        require(read(marker)==dict(signature=sig,sha256=sha(path)),f"checkpoint changed {path}")
        state = "resumed"
    else:
        obj = train(g,c,s,a,TRAIN["epochs"])
        obj["signature"] = sig
        tmp = path.with_suffix(".partial")
        torch.save(obj,tmp)
        restore(tmp,key,sig,TRAIN["epochs"],a)
        tmp.replace(path)
        write(marker,dict(signature=sig,sha256=sha(path)))
        state = "trained"
    _,obj = restore(path,key,sig,TRAIN["epochs"],a)
    info = {k:v for k,v in obj.items() if k not in ("weights","probe","curve","signature")}
    return state,info,obj["curve"],sha(path)


def fit_all(out,keys,sig,workers):
    records,curves,hashes = [],[],{}
    def record(key,result):
        state,info,curve,digest = result
        hashes[filename(key)] = digest
        records.append(info)
        curves.extend(dict(group=key[0],cell=key[1],seed=key[2],**row) for row in curve)
        print(f"{len(records)}/{len(keys)} {state} {filename(key)}",flush=True)
    if workers==1:
        for key in keys:
            record(key,fit_one(out,key,sig))
    else:
        with ProcessPoolExecutor(max_workers=min(workers,len(keys)),mp_context=mp.get_context("spawn"),
                                 initializer=init) as pool:
            jobs = {pool.submit(fit_one,out,k,sig):k for k in keys}
            for job in as_completed(jobs):
                record(jobs[job],job.result())
    index = ["group","cell","seed"]
    info = pd.DataFrame(records).sort_values(index)
    for (_, _),sub in info.groupby(["cell","seed"]):
        require(sub.shuffle.nunique()==1,"sample order drift")
        if "A" in set(sub.group):
            a,b = (sub[sub.group==g].iloc[0] for g in "AB")
            require(a.trunk_init==b.trunk_init and b.parameters==a.parameters+1,"A/B trunk or head")
    write(out/"fit_info.csv",info)
    write(out/"training_curves.csv",pd.DataFrame(curves).sort_values(index+["epoch"]))
    lock = dict(signature=sig,files=hashes)
    path = out/"weights.lock.json"
    if path.exists():
        require(read(path)==lock,"changed fitted weights")
    else:
        write(path,lock)


def verify(out,keys,sig,pred=False):
    w = out/"weights.lock.json"
    require(set(read(w)["files"])=={filename(k) for k in keys},"incomplete weight manifest")
    require(read(w)==dict(signature=sig,files={filename(k):sha(out/filename(k)) for k in keys}),"weight lock")
    if pred:
        require(read(out/"predictions.lock.json")==dict(signature=sig,weights=sha(w),
                predictions=sha(out/"locked_predictions.csv")),"prediction lock")


def infer(out,keys,sig):
    verify(out,keys,sig)
    frames = []
    cache = {}
    for key in keys:
        g,c,s = key
        if (g,c) not in cache:
            cache[g,c] = arrays(c,g,False)
        a = cache[g,c]
        net,obj = restore(out/filename(key),key,sig,TRAIN["epochs"])
        pred = predict(net,obj,a)
        np.testing.assert_array_equal(pred,predict(net,obj,a))
        frames.append(pd.DataFrame(dict(group=g,cell=c,target_id=a["target_id"],seed=s,
                                        prediction=pred,base_used=np.nan if g=="A" else a["base"])))
    raw = pd.concat(frames,ignore_index=True)
    require(len(raw)==ROWS*len(set(raw.group)) and not raw.duplicated(["group","cell","target_id","seed"]).any(),"coverage")
    path = out/"locked_predictions.csv"
    write(path,raw)
    write(out/"predictions.lock.json",dict(signature=sig,weights=sha(out/"weights.lock.json"),predictions=sha(path)))


def references():
    t = csv(file("targets.csv"))
    w = csv(file("windows.csv"))
    t,w = t[t.cell.isin(FOLDS)].copy(),w[w.cell.isin(FOLDS)].copy()
    require(len(t)==3639 and len(w)==PLAN["registered"],"registry")
    for c in FOLDS:
        with np.load(file(c+"_test.npz"),allow_pickle=False) as z:
            q = t[t.cell==c].set_index("target_id").loc[z["target_id"]]
            for col,k in [("Q","capacity"),("delta","delta"),("base","base")]:
                close(q[col],z[k])
    return t,w


def main_predictions(out):
    raw = csv(out/"locked_predictions.csv")
    require(set(raw.group)=={"C"},"invalid main group")
    main = raw.drop(columns="group").rename(columns={"base_used":"base"})
    main["predicted_delta"] = main.prediction-main.base
    return main


def evaluate(out,keys,sig):
    verify(out,keys,sig,True)
    raw = csv(out/"locked_predictions.csv")
    require(set(raw.group)=={k[0] for k in keys},"missing group")
    t,w = references()
    if set(raw.group)=={"C"}:
        frames = tables.sc.audit(main_predictions(out),t,w,list(FOLDS.values()),SEEDS)
        result = tables.sc.summarize(frames)
        tables.sc.recompute(frames,result)
        write(out/"predictions.csv",frames)
        for name,frame in result.items():
            write(out/(name+".csv"),frame)
        return frames,result["summary"]
    main = out.parent/"main"
    check_main(main)
    frames = tables.join(raw,t,w,main_predictions(main),list(FOLDS.values()),SEEDS)
    write(out/"predictions.csv",frames)
    frames = csv(out/"predictions.csv")
    result = tables.report(frames,csv(main/"metrics_by_seed.csv"),csv(main/"summary.csv"))
    if "D" in set(raw.group):
        result.update(tables.history(history()))
    for name,df in result.items():
        write(out/(name+".csv"),df)
    tables.recheck(frames,{name:csv(out/(name+".csv")) for name in result})
    return frames,result["summary"]


def environment(scope):
    return dict(scope=scope,manifest=PIN,design=DESIGN,search=RESULT["signature"],training=TRAIN,
                scripts={n:sha(ROOT/n) for n in ["experiment.py","analysis_tables.py","scoring.py",
                        "../read_parameters.py","../settings.py","../model.py"]},
                torch=str(torch.__version__),numpy=np.__version__,pandas=pd.__version__,
                python=platform.python_version(),platform=platform.platform(),device="cpu")


def task_keys(scope):
    return [(g,c,s) for c in FOLDS for s in SEEDS for g in SCOPES[scope]]


def signature(env):
    return hashlib.sha256(json.dumps(env,sort_keys=True).encode()).hexdigest()


def check_main(main):
    env = environment("main")
    require(read(main/"environment.json")==env,"main search or environment mismatch")
    info = read(main/"final_info.json")
    require(info["status"]=="PASS" and info["signature"]==signature(env),"main not locked")
    verify(main,task_keys("main"),info["signature"],True)
    for name,digest in info["files"].items():
        require(sha(main/name)==digest,name)


def execute(out,scope,workers):
    groups = SCOPES[scope]
    keys = task_keys(scope)
    env = environment(scope)
    if scope!="main":
        check_main(out.parent/"main")
        env["main_result"] = sha(out.parent/"main"/"final_info.json")
    sig = signature(env)
    path = out/"environment.json"
    if path.exists():
        require(read(path)==env,"scope, version or environment changed. Choose a fresh output directory.")
    else:
        require(not any(f.name!=".active" for f in out.iterdir()),"use an empty output directory")
        write(path,env)
    done = out/"final_info.json"
    if done.exists():
        info = read(done)
        require(info["signature"]==sig and info["status"]=="PASS","stale completion")
        verify(out,keys,sig,True)
        for n,h in info["files"].items():
            require(sha(out/n)==h,n)
        print("Already complete, verified",info["rows"])
        return
    print("Fixed configurations. Compare B-C for residual design and D-C for transfer where enabled.",
          groups,len(keys),"fits",workers,"workers",flush=True)
    fit_all(out,keys,sig,workers)
    if not (out/"predictions.lock.json").exists():
        infer(out,keys,sig)
    frames,summary = evaluate(out,keys,sig)
    expected = (len(groups)+int(scope!="main"))*ROWS
    require(len(frames)==expected,"final rows")
    hashes = {p.name:sha(p) for p in out.iterdir() if p.suffix in (".csv",".json")}
    print(summary.to_string(index=False))
    write(done,dict(status="PASS",signature=sig,scope=scope,rows=len(frames),new_fits=len(keys),
                    reused_C=0 if scope=="main" else len(task_keys("main")),files=hashes,workers=workers))
    print("PASS",scope,len(frames),"rows",out,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",nargs="?",default="check",choices=["check","run"])
    parser.add_argument("--scope",choices=SCOPES,default="all")
    parser.add_argument("--workers",type=int,default=1)
    parser.add_argument("--out_dir",type=Path)
    args = parser.parse_args()
    require(args.workers>=1,"positive workers required")
    init()
    preflight()
    if args.action=="check":
        return
    base = (args.out_dir or ROOT/"runs").resolve()
    phases = ["main"] if args.scope=="main" else ["main",args.scope]
    for phase in phases:
        out = base/phase
        out.mkdir(parents=True,exist_ok=True)
        stamp = out/".active"
        with stamp.open("x") as fp:
            fp.write(str(os.getpid()))
        try:
            execute(out,phase,args.workers)
        finally:
            stamp.unlink()


if __name__=="__main__":
    main()
