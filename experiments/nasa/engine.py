"""Frozen NASA designs. Only training arrays are read by fit()."""
import os
for name in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","BLIS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[name]="1"

import csv
import hashlib
import itertools
import json
import math
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from sklearn.linear_model import Ridge
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
import sys
sys.path.append(str(Path(__file__).resolve().parents[1]))
from inputs import manifest as frozen_data
from read_parameters import formal_folder, read_parameters
from settings import training
from model import ModernTCN

ROOT = Path(__file__).resolve().parent
DESIGN = "7ec233b3b66c5e97f092a7cf061a1e5212a1f22740a787a6a922021fba59bd51"


def require(ok,why):
    if not ok:
        raise ValueError(str(why))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def init():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)


require(sha(ROOT/"design.json")==DESIGN,"NASA design changed")
PLAN=read(ROOT/"design.json")
T=training("NASA")
CELLS={"B0005":144,"B0006":144,"B0007":144,"B0018":126}
PROFILES=["CS2_35","CS2_36","CS2_37","CS2_38"]
GROUPS="ABCRGL"
HASH=PLAN["files"]
SOURCE=formal_folder()
PROFILES_ALL=read_parameters(SOURCE)
PIN=sha(SOURCE/"final_info.json")


def checked(name):
    p=ROOT/name
    require(sha(p)==HASH[name],"input changed "+name)
    return p


def records(name):
    with checked(name).open(encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


PROFILES_M={c:p for (c,m),p in PROFILES_ALL.items() if m=="toa"}
for p in PROFILES_M.values():
    p["config_id"]=hashlib.sha256(json.dumps(p,sort_keys=True).encode()).hexdigest()
BASE={(r["group"],r["source_config"]):r for r in read(checked("baseline_configs.json"))}


def make_tasks():
    for g,c,src in itertools.product(GROUPS,CELLS,PROFILES):
        cfg=PROFILES_M[src] if g in "ABC" else BASE[g,src]
        budget=T if g in "ABC" else cfg["params"]
        n=sum(CELLS.values())-CELLS[c]
        for seed in (["NA"] if g in "RG" else T["seeds"]):
            task=dict(group=g,model=PLAN["groups"][g]["model"],held_out=c,source_config=src,
                      config_id=cfg["config_id"],status="verified_config",train_seed=str(seed),
                      refit_n=str(n),test_n=str(CELLS[c]),batch="",epochs="",updates="")
            if g not in "RG":
                task.update(batch=str(budget["batch"]),epochs=str(budget["epochs"]),
                            updates=str(budget["epochs"]*math.ceil(n/budget["batch"])))
            yield task


TASKS=list(make_tasks())


def key(t):
    return (t["group"],t["held_out"],t["source_config"],t["train_seed"])


def settings(t):
    g,_,src,_=key(t)
    if g in "ABC":
        p=PROFILES_M[src]
        return dict(width=int(p["channels"]),kernels=(int(p["k1"]),int(p["k2"])),
                    dropout=float(p["dropout"]),learning_rate=float(p["lr"]))
    return BASE[g,src]["params"]


def arrays(t,fit):
    g,c,_,_=key(t)
    names=["X","h","target_id","features","cell"]
    if fit:
        names.append("delta" if g=="C" else "capacity")
    if g in "BC":
        names.append("base")
    part="refit" if fit else "test"
    with np.load(checked(f"{c}_{part}.npz"),allow_pickle=False) as z:
        a={name:z[name] for name in names}
    n=int(t[part+"_n"])
    members=set(CELLS)-{c} if fit else {c}
    require(set(a["cell"])==members and len(set(a["target_id"]))==n,"fold membership")
    require(all((a["cell"]==u).sum()==CELLS[u] for u in members),"group size")
    require(all(i.startswith(u+"-") for i,u in zip(a["target_id"],a["cell"])),"identifier")
    require(a["features"].tolist()==PLAN["features"] and a["X"].shape==(n,8,8),"axes")
    require(np.isfinite(a["X"]).all() and np.isin(a["h"],range(1,9)).all(),"history")
    np.testing.assert_array_equal(a["X"][:,:,7],np.arange(8)>=8-a["h"][:,None])
    for name in set(names)&{"capacity","base","delta"}:
        v=a[name]
        require(v.shape==(n,) and np.isfinite(v).all() and (name=="delta" or min(v)>0),name)
    return a


def preflight():
    frozen = frozen_data()
    for name in ("targets.csv", "windows.csv", "nasa_events.csv"):
        require(sha(checked(name)) == frozen[name], f"Wrong frozen reference {name}")
    for cell in CELLS:
        for role in ("refit.npz", "test.npz", "scaler.csv"):
            name = f"{cell}_{role}"
            require(sha(checked(name)) == frozen[f"splits/outer/NASA/test_{cell}/{role}"],
                    f"Wrong frozen input {name}")
    expected={(g,c,p,str(s)) for g,c,p in itertools.product(GROUPS,CELLS,PROFILES)
              for s in (["NA"] if g in "RG" else T["seeds"])}
    require({key(t) for t in TASKS}==expected and len(TASKS)==352,"task inventory")
    require(len(BASE)==12 and len(PROFILES_M)==4,"source count")
    for t in TASKS:
        g,c,p,_=key(t)
        par=settings(t)
        cfg=PROFILES_M[p] if g in "ABC" else BASE[g,p]
        require(t["config_id"]==cfg["config_id"] and t["status"]=="verified_config","profile")
        require(int(t["test_n"])==CELLS[c] and int(t["refit_n"])==558-CELLS[c],"fold sizes")
        require(t["model"]==PLAN["groups"][g]["model"],"model")
        if g in "RG":
            require(not any(t[x] for x in ("epochs","batch","updates")),"deterministic")
            if g=="G":
                require(par["optimizer"] is None and par["kernel"]=="matern15" and
                        not par["normalize_y"] and par["alpha"]==1e-8,"GPR refit forbidden")
        else:
            budget=T if g!="L" else par
            epochs=budget["epochs"]
            require(int(t["epochs"])==epochs and int(t["batch"])==budget["batch"] and
                    int(t["updates"])==epochs*math.ceil(int(t["refit_n"])/budget["batch"]),"budget")
    require(sum(int(t["test_n"]) for t in TASKS)==49104,"rows")
    seen={}
    for c in CELLS:
        sc=records(c+"_scaler.csv")
        require([r["feature"] for r in sc]==PLAN["features"][:-1] and
                all(float(r["scale"])>0 and math.isfinite(float(r["mean"])) for r in sc),"scaler")
        a,d=[arrays(next(t for t in TASKS if key(t)[:2]==(g,c)),True) for g in "AC"]
        np.testing.assert_allclose(d["base"]+d["delta"],a["capacity"],atol=1e-12,rtol=0)
        for cell in set(a["cell"]):
            ids=set(a["target_id"][a["cell"]==cell])
            require(seen.setdefault(cell,ids)==ids,"refit alignment")
    print("PASS preflight: 352 tasks, 558 target IDs, all NASA files match the frozen manifest.",flush=True)


class Attention(nn.Module):
    def __init__(self,p):
        super().__init__()
        w=p["width"]
        self.rnn=nn.LSTM(8,w,batch_first=True)
        self.attn=nn.Sequential(nn.Linear(w,w),nn.Tanh(),nn.Linear(w,1))
        self.readout=nn.Sequential(nn.Dropout(p["dropout"]),nn.Linear(w,1))

    def forward(self,x):
        seq,_=self.rnn(x)
        return self.readout((self.attn(seq).softmax(1)*seq).sum(1)).flatten()


def network(t):
    p=settings(t)
    if t["group"]=="L":
        return Attention(p)
    return ModernTCN(t["group"]=="B",p["width"],p["kernels"],p["dropout"])


def kernel(p):
    return (ConstantKernel(p["constant_value"],"fixed")*Matern(p["length_scale"],"fixed",nu=1.5)
            +WhiteKernel(p["noise_level"],"fixed"))


def stats(v):
    arr=np.asarray(v,dtype=np.float64)
    mu,sd=float(arr.mean()),float(arr.std())
    require(math.isfinite(mu+sd) and sd>0,"invalid scaling")
    return mu,sd


def tensor(x):
    return torch.as_tensor(x,dtype=torch.float32)


def base_input(a,obj):
    return tensor((a["base"]-obj["base_mean"])/obj["base_sd"])


def train_nn(t,a,y,obj,epochs):
    g,_,_,s=key(t)
    seed=int(s)
    torch.manual_seed(seed)
    rng=torch.Generator().manual_seed(seed)
    net=network(t)
    trunk=hashlib.sha256()
    for k,v in net.state_dict().items():
        if not k.startswith("head."):
            trunk.update(v.numpy().tobytes())
    obj.update(trunk=trunk.hexdigest(),parameters=sum(p.numel() for p in net.parameters()))
    x=tensor(a["X"])
    b=base_input(a,obj) if g=="B" else None
    target=tensor(y)
    opt=torch.optim.AdamW(net.parameters(),lr=settings(t)["learning_rate"],weight_decay=T["weight_decay"])
    period=settings(t)["T_max"] if g=="L" else T["T_max"]
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,period,eta_min=T["eta_min"])
    orders=hashlib.sha256()
    loop_start=time.perf_counter()
    for epoch in range(1,epochs+1):
        lr=opt.param_groups[0]["lr"]
        order=torch.randperm(len(x),generator=rng)
        orders.update(order.numpy().tobytes())
        total=0.
        for ix in order.split(int(t["batch"])):
            opt.zero_grad(set_to_none=True)
            pred=net(x[ix],b[ix]) if b is not None else net(x[ix])
            loss=nn.functional.mse_loss(pred,target[ix])
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),T["clip"],error_if_nonfinite=True)
            opt.step()
            total+=len(ix)*loss.item()
        sched.step()
        require(math.isfinite(total),"loss")
        obj["curve"].append(dict(epoch=epoch,lr=lr,mse=total/len(x),last_batch=len(ix)))
    obj.update(weights=net.state_dict(),shuffle=orders.hexdigest(),loop_seconds=time.perf_counter()-loop_start)
    return net.eval()


def fit(t,short=None):
    start=time.monotonic()
    g=t["group"]
    a=arrays(t,True)
    p=settings(t)
    raw=a["delta" if g=="C" else "capacity"].astype(float)
    mu,sd=stats(raw)
    y=(raw-mu)/sd
    obj=dict(task=key(t),config_id=t["config_id"],mu=mu,sd=sd,curve=[],short=short)
    if g=="B":
        obj["base_mean"],obj["base_sd"]=stats(a["base"])
    if g in "RG":
        x=a["X"].reshape(-1,64).astype(float)
        if g=="R":
            model=Ridge(**p).fit(x,y)
            obj.update(coef=torch.tensor(model.coef_),intercept=float(model.intercept_))
        else:
            model=GaussianProcessRegressor(kernel=kernel(p),alpha=p["alpha"],normalize_y=False,
                                           optimizer=None,n_restarts_optimizer=0).fit(x,y)
            require(model.kernel_.n_dims==0,"GPR parameters changed")
            obj.update(dual=torch.tensor(model.alpha_),train_X=torch.tensor(model.X_train_))
        probe=model.predict(x[:7])
    else:
        model=train_nn(t,a,y,obj,short or int(t["epochs"]))
        with torch.no_grad():
            x=tensor(a["X"][:7])
            probe=(model(x,base_input(a,obj)[:7]) if g=="B" else model(x)).double().numpy()
    obj["probe"]=torch.tensor(probe)
    obj["seconds"]=time.monotonic()-start
    return obj


@torch.inference_mode()
def standardized(t,obj,a):
    g=t["group"]
    x=a["X"]
    if g=="R":
        return x.reshape(-1,64)@obj["coef"].numpy()+obj["intercept"]
    if g=="G":
        cross=kernel(settings(t))(x.reshape(-1,64),obj["train_X"].numpy())
        return cross@obj["dual"].numpy()
    net=network(t).eval()
    net.load_state_dict(obj["weights"],strict=True)
    xx=tensor(x)
    b=base_input(a,obj) if g=="B" else None
    batch=T["inference_batch"]
    values=[]
    for i in range(0,len(x),batch):
        sl=slice(i,i+batch)
        values.append(net(xx[sl],b[sl]) if b is not None else net(xx[sl]))
    return torch.cat(values).double().numpy()


def predict(t,obj,a):
    z=standardized(t,obj,a)
    q=z*obj["sd"]+obj["mu"]
    if t["group"]=="C":
        q=q+a["base"]
    require(q.shape==(len(a["X"]),) and np.isfinite(q).all(),"nonfinite or wrong shape")
    return q

