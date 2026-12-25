"""Capacity regression from historical features only. CPU algorithms."""
import os
for var in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[var]="1"
import json, math, warnings, hashlib, csv, time
from pathlib import Path
from functools import lru_cache
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parent
C=json.loads((ROOT/"protocol.json").read_bytes())
N=C["neural"]
MODELS=C["models"]
NETS=N["applies_to"]
FIXED=C["deterministic"]
FOLDS={f["test"]:f for f in C["folds"]}
HASH=json.loads((ROOT/"inputs.json").read_bytes())


def require(test,reason):
    if not test:
        raise ValueError(str(reason))


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def checked(name):
    path=ROOT/name
    require(sha(path)==HASH[name],name)
    return path


def setup():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.mha.set_fastpath_enabled(False)


def options():
    result={m:{} for m in MODELS}
    with checked("candidates.csv").open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            m=row.pop("model")
            i=int(row.pop("candidate_id"))
            require(i not in result[m],m)
            result[m][i]={k:(v if k in ("kernel","sharing") else
                int(v) if k in ("max_depth","n_estimators","width","kernel_size") else float(v))
                for k,v in row.items() if v}
    return result


GRID=options()


@lru_cache(maxsize=8)
def arrays(b,v,role):
    require(b in FOLDS and ((v in FOLDS[b]["dev"] and role in ("fit","val")) or
            (v is None and role in ("refit","test"))),"bad split")
    path=checked(f"data/{b}_{v or 'outer'}_{role}.npz")
    keys={"features","X","cell","target_id","h"}
    if role!="test":
        keys.add("capacity")
    with np.load(path,allow_pickle=False) as z:
        require(set(z.files)==keys,"forbidden or missing field")
        a={k:z[k] for k in keys}
    members={"fit":set(FOLDS[b]["dev"])-{v},"val":{v},"refit":set(FOLDS[b]["dev"]),"test":{b}}[role]
    n=sum(FOLDS[k]["test_n"] for k in members)
    require(a["features"].tolist()==C["features"] and set(a["cell"])==members,path)
    require(len(set(a["target_id"]))==n and len(a["cell"])==n,"keys")
    for k in members:
        require(sum(a["cell"]==k)==FOLDS[k]["test_n"],"cell count")
    require(all(idx.startswith(cell+"-") for idx,cell in zip(a["target_id"],a["cell"])),"id")
    require(a["X"].shape==(n,8,8) and np.isfinite(a["X"]).all(),"X")
    require(np.isin(a["h"],range(1,9)).all(),"history")
    np.testing.assert_array_equal(a["X"][:,:,7],np.arange(8)>=8-a["h"][:,None])
    if role!="test":
        q=a["capacity"]
        require(q.shape==(n,) and (q>0).all() and np.isfinite(q).all(),"capacity")
    return a


def scale(q):
    mu=float(np.mean(q,dtype=np.float64))
    sd=float(np.std(q,dtype=np.float64))
    require(math.isfinite(mu+sd) and sd>0,"capacity scaler")
    return mu,sd


def invert(y,mu,sd):
    q=mu+np.asarray(y,dtype=np.float64)*sd
    require(q.ndim==1 and np.isfinite(q).all(),"invalid prediction")
    return q


class CausalBlock(nn.Module):
    def __init__(self,w,d,p):
        super().__init__()
        self.net=nn.Sequential(*[layer for _ in range(2) for layer in (
            nn.ConstantPad1d((2*d,0),0.),nn.Conv1d(w,w,3,dilation=d),nn.GELU(),nn.Dropout(p))])

    def forward(self,x):
        return x+self.net(x)


class DLinear(nn.Module):
    def __init__(self,p):
        super().__init__()
        self.kernel=p["kernel_size"]
        self.count=7 if p["sharing"]=="individual" else 1
        self.w=nn.Parameter(torch.empty(2,self.count,8))
        self.bias=nn.Parameter(torch.zeros(2,self.count))
        nn.init.uniform_(self.w,-1/math.sqrt(8),1/math.sqrt(8))
        self.head=nn.Linear(15,1)

    def forward(self,x):
        z=x[:,:,:7].transpose(1,2)
        pad=self.kernel//2
        trend=F.avg_pool1d(F.pad(z,(pad,pad),mode="replicate"),self.kernel,stride=1)
        pair=torch.stack([trend,z-trend],dim=1)
        y=((pair*self.w).sum(-1)+self.bias).sum(1)
        return self.head(torch.cat((y,x[:,:,7]),dim=1)).flatten()


class Network(nn.Module):
    def __init__(self,name,p):
        super().__init__()
        self.name=name
        w=p["width"]
        drop=p["dropout"]
        if "LSTM" in name:
            self.rnn=nn.LSTM(8,w,batch_first=True,bidirectional=name=="BiLSTM")
            if name=="Attention-LSTM":
                self.attn=nn.Sequential(nn.Linear(w,w),nn.Tanh(),nn.Linear(w,1))
        else:
            self.embed=nn.Linear(8,w)
            if "TCN" in name:
                self.tcn=nn.Sequential(CausalBlock(w,1,drop),CausalBlock(w,2,drop))
            if "Transformer" in name:
                angle=torch.arange(8)[:,None]*torch.exp(torch.arange(0,w,2)*(-math.log(10000)/w))
                self.register_buffer("pos",torch.stack((angle.sin(),angle.cos()),dim=2).reshape(1,8,w))
                self.encoder=nn.TransformerEncoderLayer(w,4,2*w,dropout=drop,activation="gelu",batch_first=True)
        self.readout=nn.Sequential(nn.Dropout(drop),nn.Linear(w*(2 if name=="BiLSTM" else 1),1))

    def forward(self,x):
        if "LSTM" in self.name:
            seq,(h,_)=self.rnn(x)
            if self.name=="Attention-LSTM":
                z=(self.attn(seq).softmax(dim=1)*seq).sum(1)
            else:
                z=h.transpose(0,1).flatten(1)
        else:
            seq=self.embed(x)
            if hasattr(self,"tcn"):
                seq=self.tcn(seq.transpose(1,2)).transpose(1,2)
            if hasattr(self,"encoder"):
                seq=self.encoder(seq+self.pos)
            z=seq[:,-1]
        return self.readout(z).flatten()


def network(m,p):
    require(m in NETS,m)
    return DLinear(p) if m=="DLinear (adapted)" else Network(m,p)


@torch.no_grad()
def forward(net,x):
    net.eval()
    return torch.cat([net(chunk) for chunk in x.split(256)]).double().numpy()


class Trajectory:
    """Independent CPU random streams allow interleaved synchronized early stopping."""
    def __init__(self,m,p,seed,fit,val=None,state=None):
        torch.manual_seed(seed)
        self.shuffle=torch.Generator().manual_seed(seed)
        self.net=network(m,p)
        self.rng=torch.get_rng_state()
        self.opt=torch.optim.AdamW(self.net.parameters(),lr=p["learning_rate"],weight_decay=N["weight_decay"])
        self.scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(self.opt,N["T_max"],eta_min=0.)
        self.x=torch.tensor(fit["X"],dtype=torch.float32)
        q=fit["capacity"]
        self.mu,self.sd=scale(q)
        self.y=torch.tensor((q-self.mu)/self.sd,dtype=torch.float32)
        self.val=val
        if val is not None:
            self.vx=torch.tensor(val["X"],dtype=torch.float32)
        self.history=[]
        if state is not None:
            self.net.load_state_dict(state["weights"])
            self.opt.load_state_dict(state["opt"])
            self.scheduler.load_state_dict(state["scheduler"])
            self.shuffle.set_state(state["shuffle"])
            self.rng=state["rng"]
            self.history=state["history"]
            require(self.scheduler.last_epoch==len(self.history),"resume epoch")

    def epoch(self):
        torch.set_rng_state(self.rng)
        self.net.train()
        lr=self.opt.param_groups[0]["lr"]
        total=0.
        for ix in torch.randperm(len(self.x),generator=self.shuffle).split(N["batch"]):
            self.opt.zero_grad(set_to_none=True)
            loss=F.mse_loss(self.net(self.x[ix]),self.y[ix])
            loss.backward()
            nn.utils.clip_grad_norm_(self.net.parameters(),N["clip"],error_if_nonfinite=True)
            self.opt.step()
            total+=loss.item()*len(ix)
        self.scheduler.step()
        self.rng=torch.get_rng_state()
        row=dict(epoch=len(self.history)+1,lr=lr,train_mse=total/len(self.x))
        if self.val is not None:
            pred=invert(forward(self.net,self.vx),self.mu,self.sd)
            row["rmse"]=float(np.sqrt(np.mean((pred-self.val["capacity"])**2)))
        require(all(math.isfinite(v) for v in row.values()),"invalid curve")
        self.history.append(row)

    def state(self):
        return dict(weights=self.net.state_dict(),opt=self.opt.state_dict(),scheduler=self.scheduler.state_dict(),
                    shuffle=self.shuffle.get_state(),rng=self.rng,history=self.history)


class Bound:
    def __init__(self):
        self.details={}

    def __call__(self,objective,initial_theta,bounds):
        from scipy.optimize import minimize
        g=C["gpr"]
        out=minimize(objective,initial_theta,method="L-BFGS-B",jac=True,bounds=bounds,
                     options=dict(maxiter=g["optimizer_maxiter"],maxfun=g["optimizer_maxfun"],ftol=g["optimizer_ftol"]))
        require(np.isfinite(out.x).all() and math.isfinite(out.fun),"GPR optimization")
        self.details=dict(iterations=int(out.nit),calls=int(out.nfev),success=bool(out.success),
                          status=int(out.status),message=str(out.message))
        return out.x,out.fun


def classic(m,p,seed,fit):
    x=fit["X"].reshape(-1,64)
    q=fit["capacity"]
    mu,sd=scale(q)
    record={}
    if m=="Ridge":
        from sklearn.linear_model import Ridge
        obj=Ridge(alpha=p["alpha"],solver="svd",fit_intercept=True)
    elif m=="XGBoost":
        from xgboost import XGBRegressor
        obj=XGBRegressor(**C["xgboost"],**p,n_jobs=1,random_state=seed)
    elif m=="GPR":
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import WhiteKernel,ConstantKernel,RBF,Matern
        g=C["gpr"]
        args=(p["length_scale_init"],tuple(g["length_scale_bounds"]))
        base=RBF(*args) if p["kernel"]=="rbf" else Matern(*args,nu=1.5 if p["kernel"]=="matern15" else 2.5)
        kernel=ConstantKernel(1.,tuple(g["amplitude_bounds"]))*base+WhiteKernel(p["noise_init"],tuple(g["noise_bounds"]))
        bound=Bound()
        obj=GaussianProcessRegressor(kernel=kernel,optimizer=bound,alpha=g["alpha"],normalize_y=False,n_restarts_optimizer=0)
    else:
        raise KeyError(m)
    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always")
        obj.fit(x,(q-mu)/sd)
    record["warnings"]=[str(w.message) for w in ws]
    if m=="GPR":
        theta=obj.kernel_.theta
        edge=np.isclose(theta[:,None],obj.kernel_.bounds,atol=1e-6,rtol=0)
        record.update(bound.details,params=np.exp(theta).tolist(),log_theta=theta.tolist(),
                      boundary_hits=edge.tolist(),kernel=str(obj.kernel_))
        obj.optimizer=None
    return obj,mu,sd,record


def estimate(obj,m,x,mu,sd):
    y=forward(obj,torch.tensor(x,dtype=torch.float32)) if m in NETS else obj.predict(x.reshape(-1,64))
    return invert(y,mu,sd)

