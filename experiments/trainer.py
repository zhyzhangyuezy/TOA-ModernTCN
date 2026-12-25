"""Fixed-epoch residual training and physical-unit scoring for one inner fold."""
import time
import numpy as np
import torch
from inputs import load, require
from model import ModernTCN

from settings import TRAIN, SMOKE_EPOCHS


def init_cpu():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)


def scale(a):
    d = a["delta"].astype(np.float64)
    mu, sd = float(d.mean()), float(d.std(ddof=0))
    require(np.isfinite([mu,sd]).all() and sd>0, "Bad fit target scale")
    return mu, sd


def score(b, z, mu, sd):
    require(z.shape == b["base"].shape and np.isfinite(z).all(), "Bad output")
    err = b["base"] + (z.astype(np.float64)*sd + mu) - b["capacity"]
    return float(np.sqrt(np.mean(err**2)))


def fit(job, epochs):
    outer, val, seed, c = job
    require(epochs in (SMOKE_EPOCHS, TRAIN["epochs"]), "Invalid training length")
    a, b = load(outer,val,"fit"), load(outer,val,"val")
    start = time.perf_counter()
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    net = ModernTCN(False,c.channels,(c.k1,c.k2),c.dropout)
    mu, sd = scale(a)
    x = torch.tensor(a["X"],dtype=torch.float32)
    y = torch.tensor((a["delta"]-mu)/sd,dtype=torch.float32)
    xv = torch.tensor(b["X"],dtype=torch.float32)
    opt = torch.optim.AdamW(net.parameters(),lr=c.lr,weight_decay=TRAIN["weight_decay"])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,TRAIN["T_max"],eta_min=TRAIN["eta_min"])
    trace = []
    for epoch in range(1,epochs+1):
        net.train()
        total = 0.
        lr = opt.param_groups[0]["lr"]
        for j in torch.randperm(len(x),generator=rng).split(TRAIN["batch"]):
            opt.zero_grad(set_to_none=True)
            loss = (net(x[j])-y[j]).square().mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), TRAIN["clip"],error_if_nonfinite=True)
            opt.step()
            total += loss.item()*len(j)
        schedule.step()
        # Evaluation in eval mode consumes no dropout or shuffle draws.
        with torch.inference_mode():
            net.eval()
            z = torch.cat([net(t) for t in xv.split(TRAIN["inference_batch"])]).numpy()
        rmse = score(b,z,mu,sd)
        require(np.isfinite([total,rmse]).all(),"Nonfinite epoch")
        trace.append([lr,total/len(x),rmse])
    return dict(mu=mu,sd=sd,curve=trace,fit_s=time.perf_counter()-start),z.astype("<f4").tobytes()

