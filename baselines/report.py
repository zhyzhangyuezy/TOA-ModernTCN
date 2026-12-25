"""Scoring phase only. Never imported by training workers."""
import numpy as np
import pandas as pd
import math
import statistics as st
from direct import FOLDS, MODELS, FIXED, C, checked, require

MAIN="TOA-ModernTCN + residual"
KEY=["cell","target_id"]
METRICS=["RMSE_Ah","MAE_Ah","MAPE_percent","R2"]


def read(path):
    return pd.read_csv(path,float_precision="round_trip")


def verify_keys(raw,truth):
    require(set(raw.model)==set(MODELS+[MAIN]),"model roster")
    require(len(raw)==171033 and len(truth)==3639 and not truth.duplicated(KEY).any(),"size")
    require(not raw.duplicated(["model","seed"]+KEY).any(),"duplicate")
    require((truth.Q>0).all() and np.isfinite(truth.Q).all() and np.isfinite(raw.prediction).all(),"nonfinite")
    for cell,f in FOLDS.items():
        t=truth[truth.cell==cell].sort_values("target")
        np.testing.assert_array_equal(t.valid_cycle_index,np.arange(1,1+f["test_n"]))
    expected=set(zip(truth.cell,truth.target_id))
    for m,g in raw.groupby("model"):
        require(set(g.seed)==({-1} if m in FIXED else set(C["outer_seeds"])),"seed")
        for _,frame in g.groupby("seed"):
            require(set(zip(frame.cell,frame.target_id))==expected,"missing or extra key")
    return raw.merge(truth,on=KEY,validate="many_to_one")


def metrics(a):
    err=a.prediction.to_numpy()-a.Q.to_numpy()
    q=a.Q.to_numpy()
    r2=1-np.dot(err,err)/np.sum((q-q.mean())**2) if np.ptp(q) else np.nan
    return [float(np.sqrt((err**2).mean())),float(abs(err).mean()),float(100*abs(err/q).mean()),r2]


def summarize(a):
    rows=[]
    for (m,b,s),g in a.groupby(["model","cell","seed"]):
        rows.append(dict(model=m,cell=b,seed=s,n=len(g),**dict(zip(METRICS,metrics(g)))))
    by=pd.DataFrame(rows)
    macro=by.groupby(["model","seed"])[METRICS].agg(lambda x:x.mean(skipna=False)).reset_index()
    def group(df,cols):
        g=df.groupby(cols)[METRICS]
        return g.mean().mask(g.count().ne(df.groupby(cols).size(),axis=0)).join(
            g.agg(lambda x:x.std(ddof=1,skipna=False)).add_suffix("_sd")).reset_index()
    cells=group(by,["model","cell"])
    summary=group(macro,["model"])
    ref=summary.loc[summary.model==MAIN,"RMSE_Ah"].iat[0]
    base=summary[summary.model!=MAIN].copy()
    base["rank"]=base.RMSE_Ah.rank(method="min").astype(int)
    base["difference_Ah"]=base.RMSE_Ah-ref
    base["gain_percent"]=100*base.difference_Ah/base.RMSE_Ah.replace(0,np.nan)
    diff=cells.pivot(index="model",columns="cell",values="RMSE_Ah")
    diff=diff.subtract(diff.loc[MAIN],axis=1).drop(index=MAIN)
    diff["improved_cells"]=(diff>0).sum(axis=1)
    return dict(metrics_by_seed=by,macro_by_seed=macro,by_cell=cells,
        table6=cells[cells.model==MAIN],table7=base.sort_values(["rank","model"]),
        paired_difference=diff.reset_index(),summary=summary.sort_values("RMSE_Ah"))


def independent(a,tables):
    """Check persisted scores using scalar arithmetic and raw predictions."""
    by=tables["metrics_by_seed"].set_index(["model","cell","seed"])
    records={}
    for key,g in a.groupby(["model","cell","seed"]):
        q=list(g.Q)
        err=[p-y for p,y in zip(g.prediction,q)]
        mse=st.fmean(x*x for x in err)
        var=st.pvariance(q)
        raw=[math.sqrt(mse),st.fmean(map(abs,err)),100*st.fmean(abs(x/y) for x,y in zip(err,q)),
             1-mse/var if var else math.nan]
        records[key]=raw
        np.testing.assert_allclose(by.loc[key,METRICS].values,raw,atol=1e-12,rtol=1e-10)
    total=tables["summary"].set_index("model")
    cells=tables["by_cell"].set_index(["model","cell"])
    for m in MODELS+[MAIN]:
        seeds=[-1] if m in FIXED else C["outer_seeds"]
        for j,name in enumerate(METRICS):
            vals=[st.fmean(records[m,b,s][j] for b in FOLDS) for s in seeds]
            sd=st.stdev(vals) if len(vals)>1 and all(map(math.isfinite,vals)) else math.nan
            np.testing.assert_allclose(total.loc[m,[name,name+"_sd"]].values,[st.fmean(vals),sd],atol=1e-12,rtol=1e-10)
            for b in FOLDS:
                np.testing.assert_allclose(cells.loc[(m,b),name],
                    st.fmean(records[m,b,s][j] for s in seeds),atol=1e-12,rtol=1e-10)


def run(out):
    import json
    from direct import sha
    lock=json.loads((out/"predictions.lock.json").read_bytes())
    require(sha(out/"locked_predictions.csv")==lock["predictions"],"unlocked predictions")
    a=read(out/"locked_predictions.csv")
    from pathlib import Path
    import os
    default = Path(__file__).resolve().parents[1] / "experiments/calce/runs/main"
    folder = Path(os.environ.get("CALCE_MAIN", default))
    info = json.loads((folder / "final_info.json").read_bytes())
    path = folder / "predictions.csv"
    require(info["status"]=="PASS" and info["scope"]=="main" and
            sha(path)==info["files"]["predictions.csv"], "Invalid V2 main results")
    main = read(path)
    truth = read(checked("data/truth.csv")).set_index("target_id")
    np.testing.assert_array_equal(main.measured, truth.loc[main.target_id,"Q"])
    main = main[["cell","target_id","seed","prediction"]].copy()
    main["model"]=MAIN
    df=verify_keys(pd.concat([a,main],ignore_index=True),read(checked("data/truth.csv")))
    df["error"]=df.prediction-df.Q
    tables=summarize(df)
    dest=out/"predictions.csv"
    df.to_csv(dest,index=False)
    for k,t in tables.items():
        t.to_csv(out/(k+".csv"),index=False)
    independent(read(dest),{k:read(out/(k+".csv")) for k in tables})
    print(tables["summary"].to_string(index=False),flush=True)

