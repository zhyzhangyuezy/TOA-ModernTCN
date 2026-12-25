"""Join locked predictions to original registration keys. No model imports."""
import math
import statistics as st
import numpy as np
import pandas as pd

KEY = ["cell","target_id"]
METRICS = ["RMSE_Ah","MAE_Ah","MAPE_percent","R2"]


def require(ok, why):
    if not ok:
        raise ValueError(why)


def close(a,b):
    np.testing.assert_allclose(a,b,atol=1e-12,rtol=0,equal_nan=False)


def audit(raw, targets, windows, folds, seeds):
    """Check the same cell, previous raw registration, and exact scored key set."""
    require(not raw.duplicated(KEY+["seed"]).any(), "duplicate key")
    require(not targets.duplicated(KEY).any() and not windows.duplicated(KEY).any(), "nonunique metadata")
    require(set(raw.seed)==set(seeds), "seed set")
    expected = set(zip(targets.cell,targets.target_id))
    require(expected==set(zip(windows.loc[windows.S,"cell"],windows.loc[windows.S,"target_id"])), "S mismatch")
    for _,g in raw.groupby("seed"):
        require(set(zip(g.cell,g.target_id))==expected, "incomplete coverage")
    cols = KEY+["target","valid_cycle_index","base_id","Q","delta","base"]
    a = targets[cols].merge(windows[KEY+["target","lag1","start","Q","C","D"]],
                              on=KEY,validate="one_to_one",suffixes=("","_w"))
    require(len(a)==len(targets) and (a.target==a.target_w).all() and (a.base_id==a.lag1).all(), "lag1")
    require(a.C.all() and a.D.all(),"target quality")
    close(a.Q,a.Q_w)
    prev = windows[KEY+["Q","end","target","C","D"]].rename(columns={
        "target_id":"base_id","target":"prev","Q":"last_q","C":"prev_C","D":"prev_D"})
    a = a.merge(prev,on=["cell","base_id"],validate="one_to_one")
    require(len(a)==len(targets) and (a.target==a.prev+1).all() and (a.end<a.start).all(), "preceding key or time")
    require(a.prev_C.all() and a.prev_D.all() and (a.Q>0).all() and (a.last_q>0).all(),"invalid capacity")
    close(a.base,a.last_q)
    close(a.base+a.delta,a.Q)
    for f in folds:
        cell = f["test_cell"]
        v = a.loc[a.cell==cell].sort_values("target")
        counts = f["counts"]
        require(len(v)==counts["S"] and v.target.max()==counts["last_scored_registration"],cell)
        np.testing.assert_array_equal(v.valid_cycle_index,np.arange(1,len(v)+1))
        gaps = ~v.base_id.isin(v.target_id)
        require(gaps.sum()==counts["base_outside_S"] and gaps.iloc[1:].sum()==counts["post_gap"],"gap count")
    df = raw.merge(a[cols].rename(columns={"base":"recorded_base","Q":"measured"}),
                   on=KEY,validate="many_to_one")
    require(len(df)==len(raw) and np.isfinite(df.select_dtypes("number")).all().all(),"nonfinite / missing")
    close(df.base,df.pop("recorded_base"))
    close(df.base+df.predicted_delta,df.prediction)
    df["error"] = df.prediction-df.measured
    return df.sort_values(["cell","seed","target"]).reset_index(drop=True)


def metrics(g, col="prediction"):
    q = g.measured.to_numpy()
    err = g[col].to_numpy()-q
    total = np.sum((q-q.mean())**2)
    r2 = 1-np.dot(err,err)/total if np.ptp(q)>0 else np.nan
    return dict(RMSE_Ah=np.sqrt(np.mean(err**2)), MAE_Ah=np.mean(abs(err)),
                MAPE_percent=np.mean(abs(err/q))*100,R2=r2)


def summarize(df):
    by = pd.DataFrame([dict(cell=b,seed=s,n=len(g),**metrics(g))
                       for (b,s),g in df.groupby(["cell","seed"])])
    macro = by.groupby("seed")[METRICS].mean()
    if by.R2.isna().any():
        macro["R2"] = np.nan
    def describe(g):
        return {k+suffix:val for k in METRICS for suffix,val in
                [("_mean",g[k].mean(skipna=False)),("_sd",g[k].std(ddof=1,skipna=False))]}
    cells = []
    for b,g in by.groupby("cell"):
        unique = df[df.cell==b].drop_duplicates(KEY)
        row = dict(cell=b,n=len(unique),**describe(g))
        row["reference_RMSE_Ah"] = metrics(unique,"base")["RMSE_Ah"]
        row["gain_Ah"] = row["reference_RMSE_Ah"]-row["RMSE_Ah_mean"]
        cells.append(row)
    cells = pd.DataFrame(cells)
    ref = cells.reference_RMSE_Ah.mean()
    total = describe(macro)
    total.update(reference_RMSE_Ah=ref,improved_cells=int((cells.gain_Ah>0).sum()),
                 worst_cell=cells.loc[cells.RMSE_Ah_mean.idxmax(),"cell"],
                 relative_gain_percent=(100*(ref-total["RMSE_Ah_mean"])/ref if ref>0 else np.nan),
                 R2_undefined=bool(by.R2.isna().any()),relative_gain_undefined=bool(ref==0))
    return {"metrics_by_seed":by,"metrics_by_cell":cells,"macro_by_seed":macro.reset_index(),
            "summary":pd.DataFrame([total])}


def recompute(df, tables):
    """Separate scalar arithmetic from saved per-target values."""
    by = tables["metrics_by_seed"].set_index(["cell","seed"])
    cells = tables["metrics_by_cell"].set_index("cell")
    macro = tables["macro_by_seed"].set_index("seed")
    summary = tables["summary"].iloc[0]
    vals = {}
    refs = {}
    for (b,s),g in df.groupby(["cell","seed"]):
        q = list(g.measured)
        err = [p-y for p,y in zip(g.prediction,q)]
        variance = st.pvariance(q)
        mse = st.fmean(v*v for v in err)
        vals[b,s] = [math.sqrt(mse),st.fmean(map(abs,err)),
                     100*st.fmean(abs(v/y) for v,y in zip(err,q)),
                     1-mse/variance if variance else math.nan]
        refs[b] = math.sqrt(st.fmean((v-y)**2 for v,y in zip(g.base,q)))
        np.testing.assert_allclose(vals[b,s],by.loc[(b,s),METRICS].values,atol=1e-12,rtol=1e-10,equal_nan=True)
    for b in cells.index:
        close(refs[b],cells.loc[b,"reference_RMSE_Ah"])
    for j,name in enumerate(METRICS):
        averages = [st.fmean(vals[b,s][j] for b in cells.index) for s in macro.index]
        np.testing.assert_allclose(averages,macro[name],atol=1e-12,rtol=1e-10,equal_nan=True)
        for b,row in list(cells.iterrows())+[(None,summary)]:
            a = averages if b is None else [vals[b,s][j] for s in macro.index]
            sd = st.stdev(a) if all(map(math.isfinite,a)) else math.nan
            np.testing.assert_allclose([st.fmean(a),sd],[row[name+"_mean"],row[name+"_sd"]],
                                       atol=1e-12,rtol=1e-10,equal_nan=True)
    close(st.fmean(refs.values()),summary["reference_RMSE_Ah"])

