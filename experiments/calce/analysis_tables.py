"""Post-lock scoring and paired comparisons. No training or model imports."""
import numpy as np
import pandas as pd
import scoring as sc
from scoring import close, require, METRICS


def history(hist):
    value = "rmse"
    pairs = hist.pivot(index=["outer","search_seed"],columns="method",values=value)
    require(len(pairs)==48 and np.isfinite(pairs[["random","toa"]]).all().all(),"unpaired history")
    pairs["random_minus_toa_Ah"] = pairs["random"]-pairs["toa"]
    stats = []
    for cell,d in pairs.random_minus_toa_Ah.groupby(level="outer"):
        require(len(d)==12,"paired search results")
        stats.append(dict(cell=cell,median_Ah=d.median(),iqr_Ah=d.quantile(.75)-d.quantile(.25),
                          toa_wins=(d>0).sum(),ties=(d==0).sum(),random_wins=(d<0).sum()))
    by = pd.DataFrame(stats)
    by.loc[len(by)] = {"cell":"cell_mean",**by.drop(columns="cell").mean().to_dict()}
    return {"R2_pairs":pairs.reset_index(),"R2_history":by}


def join(raw,t,w,main,folds,seeds):
    groups = set(raw.group)
    require(groups in [set("ABD"),set("AB"),{"D"}],"groups")
    frames = []
    for g in sorted(groups|{"C"}):
        if g=="C":
            pred = main.copy()
        else:
            pred = raw.loc[raw.group==g].drop(columns="group").copy()
            if g=="A":
                require(pred.base_used.isna().all(),"A used base")
                pred = pred.drop(columns="base_used").merge(t[sc.KEY+["base"]],on=sc.KEY,
                                                            how="left",validate="many_to_one")
            else:
                pred = pred.rename(columns={"base_used":"base"})
            # Derived only after predictions are locked, for the common registry audit.
            pred["predicted_delta"] = pred.prediction-pred.base
        df = sc.audit(pred,t,w,folds,seeds)
        df["group"] = g
        frames.append(df.drop(columns=["predicted_delta"]))
    return pd.concat(frames,ignore_index=True)


def compare(by,macro):
    data = pd.concat([by,macro.assign(cell="macro")],ignore_index=True)
    result,summary = [],[]
    for first,last in ["BC","AB","AC","DC"]:
        if first not in set(by.group):
            continue
        idx = ["cell","seed"]
        a,b = [data[data.group==g].set_index(idx).sort_index() for g in (first,last)]
        require(a.index.equals(b.index) and len(a)==25,"unmatched seeds")
        diff = (a[METRICS]-b[METRICS]).reset_index()
        diff["pair"] = first+"-"+last
        result.append(diff)
        means = diff.groupby("cell").RMSE_Ah.mean()
        for cell,part in diff.groupby("cell"):
            base = a.loc[cell,"RMSE_Ah"].mean()
            change = means[cell]
            summary.append(dict(pair=first+"-"+last,cell=cell,RMSE_diff_Ah=change,
                RMSE_diff_sd=part.RMSE_Ah.std(ddof=1),relative_gain_percent=100*change/base if base else np.nan,
                undefined_gain=bool(base==0),improved_cells=int((means.drop("macro")>0).sum()) if cell=="macro" else np.nan))
    return pd.concat(result,ignore_index=True),pd.DataFrame(summary)


def report(frames,c_seed,c_summary):
    tables = {}
    for group,df in frames.groupby("group"):
        for name,frame in sc.summarize(df).items():
            tables.setdefault(name,[]).append(frame.assign(group=group))
    tables = {name:pd.concat(items,ignore_index=True) for name,items in tables.items()}
    by,macro = tables["metrics_by_seed"],tables["macro_by_seed"]
    idx = ["cell","seed"]
    close(by[by.group=="C"].set_index(idx).sort_index()[METRICS],c_seed.set_index(idx).sort_index()[METRICS])
    total = tables["summary"]
    fields = [m+s for m in METRICS for s in ("_mean","_sd")]
    close(total[total.group=="C"][fields],c_summary[fields])
    tables["paired_by_seed"],tables["paired_summary"] = compare(by,macro)
    if "A" in set(total.group):
        tables["table8"] = total[total.group.isin(list("ABC"))][["group"]+fields]
    if "D" in set(total.group):
        tables["transfer"] = total[total.group.isin(list("CD"))][["group"]+fields]
    return tables


def recheck(frames,tables):
    names = ["metrics_by_seed","macro_by_seed","metrics_by_cell","summary"]
    for g,df in frames.groupby("group"):
        sc.recompute(df,{n:tables[n].loc[tables[n].group==g].copy() for n in names})
    by = tables["metrics_by_seed"]
    for r in tables["paired_summary"].itertuples():
        a,b = r.pair.split("-")
        part = by if r.cell=="macro" else by[by.cell==r.cell]
        m = part.pivot_table(index="seed",columns="group",values="RMSE_Ah",aggfunc="mean")
        close([r.RMSE_diff_Ah,r.RMSE_diff_sd],[(m[a]-m[b]).mean(),(m[a]-m[b]).std(ddof=1)])
        if m[a].mean()>0:
            close(r.relative_gain_percent,100*(m[a]-m[b]).mean()/m[a].mean())
