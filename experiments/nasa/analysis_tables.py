"""Audit NASA timestamps and compute macro scores from locked predictions."""
from datetime import datetime
import statistics as st
import math
import numpy as np
import pandas as pd
from engine import CELLS, TASKS, PLAN, GROUPS, checked, require, key

METRICS=["RMSE_Ah","MAE_Ah","MAPE_percent","R2"]
INDEX=["group","cell","profile","seed"]
ID=["cell","target_id"]
TIE_AH=1e-12


def csv(p):
    return pd.read_csv(p,float_precision="round_trip",keep_default_na=False)


def close(x,y):
    np.testing.assert_allclose(x,y,atol=1e-12,rtol=1e-10,equal_nan=True)


def registry():
    w=csv(checked("windows.csv")).query("dataset=='NASA'").set_index("target_id")
    a=csv(checked("targets.csv")).query("dataset=='NASA'").copy()
    ev=csv(checked("nasa_events.csv")).set_index(["cell","source"])
    require(len(w)==636 and w.index.is_unique and len(a)==a.target_id.nunique()==558,"registry")
    require(set(w[w.S].index)==set(a.target_id) and a.groupby("cell").size().to_dict()==CELLS,"S")
    for c,part in a.groupby("cell"):
        np.testing.assert_array_equal(part.sort_values("target").valid_cycle_index,range(1,len(part)+1))
        with np.load(checked(c+"_test.npz"),allow_pickle=False) as z:
            sub=part.set_index("target_id").loc[z["target_id"]]
            for col,field in [("Q","capacity"),("base","base"),("delta","delta")]:
                close(sub[col],z[field])
    # All raw registrations are retained, including those preceding gaps in S.
    raw=w.to_dict("index")
    events=ev.to_dict("index")
    for t in a.itertuples():
        q,b=raw[t.target_id],raw[t.base_id]
        require(q["lag1"]==q["base_id"]==t.base_id and q["cell"]==b["cell"]==t.cell and
                q["target"]==t.target==b["target"]+1 and b["end"]<q["start"],"base key")
        require(all(r["C"] and r["D"] for r in [q,b]) and t.Q>0,"conditions")
        close([t.Q,t.base+t.delta,t.base],[float(q["Q"]),t.Q,float(b["Q"])])
        for lag in range(1,9):
            h=raw[q["lag"+str(lag)]]
            require(h["cell"]==t.cell and h["target"]==t.target-min(lag,int(q["h"]))
                    and h["end"]<q["start"],"future history")
            event=int(h["HI7_from"].split("-EIS-")[1])
            r=events[t.cell,event]
            require(str(r["usable"])=="True" and r["previous_phase"]=="charge" and
                    event<h["source"] and datetime.fromisoformat(r["available"])<=datetime.fromisoformat(h["start"]),
                    "EIS availability")
            require(abs(float(r["Rct"])-float(h["HI7_value"]))<1e-12,"HI7 source")
    return a[ID+["base_id","valid_cycle_index","Q","base"]]


def align(pred,targets):
    require(len(pred)==49104 and not pred.duplicated(INDEX+["target_id"]).any(),"row count / duplicate")
    expected={key(t):int(t["test_n"]) for t in TASKS}
    require(pred.groupby(INDEX).size().to_dict()==expected,"task coverage")
    df=pred.merge(targets,on=ID,how="left",validate="many_to_one")
    require(np.isfinite(df[["Q","prediction","base"]]).all().all() and (df.Q>0).all(),"labels/keys")
    used=df.group.isin(["B","C"])
    close(df.loc[used,"base_used"].astype(float),df.loc[used,"base"])
    require((df.loc[~used,"base_used"]=="").all(),"unauthorized capacity")
    df["error"]=df.prediction-df.Q
    return df


def scores(frame):
    y=frame.Q.to_numpy(float)
    e=frame.prediction.to_numpy(float)-y
    ss=np.sum((y-y.mean())**2)
    return [np.sqrt(np.mean(e**2)),np.mean(abs(e)),100*np.mean(abs(e/y)),
            1-np.sum(e**2)/ss if np.ptp(y)>0 else np.nan]


def mean(df,cols):
    return df.groupby(cols,as_index=False)[METRICS].agg(lambda x:x.mean(skipna=False))


def report(df):
    by=pd.DataFrame([list(k)+[len(v)]+scores(v) for k,v in df.groupby(INDEX)],
                    columns=INDEX+["n"]+METRICS)
    require(len(by)==352,"task metrics")
    seeds=mean(by,["group","cell","seed"])
    macro=mean(seeds,["group","seed"])
    cells=mean(seeds,["group","cell"])
    profiles=mean(by,["group","profile"])
    summary=mean(macro,["group"]).set_index("group")
    for col in METRICS:
        summary[col+"_sd"]=macro.groupby("group")[col].agg(lambda x:x.std(ddof=1,skipna=False))
    summary.insert(0,"model",[PLAN["groups"][g]["model"] for g in summary.index])
    summary=summary.loc[list(GROUPS)]
    pairs=[]
    for frame,level in [(cells,"cell"),(profiles,"profile"),(summary.reset_index().assign(macro="macro"),"macro")]:
        wide=frame.pivot(index=level,columns="group",values="RMSE_Ah")
        for a,b in ("BC","AC","RC","GC","LC","AB"):
            for item,r in wide.iterrows():
                diff=r[a]-r[b]
                pairs.append(dict(pair=a+"-"+b,level=level,item=item,difference_Ah=diff,
                                  gain_percent=100*diff/r[a] if r[a]>0 else np.nan))
    matched=by[by.group.isin(list("ABC"))].pivot(index=INDEX[1:],columns="group",values="RMSE_Ah")
    matched["B_minus_C"]=matched.B-matched.C
    matched["A_minus_B"]=matched.A-matched.B
    comparisons=pd.DataFrame(pairs)
    directions=[]
    for pair,part in comparisons.groupby("pair",sort=False):
        counts={"pair":pair}
        for level in ("cell","profile"):
            d=part.loc[part.level==level,"difference_Ah"]
            counts[level+"_improved"]=int((d>TIE_AH).sum())
            counts[level+"_tied"]=int((d.abs()<=TIE_AH).sum())
            counts[level+"_worse"]=int((d < -TIE_AH).sum())
        directions.append(counts)
    return dict(metrics_by_task=by,cell_by_seed=seeds,macro_by_seed=macro,by_cell=cells,by_profile=profiles,
                table9=summary.reset_index(),comparisons=comparisons,paired=matched.reset_index(),
                directions=pd.DataFrame(directions))


def check_table(folder,name,keys,expected):
    """Keep seed 'NA' literal. Reject extra rows, missing keys and unexpected blanks."""
    table=pd.read_csv(folder/(name+".csv"),dtype=str,keep_default_na=False)
    require(set(table)==set(keys)|set(next(iter(expected.values()))),name+" columns")
    actual={}
    for row in table.to_dict("records"):
        k=tuple(row.pop(field) for field in keys)
        require(k not in actual,f"{name} duplicate {k}")
        actual[k]=row
    require(actual.keys()==expected.keys(),name+" key coverage")
    for k,fields in expected.items():
        for field,want in fields.items():
            got=actual[k][field]
            if isinstance(want,str):
                ok=got==want
            elif math.isnan(want):
                ok=got==""
            else:
                ok=(got!="" and math.isfinite(float(got)) and
                    math.isclose(float(got),want,rel_tol=1e-10,abs_tol=1e-12))
            require(ok,f"{name} {k} {field}: {got!r} vs {want!r}")


def verify(df,folder):
    """Rebuild all summaries directly from individual forecasts using scalar arithmetic."""
    expected={key(t):int(t["test_n"]) for t in TASKS}
    require(df.groupby(INDEX).size().to_dict()==expected and len(df)==sum(expected.values()),
            "score task coverage")
    require(not df.duplicated(INDEX+["target_id"]).any(),"duplicate forecast")
    close(df.prediction-df.Q,df.error)
    vals={}
    for k,r in df.groupby(INDEX):
        q=list(r.Q)
        err=[p-y for p,y in zip(r.prediction,q)]
        mse=st.fmean(v*v for v in err)
        var=st.pvariance(q)
        vals[k]=[math.sqrt(mse),st.fmean(map(abs,err)),100*st.fmean(abs(e/y) for e,y in zip(err,q)),
                 1-mse/var if var else math.nan]
    check_table(folder,"metrics_by_task",INDEX,
                {k:dict(zip(METRICS,v),n=expected[k]) for k,v in vals.items()})

    # The balanced design allows direct averaging of task scores for each subset.
    def aggregate(indices):
        bins={}
        for k,v in vals.items():
            bins.setdefault(tuple(k[i] for i in indices),[]).append(v)
        return {k:dict(zip(METRICS,map(st.fmean,zip(*rows)))) for k,rows in bins.items()}

    cells=aggregate((0,1))
    profiles=aggregate((0,2))
    macro=aggregate((0,3))
    check_table(folder,"cell_by_seed",["group","cell","seed"],aggregate((0,1,3)))
    check_table(folder,"by_cell",["group","cell"],cells)
    check_table(folder,"by_profile",["group","profile"],profiles)
    check_table(folder,"macro_by_seed",["group","seed"],macro)
    summary=aggregate((0,))
    for g in GROUPS:
        rows=[v for (group,_),v in macro.items() if group==g]
        require(len(rows)==(1 if g in "RG" else 5),"seed count")
        summary[g,]["model"]=PLAN["groups"][g]["model"]
        for m in METRICS:
            x=[v[m] for v in rows]
            summary[g,][m+"_sd"]=st.stdev(x) if len(x)>1 and all(map(math.isfinite,x)) else math.nan
    check_table(folder,"table9",["group"],summary)

    matched={}
    for g,*rest in vals:
        if g=="A":
            x,y,z=[vals[(group,*rest)][0] for group in "ABC"]
            matched[tuple(rest)]=dict(A=x,B=y,C=z,B_minus_C=y-z,A_minus_B=x-y)
    check_table(folder,"paired",INDEX[1:],matched)

    comparisons={}
    counts={}
    for pair in ("B-C","A-C","R-C","G-C","L-C","A-B"):
        left,right=pair.split("-")
        count={}
        for level,values in (("cell",cells),("profile",profiles),("macro",summary)):
            diffs=[]
            for k,row in values.items():
                if k[0]!=left:
                    continue
                baseline=row["RMSE_Ah"]
                d=baseline-values[(right,*k[1:])]["RMSE_Ah"]
                diffs.append(d)
                item=k[1] if len(k)>1 else "macro"
                comparisons[pair,level,item]=dict(difference_Ah=d,
                    gain_percent=100*d/baseline if baseline else math.nan)
            if level!="macro":
                require(len(diffs)==4,level+" coverage")
                count[level+"_improved"]=sum(v>TIE_AH for v in diffs)
                count[level+"_worse"]=sum(v < -TIE_AH for v in diffs)
                count[level+"_tied"]=4-count[level+"_improved"]-count[level+"_worse"]
        counts[pair,]=count
    check_table(folder,"comparisons",["pair","level","item"],comparisons)
    check_table(folder,"directions",["pair"],counts)

