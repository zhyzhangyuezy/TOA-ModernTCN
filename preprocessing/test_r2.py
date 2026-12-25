"""Recheck saved arrays, masks, raw provenance and causal boundaries."""
import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sources import HI, CELLS, read, require, digest
from history_r2 import replay, LAGS, VALUES
from splits import verify_arrays, scaler


def boundaries(records):
    g = records[records.cell == "CS2_35"].iloc[:14].copy().reset_index(drop=True)
    g.loc[:, HI] = np.arange(98).reshape(14,7)+1.
    g["C"] = g["D"] = True
    g["Q"] = 1.
    g["source"] = np.arange(14)
    g["file"] = "one"
    x = replay(g)
    for i in (0,1,7,8):
        require(x.at[i,"h"] == i and x.at[i,"mask"] == "0"*(8-i)+"1"*i, "Padding")
    a = g.copy()
    a.loc[1:4, ["HI3","HI4"]] = np.nan
    r = replay(a)
    require(r.at[3,"HI3_age"] == 3 and np.isnan(r.at[4,"HI4_value"])
            and not r.at[5,"P"] and r.at[6,"h"] == 1, "Fill cap or suffix")
    for ids in [[3],[3,4]]:
        a = g.copy()
        a.loc[ids,"D"] = False
        a.loc[ids,["Q",*HI]] = np.nan
        r = replay(a)
        require(not r.at[3,"S"] and not r.at[4,"P"] and r.at[3,"bridge"], "Bridge")
        if len(ids)==1:
            require(r.at[5,"any_bridge"] and r.at[5,"base_id"] == a.at[4,"target_id"], "Base")
        else:
            require(not r.at[5,"P"] and r.at[6,"h"] == 1, "Reset after two")
    for field, value in [("source",99),("start",g.at[3,"end"])]:
        a = g.copy()
        a.at[4,field] = value
        require(not replay(a).at[4,"P"], "Unverified gap")
    a = g.copy()
    a.loc[4:,"file"] = "two"
    a.loc[4:,"source"] -= 4
    require(replay(a).at[4,"S"], "Valid file change")


def check_history(d, r, events):
    np.testing.assert_array_equal(r.target_id, d.index)
    for h in HI:
        np.testing.assert_allclose(r[h],d[h], equal_nan=True)
    np.testing.assert_allclose(r.Q, d.Q, equal_nan=True)
    for b,g in d.groupby("cell"):
        ok = g.C & g.D
        prior = ok.shift(fill_value=False)
        legal = g.segment.eq(g.segment.shift())
        np.testing.assert_array_equal(g.V, ok & prior & legal)
        np.testing.assert_array_equal(g.S, g.P & g.V)
        np.testing.assert_array_equal(g.S, g.exclude.isna())
        np.testing.assert_array_equal(g.P, legal & g.D.shift(fill_value=False)
                                      & g[VALUES].notna().all(axis=1).shift(fill_value=False))
        np.testing.assert_allclose(g.base[g.P], g.Q.shift()[g.P])
        np.testing.assert_array_equal(g.base_id[g.P],g.target_id.shift()[g.P])
        p = g[g.P]
        require((g.end.shift()[g.P] < p.start).all(), b+" time")
        for i,k in enumerate(LAGS):
            arr = g.target_id.to_numpy()[p.target.to_numpy()-1-np.minimum(p.h.to_numpy(),8-i)]
            np.testing.assert_array_equal(arr,p[k])
        for h in HI:
            u = g[g[h+"_value"].notna()]
            if h == "HI7" and b.startswith("B"):
                ev = events[events.cell == b].set_index("source").loc[u.Rct_event]
                require(ev.usable.eq(True).all(), b+" impedance")
                np.testing.assert_array_equal(ev.available,u.Rct_available)
                np.testing.assert_allclose(ev.Rct,u.HI7_value)
                require((u.Rct_available<=u.start).all(), "Future EIS")
            else:
                src = g.loc[u[h+"_from"]]
                np.testing.assert_array_equal(src.segment,u.segment)
                np.testing.assert_allclose(u[h+"_value"],src[h])
                np.testing.assert_allclose(u[h+"_age"],u.target.to_numpy()-src.target.to_numpy())
                require(u[h+"_age"].between(0,3).all(), "Fill age")
        np.testing.assert_array_equal(g.HI3_from.fillna("-"),g.HI4_from.fillna("-"))
        # Corrupt the target and all later measurements without altering registration times.
        raw = r[r.cell==b].reset_index(drop=True)
        cut = int(g[g.S].target.iloc[len(g[g.S])//2])-1
        prefix = replay(raw.iloc[:cut+1])
        perturbed = raw.copy()
        perturbed.loc[cut:, ["Q", *HI]] = np.nan
        perturbed.loc[cut:, ["C","D"]] = False
        changed = replay(perturbed)
        for name in ["P","base","base_id","h","mask",*LAGS]:
            require(prefix.at[cut,name] == changed.at[cut,name], name+" leakage")
        np.testing.assert_allclose(prefix.iloc[:cut][VALUES],changed.iloc[:cut][VALUES],equal_nan=True)
        for segment in (prefix,changed):
            saved = g.iloc[cut]
            current = segment.iloc[cut]
            require(saved.base == current.base and saved.P == current.P, "Prefix decision mismatch")
            np.testing.assert_array_equal(saved[LAGS].to_numpy(),current[LAGS].to_numpy())
            orig = segment.set_index("target_id").loc[current[LAGS].tolist(),VALUES]
            np.testing.assert_allclose(orig.to_numpy(),g.loc[saved[LAGS].tolist(),VALUES].to_numpy())


def check_folds(d, folder):
    folds = read(folder/"folds.csv")
    require(len(folds)==64 and len(list(folder.rglob("*.npz")))==64, "Incomplete export")
    for ds,cells in CELLS.items():
        for test in cells:
            dev = [c for c in cells if c != test]
            for val in dev+[None]:
                fit = [c for c in dev if c != val]
                rows = folds[(folds.test==test)&(folds.val.fillna("")==(val or ""))]
                roles = {"fit": fit,"val":[val]} if val else {"refit":fit,"test":[test]}
                require(len(rows)==2 and set(rows.role)==set(roles), "Fold membership")
                fit_ids = d.loc[d.S & d.cell.isin(fit), LAGS].to_numpy().ravel()
                hist = d.loc[pd.unique(fit_ids)]
                stats = read((folder/rows.path.iloc[0]).parent/"scaler.csv")
                for h,s in zip(HI,stats.itertuples(), strict=True):
                    u = hist.drop_duplicates(h+"_from")
                    v = u[h+"_value"].to_numpy()
                    require(s.count == len(v) and h==s.feature, "Scaler source count")
                    np.testing.assert_allclose([s.mean,s.scale],[v.mean(),v.std() if v.std()>=1e-8 else 1.])
                for row in rows.itertuples():
                    require(row.members.split("|")==roles[row.role], "Foreign cell")
                    verify_arrays(folder/row.path,d,roles[row.role],stats)
                if val == dev[0]:
                    altered = d.copy()
                    altered.loc[~d.cell.isin(fit),VALUES] = -123.
                    pd.testing.assert_frame_equal(scaler(d,fit),scaler(altered,fit))


def audit(root, raw=None):
    from independent_checks import independent, ROOT
    d = read(root/"windows.csv").set_index("target_id", drop=False)
    records = read(root/"records.csv")
    boundaries(records)
    check_history(d, records, read(root/"nasa_events.csv"))
    targets = read(root/"targets.csv")
    np.testing.assert_array_equal(targets.target_id, d.index[d.S])
    check_folds(d,root/"splits")
    return independent(root, raw or ROOT/"data/raw/CALCE") + ["PASS  registration, raw features, standard pairs and residual bases",
            "PASS  prefix invariance, future perturbation and causal source ages",
            "PASS  padding, gaps, single bridge, consecutive failures and fill limits",
            "PASS  fold isolation, source-deduplicated scaling, 64 array round trips"]


if __name__ == "__main__":
    path = Path(sys.argv[1])
    info = json.loads((path/"manifest.json").read_text(encoding="utf8"))
    for name,sha in info["files"].items():
        require(digest(path/name)==sha, "Changed: "+name)
    print(*audit(path),sep="\n")
