"""Standard targets only. Separate inner selection and outer evaluation roots."""
import numpy as np
import pandas as pd
from sources import CELLS, HI, save, require
from history_r2 import LENGTH, FEATURES, LAGS, VALUES


def scaler(d, fit):
    rows = d.loc[d.S & d.cell.isin(fit), LAGS].to_numpy().ravel()
    hist = d.loc[pd.unique(rows)]
    require(set(hist.cell) == set(fit), "Fit membership mismatch")
    stats = []
    for h in HI:
        sources = hist[[h+"_from", h+"_value"]]
        require(sources[h+"_from"].ne("").all() and
                sources.groupby(h+"_from")[h+"_value"].nunique().eq(1).all(),
                "Ambiguous source "+h)
        values = sources.drop_duplicates(h+"_from")[h+"_value"].to_numpy(float)
        require(len(values) and np.isfinite(values).all(), "Missing fit observations")
        sd = values.std(ddof=0)
        stats.append(dict(feature=h, count=len(values), mean=values.mean(), sd=sd,
                          scale=sd if sd >= 1e-8 else 1., constant=sd < 1e-8))
    return pd.DataFrame(stats)


def arrays(d, members, stats):
    targets = d[d.S & d.cell.isin(members)]
    require(set(targets.cell) == set(members), "Empty split")
    ids = targets[LAGS].to_numpy().ravel()
    raw = d.loc[ids, VALUES].to_numpy(float).reshape(len(targets), LENGTH, len(HI))
    x = (raw-stats["mean"].to_numpy())/stats.scale.to_numpy()
    mask = np.arange(LENGTH)[None, :] >= LENGTH-targets.h.to_numpy()[:, None]
    x = np.concatenate([x, mask[:, :, None]], axis=2)
    require(np.isfinite(x).all(), "Nonfinite X")
    return dict(X=x, capacity=targets.Q.to_numpy(float), delta=targets.delta.to_numpy(float),
                base=targets.base.to_numpy(float), target_id=targets.target_id.to_numpy(str),
                cell=targets.cell.to_numpy(str), features=np.asarray(FEATURES),
                tail=targets["tail"].to_numpy(bool), h=targets.h.to_numpy(int))


def verify_arrays(path, d, members, stats):
    # Invert scaling and reconstruct the lag positions independently of the export order.
    t = d[d.cell.isin(members) & d.S]
    with np.load(path, allow_pickle=False) as z:
        x = z["X"]
        require(x.shape == (len(t), LENGTH, len(FEATURES)), str(path))
        np.testing.assert_array_equal(z["features"], FEATURES)
        for k in ("target_id","h","cell","tail"):
            np.testing.assert_array_equal(z[k], t[k])
        np.testing.assert_array_equal(z["capacity"], t.Q)
        np.testing.assert_array_equal(z["base"], d.loc[t.base_id, "Q"])
        np.testing.assert_allclose(z["base"]+z["delta"], z["capacity"], atol=1e-12, rtol=0)
        raw = x[:, :, :7]*stats.scale.to_numpy()+stats["mean"].to_numpy()
        pos = d.index.get_indexer(t.index)
        for j in range(LENGTH):
            lag = LENGTH-j
            origins = pos-np.minimum(t.h.to_numpy(), lag)
            np.testing.assert_array_equal(x[:, j, 7], t.h >= lag)
            np.testing.assert_allclose(raw[:, j], d.iloc[origins][VALUES].to_numpy(float),
                                       atol=1e-10, rtol=1e-12)


def export(d, root):
    log, stats_all = [], []
    for ds, cells in CELLS.items():
        for test in cells:
            dev = [c for c in cells if c != test]
            for val in dev + [None]:
                fit = [c for c in dev if c != val]
                stage = "inner" if val else "outer"
                path = root/stage/ds/("test_"+test)
                if val:
                    path = path/("val_"+val)
                path.mkdir(parents=True, exist_ok=False)
                roles = {"fit":fit, "val":[val]} if val else {"refit":fit, "test":[test]}
                stats = scaler(d, fit)
                save(stats, path/"scaler.csv")
                stats_all.append(stats.assign(dataset=ds, test=test, val=val, stage=stage))
                for role, members in roles.items():
                    z = arrays(d, members, stats)
                    f = path/(role+".npz")
                    np.savez_compressed(f, **z)
                    verify_arrays(f, d, members, stats)
                    log.append(dict(stage=stage, dataset=ds, test=test, val=val, role=role,
                                    members="|".join(members), n=len(z["X"]),
                                    path=f.relative_to(root).as_posix()))
    save(pd.DataFrame(log), root/"folds.csv")
    save(pd.concat(stats_all), root/"scalers.csv")
    return len(log)
