"""Causal history and standard-condition target membership."""
from collections import deque
from datetime import datetime
import numpy as np
import pandas as pd
from sources import HI, require

LENGTH = 8
LIMIT = 3
LAGS = [f"lag{k}" for k in range(LENGTH, 0, -1)]
VALUES = [h+"_value" for h in HI]
FEATURES = HI + ["position_mask"]


def replay(group):
    """Process one cell. Each decision precedes observation of its target."""
    rows, memory = [], {}
    hist = deque(maxlen=LENGTH)
    previous = None
    segment = 0
    failures = 0
    eis_floor = 0
    for n, row in enumerate(group.to_dict("records"), 1):
        nasa = row["dataset"] == "NASA"
        now = datetime.fromisoformat(row["start"])
        require(row["target_id"] == f"{row['cell']}-{n:05d}" and row["target"] == n,
                "Registration order changed")
        reset = ""
        cross = False
        hours = np.nan
        if previous is None:
            reset = "first"
        else:
            require(row["cell"] == previous["cell"], "Mixed cells")
            cross = previous["file"] != row["file"]
            hours = (now-datetime.fromisoformat(previous["end"])).total_seconds()/3600
            if hours <= 0:
                reset = "time"
            elif not nasa and not cross and row["source"] != previous["source"] + 1:
                reset = "gap"
            elif failures >= 2:
                reset = "repeated_invalid"
        if reset:
            hist.clear()
            memory.clear()
            segment += 1
            if previous is not None and nasa:
                eis_floor = previous["source"]
            if reset != "repeated_invalid":
                failures = 0
        h = len(hist)
        ready = bool(not reset and previous["D"] and h)
        missing = reset or ("invalid_base" if not previous["D"] else
                            "incomplete_vector" if not h else "")
        info = dict(N=n > 1, segment=segment, reset=reset, hours=hours, cross_file=cross,
                    long_pause=hours > 24, h=h, P=ready, skip=missing,
                    mask="0"*(LENGTH-h)+"1"*h, base=np.nan, base_id="",
                    any_bridge=False, any_fill=False, crosses_file=False, crosses_pause=False,
                    decision_rct_hours=np.nan)
        if ready:
            ids = [r["target_id"] for r in hist]
            require(ids[-1] == previous["target_id"], "Stale residual base")
            info.update(zip(LAGS, [ids[0]]*(LENGTH-h)+ids))
            info.update(base=previous["Q"], base_id=ids[-1],
                        any_bridge=any(r["bridge"] for r in hist),
                        any_fill=any(r["filled"] for r in hist),
                        crosses_file=cross or any(r["cross_file"] for r in list(hist)[1:]),
                        crosses_pause=hours > 24 or any(r["long_pause"] for r in list(hist)[1:]))
            if nasa:
                info["decision_rct_hours"] = max(
                    (now-datetime.fromisoformat(r["Rct_available"])).total_seconds()/3600
                    for r in hist)
        # Only now settle the current registration and update the next history.
        require(datetime.fromisoformat(row["end"]) >= now, "Negative event length")
        require(bool(row["D"]) == bool(np.isfinite(row["Q"]) and row["Q"] > 0),
                "Unverified capacity")
        comparable = bool(not reset and previous["C"] and previous["D"] and row["C"] and row["D"])
        failures = 0 if row["D"] else failures+1
        bridge = failures == 1 and bool(hist)
        info.update(V=comparable, S=ready and comparable, bridge=bridge,
                    filled=False, tail=n > 3*len(group)//4)
        reason = [missing] if missing else []
        if previous and not previous["C"]:
            reason.append("prior_charge")
        if not row["C"]:
            reason.append("current_charge")
        if not row["D"]:
            reason.append("current_discharge")
        info["exclude"] = "|".join(reason)
        require(np.isfinite(row["HI3"]) == np.isfinite(row["HI4"]), "Unpaired IC")
        if failures >= 2:
            memory.clear()
        for key in HI:
            value, src, age = np.nan, "", np.nan
            if nasa and key == "HI7":
                if row["D"] and np.isfinite(row[key]) and row["Rct_event"] > eis_floor:
                    require(row["Rct_event"] < row["source"] and
                            datetime.fromisoformat(row["Rct_available"]) <= now,
                            "Unavailable impedance")
                    value = row[key]
                    src = f"{row['cell']}-EIS-{int(row['Rct_event'])}"
                    age = row["Rct_age"]
            else:
                if row["D"] and np.isfinite(row[key]):
                    memory[key] = n, row["target_id"], row[key]
                if key in memory and n-memory[key][0] <= LIMIT and (row["D"] or bridge):
                    pos, src, value = memory[key]
                    age = n-pos
                    info["filled"] |= age > 0
            info.update({key+"_value": value, key+"_from": src, key+"_age": age})
        row.update(info)
        if all(np.isfinite(row[k]) for k in VALUES):
            hist.append(row)
        else:
            hist.clear()
        previous = row
        rows.append(row)
    return pd.DataFrame(rows)


def build(records):
    d = pd.concat([replay(g) for _, g in records.groupby("cell", sort=False)], ignore_index=True)
    d["valid_cycle_index"] = d.groupby("cell").S.cumsum().where(d.S).astype("Int64")
    d["delta"] = (d.Q-d.base).where(d.S)
    return d.set_index("target_id", drop=False)


def gap_stats(g, key):
    t = g.loc[g[key], "target"].to_numpy()
    require(len(t) > 0, "No samples for "+g.cell.iloc[0])
    gaps = np.diff(t)-1
    return {key+"_first": t[0], key+"_leading": t[0]-2, key+"_trailing": len(g)-t[-1],
            key+"_internal_gaps": (gaps > 0).sum(), key+"_max_internal": gaps.max(initial=0),
            key+"_internal_missing": gaps.sum()}


def report(d):
    summary = []
    for b, g in d.groupby("cell", sort=False):
        r = dict(cell=b, dataset=g.dataset.iloc[0], registered=len(g))
        r.update({k: int(g[k].sum()) for k in ["N","P","V","S"]})
        require(r["N"] and r["V"] and r["S"], "No standard samples: "+b)
        r.update(coverage=r["S"]/r["N"], utilization=r["S"]/r["V"],
                 tail_N=(g.N & g["tail"]).sum(), tail_S=(g.S & g["tail"]).sum(),
                 S_from_9=(g.S & (g.target >= 9)).sum(),
                 short_S=(g.S & (g.h < LENGTH)).sum(), bridge_S=(g.S & g.any_bridge).sum(),
                 fill_S=(g.S & g.any_fill).sum(), stale_S=(g.S & g.decision_rct_hours.gt(72)).sum(),
                 cross_S=(g.S & g.crosses_file).sum(), long_pause_S=(g.S & g.crosses_pause).sum())
        for k in ("P","S"):
            r.update(gap_stats(g,k))
        summary.append(r)
    return pd.DataFrame(summary)
