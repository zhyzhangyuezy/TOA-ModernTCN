"""Rebuild raw records independently of the R1 window decisions."""
import sys
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from readers import (CELLS, HI, SOURCE_SHA, verify_sources, digest, channel,
                     read_nasa, excel_time)
from calce7 import CONFIG, convert, phase_arrays, ic_curve, crossing_time

def require(condition, msg):
    if not condition:
        raise ValueError(msg)


def read(path):
    return pd.read_csv(path, float_precision="round_trip", low_memory=False)


def save(data, path):
    data.to_csv(path, index=False, encoding="utf-8-sig", lineterminator="\r\n")


def charging(step, cc):
    # Count only distinct real measurements. Never count synthetic t=0.
    if not len(step):
        return "absent", step
    require(np.all(np.diff(step[:, 1]) >= 0), "Charge time reversal")
    dup = np.flatnonzero(np.diff(step[:, 1]) == 0)
    if len(dup):
        require(np.array_equal(step[dup, 3:10], step[dup+1, 3:10]), "Conflicting charge samples")
        step = np.delete(step, dup+1, axis=0)
    if len(step) < 3:
        return "short", step
    if (not np.isfinite(step[:, [1, 3, 6, 7]]).all() or step[0, 3] < 0
            or step[-1, 3] <= 0 or np.any(np.diff(step[:, 3]) <= 0)):
        return "invalid", step
    if cc:
        if not .49 <= np.median(step[:, 6]) <= .61 or step[:, 7].max() < 4.19:
            return "cc_limits", step
    elif not 4.175 <= np.median(step[:, 7]) <= 4.225 or not 0 < step[-1, 6] <= .055:
        return "cv_limits", step
    return "ok", step


def capacity(block, ir, dc):
    if not len(dc) or not len(ir):
        return np.nan, np.nan, "no_discharge" if not len(dc) else "no_reference"
    q = dc[-1, 9] - block[0, 9]
    dt = np.diff(dc[:, 1])
    if (len(dc) < 3 or not np.isfinite(dc[:, [1, 3, 6, 7, 9]]).all()
            or np.any(dt <= 0) or dc[0, 3] < 0):
        return q, np.nan, "bad_samples"
    q_int = -(np.dot(dt, dc[1:, 6] + dc[:-1, 6]) / 2 + dc[0, 6]*dc[0, 3])/3600
    tests = {
        "counter": (np.isfinite(block[:, 9]).all() and q > 0
                    and abs(block[0, 9] - ir[-1, 9]) <= 1e-6
                    and np.all(np.diff(block[:, 9]) >= -1e-7)),
        "current": -1.17 <= np.median(dc[:, 6]) <= -1.03,
        "cutoff": 2.65 <= dc[-1, 7] <= 2.71 and np.any(block[:, 4] > 7),
        "integral": abs(q - q_int) <= .0001,
    }
    return q, q_int, "|".join(k for k, passed in tests.items() if not passed) or "ok"


def calce_record(block, path):
    steps = block[:, 4]
    cc, cv, ir, dc = (block[steps == k] for k in (2, 4, 6, 7))
    require(len(cc) and np.all(np.diff(steps) >= 0), f"Ambiguous registration: {path}")
    cs, cc = charging(cc, True)
    vs, cv = charging(cv, False)
    q, qint, why = capacity(block, ir, dc)
    order = bool(len(cv) and len(dc) and cc[-1, 1] < cv[0, 1] and cv[-1, 1] < dc[0, 1])
    r = dict(dataset="CALCE", cell=path.parent.name, file=path.name,
             source=int(block[0, 5]), start=excel_time(cc[0, 2]), end=excel_time(block[-1, 2]),
             steps="-".join(map(str, np.unique(steps).astype(int))),
             cc_status=cs, cv_status=vs, cc_n=len(cc), cv_n=len(cv), discharge_n=len(dc),
             D=why == "ok", C=bool(cs == vs == "ok" and order),
             C_reason=f"cc={cs}|cv={vs}|order={int(order)}", D_reason=why,
             Q_raw=q, Q_check=qint, Q_diff=q-qint, Q=q if why == "ok" else np.nan,
             ic_reason="not_usable", dis_end_V=dc[-1, 7] if len(dc) else np.nan)
    if not r["D"]:
        return r
    rows = convert(block)
    if cs == "ok":
        phase = phase_arrays(rows, 2)
        r["HI1"] = phase["t"][-1]
        ic = ic_curve(phase, CONFIG["sg_window"], CONFIG["sg_order"], CONFIG["min_dv"])
        y = ic["smooth"]
        r.update(ic_points=len(y), ic_reason="insufficient_points")
        if len(y) and np.isfinite(y).all():
            j = int(np.argmax(y))
            v = ic["v"][j]
            r.update(HI3=y[j], HI4=v, endpoint=j in (0, len(y)-1),
                     edge7=min(j, len(y)-1-j) < 7, outside=not 3.7 <= v <= 4.15,
                     ic_reason="ok")
    if vs == "ok" and order:
        r["HI2"] = phase_arrays(rows, 4)["t"][-1]
    r["HI5"] = np.min(np.diff(dc[:, 7])/np.diff(dc[:, 1]))
    phase = phase_arrays(rows, 7)
    t, v = phase["t"], phase["v"]
    duration = crossing_time(t, v, 3.4) - crossing_time(t, v, 3.8)
    if duration > 0:
        r["HI6"] = duration
    if np.isfinite(ir[-1, 13]) and ir[-1, 13] > 0:
        r["HI7"] = ir[-1, 13]
    return r


def calce_cell(folder, cell, files):
    chunks = []
    for path in sorted((folder/cell).glob("*.xlsx")):
        a = channel(path)
        key = hashlib.sha256(a.tobytes()).hexdigest()
        chunks.append((a[0, 2], path, a, key))
    seen = {}
    last = -np.inf
    for start, path, a, key in sorted(chunks, key=lambda z: (z[0], z[1].name)):
        files.append(dict(dataset="CALCE", cell=cell, file=path.name, sha256=digest(path),
                          duplicate=key in seen, duplicate_of=seen.get(key, ""), content_hash=key))
        if key in seen:
            continue
        seen[key] = path.name
        require(start > last, f"Overlapping files. Review required: {path}")
        last = a[-1, 2]
        for block in np.split(a, np.flatnonzero(np.diff(a[:, 5]))+1):
            yield calce_record(block, path)


def extract(calce, nasa):
    expected = verify_sources(calce, nasa)
    files, events, rows = [], [], []
    for dataset, cells in CELLS.items():
        for cell in cells:
            print("Extracting", cell, flush=True)
            stream = (calce_cell(calce, cell, files) if dataset == "CALCE"
                      else read_nasa(nasa, cell, files, events))
            for n, r in enumerate(stream, 1):
                if dataset == "NASA":
                    r["D"] = r.pop("label")
                    r["D_reason"] = r.pop("reason")
                    r["C"] = bool(r["n_charge"] == 1 and r.get("HI1", 0) > 0
                                  and r.get("HI2", 0) > 0)
                    r["C_reason"] = "ok" if r["C"] else "charge_count_or_no_valid_split"
                    if not r["C"]:
                        r.update(dict.fromkeys(HI[:4], np.nan))
                    if not r["D"]:
                        r.update(dict.fromkeys(HI, np.nan))
                r.update(target=n, target_id=f"{cell}-{n:05d}")
                rows.append(r)
    require({(r["cell"], r["file"]): r["sha256"] for r in files} == expected, "Raw files changed")
    data = pd.DataFrame(rows)
    require(not data.target_id.duplicated().any(), "Duplicate registration")
    require(not np.isinf(data[HI].to_numpy()).any(), "Infinite measurement")
    data["missing"] = data[HI].isna().apply(lambda row: "|".join(row.index[row]), axis=1)
    return data, pd.DataFrame(files), pd.DataFrame(events)
