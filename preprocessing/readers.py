"""Read the study cells and retain source identifiers."""
from datetime import datetime, timedelta
from pathlib import Path
import hashlib
import re
from xml.etree import ElementTree as et
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.io import loadmat

from features import HI, crossing, discharge, peak, sections

CELLS = {"CALCE": ["CS2_35", "CS2_36", "CS2_37", "CS2_38"],
         "NASA": ["B0005", "B0006", "B0007", "B0018"]}
SOURCE_LIST = Path(__file__).resolve().parent / "raw_A1.csv"
SOURCE_SHA = "c5b7ebb6bffd9e128a47f762db24be25cdc0e09d12220a85b414e9deb51c250d"
INTEGRAL_LIMIT_AH = 1e-4


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify_sources(calce, nasa):
    """Check against the original file inventory before reading any cycles."""
    if digest(SOURCE_LIST) != SOURCE_SHA:
        raise ValueError("Unexpected checksum for raw_A1.csv")
    expected = {(r.cell, r.file): r.sha256 for r in pd.read_csv(SOURCE_LIST).itertuples()}
    actual = {(c, p.name): p for c in CELLS["CALCE"] for p in (calce/c).glob("*.xlsx")}
    actual.update({(c, c+".mat"): nasa/(c+".mat") for c in CELLS["NASA"]
                   if (nasa/(c+".mat")).is_file()})
    problems = [f"Missing {c}/{f}" for c, f in sorted(expected.keys()-actual.keys())]
    problems += [f"Unexpected {c}/{f}" for c, f in sorted(actual.keys()-expected.keys())]
    if not problems:
        problems = [f"SHA-256 mismatch for {path}" for k, path in actual.items()
                    if digest(path) != expected[k]]
    if problems:
        raise ValueError("Raw data check failed. " + ", ".join(problems))
    return expected


def channel(path):
    """Read and validate the numerical channel sheet in the original Arbin XLSX file."""
    with ZipFile(path) as z:
        sheets = et.fromstring(z.read("xl/workbook.xml")).find("{*}sheets")
        sheet = sheets[1]
        rel = next(v for k, v in sheet.attrib.items() if k.endswith("}id"))
        target = next(e.get("Target") for e in et.fromstring(
            z.read("xl/_rels/workbook.xml.rels")) if e.get("Id") == rel)
        if not sheet.get("name").startswith("Channel") or not target.endswith("worksheets/sheet2.xml"):
            raise ValueError(f"{path}: unexpected channel sheet")
        labels = ["".join(si.itertext()) for si in et.fromstring(z.read("xl/sharedStrings.xml"))]
        header, body = z.read("xl/worksheets/sheet2.xml").split(b"</row>", 1)
        cols = [labels[int(x)] for x in re.findall(rb"<v>(\d+)</v>", header)]
        expected = ["Data_Point", "Test_Time(s)", "Date_Time", "Step_Time(s)", "Step_Index",
                    "Cycle_Index", "Current(A)", "Voltage(V)", "Charge_Capacity(Ah)",
                    "Discharge_Capacity(Ah)"]
        if cols[:10] != expected or cols[13] != "Internal_Resistance(Ohm)" or len(cols) != 17:
            raise ValueError(f"{path}: unexpected columns {cols}")
        n = body.count(b"</row>")
        vals = re.findall(rb"<v>([^<]+)</v>", body)
        if not n or len(vals) != 17 * n:
            raise ValueError(f"{path}: missing cells or blank rows")
        a = np.fromstring(b" ".join(vals), sep=" ").reshape(n, 17)
    if (not np.isfinite(a[:, :6]).all() or (np.diff(a[:, 0]) != 1).any()
            or (np.diff(a[:, 2]) < 0).any() or (np.diff(a[:, 5]) < 0).any()
            or (a[:, [0, 4, 5]] % 1 != 0).any()):
        raise ValueError(f"{path}: invalid sample order, timing, step or cycle")
    return a


def excel_time(value):
    return pd.to_datetime(value, unit="D", origin="1899-12-30").round("s").isoformat()


def duration_status(points, confirmed):
    if len(points) < 2:
        return "absent" if not len(points) else "single"
    if not confirmed:
        return "unconfirmed"
    times = points[:, [1, 3]]
    if (not np.isfinite(times).all() or (np.diff(times, axis=0) <= 0).any()
            or times[0, 1] < 0 or times[-1, 1] <= 0):
        return "invalid_time"
    return "ok"


def cycle(g, file):
    steps = g[:, 4].astype(int)
    ch, rest, cv, ir, d = [g[steps == s] for s in (2, 3, 4, 6, 7)]
    if (not len(ch) or (np.diff(steps) < 0).any() or steps.min() < 1 or steps.max() > 9):
        raise ValueError(f"{file}: unknown steps for cycle {g[0, 5]}")
    r = dict(dataset="CALCE", cell=file.parent.name, file=file.name, source=int(g[0, 5]),
             point_start=int(ch[0, 0]), point_end=int(g[-1, 0]), start=excel_time(ch[0, 2]),
             end=excel_time(g[-1, 2]), steps="-".join(map(str, np.unique(steps))),
             label=False, Q=np.nan, reason="no_discharge", ic_reason="charge_unconfirmed",
             cc_n=len(ch), cv_n=len(cv), discharge_n=len(d), closed=bool((steps > 7).any()))
    r.update(cc_status=duration_status(ch, len(rest)), cv_status=duration_status(cv, len(ir)),
             raw_HI1_s=ch[-1, 3], raw_HI2_s=cv[-1, 3] if len(cv) else np.nan,
             integral_alert=False)
    if len(rest):
        r.update(rest3_s=rest[-1, 3], upper_V=4.15)
    if r["cc_status"] == "ok":
        r.update(HI1=ch[-1, 3])
        r.update(peak(ch[:, 7], ch[:, 8], 3.70))
    elif r["cc_status"] in ("single", "invalid_time"):
        r["ic_reason"] = "charge_" + r["cc_status"]
    if r["cv_status"] == "ok":
        r["HI2"] = cv[-1, 3]
    if len(ir) and np.isfinite(ir[-1, 13]) and ir[-1, 13] > 0:
        r["HI7"] = ir[-1, 13]
    if not len(d):
        return r
    r.update(discharge(d[:, 1], d[:, 7]))
    q = d[-1, 9] - ir[-1, 9] if len(ir) else np.nan
    dt = np.diff(d[:, 1])
    reason = "ok"
    if len(d) < 2 or not np.isfinite(d[:, [1, 3, 6, 7, 9]]).all():
        reason = "invalid_samples"
    elif not np.isfinite(q) or q <= 0 or (np.diff(np.r_[ir[-1, 9], d[:, 9]]) < -1e-7).any():
        reason = "counter"
    elif (dt <= 0).any() or np.median(d[:, 6]) >= -.02:
        reason = "time_current"
    elif d[-1, 7] > 2.71 or not r["closed"]:
        reason = "incomplete"
    integral = -(np.sum(dt * (d[1:, 6] + d[:-1, 6]) / 2) + d[0, 6] * d[0, 3]) / 3600
    r.update(Q=q, reason=reason, label=reason == "ok", dis_end_V=d[-1, 7],
             integral_alert=bool(not np.isfinite(q-integral) or abs(q-integral) > INTEGRAL_LIMIT_AH),
             Q_check=integral, Q_diff=q-integral, dis_A=np.median(d[:, 6]))
    return r


def read_calce(folder, cell, files):
    chunks = []
    for path in sorted((folder / cell).glob("*.xlsx")):
        a = channel(path)
        meta = dict(dataset="CALCE", cell=cell, file=path.name, sha256=digest(path),
                    rows=len(a), content_hash=hashlib.sha256(a.tobytes()).hexdigest(),
                    start=a[0, 2], end=a[-1, 2])
        chunks.append((meta, path, a))
    if not chunks:
        raise FileNotFoundError(folder / cell)
    seen = {}
    last = -np.inf
    for meta, path, a in sorted(chunks, key=lambda item: (item[0]["start"], item[0]["file"])):
        key = meta["content_hash"]
        files.append(dict(meta, duplicate=key in seen, duplicate_of=seen.get(key, "")))
        if key in seen:
            continue
        seen[key] = path.name
        if meta["start"] <= last:
            raise ValueError(f"{path}: overlapping files")
        last = meta["end"]
        for g in np.split(a, np.flatnonzero(np.diff(a[:, 5])) + 1):
            yield cycle(g, path)


def timestamp(event):
    t = event["time"]
    return datetime(*map(int, t[:5])) + timedelta(seconds=float(t[5]))


def positive(value):
    x = np.asarray(value).ravel()
    if len(x) == 1 and np.isreal(x[0]) and np.isfinite(x[0]) and x[0].real > 0:
        return float(x[0].real)
    return np.nan


def event_end(data, now, following, context):
    times = np.asarray(data.get("Time", []), dtype=float).ravel()
    if (not times.size or not np.isfinite(times).all() or times.min() < 0
            or (following is not None and times.max() > (following-now).total_seconds())):
        raise ValueError(f"{context}: invalid sampling time or event overlap")
    # Non-increasing times split the series into contiguous valid segments.
    return now + timedelta(seconds=float(times.max()))


def read_nasa(folder, cell, files, events):
    path = folder / (cell + ".mat")
    raw = loadmat(str(path), simplify_cells=True)[cell]["cycle"]
    times = [timestamp(e) for e in raw]
    if times != sorted(times):
        raise ValueError(f"{path}: events out of order")
    phase = eis = None
    charges = []
    n = 0
    for j, e in enumerate(raw):
        typ, data = e["type"], e["data"]
        now = times[j]
        following = times[j+1] if j+1 < len(times) else None
        event = dict(cell=cell, file=path.name, source=j+1, kind=typ, start=now.isoformat())
        events.append(event)
        if typ == "impedance":
            value = positive(data.get("Rct", np.nan))
            valid = phase == "charge" and np.isfinite(value) and following is not None
            event.update(previous_phase=phase, Rct=value, usable=valid,
                         available=following.isoformat() if following else "")
            if valid:
                eis = (j+1, value, following, n)
            continue
        if typ not in ("charge", "discharge"):
            raise ValueError(f"{path}: unexpected event {j+1} {typ}")
        end = event_end(data, now, following, f"{path} {typ} event {j+1}")
        event["end"] = end.isoformat()
        phase = typ
        if typ == "charge":
            charges.append(j)
            continue
        q = positive(data.get("Capacity", np.nan))
        event.update(target=n+1)
        r = dict(dataset="NASA", cell=cell, file=path.name, source=j+1, start=now.isoformat(),
                 end=end.isoformat(), label=bool(np.isfinite(q)), Q=q, n_charge=len(charges),
                 integral_alert=False,
                 reason="ok" if np.isfinite(q) else "invalid_capacity", ic_reason="charge_count")
        if len(charges) == 1:
            r.update(charge_source=charges[0]+1, ic_reason="no_418_crossing")
            for t, v, i in sections(raw[charges[0]]["data"], True):
                stop = crossing(t, v, 4.18)
                if np.isfinite(stop):
                    r.update(HI1=stop-t[0], HI2=t[-1]-stop)
                    cq = np.r_[0, np.cumsum(np.diff(t) * (i[1:] + i[:-1]) / 7200)]
                    r.update(peak(v[t <= stop], cq[t <= stop], 3.90))
                    break
        part = max(sections(data, False), key=lambda s: len(s[0]), default=None)
        if part is not None:
            t, v, _ = part
            r.update(discharge(t, v))
            r.update(dis_end_V=v[-1], discharge_n=len(v))
        else:
            r["dis_reason"] = "no_segment"
        if eis:
            source, value, available, before = eis
            if source >= j+1 or available > now:
                raise ValueError(f"{cell}: EIS timing mismatch")
            r.update(HI7=value, Rct_event=source, Rct_available=available.isoformat(),
                     Rct_hours=(now-available).total_seconds()/3600, Rct_age=n-before)
        yield r
        charges.clear()
        n += 1
    files.append(dict(dataset="NASA", cell=cell, file=path.name, sha256=digest(path),
                      events=len(raw), discharges=n, duplicate=False))


def extract(calce, nasa):
    expected = verify_sources(calce, nasa)
    files, events, records = [], [], []
    for dataset, cells in CELLS.items():
        for cell in cells:
            print(f"Reading {cell}", flush=True)
            records.extend(read_calce(calce, cell, files) if dataset == "CALCE"
                           else read_nasa(nasa, cell, files, events))
    if {(f["cell"], f["file"]): f["sha256"] for f in files} != expected:
        raise ValueError("Source inventory or file checksum changed during reading")
    data = pd.DataFrame(records)
    data[HI] = data[HI].replace([np.inf, -np.inf], np.nan)
    if data.duplicated(["cell", "file", "source"]).any():
        raise ValueError("Duplicate source record")
    return data, pd.DataFrame(files), pd.DataFrame(events)
