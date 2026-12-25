"""CALCE attachment method, restricted to the project's seven health indicators.

Adapted from the provided extract_health_indicators.py (SHA-256 below).
Indexed numeric arrays are read via the project's validated Arbin parser.
"""
from datetime import datetime, timedelta
from pathlib import Path
from zipfile import ZipFile
import hashlib
import numpy as np

ORIGINAL_SHA256="40cb35e0cdec2b92d62e102ee62079edbcd533a882ff9ca83010d288f8c4347f"
CONFIG=dict(sg_window=15,sg_order=3,min_dv=1e-6,nominal_capacity=1.1)
COLUMNS={"Test_Time(s)":1,"Date_Time":2,"Step_Time(s)":3,"Step_Index":4,"Cycle_Index":5,
         "Current(A)":6,"Voltage(V)":7,"Discharge_Capacity(Ah)":9,"Internal_Resistance(Ohm)":13}

def as_time(value):
    if isinstance(value, datetime):
        return value
    if isinstance(value, (float, int)):
        return datetime(1899, 12, 30) + timedelta(days=float(value))
    return datetime.fromisoformat(str(value))


def phase_arrays(rows, step):
    """Order and deduplicate step samples, retaining the step origin.

    If the first sample is delayed, Step_Time identifies the start.
    Hold the first voltage and current back to that time.
    """
    selected = sorted((r for r in rows if int(r["Step_Index"]) == step),
                      key=lambda r: r["Test_Time(s)"])
    if not selected:
        return None
    t = np.array([r["Test_Time(s)"] for r in selected], dtype=float)
    v = np.array([r["Voltage(V)"] for r in selected], dtype=float)
    i = np.array([r["Current(A)"] for r in selected], dtype=float)
    valid = np.isfinite(t) & np.isfinite(v) & np.isfinite(i)
    t, v, i = t[valid], v[valid], i[valid]
    if not len(t):
        return None
    keep = np.r_[True, np.diff(t) > 0]
    t, v, i = t[keep], v[keep], i[keep]
    origin = float(selected[0]["Test_Time(s)"]) - float(selected[0]["Step_Time(s)"])
    t = t - origin
    if t[0] < -1e-6:
        raise ValueError("Inconsistent Step_Time and Test_Time")
    if t[0] > 1e-6:
        t, v, i = np.r_[0., t], np.r_[v[0], v], np.r_[i[0], i]
    else:
        t[0] = 0.
    return {"t": t, "v": v, "i": i, "origin": origin, "rows": selected}



def voltage_sg(voltage, values, window=15, order=3):
    """Batch the same centered Vandermonde fits as polynomial.polyfit."""
    if len(values)<window:
        return np.full(len(values),np.nan)
    sliding=np.lib.stride_tricks.sliding_window_view
    left=np.clip(np.arange(len(values))-window//2,0,len(values)-window)
    dx=sliding(voltage,window)[left]-voltage[:,None]
    x=dx/np.abs(dx).max(axis=1,keepdims=True)
    basis=np.stack([x**k for k in range(order+1)],axis=2)
    norm=np.linalg.norm(basis,axis=1)
    pinv=np.linalg.pinv(basis/norm[:,None,:],rcond=window*np.finfo(float).eps)
    return np.einsum("ij,ij->i",pinv[:,0,:],sliding(values,window)[left])/norm[:,0]


def ic_curve(cc, window, order, min_dv):
    """Compute Icc * dt / (3600 * dV) in Ah/V.

    Use median charging current and strictly increasing voltage points
    to avoid zero or negative voltage increments.
    """
    t, v = cc["t"], cc["v"]
    positive_current = cc["i"][cc["i"] > 0.1]
    if not len(positive_current):
        raise ValueError("No positive current in the CC phase")
    current = float(np.median(positive_current))
    indices = [0]
    for j in range(1, len(v)):
        if v[j] - v[indices[-1]] > min_dv:
            indices.append(j)
    t, v = t[indices], v[indices]
    if len(v) < 2:
        return {"v": np.array([]), "raw": np.array([]), "smooth": np.array([]),
                "removed_points": len(cc["v"]) - len(v)}
    raw = current * np.diff(t) / (3600 * np.diff(v))
    # Each difference is placed at the midpoint of its voltage interval.
    mid_v = (v[1:] + v[:-1]) / 2
    smooth = voltage_sg(mid_v, raw, window, order)
    return {"v": mid_v, "raw": raw, "smooth": smooth,
            "removed_points": len(cc["v"]) - len(v)}


def crossing_time(t, v, threshold):
    """Interpolate the first downward crossing of the threshold."""
    for j in range(1, len(v)):
        if v[j - 1] >= threshold and v[j] <= threshold and v[j] < v[j - 1]:
            fraction = (v[j - 1] - threshold) / (v[j - 1] - v[j])
            return float(t[j - 1] + fraction * (t[j] - t[j - 1]))
    return float("nan")



def extract_cycle(rows, source, source_cycle, config):
    rows.sort(key=lambda r: r["Test_Time(s)"])
    start = as_time(rows[0]["Date_Time"]).isoformat(timespec="microseconds")
    result = {"battery": Path(source).parent.name, "source_file": Path(source).name,
              "source_cycle": source_cycle, "start_time": start,
              "exclusion_reason": "", "quality_flags": ""}
    cc = phase_arrays(rows, 2)
    cv = phase_arrays(rows, 4)
    dc = phase_arrays(rows, 7)
    reasons = []
    if cc is None or cv is None or dc is None:
        reasons.append("missing_cc_cv_or_discharge")
    else:
        if not (cc["origin"] < cv["origin"] < dc["origin"]):
            reasons.append("incorrect_phase_order")
        if np.max(cc["v"]) < 4.19:
            reasons.append("constant_current_charge_incomplete")
        if not (0 < cv["i"][-1] <= .055):
            reasons.append("constant_voltage_charge_incomplete")
        if len(dc["rows"]) < 2 or dc["v"][-1] > 2.71:
            reasons.append("discharge_incomplete")
    if reasons:
        result["exclusion_reason"] = ";".join(reasons)
        return result, None
    # Subtract the starting value of the cumulative discharge counter.
    capacity = (float(dc["rows"][-1]["Discharge_Capacity(Ah)"])
                - float(rows[0]["Discharge_Capacity(Ah)"]))
    if capacity <= 0 or not np.isfinite(capacity):
        result["exclusion_reason"] = "nonpositive_discharge_capacity"
        return result, None
    flags = []
    ic = ic_curve(cc, config["sg_window"], config["sg_order"], config["min_dv"])
    smooth = ic["smooth"]

    if len(smooth) and np.isfinite(smooth).all():
        peak=int(np.argmax(smooth))
        height,volt=float(smooth[peak]),float(ic["v"][peak])
        if peak==0 or peak==len(smooth)-1:
            flags.append("endpoint")
        if min(peak,len(smooth)-1-peak)<7:
            flags.append("edge7")
        if not 3.7<=volt<=4.15:
            flags.append("outside_legacy_range")
    else:
        height=volt=np.nan
        flags.append("insufficient_points_for_sg")
    if ic["removed_points"]:
        flags.append(f"ic_removed_voltage_points={ic['removed_points']}")
    # Use all genuine step-7 samples. Never include the synthetic t=0 in HI5.
    t=np.asarray([r["Test_Time(s)"] for r in dc["rows"]],float)
    v=np.asarray([r["Voltage(V)"] for r in dc["rows"]],float)
    slope=np.nan
    if len(t)>=3 and np.isfinite(t).all() and np.isfinite(v).all() and (np.diff(t)>0).all():
        slope=np.min(np.diff(v)/np.diff(t))
    else:
        flags.append("discharge_time_invalid")
    duration=crossing_time(dc["t"],dc["v"],3.4)-crossing_time(dc["t"],dc["v"],3.8)
    if not duration>0:
        duration=np.nan
        flags.append("missing_voltage_crossing")
    ir=[r for r in rows if r["Step_Index"]==6]
    resistance=float(ir[-1]["Internal_Resistance(Ohm)"]) if ir else np.nan
    if not (np.isfinite(resistance) and resistance>0):
        resistance=np.nan
        flags.append("missing_resistance")
    for key,phase in [("cc",cc),("cv",cv)]:
        if len(phase["rows"])==1:
            flags.append(key+"_single")
    result.update(capacity_ah=capacity,SOH=capacity/config["nominal_capacity"],
                  HI1=cc["t"][-1],HI2=cv["t"][-1],HI3=height,HI4=volt,
                  HI5=slope,HI6=duration,HI7=resistance,
                  ic_points=len(smooth),quality_flags=";".join(flags))
    return result,ic


def worksheet_digest(path):
    """Deduplicate channel data independently of workbook metadata."""
    import posixpath
    import xml.etree.ElementTree as ET
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    with ZipFile(path) as z:
        workbook = ET.fromstring(z.read("xl/workbook.xml"))
        rels = {r.attrib["Id"]: r.attrib["Target"]
                for r in ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))}
        sheet = next(s for s in workbook.find(ns + "sheets")
                     if s.attrib["name"].startswith("Channel_"))
        target = rels[sheet.attrib[
            "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"]]
        member = (target.lstrip("/") if target.startswith("/") else
                  posixpath.normpath(posixpath.join("xl", target)))
        digest = hashlib.sha256()
        with z.open(member) as stream:
            while chunk := stream.read(1024 * 1024):
                digest.update(chunk)
        return digest.hexdigest()



def convert(block):
    arrays=[block[:,i].tolist() for i in COLUMNS.values()]
    return [dict(zip(COLUMNS,row)) for row in zip(*arrays)]
