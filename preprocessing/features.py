"""Extract features from a single completed event."""
import numpy as np
from scipy.signal import savgol_filter, find_peaks

HI = [f"HI{i}" for i in range(1, 8)]


def crossing(t, v, level, up=True):
    mask = ((v[:-1] < level) & (v[1:] >= level) if up else
            (v[:-1] > level) & (v[1:] <= level))
    if not mask.any():
        return np.nan
    i = mask.argmax()
    return t[i] + (t[i+1] - t[i]) * (level - v[i]) / (v[i+1] - v[i])


def peak(v, q, reference):
    result = dict(ic_reason="short", HI3=np.nan, HI4=np.nan, upper_V=4.15)
    if len(v) < 2 or len(v) != len(q):
        return result
    if not np.isfinite(v).all() or not np.isfinite(q).all() or (np.diff(q) < -1e-7).any():
        return dict(result, ic_reason="invalid_voltage_or_counter")
    lo = max(reference, np.ceil(v[0] * 1000) / 1000)
    hi = result["upper_V"]
    n = len(np.unique(v[(v >= lo) & (v <= hi)]))
    size = int(round((hi - lo) * 1000)) + 1
    result.update(start_V=v[0], end_V=v[-1], lower_V=lo, levels=n, grid_n=max(size, 0))
    if lo >= hi or v.max() < hi:
        return dict(result, ic_reason="range")
    if n < 50:
        return dict(result, ic_reason="levels")
    if size < 33:
        return dict(result, ic_reason="narrow")
    grid = np.linspace(lo, hi, size)
    # Use first rising crossings and interpolate between the original samples.
    left = np.flatnonzero(np.diff(np.maximum.accumulate(v)) > 0)
    k = left[np.searchsorted(v[left+1], grid)]
    qi = q[k] + (q[k+1] - q[k]) * (grid - v[k]) / (v[k+1] - v[k])
    if grid[0] == v[0]:
        qi[0] = q[0]
    derivative = np.gradient(savgol_filter(qi, 31, 3, mode="interp"), grid)
    peaks = find_peaks(derivative)[0]
    peaks = peaks[derivative[peaks] > 0]
    if not peaks.size:
        return dict(result, ic_reason="no_peak")
    j = peaks[derivative[peaks].argmax()]
    margin = min(j, len(grid) - 1 - j)
    return dict(result, ic_reason="ok", HI3=derivative[j], HI4=grid[j],
                margin_mV=margin, near_edge=margin < 15)


def discharge(t, v):
    if (len(t) < 3 or not np.isfinite(t).all() or not np.isfinite(v).all()
            or (np.diff(t) <= 0).any()):
        return dict(dis_reason="short_or_invalid")
    duration = crossing(t, v, 3.4, False) - crossing(t, v, 3.8, False)
    return dict(HI5=np.min(np.diff(v) / np.diff(t)),
                HI6=duration if duration > 0 else np.nan,
                dis_reason="ok" if duration > 0 else "voltage_crossing")


def sections(data, charge):
    t, v, i = [np.asarray(data[key], float).reshape(-1)
               for key in ("Time", "Voltage_measured", "Current_measured")]
    good = (np.isfinite(t) & np.isfinite(v) & np.isfinite(i) & (v > 0) & (v <= 4.5)
            & ((i > .02) if charge else (i < -.02)))
    k = np.flatnonzero(good)
    breaks = np.flatnonzero((np.diff(k) > 1) | (np.diff(t[k]) <= 0)) + 1
    for part in np.split(k, breaks):
        if len(part) >= 6:
            yield t[part], v[part], i[part]
