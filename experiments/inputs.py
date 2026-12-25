"""Read only pinned Window-R2 inner CALCE arrays."""
import csv, hashlib, json
from functools import lru_cache
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT/"inputs"
VERSION = "Window-R2 1.1"
LOCK = "27eaba6c6281720e1b0b7ae3b0779a34e1f674fd313b0c803be7ea4ca867944b"
CELLS = dict(zip(("CS2_35","CS2_36","CS2_37","CS2_38"),(820,897,970,952)))

def require(ok,message):
    if not ok:
        raise ValueError(message)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def save(path,obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,allow_nan=False,indent=2),encoding="utf8")
    tmp.replace(path)

def table(path,rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w",encoding="utf8",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)

@lru_cache(maxsize=1)
def manifest():
    path = DATA/"manifest.json"
    require(sha(path)==LOCK,"Unexpected data manifest")
    return read(path)["files"]

@lru_cache(maxsize=24)
def load(outer,val,role):
    require(outer in CELLS and val in CELLS and val!=outer and role in ("fit","val"),
            "Only distinct CALCE inner fit/val folds allowed")
    key = f"splits/inner/CALCE/test_{outer}/val_{val}/{role}.npz"
    path = DATA/key
    require(sha(path)==manifest()[key], "Input checksum failed: "+key)
    with np.load(path,allow_pickle=False) as data:
        a = {k:data[k] for k in ("X","cell","features","target_id","h","delta","capacity","base")}
    members = set(CELLS)-{outer,val} if role=="fit" else {val}
    n = sum(CELLS[c] for c in members)
    require(set(a["cell"])==members and a["X"].shape==(n,8,8),key)
    require(len(set(a["target_id"]))==n and np.isfinite(a["X"]).all(),key)
    require(a["features"].tolist()==[f"HI{i}" for i in range(1,8)]+["position_mask"],key)
    require(((a["h"]>=1)&(a["h"]<=8)).all(),key)
    np.testing.assert_array_equal(a["X"][:,:,7],np.arange(8)[None,:]>=8-a["h"][:,None])
    for k in ("capacity","base","delta"):
        require(a[k].shape==(n,) and np.isfinite(a[k]).all(),key)
    np.testing.assert_allclose(a["base"]+a["delta"],a["capacity"],atol=1e-12,rtol=0)
    for array in a.values():
        array.flags.writeable=False
    return a

def validate():
    manifest.cache_clear()
    load.cache_clear()
    require(sha(ROOT/"model.py")=="4af18c54ed495054b457cc7983a37aca84e16c3da5a7c826f8a5b58dc896d670",
            "Model differs from outer training")
    seen = {}
    for o in CELLS:
        for v in CELLS:
            if o==v:
                continue
            for role in ("fit","val"):
                a = load(o,v,role)
                for c in set(a["cell"]):
                    ids = set(a["target_id"][a["cell"]==c])
                    require(len(ids)==CELLS[c] and seen.setdefault(c,ids)==ids,"Inconsistent membership")
    n = len(set.union(*seen.values()))
    require(n==sum(CELLS.values())==3639,"Unexpected target count")
    return n
