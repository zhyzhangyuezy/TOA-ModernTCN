"""Read the completed Window-R2 formal run from a downstream project."""
from pathlib import Path
import csv
import hashlib
import json

from inputs import LOCK, CELLS, VERSION, sha
from settings import TRAIN, SCREEN, EXTRA
import os
HERE = Path(__file__).resolve().parent

def formal_folder():
    local = HERE / "runs/formal"
    selected = local if local.exists() else HERE.parent / "parameters/calce"
    return Path(os.environ.get("TOA_FORMAL", selected)).resolve()


def read_parameters(folder):
    root=Path(folder)
    if not (root/"handoff.json").is_file():
        raise ValueError(f"No formal search handoff in {root}. Complete the paired search first.")
    protocol=json.loads((root/"protocol.json").read_bytes())
    meta=json.loads((root/"final_info.json").read_text(encoding="utf8"))
    hand=json.loads((root/"handoff.json").read_text(encoding="utf8"))
    expected = hashlib.sha256(json.dumps(protocol,sort_keys=True,allow_nan=False).encode()).hexdigest()
    if (protocol.get("smoke") is not False or protocol.get("data")!=LOCK
            or protocol.get("training")!=TRAIN or protocol.get("epochs")!=TRAIN["epochs"]
            or protocol.get("screen")!=list(SCREEN) or protocol.get("extra")!=list(EXTRA)
            or protocol.get("code",{}).get("settings.py")!=sha(HERE/"settings.py")
            or protocol.get("code",{}).get("model.py")!=sha(HERE/"model.py")
            or expected!=meta["signature"]):
        raise ValueError("Search protocol does not match this project")
    if (meta["smoke"] or meta["pairs"]!=48 or meta["logical_scores"]!=10368
            or meta["reviewed"]!=288 or meta["budget"]!=108 or hand["manifest"]!=LOCK
            or hand["signature"]!=meta["signature"] or hand["training"]!=TRAIN or hand["version"]!=VERSION):
        raise ValueError("Expected a complete Window-R2 CALCE formal run")
    for name in ("handoff.json","selected.csv","fold_parameters.csv","winners.csv","paired.csv"):
        digest=hashlib.sha256((root/name).read_bytes()).hexdigest()
        if digest!=meta["outputs"][name] or (name!="handoff.json" and digest!=hand["files"][name]):
            raise ValueError("File changed: "+name)
    def rows(name):
        with (root/name).open(encoding="utf8",newline="") as f:
            return list(csv.DictReader(f))
    winners=rows("winners.csv")
    params=rows("fold_parameters.csv")
    selected=rows("selected.csv")
    if len(winners)!=96 or len(params)!=8 or len(selected)!=4:
        raise ValueError("Incomplete selection")
    output={}
    for outer in CELLS:
        for method in ("toa","random"):
            def matches(r):
                return r["outer"]==outer and r["method"]==method
            group=list(filter(matches,winners))
            if {int(r["search_seed"]) for r in group}!=set(range(101,1213,101)):
                raise ValueError("Wrong search seeds")
            winner=min(group,key=lambda r:(float(r["rmse"]),int(r["search_seed"])))
            row,=filter(matches,params)
            if method=="toa":
                primary,=filter(matches,selected)
                if primary!={k:v for k,v in row.items() if k!="groups"}:
                    raise ValueError("Inconsistent main selection")
            cfg={k:t(row[k]) for k,t in (("k1",int),("k2",int),("channels",int),("lr",float),("dropout",float))}
            cid=hashlib.sha256(json.dumps(cfg,sort_keys=True,allow_nan=False).encode()).hexdigest()
            if (cid!=row["config_id"] or cid!=winner["config_id"] or any(row[k]!=winner[k] for k in cfg) or row["signature"]!=meta["signature"]
                or row["R2_review_RMSE_Ah"]!=winner["rmse"] or row["search_seed"]!=winner["search_seed"]
                or row["groups"]!=("A,B,C" if method=="toa" else "D")):
                raise ValueError("Invalid selection")
            output[outer,method]=cfg
    return output


if __name__=="__main__":
    import sys
    path=Path(sys.argv[1]) if len(sys.argv)>1 else formal_folder()
    print("Validated parameter sets",len(read_parameters(path)))
