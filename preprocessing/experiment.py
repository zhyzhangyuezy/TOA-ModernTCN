"""Window-R2 standard-condition data preparation. No model training."""
import argparse
import json
import platform
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import scipy
from sources import (ROOT, HERE, SOURCE_SHA, extract, require, save, digest)
from history_r2 import build, report, FEATURES, LIMIT, LENGTH
from splits import export
from test_r2 import audit


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--calce", type=Path, default=ROOT/"data/raw/CALCE")
    cli.add_argument("--nasa", type=Path, default=ROOT/"data/raw/NASA")
    cli.add_argument("--out_dir", type=Path, default=ROOT/"data/processed")
    args = cli.parse_args()
    dest = args.out_dir.resolve()
    require(not dest.exists(), f"Output already exists: {dest}")
    print("Checking raw data and constructing standard-condition splits.", flush=True)
    records, files, events = extract(args.calce, args.nasa)
    d = build(records)
    cov = report(d)
    print(cov[["cell","registered","N","P","V","S","coverage"]].to_string(index=False), flush=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as scratch:
        run = Path(scratch)/"data"
        run.mkdir()
        for name, frame in {"records":records, "files":files, "nasa_events":events,
                            "coverage":cov, "windows":d,
                            "targets":d.loc[d.S, ["dataset","cell","target","target_id","file",
                                "source","start","end","base_id","base","Q","delta","h",
                                "valid_cycle_index","tail","C","D","S"]]
                            }.items():
            save(frame, run/(name+".csv"))
        print("Auditing histories, scaling and fold arrays.", flush=True)
        num = export(d, run/"splits")
        checks = audit(run, args.calce)
        totals = cov.groupby("dataset")[["registered","N","P","V","S","tail_N","tail_S"]].sum()
        text = ["Window-R2 / standard conditions", "N = opportunities, P = ready, V = eligible pair, S = scored."]
        for name, r in totals.iterrows():
            text.append(f"{name}  S/N = {r.S}/{r.N} ({r.S/r.N:.2%})   tail {r.tail_S}/{r.tail_N}")
        text += ["Preprocessing only. No training.", *checks]
        (run/"notes.txt").write_text("\n".join(text)+"\n", encoding="utf-8")
        code = sorted(HERE.glob("*.py"))
        info = dict(protocol="Window-R2-standard-v1.1", training=False, features=FEATURES,
                    window=LENGTH, fill_limit=LIMIT, arrays=num, tests=checks,
                    python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                    scipy=scipy.__version__, raw_manifest=SOURCE_SHA,
                    reference=digest(ROOT/"experiments/inputs/manifest.json"),
                    totals=totals.to_dict("index"),
                    code={p.relative_to(ROOT).as_posix():digest(p) for p in code},
                    files={p.relative_to(run).as_posix():digest(p) for p in run.rglob("*") if p.is_file()})
        (run/"manifest.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf8")
        require(not dest.exists(), "Destination was created during build")
        run.rename(dest)
    print("PASS", dest)


if __name__ == "__main__":
    main()
