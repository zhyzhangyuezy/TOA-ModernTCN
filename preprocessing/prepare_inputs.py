"""Reconstruct the frozen V2 experiment inputs from Window-R2 output, without training."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / 'experiments'
BASE = ROOT / 'baselines'


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def manifest(p):
    return json.loads(p.read_bytes())


def require(ok, message):
    if not ok:
        raise ValueError(str(message))


def prepare(data):
    source = manifest(data / "manifest.json")
    frozen = EXP / "inputs/manifest.json"
    require(sha(frozen) == "27eaba6c6281720e1b0b7ae3b0779a34e1f674fd313b0c803be7ea4ca867944b", frozen)
    reference = manifest(frozen)
    for k in ("protocol", "features", "window", "fill_limit", "arrays", "raw_manifest", "totals"):
        require(source[k] == reference[k], k)
    files = reference["files"]
    for key in ("records.csv", "windows.csv", "targets.csv", "nasa_events.csv", "splits/folds.csv"):
        require(sha(data / key) == files[key], key)
    arrays = [k for k in files if k.endswith(".npz")]
    require(len(arrays) == 64, "Incomplete split list")
    for key in arrays:
        require(sha(data / key) == files[key], key)

    # Check everything before installing. Never replace a different existing input.
    with TemporaryDirectory(dir=ROOT) as scratch:
        pending = {}
        def stage(dst, payload, expected):
            require(hashlib.sha256(payload).hexdigest() == expected, dst)
            if dst.exists():
                require(sha(dst) == expected, dst)
                return
            temp = Path(scratch) / str(len(pending))
            temp.write_bytes(payload)
            pending[dst] = temp

        for key in arrays:
            if key.startswith("splits/inner/CALCE/"):
                stage(EXP / "inputs" / key, (data / key).read_bytes(), files[key])
        for domain in ("CALCE", "NASA"):
            folder = EXP / domain.lower()
            for name, expected in manifest(folder / "design.json")["files"].items():
                if name == "baseline_configs.json":
                    require(sha(folder / name) == expected, name)
                    continue
                key = name
                if name not in ("targets.csv", "windows.csv", "nasa_events.csv"):
                    cell, part = name.rsplit("_", 1)
                    key = f"splits/outer/{domain}/test_{cell}/{part}"
                require(files[key] == expected, key)
                stage(folder / name, (data / key).read_bytes(), expected)

        # The baseline models never receive base, delta or test capacity.
        checks = manifest(BASE / "inputs.json")
        for name in ("protocol.json", "candidates.csv"):
            require(sha(BASE / name) == checks[name], name)
        targets = pd.read_csv(data / "targets.csv", float_precision="round_trip")
        truth = targets.loc[targets.dataset == "CALCE", ["cell","target_id","target","valid_cycle_index","Q"]].copy()
        truth["valid_cycle_index"] = truth.valid_cycle_index.astype(int)
        require(len(truth) == 3639 and truth.target_id.is_unique, "CALCE targets")
        for ending in ("\r\n", "\n"):
            payload = truth.to_csv(index=False, lineterminator=ending).encode()
            if hashlib.sha256(payload).hexdigest() == checks["data/truth.csv"]:
                break
        stage(BASE / "data/truth.csv", payload, checks["data/truth.csv"])
        truth = truth.set_index("target_id")
        config = manifest(BASE / "protocol.json")
        for fold in config["folds"]:
            outer = fold["test"]
            for val in [*fold["dev"], None]:
                sub = f"inner/CALCE/test_{outer}/val_{val}" if val else f"outer/CALCE/test_{outer}"
                for role in (("fit", "val") if val else ("refit", "test")):
                    with np.load(data / f"splits/{sub}/{role}.npz", allow_pickle=False) as z:
                        a = {k:z[k] for k in ("cell", "target_id", "X", "features", "h")}
                        if role != "test":
                            a["capacity"] = z["capacity"]
                            np.testing.assert_array_equal(a["capacity"], truth.loc[a["target_id"], "Q"])
                    require(a["features"].tolist() == config["features"], "Baseline features")
                    path = Path(scratch) / "subset.npz"
                    np.savez_compressed(path, **a)
                    name = f"data/{outer}_{val or 'outer'}_{role}.npz"
                    stage(BASE / name, path.read_bytes(), checks[name])
        for dst, temp in pending.items():
            dst.parent.mkdir(parents=True, exist_ok=True)
            with dst.open("xb") as f:
                f.write(temp.read_bytes())
    print("Validated 64 split files, installed", len(pending), "inputs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/processed")
    prepare(parser.parse_args().data)
