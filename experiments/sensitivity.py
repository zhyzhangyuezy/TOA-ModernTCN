"""Train six fixed kernel pairs on the frozen V2 CALCE inner splits."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing, nullcontext
import multiprocessing
import platform
from pathlib import Path
import sqlite3
from statistics import mean, stdev
from tempfile import TemporaryDirectory
from time import perf_counter

# Importing the V2 launcher sets worker thread limits before importing PyTorch.
from experiment import collect, disk, hash_obj, say
from inputs import CELLS, LOCK, ROOT, read, require, save, sha, table, validate
from locking import exclusive
from read_parameters import formal_folder, read_parameters
from search import Config, LEVELS
from settings import SMOKE_EPOCHS, TRAIN, TRAIN_SEEDS
from trainer import init_cpu
import numpy as np
import torch


KERNELS = ((25, 25), (15, 7), (7, 7), (5, 5), (3, 3), (5, 3))
REFERENCE = (5, 3)


def label(pair):
    return f"{pair[0]} x {pair[1]}"


def inventory(params, smoke):
    cells = tuple(CELLS)
    folds = [(outer, val) for outer in cells for val in cells if val != outer]
    seeds = TRAIN_SEEDS
    if smoke:
        folds, seeds = folds[:1], seeds[:1]
    by_pair = {}
    for pair in KERNELS:
        jobs = []
        for outer, val in folds:
            selected = params[outer, "toa"]
            config = Config(*pair, selected["channels"], selected["lr"], selected["dropout"])
            jobs.extend((outer, val, seed, config) for seed in seeds)
        by_pair[pair] = jobs
    flat = [job for jobs in by_pair.values() for job in jobs]
    require(len(flat) == len(set(flat)) == (6 if smoke else 360), "Unexpected task inventory")
    return by_pair


def describe(values):
    return mean(values), stdev(values) if len(values) > 1 else None


def build_tables(out, jobs_by_pair, results):
    details, folds, macros, summary = [], [], [], []
    ref = {job[:3]: results[job]["rmse"] for job in jobs_by_pair[REFERENCE]}
    for (k1, k2), jobs in jobs_by_pair.items():
        pair = (k1, k2)
        name = label(pair)
        diagnostic = k1 not in LEVELS[0] or k2 not in LEVELS[1]
        outer_scores = {}
        for outer, val, seed, config in jobs:
            rmse = results[outer, val, seed, config]["rmse"]
            difference = rmse - ref[outer, val, seed]
            details.append(dict(kernel=name, diagnostic=diagnostic, outer=outer, validation=val,
                                seed=seed, **config.values(), RMSE_Ah=rmse, delta_vs_5x3_Ah=difference,
                                **{k: v for k, v in results[outer, val, seed, config].items() if k != "rmse"}))
            outer_scores.setdefault((outer, seed), []).append((rmse, difference))
        seed_scores = {}
        for (outer, seed), values in outer_scores.items():
            require(len(values) == (1 if len(jobs) == 1 else len(CELLS) - 1),
                    "Incomplete inner validation")
            score, difference = (mean(column) for column in zip(*values))
            folds.append(dict(kernel=name, outer=outer, seed=seed, RMSE_Ah=score,
                              delta_vs_5x3_Ah=difference))
            seed_scores.setdefault(seed, []).append((score, difference))
        for seed, values in seed_scores.items():
            require(len(values) == (1 if len(jobs) == 1 else len(CELLS)), "Incomplete outer folds")
            score, difference = (mean(column) for column in zip(*values))
            macros.append(dict(kernel=name, seed=seed, RMSE_Ah=score, delta_vs_5x3_Ah=difference))
        macro_rows = [row for row in macros if row["kernel"] == name]
        rmse, rmse_sd = describe([row["RMSE_Ah"] for row in macro_rows])
        delta, delta_sd = describe([row["delta_vs_5x3_Ah"] for row in macro_rows])
        summary.append(dict(kernel=name, k1=k1, k2=k2, diagnostic=diagnostic, fits=len(jobs),
                            RMSE_Ah_mean=rmse, RMSE_Ah_sd=rmse_sd, delta_vs_5x3_Ah_mean=delta,
                            delta_vs_5x3_Ah_sd=delta_sd))
    table(out / "by_inner.csv", details)
    table(out / "by_outer_seed.csv", folds)
    table(out / "macro_by_seed.csv", macros)
    table(out / "summary.csv", summary)
    return summary


def protocol(formal, smoke, epochs):
    names = ("sensitivity.py", "experiment.py", "trainer.py", "inputs.py", "settings.py",
             "search.py", "space.json", "model.py", "locking.py", "read_parameters.py")
    return dict(data=LOCK, selection=sha(formal / "final_info.json"),
                search_signature=read(formal / "final_info.json")["signature"],
                smoke=smoke, kernels=[list(pair) for pair in KERNELS],
                reference=list(REFERENCE), training=TRAIN, epochs=epochs,
                scripts={name: sha(ROOT / name) for name in names}, torch=str(torch.__version__),
                numpy=np.__version__, python=platform.python_version(),
                platform=platform.system(), machine=platform.machine())


def run(out, by_pair, metadata, workers, verify_only):
    signature = hash_obj(metadata)
    if verify_only:
        require(out.is_dir(), f"No run directory at {out}")
    else:
        out.mkdir(parents=True, exist_ok=True)
    with exclusive(out):
        manifest = out / "protocol.json"
        completed = out / "final_info.json"
        if manifest.exists():
            require(read(manifest) == metadata, "Run protocol or runtime changed. Choose a new output directory.")
        else:
            require(not verify_only and all(p.name == "run.lock" for p in out.iterdir()),
                    "Expected an unused run directory")
            save(manifest, metadata)
        replay = verify_only or completed.exists()
        database = out / "fits.sqlite3"
        if replay:
            require(completed.is_file() and database.is_file(), "No completed run to verify")
            connection = sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)
            worker_pool = nullcontext(None)
        else:
            disk(out, 256)
            connection = sqlite3.connect(database)
            worker_pool = ProcessPoolExecutor(max_workers=workers,
                mp_context=multiprocessing.get_context("spawn"), initializer=init_cpu)
        started = perf_counter()
        counter = dict(trained=0, reused=0, workers=workers)
        results = {}
        with closing(connection) as db, worker_pool as executor:
            if not replay:
                db.execute("PRAGMA synchronous=FULL")
                with db:
                    db.execute("CREATE TABLE IF NOT EXISTS fits (id TEXT PRIMARY KEY, info TEXT, z BLOB, digest TEXT)")
                say(out, f"Start kernel sensitivity workers={workers} epochs={metadata['epochs']}")
            require(db.execute("PRAGMA quick_check").fetchone() == ("ok",), "Database check failed")
            for pair, jobs in by_pair.items():
                print(f"Kernel {label(pair)}: {len(jobs)} tasks", flush=True)
                results.update(collect(out, jobs, (db, executor), metadata["epochs"], signature, counter))
            require(db.execute("SELECT COUNT(*) FROM fits").fetchone()[0] == len(results),
                    "Unexpected fit records")
        with TemporaryDirectory(dir=out) as temp:
            stage = Path(temp)
            summary = build_tables(stage, by_pair, results)
            outputs = {f.name: sha(f) for f in sorted(stage.iterdir())}
            record = dict(status="PASS", signature=signature, smoke=metadata["smoke"],
                          fits=len(results), epochs=metadata["epochs"], outputs=outputs)
            if replay:
                final = read(completed)
                require(all(final[k] == v for k, v in record.items()), "Recomputed summary differs")
                require(all(sha(out / name) == h for name, h in outputs.items()), "Saved output differs")
            else:
                for f in stage.iterdir():
                    f.replace(out / f.name)
                record["wall_seconds_this_invocation"] = perf_counter() - started
                record["trained_this_invocation"] = counter["trained"]
                record["reused_this_invocation"] = counter["reused"]
                save(completed, record)
                say(out, f"Complete fits={len(results)} {counter}")
        for row in summary:
            print(f"{row['kernel']} RMSE={row['RMSE_Ah_mean']:.8f} Ah", flush=True)
        print(f"PASS fits={len(results)} trained={counter['trained']} reused={counter['reused']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "smoke", "run", "verify"))
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--out_dir", type=Path, default=ROOT / "sensitivity_runs")
    parser.add_argument("--smoke", action="store_true", help="Verify the completed smoke run")
    args = parser.parse_args()
    require(args.workers >= 1 and (not args.smoke or args.action == "verify"), "Invalid arguments")
    smoke = args.action == "smoke" or args.smoke
    formal = formal_folder()
    params = read_parameters(formal)
    targets = validate()
    jobs = inventory(params, smoke)
    count = sum(map(len, jobs.values()))
    epochs = SMOKE_EPOCHS if smoke else TRAIN["epochs"]
    print(f"PASS {targets} CALCE targets, {count} jobs, {epochs} epochs per fit", flush=True)
    if args.action == "check":
        for outer in CELLS:
            selected = {k: params[outer, "toa"][k] for k in ("channels", "lr", "dropout")}
            print(outer, selected, flush=True)
        return
    out = args.out_dir.resolve() / ("smoke" if smoke else "formal")
    require(out != formal, "The output directory must differ from the TOA selection directory")
    max_parallel_tasks = max(map(len, jobs.values()))
    run(out, jobs, protocol(formal, smoke, epochs), min(max_parallel_tasks, args.workers),
        args.action == "verify")


if __name__ == "__main__":
    main()
