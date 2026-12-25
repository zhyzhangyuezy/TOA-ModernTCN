"""Run CALCE residual-path ablation using the completed group C results."""
import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import experiment as engine


def preflight():
    groups = engine.PLAN["groups"]
    engine.require(
        all(groups[g]["target"] == "capacity" and groups[g]["parameter_origin"] == "toa"
            for g in "AB")
        and groups["A"]["base_mode"] == "none"
        and groups["B"]["base_mode"] == "standardized_input_at_head",
        "A/B design mismatch",
    )
    for cell, fold in engine.FOLDS.items():
        engine.require(set(fold["refit_cells"]) == set(engine.FOLDS) - {cell}, "Refit fold mismatch")
        engine.require(engine.param("A", cell) == engine.param("B", cell) == engine.param("C", cell),
                       f"{cell}: A/B/C must share the selected TOA configuration")
        # Verify the archive now. Its test arrays are loaded only after training.
        engine.file(f"{cell}_test.npz")
        a = engine.arrays(cell, "A", True)
        b = engine.arrays(cell, "B", True)
        engine.require("capacity" in a and "base" not in a and set(b) == set(a) | {"base"},
                       f"{cell}: unexpected A/B fields")
        for field in a:
            engine.np.testing.assert_array_equal(a[field], b[field], err_msg=f"{cell} {field}")
        engine.stats(a["capacity"])
        engine.stats(b["base"])
        for group in "AB":
            model = engine.network(group, cell).eval()
            engine.require(model.with_capacity == (group == "B"), "Capacity head mismatch")
            fit = a if group == "A" else b
            sample = {name: fit[name][:5] for name in fit}
            scale = dict(zip(("b_mu", "b_sd"), engine.stats(b["base"])))
            x, base = engine.inputs(group, sample, scale)
            with engine.torch.inference_mode():
                predictions = model(x, base)
            engine.require(len(predictions) == len(x) and engine.torch.isfinite(predictions).all(),
                           f"{cell}: invalid {group} forward pass")
        print(f"PASS {cell} fit={len(a['X'])} test={fold['counts']['S']} "
              f"config={engine.param('C', cell)['config_id']}", flush=True)
    print(f"PASS {len(engine.task_keys('core'))} A/B tasks, {engine.TRAIN['epochs']} epochs each",
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "run"), nargs="?", default="check")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--out_dir", type=Path, default=engine.ROOT / "runs",
                        help="Parent with completed 'main' results. Writes to 'core'.")
    args = parser.parse_args()
    engine.require(args.workers >= 1, "workers must be at least 1")
    base = args.out_dir.resolve()
    main_run = base / "main"
    engine.require((main_run / "final_info.json").is_file(),
                   f"Completed group C results are required at {main_run}")
    engine.check_main(main_run)
    engine.init()
    preflight()
    if args.action == "check":
        return

    out = base / "core"
    out.mkdir(parents=True, exist_ok=True)
    stamp = out / ".active"
    try:
        stream = stamp.open("x", encoding="ascii")
    except FileExistsError as exc:
        raise RuntimeError(
            f"{stamp} already exists. Confirm the launcher and its workers have exited "
            "before removing a stale marker."
        ) from exc
    try:
        with stream:
            stream.write(str(os.getpid()))
        print("CALCE ablation compares direct capacity prediction with and without the "
              "previous measured capacity, alongside locked group C results.", flush=True)
        engine.execute(out, "core", args.workers)
    finally:
        stamp.unlink()


if __name__ == "__main__":
    main()
