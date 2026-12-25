"""Run only the CALCE outer evaluation of TOA-ModernTCN with capacity residuals."""
import argparse
import os
from pathlib import Path
import sys

# Spawned workers inherit the project path added by the shared CALCE code.
# Resolve this directory first so that experiment refers to the CALCE module.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from experiment import (
    ROOT, FOLDS, PLAN, RESULT, TRAIN, arrays, csv, execute, file, init,
    network, param, require, stats, task_keys, torch,
)


def preflight(group="C"):
    """Validate the four refit splits and selected models using training data."""
    require(group in ("C", "D"), "Expected a residual-model group")
    seen = {}
    for cell, fold in FOLDS.items():
        require(set(fold["refit_cells"]) == set(FOLDS) - {cell}, "Refit fold mismatch")
        fit = arrays(cell, group, True)
        require("capacity" not in fit, "Unexpected refit field")
        stats(fit["delta"])
        scaler = csv(file(f"{cell}_scaler.csv"))
        require(scaler.feature.tolist() == PLAN["features"][:-1] and (scaler.scale > 0).all(),
                "Refit scaler mismatch")
        for member in fold["refit_cells"]:
            keys = set(fit["target_id"][fit["cell"] == member])
            require(len(keys) == FOLDS[member]["counts"]["S"] and seen.setdefault(member, keys) == keys,
                    f"Refit target membership differs for {member}")
        with torch.inference_mode():
            model = network(group, cell).eval()
            x = torch.tensor(fit["X"][:5], dtype=torch.float32)
            features = model.embed(x.transpose(1, 2))
            for block in model.blocks:
                features = features + block.mix(block.dw(features))
                features = features + block.ff(features)
            torch.testing.assert_close(
                model(x), model.head(features[:, :, -1]).flatten(), rtol=2e-5, atol=2e-6
            )
        selected = param(group, cell)
        print(
            f"PASS {cell}: fit={len(fit['X'])}, test={fold['counts']['S']}, "
            f"kernels=({selected['k1']}, {selected['k2']}), channels={selected['channels']}",
            flush=True,
        )
    scope = "main" if group == "C" else "transfer"
    print(f"PASS {len(task_keys(scope))} tasks, {TRAIN['epochs']} epochs, search={RESULT['signature']}",
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "run"), nargs="?", default="check")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--out_dir", type=Path, default=ROOT / "runs",
                        help="Output parent. Checkpoints and reports go in its main directory.")
    args = parser.parse_args()
    require(args.workers >= 1, "workers must be at least 1")
    init()
    preflight()
    if args.action == "check":
        return
    out = args.out_dir.resolve() / "main"
    out.mkdir(parents=True, exist_ok=True)
    stamp = out / ".active"
    with stamp.open("x", encoding="ascii") as stream:
        stream.write(str(os.getpid()))
    try:
        print("CALCE outer test: train on three cells, then score the held-out cell.", flush=True)
        execute(out, "main", args.workers)
    finally:
        stamp.unlink()


if __name__ == "__main__":
    main()
