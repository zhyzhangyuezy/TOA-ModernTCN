"""Run the CALCE outer evaluation of the random-search residual model (group D)."""
import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_main import preflight
from experiment import ROOT, check_main, execute, init, require


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "run"), nargs="?", default="check")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument(
        "--out_dir", type=Path, default=ROOT / "runs",
        help="Parent directory containing the completed C run ('main'). Writes to 'transfer'.",
    )
    args = parser.parse_args()
    require(args.workers >= 1, "workers must be at least 1")
    base = args.out_dir.resolve()
    main_run = base / "main"
    require((main_run / "final_info.json").is_file(),
            f"Completed group C results are required at {main_run}")
    check_main(main_run)
    init()
    preflight("D")
    print(f"PASS completed C results verified at {main_run}", flush=True)
    if args.action == "check":
        return

    out = base / "transfer"
    out.mkdir(parents=True, exist_ok=True)
    stamp = out / ".active"
    try:
        stream = stamp.open("x", encoding="ascii")
    except FileExistsError as exc:
        raise RuntimeError(
            f"{stamp} already exists. Confirm the previous launcher and its workers have exited "
            "before removing a stale marker."
        ) from exc
    try:
        with stream:
            stream.write(str(os.getpid()))
        print("CALCE outer test: compare random-search (D) and TOA (C) on the same cell and seed.", flush=True)
        execute(out, "transfer", args.workers)
    finally:
        stamp.unlink()


if __name__ == "__main__":
    main()
