"""Fill notebook 05's cache of R2 runs on the surrogate's training mesh (the box case).

One R2 run on the Run 10 mesh (200 m line, 48 electrodes, 0.25 m cells) takes minutes, so the
box case's R2 runs are made here once, and notebook 05 reads them from the cache
(.cache/ert/notebook05, git-ignored). The calls and seeds are those of the notebook
(src/ert/notebook05.py), so the notebook finds every member in the cache.

Usage, from the repo root (it also runs on HEX or any Linux machine with the ML_for_ERT_R2 data):

    python notebooks/05b_run_r2_box_ensembles.py --dry-run    # the plan and a time estimate
    python notebooks/05b_run_r2_box_ensembles.py              # the runs (hours on a 4-core laptop)

Interrupting is safe: every finished chunk of runs is cached, and a re-run skips it.
Set ERT_R2_REPO if ML_for_ERT_R2 is not at ../../../260804_ML_for_ERT_R2 relative to notebooks/.
"""
import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from ert import notebook05, run12_config  # noqa: E402  (after the path set-up)


def print_plan(n_workers, seconds_per_run):
    """AI GENERATED FUNCTION - Print the planned R2 runs, the runs already in the ledger and a time estimate."""
    plan = notebook05.planned_runs()
    total = sum(n for _, n in plan)
    for stage, n in plan:
        print(f"  {stage:<40}{n:>5} R2 runs")
    print(f"  {'total':<40}{total:>5} R2 runs")
    if notebook05.LEDGER.exists():
        done = json.loads(notebook05.LEDGER.read_text())
        planned_stages = {stage for stage, _ in plan}
        made = sum(entry["runs"] for stage, entry in done.items() if stage in planned_stages)
        print(f"already run (ledger, these stages): {made} R2 runs; cached members are skipped, so the real time is shorter")
    print(f"estimate: {notebook05.estimated_hours(total, n_workers, seconds_per_run):.1f} h with {n_workers} workers "
          f"at {seconds_per_run:.0f} s per run when {n_workers} run at once")


def main():
    """AI GENERATED FUNCTION - Parse the arguments; print the plan, then (unless --dry-run) fill the cache."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dry-run", action="store_true", help="print the plan and a time estimate, run nothing")
    parser.add_argument("--workers", type=int, default=notebook05.N_WORKERS, help="parallel R2 runs (one core each)")
    parser.add_argument("--seconds-per-run", type=float, default=notebook05.SECONDS_PER_RUN,
                        help="wall time of one R2 run when `workers` run at once, for the estimate")
    args = parser.parse_args()

    try:
        cfg = run12_config.load()
    except FileNotFoundError as error:
        sys.exit(f"ML_for_ERT_R2's Run 12 data not found ({error}). Set ERT_R2_REPO.")
    print(f"cache: {notebook05.CACHE_DIR.relative_to(REPO_ROOT)}")
    print_plan(args.workers, args.seconds_per_run)
    if args.dry_run:
        return
    start = time.perf_counter()
    notebook05.fill_cache(cfg, n_workers=args.workers,
                          log=lambda text: print(f"[{(time.perf_counter() - start) / 60:6.1f} min] {text}", flush=True))
    print(f"finished in {(time.perf_counter() - start) / 3600:.2f} h")
    for stage, entry in json.loads(notebook05.LEDGER.read_text()).items():
        print(f"  {stage:<40}{entry['runs']:>5} runs {entry['seconds'] / 60:8.1f} min")


if __name__ == "__main__":
    main()
