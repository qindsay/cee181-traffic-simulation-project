"""Final-report experiment batch: No CAV vs CAV (ACC) vs CAV + CACC.

    python -m experiments.run_final                 # every experiment (415 runs)
    python -m experiments.run_final --only main     # one experiment
    python -m experiments.run_final --jobs 4        # parallel runs (default: all CPU cores)

Each run is one headless 20-minute simulation (analysis.traffic_analysis_main,
CSV only, no plots) written to output/final/<experiment>/<run name>/.
Runs that already have a summary.txt are skipped, so the batch can be stopped
and restarted. Then build the figures and tables with

    python -m analysis.final_figures

Experiments (all with two lane-1 braking events at 400 s and 800 s):
  main       0%, ACC 25/50%, CACC 25/50%  x 20 seeds, base demand
  demand     same 5 cases at 0.9 x base demand (5 seeds), 1.1 and 1.2 x (10 seeds)
  strong     same 5 cases, disturbance braking 8 m/s^2 instead of 4.5  x 10 seeds
  v2v        CACC 50%: V2V latency 0.1/0.3/0.5 s x packet loss 0/20/50%  x 10 seeds
  dt         same 5 cases at time steps 0.05 s and 0.2 s  x 5 seeds
"""
import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

OUT = Path("output/final")
CASES = {                      # name -> extra command-line flags
    "none": ["--cav", "0"],
    "acc25": ["--cav", "0.25"],
    "acc50": ["--cav", "0.5"],
    "cacc25": ["--cav", "0.25", "--cacc"],
    "cacc50": ["--cav", "0.5", "--cacc"],
}
BASE = ["--minutes", "20", "--disturbance", "400", "800", "--no-plots"]


def experiments():
    """Yield (experiment, run name, flags) for every run."""
    for seed in range(1, 21):
        for case, flags in CASES.items():
            yield "main", f"{case}_s{seed}", flags + ["--seed", str(seed)]
    for scale in (0.9, 1.1, 1.2):
        for seed in range(1, 6 if scale == 0.9 else 11):
            for case, flags in CASES.items():
                yield "demand", f"{case}_d{scale}_s{seed}", flags + ["--seed", str(seed), "--demand-scale", str(scale)]
    for seed in range(1, 11):
        for case, flags in CASES.items():
            yield "strong", f"{case}_s{seed}", flags + ["--seed", str(seed), "--disturbance-decel", "8"]
    for latency in (0.1, 0.3, 0.5):
        for loss in (0.0, 0.2, 0.5):
            for seed in range(1, 11):
                yield ("v2v", f"cacc50_lat{latency}_loss{loss}_s{seed}",
                       CASES["cacc50"] + ["--seed", str(seed), "--v2v-latency", str(latency), "--v2v-loss", str(loss)])
    for dt in (0.05, 0.2):
        for seed in range(1, 6):
            for case, flags in CASES.items():
                yield "dt", f"{case}_dt{dt}_s{seed}", flags + ["--seed", str(seed), "--dt", str(dt)]


def run_one(job):
    exp, name, flags = job
    out = OUT / exp / name
    if (out / "summary.txt").exists():
        return f"skip {exp}/{name}"
    cmd = [sys.executable, "-m", "analysis.traffic_analysis_main", *BASE, *flags, "--out", str(out)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    return f"{'ok  ' if res.returncode == 0 else 'FAIL'} {exp}/{name}" + ("" if res.returncode == 0 else "\n" + res.stderr[-800:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", help="experiments to run (main demand strong v2v dt)")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 2)
    args = ap.parse_args()
    jobs = [j for j in experiments() if not args.only or j[0] in args.only]
    print(f"{len(jobs)} runs, {args.jobs} at a time")
    with ThreadPoolExecutor(args.jobs) as pool:
        for i, msg in enumerate(pool.map(run_one, jobs), 1):
            print(f"[{i}/{len(jobs)}] {msg}", flush=True)


if __name__ == "__main__":
    main()
