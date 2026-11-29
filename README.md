# cee181-traffic-simulation-project

To run this project, install all requirements.

```
pip3 install -r requirements.txt
```

Then, in your project directory terminal, run
```
python3 pygame_main.py
```

Keys: `SPACE` pause, `M` ramp meter on/off, `B` lead-vehicle braking disturbance, `C` enable/disable cav, `K` enable/disable CACC,
`UP/DOWN` speed, `R` reset, `P` export data + traffic-theory plots, click a car to inspect it. Note: pressing `C` or `K` also resets the entire simulation.

## Drivers and CAVs

- **Human drivers** use the IDM with Gaussian (z-score) parameters, including a
  **reaction time** (0.7 s on average): each driver sees the vehicle ahead as it
  was one reaction time ago. An emergency reflex (time-to-collision < 1.5 s)
  makes them react immediately when a crash is about to happen.
- **CAVs** (circles in the window; only passenger cars can be automated) use our
  own controller, updated every 0.1 s: constant 1.0 s time gap, cruise/follow law
  with string-stable gains, an RSS safety-distance check that overrides comfort,
  and comfort limits on acceleration (+1.5 / -3 m/s²) and jerk. All settings and
  equations are in the CAV block of `constants/vehicle_constants.py`.
- **CACC** (Cooperative Adaptive Cruise Control, `K` in the window, `--cacc` on
  the command line): when the vehicle directly ahead is also a CAV, it broadcasts
  its acceleration over V2V. The follower then uses a 0.6 s time gap (instead of
  1.0 s), adds a feedforward term `k_ff * a_lead` (k_ff = 0.6, which keeps the
  shorter gap string-stable), matches the leader's hard braking immediately, and
  uses an RSS safe gap that accounts for the broadcast braking. Behind a human
  driver it falls back to the normal (ACC) controller. In the window, a cyan line
  links each connected CAV to the CAV it receives messages from.
- **V2V communication** is not perfect: a message describes the leader as it was
  `V2V_LATENCY_S` ago (0.1 s), each message can be lost (`V2V_PACKET_LOSS`, 0 by
  default), and if no message arrives for `V2V_TIMEOUT_S` (0.5 s) the follower
  drops back to ACC. The time gap moves gradually between 1.0 s and 0.6 s
  (0.1 s per second), so a lost link or a new leader never causes a sudden brake.
  `trajectories.csv` has a `connected` column (1 = driving in CACC mode).
- CAV share: `C` in the window uses `CAV_PENETRATION` (20%); the command line uses
  `--cav` (default 0 = no CAVs).

## Traffic-theory plots and data (`analysis/`)

Press `P` in the window (after at least 3 simulated minutes), or run without a window:

```
python3 -m analysis.traffic_analysis_main --minutes 20
python3 -m analysis.traffic_analysis_main --minutes 20 --cav 0.25 --seed 7 --disturbance 400 800 --out output/cav0.25_seed7
python3 -m analysis.traffic_analysis_main --minutes 20 --cav 0.5 --seed 42 --cacc --disturbance 400 800 --out output/cacc0.5_seed42
python3 -m analysis.traffic_analysis_main --minutes 20 --meter --disturbance 400 800
```

Options: `--cav` share of cars that are CAVs (0-1, default 0), `--cacc` CAVs use
CACC behind another CAV (needs `--cav` > 0), `--seed` random
traffic (default 42), `--disturbance` times (s) when a lane-1 vehicle brakes hard,
`--meter` ramp meter on, `--dt` time step (keep 0.1 for all comparison runs),
`--out` output folder, `--v2v-latency` / `--v2v-loss` V2V delay (s) and packet
loss (0-1), `--demand-scale` multiplies every arrival rate, `--disturbance-decel`
braking of the disturbance vehicle (m/s², default 4.5), `--no-plots` CSV data only.

Everything goes to `output/run_<date_time>/`:

| File | What it shows |
|---|---|
| `1_fundamental_diagrams.png` | flow-density, speed-density, speed-flow with Greenshields, Greenberg and our own smooth curve through the data (its peak = capacity) |
| `2_time_space.png` | vehicle trajectories colored by speed; congestion wave speed, measured vs. Δq/Δk and IDM theory |
| `3_cumulative_counts.png` | cumulative vehicle counts upstream vs downstream (queueing view) |
| `4_headways.png` | time-headway distributions vs exponential (Poisson) and shifted exponential |
| `5_spot_speeds.png` | spot-speed study with normal fit and 15th / 50th / 85th percentiles |
| `6_micro_fundamental.png` | gap vs speed against the IDM equilibrium curve |
| `7_driver_parameters.png` | generated driver parameters vs their Gaussian (z-score) design |
| `summary.txt` | all fitted and measured numbers |
| `*.csv` | trajectories, detector crossings, Edie cells (q, k, u), vehicles, detector records |

Density, flow and space-mean speed come from Edie's generalized definitions on
100 m x 30 s space-time cells of the trajectories (point detectors cannot measure
density). Plot units follow the lectures: veh/h, veh/mi, mph.

## Reproducing the mid-report figures and tables

1. Run the 9 experiments (3 CAV shares x 3 seeds, 20 min each, braking events at 400 s and 800 s).
   Windows Command Prompt:

   ```
   for %c in (0 0.25 0.5) do for %s in (42 1 7) do py -3.12 -m analysis.traffic_analysis_main --minutes 20 --cav %c --seed %s --disturbance 400 800 --out output/cav%c_seed%s
   ```

   macOS / Linux:

   ```
   for c in 0 0.25 0.5; do for s in 42 1 7; do python3 -m analysis.traffic_analysis_main --minutes 20 --cav $c --seed $s --disturbance 400 800 --out output/cav${c}_seed${s}; done; done
   ```

2. Build the report figures and tables from those 9 folders (also runs the 10-follower string-stability test):

   ```
   python3 -m analysis.report_figures --runs output --out output/report
   ```

| Report item | File |
|---|---|
| Fig. 1 simulator screenshot | `output/report/fig1_simulator.png` (needs pygame) |
| Fig. 2 string-stability test | `output/report/fig6_string_stability.png` |
| Fig. 3 speed, time stopped, congested intervals | `output/report/fig2_headline.png` |
| Fig. 4 time-space diagrams | `output/report/fig3_time_space.png` |
| Fig. 5 fundamental diagrams with top-10 capacity | `output/report/fig4_fundamental.png` |
| Fig. 6 spot speeds | `output/report/fig5_spot_speeds.png` |
| Table 4 run results | `output/report/table_runs.csv` |
| Table 5 capacity estimates | `output/report/table_fd_fits.csv` |
| Appendix C graphs | `output/cav0_seed42/` and `output/cav0.5_seed42/` (made by each run) |

Capacity is measured directly from the data as the average flow of the 10
highest-flow Edie cells (`top_flow_capacity` in `analysis/analyze_traffic.py`).
A smooth trend line along the top of the cells (`fit_smooth_curve`: 90th-percentile
flow in 5 veh/mi density bins, smoothed) shows the shape of the diagram. A 10 s detector interval
counts as congested when its mean speed is below 15 m/s for at least 3 intervals in a row.

## Final report: No CAV vs CAV vs CAV + CACC

1. Run the batch (415 headless runs, about 45 min on 2 cores; restartable, finished runs are skipped):

   ```
   python3 -m experiments.run_final            # add --jobs 4 to use more cores, --only main to run one experiment
   ```

   | Experiment | Cases | Seeds | What changes |
   |---|---|---|---|
   | `main` | No CAV, CAV 25/50%, CACC 25/50% | 1-20 | base demand (3,350 veh/h), braking events at 400 s and 800 s |
   | `demand` | same 5 | 1-10 (1-5 at x0.9) | demand x 0.9, 1.1, 1.2 |
   | `strong` | same 5 | 1-10 | disturbance braking 8 m/s² instead of 4.5 |
   | `v2v` | CACC 50% | 1-10 | V2V latency 0.1/0.3/0.5 s x packet loss 0/20/50% |
   | `dt` | same 5 | 1-5 | time step 0.05 s and 0.2 s |

2. Build the figures and tables:

   ```
   python3 -m analysis.final_figures            # reads output/final, writes output/final_report
   ```

   `metrics_all.csv` has one row per run; `table_*.csv` give the mean and 95%
   confidence interval per case; `table_paired.csv` compares cases seed by seed
   (same human drivers); `fig01`-`fig10` are the report figures (see the
   docstring of `analysis/final_figures.py`). Delay is measured against each
   vehicle's own desired speed (time lost on the 1 km road) plus the time spent
   waiting in an entry queue (`entry_log.csv`; vehicles are never dropped, and
   those still waiting at the end are counted as unmet demand).

## Inputs and outputs

- Inputs: everything is set in `constants/` (road, demand, vehicle and driver
  distributions, CAV/CACC/V2V settings) and by the command-line options above.
  No external data files are needed.
- Outputs per run: `trajectories.csv` (every vehicle every 1 s, with `connected`),
  `detector_observations.csv`, `detector_crossings.csv`, `edie_cells.csv`,
  `vehicles.csv`, `entry_log.csv`, `summary.txt` (+ PNG plots unless `--no-plots`).

## Known limitations

- The CAV radar is ideal: it measures the leader's speed and acceleration exactly
  (no noise or sensor delay); only V2V messages are delayed or lost.
- CACC is only used when the vehicle directly ahead is a CAV; CAVs do not change
  lanes to join platoons, and there is no coordinated merging.
- Human drivers do not make courtesy lane changes for ramp vehicles, so ramp
  vehicles sometimes stop at the end of the merge zone and cut in at small gaps.
- Parameters come from the literature and lectures, not calibration to field data;
  one 1 km site and 20-minute runs. Simulated gaps and braking are surrogate
  measures and do not establish real-world crash reduction.
