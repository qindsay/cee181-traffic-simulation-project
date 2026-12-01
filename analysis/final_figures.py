"""Figures and tables for the final report: No CAV vs CAV (ACC) vs CAV + CACC.

Run the batch first (python -m experiments.run_final), then
    python -m analysis.final_figures [--runs output/final] [--out output/final_report]

Every number comes from the CSV files the simulator wrote for each run.
Writes to the --out folder:
  metrics_all.csv          one row per run (all experiments)
  table_main.csv           mean and 95% confidence interval per case (20 seeds)
  table_capacity.csv       capacity (average of the 10 highest-flow Edie cells) per case
  table_demand.csv, table_strong.csv, table_v2v.csv, table_dt.csv, table_string_stability.csv
  table_paired.csv         seed-by-seed differences between cases (95% CI, paired t-test)
  fig01_headline.png       speed, congestion, time stopped, delay incl. entry-queue wait (20 seeds, 95% CI)
  fig02_fundamental.png    flow-density for No CAV / CAV 50% / CACC 50% with capacity
  fig03_capacity.png       capacity per case (mean of seeds, 95% CI)
  fig04_demand.png         throughput and speed as demand rises
  fig05_time_space.png     lane-1 trajectories, No CAV / CAV 50% / CACC 50%, CACC links marked
  fig06_string_stability.png  10-vehicle platoon test, mild and hard braking, V2V delay
  fig07_v2v.png            CACC 50% with V2V latency and packet loss
  fig08_strong.png         stronger (8 m/s^2) braking events
  fig09_safety.png         closest gap and hard braking per run
  fig10_connection.png     how often CAVs are actually connected, platoon sizes
"""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

from analysis import analyze_traffic
from constants import simulation_constants as sc

WARMUP_S = 120.0
MPH = 2.23694
CONGESTED_MPS, CONGESTED_RUN = 15.0, 3        # same definition as the mid-report
BASE_DEMAND_VPH = sum(sc.DEMAND_VPH.values())
CASES = ("none", "acc25", "acc50", "cacc25", "cacc50")
NAME = {"none": "No CAV", "acc25": "CAV 25%", "acc50": "CAV 50%", "cacc25": "CACC 25%", "cacc50": "CACC 50%"}
INK, INK2, GRID = "#1f2328", "#57606a", "#e6e8eb"
COLOR = {"none": "#8b9099", "acc": "#2f6fdb", "cacc": "#e0662b"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": "#c9ced4",
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.titlecolor": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False})


def kind(case):
    return "none" if case == "none" else ("cacc" if case.startswith("cacc") else "acc")


def color(case):
    return COLOR[kind(case)]


# ------------------------------------------------------------------ per-run metrics
def congested_share(det: pd.DataFrame) -> float:
    shares = []
    for _, g in det.groupby("sensor_id"):
        g = g[g.interval_start_s >= WARMUP_S].sort_values("interval_start_s")
        slow = (g.mean_speed_mps < CONGESTED_MPS).fillna(False).to_numpy()
        flag, run = np.zeros(len(slow), bool), 0
        for i, s in enumerate(slow):
            run = run + 1 if s else 0
            if run >= CONGESTED_RUN:
                flag[i - CONGESTED_RUN + 1:i + 1] = True
        shares.append(flag.mean() if len(flag) else 0.0)
    return float(np.mean(shares))


def platoon_sizes(t: pd.DataFrame) -> list:
    """Sizes of CACC platoons (a CAV plus the connected CAVs right behind it),
    counted at every sample time on the mainline."""
    sizes = []
    m = t[(t.lane_id < 2) & (t.veh_type == "cav")]
    for (_, _), g in m.groupby(["time_s", "lane_id"]):
        g = g.sort_values("position_m", ascending=False)
        run = 0
        for c in g.connected.to_numpy():
            if c == 1:
                run += 1
            else:
                if run:
                    sizes.append(run + 1)
                run = 0
        if run:
            sizes.append(run + 1)
    return sizes


def run_metrics(d: Path) -> dict:
    exp, name = d.parent.name, d.name
    t = pd.read_csv(d / "trajectories.csv")
    v = pd.read_csv(d / "vehicles.csv")
    c = pd.read_csv(d / "detector_crossings.csv")
    det = pd.read_csv(d / "detector_observations.csv")
    e = pd.read_csv(d / "edie_cells.csv")
    summ = dict(l.split(": ", 1) for l in (d / "summary.txt").read_text().splitlines() if ": " in l)
    dt_s = float((d / "summary.txt").read_text().split("dt ")[1].split(" ")[0])
    sample = float(np.median(np.diff(np.sort(t.time_s.unique()))[:50]))
    hours = (t.time_s.max() - WARMUP_S) / 3600.0
    t = t[t.time_s > WARMUP_S]
    main = t[t.lane_id < 2]
    on_road = t[(t.position_m >= 0) & (t.position_m < sc.HIGHWAY_LENGTH_M)]
    v0 = on_road.vehicle_id.map(v.set_index("vehicle_id").v0_mps)
    delay_s = float((np.clip(1 - on_road.speed_mps / v0, 0, None) * sample).sum())
    down = c[(c.station == "downstream") & (c.time_s > WARMUP_S)]
    # entry queues (unmet demand): every arrival after the warm-up, its wait to enter
    t_end = t.time_s.max()
    q_wait_s, arrivals, unmet = 0.0, len(down), 0
    if (d / "entry_log.csv").exists():
        el = pd.read_csv(d / "entry_log.csv")
        el = el[el.arrival_s > WARMUP_S]
        arrivals, unmet = len(el), int(el.entered_s.isna().sum())
        q_wait_s = float((el.entered_s.fillna(t_end) - el.arrival_s).sum())
    cars = v.veh_type.isin(["car", "cav"]).sum()
    cav = t[t.veh_type == "cav"]
    e = e[(e.t_start_s >= WARMUP_S) & (e.density_vpm > 1)]
    top = analyze_traffic.top_flow_capacity(e.density_vpm.to_numpy(), e.flow_vph.to_numpy())
    parts = name.split("_")
    case = parts[0]
    row = {"experiment": exp, "run": name, "case": case, "seed": int(parts[-1][1:]),
           "dt_s": dt_s, "demand_scale": 1.0, "latency_s": float(summ.get("v2v_latency_s", 0.1)),
           "packet_loss": float(summ.get("v2v_packet_loss", 0)),
           "cav_share_of_cars": (v.veh_type == "cav").sum() / cars,
           "connected_share_of_cav_time": float(cav.connected.mean()) if len(cav) else 0.0,
           "mean_speed_mph": main.speed_mps.mean() * MPH,
           "congested_pct": 100 * congested_share(det),
           "time_stopped_veh_s": float((main.speed_mps < 2.0).sum() * sample),
           "hard_braking_veh_s": float((t.acceleration_mps2 < -3.0).sum() * sample),
           "total_delay_veh_h_per_h": delay_s / 3600.0 / hours,
           "delay_s_per_veh": delay_s / max(len(down), 1),
           "entry_wait_s_per_veh": q_wait_s / max(arrivals, 1),
           "delay_incl_queue_s_per_veh": (delay_s + q_wait_s) / max(arrivals, 1),
           "total_delay_incl_queue_veh_h_per_h": (delay_s + q_wait_s) / 3600.0 / hours,
           "unmet_demand_at_end_veh": unmet,
           "arrivals_after_warmup": arrivals,
           "throughput_vph": len(down) / hours,
           "capacity_top10_vph": top["qmax_vph"] if top else np.nan,
           "min_gap_m": float(t.gap_to_leader_m.min()),
           "min_accel_mps2": float(t.acceleration_mps2.min())}
    for p in parts[1:-1]:
        if p.startswith("d") and not p.startswith("dt"):
            row["demand_scale"] = float(p[1:])
    if exp == "main" and case.startswith("cacc"):
        row["platoon_sizes"] = " ".join(map(str, platoon_sizes(t)))
    return row


def collect(runs: Path, out: Path) -> pd.DataFrame:
    dirs = sorted(p for p in runs.glob("*/*") if (p / "summary.txt").exists())
    with ProcessPoolExecutor() as pool:
        rows = list(pool.map(run_metrics, dirs, chunksize=4))
    df = pd.DataFrame(rows)
    df.drop(columns=["platoon_sizes"], errors="ignore").to_csv(out / "metrics_all.csv", index=False)
    return df


def ci95(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return np.nan
    from scipy import stats
    return float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))


def summarize(df, by, cols):
    rows = []
    for key, g in df.groupby(by, sort=False):
        key = key if isinstance(key, tuple) else (key,)
        r = dict(zip(by, key))
        r["runs"] = len(g)
        for ccol in cols:
            r[ccol] = g[ccol].mean()
            r[ccol + "_ci95"] = ci95(g[ccol])
        rows.append(r)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ figure helpers
def style(ax, ygrid=True):
    if ygrid:
        ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


POS = {"none": 0.0, "acc25": 0.82, "cacc25": 1.18, "acc50": 1.82, "cacc50": 2.18}


def grouped_bars(ax, df, col, dec=1, scale=1.0):
    """Bars at 0% / 25% / 50%: grey = No CAV, blue = CAV, orange = CACC.
    Bar = mean over seeds, black line = 95% confidence interval, dots = seeds."""
    rng = np.random.default_rng(0)
    for case in CASES:
        vals = df[df.case == case][col].to_numpy() * scale
        if not len(vals):
            continue
        m, ci, x = vals.mean(), ci95(vals), POS[case]
        ax.bar(x, m, width=0.34, color=color(case), zorder=2)
        ax.scatter(x + rng.uniform(-0.09, 0.09, len(vals)), vals, s=7, color=INK, alpha=0.35, lw=0, zorder=3)
        ax.errorbar(x, m, yerr=ci, color=INK, lw=1.4, capsize=3, zorder=4)
        ax.text(x, -0.02, f"{m:,.{dec}f}", transform=ax.get_xaxis_transform(), ha="center", va="top",
                fontsize=8, color=INK)
    ax.set_xticks([0, 1, 2], ["0% CAVs", "25% CAVs", "50% CAVs"])
    ax.tick_params(axis="x", pad=14, length=0)
    style(ax)


def case_legend(fig, y=1.02):
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=COLOR["none"], label="No CAV (all human)"),
                        Patch(color=COLOR["acc"], label="CAV (ACC, no communication)"),
                        Patch(color=COLOR["cacc"], label="CAV + CACC (V2V)")],
               loc="upper center", ncol=3, bbox_to_anchor=(0.5, y), fontsize=9)


# ------------------------------------------------------------------ figures
def fig_headline(df, out):
    d = df[df.experiment == "main"]
    panels = (("mean_speed_mph", "Average mainline speed (mph)", 1),
              ("congested_pct", "Congested detector intervals (%)", 1),
              ("time_stopped_veh_s", "Time stopped (veh-s per run)", 0),
              ("delay_incl_queue_s_per_veh", "Average delay per vehicle (s)", 1))
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.9), constrained_layout=True)
    for ax, (col, title, dec) in zip(axes, panels):
        grouped_bars(ax, d, col, dec)
        ax.set_title(title, loc="left", fontsize=10)
    case_legend(fig, 1.08)
    fig.savefig(out / "fig01_headline.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def cells(runs, exp, case):
    fs = sorted((runs / exp).glob(f"{case}_s*/edie_cells.csv"))
    e = pd.concat([pd.read_csv(f).assign(seed=f.parent.name) for f in fs])
    return e[(e.t_start_s >= WARMUP_S) & (e.density_vpm > 1)]


def fig_fundamental(runs, df, out):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), sharey=True, constrained_layout=True)
    caps = df[df.experiment == "main"].groupby("case").capacity_top10_vph.mean()
    for ax, case in zip(axes, ("none", "acc50", "cacc50")):
        e = cells(runs, "main", case)
        k, q = e.density_vpm.to_numpy(), e.flow_vph.to_numpy()
        ax.scatter(k, q, s=3, lw=0, alpha=0.18, color=color(case), label="Edie cells (20 seeds)")
        sm = analyze_traffic.fit_smooth_curve(k, q)
        ax.plot(sm["k_vpm"], sm["q_vph"], color=INK, lw=2.0, label="trend line along the top of the data")
        ax.axhline(caps[case], color="#b42318", lw=1.5, ls="--",
                   label=f"capacity (avg of top-10 cells per run) {caps[case]:,.0f}")
        ax.set(xlim=(0, 160), ylim=(0, 3200), xlabel="density k (veh/mi/lane)")
        slow = 100 * (e.speed_mph < 30).mean()
        ax.set_title(f"{NAME[case]}: {slow:.0f}% of cells below 30 mph", loc="left", fontsize=10)
        ax.legend(loc="upper right", fontsize=8, markerscale=4)
        style(ax)
        ax.grid(axis="x", color=GRID, lw=0.8)
    axes[0].set_ylabel("flow q (veh/h/lane)")
    fig.savefig(out / "fig02_fundamental.png", dpi=200)
    plt.close(fig)


def fig_capacity(df, out):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), constrained_layout=True)
    grouped_bars(axes[0], df[df.experiment == "main"], "capacity_top10_vph", 0)
    axes[0].set_ylim(1800, None)
    axes[0].set_title("Capacity: avg of 10 highest-flow cells (veh/h/lane), base demand", loc="left", fontsize=10)
    hi = df[(df.experiment == "demand") & (df.demand_scale == 1.2)]
    grouped_bars(axes[1], hi, "throughput_vph", 0)
    axes[1].set_ylim(3000, None)
    axes[1].set_title(f"Throughput at 925 m (veh/h), demand {1.2 * BASE_DEMAND_VPH:,.0f} veh/h", loc="left",
                      fontsize=10)
    case_legend(fig, 1.1)
    fig.savefig(out / "fig03_capacity.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_demand(df, out):
    d = pd.concat([df[df.experiment == "demand"], df[(df.experiment == "main") & (df.seed <= 10)]])
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True)
    for case in CASES:
        g = d[d.case == case].groupby("demand_scale")
        x = np.array(sorted(g.groups)) * BASE_DEMAND_VPH
        ls = "-" if case.endswith("50") or case == "none" else "--"
        for ax, col in zip(axes, ("throughput_vph", "mean_speed_mph", "delay_incl_queue_s_per_veh")):
            m = g[col].mean().to_numpy()
            ci = g[col].apply(ci95).to_numpy()
            off = {"none": -12, "acc25": -6, "cacc25": 0, "acc50": 6, "cacc50": 12}[case]
            ax.errorbar(x + off, m, yerr=ci, fmt=ls, color=color(case), lw=2, marker="o", ms=4,
                        elinewidth=0.9, capsize=2, label=NAME[case])
    xs = np.array([0.9, 1.2]) * BASE_DEMAND_VPH
    axes[0].plot(xs, xs, color=INK2, lw=0.8, ls=":", label="throughput = demand")
    axes[0].set(xlabel="total demand (veh/h)", ylabel="throughput at 925 m (veh/h)")
    axes[1].set(xlabel="total demand (veh/h)", ylabel="average mainline speed (mph)")
    axes[2].set(xlabel="total demand (veh/h)", ylabel="delay per vehicle incl. entry-queue wait (s)")
    axes[0].legend(fontsize=8)
    for ax in axes:
        style(ax)
    fig.savefig(out / "fig04_demand.png", dpi=200)
    plt.close(fig)


def fig_time_space(runs, out, seed):
    fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True, constrained_layout=True)
    norm, cmap = plt.Normalize(0, 70), plt.get_cmap("Greys_r")
    for ax, case in zip(axes, ("none", "acc50", "cacc50")):
        t = pd.read_csv(runs / "main" / f"{case}_s{seed}" / "trajectories.csv")
        t = t[t.lane_id == 1].sort_values(["vehicle_id", "time_s"])
        segs, cols, link = [], [], []
        for _, g in t.groupby("vehicle_id"):
            tt, xx = g.time_s.to_numpy(), g.position_m.to_numpy()
            vv, cc = g.speed_mps.to_numpy() * MPH, g.connected.to_numpy()
            brk = np.where(np.diff(tt) > 1.5)[0] + 1
            for a, b in zip(np.r_[0, brk], np.r_[brk, len(tt)]):
                if b - a < 2:
                    continue
                p = np.column_stack([tt[a:b], xx[a:b]])
                segs += list(np.stack([p[:-1], p[1:]], axis=1))
                cols += list(vv[a:b - 1])
                link += list(cc[a:b - 1])
        segs, cols, link = np.array(segs), np.array(cols), np.array(link, bool)
        lc = LineCollection(segs[~link], cmap=cmap, norm=norm, linewidths=0.5)
        lc.set_array(cols[~link])
        ax.add_collection(lc)
        if link.any():
            ax.add_collection(LineCollection(segs[link], colors=COLOR["cacc"], linewidths=0.7, alpha=0.8))
        ax.axhspan(sc.MERGE_ZONE_START_M, sc.MERGE_ZONE_END_M, color="#f3efe6", zorder=0)
        for td in (400, 800):
            ax.annotate("", xy=(td, 1000), xytext=(td, 1070),
                        arrowprops=dict(arrowstyle="-|>", color="#b42318", lw=1.4), annotation_clip=False)
        ax.set(xlim=(0, 1200), ylim=(0, 1000), ylabel="position x (m)")
        extra = " (orange = CAV driving in CACC mode)" if case == "cacc50" else ""
        ax.set_title(f"{NAME[case]}, lane 1, seed {seed}{extra}", loc="left", fontsize=10)
    axes[-1].set_xlabel("time t (s)")
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=axes, shrink=0.6, pad=0.01)
    cb.set_label("speed (mph), darker = slower")
    fig.savefig(out / "fig05_time_space.png", dpi=170)
    plt.close(fig)


def platoon_test(mode, decel, latency=0.1, loss=0.0, brake_s=2.0, v_lead=15.0, n=10):
    """Leader + n followers on an empty road; the leader brakes at `decel` for
    brake_s seconds. Returns the speed dip (m/s) of every vehicle, the closest gap."""
    from constants import vehicle_constants as vc
    from simulator import HighwaySimulator
    from vehicles import Vehicle, CAVVehicle
    old = vc.FORCED_BRAKE_ACCELERATION_MPS2
    vc.FORCED_BRAKE_ACCELERATION_MPS2 = decel
    sim = HighwaySimulator(dt_s=0.1, seed=1)
    sim.demand_vph = {0: 0.0, 1: 0.0, 2: 0.0}
    sim.length_m = 1e9
    sim._process_discretionary_lane_changes = lambda: None
    sim.cacc_enabled, sim.v2v_latency_s, sim.v2v_packet_loss = mode == "cacc", latency, loss
    vs = []
    for i in range(n + 1):
        kw = dict(vehicle_id=i, veh_type="car", lane_id=1, visual_lane=1.0, position_m=5000 - i * 30.0,
                  speed_mps=v_lead, length_m=4.5, v0_mps=30.0, T_s=1.2, a_mps2=1.6, b_mps2=2.0, s0_m=2.0,
                  politeness=0.25, driver_z_score=0.0, reaction_time_s=0.7)
        if mode in ("acc", "cacc"):
            kw.update(T_s=1.0, a_mps2=1.5, b_mps2=3.0, reaction_time_s=0.1)
            veh = CAVVehicle(**kw)
            veh.cacc = mode == "cacc"
        else:
            veh = Vehicle(**kw)
        vs.append(veh)
    vs[0].v0_mps = v_lead
    if mode == "human":
        vs[0].a_mps2 = 3.0
    sim.lanes[1] = vs
    base, mins, min_gap = None, [99.0] * (n + 1), 99.0
    for k in range(3000):
        t = k * 0.1
        if 200 <= t < 200 + brake_s:
            vs[0].forced_brake_timer_s = 0.2
        sim.step()
        if abs(t - 199.9) < 1e-6:
            base = [x.speed_mps for x in vs]
        if t >= 200:
            mins = [min(m, x.speed_mps) for m, x in zip(mins, vs)]
            min_gap = min(min_gap, min(vs[i - 1].position_m - vs[i].position_m - 4.5 for i in range(1, n + 1)))
    vc.FORCED_BRAKE_ACCELERATION_MPS2 = old
    return [b - m for b, m in zip(base, mins)], min_gap


def fig_string_stability(out):
    tests = [("human", "Human drivers (IDM, 0.7 s reaction)", COLOR["none"], "-", {}),
             ("acc", "CAV (ACC, 1.0 s gap)", COLOR["acc"], "-", {}),
             ("cacc", "CACC, 0.6 s gap, V2V delay 0.1 s", COLOR["cacc"], "-", {}),
             ("cacc", "CACC, V2V delay 0.5 s", COLOR["cacc"], "--", {"latency": 0.5})]
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=False, constrained_layout=True)
    for ax, (decel, dur, title) in zip(axes, ((-2.5, 3.6, "Mild braking: leader slows 9 m/s at 2.5 m/s²"),
                                              (-4.5, 2.0, "Hard braking: leader slows 9 m/s at 4.5 m/s²"))):
        for mode, lab, col, ls, kw in tests:
            dips, gap = platoon_test(mode, decel, brake_s=dur, **kw)
            ax.plot(range(11), dips, ls, marker="o", ms=4, color=col, lw=2, label=lab)
            rows.append({"braking_mps2": decel, "test": lab, "first_follower_dip_mps": round(dips[1], 2),
                         "tenth_follower_dip_mps": round(dips[-1], 2),
                         "amplification_ratio": round(dips[-1] / dips[1], 2), "closest_gap_m": round(gap, 2),
                         "dips": " ".join(f"{d:.2f}" for d in dips)})
        ax.set(xlabel="position in the line (0 = leader that brakes)", ylabel="speed dip (m/s)", ylim=(0, 15))
        ax.set_xticks(range(11))
        ax.set_title(title, loc="left", fontsize=10)
        style(ax)
    axes[0].legend(fontsize=8, loc="lower left")
    fig.savefig(out / "fig06_string_stability.png", dpi=200)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(out / "table_string_stability.csv", index=False)


def fig_v2v(df, out):
    """CACC 50% with worse and worse V2V: bars = mean of 10 seeds with 95% CI;
    dashed line = CAV 50% without any V2V (same 10 seeds)."""
    d = df[df.experiment == "v2v"]
    acc = df[(df.experiment == "main") & (df.case == "acc50") & (df.seed <= 10)]
    panels = (("mean_speed_mph", "Average speed (mph)", 1, (44, 54)),
              ("congested_pct", "Congested detector intervals (%)", 1, (0, None)),
              ("delay_incl_queue_s_per_veh", "Average delay per vehicle (s)", 1, (0, None)),
              ("connected_share_of_cav_time", "CAV time in CACC mode (%)", 0, (0, 50)))
    lat, loss = sorted(d.latency_s.unique()), sorted(d.packet_loss.unique())
    shades = ["#f4b183", "#e0662b", "#9c3d12"]
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.9), constrained_layout=True)
    for ax, (col, title, dec, ylim) in zip(axes, panels):
        scale = 100 if col == "connected_share_of_cav_time" else 1
        for i, la in enumerate(lat):
            for j, lo in enumerate(loss):
                vals = d[(d.latency_s == la) & (d.packet_loss == lo)][col].to_numpy() * scale
                x = i + (j - 1) * 0.27
                ax.bar(x, vals.mean(), width=0.25, color=shades[j], label=f"{int(100 * lo)}% packet loss" if i == 0 else None)
                ax.errorbar(x, vals.mean(), yerr=ci95(vals), color=INK, lw=1.1, capsize=2)
        if col != "connected_share_of_cav_time":
            ref = acc[col].mean()
            ax.axhline(ref, color=COLOR["acc"], lw=1.6, ls="--", label="CAV 50% without V2V (same seeds)")
        ax.set_xticks(range(len(lat)), [f"{la:.1f} s" for la in lat])
        ax.set_xlabel("V2V latency")
        ax.set_ylim(*ylim)
        ax.set_title(title, loc="left", fontsize=10)
        style(ax)
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.09), fontsize=9)
    fig.savefig(out / "fig07_v2v.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_strong(df, out):
    d = df[df.experiment == "strong"]
    panels = (("mean_speed_mph", "Average speed (mph)", 1),
              ("congested_pct", "Congested detector intervals (%)", 1),
              ("hard_braking_veh_s", "Hard braking < −3 m/s² (veh-s)", 0),
              ("min_gap_m", "Closest gap in the run (m)", 2))
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.9), constrained_layout=True)
    for ax, (col, title, dec) in zip(axes, panels):
        grouped_bars(ax, d, col, dec)
        ax.set_title(title, loc="left", fontsize=10)
    case_legend(fig, 1.08)
    fig.savefig(out / "fig08_strong.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_safety(df, out):
    d = df[df.experiment == "main"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), constrained_layout=True)
    grouped_bars(axes[0], d, "min_gap_m", 2)
    axes[0].set_title("Closest gap between any two vehicles (m)", loc="left", fontsize=10)
    grouped_bars(axes[1], d, "hard_braking_veh_s", 0)
    axes[1].set_title("Hard braking < −3 m/s² (veh-s per run)", loc="left", fontsize=10)
    case_legend(fig, 1.1)
    fig.savefig(out / "fig09_safety.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_connection(df_raw, out):
    d = df_raw[(df_raw.experiment == "main") & df_raw.case.str.startswith("cacc")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), constrained_layout=True)
    for i, case in enumerate(("cacc25", "cacc50")):
        g = d[d.case == case]
        vals = 100 * g.connected_share_of_cav_time.to_numpy()
        axes[0].bar(i, vals.mean(), width=0.5, color=COLOR["cacc"], alpha=0.55 if case == "cacc25" else 1)
        axes[0].errorbar(i, vals.mean(), yerr=ci95(vals), color=INK, capsize=3)
        axes[0].text(i, vals.mean() + 2, f"{vals.mean():.0f}%", ha="center", fontsize=9)
        sizes = np.concatenate([np.array(s.split(), int) for s in g.platoon_sizes.fillna("") if s])
        counts = np.bincount(sizes, minlength=9)[2:9]
        axes[1].bar(np.arange(2, 9) + (i - 0.5) * 0.38, 100 * counts / counts.sum(), width=0.38,
                    color=COLOR["cacc"], alpha=0.55 if case == "cacc25" else 1, label=NAME[case])
    axes[0].set_xticks([0, 1], ["CACC 25%", "CACC 50%"])
    axes[0].set_ylabel("% of CAV driving time")
    axes[0].set_title("CAVs driving in CACC mode (directly behind a connected CAV)", loc="left", fontsize=10)
    axes[1].set(xlabel="platoon size (vehicles linked by V2V)", ylabel="% of platoons")
    axes[1].set_title("CACC platoon sizes", loc="left", fontsize=10)
    axes[1].legend(fontsize=8)
    for ax in axes:
        style(ax)
    fig.savefig(out / "fig10_connection.png", dpi=200)
    plt.close(fig)


def paired_table(df):
    """Same seed = same human drivers and arrivals, so compare cases seed by seed:
    mean difference (B - A), its 95% CI and a paired t-test p-value."""
    from scipy import stats
    pairs = [("main", "none", "acc50"), ("main", "acc50", "cacc50"), ("main", "acc25", "cacc25"),
             ("main", "none", "cacc50"), ("demand", "acc50", "cacc50"), ("strong", "acc50", "cacc50")]
    cols = ["mean_speed_mph", "congested_pct", "delay_s_per_veh", "delay_incl_queue_s_per_veh",
            "time_stopped_veh_s", "hard_braking_veh_s", "capacity_top10_vph", "throughput_vph", "min_gap_m"]
    rows = []
    for exp, a, b in pairs:
        d = df[df.experiment == exp]
        if exp == "demand":
            d = d[d.demand_scale == 1.2]
        A = d[d.case == a].set_index("seed")
        B = d[d.case == b].set_index("seed")
        seeds = A.index.intersection(B.index)
        for col in cols:
            diff = (B.loc[seeds, col] - A.loc[seeds, col]).to_numpy()
            p = stats.ttest_rel(B.loc[seeds, col], A.loc[seeds, col]).pvalue if len(seeds) > 1 else np.nan
            rows.append({"experiment": exp + (" (demand x1.2)" if exp == "demand" else ""),
                         "comparison": f"{NAME[b]} minus {NAME[a]}", "metric": col, "seeds": len(seeds),
                         "mean_A": round(A.loc[seeds, col].mean(), 3), "mean_B": round(B.loc[seeds, col].mean(), 3),
                         "difference": round(diff.mean(), 3), "ci95": round(ci95(diff), 3),
                         "percent_change": round(100 * diff.mean() / A.loc[seeds, col].mean(), 1)
                         if A.loc[seeds, col].mean() else np.nan,
                         "p_value": round(float(p), 4)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="output/final")
    ap.add_argument("--out", default="output/final_report")
    ap.add_argument("--seed-time-space", type=int, default=1)
    args = ap.parse_args()
    runs, out = Path(args.runs), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df_raw = collect(runs, out)
    df = df_raw.copy()
    cols = ["mean_speed_mph", "congested_pct", "time_stopped_veh_s", "hard_braking_veh_s",
            "total_delay_veh_h_per_h", "delay_s_per_veh", "delay_incl_queue_s_per_veh",
            "total_delay_incl_queue_veh_h_per_h", "unmet_demand_at_end_veh", "throughput_vph", "capacity_top10_vph",
            "min_gap_m", "min_accel_mps2", "cav_share_of_cars", "connected_share_of_cav_time"]
    order = {c: i for i, c in enumerate(CASES)}
    def tidy(t):
        keys = [c for c in ("demand_scale", "latency_s", "packet_loss", "dt_s", "case") if c in t.columns]
        return t.sort_values(by=keys, key=lambda s: s.map(order) if s.name == "case" else s).round(3)
    main_df = df[df.experiment == "main"]
    tidy(summarize(main_df, ["case"], cols)).to_csv(out / "table_main.csv", index=False)
    tidy(summarize(main_df, ["case"], ["capacity_top10_vph", "throughput_vph"])).to_csv(
        out / "table_capacity.csv", index=False)
    dem = pd.concat([df[df.experiment == "demand"], main_df[main_df.seed <= 10]])
    tidy(summarize(dem, ["demand_scale", "case"], ["throughput_vph", "mean_speed_mph", "congested_pct",
                                                   "delay_s_per_veh", "delay_incl_queue_s_per_veh",
                                                   "unmet_demand_at_end_veh"])).to_csv(out / "table_demand.csv", index=False)
    tidy(summarize(df[df.experiment == "strong"], ["case"], cols)).to_csv(out / "table_strong.csv", index=False)
    tidy(summarize(df[df.experiment == "v2v"], ["latency_s", "packet_loss"],
                   ["mean_speed_mph", "congested_pct", "delay_s_per_veh", "connected_share_of_cav_time",
                    "min_gap_m"])).to_csv(out / "table_v2v.csv", index=False)
    dtt = pd.concat([df[df.experiment == "dt"], main_df[main_df.seed <= 5]])
    tidy(summarize(dtt, ["dt_s", "case"], ["mean_speed_mph", "congested_pct", "min_gap_m"])).to_csv(
        out / "table_dt.csv", index=False)

    paired_table(df).to_csv(out / "table_paired.csv", index=False)
    fig_headline(df, out)
    fig_fundamental(runs, df, out)
    fig_capacity(df, out)
    fig_demand(df, out)
    fig_time_space(runs, out, args.seed_time_space)
    fig_string_stability(out)
    fig_v2v(df, out)
    fig_strong(df, out)
    fig_safety(df, out)
    fig_connection(df_raw, out)
    print(f"wrote figures and tables to {out}/")
    print(pd.read_csv(out / "table_main.csv").to_string())


if __name__ == "__main__":
    main()
