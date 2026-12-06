"""Paper-style learning curves (Fig. 4 / 5 / 6) from finished runs.

Reads only <run>/train_log.json (and config.json); no model is loaded or run.
Works for train.py runs and for train_baselines.py (SB3) runs.

py -3.11 plot_logs.py              # all figures (4, 5, 6) with the default runs below -> results/paper
py -3.11 plot_logs.py --fig 4      # one figure; --fig 4 5 for several
py -3.11 plot_logs.py --fig 4 --runs PPO=runs/ppo_paper_s0 HPA-PPO=runs/hpa_paper_s0   # other runs

Default runs per figure: see FIGS[n]["runs"]; runs whose folder does not exist yet
are skipped (e.g. the Fig. 6 baselines before they are trained).

Several seeds: NAME=path_s0,path_s1,path_s2  -> mean curve +- std band.

Numbers (printed and saved to summary_fig<N>.json): mean reward over the last
`--last` episodes (paper: final 200 episodes) inside the plotted range, and the
improvement of the reference method over each other one,
    (R_ref - R_k) / |R_k| * 100 %        (rewards are negative)
The paper does not give this formula; it is an assumption (see README).
"""
import argparse
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))

# ---- appearance of the paper's figures (colours / line styles / x range) and default runs
FIGS = {
    4: dict(xmax=800, ref="HPA-PPO",
            runs=["PPO=runs/ppo_paper_s0", "HPA-PPO=runs/hpa_paper_s0"], styles={
        "PPO": dict(color="#ff9a3c", ls="-"),
        "HPA-PPO": dict(color="#e3262b", ls="-")}),
    5: dict(xmax=400, ref="4", paper_pct={"1": 44.9, "2": 37.9, "3": 21.6},
            runs=["1=runs/abl_none_s0", "2=runs/abl_type_s0", "3=runs/abl_ppn_s0", "4=runs/hpa_paper_s0"], styles={
        "1": dict(color="#7f7f7f", ls="--"),
        "2": dict(color="#ff8c1a", ls="-."),
        "3": dict(color="#1f8fff", ls=":"),
        "4": dict(color="#e3262b", ls="-")}),
    6: dict(xmax=400, ref="HPA-PPO",
            runs=["HPA-PPO=runs/hpa_paper_s0", "DQN=runs/dqn_s0", "DDPG=runs/ddpg_s0", "TD3=runs/td3_s0",
                  "SAC=runs/sac_s0"], styles={
        "HPA-PPO": dict(color="#e3262b", ls="-"),
        "DQN": dict(color="#2ca02c", ls="--"),
        "DDPG": dict(color="#9467bd", ls="-."),
        "TD3": dict(color="#e377c2", ls=":"),
        "SAC": dict(color="#b5b51f", ls="-", marker="+", markevery=12, ms=4)}),
}
FALLBACK = ["#1f77b4", "#8c564b", "#17becf", "#bcbd22", "#7f7f7f"]


def load_returns(path):
    f = os.path.join(path, "train_log.json")
    if not os.path.exists(f):
        sys.exit(f"missing {f}")
    with open(f) as fh:
        return np.array([r["ret"] for r in json.load(fh)], dtype=float)


def load_env_cfg(path):
    f = os.path.join(path, "config.json")
    if not os.path.exists(f):
        return None
    with open(f) as fh:
        return json.load(fh).get("env")


def smooth(x, k):
    """Trailing moving average with the same length (window grows at the start)."""
    if k <= 1:
        return x.copy()
    c = np.cumsum(np.insert(x, 0, 0.0))
    i = np.arange(1, len(x) + 1)
    lo = np.maximum(0, i - k)
    return (c[i] - c[lo]) / (i - lo)


def default_runs(fig):
    """Default runs of a figure (paths relative to this script); missing folders are skipped."""
    keep = []
    for item in FIGS[fig]["runs"]:
        name, path = item.split("=", 1)
        full = os.path.join(HERE, path)
        if os.path.exists(os.path.join(full, "train_log.json")):
            keep.append(f"{name}={full}")
        else:
            print(f"Fig. {fig}: skipping {name} ({path} not trained yet)")
    return keep


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--fig", type=int, nargs="+", default=sorted(FIGS), choices=sorted(FIGS),
                    help="figure(s) to draw (default: all)")
    ap.add_argument("--runs", nargs="+", help="NAME=path[,path,...] (several paths = seeds); "
                    "default: the runs listed in FIGS for each figure")
    ap.add_argument("--out", default=os.path.join(HERE, "results", "paper"))
    ap.add_argument("--smooth", type=int, default=5, help="moving-average window (1 = no smoothing)")
    ap.add_argument("--last", type=int, default=200, help="final episodes averaged (paper: 200)")
    ap.add_argument("--max-episodes", type=int, help="episodes plotted/used (default: 800 for Fig.4, 400 for Fig.5/6)")
    ap.add_argument("--compare", help="reference method for the %% improvement (default: HPA-PPO, or 4 for Fig.5)")
    a = ap.parse_args(argv)
    if a.runs and len(a.fig) > 1:
        ap.error("--runs can only be used with a single --fig")
    for fig in a.fig:
        runs = a.runs or default_runs(fig)
        if len(runs) < 2:
            print(f"Fig. {fig}: fewer than 2 runs available, not drawn\n")
            continue
        plot_figure(fig, runs, a)


def plot_figure(fig_no, run_specs, a):
    spec = FIGS[fig_no]
    xmax = a.max_episodes or spec["xmax"]
    ref = a.compare or spec["ref"]
    os.makedirs(a.out, exist_ok=True)

    # ---------------------------------------------------------------- load
    runs, envs = {}, {}
    for item in run_specs:
        name, paths = item.split("=", 1)
        seeds = [load_returns(p)[:xmax] for p in paths.split(",")]
        n = min(len(s) for s in seeds)
        if any(len(s) != n for s in seeds):
            print(f"warning: {name}: seeds have different lengths, using the first {n} episodes of each")
        runs[name] = dict(paths=paths.split(","), R=np.stack([s[:n] for s in seeds]))
        for p in paths.split(","):
            envs[f"{name}:{p}"] = load_env_cfg(p)

    # all runs must use the same environment / reward, otherwise the curves are not comparable
    known = {k: v for k, v in envs.items() if v is not None}
    if known:
        k0, e0 = next(iter(known.items()))
        for k, e in known.items():
            diff = sorted(key for key in set(e0) | set(e) if json.dumps(e0.get(key)) != json.dumps(e.get(key)))
            if diff:
                print(f"WARNING: env config of {k} differs from {k0} in {diff} -> curves are not comparable")

    # ---------------------------------------------------------------- numbers
    summary, mean_last = {}, {}
    for name, r in runs.items():
        R = r["R"]
        n = R.shape[1]
        if n < xmax:
            print(f"warning: {name}: only {n} of {xmax} episodes")
        last = min(a.last, n)
        if last < a.last:
            print(f"warning: {name}: fewer than {a.last} episodes, averaging the last {last}")
        tail = R[:, n - last:]
        per_seed = tail.mean(1)
        mean_last[name] = float(per_seed.mean())
        summary[name] = dict(paths=r["paths"], seeds=len(r["paths"]), episodes=int(n),
                             last_n=int(last), episode_range=[int(n - last + 1), int(n)],
                             mean_last=float(per_seed.mean()),
                             std_over_episodes=float(tail.std()),
                             std_over_seeds=float(per_seed.std()) if len(per_seed) > 1 else None,
                             best_smoothed=float(smooth(R.mean(0), max(a.smooth, 1)).max()))
    impr = {}
    if ref in mean_last:
        for name, m in mean_last.items():
            if name != ref:
                impr[name] = (mean_last[ref] - m) / abs(m) * 100
    elif ref:
        print(f"note: reference '{ref}' not among the runs, no improvement computed")

    # print table
    print(f"\nFig. {fig_no}  (episodes 1..{xmax}, mean of the last {a.last} episodes)")
    print(f"{'method':10s} {'seeds':>5s} {'episodes':>8s}   {'mean reward (last N)':>22s}")
    for name, s in summary.items():
        sd = s["std_over_seeds"] if s["std_over_seeds"] is not None else s["std_over_episodes"]
        tag = "seeds" if s["std_over_seeds"] is not None else "episodes"
        print(f"{name:10s} {s['seeds']:5d} {s['episodes']:8d}   {s['mean_last']:10.1f} +- {sd:7.1f} ({tag})")
    if impr:
        print(f"\nimprovement of {ref}: (R_{ref} - R_k) / |R_k|")
        paper = spec.get("paper_pct", {})
        for name, v in impr.items():
            extra = f"   (paper: {paper[name]:.1f}%)" if name in paper else ""
            print(f"  vs {name:8s} {v:+7.1f}%{extra}")
    out_json = os.path.join(a.out, f"summary_fig{fig_no}.json")
    with open(out_json, "w") as fh:
        json.dump(dict(fig=fig_no, max_episodes=xmax, last=a.last, smooth=a.smooth, reference=ref,
                       formula="(R_ref - R_k) / |R_k| * 100", runs=summary,
                       improvement_pct=impr, paper_pct=spec.get("paper_pct")), fh, indent=2)

    # ---------------------------------------------------------------- figure
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    extra_i = 0
    for name, r in runs.items():
        st = spec["styles"].get(name)
        if st is None:
            st = dict(color=FALLBACK[extra_i % len(FALLBACK)], ls="-"); extra_i += 1
        R = r["R"]
        x = np.arange(1, R.shape[1] + 1)
        S = np.stack([smooth(s, a.smooth) for s in R])
        m = S.mean(0)
        ax.plot(x, m, lw=1.2, label=name, **st)
        if R.shape[0] > 1:
            sd = S.std(0)
            ax.fill_between(x, m - sd, m + sd, color=st["color"], alpha=0.18, lw=0)
    ax.set_xlim(0, xmax)
    ax.set_xlabel("Episode"); ax.set_ylabel("Reward")
    ax.grid(alpha=0.35, lw=0.6)
    ax.legend(loc="lower right", fontsize=9, framealpha=0.9)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(a.out, f"fig{fig_no}_reward.{ext}"), dpi=200)
    plt.close(fig)
    print(f"\nwrote {a.out}/fig{fig_no}_reward.png/.pdf and {out_json}")


if __name__ == "__main__":
    main(sys.argv[1:])
