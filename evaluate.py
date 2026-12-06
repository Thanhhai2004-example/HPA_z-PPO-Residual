"""Evaluate PID vs PPO vs HPA-PPO on the Sec. 4.3 scenario and redraw Fig. 4 / Fig. 7.

py -3.11 evaluate.py                                   # PID + DEFAULT_RUNS (paper preset) -> results/paper
py -3.11 evaluate.py --runs Type=runs/abl_type_s0 PPN=runs/abl_ppn_s0 --out results/abl   # other runs
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from hpa.env import QuadAttitudeEnv, EnvConfig
from hpa.ppo import PPOConfig, build_model, rollout

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_RUNS = ["PPO=runs/ppo_paper_s0", "HPA-PPO=runs/hpa_paper_s0"]   # used when --runs is not given

_BASE = {"PID": "#1f77b4", "PPO": "#ff7f0e", "HPA-PPO": "#2ca02c"}
_EXTRA = ["#9467bd", "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"]


class _Colors(dict):
    def get(self, k, default=None):
        if k not in self:
            self[k] = _BASE.get(k, _EXTRA[len([x for x in self if x not in _BASE]) % len(_EXTRA)])
        return self[k]


COLORS = _Colors()


def load_run(path, ckpt="best.pt"):
    cfg = json.load(open(os.path.join(path, "config.json")))
    pc = PPOConfig(**cfg["ppo"])
    env_cfg = cfg["env"]
    env_cfg["kf"] = tuple(env_cfg["kf"])
    ec = EnvConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in env_cfg.items()})
    m = build_model(pc, ec)
    f = os.path.join(path, ckpt)
    if not os.path.exists(f):
        f = os.path.join(path, "last.pt")
    m.load_state_dict(torch.load(f, map_location="cpu"))
    m.eval()
    return m, pc, ec


class ZeroPolicy(torch.nn.Module):
    """Pure PID: residual = 0."""

    @torch.no_grad()
    def act(self, hist, prev, deterministic=True):
        return torch.zeros(1, 3), torch.zeros(1), torch.zeros(1)


def metrics(e_rad, skip=0):
    e = np.rad2deg(e_rad[skip:])
    return dict(RMSE=np.sqrt((e ** 2).mean(0)).tolist(), MAE=np.abs(e).mean(0).tolist())


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", help="NAME=path (default: " + " ".join(DEFAULT_RUNS) + ")")
    ap.add_argument("--out", help="default: results/paper with the default runs, results otherwise")
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--seconds", type=float, default=10.0, help="time window plotted (Fig. 7 uses 10 s)")
    ap.add_argument("--error-sign", default="paper", choices=["paper", "eq2"],
                    help="error curve plotted: 'paper' = eta - eta_d (sign of the paper's Fig. 7), "
                         "'eq2' = eta_d - eta (Eq. 2). RMSE/MAE do not depend on it")
    a = ap.parse_args(argv)
    esign = -1.0 if a.error_sign == "paper" else 1.0
    if a.runs is None:
        a.runs = [f"{n}={os.path.join(HERE, p)}" for n, p in (s.split("=", 1) for s in DEFAULT_RUNS)]
        a.out = a.out or os.path.join(HERE, "results", "paper")
    a.out = a.out or "results"
    os.makedirs(a.out, exist_ok=True)

    init = np.zeros(6)
    results, logs = {}, {}
    base_ec = EnvConfig()
    ctrls = [("PID", ZeroPolicy(), base_ec)]
    for spec in a.runs:
        name, path = spec.split("=", 1)
        m, pc, ec = load_run(path, a.ckpt)
        ctrls.append((name, m, ec))
    for name, m, ec in ctrls:
        env = QuadAttitudeEnv(ec, seed=123)
        lg = rollout(m, env, ec.H, deterministic=True, init_state=init, record=True)
        logs[name] = lg
        results[name] = dict(return_=lg["ep_ret"], steps=lg["steps"], **metrics(lg["e"]),
                             steady=metrics(lg["e"], skip=int(2.0 / ec.dt)) if lg["steps"] > int(2.0 / ec.dt) else None)
        print(f"{name:8s} return {lg['ep_ret']:9.1f}  RMSE(deg) {np.round(results[name]['RMSE'], 3)}  "
              f"MAE(deg) {np.round(results[name]['MAE'], 3)}")
    json.dump(results, open(os.path.join(a.out, "metrics.json"), "w"), indent=2)

    # ---------------- Fig. 7 style plot
    labels = ["Roll", "Pitch", "Yaw"]
    fig, ax = plt.subplots(3, 2, figsize=(12, 8.5))
    for i in range(3):
        ref_drawn = False
        for name, lg in logs.items():
            t = lg["t"]; msk = t <= a.seconds
            if not ref_drawn:
                ax[i, 0].plot(t[msk], np.rad2deg(lg["eta_d"][msk, i]), "k--", lw=1.2, label="Ref")
                ref_drawn = True
            ax[i, 0].plot(t[msk], np.rad2deg(lg["eta"][msk, i]), lw=1.1, label=name, color=COLORS.get(name))
            ax[i, 1].plot(t[msk], esign * np.rad2deg(lg["e"][msk, i]), lw=1.1, label=name, color=COLORS.get(name))
        ax[i, 0].set_ylabel(f"{labels[i]} (deg)"); ax[i, 1].set_ylabel(f"{labels[i]} error (deg)")
        for j in range(2):
            ax[i, j].set_xlabel("Time (s)"); ax[i, j].grid(alpha=.3); ax[i, j].legend(fontsize=7, ncol=5, loc="upper right")
    ax[0, 0].set_title("(a) Tracking performance"); ax[0, 1].set_title("(b) Tracking errors")
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "fig7_tracking.png"), dpi=140); plt.close(fig)

    # ---------------- RMSE / MAE bar chart (Fig. 9 / 13 style)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    names = list(results)
    w = 0.8 / len(names)
    for k, met in enumerate(["RMSE", "MAE"]):
        for j, n in enumerate(names):
            vals = results[n][met]
            b = ax[k].bar(np.arange(3) + j * w, vals, w, label=n, color=COLORS.get(n))
            ax[k].bar_label(b, fmt="%.2f", fontsize=7)
        ax[k].set_xticks(np.arange(3) + w * (len(names) - 1) / 2, labels)
        ax[k].set_ylabel(f"{met} (deg)"); ax[k].set_title(met); ax[k].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "metrics_bar.png"), dpi=140); plt.close(fig)

    # ---------------- Fig. 4 style learning curves
    fig, ax = plt.subplots(figsize=(7, 4))
    for spec in a.runs:
        name, path = spec.split("=", 1)
        tl = json.load(open(os.path.join(path, "train_log.json")))
        r = np.array([x["ret"] for x in tl])
        ax.plot(np.arange(1, len(r) + 1), r, lw=1, alpha=.35, color=COLORS.get(name))
        k = 5
        sm = np.convolve(r, np.ones(k) / k, mode="valid") if len(r) >= k else r
        ax.plot(np.arange(k, k + len(sm)), sm, lw=1.8, label=name, color=COLORS.get(name))
    if "PID" in results:
        ax.axhline(results["PID"]["return_"], color=COLORS.get("PID"), ls=":", label="PID only (deterministic)")
    ax.set_xlabel("Episode"); ax.set_ylabel("Episode reward"); ax.grid(alpha=.3); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "train_curves.png"), dpi=140); plt.close(fig)  # paper-style Fig. 4: plot_logs.py


if __name__ == "__main__":
    main(sys.argv[1:])
