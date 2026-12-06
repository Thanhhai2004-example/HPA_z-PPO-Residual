"""Plot KL and clip fraction per episode from a training console log (runs/<name>.log).

py -3.11 plot_stats.py                    # the default runs below
py -3.11 plot_stats.py hpa_paper_s0       # one run (name of runs/<name>.log, or a path to a .log file)

Output: one figure per quantity, in its own folder per run
    results/stats_<name>/kl.png, clip.png

The values are the ones printed during training (hpa/ppo.py):
  KL   = mean(log pi_old - log pi_new) over the K epochs of one PPO update
  Clip = fraction of samples with |pi_new/pi_old - 1| > 0.2   (0..1)
Logs written by PowerShell Tee-Object are UTF-16; both UTF-16 and UTF-8 are read.
Old fast-preset logs (archive/fast_preset_2026-11-18/runs/hpa.log, ...) have no Clip column; only KL is drawn for them.
"""
import os
import re
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT = ["hpa_paper_s0", "ppo_paper_s0", "abl_none_s0", "abl_type_s0", "abl_ppn_s0"]
SMOOTH = 10   # moving-average window (episodes)

# current format: "[HPA] Ep  12/800 | Reward ... | KL 0.0111 | Clip 0.081 | Std 0.134 | ..."
NEW = re.compile(r"Ep\s+(\d+)/\d+.*?KL\s+([\d.eE+-]+)\s*\|\s*Clip\s+([\d.eE+-]+)\s*\|\s*Std\s+([\d.eE+-]+)")
# old fast-preset format: "[hpa] ep    1  ret ... kl 0.0277 std 0.136 ..."
OLD = re.compile(r"\]\s+ep\s+(\d+)\s.*?\skl\s+([\d.eE+-]+)\s+std\s+([\d.eE+-]+)")

PLOTS = [  # key, file, y label, use log scale
    ("kl", "kl.png", "KL divergence", True),
    ("clip", "clip.png", "Clip fraction", False),
]


def read_text(path):
    b = open(path, "rb").read()
    enc = "utf-16" if b[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8"
    return b.decode(enc, errors="replace")


def parse_log(path):
    """Returns {episode: dict(kl, clip, std)}; a resumed run may repeat episodes, the last line wins."""
    rows = {}
    for line in read_text(path).splitlines():
        m = NEW.search(line)
        if m:
            rows[int(m[1])] = dict(kl=float(m[2]), clip=float(m[3]), std=float(m[4]))
            continue
        m = OLD.search(line)
        if m:
            rows[int(m[1])] = dict(kl=float(m[2]), clip=None, std=float(m[3]))
    return rows


def moving_average(y, k):
    c = np.cumsum(np.insert(y, 0, 0.0))
    i = np.arange(1, len(y) + 1)
    lo = np.maximum(0, i - k)
    return (c[i] - c[lo]) / (i - lo)


def plot_one(ep, y, name, ylabel, log, out_png):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(ep, y, color="#2a78d6", lw=0.8, alpha=0.35, label="per episode")
    ax.plot(ep, moving_average(y, SMOOTH), color="#2a78d6", lw=2, label=f"moving average ({SMOOTH} episodes)")
    if log:
        ax.set_yscale("log")
    else:
        ax.set_ylim(0, None)
    ax.set_xlim(0, ep[-1])
    ax.set_xlabel("Episode")
    ax.set_ylabel(ylabel + (" (log scale)" if log else ""))
    ax.set_title(f"{ylabel} - {name}")
    ax.grid(alpha=0.3)
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def main(argv):
    targets = argv or DEFAULT
    for t in targets:
        path = t if t.endswith(".log") else os.path.join(HERE, "runs", t + ".log")
        name = os.path.splitext(os.path.basename(path))[0]
        if not os.path.exists(path):
            print(f"{name}: {path} not found, skipped")
            continue
        rows = parse_log(path)
        if not rows:
            print(f"{name}: no training lines found in {path}, skipped")
            continue
        ep = np.array(sorted(rows))
        out_dir = os.path.join(HERE, "results", f"stats_{name}")
        os.makedirs(out_dir, exist_ok=True)
        written = []
        for key, fname, ylabel, log in PLOTS:
            vals = [rows[e][key] for e in ep]
            if any(v is None for v in vals):
                continue
            plot_one(ep, np.array(vals), name, ylabel, log, os.path.join(out_dir, fname))
            written.append(fname)
        print(f"{name}: {len(ep)} episodes -> {out_dir}  ({', '.join(written)})")


if __name__ == "__main__":
    main(sys.argv[1:])
