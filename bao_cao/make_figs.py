"""Hình riêng cho báo cáo (sơ đồ hệ thống, sơ đồ mạng, KL, đầu vào thô/chuẩn hóa, độ lớn đặc trưng).

py -3.11 bao_cao/make_figs.py      -> bao_cao/figs/*.png
"""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
OUT = os.path.join(HERE, "figs")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})

INK, MUTED, FILL, ACC = "#1f2933", "#52606d", "#eef2f7", "#2a78d6"


def box(ax, x, y, w, h, text, fc=FILL, ec=INK, fs=9.5, bold=False):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
                                fc=fc, ec=ec, lw=1.2))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, color=INK, weight="bold" if bold else "normal")


def arrow(ax, x0, y0, x1, y1, text=None, off=(0, 0.12), color=INK):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", lw=1.2, color=color))
    if text:
        ax.text((x0 + x1) / 2 + off[0], (y0 + y1) / 2 + off[1], text, ha="center", va="bottom", fontsize=8.5, color=MUTED)


def fig_system():
    fig, ax = plt.subplots(figsize=(9.2, 3.6))
    ax.set_xlim(0, 10); ax.set_ylim(0, 4); ax.axis("off")
    box(ax, 0.9, 2.9, 1.5, 0.8, "Quỹ đạo\ntham chiếu\nη_d, η̇_d")
    box(ax, 3.2, 2.9, 1.6, 0.8, "PID nền\n(D trên tín hiệu đo)")
    box(ax, 3.2, 1.1, 1.9, 0.9, "Policy HPA\n(chuỗi lịch sử +\nxem trước)", fc="#dbe9fb", ec=ACC, bold=True)
    ax.add_patch(plt.Circle((5.3, 2.9), 0.22, fc="white", ec=INK, lw=1.2)); ax.text(5.3, 2.9, "+", ha="center", va="center", fontsize=13)
    box(ax, 7.3, 2.9, 1.9, 0.9, "Động lực học\ntư thế (RK4)\n+ nhiễu d(t)")
    box(ax, 9.3, 2.9, 1.0, 0.6, "η, η̇")
    arrow(ax, 1.65, 2.9, 2.4, 2.9, "e, ė")
    arrow(ax, 4.0, 2.9, 5.08, 2.9, "u_pid")
    arrow(ax, 4.15, 1.1, 5.3, 1.1); ax.plot([5.3, 5.3], [1.1, 2.68], color=INK, lw=1.2)
    ax.annotate("", xy=(5.3, 2.68), xytext=(5.3, 2.3), arrowprops=dict(arrowstyle="-|>", lw=1.2, color=INK))
    ax.text(5.42, 1.65, "Δu = 5·a", fontsize=8.5, color=MUTED)
    arrow(ax, 5.52, 2.9, 6.35, 2.9, "u")
    arrow(ax, 8.25, 2.9, 8.8, 2.9)
    ax.plot([9.3, 9.3, 3.2], [2.6, 0.25, 0.25], color=INK, lw=1.2)
    ax.annotate("", xy=(3.2, 0.65), xytext=(3.2, 0.25), arrowprops=dict(arrowstyle="-|>", lw=1.2, color=INK))
    ax.text(6.3, 0.32, "o_t = [e, ė, η, Δu_{t−1}, Δu̇_{t−1}]  (64 bước gần nhất)", fontsize=8.5, color=MUTED, ha="center")
    ax.plot([0.9, 0.9, 1.8], [2.5, 1.1, 1.1], color=INK, lw=1.2, ls="--")
    ax.annotate("", xy=(2.25, 1.1), xytext=(1.8, 1.1), arrowprops=dict(arrowstyle="-|>", lw=1.2, color=INK))
    ax.text(1.0, 1.25, "128 bước\nxem trước", fontsize=8.5, color=MUTED)
    ax.plot([9.3, 9.3, 3.2], [3.2, 3.75, 3.75], color=INK, lw=1.2)
    ax.annotate("", xy=(3.2, 3.3), xytext=(3.2, 3.75), arrowprops=dict(arrowstyle="-|>", lw=1.2, color=INK))
    ax.text(6.3, 3.8, "η̇ (khâu D), η", fontsize=8.5, color=MUTED, ha="center")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "he_thong.png"), dpi=200); plt.close(fig)


def fig_network():
    fig, ax = plt.subplots(figsize=(9.2, 3.9))
    ax.set_xlim(0, 10.6); ax.set_ylim(0, 4.2); ax.axis("off")
    box(ax, 1.0, 3.2, 1.7, 0.75, "64 token lịch sử\no_t ∈ R¹⁵")
    box(ax, 1.0, 1.2, 1.7, 0.75, "128 token xem trước\np ∈ R⁶")
    box(ax, 3.0, 3.2, 1.6, 0.75, "PreProcNorm\nLinear→LN→ReLU")
    box(ax, 3.0, 1.2, 1.6, 0.75, "PreProcNorm\nLinear→LN→ReLU")
    box(ax, 4.85, 2.2, 1.3, 1.0, "Ghép\n192 × 64")
    box(ax, 6.45, 2.2, 1.35, 1.0, "+ PE (sin/cos)\n+ Type\n(0 / 1)")
    box(ax, 8.05, 2.2, 1.35, 1.25, "Transformer\nencoder\n2 lớp, 4 head\nd = 64", fc="#dbe9fb", ec=ACC, bold=True)
    box(ax, 9.75, 3.35, 1.45, 0.65, "μ = tanh(W·r + b)", fs=8.5)
    box(ax, 9.75, 1.05, 1.45, 0.65, "a ~ N(μ, σ²)\nσ học được", fs=8.5)
    arrow(ax, 1.85, 3.2, 2.2, 3.2); arrow(ax, 1.85, 1.2, 2.2, 1.2)
    arrow(ax, 3.8, 3.2, 4.25, 2.5); arrow(ax, 3.8, 1.2, 4.25, 1.9)
    arrow(ax, 5.5, 2.2, 5.77, 2.2); arrow(ax, 7.13, 2.2, 7.37, 2.2)
    arrow(ax, 8.73, 2.85, 9.05, 3.05); ax.text(8.45, 3.1, "r = f_H−1", fontsize=8.5, color=MUTED, ha="center")
    arrow(ax, 9.75, 3.0, 9.75, 1.4)
    ax.text(3.0, 2.55, "15 → 64 chiều", ha="center", fontsize=8.5, color=MUTED)
    ax.text(3.0, 0.55, "6 → 64 chiều", ha="center", fontsize=8.5, color=MUTED)
    ax.text(5.0, 0.25, "Critic dùng cùng kiến trúc bộ mã hóa, đầu ra là giá trị V(s) thay cho μ.", ha="center", fontsize=8.5, color=MUTED)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "mang_hpa.png"), dpi=200); plt.close(fig)


def ma(x, k=10):
    return np.convolve(x, np.ones(k) / k, mode="valid")


def fig_kl():
    import plot_stats as ps
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    for name, lab, c in [("ppo_paper_s0", "PPO-MLP", "#e8892b"), ("hpa_paper_s0", "HPA-PPO", ACC)]:
        d = ps.parse_log(os.path.join(ROOT, "runs", name + ".log")); ep = sorted(d)
        kl = np.array([d[e]["kl"] for e in ep])
        ax.plot(ep, kl, color=c, lw=0.6, alpha=0.3)
        ax.plot(ep[9:], ma(kl), color=c, lw=2, label=lab)
    ax.axhline(0.5, color=MUTED, ls=":", lw=1); ax.text(805, 0.5, "0.5", va="center", fontsize=8, color=MUTED)
    ax.set_yscale("log"); ax.set_xlim(0, 800); ax.set_xlabel("Episode"); ax.set_ylabel("KL mỗi lần cập nhật (log)")
    ax.grid(alpha=.3); ax.legend(loc="lower right")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "kl_so_sanh.png"), dpi=200); plt.close(fig)


def fig_raw():
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    for run, lab, c, ls in [("hpa_paper_s0", "HPA, chuẩn hóa", ACC, "-"), ("raw_hpa_s0", "HPA, đầu vào thô", ACC, "--"),
                            ("ppo_paper_s0", "MLP, chuẩn hóa", "#e8892b", "-"), ("raw_mlp_s0", "MLP, đầu vào thô", "#e8892b", "--")]:
        r = np.array([x["ret"] for x in json.load(open(os.path.join(ROOT, "runs", run, "train_log.json")))])[:150]
        ax.plot(np.arange(10, len(r) + 1), ma(r), color=c, ls=ls, lw=1.8, label=lab)
    ax.set_xlim(0, 150); ax.set_xlabel("Episode"); ax.set_ylabel("Reward (TB trượt 10 ep)")
    ax.grid(alpha=.3); ax.legend(loc="upper left", fontsize=8.5)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "tho_vs_chuan_hoa.png"), dpi=200); plt.close(fig)


def fig_features():
    from hpa.env import QuadAttitudeEnv, EnvConfig
    names = ["e", "ė", "η", "Δu", "Δu̇"]
    vals = {}
    for norm in (False, True):
        env = QuadAttitudeEnv(EnvConfig(normalize_obs=norm), seed=0); env.reset(); rng = np.random.default_rng(0)
        O = np.array([env.step(np.clip(rng.normal(0, np.exp(-2), 3), -1, 1))[0] for _ in range(4000)])
        s = np.abs(O).mean(0); vals[norm] = [s[3 * i:3 * i + 3].mean() for i in range(5)]
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    x = np.arange(5); w = 0.38
    b1 = ax.bar(x - w / 2 - 0.01, vals[False], w, color="#9aa5b1", label="Đầu vào thô")
    b2 = ax.bar(x + w / 2 + 0.01, vals[True], w, color=ACC, label="Sau chuẩn hóa")
    for b in (b1, b2):
        ax.bar_label(b, labels=[f"{v:.3g}" for v in b.datavalues], fontsize=7.5, padding=2)
    ax.set_yscale("log"); ax.set_ylim(5e-3, 1e3); ax.set_xticks(x, names); ax.set_ylabel("|giá trị| trung bình (log)")
    ax.grid(alpha=.3, axis="y"); ax.legend(loc="upper left", fontsize=8.5)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "do_lon_dac_trung.png"), dpi=200); plt.close(fig)


if __name__ == "__main__":
    fig_system(); fig_network(); fig_kl(); fig_raw(); fig_features()
    print("ok", sorted(os.listdir(OUT)))
