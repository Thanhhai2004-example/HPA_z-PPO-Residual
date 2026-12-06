"""Hình so sánh đặt cạnh nhau: bên trái vẽ lại từ hình của bài báo, bên phải là kết quả của đồ án.

Hình 4 và 5 của bài là đồ họa vector trong PDF: các đường cong được lấy nguyên hình dạng (vùng tô của nét vẽ)
và chuyển sang tọa độ dữ liệu bằng vị trí các đường lưới. Hình 7 của bài là ảnh bitmap: các đường sai số được
số hóa theo màu từng cột điểm ảnh (xấp xỉ).

py -3.11 bao_cao/make_compare.py   -> bao_cao/figs/ss_*.png
"""
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.path import Path
from matplotlib.patches import PathPatch
import pymupdf

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PDF = os.path.join(ROOT, "1-s2.0-S0096300326002882-main.pdf")
OUT = os.path.join(HERE, "figs")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5})


# ------------------------------------------------------------------ vector tracing (Fig. 4, 5)
def color_key(c):
    return tuple(round(v, 3) for v in c)


def traced_paths(page, colors, box, exclude):
    """Filled outline paths of the given fill colours inside box, skipping legend rects."""
    out = []
    for dr in page.get_drawings():
        f = dr.get("fill")
        if f is None or color_key(f) not in colors:
            continue
        r = dr["rect"]
        if not box.contains(r) or any(e.intersects(r) for e in exclude):
            continue
        verts, codes, last = [], [], None
        for it in dr["items"]:
            kind = it[0]
            if kind == "l":
                p0, p1 = it[1], it[2]
                if last is None or abs(p0.x - last.x) > 1e-3 or abs(p0.y - last.y) > 1e-3:
                    verts.append((p0.x, p0.y)); codes.append(Path.MOVETO)
                verts.append((p1.x, p1.y)); codes.append(Path.LINETO); last = p1
            elif kind == "c":
                p0, c1, c2, p1 = it[1:5]
                if last is None or abs(p0.x - last.x) > 1e-3 or abs(p0.y - last.y) > 1e-3:
                    verts.append((p0.x, p0.y)); codes.append(Path.MOVETO)
                verts += [(c1.x, c1.y), (c2.x, c2.y), (p1.x, p1.y)]; codes += [Path.CURVE4] * 3; last = p1
            elif kind == "re":
                q = it[1]
                verts += [(q.x0, q.y0), (q.x1, q.y0), (q.x1, q.y1), (q.x0, q.y1), (q.x0, q.y0)]
                codes += [Path.MOVETO] + [Path.LINETO] * 4; last = None
        if verts:
            out.append((np.array(verts), codes, f))
    return out


def to_data(verts, gx, vx, gy, vy):
    ax_ = np.polyfit(gx, vx, 1); ay_ = np.polyfit(gy, vy, 1)
    return np.c_[np.polyval(ax_, verts[:, 0]), np.polyval(ay_, verts[:, 1])]


def draw_traced(ax, page, series, box, exclude, gx, vx, gy, vy):
    for label, cols, show, *ls in series:
        for verts, codes, f in traced_paths(page, cols, box, exclude):
            ax.add_patch(PathPatch(Path(to_data(verts, gx, vx, gy, vy), codes), fc=f, ec="none", lw=0))
        ax.plot([], [], color=show, lw=1.4, ls=(ls[0] if ls else "-"), label=label)


def ma(x, k=5):
    return np.convolve(x, np.ones(k) / k, mode="valid")


def own_curve(ax, run, label, color, n, ls="-", k=5):
    r = np.array([x["ret"] for x in json.load(open(os.path.join(ROOT, "runs", run, "train_log.json")))])[:n]
    ax.plot(np.arange(k, len(r) + 1), ma(r, k), color=color, lw=1.3, ls=ls, label=label)


def style(ax, title, xlim, ylabel="Reward"):
    ax.set_title(title, fontsize=10); ax.set_xlim(*xlim); ax.set_xlabel("Episode"); ax.set_ylabel(ylabel)
    ax.grid(alpha=.3)


def fig4(doc):
    page = doc[10]
    gx = [184.04, 209.36, 234.74, 260.12, 285.51, 310.89, 336.28, 361.66, 387.05]; vx = list(range(0, 801, 100))
    gy = [165.21, 190.37, 215.54, 240.70, 265.87]; vy = [0, -20000, -40000, -60000, -80000]
    box = pymupdf.Rect(180, 150, 392, 290); legend = [pymupdf.Rect(336, 266, 390, 288)]
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.9))
    draw_traced(axs[0], page, [("PPO", {(1.0, 0.573, 0.196), (0.976, 0.549, 0.173)}, (1.0, 0.573, 0.196)),
                               ("HPA-PPO", {(0.863, 0.278, 0.282), (0.863, 0.216, 0.161), (0.839, 0.255, 0.259)},
                                (0.863, 0.278, 0.282))], box, legend, gx, vx, gy, vy)
    axs[0].set_ylim(-95000, 3000); style(axs[0], "(a) Công bố HPA-PPO (vẽ lại từ Fig. 4)", (0, 800))
    own_curve(axs[1], "ppo_paper_s0", "PPO", "#ff9232", 800)
    own_curve(axs[1], "hpa_paper_s0", "HPA-PPO", "#dc4748", 800)
    axs[1].set_ylim(-21000, 0); style(axs[1], "(b) Đồ án", (0, 800))
    for a in axs:
        a.legend(loc="lower right", fontsize=8.5)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "ss_fig4.png"), dpi=200); plt.close(fig)


def fig5(doc):
    page = doc[11]
    gx = [195.29, 217.59, 239.96, 262.33, 284.69, 307.06, 329.42, 351.79, 374.15]; vx = list(range(0, 401, 50))
    gy = [59.11, 73.75, 88.42, 103.10, 117.79, 132.47, 147.16, 161.84]; vy = list(range(0, -14001, -2000))
    box = pymupdf.Rect(190, 50, 380, 172); legend = [pymupdf.Rect(318, 122, 376, 168)]
    cols = [("1", {(0.525, 0.525, 0.525)}, (0.525, 0.525, 0.525), "--"),
            ("2", {(1.0, 0.525, 0.102), (0.976, 0.498, 0.078)}, (1.0, 0.525, 0.102), "-."),
            ("3", {(0.165, 0.494, 0.722)}, (0.165, 0.494, 0.722), ":"),
            ("4", {(0.847, 0.196, 0.2)}, (0.847, 0.196, 0.2), "-")]
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.9))
    draw_traced(axs[0], page, cols, box, legend, gx, vx, gy, vy)
    axs[0].set_ylim(-15000, 0); style(axs[0], "(a) Công bố HPA-PPO (vẽ lại từ Fig. 5)", (0, 400))
    for run, lab, c, ls in [("abl_none_s0", "1", "#868686", "--"), ("abl_type_s0", "2", "#ff861a", "-."),
                            ("abl_ppn_s0", "3", "#2a7eb8", ":"), ("hpa_paper_s0", "4", "#d83233", "-")]:
        own_curve(axs[1], run, lab, c, 400, ls=ls)
    axs[1].set_ylim(-21000, 0); style(axs[1], "(b) Đồ án", (0, 400))
    for a in axs:
        a.legend(loc="lower right", fontsize=8.5, ncol=2)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "ss_fig5.png"), dpi=200); plt.close(fig)


def fig7():
    """Sai số bám eta - eta_d trong 10 s: (a) số hóa từ Fig. 7(b) của bài, (b) đồ án; cùng thang trục từng hàng."""
    import sys
    sys.path.insert(0, ROOT)
    from evaluate import load_run, ZeroPolicy
    from hpa.env import QuadAttitudeEnv, EnvConfig
    from hpa.ppo import rollout
    pap = np.load(os.path.join(OUT, "fig7_paper_digitized.npz"))
    own = {}
    for name, run in (("PID", None), ("PPO", "ppo_paper_s0"), ("HPA-PPO", "hpa_paper_s0")):
        m, ec = (ZeroPolicy(), EnvConfig()) if run is None else (lambda r: (r[0], r[2]))(load_run(os.path.join(ROOT, "runs", run)))
        lg = rollout(m, QuadAttitudeEnv(ec, seed=123), ec.H, deterministic=True, init_state=np.zeros(6), record=True)
        own[name] = (lg["t"], -np.rad2deg(lg["e"]))
    col = {"PID": "#2878b4", "PPO": "#f5821e", "HPA-PPO": "#d22626"}
    fig, axs = plt.subplots(3, 2, figsize=(11, 7.6), sharex=True)
    for i, (ch, lab) in enumerate((("roll", "Roll"), ("pitch", "Pitch"), ("yaw", "Yaw"))):
        lo, hi = [], []
        for name in ("PID", "PPO", "HPA-PPO"):
            key = "HPA-PPO" if name == "HPA-PPO" else name
            yp = pap[f"{ch}_{key}"]; axs[i, 0].plot(pap["t"], yp, color=col[name], lw=1.1, label=name)
            t, e = own[name]; msk = t <= 10; axs[i, 1].plot(t[msk], e[msk, i], color=col[name], lw=1.1, label=name)
            lo += [yp.min(), e[msk, i].min()]; hi += [yp.max(), e[msk, i].max()]
        pad = 0.08 * (max(hi) - min(lo))
        for j in range(2):
            a = axs[i, j]; a.set_ylim(min(lo) - pad, max(hi) + pad); a.set_xlim(0, 10); a.grid(alpha=.3)
            a.set_ylabel(f"Sai số {lab} (độ)"); a.axhline(0, color="#888888", lw=0.6)
        axs[i, 0].legend(fontsize=7.5, ncol=3, loc="lower right")
    axs[0, 0].set_title("(a) Công bố HPA-PPO (số hóa từ Fig. 7b)", fontsize=10)
    axs[0, 1].set_title("(b) Đồ án", fontsize=10)
    for j in range(2):
        axs[2, j].set_xlabel("Thời gian (s)")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "ss_fig7.png"), dpi=200); plt.close(fig)


if __name__ == "__main__":
    doc = pymupdf.open(PDF)
    fig4(doc); fig5(doc); fig7()
    print("ok")
