"""Số hóa các đường sai số trong Fig. 7(b) của bài (ảnh bitmap trong PDF) theo màu từng cột điểm ảnh.

Hiệu chuẩn: đường lưới trong ảnh + giá trị nhãn trục đọc từ trang PDF (trang 13).
py -3.11 bao_cao/digitize_fig7.py  -> bao_cao/figs/fig7_paper_digitized.npz (+ ảnh kiểm tra chồng hình)
"""
import os
import sys

import numpy as np
import pymupdf

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PDF = os.path.join(ROOT, "1-s2.0-S0096300326002882-main.pdf")

# x: t = 2, 4, 6, 8 s at these pixel columns (right column of Fig. 7)
GX, VX = [1153, 1298.5, 1444, 1590], [2, 4, 6, 8]
# y gridlines (pixel row, value in deg) per panel, and rows to ignore (legend box)
PANELS = {
    "roll": dict(rows=(0, 345), grid=([32, 133.5, 236, 338], [2, 0, -2, -4]), legend=(5, 45, 1350, 1740)),
    "pitch": dict(rows=(420, 760), grid=([536.5, 647, 757], [0, -5, -10]), legend=(428, 468, 1350, 1740)),
    "yaw": dict(rows=(835, 1182), grid=([842, 900, 959, 1018, 1077, 1136], [5, 2.5, 0, -2.5, -5, -7.5]),
                legend=(840, 880, 1345, 1740)),
}
COLORS = {"PID": (40, 120, 180), "PPO": (245, 130, 20), "HPA-PPO": (210, 38, 38)}
X0, X1 = 1009, 1734


def load_bitmap():
    d = pymupdf.open(PDF)
    pix = pymupdf.Pixmap(d, d[12].get_images(full=True)[0][0])
    if pix.n > 3:
        pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3).astype(int)


def digitize(im):
    ax_ = np.polyfit(GX, VX, 1)
    out = {}
    for pname, P in PANELS.items():
        r0, r1 = P["rows"]; ay_ = np.polyfit(*P["grid"], 1)
        ly0, ly1, lx0, lx1 = P["legend"]
        cols = np.arange(X0, X1)
        for cname, rgb in COLORS.items():
            dist = np.sqrt(((im[r0:r1, X0:X1] - np.array(rgb)) ** 2).sum(-1))
            mask = dist < 60
            rr = np.arange(r0, r1)[:, None]
            mask &= ~((rr >= ly0) & (rr <= ly1) & (cols[None, :] >= lx0) & (cols[None, :] <= lx1))
            y = np.full(len(cols), np.nan)
            for j in range(len(cols)):
                hit = np.where(mask[:, j])[0]
                if len(hit):
                    y[j] = np.median(hit) + r0
            ok = ~np.isnan(y)
            yi = np.interp(np.arange(len(cols)), np.where(ok)[0], y[ok])    # fill occluded columns
            out[f"{pname}_{cname}"] = np.polyval(ay_, yi)
            out[f"{pname}_{cname}_gap"] = (~ok).mean()
        out["t"] = np.polyval(ax_, cols)
    return out


if __name__ == "__main__":
    im = load_bitmap()
    res = digitize(im)
    np.savez(os.path.join(HERE, "figs", "fig7_paper_digitized.npz"), **res)
    for k, v in res.items():
        if k.endswith("_gap"):
            print(f"{k:22s} occluded columns {100 * v:.1f}%")
    if len(sys.argv) > 1:   # overlay check
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(9, 9)); ax.imshow(im.astype(np.uint8)[:, 990:])
        ax_ = np.polyfit(VX, GX, 1)
        for pname, P in PANELS.items():
            inv = np.polyfit(P["grid"][1], P["grid"][0], 1)
            for c in COLORS:
                ax.plot(np.polyval(ax_, res["t"]) - 990, np.polyval(inv, res[f"{pname}_{c}"]), "k", lw=0.5)
        fig.savefig(sys.argv[1], dpi=110); plt.close(fig)
