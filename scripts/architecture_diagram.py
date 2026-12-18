#!/usr/bin/env python
"""Architecture figure of ABAFormer (3-D block style), drawn from code so it is reproducible.
Writes results/figures/architecture.{pdf,svg,png}; PDF/SVG are vector with text kept as text.

The gate bars show the measured mean modality weights alpha (P1 test, seed 0, 5 folds) from
results/tables/modality_testtime_removal_P1.csv (row E+H+S); if that file is missing the bars are
drawn with equal length. No numbers are printed, they belong to the results section.

    python scripts/architecture_diagram.py
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Circle, FancyArrowPatch, FancyBboxPatch

matplotlib.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none", "pdf.fonttype": 42})
HERE = os.path.dirname(__file__)
OUT = os.path.join(HERE, "..", "results", "figures")
TAB = os.path.join(HERE, "..", "results", "tables", "modality_testtime_removal_P1.csv")

INK, MUTED, GREY = "#1f2328", "#59636e", "#9aa3ad"
EYE, HEAD, SKEL, COUP = "#257de0", "#f47230", "#00b894", "#f2a600"
ROWS = [("eye", EYE, 64), ("head", HEAD, 47), ("skel", SKEL, 30), ("coup", COUP, 13)]


def mix(c, t, a):
    c = np.array([int(c[i:i + 2], 16) for i in (1, 3, 5)]); t = np.array([int(t[i:i + 2], 16) for i in (1, 3, 5)])
    return "#%02x%02x%02x" % tuple((c + (t - c) * a).astype(int))


light = lambda c, a=0.45: mix(c, "#ffffff", a)
dark = lambda c, a=0.28: mix(c, "#000000", a)

fig, ax = plt.subplots(figsize=(18, 8.4))
ax.set_xlim(-9, 176); ax.set_ylim(-9, 77); ax.set_aspect("equal"); ax.axis("off")


def cuboid(x, y, w, h, d, c, z=2, lw=0.6, alpha=1.0, front=None):
    """Oblique cuboid: (x, y) = bottom-left of the front face; depth d goes up-right."""
    dx, dy = d * 0.55, d * 0.42
    fc = front or c
    for pts, col in (([(x, y + h), (x + w, y + h), (x + w + dx, y + h + dy), (x + dx, y + h + dy)], light(c)),
                     ([(x + w, y), (x + w + dx, y + dy), (x + w + dx, y + h + dy), (x + w, y + h)], dark(c)),
                     ([(x, y), (x + w, y), (x + w, y + h), (x, y + h)], fc)):
        ax.add_patch(Polygon(pts, closed=True, fc=col, ec=dark(c, 0.45), lw=lw, zorder=z, alpha=alpha,
                             joinstyle="round"))


def arrow(p0, p1, c=GREY, lw=1.3, rad=0.0, ls="-", style="-|>", z=1, ms=11):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=ms, color=c, lw=lw, ls=ls, zorder=z,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))


def label(x, y, s, fs=9.5, c=INK, bold=False, **kw):
    ax.text(x, y, s, ha="center", va="center", fontsize=fs, color=c, fontweight="bold" if bold else "normal",
            **kw)


# ------------------------------------------------------------------ input icons
def signal_icon(cx, cy, c, phase):
    t = np.linspace(0, 1, 120)
    for k, off in enumerate((2.6, 0, -2.6)):
        yv = cy + off + 1.1 * np.sin(2 * np.pi * (1.6 + 0.4 * k) * t + phase + k) * np.exp(-0.3 * t)
        ax.plot(cx - 6 + 12 * t, yv, color=[c, dark(c, .15), light(c, .3)][k], lw=1.6, solid_capstyle="round",
                zorder=3)


def skeleton_icon(cx, cy, c):
    j = {"head": (0, 4.6), "neck": (0, 2.6), "spine": (0, -1.0), "ls": (-2.2, 2.4), "rs": (2.2, 2.4),
         "le": (-3.6, 0.2), "re": (3.4, 0.6), "lh": (-4.2, -2.0), "rh": (4.6, -1.4), "hip": (0, -3.0)}
    for a, b in [("neck", "spine"), ("neck", "ls"), ("neck", "rs"), ("ls", "le"), ("le", "lh"), ("rs", "re"),
                 ("re", "rh"), ("spine", "hip"), ("head", "neck")]:
        ax.plot([cx + j[a][0], cx + j[b][0]], [cy + j[a][1], cy + j[b][1]], color=c, lw=1.8, zorder=3)
    for k, (px, py) in j.items():
        ax.add_patch(Circle((cx + px, cy + py), 0.55 if k != "head" else 1.1, fc="white", ec=dark(c, .2),
                            lw=1.2, zorder=4))


def coupling_icon(cx, cy):
    o = (cx - 4, cy - 3)
    arrow(o, (cx + 5, cy + 3.8), c=EYE, lw=2.0, z=4)
    arrow(o, (cx + 6, cy - 1.0), c=HEAD, lw=2.0, z=4)
    th = np.linspace(np.arctan2(-1.0 + 3, 10), np.arctan2(3.8 + 3, 9), 30)
    ax.plot(o[0] + 6 * np.cos(th), o[1] + 6 * np.sin(th), color=COUP, lw=2.0, zorder=4)
    label(cx + 4.2, cy + 0.9, "θ", fs=11, c=dark(COUP, .2), bold=True)


for name, c, y in ROWS:
    if name in ("eye", "head"):
        signal_icon(6, y, c, 0.0 if name == "eye" else 1.3)
    elif name == "skel":
        skeleton_icon(6, y, c)
    else:
        coupling_icon(6, y)
label(6, ROWS[0][2] + 6.3, "eye gaze", fs=8.5, c=MUTED)
label(6, ROWS[1][2] + 6.3, "head pose", fs=8.5, c=MUTED)
label(6, ROWS[2][2] + 7.2, "skeleton", fs=8.5, c=MUTED)
label(6, ROWS[3][2] + 6.3, "gaze-head coupling", fs=8.5, c=MUTED)
# coupling is derived from eye + head
for y0, xb in ((ROWS[0][2], -7.0), (ROWS[1][2], -5.4)):
    ax.plot([-1.6, xb, xb], [y0, y0, ROWS[3][2] + (0.9 if xb < -6 else 2.5)], color=COUP, lw=1.2, ls=(0, (3, 2)), zorder=1,
            solid_joinstyle="round")
arrow((-7.0, ROWS[3][2] + 0.9), (-1.2, ROWS[3][2] + 0.9), c=COUP, lw=1.2, ls=(0, (3, 2)))
arrow((-5.4, ROWS[3][2] + 2.5), (-1.2, ROWS[3][2] + 2.5), c=COUP, lw=1.2, ls=(0, (3, 2)))

# ------------------------------------------------------------------ per-stream pipeline
H = 9.0
X_TOK, X_SEQ, X_INTRA, X_FUSE, X_POOL = 17, 28, 50, 66, 95
for name, c, y in ROWS:
    yb = y - H / 2
    # tokenizer
    if name == "skel":   # small graph = GCN
        nodes = np.array([[0, 3], [-2, 1], [2, 1], [-2.6, -1.6], [2.6, -1.4], [0, -0.6], [0, -3]]) * 0.95
        for a, b in [(0, 5), (1, 5), (2, 5), (1, 3), (2, 4), (5, 6), (0, 1), (0, 2)]:
            ax.plot(X_TOK + 3 + nodes[[a, b], 0], y + nodes[[a, b], 1], color=dark(c, .1), lw=1.1, zorder=3)
        for nx, ny in nodes:
            ax.add_patch(Circle((X_TOK + 3 + nx, y + ny), 0.6, fc=c, ec=dark(c, .4), lw=0.7, zorder=4))
    else:                # Linear + depthwise conv: thin slab
        cuboid(X_TOK + 1.2, yb + 0.5, 2.2, H - 1, 5.5, c)
    arrow((12.8, y), (X_TOK + 0.6, y), c=c)
    arrow((X_TOK + 6.6, y), (X_SEQ - 0.4, y), c=c)

    # token sequence (T tokens) -> slices ; one [MISSING] token on the eye row
    for k in range(8):
        miss = name == "eye" and k == 5
        cuboid(X_SEQ + k * 2.1, yb + 0.5, 1.2, H - 1, 5.0, GREY if miss else c, z=3 + k)
    arrow((X_SEQ + 8 * 2.1 + 1.6, y), (X_INTRA - 0.4, y), c=c)

    # intra-stream transformer (2 stacked layers)
    for k in range(2):
        cuboid(X_INTRA + k * 1.6, yb + k * 1.2 - 0.6, 6.0, H, 6.0, c, z=20 + k, front=light(c, .05))
    label(X_INTRA + 4.6, y + 0.6, "×2", fs=10, c="white", bold=True, zorder=30)
    arrow((X_INTRA + 9.8, y), (X_FUSE - 0.4, y), c=c)

    # fusion layer (stream tokens + bottleneck)
    for k in range(2):
        cuboid(X_FUSE + k * 1.6, yb + k * 1.2 - 0.6, 6.0, H, 6.0, c, z=20 + k, front=light(c, .05))
    label(X_FUSE + 4.6, y + 0.6, "×2", fs=10, c="white", bold=True, zorder=30)

    # pooled stream vector s_m
    arrow((X_FUSE + 9.8, y), (X_POOL - 0.4, y), c=c, z=1)
    cuboid(X_POOL, y - 3.5, 1.6, 7, 3.0, c, z=5)
    label(X_POOL + 1.0, y - 5.6, f"$s_{{\\mathrm{{{name}}}}}$", fs=10, c=INK)

# bottleneck tokens between the fusion layers
BX, BY = 82, 29.0
ax.add_patch(FancyBboxPatch((X_FUSE - 2.5, 4.5), BX - X_FUSE + 9.5, 70, boxstyle="round,pad=0,rounding_size=2.5",
                            fc="#f6f7f9", ec="#d0d7de", lw=1.0, zorder=0))
for k in range(4):
    cuboid(BX, BY + k * 3.6, 3.0, 2.6, 2.6, "#6e7781", z=40 + k)
for name, c, y in ROWS:
    arrow((X_FUSE + 9.6, y + 2.6), (BX - 0.4, BY + 5.6 + (y - 38) * 0.12), c=dark(GREY, .1), lw=0.9,
          style="<|-|>", rad=0.0, z=35, ms=8)

# ------------------------------------------------------------------ gate
alpha = None
try:
    import pandas as pd
    t = pd.read_csv(TAB, header=[0, 1], index_col=0)
    r = t.loc["E+H+S"]
    alpha = [float(r[(f"alpha_{k}", "mean")]) for k in ("eye", "head", "skel", "coupling")]
except Exception:
    pass
GX, GY = 106, 25
ax.add_patch(FancyBboxPatch((GX - 2, GY + 0.5), 25, 25, boxstyle="round,pad=0,rounding_size=2", fc="white",
                            ec="#d0d7de", lw=1.0, zorder=1))
for i, (name, c, y) in enumerate(ROWS):
    arrow((X_POOL + 3.4, y), (GX - 2.4, GY + 21 - i * 5.2), c=c, lw=1.1, z=2)
    v = alpha[i] if alpha else 0.25
    yy = GY + 19.5 - i * 5.2
    ax.add_patch(FancyBboxPatch((GX + 2, yy), max(18 * v, 0.6), 3.0, boxstyle="round,pad=0,rounding_size=0.6",
                                fc=c, ec="none", zorder=3))

# weighted sum, concat, MLP, output
SX, SY = 137, 38
ax.add_patch(Circle((SX, SY), 2.4, fc="white", ec=INK, lw=1.3, zorder=5))
label(SX, SY, "Σ", fs=12, bold=True, zorder=6)
arrow((GX + 23.4, GY + 13), (SX - 2.6, SY), c=INK, lw=1.2)
# concat with mean bottleneck
cuboid(SX + 5, SY - 4.5, 1.6, 9, 3.0, "#3b82c4", z=6)
cuboid(SX + 6.6, SY - 4.5, 1.6, 9, 3.0, "#6e7781", z=6)
arrow((SX + 2.6, SY), (SX + 4.6, SY), c=INK, lw=1.2)
arrow((BX + 1.8, BY - 0.8), (SX + 7.4, SY - 5.0), c=dark(GREY, .1), lw=1.0, rad=0.42, ls=(0, (4, 2)), z=1)
# MLP
for k in range(2):
    cuboid(SX + 13 + k * 4.0, SY - 5.5 + k * 1.5, 1.6, 11 - k * 3, 3.0, "#4b5563", z=7)
arrow((SX + 10.6, SY), (SX + 12.6, SY), c=INK, lw=1.2)
# output probabilities
OX = SX + 25
arrow((SX + 20.4, SY), (OX - 0.6, SY), c=INK, lw=1.2)
for k, (cls, hgt) in enumerate((("TT", 7.0), ("JA", 7.0), ("IM", 7.0))):
    cuboid(OX + k * 4.2, SY - 5, 2.6, hgt, 2.4, ["#57606a", "#8250df", "#bf3989"][k], z=8)
    label(OX + k * 4.2 + 1.3, SY - 7.2, cls, fs=9, bold=True)

# ------------------------------------------------------------------ column captions
caps = [(6, "Input\nstreams"), (X_TOK + 3.2, "Stream\ntokenizer"),
        (X_SEQ + 9.5, "Token\nsequence"), (X_INTRA + 5, "Intra-stream\nTransformer"),
        (X_FUSE + 10, "Bottleneck\nfusion"), (X_POOL + 1.5, "Attention\npooling"),
        (GX + 10.5, "Modality\ngate"), (SX + 14, "MLP\nclassifier")]
for x, s in caps:
    label(x, -5.2, s, fs=8.8, bold=True)
ax.plot([-1, 177], [-1.2, -1.2], color="#d0d7de", lw=0.8)
os.makedirs(OUT, exist_ok=True)
for ext in ("pdf", "svg", "png"):
    fig.savefig(os.path.join(OUT, f"architecture.{ext}"), dpi=220, bbox_inches="tight", facecolor="white")
print("wrote", os.path.abspath(os.path.join(OUT, "architecture.png")), "alpha:", alpha)
