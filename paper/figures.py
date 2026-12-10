"""
Draws every figure of the manuscript from the results written by run_all.py.
Usage:  python paper/figures.py [name ...]

One theme for every figure, matched to the typeset article:
  - TeX Gyre Pagella for text and mathematics, 8 pt ticks and 8.5 pt labels at the printed size;
  - figures are drawn at their printed width (86 mm for one column, 178 mm for two), so nothing is rescaled;
  - one ink colour and two accents (petrol and brick), with every series also told apart by line style and
    marker, so that each figure reads in black-and-white print; no light grey fills (they fade in print),
    bands and bars use hatching or outlines instead;
  - line weights: data 1.1 pt, reference lines 0.7 pt, axes 0.6 pt; no grid;
  - axis labels are symbol and unit; panel letters sit above the top-left corner of each panel.
Each figure is written as a vector PDF (typeset article) and a 300 dpi PNG (Word file).
"""
import os, pickle, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, PathPatch, Rectangle, Polygon
from matplotlib.path import Path
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
FIG = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)
C0 = 273.15
MM = 1 / 25.4
ONE, TWO = 86 * MM, 178 * MM

INK = "#1a1a1a"
PETROL = "#1f5a73"
BRICK = "#b5452b"
OCHRE = "#9a7413"
MID = "#5e5e5e"
LIMIT_LW = 0.9

plt.rcParams.update({
    "font.family": "TeX Gyre Pagella", "font.size": 8, "axes.labelsize": 8.5, "axes.titlesize": 8.5,
    "legend.fontsize": 7.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "mathtext.fontset": "custom", "mathtext.rm": "TeX Gyre Pagella", "mathtext.it": "TeX Gyre Pagella:italic",
    "mathtext.bf": "TeX Gyre Pagella:bold", "mathtext.default": "it",
    "axes.linewidth": 0.6, "axes.edgecolor": INK, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK, "ytick.color": INK, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 3, "ytick.major.size": 3, "xtick.minor.size": 1.8, "ytick.minor.size": 1.8,
    "xtick.direction": "out", "ytick.direction": "out",
    "lines.linewidth": 1.1, "lines.markersize": 4, "lines.markeredgewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
    "legend.frameon": False, "legend.handlelength": 2.2, "legend.borderaxespad": 0.3, "legend.labelspacing": 0.3,
    "hatch.linewidth": 0.5, "savefig.dpi": 300, "figure.dpi": 110, "axes.unicode_minus": True,
    "pdf.fonttype": 42,
})


def load(name):
    with open(os.path.join(RES, name + ".pkl"), "rb") as f:
        return pickle.load(f)


def tag(ax, s):
    ax.set_title("(" + s + ")", loc="left", fontsize=9, fontweight="bold", pad=4)


def out(fig, name):
    fig.savefig(os.path.join(FIG, name + ".pdf"))
    fig.savefig(os.path.join(FIG, name + ".png"))
    plt.close(fig)
    print("wrote", name)


def limit(ax, y=85.0, text="85 °C", x=None, ha="right", va="bottom"):
    ax.axhline(y, color=INK, lw=LIMIT_LW, ls=(0, (6, 2)))
    if text:
        xx = ax.get_xlim()[1] if x is None else x
        ax.text(xx, y + 0.6, text, ha=ha, va=va, fontsize=7.5)


# ---------------------------------------------------------------------------------------------------------
# schematics: every drawing is in millimetres at printed size (1 data unit = 1 mm on both axes)
BOX_LW = 0.8
HEAD = 2.2          # arrowhead length, mm
H2_LW = 1.3         # hydrogen lines


def _box(ax, x, y, w, h, text, fs=7.5, lw=BOX_LW):
    ax.add_patch(Rectangle((x, y), w, h, fc="white", ec=INK, lw=lw, joinstyle="miter", zorder=3))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, linespacing=1.15, zorder=4)


def _head(ax, q, u, color=INK, head=HEAD):
    """Solid triangular arrowhead with its tip exactly on q, pointing along the unit vector u."""
    q = np.asarray(q, float); u = np.asarray(u, float); u = u / np.hypot(*u)
    n = np.array([-u[1], u[0]]); base = q - u * head; w = 0.42 * head
    ax.add_patch(Polygon([q, base + n * w, base - n * w], closed=True, fc=color, ec="none", lw=0, zorder=5))


def _path(ax, pts, color=INK, ls="-", lw=1.0, arrow=True, head=HEAD, z=2):
    """Orthogonal line through pts; with arrow=True a solid head ends on the last point. The shaft stops inside the
    head, so dashed and dotted arrows keep a solid, sharp head and the tip lands exactly on the target edge."""
    pts = [np.asarray(p, float) for p in pts]
    if arrow:
        u = pts[-1] - pts[-2]; u = u / np.hypot(*u)
        shaft = pts[:-1] + [pts[-1] - u * head * 0.6]
    else:
        shaft = pts
    xs, ys = zip(*shaft)
    ax.plot(xs, ys, color=color, lw=lw, ls=ls, solid_joinstyle="miter", solid_capstyle="butt", dash_capstyle="butt", zorder=z)
    if arrow:
        _head(ax, pts[-1], u, color, head)


def _arrow(ax, p, q, color=INK, ls="-", lw=1.0, head=HEAD):
    _path(ax, [p, q], color=color, ls=ls, lw=lw, head=head)


def _dot(ax, p, color=INK):
    ax.plot(*p, "o", ms=2.6, mfc=color, mec=color, mew=0, zorder=4)


def fig_process():
    """Process flow diagram: hydrogen along the middle row, electricity in from the grid, heat out to ambient.
    Every line is horizontal or vertical and every arrow ends on a box edge."""
    W_, H_ = 178, 64
    fig = plt.figure(figsize=(W_ * MM, H_ * MM))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W_); ax.set_ylim(0, H_); ax.axis("off")
    yc, H = 32.0, 12.0
    el = dict(color=PETROL, ls=(0, (4, 2)), lw=1.0)
    ht = dict(color=BRICK, ls=(0, (1.2, 1.2)), lw=1.1)
    # station boundary
    bx0, bx1, by0, by1 = 24, 134, 7, 57
    ax.add_patch(Rectangle((bx0, by0), bx1 - bx0, by1 - by0, fill=False, ec=INK, lw=0.7, ls=(0, (4, 2)), zorder=1))
    ax.text(bx1 - 2, by1 - 2.8, "station boundary", fontsize=7.5, va="center", ha="right", style="italic")
    # boxes
    _box(ax, 2, yc - H / 2, 18, H, "supply\n2 MPa, $T_{amb}$")
    _box(ax, 29, yc - H / 2, 19, H, "compressor\n5 stages")
    banks = (("high 95 MPa\n0.5 m$^3$", yc + 12), ("medium 60 MPa\n1.0 m$^3$", yc), ("low 35 MPa\n1.0 m$^3$", yc - 12))
    for lab, y in banks:
        _box(ax, 56, y - 4.5, 22, 9, lab, fs=7)
    _box(ax, 86, yc - H / 2, 20, H, "dispenser valve\nramp control")
    _box(ax, 112, yc - H / 2, 18, H, "precooler\n$T_{pc}(\\xi)$")
    _box(ax, 112, 10, 18, 9, "refrigeration\ncycle", fs=7)
    _box(ax, 84, 44.5, 24, 9, "controller\nramp PI, banks, $\\xi$", fs=7)
    # vehicle tank: same box style; lower zone takes the inlet, upper zone above it
    tx0, tx1, ty0, ty1 = 146, 176, yc - 5, yc + 15
    _box(ax, tx0, ty0, tx1 - tx0, ty1 - ty0, "")
    ax.plot([tx0, tx1], [yc + 5, yc + 5], color=INK, lw=0.6, ls=(0, (3, 2)), zorder=4)
    ax.text((tx0 + tx1) / 2, yc + 10, "upper zone", ha="center", va="center", fontsize=7, zorder=4)
    ax.text((tx0 + tx1) / 2 + 2, yc, "lower zone", ha="center", va="center", fontsize=7, zorder=4)
    ax.text((tx0 + tx1) / 2, ty1 + 3.4, "vehicle tank 141 L", ha="center", va="center", fontsize=7.5)
    # hydrogen path: supply -> compressor -> manifold -> banks -> collector -> dispenser -> precooler -> tank
    h2 = dict(color=INK, lw=H2_LW)
    _arrow(ax, (20, yc), (29, yc), **h2)
    xm, xc = 52.0, 82.0
    _path(ax, [(48, yc), (xm, yc)], arrow=False, **h2)
    _path(ax, [(xm, yc - 12), (xm, yc + 12)], arrow=False, **h2)
    for _, y in banks:
        _arrow(ax, (xm, y), (56, y), **h2)
        _path(ax, [(78, y), (xc, y)], arrow=False, **h2)
    _path(ax, [(xc, yc - 12), (xc, yc + 12)], arrow=False, **h2)
    _arrow(ax, (xc, yc), (86, yc), **h2)
    _dot(ax, (xm, yc)); _dot(ax, (xc, yc))
    _arrow(ax, (106, yc), (112, yc), **h2)
    _arrow(ax, (130, yc), (tx0, yc), **h2)
    ax.text((bx1 + tx0) / 2, yc - 1.4, "$\\dot m,\\ h_{in}$", ha="center", va="top", fontsize=7)
    # control signals: delivery pressure measured after the precooler, commands to the valve, the bank valves and the precooler
    sg = dict(color=INK, ls=(0, (5, 1.5, 1, 1.5)), lw=0.7)
    _path(ax, [(132, yc), (132, 49), (108, 49)], head=1.8, **sg)
    _dot(ax, (132, yc))
    ax.text(130.6, 41.5, "$P$", fontsize=7, va="center", ha="right")
    _arrow(ax, (96, 44.5), (96, yc + H / 2), head=1.8, **sg)
    _path(ax, [(108, 46.5), (116, 46.5), (116, yc + H / 2)], head=1.8, **sg)
    _path(ax, [(84, 49), (xc, 49), (xc, yc + 12)], head=1.8, **sg)
    # electricity
    _arrow(ax, (38.5, 61.5), (38.5, yc + H / 2), **el)
    ax.text(40.5, 52.5, "$\\dot W_c$ electricity", ha="left", va="center", fontsize=7.5, color=PETROL)
    _arrow(ax, (116, 1.5), (116, 10), **el)
    ax.text(117.8, 3.6, "$\\dot W_r$ electricity", ha="left", va="center", fontsize=7.5, color=PETROL)
    # heat
    _arrow(ax, (121, yc - H / 2), (121, 19), **ht)
    ax.text(122.6, 22.5, "$\\dot Q_{pc}$", fontsize=7.5, color=BRICK, va="center")
    _arrow(ax, (38.5, yc - H / 2), (38.5, 14.5), **ht)
    ax.text(38.5, 11.6, "intercooler heat", ha="center", va="center", fontsize=7, color=BRICK)
    _arrow(ax, (130, 14.5), (142, 14.5), **ht)
    ax.text(143.2, 14.5, "condenser heat", va="center", fontsize=7, color=BRICK)
    _path(ax, [(166, ty0 + 0.15), (166, ty0 - 6.5)], z=4, **ht)
    ax.text(164.4, ty0 - 4.0, "wall heat $\\dot Q_w$", ha="right", va="center", fontsize=7, color=BRICK)
    # legend
    hs = [Line2D([], [], color=INK, lw=H2_LW), Line2D([], [], **el), Line2D([], [], **ht), Line2D([], [], **sg)]
    ax.legend(hs, ["hydrogen", "electricity", "heat", "control signal"], loc="lower left", bbox_to_anchor=(0.0, 0.0), ncol=4,
              fontsize=7.5, handlelength=2.6, borderaxespad=0.2)
    out(fig, "fig01_process")


def tank_section(ax, x0, y0, w, h, liner=0.9, comp=2.5, boss=True, lw=0.9):
    """Longitudinal section of the tank: gas space (x0, y0, w, h), liner drawn solid, composite hatched, the boss
    and injector on the left end, the interface dashed on the mid-plane. Returns the mid-plane height."""
    t = liner + comp
    ym = y0 + h / 2
    outer = FancyBboxPatch((x0 - t, y0 - t), w + 2 * t, h + 2 * t, boxstyle="round,pad=0,rounding_size=%g" % (h / 2 + t),
                           fc="white", ec=INK, lw=lw, hatch="//////", zorder=0.2)
    ax.add_patch(outer)
    ax.add_patch(FancyBboxPatch((x0 - liner, y0 - liner), w + 2 * liner, h + 2 * liner, boxstyle="round,pad=0,rounding_size=%g" % (h / 2 + liner),
                                fc=INK, ec=INK, lw=0.3, zorder=0.4))
    ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0,rounding_size=%g" % (h / 2), fc="white", ec=INK, lw=0.5, zorder=0.6))
    if boss:
        bw, bh = t + 3.0, 7.0          # boss: metal block through the wall with the injector bore on the axis
        ax.add_patch(Rectangle((x0 - t - 1.6, ym - bh / 2), bw + 1.6, bh, fc="white", ec=INK, lw=lw, zorder=4))
        ax.add_patch(Rectangle((x0 - t - 1.6, ym - 0.55), bw + 1.6 + 3.0, 1.1, fc="white", ec=INK, lw=0.6, zorder=5))
    ax.plot([x0 + (7.2 if boss else 0), x0 + w], [ym, ym], color=INK, lw=0.7, ls=(0, (5, 2.5)), zorder=1.5, dash_capstyle="butt")
    return ym

def fig_twozone():
    """Two-zone model of the tank gas (longitudinal section) and the wall discretisation (section A)."""
    fig = plt.figure(figsize=(TWO, 66 * MM))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 178); ax.set_ylim(0, 66); ax.axis("off")
    fs = 8
    # ---------------- (a) tank ------------------------------------------------------------------------
    x0, y0, w, h = 22.0, 14.0, 92.0, 34.0
    liner, comp = 0.9, 2.5
    t = liner + comp
    ym = tank_section(ax, x0, y0, w, h, liner, comp)
    ax.text(1.0, 63.0, "(a)", fontsize=9, fontweight="bold", va="center")
    # inlet line, jet and entrainment
    _arrow(ax, (3.0, ym), (x0 - t - 1.6, ym), lw=H2_LW, head=2.6)
    ax.text(3.0, ym + 3.2, "$\\dot m,\\ h_{in}$", fontsize=fs, va="center")
    ax.text(3.0, ym - 3.4, "from the\nprecooler", fontsize=7, va="top", linespacing=1.1)
    xt = x0 + 6.0                       # injector tip
    # jet: denser than the resident gas, so its axis bends below the mid-plane; drawn as two edges and a centre line
    s = np.linspace(0, 1, 40)
    xj = xt + 30.0 * s
    yc = ym - 5.2 * s ** 1.8
    half = 0.45 + 3.3 * s
    ax.plot(xj, yc + half, color=INK, lw=0.6, zorder=5)
    ax.plot(xj, yc - half, color=INK, lw=0.6, zorder=5)
    ax.plot(xj, yc, color=INK, lw=0.5, ls=(0, (6, 2, 1, 2)), zorder=5)
    # entrained flow: two short curved arrows into the jet from the lower zone
    for xe in (xt + 11.0, xt + 21.0):
        se = (xe - xt) / 30.0
        ye = ym - 5.2 * se ** 1.8 - (0.45 + 3.3 * se)
        p0, p1 = (xe - 4.2, ye - 5.4), (xe, ye - 0.5)
        ax.add_patch(PathPatch(Path([p0, (xe - 0.6, ye - 5.0), (xe, ye - 2.6)], [Path.MOVETO, Path.CURVE3, Path.CURVE3]), fc="none", ec=INK, lw=0.6, zorder=5))
        _head(ax, p1, (0.08, 1.0), INK, 1.7)
    ax.text(xt + 11.0, y0 + 3.6, "entrained flow $\\dot m_e$", fontsize=7.5, ha="center", va="center")
    # exchange across the interface, on one grid: net flow, then the mixing pair
    xn, xm = x0 + 48.0, x0 + 56.5
    _arrow(ax, (xn, ym - 5.5), (xn, ym + 5.5), color=INK, lw=1.0)
    ax.text(xn, ym + 7.6, "$\\dot m_{lu}$", fontsize=fs, ha="center", va="center")
    _arrow(ax, (xm, ym - 5.5), (xm, ym + 5.5), color=PETROL, lw=1.0)
    _arrow(ax, (xm + 3.0, ym + 5.5), (xm + 3.0, ym - 5.5), color=PETROL, lw=1.0)
    ax.text(xm + 1.5, ym + 7.6, "$\\dot m_x$", fontsize=fs, ha="center", va="center", color=PETROL)
    # zone states, left-aligned on one line
    xl = x0 + 66.5
    ax.text(xl, ym + 11.2, "upper zone", fontsize=fs, va="center")
    ax.text(xl, ym + 7.4, "$m_u,\\ U_u,\\ T_u$", fontsize=fs, va="center")
    ax.text(xl, ym + 3.6, "$V_u=\\phi V$", fontsize=fs, va="center")
    ax.text(xl, ym - 3.6, "lower zone", fontsize=fs, va="center")
    ax.text(xl, ym - 7.4, "$m_l,\\ U_l,\\ T_l$", fontsize=fs, va="center")
    ax.text(xl, ym - 11.2, "$V_l=(1-\\phi)V$", fontsize=fs, va="center")
    # wall heat: from the gas through the wall
    xq = x0 + 39.0
    _arrow(ax, (xq, y0 + h - 4.0), (xq, y0 + h + t + 4.5), color=BRICK, lw=1.0)
    ax.text(xq + 2.0, y0 + h + t + 3.2, "$\\dot Q_u$", fontsize=fs, color=BRICK, va="center")
    _arrow(ax, (xq, y0 + 4.0), (xq, y0 - t - 4.5), color=BRICK, lw=1.0)
    ax.text(xq + 2.0, y0 - t - 3.2, "$\\dot Q_l$", fontsize=fs, color=BRICK, va="center")
    # one pressure
    ax.text(x0 + w / 2, 3.2, "one pressure in both zones:  $P(\\rho_u,u_u)=P(\\rho_l,u_l)$", ha="center", va="center", fontsize=fs)
    # dimensions
    ax.text(x0 + w / 2, 61.2, "$L$", fontsize=fs, ha="center", va="center", bbox=dict(fc="white", ec="none", pad=1.0), zorder=6)
    ax.annotate("", (x0, 61.2), (x0 + w, 61.2), arrowprops=dict(arrowstyle="<|-|>", lw=0.5, color=INK, shrinkA=0, shrinkB=0, mutation_scale=5))
    for xx in (x0, x0 + w):
        ax.plot([xx, xx], [y0 + h + t + 1.2, 63.8], color=INK, lw=0.35, zorder=0)
    ax.text(xt - 1.0, ym - 6.2, "$d$", fontsize=7.5, ha="center", va="center")
    ax.plot([xt - 1.0, xt - 1.0], [ym - 3.6, ym - 0.75], color=INK, lw=0.35)
    # section mark for the wall detail
    xa = x0 + 60.0
    ax.add_patch(Circle((xa, y0 + h + t / 2), 3.0, fc="none", ec=INK, lw=0.6, ls=(0, (3, 1.5)), zorder=7))
    ax.text(xa + 4.2, y0 + h + t + 2.6, "A", fontsize=fs, fontweight="bold", va="center")
    # ---------------- (b) wall section ---------------------------------------------------------------
    ax.text(124.0, 63.0, "(b)", fontsize=9, fontweight="bold", va="center")
    ax.text(130.5, 63.0, "wall section A (not to scale)", fontsize=fs, va="center")
    wx, wy, wh = 136.0, 16.0, 30.0
    cl = [2.2, 3.0, 4.0]                 # liner cells, graded
    cc = [2.2, 2.9, 3.7, 4.7, 5.9]       # composite cells
    wl, wc = sum(cl), sum(cc)
    key = 5.0                            # material strip at the top
    ax.add_patch(Rectangle((wx, wy + wh - key), wl, key, fc="white", ec=INK, lw=0.6, hatch=".....", zorder=2))
    ax.add_patch(Rectangle((wx + wl, wy + wh - key), wc, key, fc="white", ec=INK, lw=0.6, hatch="//////", zorder=2))
    ax.add_patch(Rectangle((wx, wy), wl + wc, wh, fc="none", ec=INK, lw=0.9, zorder=4))
    ax.plot([wx + wl, wx + wl], [wy, wy + wh], color=INK, lw=0.9, zorder=4)
    edges = np.cumsum([0] + cl + cc)
    yn = wy + (wh - key) / 2
    for i, e in enumerate(edges[1:-1]):
        if abs(e - wl) > 1e-9:
            ax.plot([wx + e, wx + e], [wy, wy + wh - key], color=INK, lw=0.35, zorder=3)
    for a, b in zip(edges[:-1], edges[1:]):
        ax.plot(wx + 0.5 * (a + b), yn, "o", ms=2.6, mfc=INK, mec=INK, mew=0, zorder=5)
    ax.text(wx + wl / 2, wy + wh + 2.4, "liner", ha="center", va="center", fontsize=7.5)
    ax.text(wx + wl + wc / 2, wy + wh + 2.4, "composite", ha="center", va="center", fontsize=7.5)
    # boundary conditions
    xg, xr = wx - 4.7, wx + wl + wc + 4.7
    _arrow(ax, (wx - 8.5, yn), (wx - 0.45, yn), color=BRICK, lw=1.0)
    _arrow(ax, (wx + wl + wc + 0.3, yn), (wx + wl + wc + 8.5, yn), color=BRICK, lw=1.0)
    for xx, a, b, c in ((xg, "gas", "$T_j$", "$\\alpha_j$"), (xr, "air", "$T_{amb}$", "$\\alpha_{out}$")):
        ax.text(xx, yn + 10.2, a, ha="center", va="center", fontsize=7.5)
        ax.text(xx, yn + 6.6, b, ha="center", va="center", fontsize=7.5)
        ax.text(xx, yn + 2.6, c, ha="center", va="center", fontsize=7.5, color=BRICK)
    ax.plot(wx, yn - 5.0, "o", ms=3.4, mfc="white", mec=INK, mew=0.7, zorder=6)
    ax.text(wx - 1.3, yn - 5.0, "$T_{s,j}$", ha="right", va="center", fontsize=7.5)
    # coordinate through the wall
    ya = wy - 3.4
    _arrow(ax, (wx, ya), (wx + wl + wc, ya), lw=0.6, head=1.8)
    ax.plot([wx, wx], [ya - 1.0, ya + 1.0], color=INK, lw=0.6)
    ax.text(wx, ya - 3.2, "$y=0$", ha="center", va="center", fontsize=7.5)
    ax.text(wx + wl + wc, ya - 3.2, "$y=\\delta$", ha="center", va="center", fontsize=7.5)
    ax.text(wx + (wl + wc) / 2, 3.2, "finite volumes, finer towards the gas", ha="center", va="center", fontsize=7.5)
    out(fig, "fig02_twozone")


# ---------------------------------------------------------------------------------------------------------
# contour labels: each label goes to the point of its line that is farthest from every other line, marker,
# legend and label, so no label touches data or another label
def _lines_px(ax, cs):
    res = []
    for lev, p in zip(cs.levels, cs.get_paths()):
        for poly in p.to_polygons(closed_only=False):
            if len(poly) > 1:
                px = ax.transData.transform(poly)
                seg = np.hypot(*np.diff(px, axis=0).T); s = np.r_[0, np.cumsum(seg)]
                if s[-1] < 2:
                    continue
                t = np.arange(0, s[-1], 1.5)
                res.append((lev, np.c_[np.interp(t, s, px[:, 0]), np.interp(t, s, px[:, 1])]))
    return res


def place_labels(ax, labelled, obstacles=(), avoid=(), boxes=(), fs=6.5):
    from scipy.spatial import cKDTree
    fig = ax.figure; fig.canvas.draw()
    bb = ax.get_window_extent()
    sets = [cs for cs, _ in labelled] + list(obstacles)
    lines = [(k, lev, r) for k, cs in enumerate(sets) for lev, r in _lines_px(ax, cs)]
    av = [ax.transData.transform(p) for p in avoid]
    rects = [b.get_window_extent() for b in boxes]
    placed = []
    scale = fig.dpi / 72.0
    for k, (cs, fmt) in enumerate(labelled):
        pts = []
        for lev in cs.levels:
            best = None
            for i, (kk, l, r) in enumerate(lines):
                if kk != k or l != lev or len(r) < 30:
                    continue
                others = [rr for j, (_, _, rr) in enumerate(lines) if j != i]
                d = cKDTree(np.vstack(others)).query(r)[0] if others else np.full(len(r), 99.0)
                half = 0.5 * fs * scale * (len(fmt % lev) * 0.55 + 0.6)
                d = d - 0.6 * fs * scale
                edge = np.minimum.reduce([r[:, 0] - bb.x0, bb.x1 - r[:, 0], r[:, 1] - bb.y0, bb.y1 - r[:, 1]]) - half
                d = np.minimum(d, edge)
                for p in av + placed:
                    d = np.minimum(d, np.hypot(*(r - p).T) - half - 6 * scale)
                for R in rects:
                    dx = np.maximum.reduce([R.x0 - r[:, 0], np.zeros(len(r)), r[:, 0] - R.x1])
                    dy = np.maximum.reduce([R.y0 - r[:, 1], np.zeros(len(r)), r[:, 1] - R.y1])
                    d = np.minimum(d, np.hypot(dx, dy) - half)
                n = len(r); d[:10] = -1e9; d[n - 10:] = -1e9
                j = int(np.argmax(d))
                if best is None or d[j] > best[0]:
                    best = (d[j], r[j])
            if best is not None:
                placed.append(best[1]); pts.append(tuple(ax.transData.inverted().transform(best[1])))
        if pts:
            ax.clabel(cs, manual=pts, fmt=fmt, fontsize=fs, inline=True, inline_spacing=7)


# ---------------------------------------------------------------------------------------------------------
def fig_validation():
    v = load("validation")
    fig, axs = plt.subplots(2, 2, figsize=(TWO, 118 * MM))
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.085, top=0.94, wspace=0.26, hspace=0.42)
    h = v["hist"]["amb"]; mc = v["mc"]
    ax = axs[0, 0]
    ax.fill_between(mc["t"], mc["p025"], mc["p975"], fc="none", ec=PETROL, lw=0.0, hatch="//////", alpha=0.55)
    ax.plot(h["s"]["t"], h["s"]["T_bulk"] - C0, color=PETROL)
    ax.plot(h["s0"]["t"], h["s0"]["T_bulk"] - C0, color=INK, ls=(0, (1.2, 1.4)), lw=1.0)
    ax.plot(h["case"]["t"], h["case"]["T"], "o", mfc="white", mec=INK)
    ax.set_xlabel("$t$ [s]"); ax.set_ylabel("$T$ [°C]"); ax.set_xlim(0, 270); ax.set_ylim(0, 110); tag(ax, "a")
    hs = [Line2D([], [], color=PETROL), Rectangle((0, 0), 1, 1, fc="none", ec=PETROL, hatch="//////", lw=0),
          Line2D([], [], color=INK, ls=(0, (1.2, 1.4))), Line2D([], [], ls="", marker="o", mfc="white", mec=INK)]
    ax.legend(hs, ["model, mixed mean", "95 % input-uncertainty band", "model without boss", "measured, tank average"],
              loc="lower right", fontsize=7)
    ax = axs[0, 1]; h = v["hist"]["pre"]
    ax.plot(h["s"]["t"], h["s"]["T_bulk"] - C0, color=PETROL, label="model, mixed mean")
    ax.plot(h["case"]["t"], h["case"]["T"], "o", mfc="white", mec=INK, label="measured, tank average")
    ax.set_xlabel("$t$ [s]"); ax.set_ylabel("$T$ [°C]"); ax.set_xlim(0, 215); ax.set_ylim(0, 110)
    ax.legend(loc="upper left", fontsize=7); tag(ax, "b")
    ax = axs[1, 0]; h = v["hist"]["fig5"]
    ax.plot(h["s"]["t"], h["s"]["T_u"] - C0, color=BRICK, label="model, upper zone")
    ax.plot(h["s"]["t"], h["s"]["T_l"] - C0, color=PETROL, ls=(0, (5, 2)), label="model, lower zone")
    ax.plot(h["case"]["t"], h["case"]["T"], "s", mfc="white", mec=INK, label="measured, TC-1 to TC-6")
    ax.text(0.03, 0.96, "calibration fill", transform=ax.transAxes, ha="left", va="top", fontsize=7)
    ax.set_xlabel("$t$ [s]"); ax.set_ylabel("$T$ [°C]"); ax.set_xlim(0, 270); ax.set_ylim(0, 110)
    ax.legend(loc="lower right", fontsize=7); tag(ax, "c")
    ax = axs[1, 1]
    for key, col, ls, mk, lab in (("amb", PETROL, "-", "o", "gas at 20 °C"), ("pre", BRICK, (0, (5, 2)), "^", "gas at −30 °C")):
        h = v["hist"][key]
        ax.plot(h["s"]["t"], h["s"]["P"] / 1e6, color=col, ls=ls, label="model, " + lab)
        ax.plot(h["case"]["tP"], h["case"]["P"], mk, mfc="white", mec=INK, label="measured, " + lab)
    ax.set_xlabel("$t$ [s]"); ax.set_ylabel("$P$ [MPa]"); ax.set_xlim(0, 270); ax.set_ylim(0, 85)
    ax.legend(loc="lower right", fontsize=7, handletextpad=0.8); tag(ax, "d")
    out(fig, "fig03_validation_histories")

    fig, axs = plt.subplots(2, 2, figsize=(TWO, 150 * MM))
    fig.subplots_adjust(left=0.08, right=0.985, bottom=0.07, top=0.95, wspace=0.28, hspace=0.34)
    t = v["tab_two-stage"]; rows = t["rows"]
    cal_rows = {tuple(r) for r in load("split")["cal"]["rows"]}
    grp = [("fills to 72 MPa", lambda r: r[2] > 70, "o", "white"), ("fills 15 to 69 MPa", lambda r: 14 < r[1] < 16, "s", INK),
           ("fills to 30 MPa", lambda r: r[2] < 31, "^", "white")]
    for ax, key, col, lab, lim, tg in ((axs[0, 0], "Tu", 5, "$T_{TC5}$", (30, 110), "a"),
                                        (axs[0, 1], "Ttop", 6, "$T_{wall,max}$", (25, 62), "b"),
                                        (axs[1, 0], "Tboss", 7, "$T_{boss,max}$", (15, 60), "c")):
        ax.plot(lim, lim, color=INK, lw=0.7)
        ax.plot(lim, [lim[0] + 5, lim[1] + 5], color=MID, lw=0.6, ls=(0, (4, 2)))
        ax.plot(lim, [lim[0] - 5, lim[1] - 5], color=MID, lw=0.6, ls=(0, (4, 2)))
        for name, sel, mk, fc in grp:
            ix = [i for i, r in enumerate(rows) if sel(r)]
            ax.plot([rows[i][col] for i in ix], [t[key][i] for i in ix], mk, ms=4.5, mfc=fc, mec=INK, mew=0.8, ls="", label=name)
        # calibration fills (boss area and mixing efficiency) are ringed; all other fills are independent
        ic = [i for i, r in enumerate(rows) if tuple(r) in cal_rows]
        ax.plot([rows[i][col] for i in ic], [t[key][i] for i in ic], "o", ms=8.5, mfc="none", mec=BRICK, mew=0.8, ls="",
                label="calibration fills (ringed)")
        ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal")
        ax.set_xlabel("measured " + lab + " [°C]"); ax.set_ylabel("model " + lab + " [°C]"); tag(ax, tg)
    axs[0, 0].legend(loc="lower right", fontsize=7)
    ax = axs[1, 1]
    t8 = v["table8_T"]
    lim = (25, 112)
    ax.plot(lim, lim, color=INK, lw=0.7)
    ax.plot(lim, [lim[0] + 5, lim[1] + 5], color=MID, lw=0.6, ls=(0, (4, 2)))
    ax.plot(lim, [lim[0] - 5, lim[1] - 5], color=MID, lw=0.6, ls=(0, (4, 2)))
    ax.plot(t8["implied"], t8["pred"], "D", ms=4.2, mfc="white", mec=INK, ls="", label="29 L precooled, mixed mean")
    for row, mk in zip(v["tank244"], ("o", "s")):
        runs = [r for r in row["runs"] if r[0] == 3.0]
        lo, hi = runs[0][2], runs[1][2]
        x = row["case"]["Tf"]
        ax.plot([x, x], [lo, hi], color=BRICK, lw=1.1)
        ax.plot(x, lo, mk, ms=4.5, mfc=BRICK, mec=BRICK, ls="")
        ax.plot(x, hi, mk, ms=4.5, mfc="white", mec=BRICK, ls="")
    ax.plot([], [], "o", mfc=BRICK, mec=BRICK, ls="", label="244 L fast, inlet at minimum")
    ax.plot([], [], "s", mfc=BRICK, mec=BRICK, ls="", label="244 L slow, inlet at minimum")
    ax.plot([], [], "o", mfc="white", mec=BRICK, ls="", label="244 L, open: inlet 10 K warmer")
    ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal")
    ax.set_xlabel("measured or implied $T$ [°C]"); ax.set_ylabel("model $T$ [°C]"); ax.legend(loc="lower right", fontsize=6.8, bbox_to_anchor=(1.03, -0.01), handletextpad=0.5); tag(ax, "d")
    out(fig, "fig04_validation_parity")


# ---------------------------------------------------------------------------------------------------------
def fig_reference():
    r = load("reference"); s = r["ref"]["s"]; s1 = r["onezone"]["s"]
    fig, axs = plt.subplots(2, 2, figsize=(TWO, 112 * MM), sharex=True)
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.09, top=0.94, wspace=0.26, hspace=0.25)
    sw = np.where(np.diff(s["bank"]) > 0)[0]
    tsw = [s["t"][i + 1] for i in sw]
    ax = axs[0, 0]
    ax.plot(s["t"], s["P"] / 1e6, color=PETROL)
    for x in tsw:
        for a in axs.flat:
            a.axvline(x, color=MID, lw=0.6, ls=(0, (1.2, 1.4)), ymin=(0.40 if a is axs[0, 1] else 0.0))
    edges = [0.0] + tsw + [s["t"][-1]]
    for (a0, a1), lab in zip(zip(edges[:-1], edges[1:]), ("low bank", "medium bank", "high bank")):
        ax.text(0.5 * (a0 + a1), 82, lab, ha="center", fontsize=7)
    ax.set_ylabel("$P$ [MPa]"); ax.set_ylim(0, 90); tag(ax, "a")
    ax = axs[0, 1]
    ax.plot(s["t"], s["T_u"] - C0, color=BRICK, label="upper zone $T_u$")
    ax.plot(s["t"], s["T_l"] - C0, color=PETROL, ls=(0, (5, 2)), label="lower zone $T_l$")
    ax.plot(s1["t"], s1["T_bulk"] - C0, color=INK, ls=(0, (6, 1.5, 1.5, 1.5)), lw=0.9, marker="^", ms=3.4, mfc="white", mew=0.7,
            markevery=(0.03, 0.12), label="single-zone limit")
    ax.plot(s["t"], s["Ts_u"] - C0, color=INK, ls=(0, (1.2, 1.4)), lw=0.9, marker="o", ms=3.2, mfc=INK, mew=0.7,
            markevery=(0.09, 0.12), label="liner surface, upper")
    ax.set_ylabel("$T$ [°C]"); ax.set_ylim(0, 95); ax.legend(loc="lower right", fontsize=7, handletextpad=1.0, handlelength=2.8); tag(ax, "b")
    limit(ax, x=s["t"][-1] * 0.03, ha="left")
    ax = axs[1, 0]
    ax.plot(s["t"], s["mdot"] * 1e3, color=PETROL)
    limit(ax, 60, "60 g/s", x=s["t"][-1] * 0.03, ha="left")
    ax.set_ylabel("$\\dot m$ [g/s]"); ax.set_xlabel("$t$ [s]"); ax.set_ylim(0, 70); tag(ax, "c")
    ax = axs[1, 1]
    ax.plot(s["t"], s["Q_pc"] / 1e3, color=PETROL)
    limit(ax, 60, "60 kW capacity", x=s["t"][-1] * 0.03, ha="left")
    ax.set_ylabel("$\\dot Q_{pc}$ [kW]"); ax.set_xlabel("$t$ [s]"); ax.set_ylim(0, 70); tag(ax, "d")
    for a in axs.flat:
        a.set_xlim(0, s["t"][-1])
    out(fig, "fig05_reference_fill")


def fig_maps():
    m = load("maps"); ref = load("reference")
    fig, axs = plt.subplots(1, 3, figsize=(TWO, 72 * MM), sharey=True)
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.29, top=0.9, wspace=0.12)
    for ax, T, tg in zip(axs, (0.0, 25.0, 40.0), "abc"):
        d = m[T]; Z = d["Z"][:, :, 0]
        cl = ax.contour(d["r"], d["tp"], Z, levels=np.arange(40, 130, 10), colors=[MID], linewidths=0.6)
        c85 = ax.contour(d["r"], d["tp"], Z, levels=[85], colors=[INK], linewidths=1.6)
        ct = ax.contour(d["r"], d["tp"], d["Z"][:, :, 1], levels=[120, 180, 240, 360], colors=[PETROL], linewidths=0.9,
                        linestyles=[(0, (4, 2))])
        j = ref["j2601"][T]
        ax.plot(j["x"][0], -40, marker="*", ms=17, mfc="white", mec="white", mew=1.5, zorder=5)
        ax.plot(j["x"][0], -40, marker="*", ms=9, mfc="white", mec=BRICK, mew=1.0, zorder=6)
        ax.set_ylim(-43, 0)
        ax.set_xlabel("$r$ [MPa/min]"); tag(ax, tg)
        ax.text(0.98, 1.02, "$T_{amb}$ = %d °C" % T, transform=ax.transAxes, ha="right", va="bottom", fontsize=8)
        place_labels(ax, [(ct, "%d s"), (cl, "%d")], obstacles=[c85], avoid=[(j["x"][0], -40)])
    axs[0].set_ylabel("$T_{pc}$ [°C]")
    hs = [Line2D([], [], color=MID, lw=0.6), Line2D([], [], color=INK, lw=1.6), Line2D([], [], color=PETROL, lw=0.9, ls=(0, (4, 2))),
          Line2D([], [], ls="", marker="*", ms=8, mfc="white", mec=BRICK)]
    fig.legend(hs, ["$T_{hot}$ [°C]", "$T_{hot}$ = 85 °C", "fill time $t_f$", "SAE J2601 table fill"], loc="lower center",
               ncol=4, bbox_to_anchor=(0.53, -0.01), fontsize=7.5)
    out(fig, "fig06_envelope")


def fig_mixing():
    """Predicted end-of-fill spread between the zones for the JRC fill against the two closure parameters."""
    m = load("mixing")
    fig, ax = plt.subplots(figsize=(ONE, 70 * MM))
    fig.subplots_adjust(left=0.16, right=0.97, bottom=0.16, top=0.97)
    B, R = np.meshgrid(m["betas"], m["rics"], indexing="ij")
    cl = ax.contour(R, B, m["spread"], levels=[2, 6, 20, 30], colors=[MID], linewidths=0.6)
    cm = ax.contour(R, B, m["spread"], levels=[m["measured"]], colors=[PETROL], linewidths=1.1, linestyles=[(0, (4, 2))])
    cb = ax.contour(R, B, m["spread"], levels=[m["spread_max"]], colors=[INK], linewidths=1.6)
    b, r = m["contour"][0]
    ax.plot(1.0, 0.35, "o", ms=5, mfc="white", mec=INK, mew=0.9, zorder=6)
    ax.plot(r, b, "s", ms=5, mfc=INK, mec=INK, zorder=6)
    ax.plot(0.1, 0.15, "^", ms=5.5, mfc=BRICK, mec=BRICK, zorder=6)
    ax.set_xscale("log"); ax.set_xlim(0.08, 10); ax.set_ylim(0.09, 1.02)
    ax.set_xticks([0.1, 0.3, 1, 3, 10]); ax.set_xticklabels(["0.1", "0.3", "1", "3", "10"]); ax.minorticks_off()
    ax.set_xlabel("$Ri_c$"); ax.set_ylabel("$\\beta$")
    hs = [Line2D([], [], color=PETROL, lw=1.1, ls=(0, (4, 2))), Line2D([], [], color=INK, lw=1.6),
          Line2D([], [], ls="", marker="o", ms=5, mfc="white", mec=INK, mew=0.9), Line2D([], [], ls="", marker="s", ms=5, mfc=INK, mec=INK),
          Line2D([], [], ls="", marker="^", ms=5.5, mfc=BRICK, mec=BRICK)]
    leg = ax.legend(hs, ["measured spread, %.0f K" % m["measured"], "plausible bound, %.0f K" % m["spread_max"], "calibrated",
                         "weakest plausible mixing", "box corner"], loc="upper right", fontsize=7, borderaxespad=0.2)
    place_labels(ax, [(cl, "%d K")], obstacles=[cm, cb], avoid=[(1.0, 0.35), (r, b), (0.1, 0.15)], boxes=[leg])
    out(fig, "fig07_mixing")



def fig_region():
    """Maximum local temperature of the robust least-electricity design over the closure parameters, with the plausible
    region, the points at which every robust design was checked and the constrained pair."""
    g = load("robust_region")
    fig, axs = plt.subplots(1, 2, figsize=(TWO, 74 * MM), sharey=True)
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.16, top=0.85, wspace=0.10)
    B, R = np.meshgrid(g["betas"], g["rics"], indexing="ij")
    T = g["maps"]["lean"]
    b, r = g["contour"][0]
    ax = axs[0]
    cl = ax.contour(R, B, T, levels=[84, 86, 90, 100], colors=[MID], linewidths=0.6)
    cb = ax.contour(R, B, g["spread"], levels=[g["bound"]], colors=[INK], linewidths=1.6)
    ax.plot(r, b, "s", ms=5, mfc=INK, mec=INK, zorder=6)
    ax.set_ylabel("$\\beta$"); tag(ax, "a")
    ax2 = axs[1]
    ins = g["inside"]
    # points strictly inside the region; the points on the bound itself are described in the caption
    ax2.contour(R, B, g["spread"], levels=[g["bound"]], colors=[INK], linewidths=1.6)
    far = g["spread"] < 0.93 * g["bound"]
    ax2.plot(R[ins & far], B[ins & far], ".", ms=2.2, color=PETROL, zorder=4)
    tag(ax2, "b")
    for a_ in axs:
        a_.set_xscale("log"); a_.set_xlim(0.08, 10); a_.set_ylim(0.09, 1.04)
        a_.set_xticks([0.1, 0.3, 1, 3, 10]); a_.set_xticklabels(["0.1", "0.3", "1", "3", "10"]); a_.minorticks_off()
        a_.set_xlabel("$Ri_c$")
    hs = [Line2D([], [], color=INK, lw=1.6), Line2D([], [], color=MID, lw=0.6), Line2D([], [], ls="", marker="s", ms=5, mfc=INK, mec=INK),
          Line2D([], [], ls="", marker=".", ms=4, color=PETROL)]
    fig.legend(hs, ["plausible bound, %.0f K" % g["bound"], "(a) $T_{hot}$ of the design", "(a) constrained pair", "(b) points checked"],
               loc="upper center", ncol=4, fontsize=7, frameon=False)
    place_labels(ax, [(cl, "%g °C")], obstacles=[cb], avoid=[(r, b)])
    out(fig, "fig13_region")


# ---------------------------------------------------------------------------------------------------------
def _front(ax, F, style, label, every=1):
    o = np.argsort(F[:, 0])
    ax.plot(F[o, 0], F[o, 1], label=label, **style)


def fig_robust():
    """The main result: the price of robustness to weak mixing at 25 degC."""
    o = load("optimise"); b = o[25.0]; ref = b["ref"]
    fig, axs = plt.subplots(1, 3, figsize=(TWO, 66 * MM))
    fig.subplots_adjust(left=0.065, right=0.99, bottom=0.30, top=0.90, wspace=0.34)
    ax = axs[0]
    st = {"nominal": dict(color=INK, ls="-", lw=1.1),
          "robust": dict(color=PETROL, ls=(0, (5, 2)), lw=1.3),
          "box": dict(color=BRICK, ls=(0, (1.2, 1.4)), lw=1.3)}
    lab = {"nominal": "nominal, calibrated closure", "robust": "robust, weakest plausible mixing", "box": "robust, box corner"}
    for k in ("nominal", "robust", "box"):
        _front(ax, b[k]["F"], st[k], lab[k])
    ax.plot(ref["t"], ref["e_station"], "*", ms=10, mfc="white", mec=INK, mew=1.0, ls="", label="SAE J2601 table fill")
    Fb = b["box"]["F"]; ib = int(np.argmax(Fb[:, 0]))
    ax.plot(Fb[ib, 0], Fb[ib, 1], "|", ms=8, mew=1.3, color=BRICK)
    ax.annotate("box corner:\nno feasible fill\nbeyond %.0f s" % Fb[ib, 0], (Fb[ib, 0], Fb[ib, 1]), xytext=(262, 2.36), fontsize=7,
                color=BRICK, arrowprops=dict(arrowstyle="-", lw=0.5, color=BRICK, shrinkB=6, shrinkA=3))
    ax.set_xlabel("$t_f$ [s]"); ax.set_ylabel("$e_{st}$ [kWh/kg]"); ax.set_xlim(100, 420); tag(ax, "a")
    # (b) penalty of robustness: extra electricity at equal fill time, robust minus nominal
    ax = axs[1]
    Fn = b["nominal"]["F"][np.argsort(b["nominal"]["F"][:, 0])]
    tg = np.linspace(max(Fn[0, 0], b["robust"]["F"][:, 0].min()), 420, 120)
    def lower_env(F, t):
        F = F[np.argsort(F[:, 0])]
        return np.array([F[F[:, 0] <= x + 1e-9, 1].min() if (F[:, 0] <= x + 1e-9).any() else np.nan for x in t])
    en = lower_env(Fn, tg)
    for k in ("robust", "box"):
        er = lower_env(b[k]["F"], tg)
        er[tg > b[k]["F"][:, 0].max() + 1e-9] = np.nan
        ax.plot(tg, 100 * (er / en - 1), **st[k])
    ax.axhline(0, color=INK, lw=0.6)
    ax.axvline(ref["t"], color=MID, lw=0.6, ls=(0, (1.2, 1.4)))
    ax.text(ref["t"] + 9, 1.15, "J2601\nfill time", fontsize=7, va="top")
    ax.set_xlabel("$t_f$ [s]"); ax.set_ylabel("$\\Delta e_{st}$ at equal $t_f$ [%]"); ax.set_xlim(tg[0] - 22, tg[-1]); ax.set_ylim(-0.35, 1.2); tag(ax, "b")
    # (c) maximum local temperature of the selected designs: nominal mixing and worst plausible weak mixing
    ax = axs[2]
    names = [("fast", "shortest"), ("knee", "compromise"), ("lean", "least $e_{st}$")]
    x = np.arange(len(names))
    for j, (k, mk, off) in enumerate((("nominal", "o", -0.17), ("robust", "s", 0.17))):
        ch = b[k]["checks"]
        for i, (nm, _) in enumerate(names):
            rows = ch[nm]
            nom = [r[2] for r in rows if abs(r[0] - 0.35) < 1e-9 and abs(r[1] - 1.0) < 1e-9][0]
            plaus = max(r[2] for r in rows[:-2])
            col = INK if k == "nominal" else PETROL
            ax.plot([i + off, i + off], [nom, plaus], color=col, lw=1.0)
            ax.plot(i + off, nom, mk, ms=4.5, mfc="white", mec=col, ls="")
            ax.plot(i + off, plaus, mk, ms=4.5, mfc=col, mec=col, ls="")
    ax.set_xticks(x); ax.set_xticklabels([n[1] for n in names]); ax.set_xlim(-0.6, 2.6)
    ax.set_ylabel("$T_{hot}$ [°C]"); tag(ax, "c")
    lo, hi = ax.get_ylim(); ax.set_ylim(lo - 1, max(hi, 86.5) + 1)
    limit(ax, x=-0.55, ha="left")
    hs = [Line2D([], [], **st["nominal"]), Line2D([], [], **st["robust"]), Line2D([], [], **st["box"]),
          Line2D([], [], ls="", marker="*", ms=9, mfc="white", mec=INK),
          Line2D([], [], ls="", marker="o", mfc="white", mec=INK), Line2D([], [], ls="", marker="o", mfc=INK, mec=INK)]
    fig.legend(hs, ["optimised with the calibrated closure", "robust to the weakest plausible mixing", "robust to the box corner",
                    "SAE J2601 table fill", "(c) evaluated with the calibrated closure", "(c) evaluated with the weakest plausible mixing"],
               loc="lower center", ncol=3, bbox_to_anchor=(0.52, 0.0), fontsize=7.2, columnspacing=1.6)
    out(fig, "fig08_robust")


def fig_pareto():
    o = load("optimise")
    b = o[25.0]
    fig, axs = plt.subplots(2, 2, figsize=(TWO, 118 * MM))
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.085, top=0.95, wspace=0.26, hspace=0.42)
    ax = axs[0, 0]
    sty = {0.0: dict(color=PETROL, ls=(0, (5, 2))), 25.0: dict(color=INK, ls="-"), 40.0: dict(color=BRICK, ls=(0, (1.2, 1.4)), lw=1.3)}
    mk = {0.0: "o", 25.0: "s", 40.0: "^"}
    for T in (0.0, 25.0, 40.0):
        F = o[T]["robust"]["F"]; rf = o[T]["ref"]
        _front(ax, F, sty[T], "%d °C" % T)
        ax.plot(rf["t"], rf["e_station"], mk[T], ms=5.5, mfc="white", mec=sty[T]["color"], mew=1.0, ls="")
    F2 = b["robust_seed2"]["F"]
    ax.plot(F2[:, 0], F2[:, 1], "x", ms=3.2, color=INK, mew=0.6, ls="", label="25 °C, second seed")
    ax.plot([], [], "s", ms=5.5, mfc="white", mec=INK, ls="", label="J2601 fill (open marks)")
    ax.set_xlabel("$t_f$ [s]"); ax.set_ylabel("$e_{st}$ [kWh/kg]"); ax.set_xscale("log")
    ax.set_xticks([100, 200, 400, 800]); ax.set_xticklabels(["100", "200", "400", "800"]); ax.minorticks_off()
    ax.set_ylim(1.95, 3.25)
    ax.legend(loc="upper right", fontsize=7, ncol=2, columnspacing=1.0); tag(ax, "a")
    F = b["robust"]["F"]; X = b["robust"]["X"]
    o_ = np.argsort(F[:, 0]); F, X = F[o_], X[o_]
    x0 = b["ref_x"]
    for ax, (i, j), (la, lb), yl, ref_v, tg in ((axs[0, 1], (0, 1), ("first stage $r_1$", "second stage $r_2$"), "$r$ [MPa/min]", x0[0], "b"),
                                                (axs[1, 0], (5, 6), ("start of fill $T_{pc,a}$", "end of fill $T_{pc,b}$"), "$T_{pc}$ [°C]", x0[5], "c"),
                                                (axs[1, 1], (3, 4), ("low to medium $\\Delta P_1$", "medium to high $\\Delta P_2$"), "$\\Delta P$ [MPa]", x0[3], "d")):
        ax.plot(F[:, 0], X[:, i], "o", ms=3.2, mfc="white", mec=PETROL, ls="", label=la)
        ax.plot(F[:, 0], X[:, j], "^", ms=3.2, mfc=BRICK, mec=BRICK, ls="", label=lb)
        ax.axhline(ref_v, color=INK, lw=0.7, ls=(0, (6, 2)))
        ax.set_xlabel("$t_f$ [s]"); ax.set_ylabel(yl); tag(ax, tg)
        ax.legend(loc="best", fontsize=7)
    out(fig, "fig09_pareto")


def fig_effectiveness():
    o = load("optimise"); m = load("maps")
    b = o[25.0]; ref = b["ref"]
    fig, axs = plt.subplots(2, 2, figsize=(TWO, 128 * MM))
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.075, top=0.95, wspace=0.27, hspace=0.45)
    # (a) temperature effectiveness of precooling over the operating envelope
    ax = axs[0, 0]; d = m[25.0]
    T_hot = d["Z"][:, :, 0]; T0 = d["Z0"][:, 0][None, :]
    eff = (T0 - T_hot) / (T0 - d["tp"][:, None])
    cl = ax.contour(d["r"], d["tp"], eff, levels=np.arange(0.15, 0.41, 0.05), colors=[PETROL], linewidths=0.8)
    c85 = ax.contour(d["r"], d["tp"], T_hot, levels=[85], colors=[INK], linewidths=1.6)
    place_labels(ax, [(cl, "%.2f")], obstacles=[c85])
    ax.set_xlabel("$r$ [MPa/min]"); ax.set_ylabel("$T_{pc}$ [°C]"); tag(ax, "a")
    hs = [Line2D([], [], color=PETROL, lw=0.8), Line2D([], [], color=INK, lw=1.6)]
    ax.legend(hs, ["$\\varepsilon_T$", "$T_{hot}$ = 85 °C"], loc="lower right", fontsize=7, ncol=2, bbox_to_anchor=(1.0, 1.0),
              borderaxespad=0.1)
    # (b) fronts of each strategy alone and integrated
    ax = axs[0, 1]
    sty = (("precooling", dict(color=PETROL, ls=(0, (5, 2))), "precooling only"),
           ("cascade", dict(color=OCHRE, ls=(0, (1.2, 1.4)), lw=1.4), "bank switching only"),
           ("ramp", dict(color=BRICK, ls=(0, (6, 1.5, 1.5, 1.5))), "ramp only"))
    for key, s_, lab in sty:
        F = b["subsets"][key]["front"]["F"]
        if key == "cascade":
            # all bank-switching fills end at the J2601 fill time: a vertical segment through the J2601 fill, shown enlarged in the inset
            o_ = np.argsort(F[:, 0]); Fc = F[o_]
            ax.plot(Fc[:, 0], Fc[:, 1], zorder=6, **s_)
        else:
            _front(ax, F, s_, lab)
        if len(F) == 1:
            ax.plot(F[:, 0], F[:, 1], "o", ms=3.5, color=s_["color"], zorder=6)
    _front(ax, b["robust"]["F"], dict(color=INK, ls="-", lw=1.3), "integrated")
    ax.annotate("J2601 table fill\n(enlarged at right)", (ref["t"], ref["e_station"]), xytext=(150, 2.475), fontsize=7, ha="left", va="bottom",
                arrowprops=dict(arrowstyle="-|>", lw=0.6, color=INK, shrinkA=2, shrinkB=7, mutation_scale=6))
    ax.set_xlabel("$t_f$ [s]"); ax.set_ylabel("$e_{st}$ [kWh/kg]"); ax.set_xlim(90, 420); ax.set_ylim(2.24, 2.58); tag(ax, "b")
    hs = [Line2D([], [], **sty[0][1]), Line2D([], [], marker="s", ms=2.6, mfc=OCHRE, mec=OCHRE, **sty[1][1]), Line2D([], [], **sty[2][1]),
          Line2D([], [], color=INK, ls="-", lw=1.3), Line2D([], [], ls="", marker="*", ms=8, mfc="none", mec=INK, mew=0.9)]
    ax.legend(hs, ["precooling only", "bank switching only", "ramp only", "integrated", "J2601 table fill"], loc="upper right", fontsize=7,
              handletextpad=0.8)
    ins = ax.inset_axes([0.64, 0.27, 0.26, 0.22])
    Fu = np.unique(np.round(Fc, 6), axis=0)
    ins.plot(Fu[:, 0], Fu[:, 1], "s", ms=2.4, mfc=OCHRE, mec=OCHRE, ls="")
    ins.plot(ref["t"], ref["e_station"], "*", ms=6, mfc="none", mec=INK, mew=0.8, ls="")
    ins.set_xlim(230.6, 230.9); ins.set_ylim(2.410, 2.465)
    ins.set_xticks([230.65, 230.85]); ins.set_yticks([2.42, 2.46]); ins.tick_params(labelsize=6, length=2, pad=1.5)
    for sp in ("top", "right"):
        ins.spines[sp].set_visible(True)
    # (c) maximum local and mixed-mean temperature of the shortest-time and least-electricity designs
    ax = axs[1, 0]
    keys = ["ref", "precooling", "cascade", "ramp", "all"]
    labels = ["J2601", "precool", "switch", "ramp", "all"]
    picks = [None] + [b["subsets"][k]["picks"] for k in ("precooling", "cascade", "ramp")] + [b["robust"]["picks"]]
    x = np.arange(len(keys)); w = 0.34
    for j, (which, hatch, lab) in enumerate((("fast", "", "shortest-time design"), ("lean10", "//////", "least-electricity design"))):
        hot = [p[which]["T_hot"] for p in picks[1:]]
        blk = [p[which]["T_bulk"] for p in picks[1:]]
        xx = x[1:] + (j - 0.5) * (w + 0.04)
        ax.bar(xx, hot, w, fc="white" if hatch else INK, ec=INK, lw=0.7, hatch=hatch, label=lab)
        ax.plot(xx, blk, "_", ms=9, mew=1.6, color=BRICK, ls="", label="mixed mean $T_{mix}$" if j == 0 else None)
    # the J2601 fill is one fill, so it gets one bar
    ax.bar([0], [ref["T_hot"]], w, fc="white", ec=INK, lw=0.7)
    ax.plot([0], [ref["T_bulk"]], "_", ms=9, mew=1.6, color=BRICK, ls="")
    ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_ylabel("$T_{hot}$ [°C]"); ax.set_ylim(0, 125)
    ax.axhline(85, color=INK, lw=LIMIT_LW, ls=(0, (6, 2)))
    ax.set_xlim(-0.6, len(keys) - 0.4)
    ax.text(-0.52, 86.2, "85 °C", ha="left", va="bottom", fontsize=7.5)
    ax.legend(loc="upper left", fontsize=7, ncol=2, bbox_to_anchor=(0.0, 1.02), columnspacing=1.0, handlelength=1.6)
    tag(ax, "c")
    # (d) reductions relative to the J2601 fill (robust designs)
    ax = axs[1, 1]
    cases = [("precool", b["subsets"]["precooling"]["picks"], ref), ("switch", b["subsets"]["cascade"]["picks"], ref),
             ("ramp", b["subsets"]["ramp"]["picks"], ref), ("all\n25 °C", b["robust"]["picks"], ref),
             ("all\n0 °C", o[0.0]["robust"]["picks"], o[0.0]["ref"]), ("all\n40 °C", o[40.0]["robust"]["picks"], o[40.0]["ref"])]
    x = np.arange(len(cases)); w = 0.36
    dt = [100 * (1 - p["fast"]["t"] / r["t"]) for _, p, r in cases]
    de = [100 * (1 - p["lean10"]["e_station"] / r["e_station"]) for _, p, r in cases]
    for j, (vals, hatch, lab) in enumerate(((dt, "", "fill time, shortest-time design"), (de, "//////", "electricity, least-electricity design"))):
        xx = x + (j - 0.5) * (w + 0.04)
        ax.bar(xx, vals, w, fc="white" if hatch else INK, ec=INK, lw=0.7, hatch=hatch, label=lab)
        for xi, v_ in zip(xx, vals):
            txt = "0" if abs(v_) < 0.05 else (("%.0f" % v_) if abs(v_) >= 9.5 else ("%.1f" % v_))
            ax.text(xi, v_ + (1.2 if v_ >= 0 else -1.2), txt, ha="center",
                    va="bottom" if v_ >= 0 else "top", fontsize=6.5)
    ax.axhline(0, color=INK, lw=0.6)
    ax.set_xticks(x); ax.set_xticklabels([c[0] for c in cases]); ax.set_ylabel("reduction from J2601 fill [%]")
    ax.set_ylim(min(0, min(dt + de)) - 4, max(dt + de) * 1.28)
    ax.legend(loc="upper left", fontsize=7, bbox_to_anchor=(0.0, 1.03)); tag(ax, "d")
    out(fig, "fig10_effectiveness")


def fig_sobol():
    s = load("sensitivity")
    names = [i[0] for i in s["inputs"]]
    pretty = {"f_h": "gas-side coefficient $f_h$", "k_liner": "liner conductivity", "cp_liner": "liner specific heat", "k_cfrp": "composite conductivity",
              "T0": "initial tank temperature", "P0": "initial tank pressure", "dT_in": "precooler set point error", "eta_s": "compressor efficiency",
              "dZ": "compressibility $Z$", "dcv": "caloric properties", "beta": "mixing efficiency $\\beta$", "Ri_c": "critical Richardson $Ri_c$", "phi": "zone volume fraction $\\phi$"}
    fig, axs = plt.subplots(1, 2, figsize=(TWO, 72 * MM), sharey=False)
    fig.subplots_adjust(left=0.19, right=0.985, bottom=0.14, top=0.92, wspace=0.95)
    for ax, key, tg, xl in zip(axs, ("T_hot", "T_hot_minus_bulk"), "ab", ("Sobol index for $T_{hot}$", "Sobol index for $T_{hot}-T_{mix}$")):
        j = s["outputs"].index(key)
        ST = np.clip(s["ST"][:, j], 0, None); S1 = np.clip(s["S"][:, j], 0, None)
        o = np.argsort(ST)
        y = np.arange(len(names))
        ax.barh(y + 0.19, ST[o], 0.34, fc="white", ec=INK, lw=0.7)
        ax.barh(y - 0.19, S1[o], 0.34, fc=PETROL, ec=PETROL, lw=0.7)
        ax.set_yticks(y); ax.set_yticklabels([pretty[names[i]] for i in o])
        ax.set_xlim(0, 1); ax.set_xlabel(xl); ax.set_ylim(-0.7, len(names) - 0.3); tag(ax, tg)
        ax.tick_params(axis="y", length=0)
    hs = [Rectangle((0, 0), 1, 1, fc="white", ec=INK, lw=0.7), Rectangle((0, 0), 1, 1, fc=PETROL, ec=PETROL, lw=0.7)]
    axs[0].legend(hs, ["total index $S_T$", "first-order index $S_1$"], loc="lower right", fontsize=7.5)
    out(fig, "fig11_sobol")


def fig_energy():
    e = load("energy"); r = load("reference")
    fig, axs = plt.subplots(1, 2, figsize=(TWO, 76 * MM))
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.35, top=0.93, wspace=0.28)
    ax = axs[0]
    a2 = r["stop70_2stage"]; a = e["ref"]
    cols = [("simplified\naccounting", r["class"]["e_comp"], 0.0, r["class"]["e_chill"], 0.0),
            ("2 stages,\nrefill path", a2["e_comp_gas"], a2["e_comp"] - a2["e_comp_gas"], a2["e_ref_shaft"], a2["e_ref"] - a2["e_ref_shaft"]),
            ("5 stages,\nrefill path", a["e_comp_gas"], a["e_comp"] - a["e_comp_gas"], a["e_ref_shaft"], a["e_ref"] - a["e_ref_shaft"])]
    x = np.arange(len(cols)); bot = np.zeros(len(cols))
    parts = (("compressor, gas-side work", "white", ""), ("compressor, motor losses", "white", "//////"),
             ("refrigeration, shaft work", INK, ""), ("refrigeration, motor losses", "white", "xxxx"))
    for k, (lab, fc, hatch) in enumerate(parts):
        vals = np.array([c[k + 1] for c in cols])
        ax.bar(x, vals, 0.52, bottom=bot, fc=fc, ec=INK, lw=0.7, hatch=hatch, label=lab); bot += vals
    for xi, b_ in zip(x, bot):
        ax.text(xi, b_ + 0.05, "%.2f" % b_, ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x); ax.set_xticklabels([c[0] for c in cols]); ax.set_ylabel("$e$ [kWh/kg]"); ax.set_ylim(0, 3.0); tag(ax, "a")
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.27), ncol=2, fontsize=7, columnspacing=1.0)
    ax = axs[1]; u = e["util"]
    op_ = u[:, 3] + u[:, 4] + u[:, 5]
    ax.plot(u[:, 1], u[:, 2] + op_, "-", color=INK, lw=1.4, label="total, $n$ = 0.7")
    ax.plot(u[:, 1], u[:, 9] + op_, color=INK, lw=0.7, ls=(0, (4, 2)), label="total, $n$ = 0.6 and 0.8")
    ax.plot(u[:, 1], u[:, 8] + op_, color=INK, lw=0.7, ls=(0, (4, 2)))
    ax.plot(u[:, 1], u[:, 2], color=PETROL, marker="o", ms=3.2, mfc="white", label="capital and fixed O&M")
    ax.plot(u[:, 1], u[:, 3], color=BRICK, ls=(0, (5, 2)), marker="s", ms=3.2, mfc="white", label="energy charge")
    ax.plot(u[:, 1], u[:, 4], color=OCHRE, ls=(0, (6, 1.5, 1.5, 1.5)), marker="^", ms=3.2, mfc="white", label="demand charge")
    ax.plot(u[:, 1], u[:, 5], color=INK, ls=(0, (1.2, 1.4)), marker="D", ms=3.0, mfc="white", label="precooler standby")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("station throughput [kg/day]"); ax.set_ylabel("$c$ [\\$/kg]")
    ax.set_xticks([30, 100, 300, 1000]); ax.set_xticklabels(["30", "100", "300", "1000"])
    ax.set_yticks([0.01, 0.1, 1.0]); ax.set_yticklabels(["0.01", "0.1", "1"])
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.27), ncol=2, fontsize=7, columnspacing=1.0); tag(ax, "b")
    out(fig, "fig12_energy_cost")


def fig_graphical():
    """Graphical abstract: the two-zone tank, the robust and nominal fronts and the J2601 point."""
    o = load("optimise"); b = o[25.0]; ref = b["ref"]
    fig = plt.figure(figsize=(TWO, 70 * MM))
    ax0 = fig.add_axes([0.0, 0.0, 0.42, 1.0]); ax0.set_xlim(0, 74.76); ax0.set_ylim(0, 70); ax0.axis("off")
    ym = tank_section(ax0, 11, 20, 56, 26, liner=0.8, comp=2.2)
    ax0.text(42, ym + 6.5, "upper zone, $T_u$", ha="center", va="center", fontsize=8, zorder=7)
    ax0.text(42, ym - 6.5, "lower zone, $T_l$", ha="center", va="center", fontsize=8, zorder=7)
    _arrow(ax0, (0.5, ym), (11 - 3.0 - 1.6, ym), lw=H2_LW, head=2.6)
    ax0.text(39, 58, "two-zone real-gas tank model", ha="center", fontsize=8.5, fontweight="bold")
    ax0.text(39, 7, "85 °C limit applied to max($T_u$, $T_l$) with the\nweakest mixing the JRC data cannot exclude", ha="center", fontsize=7.5, linespacing=1.2)
    ax = fig.add_axes([0.52, 0.2, 0.46, 0.68])
    _front(ax, b["nominal"]["F"], dict(color=INK, ls="-"), "calibrated closure")
    _front(ax, b["robust"]["F"], dict(color=PETROL, ls=(0, (5, 2)), lw=1.3), "robust")
    ax.plot(ref["t"], ref["e_station"], "*", ms=10, mfc="white", mec=INK, ls="", label="SAE J2601 table fill")
    ax.set_xlim(90, 420); ax.set_xlabel("$t_f$ [s]"); ax.set_ylabel("$e_{st}$ [kWh/kg]")
    ax.legend(loc="upper right", fontsize=7)
    ax.set_title("optimised fills, 25 °C ambient", fontsize=8.5, loc="left")
    out(fig, "graphical_abstract")


if __name__ == "__main__":
    which = sys.argv[1:] or ["process", "twozone", "validation", "reference", "maps", "mixing", "robust", "pareto",
                             "effectiveness", "sobol", "energy", "region", "graphical"]
    for w in which:
        globals()["fig_" + w]()
