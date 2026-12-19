"""Shared plotting helpers so every notebook looks the same. Import with `from viz import *`."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, ListedColormap

# Colour-blind-safe palette (blue / orange / aqua validated as a set), plus text and grid inks.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
RED, VIOLET = "#ec4647", "#6a4ce2"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
CLASS_COLORS = [BLUE, ORANGE, AQUA]
SEQ = LinearSegmentedColormap.from_list("seq", ["#f2f7fd", "#9cc4f0", BLUE, "#0b3d78"])   # light -> dark, one hue
REGIONS = ListedColormap(["#d6e6f9", "#fde0d1", "#ccf1e9"])                              # pale class areas

__all__ = ["np", "plt", "BLUE", "ORANGE", "AQUA", "RED", "VIOLET", "INK", "MUTED", "GRID", "CLASS_COLORS",
           "SEQ", "style", "scatter_classes", "plot_boundary", "loss_contour", "clean"]


def style():
    plt.rcParams.update({
        "figure.figsize": (7, 4.2), "figure.dpi": 110, "font.size": 10,
        "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "axes.titlecolor": INK, "axes.titlesize": 11,
        "axes.titlelocation": "left", "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False, "xtick.color": MUTED, "ytick.color": MUTED,
        "legend.frameon": False, "lines.linewidth": 2, "axes.prop_cycle": plt.cycler(color=[BLUE, ORANGE, AQUA]),
    })


def clean(ax):
    """Remove ticks for pictures where the numbers don't matter."""
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    return ax


def scatter_classes(ax, X, y, labels=None, s=28):
    for k in np.unique(y):
        name = labels[k] if labels else f"class {k}"
        ax.scatter(X[y == k, 0], X[y == k, 1], s=s, color=CLASS_COLORS[int(k) % 3], edgecolor="white",
                   linewidth=1, label=name, zorder=3)
    return ax


def plot_boundary(ax, predict, X, y, title=None, res=250, labels=None, legend=False):
    """Colour each region of the plane by the class `predict` gives it, then draw the data on top."""
    pad = 0.5
    xs = np.linspace(X[:, 0].min() - pad, X[:, 0].max() + pad, res)
    ys = np.linspace(X[:, 1].min() - pad, X[:, 1].max() + pad, res)
    gx, gy = np.meshgrid(xs, ys)
    z = np.asarray(predict(np.c_[gx.ravel(), gy.ravel()])).reshape(gx.shape)
    ax.contourf(gx, gy, z, levels=np.arange(-0.5, 3), cmap=REGIONS, alpha=0.9)
    ax.contour(gx, gy, z, levels=[0.5, 1.5], colors=MUTED, linewidths=1)
    scatter_classes(ax, X, y, labels)
    if title:
        ax.set_title(title)
    if legend:
        ax.legend(loc="upper right")
    clean(ax)
    return ax


def loss_contour(ax, w_grid, b_grid, loss, levels=30, best=None):
    """Contour map of a loss over two parameters: think of it as a topographic map of a valley."""
    W, B = np.meshgrid(w_grid, b_grid)
    cs = ax.contourf(W, B, loss, levels=levels, cmap=SEQ.reversed())
    ax.contour(W, B, loss, levels=levels, colors="white", linewidths=0.4, alpha=0.6)
    if best is not None:
        ax.plot(*best, marker="*", markersize=16, color=ORANGE, markeredgecolor="white", zorder=5)
    ax.grid(False)
    return cs
