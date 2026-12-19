"""Render the animated GIFs used in the README:  python scripts/make_gifs.py"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "notebooks"))
import matplotlib  # noqa: E402
matplotlib.use("Agg")
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402
from sklearn.datasets import make_moons  # noqa: E402
from viz import *  # noqa: E402,F403

style()
OUT = ROOT / "assets"
OUT.mkdir(exist_ok=True)


def gradient_descent():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1, 60); y = 2.0 * x + 1 + rng.normal(0, 0.5, 60)
    wg, bg = np.linspace(-1, 4, 150), np.linspace(-2, 4, 150)
    W, B = np.meshgrid(wg, bg)
    L = ((W[..., None] * x + B[..., None] - y) ** 2).mean(-1)
    w, b, path = -0.5, 3.5, []
    for _ in range(40):
        path.append((w, b)); e = w * x + b - y
        w, b = w - 0.08 * 2 * np.mean(e * x), b - 0.08 * 2 * np.mean(e)
    path = np.array(path)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.6))
    loss_contour(a1, wg, bg, L, levels=25)
    line, = a1.plot([], [], "-o", color="white", markersize=3, linewidth=1)
    a1.set_xlabel("w"); a1.set_ylabel("b"); a1.set_title("walking downhill on the loss map")
    a2.scatter(x, y, color=BLUE, s=16, edgecolor="white", linewidth=0.5)
    fit, = a2.plot([], [], color=ORANGE)
    a2.set_title("the line it gives"); xs = np.array([-2.5, 2.5])
    fig.tight_layout()

    def frame(i):
        line.set_data(path[:i + 1, 0], path[:i + 1, 1])
        fit.set_data(xs, path[i, 0] * xs + path[i, 1])
        return line, fit
    FuncAnimation(fig, frame, len(path), blit=True).save(OUT / "gradient_descent.gif", PillowWriter(fps=8), dpi=80)
    plt.close(fig)


def kmeans():
    rng = np.random.default_rng(1)
    X = np.vstack([rng.normal(c, 0.7, (70, 2)) for c in [[-2, -1], [2, -1.5], [0, 2.2]]])
    C = np.array([[-3.0, 3.0], [-2.6, 2.6], [-2.2, 3.2]])
    frames = []
    for _ in range(8):
        lab = ((X[:, None] - C[None]) ** 2).sum(-1).argmin(1)
        frames.append((C.copy(), lab))
        C = np.array([X[lab == j].mean(0) if np.any(lab == j) else C[j] for j in range(3)])
    fig, ax = plt.subplots(figsize=(4.6, 3.8))

    def frame(i):
        ax.clear(); Cs, ls = frames[i]
        scatter_classes(ax, X, ls, s=16)
        ax.scatter(Cs[:, 0], Cs[:, 1], marker="X", s=200, color=INK, edgecolor="white", linewidth=2, zorder=5)
        ax.set_title(f"k-means, iteration {i}"); clean(ax)
    FuncAnimation(fig, frame, len(frames)).save(OUT / "kmeans.gif", PillowWriter(fps=2), dpi=80)
    plt.close(fig)


def neural_net():
    X, y = make_moons(300, noise=0.2, random_state=0)
    r = np.random.default_rng(0)
    W1, b1 = r.normal(0, 1, (2, 16)), np.zeros(16)
    W2, b2 = r.normal(0, 0.25, (16, 1)), np.zeros(1)
    snaps = []
    for t in range(1501):
        Z = X @ W1 + b1; H = np.maximum(0, Z); p = 1 / (1 + np.exp(-(H @ W2 + b2)))
        d2 = p - y[:, None]; d1 = (d2 @ W2.T) * (Z > 0)
        W2 -= 0.5 * H.T @ d2 / 300; b2 -= 0.5 * d2.mean(0)
        W1 -= 0.5 * X.T @ d1 / 300; b1 -= 0.5 * d1.mean(0)
        if t in (0, 10, 25, 50, 80, 120, 180, 260, 400, 600, 900, 1500):
            snaps.append((t, W1.copy(), b1.copy(), W2.copy(), b2.copy()))
    fig, ax = plt.subplots(figsize=(4.8, 3.8))

    def frame(i):
        ax.clear(); t, w1, c1, w2, c2 = snaps[i]
        pred = lambda P: ((np.maximum(0, P @ w1 + c1) @ w2 + c2)[:, 0] > 0).astype(int)
        plot_boundary(ax, pred, X, y, title=f"a NumPy neural net, epoch {t}", res=150)
    FuncAnimation(fig, frame, len(snaps)).save(OUT / "neural_net.gif", PillowWriter(fps=2), dpi=80)
    plt.close(fig)


if __name__ == "__main__":
    gradient_descent(); kmeans(); neural_net()
    print("GIFs written to", OUT)
