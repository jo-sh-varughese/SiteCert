"""Publication figures (matplotlib, light surface, colour-blind-validated categorical order)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from sitecert.calibration.metrics import reliability_table  # noqa: E402

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
INK, INK_2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
SEQ_BLUE = ["#fcfcfb", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
EPS_SYM, DELTA_SYM, MINUS = "ε", "δ", "−"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": INK_2, "axes.labelcolor": INK, "xtick.color": INK_2, "ytick.color": INK_2,
    "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 9,
    "axes.titlesize": 10, "axes.titleweight": "bold", "legend.frameon": False,
    "lines.linewidth": 1.5, "savefig.dpi": 200, "savefig.bbox": "tight",
})


def _save(fig, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def reliability_diagram(curves: dict[str, np.ndarray], y: np.ndarray, title: str,
                        path: str | Path, n_bins: int = 10) -> Path:
    """Top-label reliability curves for several probability sets on the same labels."""
    fig, ax = plt.subplots(figsize=(3.6, 3.4))
    ax.plot([0, 1], [0, 1], color=INK_2, lw=0.8, ls=(0, (3, 3)), label="perfect calibration")
    for i, (name, probs) in enumerate(curves.items()):
        t = reliability_table(probs.max(1), probs.argmax(1) == y, n_bins)
        m = t["count"] > 0
        ax.plot(t["conf"][m], t["acc"][m], marker="o", ms=4, color=SERIES[i], label=name)
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="mean confidence", ylabel="empirical accuracy",
           title=title)
    ax.legend(loc="upper left", fontsize=8)
    return _save(fig, path)


def learning_curves(curves: dict[str, dict], eps: float, path: str | Path) -> Path:
    """(1 - delta) quantile of excess ECE against labeled target n, with N* markers.

    ``curves[site] = {"grid": [...], "q": [...], "n_star": float}``.
    """
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    for i, (site, c) in enumerate(curves.items()):
        col = SERIES[i % len(SERIES)]
        ax.plot(c["grid"], c["q"], marker="o", ms=3.5, color=col, label=site)
        if np.isfinite(c["n_star"]):
            ax.axvline(c["n_star"], color=col, lw=0.8, ls=(0, (1, 2)))
    ax.axhline(eps, color=INK, lw=0.9, ls=(0, (4, 2)))
    ax.text(ax.get_xlim()[1], eps, f"  {EPS_SYM} = {eps}", va="center", ha="left",
            color=INK_2, fontsize=8, clip_on=False)
    ax.set(xscale="log", xlabel="labeled target cases n (log scale)",
           ylabel=f"excess ECE, (1 {MINUS} {DELTA_SYM}) quantile",
           title="Site recalibration sample complexity (dotted: empirical N*)")
    ax.legend(fontsize=8, ncol=2)
    return _save(fig, path)


def drift_heatmap(rows: list[dict], path: str | Path) -> Path:
    """-log10 p-values of the drift tests per target site (darker = stronger evidence)."""
    tests = [("c2st_p", "C2ST"), ("mmd_p", "MMD"), ("bbsd_p", "BBSD"),
             ("residual_mmd_p", "MMD after\nprior reweighting")]
    M = np.array([[-np.log10(max(r[k], 1e-16)) for k, _ in tests] for r in rows])
    vmax = 6.0   # saturate: beyond p = 1e-6 the colour carries no extra decision value
    cmap = LinearSegmentedColormap.from_list("seq_blue", SEQ_BLUE)
    fig, ax = plt.subplots(figsize=(5.0, 0.5 * len(rows) + 1.2))
    im = ax.imshow(np.minimum(M, vmax), cmap=cmap, vmin=0, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(tests)), [t for _, t in tests], fontsize=8)
    ax.set_yticks(range(len(rows)), [f"{r['site']}\n({r['verdict']})" for r in rows], fontsize=8)
    ax.grid(False)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            label = "≥16" if M[i, j] >= 15.99 else f"{M[i, j]:.1f}"
            ax.text(j, i, label, ha="center", va="center", fontsize=7.5,
                    color="#ffffff" if min(M[i, j], vmax) > 0.55 * vmax else INK)
    fig.colorbar(im, ax=ax, label=f"{MINUS}log10 p (saturated at 6)", shrink=0.8)
    ax.set_title("Unlabeled drift audit (permutation tests floor at p = 1/301)", fontsize=9)
    return _save(fig, path)


def coverage_bars(table: dict[str, dict[str, float]], alpha: float, path: str | Path) -> Path:
    """Grouped bars of empirical coverage per site (groups) and conformal method (bars)."""
    sites = list(table)
    methods = list(next(iter(table.values())))
    x = np.arange(len(sites))
    w = 0.8 / len(methods)
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    for j, m in enumerate(methods):
        vals = [table[s][m] for s in sites]
        ax.bar(x + (j - (len(methods) - 1) / 2) * w, vals, width=w * 0.92, color=SERIES[j],
               label=m, edgecolor=SURFACE, linewidth=1.0)
    ax.axhline(1 - alpha, color=INK, lw=0.9, ls=(0, (4, 2)))
    ax.set_xticks(x, sites, fontsize=8)
    lo = min(min(v.values()) for v in table.values())
    ax.set(ylim=(max(0.0, lo - 0.05), 1.0), ylabel="empirical coverage")
    ax.set_title(f"Conformal coverage at target sites (nominal {1 - alpha:.2f})", pad=28)
    ax.legend(fontsize=7.5, ncol=len(methods), loc="lower center", bbox_to_anchor=(0.5, 1.0))
    return _save(fig, path)
