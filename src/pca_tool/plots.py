"""
plots.py
--------
Matplotlib figure builders for the PCA pipeline.

Each function returns a Figure so the same code works both for saving PNGs
(headless / CLI) and for embedding in the Tkinter GUI canvas.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from matplotlib.figure import Figure

from .core import PCAResult


def _label_groups(labels: np.ndarray):
    """Yield (group_value, boolean_mask) for coloring scatter points."""
    uniques = list(dict.fromkeys(labels.tolist()))
    for u in uniques:
        yield u, (labels == u)


def pc_top_features(result: PCAResult, k: int, n: int = 3) -> list[str]:
    """
    Names of the `n` variables that most strongly define principal component k
    (largest absolute loadings), ordered most- to least-influential.
    """
    feats = getattr(result, "selected_features", None)
    load = getattr(result, "loadings", None)
    if feats is None or load is None or k >= load.shape[0]:
        return []
    order = np.argsort(np.abs(load[k]))[::-1][:n]
    return [str(feats[i]) for i in order]


def pc_label(result: PCAResult, k: int, n_top: int = 3, with_pct: bool = True) -> str:
    """
    Human-readable axis label for principal component k, e.g.
    'PC1 (67.9%)\nAssault, Area, Perimeter'. Falls back to just 'PCk' when no
    loadings are available.
    """
    base = f"PC{k + 1}"
    evr = result.explained_variance_ratio
    if with_pct and k < len(evr):
        base += f" ({evr[k] * 100:.1f}%)"
    names = pc_top_features(result, k, n_top)
    return f"{base}\n{', '.join(names)}" if names else base


def scree_figure(result: PCAResult) -> Figure:
    """Bar chart of explained variance ratio per component + cumulative line."""
    fig = Figure(figsize=(6.5, 4.2), dpi=100)
    ax = fig.add_subplot(111)

    ratios = result.explained_variance_ratio
    comps = np.arange(1, len(ratios) + 1)

    ax.bar(comps, ratios * 100, color="#4C72B0", alpha=0.85, label="Per component")
    ax.set_xlabel("Principal component")
    ax.set_ylabel("Variance explained (%)")
    ax.set_xticks(comps)
    # When there are only a few components, name each one by its dominant
    # variable so the scree plot reads without cross-referencing the loadings.
    if result.components_kept <= 8:
        labels = []
        for i in comps:
            top = pc_top_features(result, i - 1, 1)
            labels.append(f"PC{i}\n{top[0]}" if top else f"PC{i}")
        ax.set_xticklabels(labels, fontsize=7)

    ax2 = ax.twinx()
    ax2.plot(
        comps,
        result.cumulative_variance_ratio * 100,
        color="#DD8452",
        marker="o",
        label="Cumulative",
    )
    ax2.set_ylabel("Cumulative (%)")
    ax2.set_ylim(0, 105)

    ax.set_title("Scree plot — explained variance")
    fig.tight_layout()
    return fig


def score_scatter_2d(
    result: PCAResult,
    pc_x: int = 0,
    pc_y: int = 1,
) -> Figure:
    """2D scatter of samples on two principal components, colored by label."""
    fig = Figure(figsize=(6.5, 5.0), dpi=100)
    ax = fig.add_subplot(111)

    if result.components_kept <= max(pc_x, pc_y):
        raise ValueError("Not enough components for the requested axes.")

    x = result.scores[:, pc_x]
    y = result.scores[:, pc_y]

    groups: dict[str, list] = {}
    if result.sample_labels is not None:
        for value, mask in _label_groups(result.sample_labels):
            coll = ax.scatter(x[mask], y[mask], s=28, alpha=0.8, label=str(value))
            groups[str(value)] = [coll]
        ax.legend(title=result.label_name, fontsize=8, loc="best")
    else:
        coll = ax.scatter(x, y, s=28, alpha=0.8, color="#4C72B0", label="samples")
        groups["samples"] = [coll]
        ax.legend(fontsize=8, loc="best")
    # Stash group artists so the legend can be made clickable once the figure
    # is attached to an interactive canvas (see enable_legend_toggle).
    ax._pick_groups = groups

    ax.set_xlabel(pc_label(result, pc_x), fontsize=8)
    ax.set_ylabel(pc_label(result, pc_y), fontsize=8)
    ax.axhline(0, color="grey", lw=0.6, ls="--")
    ax.axvline(0, color="grey", lw=0.6, ls="--")
    ax.set_title("PCA score scatter (2D)")
    fig.tight_layout()
    return fig


def score_scatter_3d(
    result: PCAResult,
    pc_x: int = 0,
    pc_y: int = 1,
    pc_z: int = 2,
) -> Figure:
    """3D scatter of samples on three principal components, colored by label."""
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (registers 3d projection)

    if result.components_kept < 3:
        raise ValueError("Need at least 3 components for a 3D scatter.")

    fig = Figure(figsize=(6.5, 5.5), dpi=100)
    ax = fig.add_subplot(111, projection="3d")

    x = result.scores[:, pc_x]
    y = result.scores[:, pc_y]
    z = result.scores[:, pc_z]

    groups: dict[str, list] = {}
    if result.sample_labels is not None:
        for value, mask in _label_groups(result.sample_labels):
            coll = ax.scatter(x[mask], y[mask], z[mask], s=24, alpha=0.8, label=str(value))
            groups[str(value)] = [coll]
        ax.legend(title=result.label_name, fontsize=8, loc="best")
    else:
        coll = ax.scatter(x, y, z, s=24, alpha=0.8, color="#4C72B0", label="samples")
        groups["samples"] = [coll]
        ax.legend(fontsize=8, loc="best")
    ax._pick_groups = groups

    ax.set_xlabel(pc_label(result, pc_x, n_top=2), fontsize=7)
    ax.set_ylabel(pc_label(result, pc_y, n_top=2), fontsize=7)
    ax.set_zlabel(pc_label(result, pc_z, n_top=2), fontsize=7)
    ax.set_title("PCA score scatter (3D)")
    fig.tight_layout()
    return fig


_GHOST_ALPHA = 0.07  # alpha a hidden (ghosted) point fades to


def enable_point_toggle(fig):
    """
    Make score-scatter points interactively toggleable.

    In the 2D scatter, click an individual point to "ghost" it (fade it to a
    faint marker); click the same point again to restore it. Ghosted points
    stay drawn, so they remain clickable and hiding is fully reversible
    per point.

    In the 3D scatter, matplotlib re-sorts points by depth on every redraw,
    which makes reliable per-point picking impossible; there, clicking a
    legend entry toggles that whole group instead.

    Call this AFTER the figure has been attached to an interactive canvas
    (e.g. embedded via FigureCanvasTkAgg). It is a no-op for figures without
    score-scatter groups (such as the scree plot) and returns the matplotlib
    connection id, or None if nothing was wired.
    """
    if getattr(fig, "canvas", None) is None:
        return None

    point_states: dict = {}   # id(collection) -> {coll, base, hidden}
    legend_groups: dict = {}  # id(legend handle/text) -> [collections]

    for ax in fig.axes:
        groups = getattr(ax, "_pick_groups", None)
        if not groups:
            continue

        if getattr(ax, "name", "") == "3d":
            # Depth re-sorting breaks per-point picking in 3D: fall back to
            # clickable legend entries that toggle a whole group.
            legend = ax.get_legend()
            if legend is None:
                continue
            handles = getattr(legend, "legend_handles", None)
            if handles is None:  # older matplotlib
                handles = getattr(legend, "legendHandles", [])
            for handle, text in zip(handles, legend.get_texts()):
                artists = groups.get(text.get_text())
                if not artists:
                    continue
                handle.set_picker(True)
                text.set_picker(True)
                legend_groups[id(handle)] = artists
                legend_groups[id(text)] = artists
        else:
            # 2D: per-point ghosting.
            for artists in groups.values():
                for coll in artists:
                    n = len(coll.get_offsets())
                    if n == 0:
                        continue
                    base = np.array(coll.get_facecolors(), dtype=float)
                    if base.shape[0] == 1:
                        base = np.repeat(base, n, axis=0)
                    elif base.shape[0] != n:
                        base = np.resize(base, (n, 4))
                    # Clear the scalar alpha (set by scatter's alpha=0.8) so the
                    # per-point alpha we write below is respected rather than
                    # overridden uniformly.
                    coll.set_alpha(None)
                    coll.set_facecolors(base.copy())  # pin explicit per-point colors
                    coll.set_picker(True)
                    try:
                        coll.set_pickradius(6)
                    except Exception:
                        pass
                    point_states[id(coll)] = {
                        "coll": coll,
                        "base": base,
                        "hidden": np.zeros(n, dtype=bool),
                    }

    if not point_states and not legend_groups:
        return None

    def on_pick(event):
        art = event.artist

        st = point_states.get(id(art))
        if st is not None:  # 2D individual-point toggle
            ind = getattr(event, "ind", None)
            if ind is None:
                return
            for i in np.atleast_1d(ind):
                st["hidden"][i] = not st["hidden"][i]
            rgba = st["base"].copy()
            rgba[st["hidden"], 3] = _GHOST_ALPHA
            st["coll"].set_facecolors(rgba)
            st["coll"].set_edgecolors(rgba)
            fig.canvas.draw_idle()
            return

        artists = legend_groups.get(id(art))  # 3D group toggle
        if artists:
            visible = not artists[0].get_visible()
            for a in artists:
                a.set_visible(visible)
            art.set_alpha(1.0 if visible else 0.25)
            fig.canvas.draw_idle()

    return fig.canvas.mpl_connect("pick_event", on_pick)


def save_all(result: PCAResult, out_dir: str, prefix: str = "pca") -> list[str]:
    """Save scree + 2D (and 3D if possible) figures as PNGs. Returns paths."""
    import os

    os.makedirs(out_dir, exist_ok=True)
    paths = []

    fig = scree_figure(result)
    p = os.path.join(out_dir, f"{prefix}_scree.png")
    fig.savefig(p)
    paths.append(p)

    fig = score_scatter_2d(result)
    p = os.path.join(out_dir, f"{prefix}_scatter2d.png")
    fig.savefig(p)
    paths.append(p)

    if result.components_kept >= 3:
        fig = score_scatter_3d(result)
        p = os.path.join(out_dir, f"{prefix}_scatter3d.png")
        fig.savefig(p)
        paths.append(p)

    return paths
