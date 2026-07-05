"""
pca_core.py
-----------
Core PCA pipeline: load CSV -> isolate high-variability variables ->
standardize -> PCA -> (optional) HDF5 caching of results.

No GUI dependencies here so this module can be reused from a script,
notebook, or the Tkinter front-end.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np
import pandas as pd

# h5py is optional. If it isn't installed, HDF5 caching is silently skipped.
try:
    import h5py
    HDF5_AVAILABLE = True
except ImportError:  # pragma: no cover
    h5py = None
    HDF5_AVAILABLE = False


@dataclass
class PCAResult:
    """Everything produced by a PCA run, ready for plotting or export."""

    scores: np.ndarray              # samples x n_components (projected data)
    loadings: np.ndarray            # n_components x n_selected_features
    explained_variance_ratio: np.ndarray
    explained_variance: np.ndarray
    components_kept: int
    selected_features: list[str]    # original variable names used in the PCA
    feature_variances: pd.Series    # variance of every numeric column (sorted desc)
    sample_labels: Optional[np.ndarray] = None   # values from the label column, if any
    label_name: Optional[str] = None
    mean: np.ndarray = field(default=None, repr=False)
    scale: np.ndarray = field(default=None, repr=False)

    @property
    def cumulative_variance_ratio(self) -> np.ndarray:
        return np.cumsum(self.explained_variance_ratio)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_csv(path: str) -> pd.DataFrame:
    """Load a CSV into a DataFrame with a couple of friendly fallbacks."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"CSV not found: {path}")
    try:
        df = pd.read_csv(path)
    except UnicodeDecodeError:
        df = pd.read_csv(path, encoding="latin-1")
    if df.shape[1] < 2:
        # Maybe it's semicolon-separated.
        df = pd.read_csv(path, sep=";")
    if df.empty:
        raise ValueError("CSV loaded but contains no rows.")
    return df


def numeric_columns(df: pd.DataFrame) -> list[str]:
    """Return names of columns that are numeric (candidate PCA features)."""
    return df.select_dtypes(include=[np.number]).columns.tolist()


# ---------------------------------------------------------------------------
# Variance ranking / feature isolation
# ---------------------------------------------------------------------------

def rank_by_variance(
    df: pd.DataFrame,
    features: Optional[Sequence[str]] = None,
    method: str = "variance",
) -> pd.Series:
    """
    Rank numeric variables by variability (descending).

    method="variance"  -> raw sample variance. The natural reading of
                          "highest variability"; the default.
    method="cv"        -> coefficient of variation (std / |mean|), fairer
                          when columns share a meaningful zero but differ in
                          scale. Guarded so near-zero-mean columns don't blow
                          up and dominate the ranking spuriously.
    """
    feats = list(features) if features else numeric_columns(df)
    sub = df[feats].apply(pd.to_numeric, errors="coerce")
    std = sub.std(ddof=1)

    if method == "cv":
        means = sub.mean().abs()
        # Only use CV where the mean is large enough to be meaningful;
        # otherwise fall back to std so tiny-mean columns aren't inflated.
        safe = means > (std * 0.01 + 1e-9)
        var_measure = std.where(~safe, std / means.where(safe, 1.0))
    else:  # "variance"
        var_measure = sub.var(ddof=1)

    return var_measure.sort_values(ascending=False)


def select_high_variability(
    df: pd.DataFrame,
    top_k: Optional[int] = None,
    variance_threshold: Optional[float] = None,
    features: Optional[Sequence[str]] = None,
    rank_method: str = "variance",
) -> tuple[list[str], pd.Series]:
    """
    Isolate the most variable features.

    Provide top_k to keep the K most variable columns, OR variance_threshold
    to keep every column whose variability measure is >= threshold. If neither
    is given, all numeric columns are kept.

    Returns (selected_feature_names, full_ranking_series).
    """
    ranking = rank_by_variance(df, features=features, method=rank_method)

    # Drop columns with non-finite variability (e.g. all-NaN columns such as the
    # trailing "Unnamed: 32" column shipped with the Kaggle Breast Cancer
    # Wisconsin CSV). Such a column carries no information and, if kept, would
    # cause every row to be dropped during cleaning in run_pca, producing a
    # misleading "fewer than 2 complete rows" failure. Zero-variance constant
    # columns are deliberately kept (handled safely by standardization).
    finite_ranking = ranking[np.isfinite(ranking)]

    if top_k is not None:
        selected = finite_ranking.head(int(top_k)).index.tolist()
    elif variance_threshold is not None:
        selected = finite_ranking[finite_ranking >= variance_threshold].index.tolist()
    else:
        selected = finite_ranking.index.tolist()

    if len(selected) < 2:
        raise ValueError(
            "Need at least 2 variable features for PCA; "
            f"selection produced {len(selected)}. Loosen the threshold or top_k."
        )
    # Return the full ranking (including any dropped all-NaN columns) so the
    # variance table still reflects every numeric column the user supplied.
    return selected, ranking


# ---------------------------------------------------------------------------
# PCA
# ---------------------------------------------------------------------------

def _standardize(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Z-score columns. Zero-variance columns get scale=1 to avoid div-by-zero."""
    mean = np.nanmean(X, axis=0)
    scale = np.nanstd(X, axis=0, ddof=1)
    scale_safe = np.where(scale == 0, 1.0, scale)
    Xs = (X - mean) / scale_safe
    return Xs, mean, scale_safe


def run_pca(
    df: pd.DataFrame,
    selected_features: Sequence[str],
    n_components: Optional[int] = None,
    standardize: bool = True,
    label_column: Optional[str] = None,
    feature_variances: Optional[pd.Series] = None,
) -> PCAResult:
    """
    Run PCA via SVD on the selected features.

    n_components defaults to min(n_samples, n_features). Rows with NaNs in the
    selected features are dropped. label_column (optional) is carried through
    for coloring score scatter plots.
    """
    feats = list(selected_features)
    work = df.copy()

    # Capture labels before dropping rows so they stay aligned.
    labels = None
    if label_column and label_column in work.columns:
        mask = work[feats].apply(pd.to_numeric, errors="coerce").notna().all(axis=1)
        work = work[mask]
        labels = work[label_column].to_numpy()
        label_name = label_column
    else:
        work = work.dropna(subset=feats)
        label_name = None

    X = work[feats].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    X = X[~np.isnan(X).any(axis=1)]
    if X.shape[0] < 2:
        raise ValueError("Fewer than 2 complete rows after cleaning; cannot run PCA.")

    if standardize:
        Xs, mean, scale = _standardize(X)
    else:
        mean = np.mean(X, axis=0)
        scale = np.ones(X.shape[1])
        Xs = X - mean

    max_comp = min(Xs.shape)
    k = max_comp if n_components is None else min(int(n_components), max_comp)

    # SVD-based PCA.
    U, S, Vt = np.linalg.svd(Xs, full_matrices=False)
    scores = (U[:, :k] * S[:k])
    loadings = Vt[:k]

    n = Xs.shape[0]
    explained_variance = (S ** 2) / (n - 1)
    total_var = explained_variance.sum()
    explained_variance_ratio = explained_variance / total_var

    if feature_variances is None:
        feature_variances = rank_by_variance(df, features=feats)

    return PCAResult(
        scores=scores,
        loadings=loadings,
        explained_variance=explained_variance[:k],
        explained_variance_ratio=explained_variance_ratio[:k],
        components_kept=k,
        selected_features=feats,
        feature_variances=feature_variances,
        sample_labels=labels,
        label_name=label_name,
        mean=mean,
        scale=scale,
    )


# ---------------------------------------------------------------------------
# HDF5 caching (optional)
# ---------------------------------------------------------------------------

def save_hdf5(result: PCAResult, path: str) -> bool:
    """
    Persist a PCAResult to an HDF5 file. Returns False (no-op) if h5py is
    unavailable. Datasets: scores, loadings, explained_variance,
    explained_variance_ratio, plus metadata as attributes.
    """
    if not HDF5_AVAILABLE:
        return False

    with h5py.File(path, "w") as f:
        f.create_dataset("scores", data=result.scores, compression="gzip")
        f.create_dataset("loadings", data=result.loadings, compression="gzip")
        f.create_dataset("explained_variance", data=result.explained_variance)
        f.create_dataset("explained_variance_ratio", data=result.explained_variance_ratio)
        f.create_dataset("mean", data=result.mean)
        f.create_dataset("scale", data=result.scale)

        # Feature ranking table.
        grp = f.create_group("feature_variances")
        grp.create_dataset(
            "names",
            data=np.array(result.feature_variances.index.tolist(), dtype="S128"),
        )
        grp.create_dataset("values", data=result.feature_variances.to_numpy())

        if result.sample_labels is not None:
            f.create_dataset(
                "sample_labels",
                data=np.array([str(x) for x in result.sample_labels], dtype="S128"),
            )

        f.attrs["components_kept"] = result.components_kept
        f.attrs["selected_features"] = "|".join(result.selected_features)
        f.attrs["label_name"] = result.label_name or ""
    return True


def load_hdf5(path: str) -> PCAResult:
    """Reload a PCAResult previously written by save_hdf5."""
    if not HDF5_AVAILABLE:
        raise RuntimeError("h5py is not installed; cannot read HDF5 files.")

    with h5py.File(path, "r") as f:
        names = [n.decode() for n in f["feature_variances/names"][:]]
        values = f["feature_variances/values"][:]
        fv = pd.Series(values, index=names).sort_values(ascending=False)

        labels = None
        if "sample_labels" in f:
            labels = np.array([s.decode() for s in f["sample_labels"][:]])

        return PCAResult(
            scores=f["scores"][:],
            loadings=f["loadings"][:],
            explained_variance=f["explained_variance"][:],
            explained_variance_ratio=f["explained_variance_ratio"][:],
            components_kept=int(f.attrs["components_kept"]),
            selected_features=f.attrs["selected_features"].split("|"),
            feature_variances=fv,
            sample_labels=labels,
            label_name=f.attrs["label_name"] or None,
            mean=f["mean"][:],
            scale=f["scale"][:],
        )


# ---------------------------------------------------------------------------
# Convenience one-shot pipeline
# ---------------------------------------------------------------------------

def analyze(
    csv_path: str,
    top_k: Optional[int] = None,
    variance_threshold: Optional[float] = None,
    n_components: Optional[int] = None,
    label_column: Optional[str] = None,
    standardize: bool = True,
    hdf5_out: Optional[str] = None,
) -> PCAResult:
    """Run the full pipeline from a CSV path to a PCAResult."""
    df = load_csv(csv_path)
    feats = numeric_columns(df)
    if label_column and label_column in feats:
        feats.remove(label_column)

    selected, ranking = select_high_variability(
        df, top_k=top_k, variance_threshold=variance_threshold, features=feats
    )
    result = run_pca(
        df,
        selected,
        n_components=n_components,
        standardize=standardize,
        label_column=label_column,
        feature_variances=ranking,
    )
    if hdf5_out:
        save_hdf5(result, hdf5_out)
    return result
