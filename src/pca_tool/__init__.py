"""
pca_tool
========
A small, self-contained toolkit for exploratory Principal Component Analysis:
load a CSV, isolate the most variable features, run SVD-based PCA, and view or
export the results. Ships with a reusable core, a command-line runner, a
Tkinter GUI, and optional HDF5 result caching.

Quick start
-----------
>>> from pca_tool import analyze
>>> result = analyze("examples/sample_data.csv", top_k=10, label_column="species")
>>> result.explained_variance_ratio
"""

from __future__ import annotations

from .core import (
    HDF5_AVAILABLE,
    PCAResult,
    analyze,
    load_csv,
    load_hdf5,
    numeric_columns,
    rank_by_variance,
    run_pca,
    save_hdf5,
    select_high_variability,
)

__version__ = "0.1.0"

__all__ = [
    "analyze",
    "run_pca",
    "load_csv",
    "numeric_columns",
    "rank_by_variance",
    "select_high_variability",
    "save_hdf5",
    "load_hdf5",
    "PCAResult",
    "HDF5_AVAILABLE",
    "__version__",
]
