"""
cli.py
------
Headless runner for the PCA pipeline (no GUI). Useful for automation/testing.

Examples:
  python cli.py data.csv --top-k 10 --label species --out results/
  python cli.py data.csv --threshold 1.5 --no-standardize
"""

from __future__ import annotations

import argparse
import os
import sys

from . import core, plots


def main(argv=None):
    p = argparse.ArgumentParser(description="CSV -> PCA -> plots/HDF5")
    p.add_argument("csv", help="Path to input CSV")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--top-k", type=int, help="Keep K most variable columns")
    g.add_argument("--threshold", type=float, help="Keep columns with variability >= threshold")
    p.add_argument("--components", type=int, default=None, help="Number of PCs to keep")
    p.add_argument("--label", default=None, help="Column to color score scatter by")
    p.add_argument("--no-standardize", action="store_true", help="Skip z-scoring")
    p.add_argument("--out", default="pca_output", help="Output directory")
    args = p.parse_args(argv)

    result = core.analyze(
        args.csv,
        top_k=args.top_k,
        variance_threshold=args.threshold,
        n_components=args.components,
        label_column=args.label,
        standardize=not args.no_standardize,
    )

    os.makedirs(args.out, exist_ok=True)
    paths = plots.save_all(result, args.out)
    if core.HDF5_AVAILABLE:
        h5 = os.path.join(args.out, "pca_results.h5")
        core.save_hdf5(result, h5)
        paths.append(h5)

    print(f"Selected {len(result.selected_features)} variables: "
          f"{', '.join(result.selected_features)}")
    print(f"Components kept: {result.components_kept}")
    print("Explained variance ratio: "
          + ", ".join(f"{v*100:.1f}%" for v in result.explained_variance_ratio))
    print("Outputs:")
    for p_ in paths:
        print("  " + p_)
    return 0


if __name__ == "__main__":
    sys.exit(main())
