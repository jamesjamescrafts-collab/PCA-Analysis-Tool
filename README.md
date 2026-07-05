# PCA Analysis Tool

A small, self-contained Python toolkit that takes a CSV, isolates the variables
with the highest variability, runs Principal Component Analysis, and shows the
results graphically. It ships with a reusable core library, a command-line
runner, and a Tkinter desktop GUI. HDF5 result caching is supported when
`h5py` is installed.

The core is validated against scikit-learn's PCA on authoritative UCI datasets
(breast cancer, wine, diabetes, iris) — see `tests/stress_test.py`.

## Features

- **Feature isolation** — rank numeric columns by variability and keep the
  top-K, or every column at/above a variance threshold.
- **SVD-based PCA** with optional z-score standardization.
- **Plots** — scree / explained-variance, plus interactive 2D and 3D score
  scatter colored by an optional label column.
- **Three front-ends** — a library API, a CLI, and a Tkinter GUI.
- **Robust loading** — encoding and delimiter fallbacks, missing-value
  handling, and guards against degenerate (all-NaN / constant) columns.

## Install

```bash
git clone https://github.com/CHANGEME/pca-tool.git
cd pca-tool
python -m pip install -e .          # core install
python -m pip install -e ".[hdf5]"  # add optional HDF5 caching
python -m pip install -e ".[dev]"   # add test dependencies (pytest, sklearn, h5py)
```

Installing registers two commands: `pca-tool` (CLI) and `pca-tool-gui` (GUI).

## Command line

```bash
# Keep the 10 most variable columns, color by the "species" column
pca-tool examples/sample_data.csv --top-k 10 --label species --out results/

# Keep every column with variance >= 1.5, without standardizing
pca-tool examples/sample_data.csv --threshold 1.5 --no-standardize
```

## GUI

```bash
pca-tool-gui
```

1. **Load CSV…** — numeric columns become candidate features.
2. **Label column** (optional) — a categorical column used to color the score
   scatter (e.g. `species`). Excluded from the PCA itself.
3. **Isolate by** — keep the *Top-K* most variable columns, or every column
   whose variability is at or above a *threshold*.
4. **Standardize** — z-score each feature before PCA (recommended when columns
   are on different scales). On by default.
5. **Run PCA** — view the **Scree**, **Scatter 2D**, **Scatter 3D**, and
   **Variance ranking** tabs. Each plot has a toolbar for zoom/pan/save.
6. **Export…** — saves PNGs of every plot plus an `.h5` results file.

## Library API

```python
from pca_tool import analyze

result = analyze(
    "examples/sample_data.csv",
    top_k=10,
    label_column="species",
    hdf5_out="results.h5",
)
print(result.explained_variance_ratio)
print(result.selected_features)
```

## How "highest variability" is chosen

By default features are ranked by raw sample variance (`method="variance"`) —
the most intuitive meaning of variability. A guarded coefficient-of-variation
mode (`method="cv"`) is also available for data where columns share a
meaningful zero but differ in scale; it is protected so near-zero-mean columns
don't spuriously dominate the ranking.

PCA is computed via SVD on the (optionally standardized) selected features.
Rows with missing values in the selected features are dropped before fitting.

## HDF5 details

When `h5py` is available, `save_hdf5` writes scores, loadings, explained
variance (and ratio), the per-variable variance ranking, the standardization
mean/scale, and sample labels, with gzip compression. `load_hdf5` reconstructs
a full result object for re-plotting without re-running the analysis.

## Project layout

```
src/pca_tool/      core.py · plots.py · cli.py · gui.py   (the package)
examples/          sample_data.csv                        (synthetic demo data)
tests/             test_core.py · stress_test.py + data   (unit + sklearn cross-check)
docs/              build_report.js · preview_labels.png
```

## Tests

```bash
pip install -e ".[dev]"
pytest                       # fast unit tests
python tests/stress_test.py  # scikit-learn cross-validation + edge cases
```

## License

MIT — see [LICENSE](LICENSE).
