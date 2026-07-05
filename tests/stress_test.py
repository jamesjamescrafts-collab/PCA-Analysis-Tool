"""
stress_test.py
--------------
External stress-test harness for the PCA tool (pca_core).

Validates the pipeline against scikit-learn's PCA on authoritative UCI datasets
(bundled in sklearn: breast_cancer, wine, diabetes, iris) and probes robustness
on messy / edge-case inputs derived from the same real data plus the Palmer
Penguins file shipped with the tool.

Run:  python stress_test.py
"""
from __future__ import annotations
import os, sys, time, traceback
import numpy as np
import pandas as pd

from pca_tool import core, plots

from sklearn.decomposition import PCA as SKPCA

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "external_data")
TMP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "stress_tmp")
os.makedirs(TMP, exist_ok=True)

results = []  # (name, status, detail)
def record(name, ok, detail=""):
    results.append((name, "PASS" if ok else "FAIL", detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" :: {detail}" if detail else ""))

def sklearn_reference(df, feats, k):
    """Standardize selected feats (ddof=1, matching pca_core) then sklearn PCA."""
    X = df[feats].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    X = X[~np.isnan(X).any(axis=1)]
    mean = X.mean(0); std = X.std(0, ddof=1); std = np.where(std==0,1.0,std)
    Xs = (X-mean)/std
    p = SKPCA(n_components=k, svd_solver="full").fit(Xs)
    scores = p.transform(Xs)
    return p.explained_variance_ratio_, p.explained_variance_, scores, p.components_, Xs.shape

# ---------------------------------------------------------------------------
# 1. CORRECTNESS vs sklearn
# ---------------------------------------------------------------------------
def correctness():
    print("\n=== CORRECTNESS vs sklearn ===")
    cases = [
        ("breast_cancer.csv", "diagnosis"),
        ("wine.csv", "wine_class"),
        ("diabetes.csv", "disease_progression"),
        ("iris.csv", "species"),
    ]
    for fname, label in cases:
        path = os.path.join(DATA, fname)
        df = core.load_csv(path)
        feats = core.numeric_columns(df)
        if label in feats:
            feats.remove(label)
        sel, ranking = core.select_high_variability(df, features=feats)
        res = core.run_pca(df, sel, label_column=label, feature_variances=ranking)
        k = res.components_kept
        evr_sk, ev_sk, scores_sk, comps_sk, shp = sklearn_reference(df, sel, k)

        # explained variance ratio
        evr_ok = np.allclose(res.explained_variance_ratio, evr_sk, atol=1e-8)
        record(f"{fname}: explained_variance_ratio matches sklearn",
               evr_ok,
               f"max|Δ|={np.max(np.abs(res.explained_variance_ratio-evr_sk)):.2e}, n={shp[0]}x{shp[1]}, k={k}")
        # explained variance (absolute)
        ev_ok = np.allclose(res.explained_variance, ev_sk, atol=1e-6)
        record(f"{fname}: explained_variance (abs) matches sklearn", ev_ok,
               f"max|Δ|={np.max(np.abs(res.explained_variance-ev_sk)):.2e}")
        # scores up to per-component sign
        sc = res.scores.copy()
        flip = np.sign(np.sum(sc*scores_sk, axis=0)); flip[flip==0]=1
        sc_aligned = sc*flip
        sc_ok = np.allclose(sc_aligned, scores_sk, atol=1e-6)
        record(f"{fname}: scores match sklearn (sign-aligned)", sc_ok,
               f"max|Δ|={np.max(np.abs(sc_aligned-scores_sk)):.2e}")
        # loadings up to sign
        ld = res.loadings.copy()
        flip_l = np.sign(np.sum(ld*comps_sk, axis=1)); flip_l[flip_l==0]=1
        ld_aligned = ld*flip_l[:,None]
        ld_ok = np.allclose(ld_aligned, comps_sk, atol=1e-6)
        record(f"{fname}: loadings match sklearn (sign-aligned)", ld_ok,
               f"max|Δ|={np.max(np.abs(ld_aligned-comps_sk)):.2e}")
        # ratios sum to 1 when all comps kept
        record(f"{fname}: EVR sums to 1.0 (all comps)",
               abs(res.explained_variance_ratio.sum()-1.0) < 1e-8,
               f"sum={res.explained_variance_ratio.sum():.6f}")

# ---------------------------------------------------------------------------
# 2. ROBUSTNESS / EDGE CASES
# ---------------------------------------------------------------------------
def robustness():
    print("\n=== ROBUSTNESS / EDGE CASES ===")
    bc = core.load_csv(os.path.join(DATA, "breast_cancer.csv"))
    num = [c for c in core.numeric_columns(bc) if c != "diagnosis"]

    # (a) all-NaN column present (mirrors Kaggle breast-cancer 'Unnamed: 32')
    try:
        d = bc.copy(); d["Unnamed_32"] = np.nan
        d.to_csv(os.path.join(TMP,"bc_allnan.csv"), index=False)
        res = core.analyze(os.path.join(TMP,"bc_allnan.csv"), label_column="diagnosis")
        bad = "Unnamed_32" in res.selected_features
        record("all-NaN column excluded from PCA", not bad,
               f"selected {len(res.selected_features)} feats; all-NaN included={bad}")
    except Exception as e:
        record("all-NaN column handled without crash", False, f"{type(e).__name__}: {e}")

    # (b) constant (zero-variance) column
    try:
        d = bc.copy(); d["const_col"] = 7.0
        d.to_csv(os.path.join(TMP,"bc_const.csv"), index=False)
        res = core.analyze(os.path.join(TMP,"bc_const.csv"), label_column="diagnosis")
        finite = np.all(np.isfinite(res.scores))
        record("constant column: scores remain finite", finite,
               f"const ranked last={res.feature_variances.index[-1]=='const_col'}")
    except Exception as e:
        record("constant column handled", False, f"{type(e).__name__}: {e}")

    # (c) scattered NaNs in many cells
    try:
        d = bc.copy(); rng = np.random.default_rng(0)
        for c in num[:10]:
            idx = rng.choice(d.index, size=20, replace=False); d.loc[idx, c] = np.nan
        d.to_csv(os.path.join(TMP,"bc_nan.csv"), index=False)
        res = core.analyze(os.path.join(TMP,"bc_nan.csv"), top_k=10, label_column="diagnosis")
        ok = res.scores.shape[0] == len(res.sample_labels)
        record("scattered NaNs: scores/labels stay aligned", ok,
               f"rows={res.scores.shape[0]}, labels={len(res.sample_labels)}")
    except Exception as e:
        record("scattered NaNs handled", False, f"{type(e).__name__}: {e}")

    # (d) huge scale difference -> standardization should equalize
    try:
        d = bc.copy(); d[num[0]] = d[num[0]] * 1e9
        d.to_csv(os.path.join(TMP,"bc_scale.csv"), index=False)
        res = core.analyze(os.path.join(TMP,"bc_scale.csv"), label_column="diagnosis", standardize=True)
        # with standardization, EVR should be close to unscaled run
        res0 = core.analyze(os.path.join(DATA,"breast_cancer.csv"), label_column="diagnosis", standardize=True)
        close = np.allclose(res.explained_variance_ratio, res0.explained_variance_ratio, atol=1e-6)
        record("standardization neutralizes 1e9 scaling", close,
               f"max|Δ EVR|={np.max(np.abs(res.explained_variance_ratio-res0.explained_variance_ratio)):.2e}")
    except Exception as e:
        record("huge-scale column handled", False, f"{type(e).__name__}: {e}")

    # (e) only one usable numeric column -> should raise clear error
    try:
        d = pd.DataFrame({"a":[1,2,3,4,5], "txt":["x","y","z","p","q"]})
        d.to_csv(os.path.join(TMP,"one_num.csv"), index=False)
        try:
            core.analyze(os.path.join(TMP,"one_num.csv"))
            record("single numeric column raises informative error", False, "no error raised")
        except ValueError as ve:
            record("single numeric column raises informative error", True, str(ve)[:60])
    except Exception as e:
        record("single numeric column case", False, f"{type(e).__name__}: {e}")

    # (f) semicolon-separated file (European CSV export) via delimiter fallback
    try:
        w = core.load_csv(os.path.join(DATA,"wine.csv"))
        w.to_csv(os.path.join(TMP,"wine_semicolon.csv"), index=False, sep=";")
        df = core.load_csv(os.path.join(TMP,"wine_semicolon.csv"))
        record("semicolon-separated CSV parsed into multiple columns",
               df.shape[1] > 1, f"parsed shape={df.shape}")
    except Exception as e:
        record("semicolon CSV fallback", False, f"{type(e).__name__}: {e}")

    # (g) real-world NaNs: Palmer Penguins shipped with the tool
    try:
        pen_path = os.path.join(os.path.dirname(DATA), "penguins.csv")
        if os.path.isfile(pen_path):
            res = core.analyze(pen_path, label_column="species")
            record("Palmer Penguins (real NaNs) runs end-to-end",
                   np.all(np.isfinite(res.scores)),
                   f"feats={len(res.selected_features)}, rows={res.scores.shape[0]}")
        else:
            record("Palmer Penguins file present", False, "penguins.csv not found")
    except Exception as e:
        record("Palmer Penguins handled", False, f"{type(e).__name__}: {e}")

    # (h) duplicate column names
    try:
        d = bc[num[:5]].copy(); d.columns = ["dup","dup","b","c","d"]
        d.to_csv(os.path.join(TMP,"dupcols.csv"), index=False)
        res = core.analyze(os.path.join(TMP,"dupcols.csv"))
        record("duplicate column names: no crash", True, f"feats={len(res.selected_features)}")
    except Exception as e:
        record("duplicate column names handled", False, f"{type(e).__name__}: {e}")

    # (i) top_k larger than available columns
    try:
        res = core.analyze(os.path.join(DATA,"iris.csv"), top_k=999, label_column="species")
        record("top_k > n_features clamps gracefully", True,
               f"selected={len(res.selected_features)} of 4")
    except Exception as e:
        record("top_k overflow handled", False, f"{type(e).__name__}: {e}")

# ---------------------------------------------------------------------------
# 3. OUTPUT QUALITY (plots + HDF5 round-trip)
# ---------------------------------------------------------------------------
def output_quality():
    print("\n=== OUTPUT QUALITY ===")
    res = core.analyze(os.path.join(DATA,"breast_cancer.csv"), label_column="diagnosis", top_k=10)
    # plots
    try:
        paths = plots.save_all(res, os.path.join(TMP,"plots"))
        ok = all(os.path.getsize(p) > 1000 for p in paths)
        record("plots render to non-empty PNGs", ok, f"{len(paths)} files")
    except Exception as e:
        record("plot generation", False, f"{type(e).__name__}: {e}")
    # HDF5 round-trip
    if core.HDF5_AVAILABLE:
        try:
            h5 = os.path.join(TMP,"rt.h5")
            core.save_hdf5(res, h5)
            back = core.load_hdf5(h5)
            same = (np.allclose(res.scores, back.scores) and
                    np.allclose(res.explained_variance_ratio, back.explained_variance_ratio) and
                    list(res.selected_features) == list(back.selected_features))
            lbl_same = (back.sample_labels is not None and
                        list(map(str,res.sample_labels)) == list(map(str,back.sample_labels)))
            record("HDF5 round-trip preserves arrays", same)
            record("HDF5 round-trip preserves labels", lbl_same)
        except Exception as e:
            record("HDF5 round-trip", False, f"{type(e).__name__}: {e}")
    else:
        record("h5py available", False, "h5py not installed")

if __name__ == "__main__":
    t0 = time.time()
    correctness()
    robustness()
    output_quality()
    n_fail = sum(1 for _,s,_ in results if s=="FAIL")
    print(f"\n=== SUMMARY: {len(results)-n_fail}/{len(results)} passed, "
          f"{n_fail} failed in {time.time()-t0:.1f}s ===")
    sys.exit(1 if n_fail else 0)
