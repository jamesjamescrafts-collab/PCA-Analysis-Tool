"""
Fast unit tests for pca_tool.core. These run in well under a second and need
no external data, so they're suitable for CI. The heavier scikit-learn
cross-validation lives in stress_test.py.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pca_tool import (
    PCAResult,
    analyze,
    rank_by_variance,
    run_pca,
    select_high_variability,
)


@pytest.fixture
def toy_df():
    """Three numeric columns with deliberately ordered variance, plus a label."""
    rng = np.random.default_rng(0)
    n = 200
    return pd.DataFrame(
        {
            "high": rng.normal(0, 10, n),   # largest variance
            "mid": rng.normal(0, 3, n),
            "low": rng.normal(0, 0.5, n),   # smallest variance
            "group": rng.choice(["a", "b"], n),
        }
    )


def test_rank_by_variance_orders_descending(toy_df):
    ranking = rank_by_variance(toy_df, features=["high", "mid", "low"])
    assert list(ranking.index) == ["high", "mid", "low"]


def test_select_top_k_picks_most_variable(toy_df):
    selected, _ = select_high_variability(toy_df[["high", "mid", "low"]], top_k=2)
    assert set(selected) == {"high", "mid"}


def test_select_too_few_features_raises(toy_df):
    with pytest.raises(ValueError):
        select_high_variability(toy_df[["high", "mid", "low"]], top_k=1)


def test_run_pca_shapes_and_variance(toy_df):
    feats = ["high", "mid", "low"]
    result = run_pca(toy_df, feats, standardize=True, label_column="group")
    assert isinstance(result, PCAResult)
    assert result.scores.shape[0] == len(toy_df)
    assert result.loadings.shape[1] == len(feats)
    # Ratios are a valid probability-like vector.
    assert result.explained_variance_ratio.min() >= 0
    assert np.isclose(result.explained_variance_ratio.sum(), 1.0)
    assert result.cumulative_variance_ratio[-1] == pytest.approx(1.0)
    # Labels carried through, one per surviving sample.
    assert result.sample_labels is not None
    assert len(result.sample_labels) == result.scores.shape[0]


def test_analyze_end_to_end(tmp_path, toy_df):
    csv = tmp_path / "toy.csv"
    toy_df.to_csv(csv, index=False)
    result = analyze(str(csv), top_k=3, label_column="group")
    assert result.components_kept == 3
    assert result.selected_features == ["high", "mid", "low"]


def test_missing_values_dropped(toy_df):
    df = toy_df.copy()
    df.loc[:9, "high"] = np.nan
    result = run_pca(df, ["high", "mid", "low"], standardize=True)
    assert result.scores.shape[0] == len(df) - 10
