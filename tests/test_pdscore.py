"""Unit tests for the core building blocks. Run with:  pytest -q"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pdscore import basel, metrics, woe  # noqa: E402


@pytest.fixture
def toy():
    rng = np.random.default_rng(0)
    x = rng.normal(size=5000)
    p = 1 / (1 + np.exp(-(-1.2 + 1.5 * x)))
    y = rng.binomial(1, p)
    return pd.Series(x, name="x"), pd.Series(y), p


# ------------------------------------------------------------------- WoE
def test_numeric_binning_is_monotonic(toy):
    x, y, _ = toy
    vb = woe.fit_variable(x, y, "numeric", max_bins=6)
    rates = vb.table["bad_rate"].to_numpy()
    assert np.all(np.diff(rates) >= 0)              # risk increases with x
    assert np.all(np.diff(vb.table["woe"]) <= 0)    # so WoE decreases
    assert vb.table["share"].min() >= 0.05
    assert len(vb.table) <= 6


def test_iv_is_positive_and_transform_matches_table(toy):
    x, y, _ = toy
    vb = woe.fit_variable(x, y, "numeric")
    assert vb.iv > 0.3                              # strong by construction
    w = vb.transform(x)
    assert set(np.round(w, 10)) <= set(np.round(vb.table["woe"], 10))


def test_nominal_unseen_category_gets_zero_woe():
    x = pd.Series(["a"] * 50 + ["b"] * 50, name="c")
    y = pd.Series([0] * 40 + [1] * 10 + [0] * 20 + [1] * 30)
    vb = woe.fit_variable(x, y, "nominal", min_share=0.1)
    assert vb.transform(pd.Series(["z"]))[0] == 0.0


# --------------------------------------------------------------- metrics
def test_delong_auc_equals_sklearn(toy):
    x, y, p = toy
    noisy = p + np.random.default_rng(1).normal(0, 0.2, len(p))
    res = metrics.delong_test(y, p, noisy)
    assert res["AUC_1"] == pytest.approx(roc_auc_score(y, p))
    assert res["AUC_2"] == pytest.approx(roc_auc_score(y, noisy))
    assert res["AUC_1"] > res["AUC_2"] and res["p_value"] < 0.01


def test_area_ratio_is_gini(toy):
    _, y, p = toy
    assert metrics.area_ratio(y, p) == pytest.approx(2 * roc_auc_score(y, p) - 1)


def test_ssm_on_true_probabilities_is_close_to_45_degrees(toy):
    _, y, p = toy
    r = metrics.ssm_regression(y, p, n=50)
    assert abs(r["slope"] - 1) < 0.15 and abs(r["intercept"]) < 0.05 and r["R2"] > 0.9


def test_psi_zero_for_identical_samples(toy):
    _, _, p = toy
    assert metrics.psi(p, p)[0] == pytest.approx(0, abs=1e-9)


# ------------------------------------------------------------------ Basel
def test_irb_capital_reference_value():
    # QRRE, PD = 1%, LGD = 100%: K = N((G(.01)+0.2 G(.999))/sqrt(.96)) - .01
    assert basel.irb_capital_k(0.01, lgd=1.0)[()] == pytest.approx(0.030621, abs=1e-5)


def test_ead_uses_ccf_on_undrawn_only():
    ead = basel.exposure_at_default([100, 100, 100], [40, -10, 150], ccf=0.5)
    np.testing.assert_allclose(ead, [70, 50, 150])


def test_grades_are_ordered():
    g = basel.assign_grade([0.01, 0.05, 0.5, 0.99])
    assert list(g) == sorted(g) and g[0] == 1 and g[-1] == 8


# ------------------------------------------------------- v2 calibration etc.
def test_calibration_slope_and_citl_on_true_probabilities(toy):
    _, y, p = toy
    c = metrics.calibration_intercept_slope(y, p)
    assert abs(c["slope"] - 1) < 0.15 and abs(c["citl"]) < 0.1


def test_calibration_slope_detects_overconfident_pds(toy):
    _, y, p = toy
    lp = np.log(p / (1 - p))
    p_extreme = 1 / (1 + np.exp(-2 * lp))          # logits doubled -> too extreme
    assert metrics.calibration_intercept_slope(y, p_extreme)["slope"] < 0.7


def test_brier_decomposition_adds_up(toy):
    _, y, p = toy
    d = metrics.brier_decomposition(y, p)
    approx = d["reliability"] - d["resolution"] + d["uncertainty"]
    assert approx == pytest.approx(d["brier"], abs=0.01)


def test_wilson_interval_contains_rate_and_stays_in_unit_interval():
    lo, hi = metrics.wilson_ci(np.array([0, 5, 50]), np.array([10, 10, 50]))
    assert np.all(lo >= 0) and np.all(hi <= 1)
    assert lo[1] < 0.5 < hi[1]


def test_one_hot_columns_are_fixed():
    from pdscore import models
    df = pd.DataFrame({"A": [1, 2], "EDUCATION": [1, 1], "MARRIAGE": [3, 3]})
    levels = {"EDUCATION": [1, 2, 3, 4], "MARRIAGE": [1, 2, 3]}
    out = models.one_hot(df, ["EDUCATION", "MARRIAGE"], levels)
    assert list(out.columns) == ["A", "EDUCATION_1", "EDUCATION_2", "EDUCATION_3", "EDUCATION_4",
                                 "MARRIAGE_1", "MARRIAGE_2", "MARRIAGE_3"]
