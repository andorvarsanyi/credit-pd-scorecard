"""Evaluation measures for PD models.

Three questions are asked of a PD model, and each needs its own tools:

* **Discrimination** - does it rank defaulters above non-defaulters?
  AUC, Gini / accuracy ratio, Kolmogorov-Smirnov, DeLong test.
* **Calibration** - are the PDs the right size? Brier score, log loss,
  Hosmer-Lemeshow, Jeffreys test per rating grade, and the Sorting
  Smoothing Method of Yeh & Lien (2009).
* **Stability** - is the population the model scores still the one it was
  built on? Population Stability Index (PSI).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score, roc_curve


# ---------------------------------------------------------------------------
# Discrimination
# ---------------------------------------------------------------------------
def ks_statistic(y, p) -> float:
    """Maximum distance between the cumulative score distributions of
    defaulters and non-defaulters (= max |TPR - FPR| on the ROC curve)."""
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def cap_curve(y, p):
    """Cumulative Accuracy Profile: share of all defaulters captured when the
    riskiest x% of clients are selected. Returns (x, captured)."""
    order = np.argsort(-np.asarray(p), kind="mergesort")
    y_sorted = np.asarray(y)[order]
    x = np.arange(1, len(y) + 1) / len(y)
    return np.r_[0, x], np.r_[0, np.cumsum(y_sorted) / y_sorted.sum()]


def area_ratio(y, p) -> float:
    """Yeh & Lien's (2009) "area ratio" in the lift chart = accuracy ratio
    (AR): area between the model's CAP and the diagonal divided by the same
    area for a perfect model. AR = 2*AUC - 1 = Gini (Engelmann et al., 2003)."""
    return 2 * roc_auc_score(y, p) - 1


def summary(y, p) -> dict:
    auc = roc_auc_score(y, p)
    return {"AUC": auc, "Gini": 2 * auc - 1, "KS": ks_statistic(y, p),
            "Brier": brier_score_loss(y, p), "LogLoss": log_loss(y, p),
            "MeanPD": float(np.mean(p)), "DefaultRate": float(np.mean(y))}


# ---------------------------------------------------------------------------
# DeLong test for two correlated AUCs (DeLong et al., 1988), using the fast
# algorithm of Sun & Xu (2014).
# ---------------------------------------------------------------------------
def _midrank(x):
    order = np.argsort(x)
    xs = x[order]
    n = len(x)
    ranks = np.zeros(n)
    i = 0
    while i < n:
        j = i
        while j < n and xs[j] == xs[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(n)
    out[order] = ranks
    return out


def delong_test(y, p1, p2) -> dict:
    """Two-sided test of H0: AUC(p1) = AUC(p2) on the same observations."""
    y = np.asarray(y).astype(bool)
    preds = np.vstack([p1, p2])
    pos, neg = preds[:, y], preds[:, ~y]
    m, n = pos.shape[1], neg.shape[1]
    aucs, v10, v01 = [], [], []
    for r in range(2):
        tx, ty = _midrank(pos[r]), _midrank(neg[r])
        tz = _midrank(np.r_[pos[r], neg[r]])
        aucs.append((tz[:m].sum() - m * (m + 1) / 2) / (m * n))
        v10.append((tz[:m] - tx) / n)          # structural components
        v01.append(1 - (tz[m:] - ty) / m)
    s = np.cov(np.array(v10)) / m + np.cov(np.array(v01)) / n
    diff = aucs[0] - aucs[1]
    se = np.sqrt(s[0, 0] + s[1, 1] - 2 * s[0, 1])
    z = diff / se
    return {"AUC_1": aucs[0], "AUC_2": aucs[1], "diff": diff, "se": se,
            "z": z, "p_value": 2 * stats.norm.sf(abs(z))}


def bootstrap_ci(y, preds: dict, n_boot: int = 1000, seed: int = 0,
                 alpha: float = 0.05) -> pd.DataFrame:
    """Percentile bootstrap confidence intervals of AUC, KS and Brier for
    several models, resampling *the same* clients for every model."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    records = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():
            continue
        for name, p in preds.items():
            pb = np.asarray(p)[idx]
            records.append({"model": name, "AUC": roc_auc_score(y[idx], pb),
                            "KS": ks_statistic(y[idx], pb),
                            "Brier": brier_score_loss(y[idx], pb)})
    boot = pd.DataFrame(records)
    q = boot.groupby("model").quantile([alpha / 2, 1 - alpha / 2]).unstack()
    return boot, q


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------
def sorting_smoothing(y, p, n: int = 50) -> pd.DataFrame:
    """Sorting Smoothing Method (SSM) of Yeh & Lien (2009).

    The "real" PD of a client is unknown (we only see 0/1). SSM sorts clients
    by predicted PD and estimates each client's real PD as the default rate
    of the 2n+1 clients around it (n neighbours on each side):

        P_i = (Y_{i-n} + ... + Y_i + ... + Y_{i+n}) / (2n + 1)

    A well-calibrated model then satisfies  P_i = A + B * p_i  with A ~ 0,
    B ~ 1 and a high R^2. Yeh & Lien use n = 50."""
    order = np.argsort(p, kind="mergesort")
    ps, ys = np.asarray(p)[order], np.asarray(y)[order].astype(float)
    kernel = np.ones(2 * n + 1) / (2 * n + 1)
    real = np.convolve(ys, kernel, mode="valid")      # drops n points at each end
    return pd.DataFrame({"predicted": ps[n:-n], "real": real})


def ssm_regression(y, p, n: int = 50) -> dict:
    d = sorting_smoothing(y, p, n)
    res = stats.linregress(d["predicted"], d["real"])
    return {"intercept": res.intercept, "slope": res.slope, "R2": res.rvalue ** 2}


def hosmer_lemeshow(y, p, groups: int = 10) -> dict:
    """Hosmer-Lemeshow goodness-of-fit test on deciles of predicted PD.
    H0: the model is well calibrated. With n = 9,000 the test has very high
    power, so small but economically irrelevant deviations are rejected."""
    df = pd.DataFrame({"y": y, "p": p})
    df["g"] = pd.qcut(df["p"].rank(method="first"), groups, labels=False)
    g = df.groupby("g").agg(obs=("y", "sum"), exp=("p", "sum"), n=("y", "size"))
    stat = (((g.obs - g.exp) ** 2) / (g.exp * (1 - g.exp / g.n))).sum()
    return {"HL": float(stat), "df": groups - 2,
            "p_value": float(stats.chi2.sf(stat, groups - 2))}


def calibration_table(y, p, bins: int = 10) -> pd.DataFrame:
    df = pd.DataFrame({"y": y, "p": p})
    df["bin"] = pd.qcut(df["p"].rank(method="first"), bins, labels=False)
    return df.groupby("bin").agg(mean_pd=("p", "mean"), default_rate=("y", "mean"),
                                 n=("y", "size"))


def expected_calibration_error(y, p, bins: int = 10) -> float:
    t = calibration_table(y, p, bins)
    return float((t.n * (t.mean_pd - t.default_rate).abs()).sum() / t.n.sum())


def jeffreys_test(n_obs: int, n_def: int, pd_est: float) -> dict:
    """Jeffreys test of PD calibration for one rating grade (ECB 2019
    instructions for IRB validation). Posterior of the default rate under
    a Jeffreys prior is Beta(d + 1/2, n - d + 1/2); the one-sided p-value is
    the posterior probability that the true rate is below the estimated PD.
    A small p-value means the grade's PD is *underestimated*."""
    a, b = n_def + 0.5, n_obs - n_def + 0.5
    return {"p_value": float(stats.beta.cdf(pd_est, a, b)),
            "ci_low": float(stats.beta.ppf(0.025, a, b)),
            "ci_high": float(stats.beta.ppf(0.975, a, b))}


# ---------------------------------------------------------------------------
# Stability
# ---------------------------------------------------------------------------
def psi(expected, actual, bins: int = 10) -> tuple[float, pd.DataFrame]:
    """Population Stability Index between a reference score distribution
    (``expected``, e.g. development sample) and a new one (``actual``).
    PSI < 0.1 stable, 0.1-0.25 some shift, > 0.25 significant shift."""
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, 1e-6, None), np.clip(a, 1e-6, None)
    contrib = (a - e) * np.log(a / e)
    table = pd.DataFrame({"expected": e, "actual": a, "psi": contrib})
    return float(contrib.sum()), table


# ---------------------------------------------------------------------------
# Decisions
# ---------------------------------------------------------------------------
def expected_cost(y, p, threshold: float, cost_fn: float, cost_fp: float = 1.0) -> float:
    """Average cost per client when clients with PD > threshold are declined.
    FN = accepted defaulter (cost_fn), FP = declined non-defaulter (cost_fp)."""
    y = np.asarray(y)
    flag = np.asarray(p) > threshold
    fn = np.sum((~flag) & (y == 1))
    fp = np.sum(flag & (y == 0))
    return float((cost_fn * fn + cost_fp * fp) / len(y))


def best_threshold(y, p, cost_fn: float, cost_fp: float = 1.0,
                   grid: np.ndarray | None = None) -> tuple[float, float]:
    """Cut-off that minimizes expected cost on the given (validation) data.
    For a perfectly calibrated model the theoretical optimum is
    cost_fp / (cost_fp + cost_fn); estimating it on data protects against
    miscalibration."""
    grid = np.linspace(0.01, 0.99, 197) if grid is None else grid
    costs = [expected_cost(y, p, t, cost_fn, cost_fp) for t in grid]
    i = int(np.argmin(costs))
    return float(grid[i]), float(costs[i])


# ---------------------------------------------------------------------------
# Additional calibration diagnostics (added in v2)
# ---------------------------------------------------------------------------
def wilson_ci(k, n, z: float = 1.96):
    """Wilson score interval for a binomial proportion k/n (Wilson, 1927).
    Better than the normal approximation for small groups or rates near 0/1."""
    k, n = np.asarray(k, dtype=float), np.asarray(n, dtype=float)
    p = k / n
    denom = 1 + z ** 2 / n
    center = (p + z ** 2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / denom
    return np.clip(center - half, 0, 1), np.clip(center + half, 0, 1)   # clip float rounding at 0 / 1


def calibration_intercept_slope(y, p) -> dict:
    """Logistic recalibration (Cox, 1958):  logit P(y=1) = a + b * logit(p).

    * slope b: 1 = ideal; < 1 = PDs too extreme (over-fitting),
      > 1 = PDs too moderate.
    * calibration-in-the-large: intercept a* of the model with the slope
      fixed at 1 (logit(p) as offset); 0 = ideal, > 0 = PDs too low on
      average, < 0 = PDs too high on average.
    """
    import statsmodels.api as sm
    y = np.asarray(y, dtype=float)
    lp = np.log(np.clip(p, 1e-9, 1 - 1e-9) / (1 - np.clip(p, 1e-9, 1 - 1e-9)))
    slope_fit = sm.GLM(y, sm.add_constant(lp), family=sm.families.Binomial()).fit()
    citl_fit = sm.GLM(y, np.ones((len(y), 1)), family=sm.families.Binomial(), offset=lp).fit()
    return {"citl": float(citl_fit.params[0]), "slope": float(slope_fit.params[1]),
            "slope_intercept": float(slope_fit.params[0])}


def brier_decomposition(y, p, bins: int = 10) -> dict:
    """Murphy (1973) decomposition on PD deciles:
        Brier ~= reliability - resolution + uncertainty
    reliability (lower = better calibrated), resolution (higher = better
    separation of groups with different default rates), uncertainty =
    dr * (1 - dr), which depends only on the data."""
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    df = pd.DataFrame({"y": y, "p": p})
    df["g"] = pd.qcut(df["p"].rank(method="first"), bins, labels=False)
    g = df.groupby("g").agg(n=("y", "size"), o=("y", "mean"), f=("p", "mean"))
    w = g.n / len(df)
    base = y.mean()
    rel = float((w * (g.f - g.o) ** 2).sum())
    res = float((w * (g.o - base) ** 2).sum())
    unc = float(base * (1 - base))
    return {"reliability": rel, "resolution": res, "uncertainty": unc,
            "brier": float(np.mean((p - y) ** 2))}


def bootstrap_stat(y, p, fn, n_boot: int = 500, seed: int = 0, alpha: float = 0.05):
    """Percentile bootstrap CI of any scalar statistic fn(y, p)."""
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        vals.append(fn(y[idx], p[idx]))
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))


# ---------------------------------------------------------------------------
# Group fairness diagnostics (added in v2)
# ---------------------------------------------------------------------------
def group_metrics(y, p, group, threshold: float) -> pd.DataFrame:
    """Decision and calibration metrics per group for the rule
    'decline if PD > threshold'. Definitions (Hardt et al., 2016):
    * approval rate (demographic parity compares these),
    * TPR = share of defaulters declined, FPR = share of non-defaulters
      declined (equalized odds compares both; equal opportunity compares
      the error on the good clients, i.e. FPR, from the applicant's view),
    * default rate among approved (predictive parity),
    * mean PD vs. observed default rate (calibration within groups)."""
    d = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p), "g": np.asarray(group)})
    d["decline"] = d.p > threshold
    rows = {}
    for g, s in d.groupby("g"):
        rows[g] = {
            "n": len(s), "default_rate": s.y.mean(), "mean_pd": s.p.mean(),
            "approval_rate": 1 - s.decline.mean(),
            "TPR (defaulters declined)": s.loc[s.y == 1, "decline"].mean(),
            "FPR (good clients declined)": s.loc[s.y == 0, "decline"].mean(),
            "default rate among approved": s.loc[~s.decline, "y"].mean(),
            "AUC": roc_auc_score(s.y, s.p),
        }
    return pd.DataFrame(rows).T
