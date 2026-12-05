"""WoE logistic-regression scorecard: variable selection, estimation and
conversion of the model into a points table.

Model (for client i with selected characteristics j = 1..k):

    logit(PD_i) = ln( PD_i / (1 - PD_i) ) = b_0 + sum_j b_j * WoE_ij

Because a high WoE means low risk, every b_j must be negative; a positive
coefficient signals multicollinearity and the variable is removed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm

from . import config


# ---------------------------------------------------------------------------
# Variable selection
# ---------------------------------------------------------------------------
def preselect(iv: pd.Series, woe_train: pd.DataFrame, min_iv: float = 0.02,
              max_corr: float = 0.7) -> tuple[list[str], pd.DataFrame]:
    """Step 1: drop variables with IV < ``min_iv``.
    Step 2: go through the rest from highest to lowest IV and drop a variable
    if its WoE correlates more than ``max_corr`` (absolute Pearson) with a
    variable that was already kept. Returns the kept list and a log."""
    log = []
    kept: list[str] = []
    corr = woe_train.corr().abs()
    for var in iv.sort_values(ascending=False).index:
        if iv[var] < min_iv:
            log.append((var, iv[var], "dropped: IV below %.2f" % min_iv))
            continue
        clash = [k for k in kept if corr.loc[var, k] > max_corr]
        if clash:
            log.append((var, iv[var], f"dropped: |r| > {max_corr} with {clash[0]}"))
            continue
        kept.append(var)
        log.append((var, iv[var], "kept"))
    return kept, pd.DataFrame(log, columns=["variable", "IV", "decision"])


def _fit_logit(X: pd.DataFrame, y: pd.Series):
    return sm.Logit(y.astype(float), sm.add_constant(X, has_constant="add")).fit(disp=0)


def forward_select(woe_train: pd.DataFrame, y: pd.Series, candidates: list[str],
                   max_vars: int = 12) -> tuple[list[str], pd.DataFrame]:
    """Step 3: forward selection by the Bayesian Information Criterion (BIC).
    At each step add the candidate that lowers BIC the most; stop when no
    candidate lowers it or ``max_vars`` is reached. BIC penalizes each extra
    parameter by ln(n), which favors the short, stable models banks prefer."""
    chosen: list[str] = []
    bic_now = _fit_logit(pd.DataFrame(index=woe_train.index), y).bic
    path = [("(intercept only)", bic_now)]
    while len(chosen) < max_vars:
        scores = {c: _fit_logit(woe_train[chosen + [c]], y).bic
                  for c in candidates if c not in chosen}
        if not scores:
            break
        best = min(scores, key=scores.get)
        if scores[best] >= bic_now:
            break
        chosen.append(best)
        bic_now = scores[best]
        path.append((best, bic_now))
    return chosen, pd.DataFrame(path, columns=["added", "BIC"])


def enforce_signs(woe_train: pd.DataFrame, y: pd.Series, variables: list[str],
                  alpha: float = 0.05):
    """Step 4: re-estimate and remove, one at a time, any variable with a
    positive (counter-intuitive) coefficient or a p-value above ``alpha``."""
    variables = list(variables)
    removed = []
    while True:
        res = _fit_logit(woe_train[variables], y)
        coefs, pvals = res.params.drop("const"), res.pvalues.drop("const")
        bad = coefs[(coefs > 0) | (pvals > alpha)]
        if bad.empty:
            return variables, res, removed
        worst = pvals[bad.index].idxmax()
        removed.append((worst, coefs[worst], pvals[worst]))
        variables.remove(worst)


# ---------------------------------------------------------------------------
# Scorecard
# ---------------------------------------------------------------------------
class Scorecard:
    """Fitted WoE logistic regression plus its points table."""

    def __init__(self, woe, variables: list[str], result):
        self.woe = woe                       # fitted WoETransformer
        self.variables = variables
        self.result = result                 # statsmodels LogitResults
        self.factor = config.PDO / np.log(2)
        self.offset = config.BASE_SCORE - self.factor * np.log(config.BASE_ODDS)
        self.points = self._points_table()

    # PD -------------------------------------------------------------------
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        W = self.woe.transform(X, self.variables)
        return np.asarray(self.result.predict(sm.add_constant(W, has_constant="add")))

    # Points ---------------------------------------------------------------
    def _points_table(self) -> pd.DataFrame:
        """Attribute points so that total score = OFFSET + FACTOR*ln(odds good).

        ln(odds good) = -(b_0 + sum_j b_j WoE_ij), therefore attribute (j, i)
        receives   -FACTOR * b_j * WoE_ij  +  (OFFSET - FACTOR * b_0) / k
        points, where k is the number of characteristics. Points are rounded
        to integers, as on a real scorecard."""
        b = self.result.params
        k = len(self.variables)
        base = (self.offset - self.factor * b["const"]) / k
        rows = []
        for v in self.variables:
            t = self.woe.binnings_[v].table
            for _, r in t.iterrows():
                pts = -self.factor * b[v] * r["woe"] + base
                rows.append({"characteristic": v, "attribute": r["label"], "bin": r["bin"],
                             "share": r["share"], "bad_rate": r["bad_rate"],
                             "woe": r["woe"], "coefficient": b[v], "points": int(round(pts))})
        return pd.DataFrame(rows)

    def score(self, X: pd.DataFrame) -> np.ndarray:
        """Integer score = sum of attribute points (higher = safer)."""
        total = np.zeros(len(X))
        for v in self.variables:
            pts = self.points.loc[self.points.characteristic == v].set_index("bin")["points"]
            idx = self.woe.binnings_[v].bin_index(X[v])
            total += pts.reindex(idx).fillna(0).to_numpy()
        return total

    def score_to_pd(self, score) -> np.ndarray:
        odds_good = np.exp((np.asarray(score) - self.offset) / self.factor)
        return 1 / (1 + odds_good)

    def reason_codes(self, X: pd.DataFrame, n: int = 3) -> pd.DataFrame:
        """Adverse-action reasons: the characteristics where the client lost
        the most points relative to the best attainable attribute."""
        out = []
        for i in range(len(X)):
            row = X.iloc[[i]]
            lost = {}
            for v in self.variables:
                tab = self.points.loc[self.points.characteristic == v].set_index("bin")
                got = tab["points"].get(int(self.woe.binnings_[v].bin_index(row[v])[0]), 0)
                lost[v] = tab["points"].max() - got
            top = sorted(lost.items(), key=lambda kv: -kv[1])[:n]
            out.append({f"reason_{j + 1}": f"{v} (-{p} pts)" for j, (v, p) in enumerate(top)})
        return pd.DataFrame(out, index=X.index)


def build(train: pd.DataFrame, kinds: dict, *, max_corr: float = 0.7, max_bins: int = 6,
          min_share: float = 0.05, min_iv: float = 0.02, max_vars: int = 12) -> Scorecard:
    """Run the full scorecard workflow on ``train``: binning -> WoE ->
    IV / correlation pre-selection -> BIC forward selection -> sign and
    significance check -> points. The logs of each step are attached to the
    returned object as ``.logs``."""
    from .woe import WoETransformer
    y = train[config.TARGET]
    tf = WoETransformer(kinds, n_fine=20, min_share=min_share, max_bins=max_bins).fit(train, y)
    W = tf.transform(train)
    kept, pre_log = preselect(tf.iv_table["IV"], W, min_iv=min_iv, max_corr=max_corr)
    chosen, path = forward_select(W, y, kept, max_vars=max_vars)
    variables, result, removed = enforce_signs(W, y, chosen)
    sc = Scorecard(tf, variables, result)
    sc.logs = {"preselection": pre_log, "bic_path": path, "removed": removed, "kept": kept}
    return sc
