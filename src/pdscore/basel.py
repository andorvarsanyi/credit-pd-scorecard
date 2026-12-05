"""From PDs to money: exposure at default, expected loss, IFRS 9 expected
credit loss and Basel IRB capital for credit card exposures.

All formulas follow the Basel framework (BCBS 2006, para. 328-330;
BCBS 2005, "An Explanatory Note on the Basel II IRB Risk Weight
Functions"). Credit cards are "qualifying revolving retail exposures"
(QRRE), for which the asset correlation is fixed at R = 0.04 and no
maturity adjustment applies.

IMPORTANT: the data contain neither recoveries nor drawdown histories, so
LGD and CCF are *assumptions* (see ``config``). The outcome is a payment
default in the following month, which is a shorter horizon and a weaker
event than the Basel default definition (90 days past due, 12-month PD).
The money figures are therefore illustrations of the mechanics, not
estimates of this bank's real capital.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from . import config


def exposure_at_default(limit, balance, ccf: float = config.CCF) -> np.ndarray:
    """EAD = drawn balance + CCF * undrawn limit.
    Negative balances (the client is in credit) count as zero drawn."""
    drawn = np.clip(np.asarray(balance, dtype=float), 0, None)
    undrawn = np.clip(np.asarray(limit, dtype=float) - drawn, 0, None)
    return drawn + ccf * undrawn


def expected_loss(pd_, lgd, ead) -> np.ndarray:
    """EL = PD x LGD x EAD (per client)."""
    return np.asarray(pd_) * lgd * np.asarray(ead)


def irb_capital_k(pd_, lgd: float = config.LGD, r: float = config.QRRE_R,
                  q: float = config.CONF_LEVEL, floor: float = config.PD_FLOOR) -> np.ndarray:
    """Basel IRB capital requirement K per unit of EAD for QRRE:

        K = LGD * [ N( (G(PD) + sqrt(R) * G(q)) / sqrt(1 - R) ) - PD ]

    N = standard normal cdf, G = its inverse, q = 99.9%. The term in N() is
    the PD conditional on a 1-in-1000-year systematic shock (Vasicek one-
    factor model); subtracting PD leaves only *unexpected* loss, because
    expected loss is covered by provisions, not capital."""
    p = np.clip(np.asarray(pd_, dtype=float), floor, 1 - 1e-12)
    cond_pd = norm.cdf((norm.ppf(p) + np.sqrt(r) * norm.ppf(q)) / np.sqrt(1 - r))
    return lgd * (cond_pd - p)


def risk_weighted_assets(k, ead) -> np.ndarray:
    """RWA = K x 12.5 x EAD  (12.5 = 1 / 8% minimum capital ratio)."""
    return np.asarray(k) * 12.5 * np.asarray(ead)


def assign_grade(pd_, scale=config.MASTER_SCALE) -> np.ndarray:
    """Map PDs to master-scale grades 1 (best) ... len(scale) (worst)."""
    return np.searchsorted(np.asarray(scale), np.asarray(pd_), side="left") + 1


def grade_labels(scale=config.MASTER_SCALE) -> list[str]:
    lows = [0.0] + list(scale[:-1])
    return [f"G{i + 1}: {lo:.0%}-{hi:.0%}" for i, (lo, hi) in enumerate(zip(lows, scale))]


def portfolio_view(pd_, y, limit, balance, lgd: float = config.LGD,
                   ccf: float = config.CCF) -> pd.DataFrame:
    """Client-level table with grade, EAD, EL, K and RWA."""
    ead = exposure_at_default(limit, balance, ccf)
    k = irb_capital_k(pd_, lgd)
    return pd.DataFrame({
        "pd": pd_, "default": np.asarray(y), "grade": assign_grade(pd_),
        "ead": ead, "el": expected_loss(pd_, lgd, ead), "k": k,
        "capital": k * ead, "rwa": risk_weighted_assets(k, ead),
        "realized_loss": np.asarray(y) * lgd * ead,
    })


def grade_summary(view: pd.DataFrame) -> pd.DataFrame:
    g = view.groupby("grade").agg(
        clients=("pd", "size"), mean_pd=("pd", "mean"), default_rate=("default", "mean"),
        defaults=("default", "sum"), ead=("ead", "sum"), el=("el", "sum"),
        capital=("capital", "sum"), rwa=("rwa", "sum"), realized_loss=("realized_loss", "sum"))
    g["share"] = g.clients / g.clients.sum()
    g["rw"] = g.rwa / g.ead                  # average risk weight
    return g
