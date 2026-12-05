"""Behavioral features in the style used by bank behavior scorecards.

All features are computed row by row from information available at the
end of September 2005, so nothing leaks from the outcome month.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import BILL_AMT, PAY_AMT, PAY_STATUS

ENGINEERED = ["UTIL_1", "UTIL_AVG", "UTIL_MAX", "PAY_RATIO_1", "PAY_RATIO_AVG",
              "N_DELINQ", "MAX_DELINQ", "N_PAID_FULL", "BILL_TREND", "AVG_PAY_LIMIT"]

DESCRIPTIONS = {
    "UTIL_1": "Utilization in Sep-2005: BILL_AMT1 / LIMIT_BAL",
    "UTIL_AVG": "Average utilization Apr-Sep 2005",
    "UTIL_MAX": "Maximum monthly utilization Apr-Sep 2005",
    "PAY_RATIO_1": "Payment made in Sep-2005 / bill of Aug-2005 (capped at 1)",
    "PAY_RATIO_AVG": "Average payment ratio over the five bill-payment pairs",
    "N_DELINQ": "Number of months (of 6) with a payment delay",
    "MAX_DELINQ": "Worst repayment status over the 6 months",
    "N_PAID_FULL": "Number of months (of 6) paid in full (status -1)",
    "BILL_TREND": "(BILL_AMT1 - BILL_AMT6) / LIMIT_BAL: change in balance",
    "AVG_PAY_LIMIT": "Average monthly payment / LIMIT_BAL",
}


def _payment_ratio(paid: pd.Series, bill: pd.Series) -> pd.Series:
    """Share of the previous bill that was paid. If nothing was owed
    (bill <= 0) the client is treated as having paid in full (ratio = 1).
    Ratios are capped at 1 because over-payments carry no extra information."""
    ratio = paid / bill.where(bill > 0)
    return ratio.fillna(1.0).clip(0, 1)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``df`` with the engineered features appended."""
    out = df.copy()
    limit = out["LIMIT_BAL"].astype(float)
    bills = out[BILL_AMT].astype(float)
    pays = out[PAY_AMT].astype(float)
    status = out[PAY_STATUS]

    util = bills.div(limit, axis=0)
    out["UTIL_1"] = util["BILL_AMT1"]
    out["UTIL_AVG"] = util.mean(axis=1)
    out["UTIL_MAX"] = util.max(axis=1)

    # PAY_AMT_m is the payment made in month m; it settles the bill issued
    # one month earlier, BILL_AMT_{m+1}  (index 1 = Sep, 2 = Aug, ...).
    ratios = pd.concat([_payment_ratio(pays[f"PAY_AMT{m}"], bills[f"BILL_AMT{m + 1}"])
                        for m in range(1, 6)], axis=1)
    out["PAY_RATIO_1"] = ratios.iloc[:, 0]
    out["PAY_RATIO_AVG"] = ratios.mean(axis=1)

    out["N_DELINQ"] = (status >= 1).sum(axis=1)
    out["MAX_DELINQ"] = status.max(axis=1)
    out["N_PAID_FULL"] = (status == -1).sum(axis=1)
    out["BILL_TREND"] = (bills["BILL_AMT1"] - bills["BILL_AMT6"]) / limit
    out["AVG_PAY_LIMIT"] = pays.mean(axis=1) / limit
    return out


def signed_log(x: np.ndarray | pd.DataFrame):
    """sign(x) * log(1 + |x|): compresses the heavy right tail of NT$ amounts
    while keeping negative bill amounts (credit balances) negative."""
    return np.sign(x) * np.log1p(np.abs(x))
