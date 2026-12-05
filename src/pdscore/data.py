"""Data sourcing, validation and cleaning.

The data set is "Default of Credit Card Clients" (Yeh & Lien, 2009),
UCI Machine Learning Repository, id 350, doi:10.24432/C55S3H, license
CC BY 4.0. It describes 30,000 credit card holders of a Taiwanese bank,
observed from April to September 2005, and whether they defaulted on
their payment in October 2005.

A copy of the file is committed under ``data/raw``. ``download_raw`` shows
how it was obtained and can rebuild it from scratch.
"""
from __future__ import annotations

import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from . import config

UCI_URL = ("https://archive.ics.uci.edu/static/public/350/"
           "default+of+credit+card+clients.zip")
# Fallback mirror: an exact, one-hot-encoded copy of the UCI file kept in the
# imodels-data repository on GitHub (row order identical to the original).
MIRROR_URL = ("https://raw.githubusercontent.com/csinva/imodels-data/"
              "master/data_cleaned/credit_card_clean.csv")

SHA256 = "4edce6da569b2c30788a85fd98a9bafb1a983e8ca1a7aac875dd7ff853cbd0bb"

# Statistics published on the UCI page / in Yeh & Lien (2009); used to check
# that any copy of the file is the genuine, unmodified data.
EXPECTED = {"rows": 30_000, "defaults": 6_636,
            "limit_bal_mean": 167_484.3227, "bill_amt1_mean": 51_223.3309}

UCI_COLUMNS = (["ID", "LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE",
                "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
               + [f"BILL_AMT{i}" for i in range(1, 7)]
               + [f"PAY_AMT{i}" for i in range(1, 7)]
               + ["default payment next month"])


# ---------------------------------------------------------------------------
# Download (only needed to rebuild data/raw from scratch)
# ---------------------------------------------------------------------------
def _from_uci() -> pd.DataFrame:
    """Download the official .xls file from UCI (needs the ``xlrd`` package)."""
    with urllib.request.urlopen(UCI_URL, timeout=60) as r:
        z = zipfile.ZipFile(io.BytesIO(r.read()))
    xls = [n for n in z.namelist() if n.endswith(".xls")][0]
    # The first spreadsheet row holds the generic names X1..X23, the second
    # row the descriptive names - hence header=1.
    return pd.read_excel(z.open(xls), header=1)[UCI_COLUMNS]


def _from_mirror() -> pd.DataFrame:
    """Rebuild the UCI layout from the one-hot-encoded GitHub mirror."""
    a = pd.read_csv(MIRROR_URL)
    out = pd.DataFrame({"ID": np.arange(1, len(a) + 1)})
    out["LIMIT_BAL"] = a["limit_bal"].astype("int64")
    for v in ["sex", "education", "marriage"]:
        dummies = [c for c in a.columns if c.startswith(v + ":")]
        out[v.upper()] = a[dummies].idxmax(axis=1).str.split(":").str[1].astype(int)
    out["AGE"] = a["age"].astype(int)
    for c in ["pay_0", "pay_2", "pay_3", "pay_4", "pay_5", "pay_6"]:
        out[c.upper()] = a[c].astype(int)
    for i in range(1, 7):
        out[f"BILL_AMT{i}"] = a[f"bill_amt{i}"].astype("int64")
    for i in range(1, 7):
        out[f"PAY_AMT{i}"] = a[f"pay_amt{i}"].astype("int64")
    out["default payment next month"] = a["default.payment.next.month"].astype(int)
    return out[UCI_COLUMNS]


def download_raw(path: Path = config.DATA_RAW) -> Path:
    """Download the data (UCI first, GitHub mirror as fallback), check it
    against the published statistics and write it to ``path`` as CSV."""
    try:
        df = _from_uci()
        source = "UCI"
    except Exception as exc:  # network blocked, xlrd missing, ...
        print(f"UCI download failed ({exc!r}); using GitHub mirror")
        df = _from_mirror()
        source = "mirror"
    validate_raw(df)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"Saved {len(df):,} rows from {source} to {path}")
    return path


# ---------------------------------------------------------------------------
# Loading, validation, cleaning
# ---------------------------------------------------------------------------
def sha256(path: Path = config.DATA_RAW) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_raw(df: pd.DataFrame) -> None:
    """Raise if the data differ from the published UCI statistics."""
    assert list(df.columns) == UCI_COLUMNS, "unexpected columns"
    assert len(df) == EXPECTED["rows"], "unexpected number of rows"
    assert int(df["default payment next month"].sum()) == EXPECTED["defaults"]
    assert abs(df["LIMIT_BAL"].mean() - EXPECTED["limit_bal_mean"]) < 1e-3
    assert abs(df["BILL_AMT1"].mean() - EXPECTED["bill_amt1_mean"]) < 1e-3
    assert df.isna().sum().sum() == 0, "the original file has no missing values"


def load_raw(path: Path = config.DATA_RAW) -> pd.DataFrame:
    """Read the committed CSV and validate it."""
    df = pd.read_csv(path)
    validate_raw(df)
    return df


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Rename and re-code variables. Every change is documented here and in
    Section 2 of the paper so that the results can be replicated.

    1. ``PAY_0`` -> ``PAY_1`` so that all monthly variables share the index
       1 (= September 2005) ... 6 (= April 2005).
    2. ``default payment next month`` -> ``DEFAULT``.
    3. EDUCATION codes 0, 5 and 6 are undocumented / "unknown" in the UCI
       codebook; they are merged into 4 ("others").
    4. MARRIAGE code 0 is undocumented; it is merged into 3 ("others").
    5. ``ID`` is kept as the index (it carries no information).
    No values are missing, so no imputation is necessary.
    """
    df = raw.rename(columns={"PAY_0": "PAY_1",
                             "default payment next month": config.TARGET})
    df = df.set_index("ID")
    df["EDUCATION"] = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    df["MARRIAGE"] = df["MARRIAGE"].replace({0: 3})
    return df


def load_clean() -> pd.DataFrame:
    return clean(load_raw())


# Human-readable labels for plots and tables
LABELS = {
    "SEX": {1: "Male", 2: "Female"},
    "EDUCATION": {1: "Graduate school", 2: "University", 3: "High school", 4: "Other/unknown"},
    "MARRIAGE": {1: "Married", 2: "Single", 3: "Other"},
    "PAY": {-2: "No consumption", -1: "Paid in full", 0: "Revolving",
            1: "1 month late", 2: "2 months late", 3: "3 months late"},
}
