"""Central configuration: paths, random seed, column groups and the
regulatory / business assumptions used throughout the project.

Every number that is an *assumption* (rather than something estimated from
the data) lives here, so that a reader can see and change them in one place.
"""
from pathlib import Path

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]          # repository root
DATA_RAW = ROOT / "data" / "raw" / "default_of_credit_card_clients.csv"
FIG_DIR = ROOT / "reports" / "figures"
TAB_DIR = ROOT / "reports" / "tables"

# --------------------------------------------------------------------------
# Reproducibility
# --------------------------------------------------------------------------
SEED = 42

# Train / validation / test shares. The 50/20/30 split follows the course
# guideline for projects that need hyper-parameter tuning.
SPLIT = (0.50, 0.20, 0.30)

# --------------------------------------------------------------------------
# Column groups (names after renaming in pdscore.data.clean)
# --------------------------------------------------------------------------
TARGET = "DEFAULT"
MONTHS = [1, 2, 3, 4, 5, 6]                 # 1 = September 2005 ... 6 = April 2005
PAY_STATUS = [f"PAY_{m}" for m in MONTHS]    # repayment status (ordinal)
BILL_AMT = [f"BILL_AMT{m}" for m in MONTHS]  # bill statement amount (NT$)
PAY_AMT = [f"PAY_AMT{m}" for m in MONTHS]    # amount paid (NT$)
DEMOGRAPHIC = ["SEX", "EDUCATION", "MARRIAGE", "AGE"]
RAW_FEATURES = ["LIMIT_BAL"] + DEMOGRAPHIC + PAY_STATUS + BILL_AMT + PAY_AMT

# SEX is a protected characteristic. It is excluded from every model as a
# modeling and fairness policy, in line with the principle of equal treatment
# of men and women in access to financial services (Council Directive
# 2004/113/EC). This is not a legal opinion on every possible use of gender.
# Section 13 of the notebook shows the effect on accuracy and on group fairness.
PROTECTED = ["SEX"]

# --------------------------------------------------------------------------
# Scorecard scaling (industry convention, see Siddiqi 2017, ch. 10)
#   score = OFFSET + FACTOR * ln(odds of being good)
#   600 points correspond to good:bad odds of 50:1 and every 20 points
#   double the odds ("points to double the odds", PDO).
# --------------------------------------------------------------------------
BASE_SCORE = 600
BASE_ODDS = 50
PDO = 20

# --------------------------------------------------------------------------
# Credit-risk parameters (ASSUMPTIONS - the data set contains no recoveries)
# --------------------------------------------------------------------------
LGD = 0.75            # loss given default for unsecured card debt
CCF = 0.50            # credit conversion factor applied to the undrawn limit
QRRE_R = 0.04         # Basel asset correlation for qualifying revolving retail
CONF_LEVEL = 0.999    # Basel IRB confidence level
PD_FLOOR = 0.001      # Basel III PD floor for QRRE revolvers (0.10%)

# Master scale: upper PD bound of each rating grade (grade 1 = best).
# Roughly geometric so that grades differ by a similar *relative* risk.
MASTER_SCALE = [0.03, 0.06, 0.10, 0.15, 0.25, 0.40, 0.60, 1.00]

# Misclassification cost ratio used for the cost-sensitive cut-off:
# accepting a client who then defaults costs COST_RATIO times as much as
# wrongly declining (or limiting) a client who would have repaid.
COST_RATIO = 5.0
