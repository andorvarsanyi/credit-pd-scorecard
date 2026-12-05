# Data

`raw/default_of_credit_card_clients.csv` – 30,000 rows × 25 columns.

| | |
|---|---|
| **Name** | Default of Credit Card Clients |
| **Creator** | I-Cheng Yeh (Yeh & Lien, 2009, *Expert Systems with Applications* 36(2), 2473–2480) |
| **Repository** | UCI Machine Learning Repository, dataset id 350, [doi:10.24432/C55S3H](https://doi.org/10.24432/C55S3H) |
| **Licence** | Creative Commons Attribution 4.0 (CC BY 4.0) – redistribution with attribution is permitted |
| **SHA-256** | `4edce6da569b2c30788a85fd98a9bafb1a983e8ca1a7aac875dd7ff853cbd0bb` |

## How this file was produced

The official file is an Excel workbook (`default of credit card clients.xls`) inside a zip archive on the
UCI website. The CSV here has exactly the same rows, row order and column names as that workbook
(`ID`, `LIMIT_BAL`, `SEX`, `EDUCATION`, `MARRIAGE`, `AGE`, `PAY_0`, `PAY_2`…`PAY_6`,
`BILL_AMT1`…`BILL_AMT6`, `PAY_AMT1`…`PAY_AMT6`, `default payment next month`).

When the project was built, the UCI server could not be reached from the build environment, so the table
was rebuilt from the exact copy in the [imodels-data](https://github.com/csinva/imodels-data) GitHub
repository (`data_cleaned/credit_card_clean.csv`), in which the categorical columns are one-hot encoded.
`src/pdscore/data.py::_from_mirror` maps the dummies back to the original codes. The rebuilt file was
checked in three ways:

1. **Published statistics.** It reproduces every statistic published for the data: 30,000 clients, 6,636 defaults (22.12%), mean credit limit NT$167,484.32, mean September bill NT$51,223.33, and all category counts.
2. **Second, independent copy.** It was compared value by value with the `UCICreditCard` data set in the CRAN package *creditmodel*. The two copies agree on **every value except 1,113 negative bill amounts**, which that package altered (all in `BILL_AMT1`–`6`), **and 132 bill amounts** it left blank. Because our file matches the published means exactly, the discrepancies lie in the R copy. The check therefore confirms all other values independently but cannot confirm the negative bills, which rest on check 1.
3. **No missing values**, as in the original.

Source files used: `https://raw.githubusercontent.com/csinva/imodels-data/master/data_cleaned/credit_card_clean.csv` (mirror) and `https://raw.githubusercontent.com/cran/creditmodel/master/data/UCICreditCard.rda` (comparison copy). The transformation from the mirror back to the UCI layout is `src/pdscore/data.py::_from_mirror`. The official UCI DOI above remains the primary citation.

Run `python scripts/download_data.py` to rebuild the file yourself (it tries UCI first).

## Data dictionary

| Variable | Description | Type | Unit / values | Missing | Transformation by model | Financial interpretation |
|---|---|---|---|---|---|---|
| `ID` | Client identifier | key | 1–30,000 | none | **removed** (no information; would only add noise or leakage risk) | – |
| `LIMIT_BAL` | Credit limit incl. supplementary cards | numeric | NT$ | none | WoE bins (scorecard); signed log + standardize (logits, NN); raw (XGBoost) | Bank's own risk assessment at approval; higher limit = lower risk |
| `SEX` | Gender | nominal | 1 male, 2 female | none | **not used as input**; fairness analysis only | Protected characteristic |
| `EDUCATION` | Education | nominal | 1 graduate, 2 university, 3 high school, 4 other (0/5/6 merged) | none | WoE (scorecard); one-hot (others) | Socio-economic proxy |
| `MARRIAGE` | Marital status | nominal | 1 married, 2 single, 3 other (0 merged) | none | WoE; one-hot | Household situation |
| `AGE` | Age | numeric | years | none | WoE bins; signed log + standardize; raw | Life-cycle stage |
| `PAY_0`→`PAY_1`, `PAY_2`…`PAY_6` | Repayment status Sep…Apr 2005 | ordinal | −1 paid duly; 1…9 months delay; −2/0 undocumented | none | WoE per code (scorecard); numeric (others) | Delinquency history; strongest risk driver |
| `BILL_AMT1`…`6` | Bill statement amount Sep…Apr | numeric | NT$; negative = credit balance | none | WoE bins; signed log + standardize; raw | Outstanding balance / exposure |
| `PAY_AMT1`…`6` | Amount paid Sep…Apr | numeric | NT$ | none | WoE bins; signed log + standardize; raw | Repayment capacity and behavior |
| `default payment next month`→`DEFAULT` | Default on the October 2005 payment | binary | 1 = default | none | target | One-month payment default (not the Basel definition) |

The 10 engineered features (utilization, payment ratios, delinquency counts, balance trend) are defined in `src/pdscore/features.py`.

## Codebook

| Variable | Meaning |
|---|---|
| `LIMIT_BAL` | Credit limit in NT$, including supplementary cards |
| `SEX` | 1 = male, 2 = female |
| `EDUCATION` | 1 = graduate school, 2 = university, 3 = high school, 4 = others (0, 5, 6 undocumented) |
| `MARRIAGE` | 1 = married, 2 = single, 3 = others (0 undocumented) |
| `AGE` | Years |
| `PAY_0`, `PAY_2`…`PAY_6` | Repayment status Sep…Apr 2005: −1 paid duly, 1…8 months of delay, 9 = nine or more. Codes −2 and 0 are not defined in the UCI codebook; they are commonly read as "no consumption" and "revolving credit (minimum paid)" |
| `BILL_AMT1`…`6` | Bill statement amount Sep…Apr 2005 (NT$); negative = credit balance |
| `PAY_AMT1`…`6` | Amount paid Sep…Apr 2005 (NT$) |
| `default payment next month` | 1 = default on the October 2005 payment |

Cleaning (renaming `PAY_0` → `PAY_1`, merging undocumented codes) is done in code
(`pdscore.data.clean`), never in the file.
