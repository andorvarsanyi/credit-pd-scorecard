# Beyond the Bank Scorecard?

**Machine learning, calibration, explainability and fairness in credit card probability-of-default models**

Andor Varsanyi · MSc Banking and Finance · ZHAW School of Management and Law

🌐 [See all my projects on my portfolio website](https://andorvarsanyi.github.io)

Python · scikit-learn · XGBoost · statsmodels · SHAP · credit risk · WoE/IV scorecard · calibration · fairness · Basel IRB · IFRS 9 · pytest/CI · LaTeX research paper

![Python](https://img.shields.io/badge/Python-3.11%2B-blue) ![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange) ![XGBoost](https://img.shields.io/badge/XGBoost-boosting-green) ![Tests](https://img.shields.io/badge/tests-pytest-brightgreen) ![Paper](https://img.shields.io/badge/paper-PDF-red)

### Quick Access

- 📄 **Research paper:** [**Read the full PDF (`paper/main.pdf`)**](paper/main.pdf) *(IMRAD, ZHAW thesis layout, 43 pages with appendix, 41 references)* · [LaTeX sources (`paper/`)](paper/)
- 🐍 **Python notebook:** [`notebooks/pd_scorecard.ipynb`](notebooks/pd_scorecard.ipynb) *(complete analysis, commented, executed with all outputs)*
- 📦 **Source code:** [`src/pdscore/`](src/pdscore/) *(scorecard, models, metrics, Basel module)* · [`tests/`](tests/) *(19 pytest tests, run via GitHub Actions)*
- 🧾 **Model card:** [`MODEL_CARD.md`](MODEL_CARD.md) *(intended use, data, limitations)*
- 📊 **Results and visuals:** [`reports/tables/`](reports/tables/) *(38 CSV tables)* · [`reports/figures/`](reports/figures/) *(35 charts)* · [`reports/results.json`](reports/results.json)
- 🗂 **Data:** [Data sources, license and data dictionary](data/README.md)
- 🔁 **Reproduce:** [How to run everything](#reproduce)

---

![Headline result](reports/figures/fig01_headline.png)

## Research question

Banks score retail borrowers with **Weight-of-Evidence (WoE) logistic-regression scorecards**. Academic studies report that machine learning ranks borrowers better, but they usually benchmark against a naive logistic regression. This project asks: **do XGBoost and a neural network beat a bank-style scorecard once discrimination, calibration, explainability, group fairness and financial consequences are all considered?** It builds on [Yeh & Lien (2009)](https://doi.org/10.1016/j.eswa.2007.12.020), who introduced the data, and on the benchmark studies of Lessmann et al. (2015) and Gunnarsson et al. (2021).

## Executive summary

| Test sample (n = 9,000) | WoE scorecard | Logit (raw, 22 inputs) | Logit L2 (same 32 features) | **XGBoost** | Neural network |
|---|---|---|---|---|---|
| AUC | 0.761 | 0.736 | 0.752 | **0.782** | 0.770 |
| Gini / accuracy ratio | 0.522 | 0.471 | 0.505 | **0.564** | 0.539 |
| Brier score | 0.1395 | 0.1450 | 0.1428 | **0.1349** | 0.1382 |
| Calibration slope (1 = ideal) | 0.937 | 0.958 | 0.944 | **0.985** | 0.888 |
| Beats scorecard on 10 alternative partitions | – | 0 / 10 | 0 / 10 | **10 / 10** | 9 / 10 |
| Illustrative expected loss (NT$ m) | 129.6 | 132.1 | 131.0 | 132.7 | 142.0 |
| Illustrative IRB capital (NT$ m) | 120.8 | 127.9 | 124.1 | **116.7** | 117.3 |
| Decision cost at 5:1 cost ratio | 0.583 | 0.611 | 0.591 | **0.557** | 0.579 |

1. **XGBoost is genuinely better at ranking**: +0.021 AUC over the scorecard (DeLong *p* < 0.001), better on every partition, and the best-calibrated model.
2. **Like-for-like, the scorecard holds up.** Given the *same 32 features*, a regularised logistic regression scores 0.752, below the scorecard (0.761). Adding features, binning them and boosting each add accuracy.
3. **XGBoost wins in identifiable segments.** Its largest gains come from clients with no delays and low utilisation, and from heavily delinquent, highly utilised clients whose risk the additive scorecard over-predicts by 12.8 pp. A likelihood-ratio test confirms this interaction (p ≈ 2×10⁻¹³).
4. **Discrimination ≠ calibration.** The neural network ranks better than the scorecard, but its PDs are too high on average.
5. **No model widens gender gaps.** Without using gender, all models approve women slightly more often than men; XGBoost's gaps equal the scorecard's.
6. **In money terms the differences are small.** Illustrative expected loss and capital differ by 2–4% between scorecard and XGBoost, while plausible LGD/CCF assumptions move expected loss between NT$40m and NT$243m.
7. **Explainability favours the scorecard.** SHAP explains XGBoost well, but with correlated inputs it can produce counter-intuitive reason codes.

**Recommendation:** use gradient boosting as a **challenger model** and as a source of new scorecard characteristics. Replacing the scorecard is a governance and cost-benefit decision that accuracy alone doesn't settle.

<table>
<tr>
<td><img src="reports/figures/fig33_where_xgb_wins.png" width="100%"><br><sub>Where XGBoost outperforms the scorecard (segment calibration gaps and share of log-loss gain)</sub></td>
<td><img src="reports/figures/fig31_interaction_heatmap.png" width="100%"><br><sub>Delinquency × utilisation: observed default rates and what an additive model misses</sub></td>
</tr>
<tr>
<td><img src="reports/figures/fig32_calibration_slope.png" width="100%"><br><sub>Calibration-in-the-large, calibration slope (bootstrap CIs) and Brier reliability</sub></td>
<td><img src="reports/figures/fig35_fairness_gender.png" width="100%"><br><sub>Group fairness by gender at the cost-optimal cut-off</sub></td>
</tr>
<tr>
<td><img src="reports/figures/fig09_woe_bins.png" width="100%"><br><sub>Scorecard coarse classes and WoE</sub></td>
<td><img src="reports/figures/fig22_reason_codes.png" width="100%"><br><sub>One decision explained: scorecard points vs. SHAP</sub></td>
</tr>
</table>

## Data

*Default of Credit Card Clients*, I-C. Yeh, UCI Machine Learning Repository, [doi:10.24432/C55S3H](https://doi.org/10.24432/C55S3H), CC BY 4.0. It covers 30,000 Taiwanese card holders observed April–September 2005; the target is a missed payment in October 2005 (22.1% default). See [`data/README.md`](data/README.md) for provenance, the verification steps and the data dictionary.

## Methodology (summary)

* **Split:** 50% train / 20% validation / 30% test, stratified. Every model is tuned on **validation log loss** (a proper scoring rule), and the test sample is used once.
* **Information sets:** all models except the raw logit use the same 32 candidates: 22 raw inputs (gender excluded) plus 10 behavioral features. Nominal variables are one-hot encoded for XGBoost, the network and the L2 logit. An integer-coding sensitivity check gives the same AUC (0.7818 vs 0.7821).
* **Scorecard from scratch:** monotonic coarse classing, WoE/IV, correlation filter (threshold tuned), BIC forward selection, sign constraints, points scaling (600 points at 50:1 odds, 20 points to double the odds), reason codes.
* **Evaluation:** AUC, Gini, KS and average precision; DeLong tests and paired bootstrap CIs of AUC *differences*; Brier score and its Murphy decomposition; calibration intercept/slope with bootstrap CIs; Hosmer–Lemeshow; Jeffreys grade back-tests. The Sorting Smoothing Method of Yeh & Lien is replicated, with a caution that its R² is inflated.
* **Explainability:** exact TreeSHAP, and a segment analysis of where XGBoost gains.
* **Fairness:** by gender: approval rates, error rates (FPR/TPR), predictive parity and calibration within groups.
* **Illustrative financial analysis:** master scale; EAD with CCF; EL = PD × LGD × EAD; the Basel QRRE capital formula; IFRS 9-inspired staging; cost-sensitive cut-offs.
* **Robustness:** 10 alternative (overlapping) random partitions, plus scorecard selection stability.

## Limitations, stated up front

* **Not regulatory estimates.** The target is a *one-month* payment default, not a 12-month PD under the Basel default definition. LGD (75%) and CCF (50%) are assumptions, and QRRE eligibility can't be established from these data. The Basel and IFRS 9 parts show the *mechanics* only.
* **IFRS 9 staging uses only the 30/90 days-past-due rebuttable presumptions**: no origination risk, lifetime PDs, scenarios or discounting.
* **One cohort and one outcome month**, so there is no out-of-time validation. The 10 partitions are correlated, not independent replications.
* **Single 50/20/30 split** (as in the course guidelines). Nested cross-validation would use the data more efficiently.
* **Fairness covers gender only.** Excluding gender is a modelling and fairness policy, not a legal conclusion.

See the [model card](MODEL_CARD.md) for intended and inappropriate uses.

## Repository structure

```
credit-pd-scorecard/
├── data/raw/default_of_credit_card_clients.csv   # 30,000 clients (UCI, CC BY 4.0)
├── data/README.md                                # provenance, verification, data dictionary
├── notebooks/pd_scorecard.ipynb                  # full analysis, commented and executed
├── src/pdscore/                                  # config, data, features, woe, scorecard,
│                                                 # models, metrics, basel, plotting
├── scripts/download_data.py                      # rebuild the data from UCI
├── scripts/make_paper_macros.py                  # results -> LaTeX numbers for the paper
├── reports/figures/  (35 PNG)   reports/tables/  (38 CSV)   reports/results.json
├── paper/main.pdf                                # compiled paper (ZHAW thesis template)
├── paper/main.tex, preamble.tex                  # LaTeX entry point and settings
├── paper/Front/ Chapters/ Appendices/            # title page, abstract, chapters 1-7, appendix
├── paper/references.bib, results_macros.tex (generated), MastersDoctoralThesis.cls
├── tests/                                        # unit tests + checks that paper/README match results
├── MODEL_CARD.md
├── .github/workflows/ci.yml                      # tests + quick notebook run on every push
└── requirements.txt
```

## Reproduce

```bash
git clone https://github.com/andorvarsanyi/credit-pd-scorecard.git
cd credit-pd-scorecard
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest -q
jupyter nbconvert --to notebook --execute --inplace notebooks/pd_scorecard.ipynb   # ~4 min, deterministic
cd paper && latexmk -pdf main.tex                      # rebuild the paper (needs a TeX distribution with biber)
```

Set `PD_QUICK=1` for a fast smoke run (fewer tuning rounds), as used in CI.

## Paper template

The paper uses the [ZHAW thesis template](https://github.com/matteodelucchi/ZHAW_thesis-template) by Matteo Delucchi, based on the *Masters/Doctoral Thesis* LaTeX template by Vel and Steve Gunn (CC BY-NC-SA 3.0). It can also be opened in Overleaf (New project, Import from GitHub, main document `paper/main.tex`, compiler pdfLaTeX).

## Author

**Andor Varsanyi** · Banking and Finance MSc · School of Management and Law, ZHAW Zurich University of Applied Sciences

Code: MIT license. Data: CC BY 4.0 (UCI).
