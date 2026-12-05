# Model card: credit card PD models (WoE scorecard and XGBoost challenger)

*Research and portfolio project. Not a production credit model.*

## Model details

| | WoE scorecard (champion) | XGBoost (challenger) |
|---|---|---|
| Type | Logistic regression on Weight-of-Evidence-binned characteristics, scaled to points | Gradient-boosted decision trees (98 trees, depth 5) |
| Inputs | 9 characteristics selected from 32 candidates (repayment status, delinquency count, limit, payments, utilization, balance trend) | 32 features (22 raw, 10 engineered); nominal variables one-hot encoded (37 columns) |
| Output | PD for the next month; integer score (600 points = odds 50:1, PDO 20) | PD for the next month |
| Explanation | Points table; reason codes = largest point shortfalls | Exact TreeSHAP values per client |
| Code | `src/pdscore/woe.py`, `scorecard.py` | `src/pdscore/models.py` |

Other models in the study, used only as benchmarks: logistic regression on 22 raw inputs, L2-regularized logistic regression on the 32 features, and a multilayer perceptron.

## Intended use

* Teaching and demonstrating the PD-model development workflow: binning, WoE/IV, selection, scaling, validation, explainability and fairness checks.
* Comparing model families on discrimination, calibration, explainability and fairness on a public data set.

## Out-of-scope and inappropriate uses

* **Any real lending, limit, pricing or collection decision.** The data come from one Taiwanese bank in 2005, during a credit card debt crisis.
* **Regulatory capital (Basel IRB) or IFRS 9 provisions.** The target is a one-month payment default, not a 12-month PD under the regulatory default definition. LGD and CCF are assumed, and no long-run calibration or margin of conservatism has been applied.
* Populations, products or periods other than those in the data.

## Training and evaluation data

* *Default of Credit Card Clients* (UCI id 350, doi:10.24432/C55S3H, CC BY 4.0): 30,000 clients, behavior April–September 2005, default in October 2005 (22.1%).
* Stratified split: 50% training / 20% validation (hyper-parameters, chosen on log loss) / 30% test (used once).
* Gender is excluded from all inputs. Its effect is examined separately.

## Performance (test sample, n = 9,000)

| Metric | Scorecard | XGBoost |
|---|---|---|
| AUC (95% bootstrap CI) | 0.761 [0.749, 0.774] | 0.782 [0.770, 0.794] |
| Brier score | 0.1395 | 0.1349 |
| Calibration slope (95% CI) | 0.937 [0.883, 0.986] | 0.985 [0.926, 1.034] |
| Calibration-in-the-large | +0.004 | +0.007 |
| Mean AUC over 10 alternative partitions | 0.768 | 0.785 |

All numbers are reproduced by `notebooks/pd_scorecard.ipynb` and stored in `reports/`.

## Fairness considerations

* Excluding gender does not equalise outcomes. At the cost-optimal cut-off, both models approve women about 2.3–2.4 pp more often than men, wrongly decline fewer good female clients (−1.6 pp), and are slightly conservative for women and lenient for men in calibration. Women's observed default rate is lower (21.0% vs 23.9%).
* XGBoost does not widen these gaps relative to the scorecard.
* Other protected characteristics, proxies and intersectional effects were not analyzed. Fairness criteria can conflict when base rates differ (Kleinberg et al., 2017), so choosing a criterion is a policy decision.

## Known limitations

* No out-of-time validation: one cohort and one outcome month.
* The scorecard's exact composition varies across partitions. Five characteristics are always selected and the rest rotate, so post-selection p-values overstate certainty.
* SHAP attributions can be counter-intuitive when inputs are correlated (see Figure 22).
* The neural network benchmark over-predicts PDs on average (calibration-in-the-large −0.12).
* The data contain known inconsistencies, for example clients with no balance recorded as late.

## Monitoring that a production version would need

* Monthly population stability (PSI) of scores and characteristics, and default rates by grade (Jeffreys or binomial tests).
* Discrimination (AUC/Gini) and calibration (calibration-in-the-large, slope) on new cohorts.
* Fairness metrics by group, override rates and reason-code distributions.
* Periodic independent validation and recalibration to a long-run average default rate.
