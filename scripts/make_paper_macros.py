"""Write paper/results_macros.tex from reports/results.json and reports/tables.

Every number in the paper that comes from the analysis is a LaTeX macro defined
here, so the paper cannot drift from the code: re-run the notebook, then
re-compile the paper. tests/test_results.py checks the macros against the
result files.

Usage (from the repository root):  python scripts/make_paper_macros.py
"""
import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = json.loads((ROOT / "reports" / "results.json").read_text())
T = ROOT / "reports" / "tables"

KEYS = {"woe": "WoE scorecard", "logit": "Logit (raw)", "logitl2": "Logit L2 (32)",
        "xgboost": "XGBoost", "neural": "Neural network"}
TAG = {"woe": "Sc", "logit": "Raw", "logitl2": "Ltwo", "xgboost": "Xgb", "neural": "Nn"}


def f(x, d=3, sign=False):
    return f"{x:+.{d}f}" if sign else f"{x:.{d}f}"


def pct(x, d=1, sign=False):
    s = f"{x * 100:+.{d}f}" if sign else f"{x * 100:.{d}f}"
    return s + r"\%"


def pp(x, d=1):
    """A difference of two rates, in percentage points."""
    return f"{x * 100:+.{d}f}" + r"\,pp"


def build() -> dict:
    M = {}
    perf = pd.read_csv(T / "test_performance.csv", index_col=0)
    ci = pd.read_csv(T / "bootstrap_ci.csv", index_col=0)
    dl = pd.read_csv(T / "delong_tests.csv", index_col=0)
    ssm = pd.read_csv(T / "ssm_regression.csv", index_col=0)
    cal = pd.read_csv(T / "calibration_intercept_slope.csv", index_col=0)
    port = pd.read_csv(T / "portfolio_el_capital.csv", index_col=0)
    cost = pd.read_csv(T / "cost_sensitive_cutoffs.csv")
    c5 = cost[cost.ratio == 5].set_index("model")
    for k, m in KEYS.items():
        t = TAG[k]
        p = perf.loc[m]
        M[f"auc{t}"] = f(p.AUC); M[f"gini{t}"] = f(p.Gini); M[f"ks{t}"] = f(p.KS)
        M[f"ap{t}"] = f(p.AP); M[f"brier{t}"] = f(p.Brier, 4); M[f"logloss{t}"] = f(p.LogLoss, 4)
        M[f"ece{t}"] = f(p.ECE); M[f"meanpd{t}"] = pct(p.MeanPD); M[f"hl{t}"] = f(p["HL stat"], 1)
        M[f"hlp{t}"] = "<0.001" if p["HL p"] < 0.001 else f(p["HL p"])
        M[f"auctrain{t}"] = f(p["AUC train"]); M[f"aucval{t}"] = f(p["AUC val"])
        M[f"aucci{t}"] = f"[{ci.loc[m, 'AUC_low']:.3f}, {ci.loc[m, 'AUC_high']:.3f}]"
        M[f"ssmr{t}"] = f(ssm.loc[m, "R2"]); M[f"ssma{t}"] = f(ssm.loc[m, "intercept"], 3, True)
        M[f"ssmb{t}"] = f(ssm.loc[m, "slope"])
        M[f"citl{t}"] = f(cal.loc[m, "CITL"], 3, True)
        M[f"citlci{t}"] = f"[{cal.loc[m, 'CITL_low']:+.3f}, {cal.loc[m, 'CITL_high']:+.3f}]"
        M[f"slope{t}"] = f(cal.loc[m, "slope"])
        M[f"slopeci{t}"] = f"[{cal.loc[m, 'slope_low']:.3f}, {cal.loc[m, 'slope_high']:.3f}]"
        M[f"rel{t}"] = f(cal.loc[m, "reliability"] * 1000, 2); M[f"res{t}"] = f(cal.loc[m, "resolution"], 4)
        M[f"el{t}"] = f(port.loc[m, "Expected loss"], 1); M[f"cap{t}"] = f(port.loc[m, "IRB capital K·EAD"], 1)
        M[f"rwa{t}"] = f"{port.loc[m, 'RWA']:,.0f}"; M[f"rwad{t}"] = f"{port.loc[m, 'RWA density'] * 100:.0f}\\%"
        M[f"costfive{t}"] = f(c5.loc[m, "cost"]); M[f"thrfive{t}"] = f(c5.loc[m, "threshold"])
        M[f"flagfive{t}"] = pct(c5.loc[m, "flagged"], 0)
        M[f"robauc{t}"] = f(R["robust_auc_mean"][m]); M[f"robsd{t}"] = f(R["robust_auc_std"][m])
        if k != "woe":
            M[f"dl{t}"] = f(dl.loc[m, "diff"], 3, True); M[f"dlz{t}"] = f(dl.loc[m, "z"], 1)
            M[f"dlp{t}"] = "<0.001" if dl.loc[m, "p_value"] < 0.001 else f(dl.loc[m, "p_value"])
            M[f"robdiff{t}"] = f(R["robust_diff_mean"][m], 3, True)
            M[f"robmed{t}"] = f(R["robust_diff_median"][m], 3, True)
            M[f"robdsd{t}"] = f(R["robust_diff_std"][m], 3)
            M[f"robrange{t}"] = f"[{R['robust_diff_min'][m]:+.3f}, {R['robust_diff_max'][m]:+.3f}]"
            M[f"robwins{t}"] = str(R["robust_wins"][m])
    M["eadTotal"] = f(port.iloc[0]["EAD"], 1); M["realLoss"] = f(port.iloc[0]["Realised loss"], 1)
    M["elDiffXgbSc"] = pct(port.loc["XGBoost", "Expected loss"] / port.loc["WoE scorecard", "Expected loss"] - 1, 1, True)
    M["capDiffXgbSc"] = pct(port.loc["XGBoost", "IRB capital K·EAD"] / port.loc["WoE scorecard", "IRB capital K·EAD"] - 1, 1, True)
    M["costDiffXgbSc"] = pct(c5.loc["XGBoost", "cost"] / c5.loc["WoE scorecard", "cost"] - 1, 1, True)
    M["acceptAll"] = f(c5.iloc[0]["accept_all"])
    piv = cost.pivot(index="ratio", columns="model", values="cost")
    M["xgbCheapestRatios"] = str(int((piv.idxmin(axis=1) == "XGBoost").sum()))
    rel = piv["XGBoost"] / piv["WoE scorecard"] - 1
    M["xgbCostRelMin"] = pct(rel.max(), 1, True); M["xgbCostRelMax"] = pct(rel.min(), 1, True)
    M["elSensLow"] = f"{R['el_sensitivity_range'][0]:.0f}"; M["elSensHigh"] = f"{R['el_sensitivity_range'][1]:.0f}"
    M["elSensFactor"] = f"{R['el_sensitivity_range'][1] / R['el_sensitivity_range'][0]:.0f}"
    # scorecard / tuning
    M["scMaxCorr"] = f(R["scorecard_params"]["max_corr"], 1); M["scMaxBins"] = str(R["scorecard_params"]["max_bins"])
    M["scNvars"] = str(R["scorecard_n_vars"]); M["scMaxVif"] = f(R["scorecard_max_vif"], 1)
    M["scoreMin"] = f"{R['score_range_test'][0]:.0f}"; M["scoreMax"] = f"{R['score_range_test'][1]:.0f}"
    M["logitC"] = f"{R['logit_l2_C']:g}"
    xp = R["xgb_params"]
    M["xgbDepth"] = str(xp["max_depth"]); M["xgbEta"] = f"{xp['learning_rate']:g}"; M["xgbMcw"] = f"{xp['min_child_weight']:g}"
    M["xgbSub"] = f"{xp['subsample']:g}"; M["xgbCol"] = f"{xp['colsample_bytree']:g}"; M["xgbLambda"] = f"{xp['reg_lambda']:g}"
    M["xgbGamma"] = f"{xp['gamma']:g}"; M["xgbTrees"] = str(xp["n_trees"])
    npar = R["nn_params"]
    M["nnLayers"] = "(" + ", ".join(str(v) for v in npar["hidden_layer_sizes"]) + ")"
    M["nnAlpha"] = f"{npar['alpha']:g}"; M["nnLr"] = f"{npar['learning_rate_init']:g}"; M["nnBatch"] = str(npar["batch_size"])
    xl = pd.read_csv(T / "xgb_random_search.csv"); M["xgbValLoss"] = f(xl.val_logloss.min(), 4)
    M["xgbTopTenSpread"] = f(xl.val_logloss.iloc[9] - xl.val_logloss.iloc[0], 4)
    nl = pd.read_csv(T / "mlp_random_search.csv"); M["nnValLoss"] = f(nl.val_logloss.min(), 4)
    M["nnEpochs"] = str(int(nl.epochs.iloc[0]))
    sg = pd.read_csv(T / "scorecard_tuning.csv"); M["scValLoss"] = f(sg.val_logloss.min(), 4)
    M["scValLossLowCorr"] = f(sg[sg.max_corr <= 0.7].val_logloss.min(), 3)
    lg = pd.read_csv(T / "logit_l2_tuning.csv"); M["ltwoValLoss"] = f(lg.val_logloss.min(), 4)
    enc = R["encoding_sensitivity"]; M["encOneHot"] = f(enc["one-hot (used)"], 4); M["encInt"] = f(enc["integer codes"], 4)
    # data / EDA
    M["interChi"] = f(R["interaction_lr"]["stat"], 1); M["interDf"] = str(R["interaction_lr"]["df"])
    M["interP"] = f"{R['interaction_lr']['p']:.0e}".replace("e-", r"\times10^{-") + "}"
    ut = pd.read_csv(T / "utilization_bands.csv", index_col=0)
    M["utilLow"] = pct(ut.default_rate.iloc[1], 1); M["utilOver"] = pct(ut.default_rate.iloc[-1], 1)
    M["utilNone"] = pct(ut.default_rate.iloc[0], 1); M["utilNoneLate"] = pct(ut.share_late_sep.iloc[0], 0)
    tr = pd.read_csv(T / "repayment_trajectories.csv", index_col=0)
    for name, key in [("Never late", "Never"), ("Improving", "Impr"), ("Persistently late", "Pers"), ("Worsening", "Wors")]:
        M[f"traj{key}"] = pct(tr.loc[name, "default_rate"], 1)
        if name != "Never late":
            M[f"traj{key}Cur"] = pct(tr.loc[name, "default_rate_if_current_in_sep"], 1)
    # explainability, segments
    th = R["theme_importance"]
    M["themeRepSc"] = pct(th["scorecard"]["Repayment status"], 0); M["themeRepXgb"] = pct(th["xgboost"]["Repayment status"], 0)
    M["themeBalSc"] = pct(th["scorecard"]["Balances & utilization"], 0); M["themeBalXgb"] = pct(th["xgboost"]["Balances & utilization"], 0)
    M["pdCorr"] = f(R["pd_corr_sc_xgb"], 2); M["gradeSame"] = pct(R["grade_agreement_exact"], 0)
    M["gradeAdj"] = pct(R["grade_agreement_within1"], 0)
    st = R["segment_top_gain"]
    M["segOneShare"] = pct(st[0]["share"], 0); M["segTwoShare"] = pct(st[1]["share"], 0); M["segThreeShare"] = pct(st[2]["share"], 0)
    M["segGapSc"] = f(R["segment_mean_abs_gap"]["scorecard"], 1); M["segGapXgb"] = f(R["segment_mean_abs_gap"]["xgboost"], 1)
    seg = pd.read_csv(T / "segment_comparison.csv")
    hi = seg[(seg.d == "4–6") & (seg.u == "≥ 80%")].iloc[0]
    M["segHighGapSc"] = f(hi.gap_sc_pp, 1, True); M["segHighGapXgb"] = f(hi.gap_xgb_pp, 1, True)
    # selection stability
    ss = R["selection_stability"]
    M["selAlways"] = str(len(ss["always_selected"])); M["selDistinct"] = str(ss["n_distinct_vars"])
    M["selMainShare"] = pct(ss["main_vars_selected_share"], 0)
    # fairness
    fg = R["fairness_gaps"]; fb = R["fairness_by_gender"]
    for k in ["woe", "xgboost"]:
        t = TAG[k]; m = KEYS[k]
        M[f"fairAppr{t}"] = pp(fg[m]["approval_rate"])
        M[f"fairFpr{t}"] = pp(fg[m]["FPR (good clients declined)"])
        M[f"fairPpv{t}"] = pp(fg[m]["default rate among approved"])
        M[f"fairCalF{t}"] = pp(fb[m]["Female"]["mean_pd"] - fb[m]["Female"]["default_rate"])
        M[f"fairCalM{t}"] = pp(fb[m]["Male"]["mean_pd"] - fb[m]["Male"]["default_rate"])
    M["drFemale"] = pct(fb["XGBoost"]["Female"]["default_rate"], 1); M["drMale"] = pct(fb["XGBoost"]["Male"]["default_rate"], 1)
    M["sexIv"] = f(R["sex_iv"], 3); M["sexAucXgb"] = f(R["sex_auc_diff"]["XGBoost"], 4, True)
    # IFRS 9 stages
    stg = pd.read_csv(T / "ifrs9_stages.csv", index_col=0)
    for i, s in enumerate(["One", "Two", "Three"]):
        M[f"stage{s}Share"] = pct(stg.share.iloc[i], 1); M[f"stage{s}Dr"] = pct(stg.default_rate.iloc[i], 1)
        M[f"stage{s}N"] = f"{int(stg.clients.iloc[i]):,}"
        M[f"stage{s}PdSc"] = pct(stg.mean_pd_scorecard.iloc[i], 1); M[f"stage{s}PdXgb"] = pct(stg.mean_pd_xgboost.iloc[i], 1)
    M["psiSc"] = f(R["psi"]["scorecard"], 3); M["psiXgb"] = f(R["psi"]["xgboost"], 3)
    M["runtime"] = f"{R['runtime_minutes']:.0f}"

    # ---- version 3 additions (response to the second review)
    nr = R["nn_recal"]
    M["nnRecalMeanPd"] = pct(nr["mean_pd"]); M["nnRecalCitl"] = f(nr["citl"], 3, True); M["nnRecalSlope"] = f(nr["slope"])
    M["nnRecalEl"] = f(nr["el"], 1); M["nnRecalCap"] = f(nr["capital"], 1)
    M["nnRecalCalF"] = pp(nr["cal_gap_female"]); M["nnRecalCalM"] = pp(nr["cal_gap_male"]); M["nnRecalAppr"] = pp(nr["approval_gap"])
    ew = R["ead_weighted"]
    M["eadWDr"] = pct(ew["XGBoost"]["ead_w_dr"]); M["eadWPdSc"] = pct(ew["WoE scorecard"]["ead_w_pd"])
    M["eadWPdXgb"] = pct(ew["XGBoost"]["ead_w_pd"])
    M["eadQfiveGapSc"] = pp(R["ead_band_gap_sc"]["Q5 (largest)"]); M["eadQfiveGapXgb"] = pp(R["ead_band_gap_xgb"]["Q5 (largest)"])
    rl = port.iloc[0]["Realised loss"]
    M["elShortSc"] = pct(port.loc["WoE scorecard", "Expected loss"] / rl - 1, 1, True)
    M["elShortXgb"] = pct(port.loc["XGBoost", "Expected loss"] / rl - 1, 1, True)
    M["elShortRaw"] = pct(port.loc["Logit (raw)", "Expected loss"] / rl - 1, 1, True)
    M["elShortLtwo"] = pct(port.loc["Logit L2 (32)", "Expected loss"] / rl - 1, 1, True)
    fm = R["fairness_matched"]; ar = R["approval_rate_c5"]
    for k, m in KEYS.items():
        t = TAG[k]
        M[f"matchAppr{t}"] = pp(fm[m]["approval_rate"]); M[f"matchFpr{t}"] = pp(fm[m]["FPR (good clients declined)"])
        M[f"apprFive{t}"] = pct(ar[m], 0)
        rc = R["robust_calibration"][m]; rs = R["robust_calibration_sd"][m]
        M[f"robSlope{t}"] = f(rc["slope"]); M[f"robSlopeSd{t}"] = f(rs["slope"])
        M[f"robCitl{t}"] = f(rc["CITL"], 3, True); M[f"robCitlSd{t}"] = f(rs["CITL"])
        M[f"robLogloss{t}"] = f(rc["LogLoss"], 4); M[f"robBrier{t}"] = f(rc["Brier"], 4)
    zb = R["zero_bal_sensitivity"]
    M["zbAuc"] = f(zb["auc"]); M["zbGap"] = f(zb["gap_le0_pp"], 1, True)
    M["zbSelected"] = "was" if zb["selected"] else "was not"
    def cell(d_, u_):
        return seg[(seg.d == d_) & (seg.u == u_)].iloc[0]
    for name, (d_, u_) in {"Zero": ("0", "≤ 0"), "Low": ("0", "0–20%"), "OneDel": ("1", "0–20%"), "High": ("4–6", "≥ 80%")}.items():
        c_ = cell(d_, u_)
        M[f"seg{name}N"] = f"{int(c_.n):,}"; M[f"seg{name}Share"] = pct(c_.gain_share, 0)
        M[f"seg{name}Idx"] = f"{c_.per_client_index:.1f}"; M[f"seg{name}ClientShare"] = pct(c_.client_share, 1)
        M[f"seg{name}GapSc"] = f(c_.gap_sc_pp, 1, True); M[f"seg{name}GapXgb"] = f(c_.gap_xgb_pp, 1, True)
    # AUC decomposition from paired DeLong differences (exact, no rounding mismatch)
    M["decRawLtwo"] = f(dl.loc["Logit L2 (32)", "diff"] - dl.loc["Logit (raw)", "diff"], 3)
    M["decLtwoSc"] = f(-dl.loc["Logit L2 (32)", "diff"], 3)
    M["decScXgb"] = f(dl.loc["XGBoost", "diff"], 3)
    M["decRawSc"] = f(-dl.loc["Logit (raw)", "diff"], 3)
    M["selTotal"] = str(len(ss["counts"])); M["selBillTrend"] = str(ss["counts"].get("BILL_TREND", 0))
    M["selRotating"] = str(len(ss["counts"]) - len(ss["always_selected"]))
    return M


def write(M: dict, path: Path = ROOT / "paper" / "results_macros.tex") -> None:
    lines = ["% AUTO-GENERATED by scripts/make_paper_macros.py - do not edit by hand"]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in M.items()]
    path.write_text("\n".join(lines) + "\n")
    print(f"wrote {len(M)} macros to {path}")


def write_tables() -> None:
    """Scorecard coefficient and points tables as LaTeX rows."""
    desc = {"N_DELINQ": "months with a delay (of 6)", "PAY_1": "repayment status, September",
            "LIMIT_BAL": "credit limit", "AVG_PAY_LIMIT": "average payment / limit", "PAY_AMT3": "payment, July",
            "UTIL_AVG": "average utilization", "PAY_AMT2": "payment, August", "PAY_5": "repayment status, May",
            "BILL_TREND": "change in balance / limit", "PAY_AMT1": "payment, September", "PAY_6": "repayment status, April",
            "PAY_4": "repayment status, June", "MAX_DELINQ": "worst status (6 months)"}
    c = pd.read_csv(T / "scorecard_coefficients.csv", index_col=0)
    rows = []
    for v, r in c.iterrows():
        name = "Intercept" if v == "const" else r"\texttt{" + v.replace("_", r"\_") + "}"
        iv = "--" if v == "const" else f"{r.IV:.2f}"
        rows.append(f"{name} & ${r.coef:+.3f}$ & {r['std err']:.3f} & ${r.z:.1f}$ & {iv} & {desc.get(v, '')} \\\\")
    (ROOT / "paper" / "coef_table.tex").write_text("\n".join(rows) + "\n\\bottomrule\n")
    pts = pd.read_csv(T / "scorecard_points.csv")
    lines, prev = [], None
    for _, r in pts.iterrows():
        ch = r.characteristic.replace("_", r"\_") if r.characteristic != prev else ""
        if r.characteristic != prev and prev is not None:
            lines.append(r"\midrule")
        prev = r.characteristic
        att = re.sub(r"(-?)\binf\b", lambda mo: "$" + mo.group(1) + r"\infty$", str(r.attribute))
        lines.append(f"\\texttt{{{ch}}} & {att} & {r.share * 100:.1f}\\% & {r.bad_rate * 100:.1f}\\% & "
                     f"{r.woe:+.3f} & {int(r.points)} \\\\")
    (ROOT / "paper" / "points_table.tex").write_text("\n".join(lines) + "\n\\bottomrule\n")


if __name__ == "__main__":
    write(build())
    write_tables()
