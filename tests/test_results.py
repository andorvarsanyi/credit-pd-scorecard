"""Consistency checks between the analysis outputs, the paper and the README.

These tests fail if the paper or README quote numbers that the latest run of
the notebook did not produce (e.g. after re-running the analysis without
regenerating the paper macros)."""
import json
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

RESULTS = ROOT / "reports" / "results.json"
pytestmark = pytest.mark.skipif(not RESULTS.exists(), reason="run the notebook first")


def _macros_from_file():
    text = (ROOT / "paper" / "results_macros.tex").read_text()
    return dict(re.findall(r"\\newcommand\{\\(\w+)\}\{(.*)\}", text))


def test_paper_macros_are_up_to_date_with_results():
    import make_paper_macros
    assert _macros_from_file() == make_paper_macros.build()


def test_every_macro_used_in_the_paper_is_defined():
    paper = ROOT / "paper"
    files = [paper / "main.tex"] + sorted(paper.glob("Front/*.tex")) + sorted(paper.glob("Chapters/*.tex")) + sorted(paper.glob("Appendices/*.tex"))
    assert len(files) > 8, "paper sources not found"
    tex = "\n".join(f.read_text() for f in files)
    defined = set(_macros_from_file())
    candidates = {m for m in re.findall(r"\\([a-z][A-Za-z]+)", tex)
                  if re.search(r"(Sc|Raw|Ltwo|Xgb|Nn)$", m) or m in defined}
    builtin = {"textbf", "texttt", "emph", "citet", "citep", "citealp", "ref", "label", "input",
               "includegraphics", "caption", "section", "subsection", "paragraph", "item",
               "multicolumn", "chapter", "textit", "footnotesize", "small", "centering", "qquad", "sloppy", "addchap", "midrule", "toprule", "bottomrule", "cmidrule", "hfill"}
    missing = sorted(c for c in candidates - defined - builtin if c[0].islower() and any(ch.isupper() for ch in c))
    assert not missing, missing


def test_readme_headline_numbers_match_results():
    R = json.loads(RESULTS.read_text())
    readme = (ROOT / "README.md").read_text()
    for key in ["auc_woe", "auc_logit", "auc_logitl2", "auc_xgboost", "auc_neural"]:
        assert f"{R[key]:.3f}" in readme, key
    assert f"{R['robust_wins']['XGBoost']} / 10" in readme
    lo, hi = R["el_sensitivity_range"]
    assert f"NT${lo:.0f}m" in readme and f"NT${hi:.0f}m" in readme


def test_data_file_is_the_validated_one():
    from pdscore import data  # noqa: F401  (import path set in test_pdscore)
    assert data.sha256() == data.SHA256
