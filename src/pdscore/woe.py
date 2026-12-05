"""Weight-of-Evidence (WoE) binning and Information Value (IV).

This is the classic "coarse classing" step of a bank scorecard
(Siddiqi, 2017; Thomas, 2000). It is implemented from scratch (no black-box
package) so that each step can be explained:

1. **Fine classing** - split a variable into many small groups
   (20 quantile bins for continuous variables, one group per value for
   discrete variables).
2. **Coarse classing** - merge neighbouring groups until
   * the default rate is monotonic in the variable (continuous variables
     only, via the Pool-Adjacent-Violators algorithm),
   * every group holds at least ``min_share`` of the observations, and
   * there are at most ``max_bins`` groups.
3. **WoE and IV** for each final group *i* (Siddiqi's sign convention):

       WoE_i = ln( (g_i / G) / (b_i / B) )
       IV    = sum_i (g_i / G - b_i / B) * WoE_i

   where g_i, b_i are the numbers of non-defaulters ("goods") and defaulters
   ("bads") in group i and G, B the totals. A positive WoE means *lower* than
   average risk. 0.5 is added to every count so that a group without bads
   (or goods) does not give an infinite WoE.

Rules of thumb for IV (Siddiqi, 2017): < 0.02 useless, 0.02-0.1 weak,
0.1-0.3 medium, 0.3-0.5 strong, > 0.5 very strong (check for leakage).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

KINDS = ("numeric", "ordinal", "nominal")


@dataclass
class _Block:
    """A group of adjacent fine bins during merging."""
    keys: list          # fine-bin keys (cut point for numeric, values otherwise)
    n: float
    bad: float

    @property
    def rate(self) -> float:
        return self.bad / self.n if self.n else 0.0

    def merge(self, other: "_Block") -> "_Block":
        return _Block(self.keys + other.keys, self.n + other.n, self.bad + other.bad)


@dataclass
class VariableBinning:
    """Fitted binning for one variable."""
    name: str
    kind: str
    cuts: np.ndarray | None = None          # numeric: interior cut points
    mapping: dict = field(default_factory=dict)  # discrete: value -> bin index
    table: pd.DataFrame | None = None
    iv: float = 0.0

    # ----------------------------------------------------------------- apply
    def bin_index(self, x: pd.Series) -> np.ndarray:
        """Return the final bin index for every observation (-1 = unseen)."""
        if self.kind == "numeric":
            # side="left": bin i holds cuts[i-1] < x <= cuts[i]
            return np.searchsorted(self.cuts, x.to_numpy(dtype=float), side="left")
        return x.map(self.mapping).fillna(-1).astype(int).to_numpy()

    def transform(self, x: pd.Series) -> np.ndarray:
        """Replace raw values by the WoE of their bin. Unseen categories get
        WoE = 0, i.e. they are treated as average risk."""
        idx = self.bin_index(x)
        woe = self.table["woe"].to_numpy()
        return np.where(idx >= 0, woe[np.clip(idx, 0, len(woe) - 1)], 0.0)


# ---------------------------------------------------------------------------
# Merging helpers
# ---------------------------------------------------------------------------
def _pav(blocks: list[_Block], increasing: bool) -> list[_Block]:
    """Pool-Adjacent-Violators: merge neighbours until default rates are
    monotonic (non-decreasing if ``increasing`` else non-increasing)."""
    out: list[_Block] = []
    for b in blocks:
        out.append(b)
        while len(out) > 1 and (
            (increasing and out[-2].rate > out[-1].rate)
            or (not increasing and out[-2].rate < out[-1].rate)
        ):
            last = out.pop()
            out[-1] = out[-1].merge(last)
    return out


def _merge_small(blocks: list[_Block], min_n: float) -> list[_Block]:
    """Merge any block smaller than ``min_n`` into the neighbour whose default
    rate is closest (this keeps monotonic sequences monotonic)."""
    blocks = list(blocks)
    while len(blocks) > 1:
        sizes = [b.n for b in blocks]
        i = int(np.argmin(sizes))
        if sizes[i] >= min_n:
            break
        if i == 0:
            j = 1
        elif i == len(blocks) - 1:
            j = i - 1
        else:
            left, right = blocks[i - 1], blocks[i + 1]
            j = i - 1 if abs(left.rate - blocks[i].rate) <= abs(right.rate - blocks[i].rate) else i + 1
        a, b = sorted((i, j))
        blocks[a] = blocks[a].merge(blocks[b])
        del blocks[b]
    return blocks


def _merge_to_max(blocks: list[_Block], max_bins: int) -> list[_Block]:
    """While there are too many blocks, merge the adjacent pair whose default
    rates are most similar (the merge that loses the least information)."""
    blocks = list(blocks)
    while len(blocks) > max_bins:
        diffs = [abs(blocks[k].rate - blocks[k + 1].rate) for k in range(len(blocks) - 1)]
        k = int(np.argmin(diffs))
        blocks[k] = blocks[k].merge(blocks[k + 1])
        del blocks[k + 1]
    return blocks


# ---------------------------------------------------------------------------
# Fitting one variable
# ---------------------------------------------------------------------------
def fit_variable(x: pd.Series, y: pd.Series, kind: str, *, n_fine: int = 20,
                 min_share: float = 0.05, max_bins: int = 6,
                 smoothing: float = 0.5) -> VariableBinning:
    """Fit the binning of a single variable ``x`` against the 0/1 target ``y``."""
    assert kind in KINDS, kind
    y = y.astype(int)
    n_total = len(x)

    if kind == "numeric":
        # Fine classing on quantiles. Duplicated quantiles (point masses such
        # as PAY_AMT = 0) collapse automatically through np.unique.
        qs = np.unique(np.quantile(x, np.linspace(0, 1, n_fine + 1)[1:-1]))
        fine = np.searchsorted(qs, x.to_numpy(dtype=float), side="left")
        keys = list(qs) + [np.inf]                 # right edge of each fine bin
        grp = pd.DataFrame({"b": fine, "y": y.to_numpy()}).groupby("b")["y"].agg(["size", "sum"])
        blocks = [_Block([keys[i]], float(r["size"]), float(r["sum"])) for i, r in grp.iterrows()]
        # Direction of the monotonic constraint from the rank correlation
        increasing = x.corr(y, method="spearman") >= 0
        blocks = _pav(blocks, increasing)
    else:
        grp = pd.DataFrame({"v": x.to_numpy(), "y": y.to_numpy()}).groupby("v")["y"].agg(["size", "sum"])
        if kind == "nominal":
            # No natural order: order categories by default rate first
            grp = grp.assign(rate=grp["sum"] / grp["size"]).sort_values("rate")
        blocks = [_Block([v], float(r["size"]), float(r["sum"])) for v, r in grp.iterrows()]

    blocks = _merge_small(blocks, min_share * n_total)
    blocks = _merge_to_max(blocks, max_bins)

    # ----------------------------------------------------------- WoE table
    n_bad_total = float(y.sum())
    n_good_total = float(n_total - n_bad_total)
    rows = []
    for k, b in enumerate(blocks):
        good, bad = b.n - b.bad, b.bad
        dg = (good + smoothing) / (n_good_total + smoothing * len(blocks))
        db = (bad + smoothing) / (n_bad_total + smoothing * len(blocks))
        woe = np.log(dg / db)
        rows.append({"bin": k, "n": int(b.n), "share": b.n / n_total, "goods": int(good),
                     "bads": int(bad), "bad_rate": b.rate, "dist_good": dg,
                     "dist_bad": db, "woe": woe, "iv": (dg - db) * woe})

    vb = VariableBinning(name=str(x.name), kind=kind)
    if kind == "numeric":
        rights = [max(b.keys) for b in blocks]          # right edge of each block
        vb.cuts = np.array(rights[:-1], dtype=float)
        lefts = [-np.inf] + rights[:-1]
        # open bracket at +infinity: (a, inf) rather than (a, inf]
        labels = [f"({_fmt(lo)}, {_fmt(hi)}" + (")" if np.isinf(hi) else "]") for lo, hi in zip(lefts, rights)]
    else:
        vb.mapping = {v: k for k, b in enumerate(blocks) for v in b.keys}
        if kind == "ordinal":
            labels = [_fmt_range(sorted(b.keys)) for b in blocks]
        else:
            labels = ["{" + ", ".join(_fmt(v) for v in sorted(b.keys)) + "}" for b in blocks]
    table = pd.DataFrame(rows)
    table.insert(1, "label", labels)
    table.insert(0, "variable", vb.name)
    vb.table = table
    vb.iv = float(table["iv"].sum())
    return vb


def _fmt(v) -> str:
    if isinstance(v, (float, np.floating)):
        if np.isinf(v):
            return "inf" if v > 0 else "-inf"
        if abs(v) >= 1000:
            return f"{v:,.0f}"
        return f"{v:.3g}"
    return str(v)


def _fmt_range(vals: list) -> str:
    return _fmt(vals[0]) if len(vals) == 1 else f"{_fmt(vals[0])} to {_fmt(vals[-1])}"


# ---------------------------------------------------------------------------
# Many variables at once
# ---------------------------------------------------------------------------
class WoETransformer:
    """Fit WoE binnings for a set of variables and transform data frames.

    Parameters
    ----------
    kinds : dict  variable name -> "numeric" | "ordinal" | "nominal"
    Other keyword arguments are passed to :func:`fit_variable`.
    """

    def __init__(self, kinds: dict[str, str], **kwargs):
        self.kinds = kinds
        self.kwargs = kwargs
        self.binnings_: dict[str, VariableBinning] = {}

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "WoETransformer":
        for var, kind in self.kinds.items():
            self.binnings_[var] = fit_variable(X[var], y, kind, **self.kwargs)
        return self

    def transform(self, X: pd.DataFrame, variables: list[str] | None = None) -> pd.DataFrame:
        variables = variables or list(self.binnings_)
        return pd.DataFrame({v: self.binnings_[v].transform(X[v]) for v in variables},
                            index=X.index)

    @property
    def iv_table(self) -> pd.DataFrame:
        iv = pd.Series({v: b.iv for v, b in self.binnings_.items()}, name="IV")
        out = iv.sort_values(ascending=False).to_frame()
        out["bins"] = [len(self.binnings_[v].table) for v in out.index]
        out["strength"] = pd.cut(out["IV"], [-np.inf, 0.02, 0.1, 0.3, 0.5, np.inf],
                                 labels=["useless", "weak", "medium", "strong", "very strong"])
        return out

    @property
    def bin_table(self) -> pd.DataFrame:
        return pd.concat([b.table for b in self.binnings_.values()], ignore_index=True)
