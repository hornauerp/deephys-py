"""Group tests, multiple-comparison correction and mixed models.

Port of the MATLAB ``StatisticalTest`` class and the Statistics Toolbox functions it calls
(``ranksum``, ``signrank``, ``kruskalwallis``, ``anova1``, ``ttest2``, ``ttest``,
``lillietest``, ``fitlme`` with Satterthwaite degrees of freedom). The rank and t tests and the
corrections reproduce MATLAB to rounding error; ``lillietest`` and the mixed-model degrees of
freedom agree only approximately (see the individual docstrings).
"""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, field
from typing import Any, Literal, NamedTuple

import numpy as np
import pandas as pd
from scipy import stats as sps
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

Tail = Literal["both", "right", "left"]


# ---------------------------------------------------------------------------
# Ranks
# ---------------------------------------------------------------------------

def tiedrank(x, tol=None) -> tuple[np.ndarray, float]:
    """Mid-ranks and the tie adjustment ``sum(t^3 - t) / 2`` (MATLAB ``tiedrank``).

    With ``tol`` (one value per element) neighbouring sorted values whose difference is at most
    the sum of their tolerances share a rank, as in ``tiedrank(x, 0, 0, tol)``.
    """
    x = np.asarray(x, float).ravel()
    n = x.size
    if n == 0:
        return np.zeros(0), 0.0
    order = np.argsort(x, kind="stable")
    xs = x[order]
    if tol is None:
        tie = xs[1:] == xs[:-1]
    else:
        ts = np.asarray(tol, float).ravel()[order]
        tie = (xs[1:] - xs[:-1]) <= (ts[1:] + ts[:-1])
    gid = np.concatenate([[0], np.cumsum(~tie)])
    counts = np.bincount(gid).astype(float)
    start = np.cumsum(counts) - counts
    mid = start + (counts + 1) / 2
    ranks = np.empty(n)
    ranks[order] = mid[gid]
    return ranks, float(np.sum(counts**3 - counts) / 2)


def _subset_pmf(r2: np.ndarray, k: int | None) -> np.ndarray:
    """Distribution of the sum of a random subset of the integer values ``r2``.

    ``k`` fixes the subset size (rank-sum test); ``None`` includes every element with
    probability one half (signed-rank test). Returned array is indexed by the integer sum.
    """
    total = int(r2.sum())
    if k is None:
        cnt = np.zeros(total + 1)
        cnt[0] = 1.0
        for v in r2:
            new = cnt.copy()
            new[v:] += cnt[: total + 1 - v]
            cnt = new
        return cnt / cnt.sum()
    cnt = np.zeros((k + 1, total + 1))
    cnt[0, 0] = 1.0
    for v in r2:
        new = cnt.copy()
        new[1:, v:] += cnt[:-1, : total + 1 - v]
        cnt = new
    pmf = cnt[k]
    return pmf / pmf.sum()


def _tails(pmf: np.ndarray, s: int) -> tuple[float, float, float]:
    """P(S < s), P(S = s), P(S > s)."""
    cdf = np.cumsum(pmf)
    below = cdf[s - 1] if s >= 1 else 0.0
    eq = pmf[s] if s < pmf.size else 0.0
    above = max(1.0 - below - eq, 0.0)
    return float(below), float(eq), float(above)


def _check_tail(tail: str) -> str:
    if tail not in ("both", "right", "left"):
        raise ValueError(f"tail must be 'both', 'right' or 'left', got {tail!r}")
    return tail


# ---------------------------------------------------------------------------
# Rank-based tests
# ---------------------------------------------------------------------------

class RankSumResult(NamedTuple):
    p: float
    h: bool
    ranksum: float  # rank sum of x in the pooled sample
    zval: float  # NaN for the exact method
    method: str


def ranksum(x, y, *, method: str | None = None, tail: Tail = "both", alpha: float = 0.05
            ) -> RankSumResult:
    """Wilcoxon rank-sum test; the method rule is MATLAB's.

    With ``method=None``: exact when the smaller sample has fewer than 10 values and the pooled
    sample fewer than 20, otherwise the normal approximation with tie correction and a
    continuity correction. The exact distribution is built from the mid-ranks, so it is
    correct with ties (MATLAB: full enumeration below 10 values, network algorithm above).
    NaN values are removed.
    """
    _check_tail(tail)
    x = np.asarray(x, float).ravel()
    y = np.asarray(y, float).ravel()
    x = x[~np.isnan(x)]
    y = y[~np.isnan(y)]
    if x.size == 0 or y.size == 0:
        raise ValueError("ranksum: not enough data (empty sample after removing NaN)")
    nx, ny = x.size, y.size
    ns = min(nx, ny)
    if method is None:
        method = "exact" if (ns < 10 and nx + ny < 20) else "approximate"
    if method not in ("exact", "approximate"):
        raise ValueError(f"method must be 'exact' or 'approximate', got {method!r}")
    same_order = nx <= ny
    small, large = (x, y) if same_order else (y, x)
    ranks, tieadj = tiedrank(np.concatenate([small, large]))
    w = float(ranks[:ns].sum())
    zval = np.nan
    if method == "exact":
        r2 = np.rint(2 * ranks).astype(np.int64)
        pmf = _subset_pmf(r2, ns)
        below, eq, above = _tails(pmf, int(round(2 * w)))
        le, ge = below + eq, above + eq
        if tail == "both":
            p = min(2 * (eq + min(below, above)), 1.0)
        elif tail == "right":
            p = ge if same_order else le
        else:
            p = le if same_order else ge
    else:
        n = nx + ny
        wmean = ns * (n + 1) / 2
        tiescor = 2 * tieadj / (n * (n - 1))
        wvar = nx * ny * ((n + 1) - tiescor) / 12
        wc = w - wmean
        with np.errstate(divide="ignore", invalid="ignore"):
            sd = np.sqrt(wvar)
            if tail == "both":
                z = (wc - 0.5 * np.sign(wc)) / sd
                if not same_order:
                    z = -z
                p = 2 * sps.norm.cdf(-abs(z))
            elif tail == "right":
                z = (wc - 0.5) / sd if same_order else -(wc + 0.5) / sd
                p = sps.norm.cdf(-z)
            else:
                z = (wc + 0.5) / sd if same_order else -(wc - 0.5) / sd
                p = sps.norm.cdf(z)
        zval = float(z)
    rank_x = w if same_order else float(ranks[ns:].sum())
    return RankSumResult(float(p), bool(p <= alpha), rank_x, zval, method)


class SignRankResult(NamedTuple):
    p: float
    h: bool
    signedrank: float
    zval: float  # NaN for the exact method
    method: str


def signrank(x, y=None, *, method: str | None = None, tail: Tail = "both",
             alpha: float = 0.05) -> SignRankResult:
    """Wilcoxon signed-rank test; zero handling and method rule are MATLAB's.

    Pairs with NaN are dropped. Differences with ``|x - y| <= eps(x) + eps(y)`` count as zero
    and are dropped (one-sample: exact zeros). Differences that are equal within the same
    tolerance share a rank. With ``method=None``: exact for 15 or fewer remaining differences,
    otherwise the normal approximation with tie correction and no continuity correction in the
    two-sided case. If no differences remain, ``p = 1``.
    """
    _check_tail(tail)
    x = np.asarray(x, float).ravel()
    if y is None or np.size(y) == 0:
        yv = np.zeros_like(x)
        epsd = np.zeros_like(x)
    else:
        yv = np.asarray(y, float).ravel()
        if yv.size == 1:
            yv = np.full_like(x, yv[0])
        if yv.size != x.size:
            raise ValueError("signrank: x and y must have the same length")
        with np.errstate(invalid="ignore"):
            epsd = np.spacing(np.abs(x)) + np.spacing(np.abs(yv))
    d = x - yv
    keep = ~np.isnan(d)
    d, epsd = d[keep], epsd[keep]
    if d.size == 0:
        raise ValueError("signrank: not enough data (no non-NaN pairs)")
    nz = np.abs(d) > epsd
    d, epsd = d[nz], epsd[nz]
    n = d.size
    if method is None:
        method = "exact" if n <= 15 else "approximate"
    if method not in ("exact", "approximate"):
        raise ValueError(f"method must be 'exact' or 'approximate', got {method!r}")
    if n == 0:
        return SignRankResult(1.0, False, 0.0, np.nan, method)
    ranks, tieadj = tiedrank(np.abs(d), epsd)
    w = float(ranks[d > 0].sum())
    w2 = n * (n + 1) / 2 - w
    zval = np.nan
    if method == "approximate":
        sd = np.sqrt((n * (n + 1) * (2 * n + 1) - tieadj) / 24)
        mu = n * (n + 1) / 4
        if tail == "both":
            z = (w - mu) / sd
            p = 2 * sps.norm.cdf(-abs(z))
        elif tail == "right":
            z = (w - mu - 0.5) / sd
            p = sps.norm.cdf(-z)
        else:
            z = (w - mu + 0.5) / sd
            p = sps.norm.cdf(z)
        zval = float(z)
    else:
        r2 = np.rint(2 * ranks).astype(np.int64)
        pmf = _subset_pmf(r2, None)
        below, eq, above = _tails(pmf, int(round(2 * w)))
        if tail == "both":
            tail_small = _tails(pmf, int(round(2 * min(w, w2))))
            p = min(1.0, 2 * (tail_small[0] + tail_small[1]))
        elif tail == "right":
            p = above + eq
        else:
            p = below + eq
    return SignRankResult(float(p), bool(p <= alpha), w, zval, method)


def kruskalwallis(values, groups) -> tuple[float, float, int]:
    """Kruskal-Wallis test with tie correction: ``(p, chi2, df)``. NaN values are dropped."""
    v, g = _clean_groups(values, groups)
    codes = pd.factorize(g, sort=True)[0]
    n = v.size
    ranks, tieadj = tiedrank(v)
    k = codes.max() + 1
    cnt = np.bincount(codes, minlength=k).astype(float)
    mean_r = np.bincount(codes, weights=ranks, minlength=k) / np.where(cnt > 0, cnt, 1)
    gm = ranks.mean()
    rss = float(np.sum(cnt[cnt > 0] * (mean_r[cnt > 0] - gm) ** 2))
    df1 = int((cnt > 0).sum() - 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        chi = 12 * rss / (n * (n + 1))
        if tieadj > 0:
            chi = chi / (1 - 2 * tieadj / (n**3 - n))
    return float(sps.chi2.sf(chi, df1)), float(chi), df1


def anova1(values, groups) -> tuple[float, float, int, int]:
    """One-way ANOVA: ``(p, F, df1, df2)``. NaN values are dropped."""
    v, g = _clean_groups(values, groups)
    codes = pd.factorize(g, sort=True)[0]
    n = v.size
    k = codes.max() + 1
    cnt = np.bincount(codes, minlength=k).astype(float)
    x = v - v.mean()
    mean_g = np.bincount(codes, weights=x, minlength=k) / np.where(cnt > 0, cnt, 1)
    gm = x.mean()
    df1 = int((cnt > 0).sum() - 1)
    df2 = n - df1 - 1
    rss = float(np.sum(cnt[cnt > 0] * (mean_g[cnt > 0] - gm) ** 2))
    tss = float(np.sum((x - gm) ** 2))
    sse = tss - rss
    mse = sse / df2 if df2 > 0 else np.nan
    if sse != 0:
        F = (rss / df1) / mse
        p = sps.f.sf(F, df1, df2)
    elif rss == 0:
        F, p = np.nan, np.nan
    else:
        F, p = np.inf, 0.0
    return float(p), float(F), df1, df2


def _clean_groups(values, groups):
    v = np.asarray(values, float).ravel()
    g = pd.Series(np.asarray(groups, dtype=object).ravel())
    ok = ~np.isnan(v) & g.notna().to_numpy()
    return v[ok], g[ok].to_numpy()


# ---------------------------------------------------------------------------
# t tests and normality
# ---------------------------------------------------------------------------

class TTestResult(NamedTuple):
    p: float
    h: float
    tstat: float
    df: float
    ci: tuple[float, float]


def _t_tail(ratio, dfe, tail, alpha, difference, se):
    if tail == "both":
        p = 2 * sps.t.cdf(-abs(ratio), dfe)
        spread = sps.t.ppf(1 - alpha / 2, dfe) * se
        ci = (difference - spread, difference + spread)
    elif tail == "right":
        p = sps.t.cdf(-ratio, dfe)
        spread = sps.t.ppf(1 - alpha, dfe) * se
        ci = (difference - spread, np.inf)
    else:
        p = sps.t.cdf(ratio, dfe)
        spread = sps.t.ppf(1 - alpha, dfe) * se
        ci = (-np.inf, difference + spread)
    return float(p), (float(ci[0]), float(ci[1]))


def ttest2(x, y, *, vartype: Literal["equal", "unequal"] = "equal", tail: Tail = "both",
           alpha: float = 0.05) -> TTestResult:
    """Two-sample t test (MATLAB ``ttest2``; DeePhys uses the default equal variances).

    NaN values are ignored. Constant samples give ``t = NaN`` (zero standard error) as in
    MATLAB.
    """
    _check_tail(tail)
    x = np.asarray(x, float).ravel()
    y = np.asarray(y, float).ravel()
    x, y = x[~np.isnan(x)], y[~np.isnan(y)]
    nx, ny = x.size, y.size
    with np.errstate(divide="ignore", invalid="ignore"):
        s2x = x.var(ddof=1) if nx > 1 else (0.0 if nx == 1 else np.nan)
        s2y = y.var(ddof=1) if ny > 1 else (0.0 if ny == 1 else np.nan)
        mx = x.mean() if nx else np.nan
        my = y.mean() if ny else np.nan
        diff = mx - my
        fix = (diff != 0) and abs(diff) < (np.sqrt(nx) + np.sqrt(ny)) * 100 * max(
            np.spacing(abs(mx)), np.spacing(abs(my)))
        if fix and np.all(x == x.min()) and np.all(y == x.min()):
            diff = 0.0
        else:
            fix = False
        if vartype == "equal":
            dfe = nx + ny - 2
            sp = np.sqrt(((nx - 1) * s2x + (ny - 1) * s2y) / dfe)
            if fix:
                sp = 0.0
            se = sp * np.sqrt(1 / nx + 1 / ny)
            df_report = float(dfe)
        elif vartype == "unequal":
            a, b = s2x / nx, s2y / ny
            dfe = (a + b) ** 2 / (a**2 / (nx - 1) + b**2 / (ny - 1))
            se = np.sqrt(a + b)
            if fix:
                se = 0.0
            df_report = float(dfe)
            if se == 0:
                dfe = 1.0
        else:
            raise ValueError(f"vartype must be 'equal' or 'unequal', got {vartype!r}")
        ratio = diff / se
        p, ci = _t_tail(ratio, dfe, tail, alpha, diff, se)
    return TTestResult(p, float(p <= alpha) if not np.isnan(p) else np.nan, float(ratio),
                       df_report, ci)


def ttest_paired(x, y, *, tail: Tail = "both", alpha: float = 0.05) -> TTestResult:
    """Paired t test of ``x - y`` (MATLAB ``ttest(x, y)``); NaN pairs are dropped."""
    _check_tail(tail)
    d = np.asarray(x, float).ravel() - np.asarray(y, float).ravel()
    d = d[~np.isnan(d)]
    n = d.size
    with np.errstate(divide="ignore", invalid="ignore"):
        dfe = n - 1
        m = d.mean() if n else np.nan
        sd = d.std(ddof=1) if n > 1 else np.nan
        se = sd / np.sqrt(n)
        ratio = m / se
        p, ci = _t_tail(ratio, dfe, tail, alpha, m, se)
    return TTestResult(p, float(p <= alpha) if not np.isnan(p) else np.nan, float(ratio),
                       float(dfe), ci)


class LillieResult(NamedTuple):
    h: bool
    p: float
    ksstat: float


def lillietest(x, *, alpha: float = 0.05) -> LillieResult:
    """Lilliefors normality test (statsmodels table-based p-value).

    The statistic equals MATLAB's. MATLAB interpolates the p-value in the Lilliefors table
    and clips it to 0.001-0.5; statsmodels uses a larger simulation-based table and clips to
    0.001-0.99. Where MATLAB's p is below 0.5 the two differ by at most about 0.02 (reference
    grid, n = 4-200); above that MATLAB reports 0.5 and this function the larger value. A
    decision at ``alpha = 0.05`` can still flip for a sample whose p-value is within about 0.02
    of the threshold. NaN is removed; at least 4 values are needed.
    """
    from statsmodels.stats.diagnostic import lilliefors

    x = np.asarray(x, float).ravel()
    x = x[~np.isnan(x)]
    if x.size < 4:
        raise ValueError("lillietest: at least 4 observations are needed")
    ks, p = lilliefors(x, dist="norm", pvalmethod="table")
    return LillieResult(bool(p < alpha), float(p), float(ks))


# ---------------------------------------------------------------------------
# Multiple-comparison correction
# ---------------------------------------------------------------------------

def _p_array(p) -> np.ndarray:
    return np.asarray(p, float).ravel()


def fdr_correction(p) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values; NaN stays NaN and does not count as a test."""
    p = _p_array(p)
    out = np.full(p.size, np.nan)
    ok = ~np.isnan(p)
    q = p[ok]
    n = q.size
    if n == 0:
        return out
    order = np.argsort(q, kind="stable")
    adj = np.minimum(q[order] * n / np.arange(1, n + 1), 1.0)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    res = np.empty(n)
    res[order] = adj
    out[ok] = res
    return out


def holm_correction(p) -> np.ndarray:
    """Holm step-down adjusted p-values; NaN stays NaN and does not count as a test."""
    p = _p_array(p)
    out = np.full(p.size, np.nan)
    ok = ~np.isnan(p)
    q = p[ok]
    n = q.size
    if n == 0:
        return out
    order = np.argsort(q, kind="stable")
    adj = np.minimum(q[order] * (n - np.arange(n)), 1.0)
    adj = np.maximum.accumulate(adj)
    res = np.empty(n)
    res[order] = adj
    out[ok] = res
    return out


def bonferroni_correction(p) -> np.ndarray:
    """Bonferroni adjusted p-values over the tests that could be run (non-NaN)."""
    p = _p_array(p)
    return np.minimum(p * np.sum(~np.isnan(p)), 1.0)


def correct_pvalues(p, method: str = "fdr") -> np.ndarray:
    """Dispatch on ``"bonferroni" | "holm" | "fdr"``; any other value returns ``p`` unchanged."""
    if method == "bonferroni":
        return bonferroni_correction(p)
    if method == "holm":
        return holm_correction(p)
    if method == "fdr":
        return fdr_correction(p)
    return _p_array(p).copy()


# ---------------------------------------------------------------------------
# StatisticalTest equivalents
# ---------------------------------------------------------------------------

@dataclass
class GroupComparison:
    """Result of :func:`compare_groups` (field names as in MATLAB)."""

    p: float
    stat: float
    test_name: str
    effect_size: float
    group_means: np.ndarray
    group_medians: np.ndarray
    group_ns: np.ndarray
    group_labels: np.ndarray
    significant: bool
    alpha: float


def cluster_medians(values, group_labels, clusters) -> tuple[np.ndarray, np.ndarray]:
    """Median per cluster (e.g. culture) and the cluster's group (``clusterMedians``)."""
    v = np.asarray(values, float).ravel()
    g = pd.Series(np.asarray(group_labels, dtype=object).ravel())
    c = pd.Series(np.asarray(clusters, dtype=object).ravel()).astype(str)
    if c.size != v.size:
        raise ValueError(f"Clusters must have one entry per value ({v.size}), got {c.size}")
    df = pd.DataFrame({"v": v, "g": g.astype(str).to_numpy(), "c": c.to_numpy()})
    gb = df.groupby("c", sort=True)
    n_groups = gb["g"].nunique()
    if (n_groups > 1).any():
        raise ValueError(f"{int((n_groups > 1).sum())} cluster(s) contain more than one group; "
                         "use mixed_effects instead")
    med = gb["v"].median().to_numpy()
    first = gb["g"].first()
    orig = pd.Series(g.to_numpy(), index=df["c"].to_numpy())
    orig = orig[~orig.index.duplicated(keep="first")].loc[first.index]
    return med, orig.to_numpy()


def _cohens_d(g1, g2) -> float:
    n1, n2 = g1.size, g2.size
    v1 = g1.var(ddof=1) if n1 > 1 else 0.0
    v2 = g2.var(ddof=1) if n2 > 1 else 0.0
    with np.errstate(divide="ignore", invalid="ignore"):
        pooled = np.sqrt(((n1 - 1) * v1 + (n2 - 1) * v2) / (n1 + n2 - 2))
    return float((g1.mean() - g2.mean()) / pooled) if pooled > 0 else 0.0


def _sorted_unique(labels: np.ndarray) -> np.ndarray:
    return np.array(sorted(pd.unique(pd.Series(labels, dtype=object))), dtype=object)


def compare_groups(values, group_labels, *, test: str = "auto", alpha: float = 0.05,
                   clusters=None) -> GroupComparison:
    """Two-group comparison (``StatisticalTest.compareGroups``).

    ``test="auto"``: t test (equal variances) when both groups have at least 8 values and
    Lilliefors' test does not reject normality (p > 0.05) in either; otherwise rank-sum.
    ``stat`` is the t statistic, or the rank-sum z value (normal approximation) — for the exact
    rank-sum MATLAB returns an empty ``stat`` (``isfield`` is always true on its pre-allocated
    struct); here it is the rank sum of the first group. Effect size is Cohen's d with the
    pooled SD (0 if the SD is zero). With ``clusters`` the test runs on cluster medians.
    """
    v = np.asarray(values, float).ravel()
    g = np.asarray(group_labels, dtype=object).ravel()
    keep = ~np.isnan(v) & pd.notna(pd.Series(g)).to_numpy()
    v, g = v[keep], g[keep]
    if clusters is not None:
        v, g = cluster_medians(v, g, np.asarray(clusters, dtype=object).ravel()[keep])
    groups = _sorted_unique(g)
    if len(groups) != 2:
        raise ValueError("compare_groups requires exactly 2 groups; use anova_groups for >2")
    g1 = v[g == groups[0]]
    g2 = v[g == groups[1]]
    if test == "auto":
        test_name = "ranksum"
        if g1.size >= 8 and g2.size >= 8:
            if lillietest(g1).p > 0.05 and lillietest(g2).p > 0.05:
                test_name = "ttest"
    else:
        test_name = test
    if test_name == "ttest":
        r = ttest2(g1, g2)
        p, stat = r.p, r.tstat
    elif test_name == "ranksum":
        r = ranksum(g1, g2)
        p, stat = r.p, (r.zval if r.method == "approximate" else r.ranksum)
    else:
        raise ValueError(f"unknown test {test_name!r}")
    return GroupComparison(
        p=p, stat=stat, test_name=test_name, effect_size=_cohens_d(g1, g2),
        group_means=np.array([g1.mean(), g2.mean()]),
        group_medians=np.array([np.median(g1), np.median(g2)]),
        group_ns=np.array([g1.size, g2.size]), group_labels=groups,
        significant=bool(p < alpha), alpha=alpha)


@dataclass
class AnovaResult:
    """Result of :func:`anova_groups` (field names as in MATLAB)."""

    p_omnibus: float
    stat: float
    test_name: str
    posthoc: pd.DataFrame
    correction: str
    group_means: np.ndarray
    group_labels: np.ndarray
    significant: bool
    alpha: float


def anova_groups(values, group_labels, *, correction: str = "bonferroni", alpha: float = 0.05,
                 test: str = "auto", clusters=None) -> AnovaResult:
    """One-way ANOVA or Kruskal-Wallis with corrected pairwise post-hoc tests
    (``StatisticalTest.anova``).

    ``test="auto"`` uses ANOVA only if every group has at least 8 values and passes Lilliefors'
    test (p > 0.05), else Kruskal-Wallis; the post-hoc test matches the omnibus test (t test or
    rank-sum). ``correction``: ``"bonferroni"``, ``"holm"``, ``"fdr"``, or anything else for
    none. NaN values are dropped (MATLAB would propagate them into the group means).
    """
    v = np.asarray(values, float).ravel()
    g = np.asarray(group_labels, dtype=object).ravel()
    keep = ~np.isnan(v) & pd.notna(pd.Series(g)).to_numpy()
    v, g = v[keep], g[keep]
    if clusters is not None:
        v, g = cluster_medians(v, g, np.asarray(clusters, dtype=object).ravel()[keep])
    groups = _sorted_unique(g)
    k = len(groups)
    if test == "auto":
        test_name = "anova"
        for lab in groups:
            gv = v[g == lab]
            if gv.size < 8 or lillietest(gv).p <= 0.05:
                test_name = "kruskalwallis"
                break
    else:
        test_name = test
    if test_name == "anova":
        p_omni, stat = anova1(v, g)[:2]
    elif test_name == "kruskalwallis":
        p_omni, stat = kruskalwallis(v, g)[:2]
    else:
        raise ValueError(f"unknown test {test_name!r}")
    rows = []
    for i in range(k):
        for j in range(i + 1, k):
            a, b = v[g == groups[i]], v[g == groups[j]]
            praw = ttest2(a, b).p if test_name == "anova" else ranksum(a, b).p
            rows.append((str(groups[i]), str(groups[j]), praw))
    ph = pd.DataFrame(rows, columns=["Group1", "Group2", "p_raw"])
    ph["p_corrected"] = correct_pvalues(ph["p_raw"].to_numpy(), correction)
    ph["significant"] = ph["p_corrected"].to_numpy() < alpha
    return AnovaResult(
        p_omnibus=p_omni, stat=stat, test_name=test_name, posthoc=ph, correction=correction,
        group_means=np.array([v[g == lab].mean() for lab in groups]), group_labels=groups,
        significant=bool(p_omni < alpha), alpha=alpha)


@dataclass
class PairedComparison:
    """Result of :func:`paired_comparison` (field names as in MATLAB)."""

    p: float
    stat: float
    test_name: str
    effect_size: float
    mean_diff: float
    median_diff: float
    n_pairs: int
    significant: bool
    alpha: float


def paired_comparison(pre_values, post_values, pair_ids=None, *, test: str = "auto",
                      alpha: float = 0.05) -> PairedComparison:
    """Paired pre/post test (``StatisticalTest.pairedComparison``).

    ``pair_ids`` is either one id per pair or ``[pre_ids; post_ids]``; pairs are matched by id
    and pairs with a missing side are dropped. ``test="auto"``: paired t test if there are at
    least 8 pairs and Lilliefors' test does not reject normality of the differences, else
    signed-rank. The t statistic is that of ``pre - post`` (as MATLAB's ``ttest(pre, post)``);
    effect size and ``mean_diff`` use ``post - pre``. As for :func:`compare_groups`, the exact
    signed-rank ``stat`` is the signed rank rather than MATLAB's empty value.
    """
    pre = np.asarray(pre_values, float).ravel()
    post = np.asarray(post_values, float).ravel()
    if pair_ids is not None and np.size(pair_ids) > 0:
        ids = np.asarray(pair_ids, dtype=object).ravel()
        n_pre = pre.size
        if ids.size not in (n_pre, n_pre + post.size):
            raise ValueError("pair_ids must match the length of pre/post values or be "
                             "[pre_ids; post_ids]")
        pre_ids = ids[:n_pre]
        post_ids = ids[n_pre:] if (ids.size == n_pre + post.size and ids.size != n_pre) \
            else pre_ids
        if len(set(pre_ids)) != n_pre or len(set(post_ids)) != len(post_ids):
            raise ValueError("pair_ids must be unique within pre and within post")
        pos = {k: i for i, k in enumerate(post_ids)}
        a, b = [], []
        for i, k in sorted(zip(range(n_pre), pre_ids), key=lambda t: _sort_key(t[1])):
            if k in pos:
                a.append(pre[i])
                b.append(post[pos[k]])
        pre, post = np.array(a), np.array(b)
        ok = ~np.isnan(pre) & ~np.isnan(post)
        pre, post = pre[ok], post[ok]
    if pre.size != post.size:
        raise ValueError("pre and post must have the same length")
    diffs = post - pre
    if test == "auto":
        test_name = "signrank"
        if diffs.size >= 8 and lillietest(diffs).p > 0.05:
            test_name = "ttest"
    else:
        test_name = test
    if test_name == "ttest":
        r = ttest_paired(pre, post)
        p, stat = r.p, r.tstat
    elif test_name == "signrank":
        r = signrank(pre, post)
        p, stat = r.p, (r.zval if r.method == "approximate" else r.signedrank)
    else:
        raise ValueError(f"unknown test {test_name!r}")
    sd = diffs.std(ddof=1) if diffs.size > 1 else 0.0
    return PairedComparison(
        p=p, stat=stat, test_name=test_name,
        effect_size=float(diffs.mean() / sd) if sd > 0 else 0.0,
        mean_diff=float(diffs.mean()), median_diff=float(np.median(diffs)),
        n_pairs=int(diffs.size), significant=bool(p < alpha), alpha=alpha)


def _sort_key(k):
    return (0, k) if isinstance(k, (int, float, np.number)) else (1, str(k))


def compare_features(df: pd.DataFrame, features, group: str, *, test: str = "auto",
                     correction: str = "fdr", alpha: float = 0.05, clusters: str | None = None,
                     anova_correction: str = "bonferroni") -> pd.DataFrame:
    """Per-feature group comparison over a tidy table, corrected across features.

    One row per feature with the :func:`compare_groups` fields (two groups) or the omnibus
    :func:`anova_groups` fields (more groups; ``effect_size`` is NaN). ``p_corrected`` applies
    ``correction`` ("fdr", "holm", "bonferroni" or "none") across the features that could be
    tested; ``significant`` refers to it, ``significant_raw`` to the raw p-value. A feature
    with fewer than two non-empty groups gets NaN. ``clusters`` names a column (e.g. culture)
    whose medians are tested instead of the rows.
    """
    features = list(features)
    cl = df[clusters].to_numpy() if clusters is not None else None
    labels = df[group].to_numpy()
    rows = []
    for f in features:
        vals = df[f].to_numpy(float)
        ok = ~np.isnan(vals) & pd.notna(df[group]).to_numpy()
        n_groups = pd.Series(labels[ok]).nunique()
        row: dict[str, Any] = dict(Feature=f, test_name=None, stat=np.nan, p=np.nan,
                                   effect_size=np.nan, group_means=None, group_medians=None,
                                   group_ns=None, group_labels=None)
        if n_groups >= 2:
            try:
                if n_groups == 2:
                    r = compare_groups(vals, labels, test=test, alpha=alpha, clusters=cl)
                    row.update(test_name=r.test_name, stat=r.stat, p=r.p,
                               effect_size=r.effect_size, group_means=r.group_means,
                               group_medians=r.group_medians, group_ns=r.group_ns,
                               group_labels=r.group_labels)
                else:
                    r = anova_groups(vals, labels, test="auto" if test == "auto" else (
                        "anova" if test == "ttest" else "kruskalwallis"),
                        correction=anova_correction, alpha=alpha, clusters=cl)
                    row.update(test_name=r.test_name, stat=r.stat, p=r.p_omnibus,
                               group_means=r.group_means, group_labels=r.group_labels)
            except ValueError:
                pass
        rows.append(row)
    out = pd.DataFrame(rows)
    out["p_corrected"] = correct_pvalues(out["p"].to_numpy(float), correction)
    out["correction"] = correction
    out["significant_raw"] = out["p"].to_numpy(float) < alpha
    out["significant"] = out["p_corrected"].to_numpy(float) < alpha
    return out


# ---------------------------------------------------------------------------
# Linear mixed models
# ---------------------------------------------------------------------------

@dataclass
class _Term:
    name: str  # grouping factor
    codes: np.ndarray
    levels: list
    Z: np.ndarray  # (N, q) random-effect design
    colnames: list[str]

    @property
    def q(self) -> int:
        return self.Z.shape[1]


@dataclass
class _Part:
    term: int
    rows: np.ndarray  # local row indices of one level within the block
    Z: np.ndarray


@dataclass
class _Block:
    idx: np.ndarray
    X: np.ndarray
    y: np.ndarray
    parts: list[_Part]


@dataclass
class MixedModelResult:
    """Fitted linear mixed model (REML) with Satterthwaite inference.

    ``fixed_effects`` (alias ``coefficients``) has MATLAB's ``fixedEffects`` columns
    ``Name, Estimate, SE, tStat, DF, pValue, Lower, Upper``; ``anova_table`` has
    ``Term, FStat, DF1, DF2, pValue``. ``random_covariance`` lists one covariance matrix per
    random-effects term (MATLAB ``covarianceParameters``), ``sigma2`` is the residual variance
    (``lme.MSE``).
    """

    formula: str
    fixed_effects: pd.DataFrame
    anova_table: pd.DataFrame
    random_covariance: list[np.ndarray]
    random_terms: list[str]
    sigma2: float
    R2_marginal: float
    R2_conditional: float
    loglik: float
    dfmethod: str
    n_obs: int
    varpar_cov: np.ndarray | None = field(default=None, repr=False)

    @property
    def coefficients(self) -> pd.DataFrame:
        return self.fixed_effects


_RE_TERM = re.compile(r"\(\s*([^()|]*?)\s*\|\s*([^()]+?)\s*\)")


def _parse_formula(formula: str):
    if "~" not in formula:
        raise ValueError("formula must contain '~'")
    lhs, rhs = formula.split("~", 1)
    terms = [(m.group(1) or "1", m.group(2).strip()) for m in _RE_TERM.finditer(rhs)]
    fixed = _RE_TERM.sub("", rhs)
    fixed = re.sub(r"(\+\s*)+$|^\s*(\+\s*)+", "", re.sub(r"\+\s*\+", "+", fixed.strip()))
    fixed = fixed.strip().strip("+").strip() or "1"
    return lhs.strip(), fixed, terms


def _prepare_data(data: pd.DataFrame) -> dict[str, Any]:
    cols: dict[str, Any] = {}
    for c in data.columns:
        s = data[c]
        if isinstance(s.dtype, pd.CategoricalDtype):
            cols[c] = s
        elif pd.api.types.is_bool_dtype(s) or pd.api.types.is_object_dtype(s) \
                or pd.api.types.is_string_dtype(s):
            cols[c] = pd.Categorical(s.astype(object).where(s.notna()),
                                     categories=sorted(pd.unique(s.dropna())))
        else:
            cols[c] = s.to_numpy()
    return cols


def _matlab_names(names: list[str]) -> list[str]:
    out = []
    for n in names:
        n = "(Intercept)" if n == "Intercept" else re.sub(r"\[T\.([^\]]*)\]", r"_\1", n)
        out.append(re.sub(r"C\(([^)]*?)(?:,[^)]*)?\)", r"\1", n))
    return out


def _clean_term_name(n: str) -> str:
    return _matlab_names([n])[0]


class _LMM:
    """REML linear mixed model y = X b + Z u + e with block-diagonal covariance."""

    def __init__(self, y, X, terms: list[_Term]):
        self.y, self.X, self.terms = y, X, terms
        self.n, self.p = X.shape
        self.blocks = self._make_blocks()
        # parameter layout of the covariance matrices: lower-triangular (a, b), a >= b
        self.tri = [[(a, b) for a in range(t.q) for b in range(a + 1)] for t in terms]

    def _make_blocks(self) -> list[_Block]:
        n = self.n
        if self.terms:
            offs = np.cumsum([0] + [len(t.levels) for t in self.terms]) + n
            rows = np.concatenate([np.arange(n)] * len(self.terms))
            cols = np.concatenate([offs[k] + t.codes for k, t in enumerate(self.terms)])
            tot = int(offs[-1])
            g = coo_matrix((np.ones(rows.size), (rows, cols)), shape=(tot, tot))
            _, lab = connected_components(g, directed=False)
            lab = lab[:n]
        else:
            lab = np.arange(n)
        order = np.argsort(lab, kind="stable")
        bounds = np.flatnonzero(np.diff(lab[order])) + 1
        blocks = []
        for idx in np.split(order, bounds):
            parts = []
            for k, t in enumerate(self.terms):
                c = t.codes[idx]
                for lev in np.unique(c):
                    sel = np.flatnonzero(c == lev)
                    parts.append(_Part(k, sel, t.Z[idx[sel]]))
            blocks.append(_Block(idx, self.X[idx], self.y[idx], parts))
        return blocks

    # -- covariance assembly ------------------------------------------------
    def _covs(self, s2: float, Gs: list[np.ndarray]) -> list[np.ndarray]:
        out = []
        for b in self.blocks:
            V = s2 * np.eye(b.idx.size)
            for pt in b.parts:
                V[np.ix_(pt.rows, pt.rows)] += pt.Z @ Gs[pt.term] @ pt.Z.T
            out.append(V)
        return out

    def _gls(self, Vs, need_inverse=False):
        logdet = 0.0
        XtX = np.zeros((self.p, self.p))
        Xty = np.zeros(self.p)
        facs, VX, Vy, Vinv = [], [], [], []
        for b, V in zip(self.blocks, Vs):
            c = cho_factor(V, lower=True)
            logdet += 2.0 * np.log(np.diag(c[0])).sum()
            vx = cho_solve(c, b.X)
            vy = cho_solve(c, b.y)
            XtX += b.X.T @ vx
            Xty += b.X.T @ vy
            facs.append(c)
            VX.append(vx)
            Vy.append(vy)
            if need_inverse:
                Vinv.append(cho_solve(c, np.eye(b.idx.size)))
        C = np.linalg.inv(XtX)
        C = (C + C.T) / 2
        beta = C @ Xty
        Vr = [vy - vx @ beta for vy, vx in zip(Vy, VX)]
        rVr = float(sum((b.y - b.X @ beta) @ v for b, v in zip(self.blocks, Vr)))
        sign, ldx = np.linalg.slogdet(XtX)
        return dict(logdet=logdet, ldx=ldx, C=C, beta=beta, VX=VX, Vr=Vr, rVr=rVr, Vinv=Vinv)

    # -- profiled deviance in relative Cholesky parameters ---------------------
    def _deltas(self, theta: np.ndarray) -> list[np.ndarray]:
        out, pos = [], 0
        for k, t in enumerate(self.terms):
            L = np.zeros((t.q, t.q))
            for (a, b) in self.tri[k]:
                L[a, b] = theta[pos]
                pos += 1
            out.append(L @ L.T)
        return out

    def _profiled(self, theta: np.ndarray) -> float:
        try:
            g = self._gls(self._covs(1.0, self._deltas(theta)))
        except np.linalg.LinAlgError:
            return 1e30
        if not np.isfinite(g["rVr"]) or g["rVr"] <= 0:
            return 1e30
        return g["logdet"] + g["ldx"] + (self.n - self.p) * np.log(g["rVr"])

    def _start_from_statsmodels(self) -> np.ndarray | None:
        if len(self.terms) != 1:
            return None
        import statsmodels.api as sm

        t = self.terms[0]
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = sm.MixedLM(self.y, self.X, groups=t.codes, exog_re=t.Z).fit(
                    reml=True, method=["lbfgs"])
            delta = np.asarray(res.cov_re) / res.scale
            L = np.linalg.cholesky(delta + 1e-8 * np.eye(t.q))
            return np.array([L[a, b] for (a, b) in self.tri[0]])
        except Exception:
            return None

    def fit(self):
        starts = []
        sm_start = self._start_from_statsmodels()
        if sm_start is not None:
            starts.append(sm_start)
        default = []
        for k, t in enumerate(self.terms):
            default += [0.5 if a == b else 0.0 for (a, b) in self.tri[k]]
        starts.append(np.array(default))
        bounds = []
        for k, t in enumerate(self.terms):
            bounds += [(0.0, None) if a == b else (None, None) for (a, b) in self.tri[k]]
        best = None
        for s in starts:
            if s.size == 0:
                best = (self._profiled(s), s)
                break
            r = minimize(self._profiled, s, method="L-BFGS-B", bounds=bounds,
                         options=dict(maxiter=1000, ftol=1e-15, gtol=1e-10, maxfun=20000))
            r2 = minimize(self._profiled, r.x, method="Nelder-Mead",
                          options=dict(xatol=1e-9, fatol=1e-13, maxiter=4000))
            cand = (r.fun, r.x) if r.fun <= r2.fun else (r2.fun, r2.x)
            if best is None or cand[0] < best[0] - 1e-12:
                best = cand
        theta = best[1]
        deltas = self._deltas(theta)
        g = self._gls(self._covs(1.0, deltas))
        s2 = g["rVr"] / (self.n - self.p)
        self.s2 = s2
        self.G = [s2 * d for d in deltas]
        self.beta = g["beta"]
        self.theta = theta
        return self

    # -- Satterthwaite: REML deviance in (sigma^2, relative Cholesky factors) ---------------
    def _active(self):
        """(term, a, b, position in theta) for every parameter; (-1, 0, 0, -1) is sigma^2.
        Parameters at the zero bound (a variance component estimated as zero) stay in: the
        deviance is quadratic in them there, their gradient contribution vanishes and the
        pseudo-inverse of the Hessian removes them, so they do not affect the other degrees
        of freedom."""
        params = [(-1, 0, 0, -1)]
        pos = 0
        for k in range(len(self.terms)):
            for (a, b) in self.tri[k]:
                params.append((k, a, b, pos))
                pos += 1
        return params

    def _Ls(self, theta):
        out, pos = [], 0
        for k, t in enumerate(self.terms):
            L = np.zeros((t.q, t.q))
            for (a, b) in self.tri[k]:
                L[a, b] = theta[pos]
                pos += 1
            out.append(L)
        return out

    def _model_at(self, params, phi):
        theta = self.theta.copy()
        for prm, v in zip(params[1:], phi[1:]):
            theta[prm[3]] = v
        Ls = self._Ls(theta)
        return phi[0], Ls, [phi[0] * L @ L.T for L in Ls]

    def _dV(self, params, s2, Ls):
        """dV/dparam for every block, parameter-major."""
        out = []
        V0 = self._covs(1.0, [L @ L.T for L in Ls])  # V = s2 * V0, so dV/ds2 = V0
        for (k, a, b, _) in params:
            mats = []
            if k >= 0:
                L = Ls[k]
                E = np.zeros((L.shape[0],) * 2)
                E[a, b] = 1.0
                dG = s2 * (E @ L.T + L @ E.T)
            for blk in self.blocks:
                n_b = blk.idx.size
                if k < 0:
                    mats = V0
                    break
                D = np.zeros((n_b, n_b))
                for pt in blk.parts:
                    if pt.term == k:
                        D[np.ix_(pt.rows, pt.rows)] += pt.Z @ dG @ pt.Z.T
                mats.append(D)
            out.append(mats)
        return out

    def _grad(self, params, phi):
        s2, Ls, Gs = self._model_at(params, phi)
        dV = self._dV(params, s2, Ls)
        g = self._gls(self._covs(s2, Gs), need_inverse=True)
        C = g["C"]
        grad = np.empty(len(params))
        for i, mats in enumerate(dV):
            tot = 0.0
            for j, D in enumerate(mats):
                Vi, vx, vr = g["Vinv"][j], g["VX"][j], g["Vr"][j]
                tot += np.sum(Vi * D) - np.sum(C * (vx.T @ D @ vx)) - vr @ D @ vr
            grad[i] = tot
        return grad

    def _varpar(self):
        """Interior parameters, dV/dparam at the estimate and the asymptotic covariance of the
        parameters (2 H^-1 of the REML deviance; Hessian by central differences of the
        analytic gradient)."""
        if getattr(self, "_vp", None) is not None:
            return self._vp
        params = self._active()
        phi0 = np.array([self.s2] + [self.theta[pr[3]] for pr in params[1:]])
        m = phi0.size
        H = np.empty((m, m))
        for j in range(m):
            h = 1e-5 * max(abs(phi0[j]), 1e-2)
            up, dn = phi0.copy(), phi0.copy()
            up[j] += h
            dn[j] -= h
            H[:, j] = (self._grad(params, up) - self._grad(params, dn)) / (2 * h)
        H = (H + H.T) / 2
        A = 2.0 * np.linalg.pinv(H)
        _, Ls, _ = self._model_at(params, phi0)
        self._vp = (params, self._dV(params, self.s2, Ls), A)
        return self._vp

    def satterthwaite(self, L: np.ndarray):
        """Satterthwaite DF of the t test of each row of L (contrasts of beta)."""
        params, dV, A = self._varpar()
        g = self._gls(self._covs(self.s2, self.G))
        C = g["C"]
        dfs = np.empty(L.shape[0])
        for r, l in enumerate(L):
            Cl = C @ l
            var = float(l @ Cl)
            u = [vx @ Cl for vx in g["VX"]]
            grad = np.array([sum(ub @ D @ ub for ub, D in zip(u, mats)) for mats in dV])
            denom = float(grad @ A @ grad)
            dfs[r] = 2 * var**2 / denom if denom > 0 else np.inf
        return dfs


def _order_like_formula(Xdm: pd.DataFrame, fixed: str) -> pd.DataFrame:
    """Columns in formula order (main effects before interactions), as MATLAB lists them;
    patsy puts terms with categorical factors first. The term slices are recomputed from the
    returned column names, see ``_term_slices``."""
    import patsy

    di = Xdm.design_info
    terms = patsy.ModelDesc.from_formula("0 ~ " + fixed).rhs_termlist
    terms = sorted(terms, key=lambda t: len(t.factors))
    cols, spans, pos = [], {}, 0
    for t in terms:
        sl = di.term_name_slices[t.name()]
        names = list(Xdm.columns[sl])
        cols += names
        spans[t.name()] = slice(pos, pos + len(names))
        pos += len(names)
    out = Xdm[cols]
    out.attrs["term_spans"] = spans
    return out


def _re_design(lhs: str, data: pd.DataFrame) -> pd.DataFrame:
    import patsy

    if lhs.replace(" ", "") in ("1", "1+1"):
        return pd.DataFrame({"Intercept": np.ones(len(data))}, index=data.index)
    return patsy.dmatrix(lhs, _prepare_data(data), return_type="dataframe", NA_action="drop")


def _build_terms(data, re_specs, keep_idx) -> list[_Term]:
    import patsy

    terms = []
    for lhs, grp in re_specs:
        names = [s.strip() for s in grp.split(":")]
        gcol = data[names[0]].astype(str)
        for nm in names[1:]:
            gcol = gcol + ":" + data[nm].astype(str)
        gcol = gcol.loc[keep_idx]
        codes, levels = pd.factorize(gcol, sort=True)
        Z = _re_design(lhs, data.loc[keep_idx])
        terms.append(_Term(grp, codes, list(levels), Z.to_numpy(float),
                           _matlab_names(list(Z.columns))))
    return terms


def mixed_effects(data: pd.DataFrame, formula: str, *, dfmethod: str = "satterthwaite",
                  alpha: float = 0.05) -> MixedModelResult:
    """REML linear mixed model (``StatisticalTest.mixedEffects`` / ``fitlme``).

    ``formula`` is Wilkinson notation with MATLAB-style random terms, e.g.
    ``"y ~ DIV * Mutation + (1|CultureID)"``, ``"y ~ x + (x|culture)"`` (correlated intercept
    and slope), ``"y ~ x + (1|a) + (1|b)"`` (crossed) or ``(1|a:b)`` (nested). String,
    categorical and boolean columns are treatment-coded with the alphabetically first level as
    reference and named ``Var_Level`` (``DIV:Mutation_B``) as in MATLAB. Rows with missing
    values in used variables are dropped.

    The fit starts from statsmodels' ``MixedLM`` (single random-effects term) and is polished
    on the profiled REML criterion. Inference: ``dfmethod="satterthwaite"`` computes degrees of
    freedom as lmerTest does, from the gradient of the covariance of the fixed effects with
    respect to the variance parameters and the inverse Hessian of the REML deviance (variance
    components estimated at zero are held fixed); ``"residual"`` uses ``N - p``. The ANOVA table
    tests each term's own coefficients (``L beta = 0``, treatment coding, as MATLAB), with
    multi-df terms using lmerTest's eigen-decomposition rule for the denominator DF.
    """
    import patsy

    if dfmethod not in ("satterthwaite", "residual"):
        raise ValueError("dfmethod must be 'satterthwaite' or 'residual'")
    lhs, fixed, re_specs = _parse_formula(formula)
    data = data.reset_index(drop=True)
    ydm, Xdm = patsy.dmatrices(f"{lhs} ~ {fixed}", _prepare_data(data), return_type="dataframe",
                               NA_action="drop")
    keep = ydm.index
    for lhs_re, grp in re_specs:
        for c in grp.split(":"):
            if c.strip() not in data.columns:
                raise ValueError(f"grouping variable {c.strip()!r} not in data")
            keep = keep.intersection(data.index[data[c.strip()].notna()])
        keep = keep.intersection(_re_design(lhs_re, data).index)
    ydm, Xdm = patsy.dmatrices(f"{lhs} ~ {fixed}", _prepare_data(data.loc[keep]),
                               return_type="dataframe", NA_action="raise")
    Xdm = _order_like_formula(Xdm, fixed)
    y = ydm.to_numpy(float).ravel()
    X = Xdm.to_numpy(float)
    terms = _build_terms(data, re_specs, keep)
    n, p = X.shape
    model = _LMM(y, X, terms).fit()

    g = model._gls(model._covs(model.s2, model.G))
    C, beta = g["C"], g["beta"]
    se = np.sqrt(np.diag(C))
    names = _matlab_names(list(Xdm.columns))
    if dfmethod == "satterthwaite":
        df = model.satterthwaite(np.eye(p))
    else:
        df = np.full(p, float(n - p))
    tstat = beta / se
    pval = 2 * sps.t.sf(np.abs(tstat), df)
    crit = sps.t.ppf(1 - alpha / 2, df)
    fe = pd.DataFrame(dict(Name=names, Estimate=beta, SE=se, tStat=tstat, DF=df, pValue=pval,
                           Lower=beta - crit * se, Upper=beta + crit * se))

    # per-term F tests
    term_rows = []
    for tname, sl in Xdm.attrs["term_spans"].items():
        idx = np.arange(sl.start, sl.stop)
        L = np.eye(p)[idx]
        r = idx.size
        Lb = L @ beta
        M = L @ C @ L.T
        if r == 1:
            F = float(Lb[0] ** 2 / M[0, 0])
            d2 = float(df[idx[0]])
        else:
            F = float(Lb @ np.linalg.solve(M, Lb) / r)
            if dfmethod == "satterthwaite":
                d, P = np.linalg.eigh((M + M.T) / 2)
                nu = model.satterthwaite(P.T @ L)
                nu_ok = nu[nu > 2]
                if nu_ok.size == r:
                    eq = float(np.sum(nu / (nu - 2)))
                    d2 = 2 * eq / (eq - r) if eq > r else np.nan
                else:
                    d2 = np.nan
            else:
                d2 = float(n - p)
        term_rows.append((_clean_term_name(tname), F, r, d2, float(sps.f.sf(F, r, d2))))
    at = pd.DataFrame(term_rows, columns=["Term", "FStat", "DF1", "DF2", "pValue"])

    # Nakagawa & Schielzeth R2 as in StatisticalTest.mixedEffects
    s_fixed = float(np.var(X @ beta, ddof=1)) if n > 1 else 0.0
    s_rand = float(sum(np.trace(G) for G in model.G))
    tot = s_fixed + s_rand + model.s2
    ll = -0.5 * (model._profiled(model.theta) + (n - p) * (1 + np.log(2 * np.pi / (n - p))))
    return MixedModelResult(
        formula=formula, fixed_effects=fe, anova_table=at,
        random_covariance=[G.copy() for G in model.G], random_terms=[t.name for t in terms],
        sigma2=float(model.s2), R2_marginal=s_fixed / tot, R2_conditional=(s_fixed + s_rand) / tot,
        loglik=float(ll), dfmethod=dfmethod, n_obs=n,
        varpar_cov=model._varpar()[2])


def mixed_effects_features(df: pd.DataFrame, features, rhs: str, *, correction: str = "fdr",
                           alpha: float = 0.05) -> pd.DataFrame:
    """Fit ``feature ~ rhs`` (``rhs`` as in :func:`mixed_effects`, including random terms) for
    each feature; long table of fixed effects with ``pAdj`` corrected across features within
    each coefficient (the intercept is not corrected). Failed fits give NaN rows."""
    rows = []
    for f in features:
        d = df.copy()
        d["_y_"] = d[f]
        try:
            r = mixed_effects(d, f"_y_ ~ {rhs}", alpha=alpha)
            fe = r.fixed_effects.copy()
            fe.insert(0, "Feature", f)
            rows.append(fe)
        except (ValueError, np.linalg.LinAlgError):
            rows.append(pd.DataFrame([dict(Feature=f, Name=np.nan)]))
    out = pd.concat(rows, ignore_index=True)
    out["pAdj"] = np.nan
    for name, idx in out.groupby("Name").groups.items():
        out.loc[idx, "pAdj"] = correct_pvalues(out.loc[idx, "pValue"].to_numpy(float), correction)
    return out
