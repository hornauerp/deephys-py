"""Statistics against a MATLAB reference (stats_reference.mat, produced with MATLAB DeePhys).

Rank, t and ANOVA tests and the corrections are compared to rounding error. Mixed models agree
with ``fitlme`` (REML, Satterthwaite) to optimiser tolerance; Lilliefors p-values differ by
design (different table).
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.io as sio

from deephys.ml import stats as st

REF = Path(__file__).parent / "data" / "stats_reference.mat"


@pytest.fixture(scope="module")
def ref():
    return sio.loadmat(REF, squeeze_me=True, struct_as_record=False)


def vec(a):
    return np.atleast_1d(np.asarray(a, float)).ravel()


def cells(a):
    return [vec(c) for c in np.atleast_1d(a)]


def close(actual, expected, rtol=1e-8, atol=1e-12):
    np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol, equal_nan=True)


METHODS = [None, "exact", "approximate"]
TAILS = ["both", "right", "left"]


# ---------------------------------------------------------------- rank tests

def test_ranksum_grid(ref):
    xs, ys = cells(ref["rs_x"]), cells(ref["rs_y"])
    rows = ref["rs_rows"]
    assert len(rows) > 300
    for c, m, t, p, w, z in rows:
        c, m, t = int(c) - 1, int(m) - 1, int(t) - 1
        r = st.ranksum(xs[c], ys[c], method=METHODS[m], tail=TAILS[t])
        close(r.p, p, 1e-8, 1e-14)
        close(r.ranksum, w, 1e-10)
        close(r.zval, z, 1e-10)


def test_ranksum_method_rule():
    rng = np.random.default_rng(0)
    assert st.ranksum(rng.normal(size=9), rng.normal(size=10)).method == "exact"
    assert st.ranksum(rng.normal(size=10), rng.normal(size=10)).method == "approximate"
    assert st.ranksum(rng.normal(size=9), rng.normal(size=11)).method == "approximate"
    assert st.ranksum(rng.normal(size=3), rng.normal(size=30)).method == "approximate"
    assert st.ranksum(rng.normal(size=3), rng.normal(size=30), method="exact").method == "exact"


def test_ranksum_errors():
    with pytest.raises(ValueError):
        st.ranksum([np.nan], [1.0, 2.0])
    with pytest.raises(ValueError):
        st.ranksum([1.0], [2.0], tail="up")
    with pytest.raises(ValueError):
        st.ranksum([1.0], [2.0], method="oldexact")


def test_signrank_grid(ref):
    xs, ys = cells(ref["sr_x"]), cells(ref["sr_y"])
    rows = ref["sr_rows"]
    assert len(rows) > 200
    for c, m, t, p, w, z in rows:
        c, m, t = int(c) - 1, int(m) - 1, int(t) - 1
        y = ys[c] if ys[c].size else None
        r = st.signrank(xs[c], y, method=METHODS[m], tail=TAILS[t])
        close(r.p, p, 1e-8, 1e-14)
        close(r.signedrank, w, 1e-10)
        close(r.zval, z, 1e-10)


def test_signrank_rules():
    x = np.arange(1.0, 17.0)
    assert st.signrank(x[:15], x[:15] + np.arange(15) * 0.1 + 0.05).method == "exact"
    assert st.signrank(x, x + np.arange(16) * 0.1 + 0.05).method == "approximate"
    r = st.signrank(x, x)  # all zero differences
    assert r.p == 1.0 and r.signedrank == 0.0
    with pytest.raises(ValueError):
        st.signrank([np.nan], [1.0])


def test_tiedrank_tolerance():
    r, adj = st.tiedrank([1.0, 1.0 + 1.5e-9], tol=[1e-9, 1e-9])
    np.testing.assert_allclose(r, [1.5, 1.5])
    assert adj == 3.0
    r, _ = st.tiedrank([1.0, 1.0 + 1.5e-9], tol=[1e-9, 0.4e-9])
    np.testing.assert_allclose(r, [1.0, 2.0])


def test_kruskalwallis_anova1(ref):
    vs, gs = cells(ref["kw_v"]), cells(ref["kw_g"])
    for c, p1, chi, p2, F, df2 in ref["kw_rows"]:
        c = int(c) - 1
        p, s, _ = st.kruskalwallis(vs[c], gs[c])
        close(p, p1, 1e-8, 1e-14)
        close(s, chi, 1e-10)
        p, s, _, d2 = st.anova1(vs[c], gs[c])
        close(p, p2, 1e-8, 1e-14)
        close(s, F, 1e-10)
        assert d2 == df2


# ---------------------------------------------------------------- t tests

def test_ttest2_grid(ref):
    xs, ys = cells(ref["t2_x"]), cells(ref["t2_y"])
    vts = ["equal", "unequal"]
    for c, v, t, p, tstat, df, lo, hi in ref["t2_rows"]:
        c, v, t = int(c) - 1, int(v) - 1, int(t) - 1
        r = st.ttest2(xs[c], ys[c], vartype=vts[v], tail=TAILS[t])
        close(r.p, p, 1e-8, 1e-14)
        close(r.tstat, tstat, 1e-10)
        close(r.df, df, 1e-10)
        close(r.ci, (lo, hi), 1e-9, 1e-12)


def test_ttest_paired(ref):
    xs, ys = cells(ref["sr_x"]), cells(ref["sr_y"])
    for c, p, t, df in ref["tp_rows"]:
        c = int(c) - 1
        r = st.ttest_paired(xs[c], ys[c])
        close(r.p, p, 1e-8, 1e-14)
        close(r.tstat, t, 1e-10)
        close(r.df, df)


# ---------------------------------------------------------------- Lilliefors

def test_lillietest_statistic_and_pvalue_difference(ref):
    xs = cells(ref["ll_x"])
    for c, h, p, ks, cv in ref["ll_rows"]:
        r = st.lillietest(xs[int(c) - 1])
        close(r.ksstat, ks, 1e-10)
        if p < 0.5:
            assert abs(r.p - p) < 0.03
        else:  # MATLAB caps the p-value at 0.5
            assert r.p >= 0.3
        if abs(p - 0.05) > 0.03:
            assert r.h == bool(h)


def test_lillietest_needs_four_values():
    with pytest.raises(ValueError):
        st.lillietest([1.0, 2.0, 3.0])


# ---------------------------------------------------------------- corrections

def test_corrections_match_matlab(ref):
    for p, fdr, holm in zip(ref["cp_p"], ref["cp_fdr"], ref["cp_holm"]):
        p = vec(p)
        close(st.fdr_correction(p), vec(fdr), 1e-12)
        close(st.holm_correction(p), vec(holm), 1e-12)


def test_corrections_nan_not_counted():
    p = np.array([0.01, np.nan, 0.04, 0.03])
    f = st.fdr_correction(p)
    assert np.isnan(f[1])
    np.testing.assert_allclose(f[[0, 2, 3]], st.fdr_correction(p[[0, 2, 3]]))
    h = st.holm_correction(p)
    np.testing.assert_allclose(h[[0, 2, 3]], st.holm_correction(p[[0, 2, 3]]))
    b = st.bonferroni_correction(p)
    np.testing.assert_allclose(b[[0, 2, 3]], np.minimum(p[[0, 2, 3]] * 3, 1))
    assert np.isnan(b[1])
    assert np.isnan(st.fdr_correction([np.nan, np.nan])).all()
    assert st.fdr_correction([]).size == 0
    np.testing.assert_array_equal(st.correct_pvalues(p, "none"), p)


# ---------------------------------------------------------------- StatisticalTest

def test_compare_groups_matches_matlab(ref):
    vs, gs, cls = cells(ref["cg_v"]), cells(ref["cg_g"]), list(np.atleast_1d(ref["cg_cl"]))
    tests = list(ref["cg_test"])
    for i, row in enumerate(ref["cg_rows"]):
        cl = vec(cls[i]) if np.size(cls[i]) else None
        r = st.compare_groups(vs[i], gs[i], test=tests[i], clusters=cl)
        p, stat, d, m1, m2, md1, md2, n1, n2, sig = row
        close(r.p, p, 1e-8, 1e-14)
        close(r.effect_size, d, 1e-10)
        close(r.group_means, [m1, m2], 1e-10)
        close(r.group_medians, [md1, md2], 1e-10)
        close(r.group_ns, [n1, n2])
        assert r.significant == bool(sig)
        if np.isnan(stat):
            # MATLAB returns an empty stat for the exact rank-sum; here it is the rank sum
            assert r.test_name == "ranksum" and np.isfinite(r.stat)
        else:
            close(r.stat, stat, 1e-10)


def test_compare_groups_auto_selection(ref):
    names = list(ref["cg_names"])
    vs, gs = cells(ref["cg_v"]), cells(ref["cg_g"])
    tests = list(ref["cg_test"])
    for i, name in enumerate(names):
        if tests[i] == "auto":
            # the Lilliefors p-values differ slightly, but not for these clear-cut cases
            r = st.compare_groups(vs[i], gs[i], test="auto")
            assert r.test_name == name


def test_compare_groups_validation():
    with pytest.raises(ValueError):
        st.compare_groups([1.0, 2.0, 3.0], ["a", "b", "c"])
    with pytest.raises(ValueError):
        st.compare_groups([1.0, 2.0, 3.0, 4.0], ["a", "a", "b", "b"],
                          clusters=["c1", "c2", "c1", "c2"])  # cluster in two groups


def test_compare_groups_string_labels_and_missing():
    rng = np.random.default_rng(1)
    v = np.r_[rng.normal(size=10), rng.normal(size=12) + 2]
    g = np.array(["wt"] * 10 + ["ko"] * 12, dtype=object)
    v[2] = np.nan
    g[5] = None
    r = st.compare_groups(v, g, test="ranksum")
    assert list(r.group_labels) == ["ko", "wt"]
    assert r.group_ns.tolist() == [12, 8]


def test_anova_groups_matches_matlab(ref):
    vs, gs = cells(ref["an_v"]), cells(ref["an_g"])
    tests = list(ref["an_test"])
    corrs = ["bonferroni", "holm", "fdr", "none"]
    for (c, k, p, stat, is_anova), ph in zip(ref["an_rows"], ref["an_ph"]):
        c, k = int(c) - 1, int(k) - 1
        r = st.anova_groups(vs[c], gs[c], test=tests[c], correction=corrs[k])
        close(r.p_omnibus, p, 1e-8, 1e-14)
        close(r.stat, stat, 1e-10)
        if tests[c] != "auto":
            assert (r.test_name == "anova") == bool(is_anova)
        ph = np.atleast_2d(ph)
        close(r.posthoc["p_raw"].to_numpy(), ph[:, 0], 1e-8, 1e-14)
        close(r.posthoc["p_corrected"].to_numpy(), ph[:, 1], 1e-8, 1e-14)


def test_paired_comparison_matches_matlab(ref):
    pre, post = cells(ref["pc_pre"]), cells(ref["pc_post"])
    ids, tests = list(np.atleast_1d(ref["pc_ids"])), list(ref["pc_test"])
    names = list(ref["pc_names"])
    for i, row in enumerate(ref["pc_rows"]):
        pid = vec(ids[i]) if np.size(ids[i]) else None
        r = st.paired_comparison(pre[i], post[i], pid, test=tests[i])
        p, stat, d, md, mdn, n, sig = row
        close(r.p, p, 1e-8, 1e-14)
        close(r.effect_size, d, 1e-10)
        close(r.mean_diff, md, 1e-10)
        close(r.median_diff, mdn, 1e-10)
        assert r.n_pairs == int(n)
        assert r.significant == bool(sig)
        assert r.test_name == names[i]
        if not np.isnan(stat):
            close(r.stat, stat, 1e-10)


def test_paired_comparison_ids_by_name():
    pre = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    post = pre + np.array([0.5, 0.7, np.nan, 0.4, 0.9, 0.8])
    r = st.paired_comparison(pre, post, ["a", "b", "c", "d", "e", "f"], test="signrank")
    assert r.n_pairs == 5
    with pytest.raises(ValueError):
        st.paired_comparison(pre, post, ["a", "a", "c", "d", "e", "f"])


def test_compare_features_table():
    rng = np.random.default_rng(3)
    n = 40
    df = pd.DataFrame({
        "group": ["a"] * n + ["b"] * n,
        "f1": np.r_[rng.normal(size=n), rng.normal(size=n) + 1.5],
        "f2": rng.normal(size=2 * n),
        "f3": np.r_[rng.normal(size=n), np.full(n, np.nan)],
    })
    out = st.compare_features(df, ["f1", "f2", "f3"], "group")
    assert list(out["Feature"]) == ["f1", "f2", "f3"]
    assert {"p", "stat", "test_name", "effect_size", "group_means", "p_corrected",
            "significant"} <= set(out.columns)
    assert np.isnan(out.loc[2, "p"]) and np.isnan(out.loc[2, "p_corrected"])
    # correction ignores the untestable feature
    np.testing.assert_allclose(out["p_corrected"].to_numpy()[:2],
                               st.fdr_correction(out["p"].to_numpy()[:2]))
    assert out.loc[0, "significant"] and not out.loc[1, "significant"]
    direct = st.compare_groups(df["f1"], df["group"])
    assert out.loc[0, "p"] == direct.p
    three = df.assign(group=["a", "b", "c"] * (2 * n // 3) + ["a"] * (2 * n % 3))
    o3 = st.compare_features(three, ["f1"], "group", correction="holm")
    assert o3.loc[0, "test_name"] in ("anova", "kruskalwallis")


# ---------------------------------------------------------------- mixed models

def mm_cases(ref):
    for o in np.atleast_1d(ref["mm"]):
        data = pd.DataFrame({k: np.atleast_1d(getattr(o.data, k)) for k in o.data._fieldnames})
        yield o, data


def test_mixed_models_match_fitlme(ref):
    n_cases = 0
    for o, data in mm_cases(ref):
        r = st.mixed_effects(data, o.formula)
        fe = r.fixed_effects
        c = np.atleast_2d(o.coef)
        assert list(fe["Name"]) == list(np.atleast_1d(o.names)), o.name
        np.testing.assert_allclose(fe["Estimate"], c[:, 0], rtol=1e-6, err_msg=o.name)
        np.testing.assert_allclose(fe["SE"], c[:, 1], rtol=1e-5, err_msg=o.name)
        np.testing.assert_allclose(fe["tStat"], c[:, 2], rtol=1e-5, err_msg=o.name)
        np.testing.assert_allclose(fe["DF"], c[:, 3], rtol=1e-4, err_msg=o.name)
        np.testing.assert_allclose(fe["pValue"], c[:, 4], rtol=1e-3, atol=1e-6, err_msg=o.name)
        np.testing.assert_allclose(fe["Lower"], c[:, 5], rtol=1e-4, atol=1e-6, err_msg=o.name)
        np.testing.assert_allclose(fe["Upper"], c[:, 6], rtol=1e-4, atol=1e-6, err_msg=o.name)
        a = np.atleast_2d(o.anova)
        at = r.anova_table
        assert list(at["Term"]) == list(np.atleast_1d(o.terms)), o.name
        np.testing.assert_allclose(at["FStat"], a[:, 0], rtol=1e-5, err_msg=o.name)
        np.testing.assert_allclose(at["DF1"], a[:, 1])
        np.testing.assert_allclose(at["DF2"], a[:, 2], rtol=1e-4, err_msg=o.name)
        np.testing.assert_allclose(at["pValue"], a[:, 3], rtol=1e-3, atol=1e-6, err_msg=o.name)
        np.testing.assert_allclose(r.sigma2, o.mse, rtol=1e-6, err_msg=o.name)
        psi = o.psi if isinstance(o.psi, np.ndarray) and o.psi.dtype == object else [o.psi]
        for got, want in zip(r.random_covariance, psi):
            np.testing.assert_allclose(got, np.atleast_2d(want), rtol=1e-4, atol=1e-8,
                                       err_msg=o.name)
        np.testing.assert_allclose([r.R2_marginal, r.R2_conditional], o.r2, rtol=1e-4,
                                   err_msg=o.name)
        np.testing.assert_allclose(r.loglik, o.loglik, rtol=1e-8, err_msg=o.name)
        n_cases += 1
    assert n_cases >= 10


def test_mixed_model_boundary_uses_residual_df(ref):
    o = next(o for o in np.atleast_1d(ref["mm"]) if o.name == "boundary_3v3")
    data = pd.DataFrame({k: np.atleast_1d(getattr(o.data, k)) for k in o.data._fieldnames})
    r = st.mixed_effects(data, o.formula)
    assert r.random_covariance[0][0, 0] == pytest.approx(0.0, abs=1e-8)
    np.testing.assert_allclose(r.fixed_effects["DF"], len(data) - 2, rtol=1e-6)


def test_mixed_model_agrees_with_statsmodels():
    import statsmodels.formula.api as smf

    rng = np.random.default_rng(5)
    cult = np.repeat(np.arange(8), [10, 25, 7, 18, 12, 30, 9, 15])
    mut = np.where(cult < 4, "wt", "ko")
    y = 1 + 0.7 * (mut == "ko") + rng.normal(size=8)[cult] * 0.8 + rng.normal(size=cult.size)
    df = pd.DataFrame(dict(y=y, Mutation=mut, Culture=cult.astype(str)))
    r = st.mixed_effects(df, "y ~ Mutation + (1|Culture)")
    m = smf.mixedlm("y ~ C(Mutation)", df, groups=df["Culture"]).fit(reml=True)
    np.testing.assert_allclose(r.fixed_effects["Estimate"], m.fe_params.to_numpy(), rtol=1e-5)
    np.testing.assert_allclose(r.fixed_effects["SE"], m.bse_fe.to_numpy(), rtol=1e-4)
    np.testing.assert_allclose(r.random_covariance[0][0, 0], m.cov_re.iloc[0, 0], rtol=1e-3)
    np.testing.assert_allclose(r.sigma2, m.scale, rtol=1e-4)
    # reference level is the alphabetically first one
    assert list(r.fixed_effects["Name"]) == ["(Intercept)", "Mutation_wt"]


def test_mixed_model_options_and_robustness():
    rng = np.random.default_rng(6)
    cult = np.repeat(np.arange(6), 12)
    df = pd.DataFrame(dict(y=rng.normal(size=72) + rng.normal(size=6)[cult],
                           g=np.where(cult < 3, "a", "b"), c=cult, x=rng.normal(size=72)))
    df.loc[3, "y"] = np.nan
    df.loc[10, "x"] = np.nan
    r = st.mixed_effects(df, "y ~ g + x + (1|c)")
    assert r.n_obs == 70
    rr = st.mixed_effects(df, "y ~ g + x + (1|c)", dfmethod="residual")
    np.testing.assert_allclose(rr.fixed_effects["DF"], 70 - 3)
    np.testing.assert_allclose(rr.fixed_effects["Estimate"], r.fixed_effects["Estimate"])
    # the between-culture effect has far fewer DF than the units
    assert r.fixed_effects.set_index("Name").loc["g_b", "DF"] < 12
    # t^2 == F for single-df terms
    t = r.fixed_effects.set_index("Name")
    a = r.anova_table.set_index("Term")
    np.testing.assert_allclose(a.loc["g", "FStat"], t.loc["g_b", "tStat"] ** 2, rtol=1e-8)
    with pytest.raises(ValueError):
        st.mixed_effects(df, "y ~ g + (1|nope)")
    with pytest.raises(ValueError):
        st.mixed_effects(df, "y ~ g", dfmethod="kenward")


def test_mixed_effects_features_table():
    rng = np.random.default_rng(7)
    cult = np.repeat(np.arange(8), 15)
    df = pd.DataFrame(dict(g=np.where(cult < 4, "a", "b"), c=cult.astype(str)))
    ce = rng.normal(size=8)[cult]
    df["f1"] = rng.normal(size=cult.size) + ce + 2.0 * (df["g"] == "b")
    df["f2"] = rng.normal(size=cult.size) + ce
    out = st.mixed_effects_features(df, ["f1", "f2"], "g + (1|c)")
    sub = out[out["Name"] == "g_b"]
    assert len(sub) == 2
    np.testing.assert_allclose(sub["pAdj"].to_numpy(), st.fdr_correction(sub["pValue"].to_numpy()))
    assert sub.set_index("Feature").loc["f1", "pValue"] < sub.set_index("Feature").loc["f2", "pValue"]
