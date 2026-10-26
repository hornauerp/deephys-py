"""catch22 feature family (MATLAB ``computeCatch22``).

The 22 canonical time-series features of the binned spike counts: per unit (columns
``SC_<name>``) and of the pooled network activity (plain ``<name>``). Without the two
catch24 extras (mean and SD of the counts), which the activity features already hold.
Needs the optional ``pycatch22`` package (``pip install deephys[catch22]``).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .acg import round_half_away
from .registry import FamilyParams, FamilyResult, FeatureContext, register

CATCH22_NAMES = (
    "DN_HistogramMode_5", "DN_HistogramMode_10", "CO_f1ecac", "CO_FirstMin_ac",
    "CO_HistogramAMI_even_2_5", "CO_trev_1_num", "MD_hrv_classic_pnn40",
    "SB_BinaryStats_mean_longstretch1", "SB_TransitionMatrix_3ac_sumdiagcov",
    "PD_PeriodicityWang_th0_01", "CO_Embed2_Dist_tau_d_expfit_meandiff",
    "IN_AutoMutualInfoStats_40_gaussian_fmmi", "FC_LocalSimple_mean1_tauresrat",
    "DN_OutlierInclude_p_001_mdrmd", "DN_OutlierInclude_n_001_mdrmd",
    "SP_Summaries_welch_rect_area_5_1", "SB_BinaryStats_diff_longstretch0",
    "SB_MotifThree_quantile_hh", "SC_FluctAnal_2_rsrangefit_50_1_logi_prop_r1",
    "SC_FluctAnal_2_dfa_50_1_2_logi_prop_r1", "SP_Summaries_welch_rect_centroid",
    "FC_LocalSimple_mean3_stderr")
UNIT_COLUMNS = tuple("SC_" + n for n in CATCH22_NAMES)


class Catch22Params(FamilyParams):
    bin_size_s: float = 0.1


def _pycatch22():
    try:
        import pycatch22
    except ImportError as e:  # pragma: no cover - depends on the environment
        raise ImportError("The 'catch22' feature family needs the optional package pycatch22: "
                          "install it with `pip install deephys[catch22]`.") from e
    return pycatch22


def binned_counts(spike_times: np.ndarray, duration: float, bin_size: float) -> np.ndarray:
    """MATLAB ``histcounts(t, linspace(0, duration, round(duration/bin_size) + 1))``."""
    n_bins = int(round_half_away(duration / bin_size))
    edges = np.linspace(0.0, duration, n_bins + 1)
    t = np.asarray(spike_times, dtype=float)
    t = t[~np.isnan(t)]
    k = np.searchsorted(edges, t, side="right") - 1
    k[t == edges[-1]] = n_bins - 1  # last bin is closed
    k = k[(k >= 0) & (k < n_bins)]
    return np.bincount(k, minlength=n_bins).astype(float)


def catch22_features(binned: np.ndarray) -> np.ndarray:
    """The 22 features of a signal in ``CATCH22_NAMES`` order (NaN where undefined)."""
    out = _pycatch22().catch22_all(np.asarray(binned, dtype=float).tolist(), catch24=False)
    got = dict(zip(out["names"], out["values"]))
    return np.array([np.nan if got.get(n) is None else float(got[n]) for n in CATCH22_NAMES])


@register("catch22", "1", Catch22Params, level=["unit", "network"])
def catch22(ctx: FeatureContext, p: Catch22Params) -> FamilyResult:
    """catch22 time-series features of the binned spike counts, per unit and pooled."""
    _pycatch22()
    rows = []
    for u in ctx.unit_ids:
        t = np.asarray(ctx.spike_times.get(int(u), np.empty(0)), dtype=float)
        if len(t) <= 2:  # as the activity features: too few spikes
            rows.append(np.full(len(CATCH22_NAMES), np.nan))
        else:
            rows.append(catch22_features(binned_counts(t, ctx.duration, p.bin_size_s)))
    unit = pd.DataFrame(np.array(rows, dtype=float).reshape(len(rows), len(CATCH22_NAMES)),
                        columns=list(UNIT_COLUMNS),
                        index=pd.Index(np.asarray(ctx.unit_ids), name="unit_id"))
    t, _ = ctx.sorted_spikes()
    net = catch22_features(binned_counts(t, ctx.duration, p.bin_size_s))
    return FamilyResult(unit=unit, network=dict(zip(CATCH22_NAMES, map(float, net))))
