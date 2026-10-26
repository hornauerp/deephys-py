"""catch22 feature family (MATLAB ``computeCatch22``).

The 22 canonical time-series features of the binned spike counts: per unit (columns
``SC_<name>``) and of the pooled network activity (plain ``<name>``). Without the two
catch24 extras (mean and SD of the counts), which the activity features already hold.
Computed by ``pycatch22`` (catch22 v1.0) and named by its v1.0 feature names. MATLAB DeePhys
vendors catch22 before v1.0, which named eight features differently and defined several of them
differently (v1.0 matches hctsa), so these columns are not comparable with MATLAB's.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pycatch22

from .acg import round_half_away
from .registry import FamilyParams, FamilyResult, FeatureContext, register

CATCH22_NAMES = tuple(f["name"] for f in pycatch22.feature_table())
UNIT_COLUMNS = tuple("SC_" + n for n in CATCH22_NAMES)


class Catch22Params(FamilyParams):
    bin_size_s: float = 0.1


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
    out = pycatch22.catch22_all(np.asarray(binned, dtype=float).tolist(), catch24=False)
    got = dict(zip(out["names"], out["values"]))
    return np.array([np.nan if got.get(n) is None else float(got[n]) for n in CATCH22_NAMES])


@register("catch22", "1", Catch22Params, level=["unit", "network"])
def catch22(ctx: FeatureContext, p: Catch22Params) -> FamilyResult:
    """catch22 time-series features of the binned spike counts, per unit and pooled."""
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
