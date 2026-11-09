"""Cell-type benchmark on a dose-response project: labels, fractions and a responder validation set.

    python validation/celltype_benchmark.py <project> --out <folder> --group-column <col>
        --candidate <value> [--control <value>] [--validation <value>] [options]

Runs the default cell-type path (``deephys.celltype.pipeline.run_celltype``) once per seed on
a project processed by ``deephys run`` / ``deephys import`` and reports the inhibitory fraction
per culture group. Cultures whose ``--group-column`` equals ``--candidate`` (e.g. those
expressing an excitatory DREADD in inhibitory neurons) may provide seeds.

With ``--control`` and ``--validation`` it also scores the labels on an independent set:
units of the validation cultures (e.g. an inhibitory DREADD in inhibitory neurons) that
decrease their rate under the drug count as inhibitory, those that increase as excitatory.
Per culture, the baseline is compared with the two highest doses in ``--bin`` second bins:
log2 fold change with a half-spike pseudocount, minus the culture median (drift), beyond
the 1 % / 99 % quantiles of the control cultures' values and with a rank-sum p below 0.01.
Units below ``--min-rate`` Hz in any of the three recordings are left out, so units that
fall silent under the drug do not decide the thresholds.

Outputs in ``--out``: ``units_<seed>.csv``, ``summary.json`` and ``report.md``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import markdown_table, provenance  # noqa: E402

from deephys.celltype.pipeline import CellTypeParams, assemble_inputs, run_celltype  # noqa: E402


def _group(inp, column: str) -> pd.Series:
    """Culture -> value of ``column`` as text."""
    if column not in inp.rates.columns:
        raise KeyError(f"{column!r} is not a metadata column of the project")
    g = inp.rates.drop_duplicates("culture").set_index("culture")[column]
    return g.map(lambda v: str(int(v)) if isinstance(v, float) and float(v).is_integer()
                 else str(v))


def validation_set(inp, group: pd.Series, control: str, validation: str, bin_s: float = 20.0,
                   min_rate: float = 0.1, quantile: float = 0.01,
                   p_max: float = 0.01) -> pd.DataFrame:
    """Responders of the validation cultures, thresholds calibrated on the control cultures.

    Returns one row per scored unit (index unit_key) with ``lfc_corrected``, ``p``,
    ``increase`` / ``decrease`` and ``truth`` (2 = inhibitory, 1 = excitatory, 0 = neither;
    validation cultures only).
    """
    rows = []
    for cult, cr in inp.rates.groupby("culture"):
        if group.get(cult) not in (control, validation):
            continue
        recs = cr.drop_duplicates("recording_id")[["recording_id", "dose"]]
        base = recs["dose"].min()
        pos = np.sort(recs.loc[recs["dose"] > base, "dose"].unique())
        if pos.size < 2:
            continue
        r0 = recs.loc[recs["dose"] == base, "recording_id"].iloc[0]
        rh = recs.loc[recs["dose"].isin(pos[-2:]), "recording_id"].tolist()
        use = cr[cr["recording_id"].isin([r0, *rh])]
        floor = use.groupby("unit_key")["firing_rate"].min()
        for uk in cr["unit_key"].unique():
            if floor.get(uk, 0.0) < min_rate:
                continue
            cb = inp.counts(uk, r0, bin_s)
            ch = np.concatenate([inp.counts(uk, r, bin_s) for r in rh])
            f0, fh = cb.mean() / bin_s, ch.mean() / bin_s
            lfc = np.log2((fh + 0.5 / ch.size / bin_s) / (f0 + 0.5 / cb.size / bin_s))
            p = (mannwhitneyu(ch, cb, alternative="two-sided").pvalue
                 if (cb.any() or ch.any()) else 1.0)
            rows.append((uk, cult, group[cult], lfc, p))
    t = pd.DataFrame(rows, columns=["unit_key", "culture", "group", "lfc", "p"])
    t = t.set_index("unit_key")
    t["lfc_corrected"] = t["lfc"] - t.groupby("culture")["lfc"].transform("median")
    ctrl = t.loc[t["group"] == control, "lfc_corrected"].dropna()
    hi = np.quantile(ctrl, 1 - quantile, method="hazen")
    lo = np.quantile(ctrl, quantile, method="hazen")
    t["increase"] = (t["lfc_corrected"] > hi) & (t["p"] < p_max)
    t["decrease"] = (t["lfc_corrected"] < lo) & (t["p"] < p_max)
    v = t["group"] == validation
    t["truth"] = np.select([v & t["decrease"], v & t["increase"]], [2, 1], 0)
    t.attrs["thresholds"] = (float(lo), float(hi))
    return t


def score(units: pd.DataFrame, val: pd.DataFrame) -> dict:
    """AUC of P(inhibitory) (when the method gives one) and balanced accuracy of the labels."""
    v = val[val["truth"] > 0].join(units[["label", "p_inhibitory"]], how="inner")
    v = v[np.isfinite(v["label"])]
    out = {"n_inhibitory_truth": int((v["truth"] == 2).sum()),
           "n_excitatory_truth": int((v["truth"] == 1).sum())}
    if out["n_inhibitory_truth"] and out["n_excitatory_truth"]:
        p = v[np.isfinite(v["p_inhibitory"])]
        if (p["truth"] == 2).any() and (p["truth"] == 1).any():
            out["auc"] = float(roc_auc_score(p["truth"] == 2, p["p_inhibitory"]))
        out["balanced_accuracy"] = float(balanced_accuracy_score(v["truth"] == 2, v["label"] == 2))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("project")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dose-column", default="concentration")
    ap.add_argument("--identity-keys", nargs="+", default=["chip_id", "plating_date"])
    ap.add_argument("--group-column", required=True)
    ap.add_argument("--candidate", required=True, help="group value of the seed cultures")
    ap.add_argument("--control", help="group value of the control cultures")
    ap.add_argument("--validation", help="group value of the validation cultures")
    ap.add_argument("--by", help="extra metadata column to report fractions by")
    ap.add_argument("--qc", choices=["strict", "loose"], default="strict",
                    help="strict: Bombcell good and Kilosort good (default); loose: all accepted")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42])
    ap.add_argument("--bin", type=float, default=20.0)
    ap.add_argument("--min-rate", type=float, default=0.1)
    ap.add_argument("--method", choices=["default", "published"], default="default",
                    help="published: celltype.published (needs umap-learn)")
    ap.add_argument("--norm-column", default="culture",
                    help="normalisation groups: a metadata column or 'culture' (default)")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    kw = {} if args.qc == "strict" else {"accepted_types": None, "require_ks_good": False}
    inp = assemble_inputs(args.project, args.dose_column, identity_keys=tuple(args.identity_keys),
                          norm_column=args.norm_column, **kw)
    group = _group(inp, args.group_column)
    by = _group(inp, args.by) if args.by else None
    val = None
    if args.control and args.validation:
        val = validation_set(inp, group, args.control, args.validation, args.bin, args.min_rate)
        val.to_csv(out / "validation_set.csv")
    runs = []
    for seed in args.seeds:
        candidates = group[group == args.candidate].index.tolist()
        if args.method == "published":
            from deephys.celltype.published import published_2026, run_published

            res = run_published(inp, published_2026().model_copy(update={"seed": seed}),
                                candidate_cultures=candidates)
        else:
            res = run_celltype(inp, CellTypeParams(seed=seed), candidate_cultures=candidates)
        u = res.units.copy()
        u["group"] = u["culture"].map(group)
        if by is not None:
            u[args.by] = u["culture"].map(by)
        u.to_csv(out / f"units_{seed}.csv")
        inh = u["label"] == 2
        per_culture = inh.groupby(u["culture"]).mean()
        r = {"seed": seed, "units": int(len(u)), "cultures": int(u["culture"].nunique()),
             "fraction": float(inh.mean()),
             "fraction_composition": (float((u["label_composition"] == 2).mean())
                                      if "label_composition" in u else np.nan),
             "culture_min": float(per_culture.min()), "culture_max": float(per_culture.max()),
             "seeds_inhibitory": int((u["seed"] == "inhibitory_seed").sum()),
             "seeds_excitatory": int((u["seed"] == "excitatory_seed").sum()),
             "by_group": inh.groupby(u["group"]).mean().round(4).to_dict()}
        if by is not None:
            r[f"by_{args.by}"] = inh.groupby(u[args.by]).mean().round(4).to_dict()
        if val is not None:
            r.update(score(u, val))
        runs.append(r)
        print(json.dumps(r), flush=True)

    summary = {"provenance": provenance(), "project": str(args.project), "args": vars(args),
               "runtime_s": round(time.time() - t0), "runs": runs}
    if val is not None:
        summary["validation_thresholds"] = val.attrs["thresholds"]
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    table = pd.DataFrame([{k: v for k, v in r.items() if not isinstance(v, dict)} for r in runs])
    lines = ["# Cell-type benchmark", "",
             f"Generated {summary['provenance']['date']} by `validation/celltype_benchmark.py` "
             f"(deephys-py {summary['provenance']['deephys-py']['describe']}).", "",
             f"Command arguments: `{' '.join(sys.argv[1:] if argv is None else argv)}`", "",
             markdown_table(table), ""]
    for r in runs:
        for k, v in r.items():
            if isinstance(v, dict):
                lines.append(f"- seed {r['seed']}, inhibitory fraction {k}: "
                             + ", ".join(f"{g} {x:.3f}" for g, x in v.items()))
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"report -> {out / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
