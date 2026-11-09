"""Transfer benchmark: label units of another preparation with a classifier trained on a project.

    python validation/transfer_benchmark.py <project> --out <folder> --group-column <col>
        --candidate <value> --waveforms <csv> --sampling-rate <Hz>
        (--acgs <csv> --acg-bin <s> --acg-lag <s> | --spikes <csv>)
        [--units <csv> [--group <col>]
         [--label-column <col> --inhibitory <v> ... --excitatory <v> ...]]
        [--setting default|transfer] [--cutoff auto|<p>] [--seeds 42 1]

Trains the default cell-type path (``run_celltype``) on the project, puts the external units
into the same feature space (``transform_external``), joins both in one kNN graph and
propagates the training seeds to the external units (``classify_external``), as MATLAB
DeePhys's ``classifyExternalUnits`` does.

External data (CSV, one row per unit; a header row is skipped):

- ``--waveforms``: raw waveforms on the reference channel, one sample per column, at
  ``--sampling-rate``.
- ``--acgs`` (counts or rates, ``--acg-bin`` / ``--acg-lag`` in s) or ``--spikes`` (two columns:
  0-based unit row, spike time in s); ACGs from spikes use the training grid.
- ``--units`` (with header): per-unit columns, e.g. the recording (``--group``, for per-group
  normalisation) and a ground-truth label (``--label-column``, with the values that mean
  inhibitory and excitatory; other values are left out of the scores).

Settings:

- ``default``: the default features, z-scored per culture in training and per ``--group``
  in the external data (one group without it).
- ``transfer``: for external data whose class composition is not representative or whose
  waveforms are short: no per-group z-score, ±50 ms ACGs, waveform window -0.7 to +0.75 ms.

Outputs in ``--out``: ``external_<seed>.csv`` (label, P(inhibitory) per unit), ``summary.json``
and ``report.md``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import markdown_table, provenance  # noqa: E402

from deephys.celltype.external import classify_external  # noqa: E402
from deephys.celltype.features import FeatureParams, transform_external  # noqa: E402
from deephys.celltype.graph import knn_graph  # noqa: E402
from deephys.celltype.pipeline import CellTypeParams, assemble_inputs, run_celltype  # noqa: E402
from deephys.features.acg import compute_acg  # noqa: E402

SETTINGS = {
    "default": {"features": FeatureParams(), "norm_column": "culture", "per_group": True},
    "transfer": {"features": FeatureParams(acg_lag=0.05, waveform_pre_trough_ms=0.7,
                                           waveform_post_trough_ms=0.75),
                 "norm_column": None, "per_group": False},
}


def _matrix(path) -> np.ndarray:
    """Numeric CSV; a first row that is not numeric (a header) is skipped."""
    df = pd.read_csv(path, header=None)
    if pd.to_numeric(df.iloc[0], errors="coerce").isna().any():
        df = df.iloc[1:]
    return df.astype(float).to_numpy()


def load_external(args, acg_bin: float, acg_lag: float) -> dict:
    wf = _matrix(args.waveforms)
    n = wf.shape[0]
    if args.spikes:
        sp = _matrix(args.spikes)
        order = np.argsort(sp[:, 0], kind="stable")
        rows, times = sp[order, 0].astype(int), sp[order, 1]
        bounds = np.searchsorted(rows, np.arange(n + 1))
        acgs = np.array([compute_acg(times[bounds[i]:bounds[i + 1]], acg_bin, acg_lag,
                                     args.sampling_rate) for i in range(n)])
        bin_s, lag_s = acg_bin, acg_lag
    else:
        acgs = _matrix(args.acgs)
        bin_s, lag_s = args.acg_bin, args.acg_lag
    if acgs.shape[0] != n:
        raise ValueError(f"{n} waveforms but {acgs.shape[0]} ACGs")
    units = pd.read_csv(args.units) if args.units else pd.DataFrame(index=range(n))
    if len(units) != n:
        raise ValueError(f"{n} waveforms but {len(units)} rows in {args.units}")
    groups = units[args.group].astype(str).to_numpy() if args.group else None
    truth = np.zeros(n, int)
    if args.label_column:
        lab = units[args.label_column].astype(str)
        truth = np.select([lab.isin(args.inhibitory), lab.isin(args.excitatory)], [2, 1], 0)
    return {"waveforms": wf, "acgs": acgs, "acg_bin": bin_s, "acg_lag": lag_s, "groups": groups,
            "truth": truth, "units": units}


def run_one(inp, ext, setting: dict, candidates: list[str], seed: int, cutoff) -> dict:
    res = run_celltype(inp, CellTypeParams(seed=seed, features=setting["features"]),
                       candidate_cultures=candidates)
    feats = res.features
    X_train = feats.X
    keep = np.isfinite(X_train).all(axis=1)
    role = res.units["seed"].to_numpy()
    y = np.where(role == "inhibitory_seed", 2.0, np.where(role == "excitatory_seed", 1.0, np.nan))
    n_ext = ext["waveforms"].shape[0]
    X_ext = transform_external(feats, ext["waveforms"], np.full(n_ext, ext["sr"]), ext["acgs"],
                               ext["acg_bin"], ext["acg_lag"], groups=ext["groups"],
                               per_group=setting["per_group"])
    ok = np.isfinite(X_ext).all(axis=1)
    k = res.params.n_neighbors
    out = classify_external(X_train[keep], y[keep], X_ext[ok], lambda X: knn_graph(X, k),
                            cutoff=cutoff)
    labels = np.full(n_ext, np.nan)
    p_inh = np.full(n_ext, np.nan)
    labels[ok] = out["labels"]
    prob = out["probability"][:, 1].copy()
    prob[np.isnan(out["labels"])] = np.nan
    p_inh[ok] = prob
    reached = np.isfinite(labels)
    r = {"seed": seed, "training_units": int(keep.sum()),
         "training_fraction": float((res.units["label"] == 2).mean()),
         "external_units": n_ext, "external_classified": int(reached.sum()),
         "external_fraction": float(np.mean(labels[reached] == 2)) if reached.any() else np.nan,
         "cutoff": out["cutoff"], "cutoff_method": out["cutoff_info"].get("method")}
    truth = ext["truth"]
    scored = reached & (truth > 0)
    if (truth[scored] == 2).any() and (truth[scored] == 1).any():
        t, lab, pp = truth[scored] == 2, labels[scored] == 2, p_inh[scored]
        tn, fp, fn, tp = confusion_matrix(t, lab, labels=[False, True]).ravel()
        r.update({"n_inhibitory_truth": int(t.sum()), "n_excitatory_truth": int((~t).sum()),
                  "auc": float(roc_auc_score(t, pp)),
                  "balanced_accuracy": float(balanced_accuracy_score(t, lab)),
                  "confusion_tn_fp_fn_tp": [int(tn), int(fp), int(fn), int(tp)]})
    return {"summary": r, "labels": labels, "p_inhibitory": p_inh}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("project")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dose-column", default="concentration")
    ap.add_argument("--identity-keys", nargs="+", default=["chip_id", "plating_date"])
    ap.add_argument("--group-column", required=True)
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--qc", choices=["strict", "loose"], default="strict")
    ap.add_argument("--waveforms", required=True)
    ap.add_argument("--sampling-rate", type=float, required=True)
    ap.add_argument("--acgs")
    ap.add_argument("--acg-bin", type=float)
    ap.add_argument("--acg-lag", type=float)
    ap.add_argument("--spikes")
    ap.add_argument("--units")
    ap.add_argument("--group")
    ap.add_argument("--label-column")
    ap.add_argument("--inhibitory", nargs="+", default=[])
    ap.add_argument("--excitatory", nargs="+", default=[])
    ap.add_argument("--setting", choices=sorted(SETTINGS), default="default")
    ap.add_argument("--cutoff", default="auto")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42])
    ap.add_argument("--acg-smoothing", default=None,
                    help='ACG smoothing width in ms, or "auto" (default: that of the setting)')
    args = ap.parse_args(argv)
    if not args.spikes and not (args.acgs and args.acg_bin and args.acg_lag):
        ap.error("give --spikes, or --acgs with --acg-bin and --acg-lag")
    cutoff = args.cutoff if args.cutoff == "auto" else float(args.cutoff)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    setting = dict(SETTINGS[args.setting])
    if args.acg_smoothing is not None:
        sm = args.acg_smoothing if args.acg_smoothing == "auto" else float(args.acg_smoothing)
        setting["features"] = setting["features"].model_copy(update={"acg_smoothing": sm})
    kw ={} if args.qc == "strict" else {"accepted_types": None, "require_ks_good": False}
    inp = assemble_inputs(args.project, args.dose_column, identity_keys=tuple(args.identity_keys),
                          norm_column=setting["norm_column"], **kw)
    group = inp.rates.drop_duplicates("culture").set_index("culture")[args.group_column]
    group = group.map(lambda v: str(int(v)) if isinstance(v, float) and float(v).is_integer()
                      else str(v))
    candidates = group[group == args.candidate].index.tolist()
    ext = load_external(args, inp.acg_bin_size, inp.acg_lag)
    ext["sr"] = args.sampling_rate
    runs = []
    for seed in args.seeds:
        r = run_one(inp, ext, setting, candidates, seed, cutoff)
        u = ext["units"].copy()
        u["label"], u["p_inhibitory"], u["truth"] = r["labels"], r["p_inhibitory"], ext["truth"]
        u.to_csv(out / f"external_{seed}.csv", index=False)
        runs.append(r["summary"])
        print(json.dumps(r["summary"]), flush=True)

    summary = {"provenance": provenance(), "project": str(args.project), "args": vars(args),
               "runtime_s": round(time.time() - t0), "runs": runs}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    table = pd.DataFrame([{k: v for k, v in r.items() if not isinstance(v, list)} for r in runs])
    lines = ["# Transfer benchmark", "",
             f"Generated {summary['provenance']['date']} by `validation/transfer_benchmark.py` "
             f"(deephys-py {summary['provenance']['deephys-py']['describe']}).", "",
             f"Command arguments: `{' '.join(sys.argv[1:] if argv is None else argv)}`", "",
             markdown_table(table), ""]
    lines += [f"- seed {r['seed']}: confusion (tn, fp, fn, tp) {r['confusion_tn_fp_fn_tp']}"
              for r in runs if "confusion_tn_fp_fn_tp" in r]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"report -> {out / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
