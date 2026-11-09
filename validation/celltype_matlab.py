"""Cell types from MATLAB DeePhys and deephys on the same recordings, on both validation sets.

    python validation/celltype_matlab.py <project> <python_run> --out <folder>
        --deephys-matlab <checkout> [--matlab <exe>] --group-column <col>
        --candidate <v> --control <v> --validation <v> [--identity-keys ...] [--seed 42]
        [--steps windows matlab compare]

``<python_run>`` is the output folder of ``celltype_benchmark.py`` on the same project (its
``units_<seed>.csv`` and ``validation_set.csv``). Steps:

1. ``windows``: every recording of the project with a dose, as frames of its parent sorting,
   with the well's metadata and the culture (the identity keys joined), to
   ``<out>/windows.csv``.
2. ``matlab``: ``validation/matlab/celltype_windows.m`` - MATLAB DeePhys's default path on
   those windows, per-culture normalisation, ``validateIndependentResponders`` on the
   validation cultures.
3. ``compare``: units in common, responders, seeds, labels; AUC of P(inhibitory) of both
   classifiers on both validation sets (deephys: control-calibrated rank-sum responders of
   ``celltype_benchmark.validation_set``; MATLAB: ``calibrateCalls``). Report in
   ``<out>/report.md``.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import markdown_table, provenance  # noqa: E402

STEPS = ("windows", "matlab", "compare")


def _num(v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return v
    return int(f) if f.is_integer() else f


def step_windows(args) -> Path:
    rows = []
    for mf in sorted(Path(args.project, "wells").glob("*/manifest.json")):
        m = json.loads(mf.read_text(encoding="utf-8"))
        meta = m["config"]["well"]["metadata"]
        segs = m["stages"]["prepare"]["outputs"]["segments"]["segments"]
        for s in segs:
            e = meta[s["index"]] if s["index"] < len(meta) else {}
            x = {**e.get("extra", {}), "plating_date": e.get("plating_date")}
            if x.get(args.dose_column) in (None, ""):
                continue
            row = {"well_id": m["well_id"], "parent": m["inputs"][0]["sorter_folder"],
                   "segment": s["index"], "start_frame": s["start_frame"],
                   "end_frame": s["end_frame"],
                   "culture": "|".join(str(x.get(k)) for k in args.identity_keys)}
            row.update({k: _num(v) for k, v in x.items() if k not in row})
            rows.append(row)
    w = pd.DataFrame(rows)
    path = Path(args.out) / "windows.csv"
    w.to_csv(path, index=False)
    print(f"{len(w)} windows of {w['well_id'].nunique()} wells -> {path}")
    return path


def step_matlab(args) -> None:
    here = Path(__file__).resolve().parent / "matlab"

    def q(p):
        return str(Path(p).absolute()).replace("'", "''")

    def v(x):
        x = _num(x)
        return str(x) if isinstance(x, (int, float)) else "'" + str(x).replace("'", "''") + "'"
    call = (f"addpath('{q(here)}'); celltype_windows('{q(Path(args.out) / 'windows.csv')}', "
            f"'{q(Path(args.out) / 'matlab')}', '{q(args.deephys_matlab)}', "
            f"DoseColumn={v(args.dose_column)}, FilterColumn={v(args.group_column)}, "
            f"Candidate={v(args.candidate)}, Control={v(args.control)}, "
            f"Validation={v(args.validation)}, RNGSeed={args.seed})")
    cmd = [args.matlab, "-logfile", str(Path(args.out) / "matlab.log"), "-batch", call]
    print(" ".join(cmd), flush=True)
    t0 = time.time()
    subprocess.run(cmd, check=True)
    print(f"MATLAB done in {time.time() - t0:.0f} s")


def _auc(truth: pd.Series, p: pd.Series) -> tuple[float, int, int]:
    d = pd.concat([truth.rename("t"), p.rename("p")], axis=1, join="inner").dropna()
    n_inh, n_exc = int(d["t"].sum()), int((~d["t"].astype(bool)).sum())
    if not n_inh or not n_exc:
        return np.nan, n_inh, n_exc
    return float(roc_auc_score(d["t"].astype(bool), d["p"])), n_inh, n_exc


def step_compare(args) -> Path:
    out = Path(args.out)
    run = Path(args.python_run)
    py = pd.read_csv(run / f"units_{args.seed}.csv", index_col=0)
    ml = pd.read_csv(out / "matlab" / "matlab_units.csv")
    ml["unit_key"] = ml["well_id"].astype(str) + ":" + ml["unit_id"].astype(int).astype(str)
    ml = ml.drop_duplicates("unit_key").set_index("unit_key")
    both = py.index.intersection(ml.index)
    p, m = py.loc[both], ml.loc[both]
    rows = [{"quantity": "units", "deephys": len(py), "MATLAB": len(ml), "both": len(both)},
            {"quantity": "candidates (responders of candidate cultures)",
             "deephys": int(p["candidate"].sum()), "MATLAB": int(m["responsive"].sum()),
             "both": int((p["candidate"].astype(bool) & m["responsive"].astype(bool)).sum())}]
    seed_py = p["seed"].map({"inhibitory_seed": 2, "excitatory_seed": 1}).fillna(0)
    for k, name in ((2, "inhibitory seeds"), (1, "excitatory seeds")):
        a, b = seed_py == k, m["seed"] == k
        rows.append({"quantity": name, "deephys": int(a.sum()), "MATLAB": int(b.sum()),
                     "both": int((a & b).sum())})
    for col, name in (("label", "graph labels"), ("label_composition", "composition labels")):
        a, b = p[col], m[col]
        ok = a.notna() & b.notna()
        rows.append({"quantity": f"{name}: inhibitory fraction / agreement",
                     "deephys": round(float(np.mean(a == 2)), 4),
                     "MATLAB": round(float(np.mean(b == 2)), 4),
                     "both": round(float(np.mean(a[ok] == b[ok])), 4)})
    stages = pd.DataFrame(rows)

    # validation sets: deephys (rank-sum, control-calibrated) and MATLAB (calibrateCalls)
    vs = pd.read_csv(run / "validation_set.csv", index_col=0)
    vs = vs[vs["truth"] > 0]
    truth_py = (vs["truth"] == 2)
    mv = pd.read_csv(out / "matlab" / "matlab_validation.csv")
    ids = (ml.reset_index()[["UnitID", "unit_key"]].drop_duplicates("UnitID")
           .set_index("UnitID")["unit_key"])
    mv["unit_key"] = mv["UnitID"].map(ids)
    mv = mv.dropna(subset=["unit_key"]).drop_duplicates("unit_key").set_index("unit_key")
    truth_ml = mv["ExpectedInhibitory"].astype(bool)
    scores = []
    for cname, prob in (("deephys", py["p_inhibitory"]), ("MATLAB", ml["p_inhibitory"])):
        for sname, truth in (("deephys set", truth_py), ("MATLAB set", truth_ml)):
            auc, ni, ne = _auc(truth, prob)
            scores.append({"classifier": cname, "validation set": sname, "auc": auc,
                           "n_inhibitory": ni, "n_excitatory": ne})
    common = truth_py.index.intersection(truth_ml.index)
    overlap = {"deephys set": len(truth_py), "MATLAB set": len(truth_ml), "in both": len(common),
               "same expectation": int((truth_py[common] == truth_ml[common]).sum())}
    summ = json.loads((out / "matlab" / "matlab_summary.json").read_text())
    prov = provenance(deephys_matlab=args.deephys_matlab)
    lines = ["# Cell types: MATLAB DeePhys and deephys on the same recordings", "",
             f"Generated {prov['date']} by `validation/celltype_matlab.py`; deephys-py "
             f"{prov['deephys-py']['describe']}, "
             f"MATLAB DeePhys {prov['deephys_matlab']['describe']}; "
             f"deephys run `{run}` (seed {args.seed}).", "",
             "## Stages", "", markdown_table(stages), "",
             "## Validation AUC (P(inhibitory) of the default graph labels)", "",
             markdown_table(pd.DataFrame(scores)), "",
             f"Validation units: {overlap}.", "",
             f"MATLAB's own report: AUC {summ.get('validation_auc')} "
             f"(CI {summ.get('validation_auc_ci')}), {summ.get('validation_n_inh')} expected "
             f"inhibitory / {summ.get('validation_n_exc')} expected excitatory."]
    path = out / "report.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"report -> {path}")
    return path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("project")
    ap.add_argument("python_run")
    ap.add_argument("--out", required=True)
    ap.add_argument("--deephys-matlab", required=True)
    ap.add_argument("--matlab", default="matlab")
    ap.add_argument("--dose-column", default="concentration")
    ap.add_argument("--identity-keys", nargs="+", default=["chip_id", "plating_date"])
    ap.add_argument("--group-column", required=True)
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--control", required=True)
    ap.add_argument("--validation", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--steps", nargs="+", choices=STEPS, default=list(STEPS))
    args = ap.parse_args(argv)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    for step in STEPS:
        if step in args.steps:
            globals()[f"step_{step}"](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
