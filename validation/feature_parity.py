"""Feature parity with MATLAB DeePhys on existing Kilosort sortings.

    python validation/feature_parity.py <config.yaml> [--steps import windows matlab compare]

Steps (all by default, each reusing what the previous run left):

1. ``import``: ``deephys import`` of each listed sorting into ``<out>/project``.
2. ``windows``: the frames of the selected segments in each parent sorting, from the
   project's manifests, written to ``<out>/windows.csv``. MATLAB processes exactly these
   windows, so both sides see the same spikes.
3. ``matlab``: ``validation/matlab/deephys_windows.m`` (MATLAB DeePhys ``runAll`` per window)
   into ``<out>/matlab``.
4. ``compare``: unit features (common units), network features and connectivity matrices,
   per column with the tolerance tiers of ``_common.TIERS``; tables in ``<out>/compare`` and a
   summary in ``<out>/report.md``.

Inputs are only read. See ``validation/README.md`` for the configuration.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import check_out, compare_values, load_config, markdown_table, provenance  # noqa: E402

STEPS = ("import", "windows", "matlab", "compare")

# Columns that agree only statistically or are known to differ (docs/decisions.md, "Known
# differences from MATLAB DeePhys"); they are reported but not counted as failures.
KNOWN = {
    r"RegularityFit": "exponential fit of few peaks with a surrogate test (random draws)",
    r"_STTC(_w)?$": "STTC links are tested against random jitter surrogates",
    r"SmallWorld": "random rewiring",
    r"Modularity": "Louvain community detection (random order)",
    r"^sttc_bu$": "STTC links are tested against random jitter surrogates",
    r"^(Rise|Decay)$": "slewrate state levels move with round-off in the spline interpolation",
    r"^InterFiringRate$": "touching bursts: MATLAB gives NaN, deephys skips the zero interval",
}


def known_reason(column: str) -> str:
    return next((why for pat, why in KNOWN.items() if re.search(pat, column)), "")


# -- steps ---------------------------------------------------------------------------------

def step_import(cfg) -> None:
    project = cfg["out"] / "project"
    for s in cfg["sortings"]:
        cmd = [sys.executable, "-m", "deephys.cli", "import", str(s["path"]), "--out", str(project),
               "--wait"]
        if cfg.get("config"):
            cmd += ["--config", str(cfg["config"])]
        print(" ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)


def _manifests(project: Path) -> dict[str, dict]:
    """Sorter folder (as given) -> manifest of its well."""
    out = {}
    for mf in sorted((project / "wells").glob("*/manifest.json")):
        m = json.loads(mf.read_text())
        out[str(Path(m["inputs"][0]["sorter_folder"]).absolute())] = m
    return out


def step_windows(cfg) -> pd.DataFrame:
    manifests = _manifests(cfg["out"] / "project")
    rows = []
    for s in cfg["sortings"]:
        m = manifests.get(str(Path(s["path"]).absolute()))
        if m is None:
            raise FileNotFoundError(f"{s['path']}: not imported into {cfg['out'] / 'project'}")
        segs = {g["index"]: g for g in m["stages"]["prepare"]["outputs"]["segments"]["segments"]}
        for k in s.get("segments", [0]):
            g = segs[k]
            rows.append({"case_id": f"{m['well_id']}_s{k}", "well_id": m["well_id"], "segment": k,
                         "parent": str(Path(s["path"]).absolute()), "start_frame": g["start_frame"],
                         "end_frame": g["end_frame"],
                         "sampling_frequency": g["sampling_frequency"]})
    w = pd.DataFrame(rows)
    w.to_csv(cfg["out"] / "windows.csv", index=False)
    print(f"{len(w)} windows -> {cfg['out'] / 'windows.csv'}")
    return w


def step_matlab(cfg) -> None:
    here = Path(__file__).resolve().parent / "matlab"
    mopt = cfg.get("matlab_options", {}) or {}
    names = {"bombcell": "Bombcell", "sttc_surrogates": "STTCSurrogates",
             "small_world_iterations": "SmallWorldIterations"}
    extra = "".join(f", '{names[k]}', {str(v).lower() if isinstance(v, bool) else v}"
                    for k, v in mopt.items())

    def q(p):
        return str(Path(p).absolute()).replace("'", "''")
    call = (f"addpath('{q(here)}'); deephys_windows('{q(cfg['out'] / 'windows.csv')}', "
            f"'{q(cfg['out'] / 'matlab')}', '{q(cfg['deephys_matlab'])}'{extra})")
    cmd = [cfg.get("matlab", "matlab"), "-logfile", str(cfg["out"] / "matlab.log"), "-batch", call]
    print(" ".join(cmd), flush=True)
    t0 = time.time()
    subprocess.run(cmd, check=True)
    print(f"MATLAB done in {time.time() - t0:.0f} s")


def _read_matrix(path: Path) -> np.ndarray | None:
    return np.loadtxt(path, delimiter=",", ndmin=2) if path.is_file() else None


def compare_case(case, project: Path, ml_dir: Path) -> dict:
    """Per-column comparison of one window; returns the tables and a summary."""
    wf = project / "wells" / case.well_id
    m = json.loads((wf / "manifest.json").read_text())["stages"]["features"]["outputs"]
    family_of = {c: fam for fam, lv in m["columns"].items() for cols in lv.values() for c in cols}
    prefix = ml_dir / case.case_id

    units = pd.read_parquet(wf / m["units_file"])
    py = units[(units.segment_index == case.segment) & (units.window_index == 0)]
    py = py.set_index("unit_id")
    ml = pd.read_csv(f"{prefix}_units.csv")
    ml = ml.set_index("TemplateID") if "TemplateID" in ml else ml.iloc[0:0]
    common = py.index.intersection(ml.index)
    unit_rows = []
    for c in sorted(set(py.columns) & set(ml.columns)):
        try:
            r = compare_values(py.loc[common, c].astype(float), ml.loc[common, c].astype(float))
        except (TypeError, ValueError):
            continue
        unit_rows.append({"level": "unit", "feature": c, "family": family_of.get(c, ""), **r})

    net = pd.read_parquet(wf / m["network_file"])
    pn = net[(net.segment_index == case.segment) & (net.window_index == 0)]
    mn = pd.read_csv(f"{prefix}_network.csv")
    net_rows = []
    if len(pn) and len(mn):
        pn, mn = pn.iloc[0], mn.iloc[0]
        for c in sorted(set(pn.index) & set(mn.index)):
            try:
                r = compare_values([float(pn[c])], [float(mn[c])])
            except (TypeError, ValueError):
                continue
            net_rows.append({"level": "network", "feature": c, "family": family_of.get(c, ""),
                             "python": float(pn[c]), "matlab": float(mn[c]), **r})

    mat_rows = []
    arr_path = wf / "features" / f"arrays_{case.segment:02d}_00.npz"
    ml_ids = _read_matrix(Path(f"{prefix}_unit_ids.csv"))
    if arr_path.is_file() and ml_ids is not None and ml_ids.size > 1:
        arr = np.load(arr_path)
        ml_ids = ml_ids.astype(int).ravel()
        py_ids = arr["unit_ids"].astype(int)
        same = set(py_ids) == set(ml_ids)
        if same:
            order = np.array([int(np.flatnonzero(py_ids == u)[0]) for u in ml_ids])
            for name in sorted(k for k in arr.files if k.startswith(("ccg_", "sttc_"))
                               and not k.endswith("__coords")):
                ref = _read_matrix(Path(f"{prefix}_{name}.csv"))
                if ref is None or arr[name].ndim != 2:
                    continue
                a = arr[name][np.ix_(order, order)]
                if name == "ccg_bd":  # links: compare presence
                    a, ref = (a != 0).astype(float), (ref != 0).astype(float)
                mat_rows.append({"level": "matrix", "feature": name, "family": name.split("_")[0],
                                 **compare_values(a, ref)})
        else:
            mat_rows.append({"level": "matrix", "feature": "unit set", "family": "",
                             "tier": "unit_sets_differ"})
    rows = pd.DataFrame(unit_rows + net_rows + mat_rows)
    if len(rows):
        rows["known"] = rows["feature"].map(known_reason)
    summary = {"case": case.case_id, "units_python": len(py), "units_matlab": len(ml),
               "units_common": len(common), "python_only_units": len(py.index.difference(ml.index)),
               "matlab_only_units": len(ml.index.difference(py.index)),
               "python_only_columns": sorted(set(py.columns) - set(ml.columns)
                                             - {"segment_index", "window_index", "recording_id"}),
               "matlab_only_columns": sorted(set(ml.columns) - set(py.columns))}
    return {"rows": rows, "summary": summary}


def step_compare(cfg) -> Path:
    out = cfg["out"]
    windows = pd.read_csv(out / "windows.csv")
    (out / "compare").mkdir(exist_ok=True)
    results = []
    for case in windows.itertuples(index=False):
        if not (out / "matlab" / f"{case.case_id}_units.csv").is_file():
            print(f"{case.case_id}: no MATLAB output, skipped")
            continue
        r = compare_case(case, out / "project", out / "matlab")
        r["rows"].to_csv(out / "compare" / f"{case.case_id}.csv", index=False)
        results.append(r)
    report = write_report(cfg, results)
    print(f"report -> {report}")
    return report


# -- report --------------------------------------------------------------------------------

# all_nan: NaN in both implementations, i.e. agreement (e.g. no bursts in a short window)
ORDER = ["all_nan", "exact", "close", "numeric", "differs", "nan_mismatch", "unit_sets_differ"]


def write_report(cfg, results) -> Path:
    out = cfg["out"]
    prov = provenance(deephys_matlab=cfg["deephys_matlab"])
    lines = ["# Feature parity with MATLAB DeePhys", "",
             f"Generated {prov['date']} by `validation/feature_parity.py`.", "",
             "| | commit | describe | uncommitted changes |", "|---|---|---|---|"]
    for name in ("deephys-py", "deephys_matlab"):
        g = prov[name]
        lines.append(f"| {name} | {g['commit']} | {g['describe']} | {g['dirty']} |")
    lines += ["", "Tiers: largest relative difference per column over common units: "
              "exact ≤ 1e-9, close ≤ 1e-6, numeric ≤ 1e-3, otherwise differs; "
              "nan_mismatch = NaN in one implementation only. Columns marked known agree "
              "only statistically or differ by design (docs/decisions.md).", "",
              "## Windows", ""]
    lines.append(markdown_table(pd.DataFrame([{k: v for k, v in r["summary"].items()
                                               if not k.endswith("_columns")} for r in results])))
    allrows = pd.concat([r["rows"].assign(case=r["summary"]["case"]) for r in results],
                        ignore_index=True) if results else pd.DataFrame()
    if len(allrows):
        worst = (allrows.assign(rank=allrows["tier"].map(ORDER.index))
                 .sort_values("rank").groupby(["level", "feature"], as_index=False).last())
        lines += ["", "## Worst tier per column over all windows", ""]
        counts = worst.assign(known=worst["known"] != "").groupby(["level", "tier", "known"]).size()
        lines.append(markdown_table(counts.rename("columns").reset_index()))
        bad = worst[~worst["tier"].isin(["all_nan", "exact", "close"])]
        bad = bad.sort_values(["known", "level", "feature"])
        lines += ["", "## Columns beyond 1e-6", ""]
        if len(bad):
            cols = ["level", "feature", "family", "tier", "max_rel", "median_rel", "nan_mismatch",
                    "case", "known"]
            lines.append(markdown_table(bad[cols]))
        else:
            lines.append("None.")
    for r in results:
        s = r["summary"]
        if s["python_only_columns"] or s["matlab_only_columns"]:
            lines += ["", f"### Columns in one implementation only ({s['case']})", "",
                      f"- Python only: {', '.join(s['python_only_columns']) or '-'}",
                      f"- MATLAB only: {', '.join(s['matlab_only_columns']) or '-'}"]
    path = out / "report.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("config")
    ap.add_argument("--steps", nargs="+", choices=STEPS, default=list(STEPS))
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    check_out(cfg["out"], [s["path"] for s in cfg["sortings"]])
    cfg["out"].mkdir(parents=True, exist_ok=True)
    for step in STEPS:
        if step in args.steps:
            globals()[f"step_{step}"](cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
