# deephys

Python successor of [DeePhys](https://github.com/hornauerp/DeePhys): from a raw HD-MEA recording
(MaxWell `.raw.h5`) to unit and network features, cell types and phenotype classification, with
SpikeInterface, Kilosort 4 and Bombcell inside the pipeline.

**Status:** 0.2.0 ([`CHANGELOG.md`](CHANGELOG.md)). Acquisition, features,
connectivity, phenotyping, cell types, E/I analysis and plotting are implemented, tested against
MATLAB DeePhys and validated on real recordings; the MATLAB DeePhys release recorded in
[`tests/golden/SOURCE.json`](tests/golden/SOURCE.json) is the parity reference. Defaults and
their reasons, and the known differences from MATLAB DeePhys, are in
[`docs/decisions.md`](docs/decisions.md). Unit tracking across sessions and the SLURM runner
are experimental.

Documentation: tutorials in [`docs/tutorials`](docs/tutorials) (notebooks) and a site built
with `pip install -e ".[docs]"` and `mkdocs serve`.

## Install

Analysis environment (features, ML, import of existing sortings):

```
pip install -e ".[test]"                 # optional extras: plots, slurm
```

Sorting environment (Kilosort 4 on a CUDA GPU, Bombcell): see `environment-sorting.yml`.

## Run

```
deephys plan <raw_path> [--metadata meta.csv]          # list the wells, run nothing
deephys run <raw_path> --out <project> [--metadata meta.csv] [--config cfg.yaml]
```

Files of one chip and well within a session (date folder) are concatenated, sorted once
with Kilosort 4, curated with Bombcell (then oversplit units merged and duplicates removed), analysed (SortingAnalyzer, templates in µV) and split
back into segments and analysis windows. Each well gets `<project>/wells/<well_id>/` with a
`manifest.json`; reruns skip stages whose inputs and parameters are unchanged, and
`<project>/deephys.sqlite` indexes all wells. If the analysis environment has no Kilosort,
set `runner.sorting_python` to the sorting environment's interpreter. On a SLURM cluster,
`runner.mode: slurm` submits one job array per stage instead (experimental, untested on a
real cluster; see `docs/cluster.md`).

The same neurons across sessions of one chip and well (experimental; see `docs/workflows.md`):

```
deephys track <project> [--plan]          # or tracking.enabled: true in the configuration
```

Existing Kilosort sortings whose raw data are not available:

```
deephys import <sorter folder | folder to search | glob> --out <project> [--metadata meta.csv]
```

gives the same per-well outputs, with Kilosort templates in µV instead of an analyzer and
unit types from the folder's Bombcell tables. Inputs are only read. Units follow
`spike_templates.npy` (as MATLAB DeePhys; `existing.unit_key: clusters` for phy-curated
clusters). Segments come from a `segments` metadata column, from `split_window.txt` markers,
from `segment_N` folders aligned to the parent sorting by spike times (lengths from the frame
slices in `spikeinterface_recording.json`), or the whole sorting.

Both commands end with a `features` stage: QC (MATLAB DeePhys's template and spike-train
criteria, spike-train ones on the whole sorting) and the families `activity`,
`unit_regularity`, `network_regularity`, `waveform`, `acg`, `bursts` (ISINJoint), the
connectivity families `ccg` and `sttc` (`ddc` optional) and `graph` (Brain Connectivity
Toolbox measures, vendored in `deephys.graph.bct`), `spatial` and `catch22` (via `pycatch22`),
written to
`wells/<well_id>/features/` as `units.parquet`, `network.parquet`, `qc.parquet` and per-piece
`arrays_*.npz` (ACGs, aligned waveforms). Families and their parameters are set under
`features:` in the configuration.

Across wells, `deephys.ml.experiment.Experiment.from_project(<project>)` collects unit and
network tables with their metadata; `classify` / `regress` run grouped cross-validation
(cultures stay in one fold) with normalisation fitted inside the folds (`deephys.ml.normalize`:
group z-score, ComBat, bridge), DeePhys's estimator settings (`deephys.ml.models`),
permutation tests and importance. `deephys.ml.stats` has MATLAB-equivalent rank and t tests,
FDR/Holm corrections and linear mixed models with Satterthwaite degrees of freedom.

Metadata (CSV or YAML) rows match recordings by `file` or by `chip_id` (+ `well`) and may set
`plating_date`, `condition`, `treatment`, `segment_label`, `sort_window` (`60-660`, seconds),
`analysis_windows` (`0-300;600-900`), `experiment` (grouping override) and `order`. Example
tables for common designs (raw runs, imports, drug doses, cell-type labels) are in
[`docs/examples`](docs/examples/README.md).

## Workflows

Feature exploration, phenotyping (classification, regression, dimensionality reduction,
single-cell clustering, culture-level time courses), cell types, E/I analysis and transfer:
see `docs/workflows.md`.

## Validation

`validation/` holds the scripts that check deephys against MATLAB DeePhys and independent
labels on real data (feature parity, cell-type benchmark); see `validation/README.md`.

## Layout

| Package | Content |
|---|---|
| `deephys.acquisition` | discover raw files, metadata, load/window/concatenate, sort, curate, analyze, split |
| `deephys.model` | typed unit/network tables and unit links |
| `deephys.features` | feature registry and feature families |
| `deephys.pipeline` | stages, manifest, content-addressed cache, local and SLURM (experimental) runners |
| `deephys.tracking` | the same units across sessions by template matching (`deephys track`; experimental) |
| `deephys.ml` | normalisation, cross-validation, estimators, importance |
| `deephys.celltype` | responders, graph, seeds, label propagation, composition, cell-type-stratified features |
| `deephys.ei` | E/I analyses |
| `deephys.plotting` | figures from returned diagnostics |
| `deephys.config` | validated configuration and presets |

## Licence

GPL-3.0-or-later (see `LICENSE`).
