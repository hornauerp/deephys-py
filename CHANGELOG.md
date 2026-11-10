# Changelog

All notable changes to deephys. Versions follow [Semantic Versioning](https://semver.org);
changes that alter results also bump the affected stage or feature-family version, so
existing projects recompute only what changed (`docs/decisions.md`).

## 0.1.0 — 2026-11-10

First release: the Python successor of MATLAB DeePhys, from raw MaxWell recordings to unit
and network features, cell types and phenotypes.

### Pipeline
- `deephys run`: raw `.raw.h5` recordings to results in the stages prepare, sort
  (Kilosort 4), curate (Bombcell), analyze (SpikeInterface analyzer, templates in µV), split
  (segments and analysis windows) and features. Stage cache keyed by inputs, parameters and
  versions; reruns skip what is unchanged, `--from` forces a stage and the later ones.
- `deephys import`: existing Kilosort sortings without raw data, with segments from metadata,
  `split_window.txt` markers or `segment_N` folders.
- Local runner with GPU and CPU slots; SLURM runner (`runner.mode: slurm`, untested on a real
  cluster).
- Configuration in YAML with presets `default`, `strict_curation` (Bombcell GOOD and Kilosort
  good) and `mea_bombcell` (the Bombcell thresholds of Table S1 of the 2026 cell-type paper).

### Features
- QC, activity, unit and network regularity, waveform, ACG, bursts (ISINJoint detector),
  CCG, STTC, DDC (optional), graph measures (Brain Connectivity Toolbox ports), spatial and
  catch22 (pycatch22 v1) families, checked against MATLAB DeePhys golden files.
- Waveforms from the analyzer's templates by default, the sorter's templates as fallback.

### Analysis
- `Experiment`: unit, recording and culture tables from a project; normalisation (including
  ComBat), random-forest and other models with grouped cross-validation, feature importance,
  mixed models and group statistics; dimensionality reduction and clustering.
- Cell types: responders, seeds from the inhibitory candidates, a kNN graph of ACG and
  waveform features, label propagation, per-culture composition, confident labels;
  transfer to external data by inductive kNN (`classify_external_units`).
- E/I analysis of network bursts (`EIAnalyzer`): burst-level I/E ratios against rate-matched
  nulls, unit timing, burst rhythm, activity and correlations.
- Plotting (`deephys.plotting`, extra `plots`).

### Differences from MATLAB DeePhys
Listed in `docs/decisions.md` (known differences and the decisions behind the defaults).
MATLAB DeePhys from feature version 7 uses the same burst-surrogate default, QC power
criterion and external transfer.

### Known limitations
- The SLURM runner is tested with a mocked submitter only.
- MaxWell metadata keys (chip ID, plate ID, start time) are verified on two file layouts.
- Bombcell's waveform-shape and spatial-decay criteria are Bombcell's own; on MaxWell
  layouts with short Kilosort 4 templates they label many units noise or non-somatic.
