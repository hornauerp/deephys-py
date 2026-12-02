# Changelog

All notable changes to deephys. Versions follow [Semantic Versioning](https://semver.org);
changes that alter results also bump the affected stage or feature-family version, so
existing projects recompute only what changed (`docs/decisions.md`).

## Unreleased

### Changed
- Curation merges the accepted units by default (`curation.merge`, `deephys.acquisition.merge`):
  oversplit units are joined (SpikeInterface `compute_merge_unit_groups`, preset
  `similarity_correlograms`; spikes of a merged unit within 0.4 ms count once, so a merged
  duplicate pair does not carry its shared spikes twice) and units sharing at least 60 % of
  their spikes with another are removed (`remove_redundant_units`, comparing pairs from 5 %
  shared spikes, so that small copies inside large units are found). Before that, a unit's
  spikes within 0.3 ms after its previous spike (double detections) are dropped
  (`curation.duplicate_censor_ms`), also with merging switched off. `duplicate_threshold: 0.8`
  removes duplicates more conservatively (e.g. when only few units are present to begin with).
  A merged unit keeps the id of its member with the most spikes; `unit_types.tsv` gains `merged_into` and `redundant`, and `accepted` marks the units
  that remain. Analyze, split and features read the sorting with these merges applied. Curate
  stage version 4 and split version 2: existing projects are curated again. Imported sortings
  are not merged. Duplicates of a unit made two units look alike that are one neuron, and they
  raise the null of the axon-scan matching.
- Curation: the Bombcell thresholds for MEA cultures (Table S1 of the 2026 cell-type paper,
  with duplicate-spike removal) are the default (`curation.bombcell_params: mea`); the
  preset `bombcell_defaults` restores Bombcell's own thresholds, and `mea_bombcell` now equals
  the default. Bombcell's refractory test labelled most clean low-rate units MUA, and without
  duplicate removal copies of a unit were accepted as units of their own.
- `hdmea` Kilosort preset: template window 1 ms before and 2 ms after the trough (was 2.1 ms
  with the trough at 0.7 ms). Sort and curate stage versions 3, so existing projects are
  sorted and curated again.
- Curation: Bombcell's spatial decay is fitted over the channels within 50 µm of the peak
  channel in 2D (`curation.spatial_decay_radius_um`) and the units are classified again;
  Bombcell's column fit failed on block-wise electrode selections and called such units
  noise.
- Curation: Bombcell's non-somatic width thresholds are converted to times at the sorting's
  sampling rate instead of rounded up to at least 2 and 3 samples.
- `mea` Bombcell thresholds: duplicate spikes within 0.5 ms are removed before the metrics.

### Fixed
- A fresh installation curated every well again: the curate key held the modification time of
  the Bombcell parameter file, and the bundled `mea` file is rewritten on every install. The key
  now holds the file's parsed content only (not its name, location, time or line endings).
  Projects curated before this change are curated once more.
- The top-level `segments` of a well's `manifest.json` was always empty; it now holds the
  segment table of the prepare stage.
- `deephys plan` lists the stream id (e.g. `well003`) after the well id, the name `--wells`
  selects by.
- `removeDuplicateSpikes` in a Bombcell parameter file failed: the principal-component files
  Bombcell needs for it are now copied.
- The curate stage recorded the Bombcell parameters after Bombcell had run, and Bombcell adds
  its intermediate results to them (the raw waveforms of every unit), so manifests grew to
  hundreds of MB and were rewritten at every stage. The parameters are now recorded before
  the run. Existing manifests shrink when the curate stage next runs.

### Axon scans (`axon` extra, `scans.enabled`)

- Network wells pair with the axon scan of the same chip and well recorded within
  `scans.max_gap_h` (default 24 h); `scans.search_path` looks for scans outside the raw path.
  `deephys plan` lists the paired scan.
- New stages `scan_sort` (Kilosort 4 on the scan's fixed electrodes, GPU), `scan_units`
  (unit QC and sparse footprints with null footprints, axon_tracking's `ScanUnits` format; the
  network units serve as extra regressors) and `match` (network unit ↔ scan unit by template,
  with a per-well null from neighbouring units; match classes `template`, `ambiguous`,
  `unmatched`, `off_fixed`).
- Stage `axon_features`: footprint features of the scan units (`deephys.axon.footprint`,
  family `axon_footprint`), joined to the matched network units. Signal electrodes need a trough
  above a per-unit threshold calibrated on the unit's null footprint (`threshold="null"`) and
  a spike budget; the features are a first version, not yet validated on real data.
  Conduction velocity can be measured along the axon that axon_tracking reconstructs
  (`scans.footprint.velocity: tree`, off by default while the reconstruction method is
  provisional; `deephys.axon.tree`; columns `AxonTreeCable`, `AxonConductionDelay`, `AxonSlowness`,
  `AxonConductionVelocity`, with QC columns `ScanTreeResidualSD` and `ScanTipCensoredShare`),
  only for trees of at least 0.5 mm with a latency span of at least 1 ms. A fit of distance
  against latency over all signal electrodes (the first version) had no slope on real scans,
  where most signal electrodes lie off the axon.
- `Experiment` reads the axon features into the unit table; `axon="with_axon"` (or
  `select_axon`) keeps only units with axon features in all derived tables, with unit
  summaries named `<feature>_<stat>@axon` and the units kept per recording in `axon_counts`.
- Stages belong to a branch: `--from <stage>` forces the later stages of its own branch and
  the stages that depend on it, so `--from features` no longer reruns the scan stages.
- `plan_wells` warns when files concatenated into one well share less than half of their
  electrodes (e.g. a sparse and a dense configuration).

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
