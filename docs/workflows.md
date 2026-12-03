# Workflows

How the workflows of the MATLAB DeePhys tutorials map onto deephys-py. Every step below runs
on a project folder written by `deephys run` (raw recordings) or `deephys import` (existing
Kilosort sortings).

## 1. Data processing (MATLAB tutorial 1)

```bash
deephys plan "<raw folder>"                       # wells found, one line each
deephys run "<raw folder>" --out <project> --config config.yml
deephys run "<raw file>" --wells well000 --out <project>  # selected wells only
deephys import "<sorter folders>" --out <project>        # existing Kilosort output
```

Stages: prepare, sort (Kilosort 4), curate (Bombcell, then merging of the accepted units),
analyze, split, features. The merge (`curation.merge`, on by default) joins oversplit units
(SpikeInterface's `similarity_correlograms` preset; spikes of a merged unit within 0.4 ms
count once) and removes duplicates that share at least 60 % of their spikes
(`curation.merge.duplicate_threshold`; 0.8 removes more conservatively, e.g. when only few
units are present to begin with); a merged unit keeps the
id of its largest member, and `unit_types.tsv` records `merged_into` and `redundant`. A
unit's spikes within 0.3 ms after its previous spike are double detections and are dropped
(`curation.duplicate_censor_ms`). Imported sortings are used as they are. Reruns
skip stages whose inputs and parameters are unchanged; `--from <stage>` forces a rerun.
`runner.mode: slurm` submits job arrays instead (see `cluster.md`).

Feature families take their parameters from `features.params.<family>` (defaults: the
family's parameter class, e.g. `BurstParams` in `deephys.features.bursts`). For example,
burst detection with fewer surrogates, about twice as fast and enough when bursts are clear
(decision 18):

```yaml
features:
  params:
    bursts:
      n_surrogates: 20
```

### Axon scans of the same wells

With the `axon` extra (axon_tracking, installed in both environments) and

```yaml
scans:
  enabled: true
  search_path: "<folder with the AxonTracking runs>"  # only if not under the raw path
```

every network well is paired with the axon scan of the same chip and well recorded within
`scans.max_gap_h` hours, and four more stages run for it:

- `scan_sort`: Kilosort 4 on the electrodes recorded in every configuration of the scan;
- `scan_units`: unit QC and footprints on all electrodes of the scan (deconvolved, with the
  network units as extra regressors, and null footprints for thresholds);
- `match`: which network unit is which scan unit, by template similarity on the network
  electrodes. Units whose soma is far from the scan's fixed electrodes cannot be sorted in
  the scan and are classed `off_fixed`;
- `axon_features`: footprint features of every scan unit (family `axon_footprint`:
  signal electrodes and area, reach, latency spread, AIS offset, anisotropy;
  `deephys.axon.footprint`), joined to the matched network units. With
  `scans.footprint.velocity: tree` (off by default while the reconstruction method is
  provisional), conduction velocity is measured along the axon reconstructed by axon_tracking
  (`deephys.axon.tree`: `AxonTreeCable`, `AxonConductionDelay`, `AxonSlowness`,
  `AxonConductionVelocity`), and only for trees of at least `velocity_min_cable_mm` (0.5 mm)
  whose latency spans at least `velocity_min_delay_ms` (1 ms); `scans.footprint.tree`
  overrides the reconstruction settings. Signal
  electrodes are those whose trough exceeds a per-unit threshold: the level its null footprint
  reaches on `null_false_electrodes` (1) electrodes by chance, with the noise of an average of
  `spike_budget` spikes, so that units with many spikes do not get larger footprints.
  Overrides go to `scans.footprint`. These features are a first version and not yet validated:
  on real scans most electrodes carry few spikes, and reach is dominated by scattered
  electrodes away from the soma. The tree velocity is plausible on real scans but ranks
  units only moderately well against simulated ground truth, and its reconstruction settings
  are provisional.

`Experiment.from_project` adds these columns to the unit table (with `axon_match_class`,
`axon_match_score` and the scan QC columns `Scan*`, which are no features). Without a
selection the footprint features are left out of the default feature columns, since most
units have none. `axon=` keeps only units with axon features, in every table derived from the
experiment:

```python
exp = Experiment.from_project("<project>", axon="with_axon")   # or exp.select_axon("with_axon")
exp.axon_counts                       # units per recording before / after the selection
X, _, _ = exp.matrix("recording", features=["axon_footprint", "activity"], unit_summary=["median"])
# unit summaries of the selection are named <feature>_median@axon; network features
# (bursts, STTC graph) stay those of all units
```

`"with_axon"` keeps units of match class `template` whose scan footprint passes the QC (soma
SNR, spike budget); a list of match classes selects by class only. Recordings with fewer than
`min_units` (10) selected units are dropped with a warning. `"confirmed"` (spike-level
confirmation of the matches) is not available yet.

Keep different electrode layouts of one session (e.g. a sparse and a dense network
configuration) as separate wells with the metadata `experiment` column; `deephys plan`
warns when files of one well share few electrodes.

### Tracking units across sessions (experimental)

With

```yaml
tracking:
  enabled: true
```

analyze also writes the dense templates of the first and the second half of each well's
recording (`analyze/templates_halves.npz`, all channels, µV, from the merged and
deduplicated accepted units; switching tracking on therefore reruns analyze, which reads the
raw data), and at the end of `deephys run` the `track` step follows the same neurons across
the wells of a chip and well by template matching. `deephys track <project>` runs it on its
own, e.g. after adding a session; `deephys track <project> --plan` and `deephys plan` (with
`tracking.enabled`) list the track groups, their sessions in recording order, the gaps
between them and the electrodes each pair of sessions shares.

- **Groups:** all wells with the same chip (chip ID, else wellplate ID) and stream, in
  recording-time order. The metadata column `track_group` overrides this (wells with the same
  value form a group). Different electrode layouts of one day are separate wells (metadata
  `experiment`) and then members of the same group. Imported sortings are not tracked: they
  have no raw data for the half-recording templates.
- **Pairs:** every pair of sessions of a group (`tracking.pairs: adjacent` and
  `tracking.max_gap_days` limit them), on the electrodes the two share. Units whose soma
  (largest peak-to-peak electrode) is not on them are left out and reported
  (`on_common_set`); units need `tracking.min_spikes_per_half` (20) spikes in each half.
- **Matching** (`deephys.tracking.template`): candidates are units whose somata are at most
  35 µm apart; their score is the cosine similarity of the two templates on the shared
  electrodes within 100 µm of the soma, at the best lag. The threshold is the larger of 0.6
  and the 95th percentile of the scores between *different* units with nearby somata within
  one session, so it adapts to the layout and the culture without labels. Accepted pairs
  (soma amplitudes within a factor of 2) are assigned one-to-one, and across the sessions of a
  group joined into tracks in order of decreasing score, never two units of one session in a
  track. `tracking.template` overrides these settings (`deephys.tracking.match.MatchParams`).
- **Density guard:** matching is validated on dense electrode layouts only. A pair whose
  units have a median of fewer than `tracking.min_shared_electrodes` (15) shared electrodes
  within 150 µm of their soma is refused (`density_action: flag` runs and marks it instead).

Outputs in `<project>/tracks/<group>/`: `tracks.parquet` (one row per unit and session:
`track_id`, session, start time, DIV, `n_sessions` of the track, `on_common_set`,
`halves_ok`), `matches.parquet` (candidate pairs with `template_score`, `template_match` and
`same_track`) and `summary.json` (per pair: units compared, matches, matched fraction,
threshold, electrode overlap and density). A group reruns when a member's analyze stage or the
tracking settings change.

```python
exp = Experiment.from_project("<project>", tracks=True)   # unit table + track_id, track_n_sessions
```

**Status:** experimental. On sessions cut from one recording the matching recovers the same
neurons at high precision; across days to weeks of development (drift, changing waveforms) it
is not validated yet. Tracked units are those on shared electrodes whose waveform is stable
between sessions: report the tracked share (`summary.json`) and do not present tracked-unit
results as the whole population.

## 2. Feature exploration (tutorial 2)

```python
from deephys.ml.experiment import Experiment

exp = Experiment.from_project("<project>")
exp.units, exp.recordings            # one row per (recording, unit) / per recording
exp.metadata_columns                 # numeric metadata are numbers ("7" -> 7)
exp.feature_groups                   # family -> its unit and network columns

X, _, _ = exp.matrix("unit", features=["activity", "waveform"])     # feature families
X, _, _ = exp.matrix("recording", features=["bursts"], unit_summary=["median"])
X, _, ids = exp.matrix("culture", features=["bursts"], grouping=("div", [7, 14, 21]),
                       culture_normalization="baseline")             # MATLAB cultureMatrix
X, _, _ = exp.matrix("recording", query="div == 14 and condition == 'WT'")
```

`features` takes column names or family names. At recording and culture level a family
gives its network columns plus the summaries (`<unit column>_median`, ...) of its unit
columns.

## 3. Phenotype analysis (tutorial 3)

```python
r = exp.classify("condition", level="recording", unit_summary=["median"], cv=5)
r.summary(); r.importance_table()
r = exp.classify("condition", level="unit", cv_level="culture")      # folds keep cultures whole
r = exp.classify("condition", level="culture", grouping=("div", [7, 14, 21]))
r = exp.regress("div", level="recording", unit_summary=["median"])
r = exp.classify("condition", normalization="combat_then_global", norm_var="plate")

red = exp.reduce("unit", "UMAP", norm_groups="well_id")              # also "PCA", "tSNE"
labels = exp.cluster_units("kmeans", input="umap", reduction=red)     # silhouette chooses k
labels = exp.cluster_units("leiden", input="umap", reduction=red)
r = exp.classify("condition", clustered_units=labels)                # per-cluster unit features
```

Statistics: `deephys.ml.stats` (`compare_features`, `anova_groups`, `paired_comparison`,
`mixed_effects_features`). Cluster helpers: `deephys.ml.cluster` (`cluster_purity`,
`cluster_proportions`, `clustered_unit_features`).

The random forest uses DeePhys's tree settings (minimum leaf 5, minimum parent 10). With few
rows per fold, as with a handful of cultures, it can hardly split and predicts close to the
class prior; a warning says so. Pass `rf=RFParams(min_leaf_size=1, min_parent_size=2)`
(`deephys.ml.models.RFParams`) for small data.

## 4. Cell-type classification (tutorial 4)

```python
from deephys.celltype.pipeline import assemble_inputs, run_celltype

inputs = assemble_inputs("<project>", "concentration",
                         identity_keys=("chip_id", "plating_date"), norm_column="culture")
result = run_celltype(inputs, candidate_cultures=[...])   # cultures whose units may seed
result.units[["label", "p_inhibitory", "seed", "label_composition"]]
```

Without a drug response, metadata labels seed the graph instead: pure excitatory and pure
inhibitory cultures named in a metadata column, or a per-unit table (e.g. from
optotagging). Labelled cultures must not be z-scored on their own, so assemble with
`norm_column=None` or a grouping that mixes them with other cultures:

```python
inputs = assemble_inputs("<project>", label_column="cell_type",
                         label_values={"pure E": "E", "pure I": "I"}, norm_column=None)
result = run_celltype(inputs)          # source "metadata"; "both" when doses are given too
result.label_check                     # leave-one-culture-out agreement per labelled culture
inputs.notes                           # metadata columns that separate labelled cultures
```

Values that already name a type ("E", "I", "excitatory", "inhibitory", 1, 2) need no
`label_values`; other values (e.g. "mixed") leave a culture to be labelled. `unit_labels`
(a Series keyed `"well:unit"`, or a table with `well_id`, `unit_id`, `label`) labels single
units and overrides the column. At least `CellTypeParams.min_label_units` (20) labelled
units of each class from `min_label_cultures` (2) cultures are needed. The composition
estimate uses every labelled unit, as in the paper's pure-culture training set; with
both sources it keeps the responders' seed-based estimate. `label_check` trains on the
other cultures' labelled units and reports how many of a held-out culture's units the
graph reaches and how many it labels correctly; a low agreement points to a culture
effect (plate, batch, DIV) rather than a cell-type effect, which `inputs.notes` may
explain.

Cell-type-stratified recording features (MATLAB `computeCellTypeFeatures`) join the
phenotyping tables as feature groups:

```python
exp_ct = exp.add_celltype_features(result)   # new Experiment; groups celltype_graph,
r = exp_ct.classify("condition", features=["celltype_balance", "celltype_correlation"])
```

The groups are `celltype_graph` (E-E / I-I sub-networks and cross-type density of the CCG,
STTC and DDC links), `celltype_balance`, `celltype_activity`, `celltype_burst` (burst E/I
against firing-rate-matched random labels) and `celltype_correlation` (STTC within and
between types), `celltype_spatial` (E / I spread, nearest-neighbour composition, spatial
mixing and E/I balance maps; needs the unit positions `x_um` / `y_um` the features stage
stores). Graph and correlation groups need the `ccg` / `sttc` feature families; the burst
group detects bursts with the well's own `bursts` parameters.

## 5. E/I analysis (tutorial 5)

```python
from deephys.ei import EIAnalyzer

eia = EIAnalyzer.from_project("<project>", result)   # labels from the cell-type result;
# a table with recording_id, unit_key, label gives a unit different labels per recording
eia.run_burst_analysis()
table = eia.summarize_burst_ei()                      # one row per recording
eia.compute_activity(); eia.compute_correlations()
```

## 6. Transfer to external data (tutorial 6)

```python
from deephys.celltype.external import classify_external_units
from deephys.celltype.features import transform_external

X_ext = transform_external(result.features, waveforms, sampling_rates, acgs, acg_bin, acg_lag,
                           groups=recording_ids)        # training feature space
out = classify_external_units(result, X_ext)            # labels, probability, confidence
out = classify_external_units(result, X_ext, cutoff="auto")      # label-free threshold
out = classify_external_units(result, X_ext, method="propagation")  # the earlier default
```

By default each external unit takes the P(inhibitory) of its nearest training units
(decision 24); `"propagation"` propagates the training seeds over one graph of both.

The external ACGs must reach at least the training ACG lag (0.1 s by default); shorter ACGs
cannot be put on the feature grid. For external data with shorter ACGs or waveforms, or a
class composition unlike the cultures' (e.g. units selected by cell type), train with a
shorter `FeatureParams(acg_lag=...)` and waveform window and without per-culture z-scoring
(`norm_column=None`), and pass `per_group=False`; tutorial 6 shows both settings.

## Figures

`deephys.plotting` (extra `plots`) draws from the returned results; every function takes an
optional `ax` (or `fig`) and returns it:

- `plot_embedding`, `plot_confusion`, `plot_importance`, `plot_regression`,
  `plot_cluster_proportions`, `plot_cluster_features` (phenotyping, clustering);
- `plot_waveforms_by_label`, `plot_acgs_by_label`, `plot_p_inhibitory` (cell types);
- `plot_burst_ei`, `plot_burst_raster`, `plot_network_activity`, `plot_ei_traces` (E/I, as
  the MATLAB EIAnalyzer plots).

## 7. Legacy data (tutorial 7)

Existing sortings are imported with `deephys import`; segment folders of concatenated
sortings are aligned to the parent sorting by spike times. MATLAB `.mat` processor objects
are not read.
