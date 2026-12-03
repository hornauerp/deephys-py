# Design decisions

Decisions taken at the start of the port. Each can be revisited; a change that alters results
bumps the affected stage or feature version.

| # | Topic | Decision | Status |
|---|---|---|---|
| 1 | Raw data for from-raw validation | No restore of archived recordings. The from-raw chain is validated end to end on local recordings, and feature parity on their Kilosort 4 sortings; a comparison with the old Kilosort 2.5 sortings would only be descriptive (other sorter, other electrode set). The MaxWell metadata keys of older files stay unverified | discarded |
| 2 | From-raw reproduction of combined network + axon-scan sortings | Network-only sorting first; combined sorting on common electrodes later | default |
| 3 | Waveform source | `analyze.waveform_source: auto`: the SpikeInterface analyzer's templates (mean of up to 500 filtered spikes, µV, 1 ms before to 2 ms after the trough) whenever the analyze stage has the recording; the sorter's templates (unwhitened, µV) when they cannot be extracted and for imported sortings without raw data. Kilosort 4's own templates are 2 ms long with the trough at a third (21 samples at 10 kHz, trough at sample 7), so they end shortly after the trough and cut the repolarisation; the `hdmea` preset uses 1 ms before and 2 ms after the trough since decision 26. They are low-rank reconstructions; waveform features and QC outcomes from the two sources differ, most for small units. `analyzer` and `kilosort` force one source. Features of the two sources are not interchangeable: compare projects only within one source | accepted |
| 4 | Raw data for Bombcell | Bombcell (classic API, which matches the MATLAB output) reads raw waveforms only from an int16 binary, so the sorter's binary is kept until curation and deleted after it; if it is gone (e.g. curation reruns), a temporary copy is written | accepted |
| 5 | Mixed models | statsmodels `MixedLM` with an own Satterthwaite DF; no R dependency | default |
| 6 | Licence | GPL-3.0-or-later | accepted |
| 7 | Missing values in random forests | sklearn's native NaN handling | default |
| 8 | ComBat with unseen batches in grouped CV | Label-free per-batch estimate from the test batch's own data | default |
| 9 | Scope | Full scope | default |
| 10 | MATLAB reference | Tagged MATLAB DeePhys release, recorded in `tests/golden/SOURCE.json` | accepted |
| 11 | Brain Connectivity Toolbox measures | Vendored ports checked against the golden files | default |
| 12 | Cell-type ACG smoothing | None by default; MATLAB's label-free automatic width stays available as `acg_smoothing="auto"`. On baseline ACGs from full parent sortings, smoothing (automatic, 1 ms or 1.5 ms) separated independently validated inhibitory and excitatory responders less well than unsmoothed ACGs | default |
| 13 | catch22 | `pycatch22` v1 (a dependency; family on by default), columns named by its v1.0 feature names. MATLAB DeePhys vendors catch22 before v1.0: eight features had other names, and several are defined differently since v1.0 (matching hctsa), so the old names are not reused | default |
| 14 | Published cell-type method | Removed: only the default pipeline is maintained. The published route (supervised UMAP, isolation-forest seeds, distance counterexamples; module `deephys.celltype.published`, extra `published`) is in the history until commit ea23a7b | removed |
| 15 | Kilosort template spacing on sparse electrode selections | The `hdmea` preset uses the recording's electrode pitch (median nearest-neighbour distance) for `dmin` / `dminx` when it exceeds 1.5 × the preset's 17.5 µm. Kilosort keeps a template centre every half spacing within `max_channel_distance` of an electrode and compares all pairs of centres; dense spacing on a sparse layout (e.g. every fifth electrode) multiplied detection time by tens and could stall the GPU. Dense blocks are unchanged; overrides win | default |
| 16 | Bombcell sample-count parameters | Bombcell's Kilosort 4 defaults are sample counts for 61-sample templates. The baseline window and raw-waveform width follow the sorter's template length and trough position, and the non-somatic width thresholds (4 and 5 samples at 30 kHz) are converted to the same times at the sorting's sampling rate, as fractional samples. Scaling them by template length with Bombcell's rule for other spike widths (at least 2 and 3 samples, used before) made them about 1.5 times longer at 10 kHz, and ordinary biphasic spikes met the non-somatic criteria; with the times, clean somatic electrical images (spike-triggered averages of single cultured neurons on the same array type) are not flagged. A parameter file still overrides them | default |
| 17 | Waveform `Rise` / `Decay` | 10-90 % slopes after the trough with levels at fixed fractions of the segment's end values (trough to repolarisation peak; that peak to the following minimum), crossing times interpolated linearly. MATLAB's `slewrate`, used before (MATLAB DeePhys feature version 5), sets its levels from a histogram of the samples, so round-off of order 1e-15 in the spline interpolation could change the value of a few units by tens of percent. MATLAB DeePhys feature version 6 uses the same definition | accepted |
| 18 | Surrogates in burst detection | 50 per test (`bursts.n_surrogates`, was 20; bursts family version 3, MATLAB DeePhys feature version 7). They set the null of each unit's coupling and Gini z-scores and of the gain per ISI_N window size. With 20, a recording with a unit or threshold near its cut-off can give burst features that depend on the random draws; 50 removes most of that dependence at about twice the detection time, and more surrogates reduce it little further. 20 stays available for recordings with clear bursts | accepted |
| 19 | Cell-type label output | Graph labels (propagation from the seeds) are the `label` column; the per-culture composition labels are extra columns (`label_composition`, `p_inhibitory_composition`) | accepted |
| 20 | `spikeRhythmicity` (MATLAB, used only by an ACG-oscillation analysis) | Not ported. Its rhythm test calls most real and shuffled trains rhythmic alike, so it measures single-unit regularity, which the activity (`LocalVariation`, `RevisedLocalVariation`, `CV2InterSpikeInterval`) and `unit_regularity` families already measure | accepted |
| 21 | Curation preset | `strict_curation` (Bombcell GOOD and Kilosort good; was `published_2026`, renamed with the removal of the published method) | accepted |
| 22 | QC power criterion | The largest squared FFT magnitude of the normalised peak waveform is taken as the same spike would have as an 82-sample template at 10 kHz, where the cut-off of 1.3 was set: zero-padded to at least 8.2 ms, bins up to 5 kHz, scaled by (10 kHz / fs)^2 / 82 (QC family version 2, MATLAB DeePhys feature version 7). The squared magnitude divided by the template length, used before, grows linearly with the sampling rate and shrinks with the template length, so a fixed cut-off rejected realistic units at 20 kHz and above and short Kilosort 4 templates more often than long ones. Unchanged for 82-sample templates at 10 kHz | accepted |
| 23 | Bombcell parameters for MEA cultures | The default (`curation.bombcell_params: mea`, `deephys/acquisition/bombcell_mea.json`; preset `bombcell_defaults` restores Bombcell's own thresholds): the thresholds of Table S1 of the 2026 cell-type paper without the parameters that follow the template length or come from the data. `minNumSpikes` is 0.05 per second of the sorting (rec_s / 20); the refractory-period sweep starts at 1.5 ms, because Hill's estimate is undefined at tauR = tauC = 1 ms (Bombcell 0.94 fails there; MATLAB's estimate was infinite and never chosen). The table mainly moves units from MUA to GOOD: Bombcell's default refractory test (`ibl_sliding`) cannot confirm low contamination at the low firing rates of cultures and labels clean units MUA. With the duplicate removal it also drops units that are copies of another unit (most of their spikes within 0.5 ms of the other unit's), which the defaults accept. The parameter set is stored by name, so a project configuration does not depend on the installation path. Duplicate spikes (two detections of one spike within 0.5 ms, which make up most of the inter-spike intervals below the refractory period on these arrays) are removed before the metrics (`removeDuplicateSpikes`; Bombcell then needs the principal-component files, which are copied for it) | accepted |
| 24 | Transfer of cell-type labels to external data | Inductive by default (`classify_external_units(..., method="knn")`, MATLAB `classifyExternalUnits(..., Method="knn")`): each external unit gets the mean P(inhibitory) of its k nearest training units (k = the pipeline's `n_neighbors`, 50), weighted by 1 / distance. Label propagation over the joint graph of training and external units stays available (`"propagation"`). External units from another preparation often form their own cluster in the joint graph and reach the training units through a few of them; propagation then gives all of them about the same probability, while the inductive transfer keeps each unit's own neighbourhood. The result changes little with k | accepted |
| 25 | Bombcell spatial decay on planar arrays | Fitted over the channels within 50 µm (2D) of the template's peak channel (`curation.spatial_decay_radius_um`; `null` keeps Bombcell's fit), then the units are classified again with Bombcell's rules. Bombcell fits the 10 channels of a ±33 µm column nearest in y, which suits a linear probe; on a block-wise electrode selection the column runs out of nearby channels, the fit includes channels hundreds of µm away and stops at its start value (slope −0.1), and the unit is noise. Bombcell's own value is kept as `spatialDecaySlope_bombcell`. When Bombcell switches the metric off (electrode rows farther apart than 30 µm), nothing changes | default |
| 26 | Kilosort template window (`hdmea`) | 1 ms before and 2 ms after the trough (31 samples at 10 kHz), as the analyzer templates, instead of Kilosort's 2 ms with the trough at 0.7 ms. The short window cut the repolarisation and the baseline, so Bombcell's duration and baseline-flatness criteria (computed on the Kilosort templates) failed for many clean units. Sort and curate stage versions 3: existing projects are sorted again | default |
| 27 | Merging of accepted units | On by default for sortings from raw data (`curation.merge`): a unit's spikes within 0.3 ms after its previous spike are dropped (double detections; 0.3 to 1 % of spikes on MEA cultures), then SpikeInterface's `similarity_correlograms` merge groups among the Bombcell-accepted units (spikes of a merged unit within 0.4 ms count once: without it a merged duplicate pair carries its shared spikes twice), then removal of units sharing at least 60 % of their spikes with another (`minimum_shift`; `curation.merge.duplicate_threshold: 0.8` removes more conservatively, e.g. when only few units are present to begin with; pairs compared from 5 % shared spikes instead of SpikeInterface's 20 %, which never tests a small unit copied inside a large one). The preset's thresholds are kept: looser ones mostly add pairs of different neurons. A merged unit keeps the id of its member with the most spikes, so ids stay those of the sorting (SpikeInterface's `append` ids can collide with units that were not accepted). The merge has its own high-pass setting so that changing `analyze` does not curate again. Imported sortings are used as they are (they were curated before) | default |
| 28 | Unit tracking across sessions | Template matching on the half-recording templates of two sessions (`deephys.tracking.template`): candidates with somata at most 35 µm apart, cosine similarity on the shared electrodes within 100 µm of the soma at the best lag, a threshold from the similarity of neighbouring units within one session (at least 0.6, 95th percentile), one-to-one assignment and tracks joined in order of decreasing score without two units of one session. Pairs whose units have a median of fewer than 15 shared electrodes within 150 µm are refused: only dense layouts were tested. UnitMatch was evaluated as well and is not included: on sessions cut from one recording it found fewer of the same neurons at a lower precision, missed small units, needs numpy < 2 and is licensed for non-commercial use only. Across days not validated yet | experimental |

## Conventions

- **Hashes:** SHA-256 of canonical JSON (`deephys.pipeline.hashing`). MATLAB `paramHash` IDs
  are not reproducible and are not used.
- **Randomness:** generators derive from the base seed and stable keys (well ID, stage), never
  from iteration order (`deephys.pipeline.rng`).
- **Caching:** a stage reruns when its parameters, version, input identity or any upstream
  key changes (`deephys.pipeline.manifest`, `deephys.pipeline.stages`).
- **Versions:** a change to a stage's or feature family's results bumps its version, so
  cached results rerun. `tests/features/test_family_versions.py` pins every family's output
  on a synthetic piece to its version and fails when the numbers change without a bump.
- **Inputs are read-only:** outputs go under `--out`, never next to a sorting or recording.
- **Indices** are 0-based everywhere, including in the golden files.
- **Numba kernels are serial.** The default threading layer is not safe when parallel
  kernels are launched from several threads, which the runner does in inline mode.

## Known differences from MATLAB DeePhys

- Random draws (surrogates, Louvain, rewiring) use numpy generators, so results that
  depend on them agree only statistically.
- Regularity exponential fits (`RegularityFit`, `NetworkRegularityFit`) fit few peaks and
  are ill-conditioned; their value depends on the start point in MATLAB too.
- Eigenvector centrality of a graph whose leading eigenvalue is shared by several
  components is not unique; any unit-norm eigenvector is returned.
- Composition: units counted with a known label (the graph seeds) keep that label as their
  per-unit identity. MATLAB's estimateClassComposition gives them the posterior under the
  prior estimated from the other units, which flips seeds when they hold most of a culture's
  inhibitory units; the per-culture fractions are the same.
- Cell-type features: ACGs are not smoothed by default (decision 12); MATLAB chooses a width
  automatically. Set `FeatureParams(acg_smoothing="auto")` to reproduce MATLAB.
- E/I analysis (`deephys.ei`): only the burst-event analysis is ported (bursts from
  `detect_network_bursts`, so labels play no part in finding them). MATLAB's `detectBursts`
  labels burst bins by the I/E ratio, which makes I/E statements about those bursts circular;
  it and the burst cutouts built on it are not ported.
- E/I: each recording and stage draws its random I sets from its own stream; MATLAB uses
  `Seed=1` per recording. Null-based columns therefore agree only statistically.
- E/I rhythm: an undefined split-half correlation gives P = NaN; MATLAB gives P = 0
  (`NaN >= NaN` is false), which reads as significant.
- E/I group summaries take medians that skip NaN; MATLAB's `groupsummary` median propagates it.
- Spatial: Ripley's surrogate envelope is not computed (it feeds neither `RipleysL_max` nor
  `ClusterScale`). Undefined spatial, burst and connectivity columns are written as NaN, so
  every piece has the same columns; MATLAB omits them.
- catch22 (decision 13): values come from catch22 v1.0, MATLAB's toolbox is pre-1.0. On binned
  spike counts, 8 of the 22 features agree exactly, 5 within about 1e-3, and 9 differ
  substantially (e.g. the automutual-information, binary-stretch and fluctuation-analysis
  features). Columns carry the v1.0 names, so they cannot be mistaken for MATLAB's.
- Bursts: `InterFiringRate` skips zero-length inter-burst intervals (touching bursts). In
  MATLAB they give 0/0 and the median, and with it the feature, is NaN.
- DDC: a silent unit gives zero significant links, not the NaN matrix MATLAB returns
  (its all-NaN check runs after the diagonal is zeroed and never fires).
