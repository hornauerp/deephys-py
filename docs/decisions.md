# Design decisions

Decisions taken at the start of the port. Each can be revisited; a change that alters results
bumps the affected stage or feature version.

| # | Topic | Decision | Status |
|---|---|---|---|
| 1 | Raw data for from-raw validation | No restore of archived recordings. The from-raw chain is validated end to end on local recordings, and feature parity on their Kilosort 4 sortings; a comparison with the old Kilosort 2.5 sortings would only be descriptive (other sorter, other electrode set). The MaxWell metadata keys of older files stay unverified | discarded |
| 2 | From-raw reproduction of combined network + axon-scan sortings | Network-only sorting first; combined sorting on common electrodes later | default |
| 3 | Waveform source | `analyze.waveform_source: auto`: the SpikeInterface analyzer's templates (mean of up to 500 filtered spikes, µV, 1 ms before to 2 ms after the trough) whenever the analyze stage has the recording; the sorter's templates (unwhitened, µV) when they cannot be extracted and for imported sortings without raw data. Kilosort 4 templates at 10 kHz are 21 samples with the trough at sample 7, so they end 1.4 ms after the trough and cut the repolarisation, and they are low-rank reconstructions. On two local wells the two sources gave waveform features with Spearman 0.39–0.98 and differed in QC for 26 of 281 units. `analyzer` and `kilosort` force one source. Features of the two sources are not interchangeable: compare projects only within one source | accepted |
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
| 16 | Bombcell sample-count parameters | Bombcell's Kilosort 4 defaults are sample counts for 61-sample templates. The baseline window and raw-waveform width follow the sorter's template length and trough position, and the non-somatic width thresholds are scaled by template length with Bombcell's own rule (at least 2 and 3 samples); a parameter file still overrides them | default |
| 17 | Waveform `Rise` / `Decay` | 10-90 % slopes after the trough with levels at fixed fractions of the segment's end values (trough to repolarisation peak; that peak to the following minimum), crossing times interpolated linearly. MATLAB's `slewrate`, used before (MATLAB DeePhys feature version 5), sets its levels from a histogram of the samples, so round-off of order 1e-15 in the spline interpolation could change the value of a few units by tens of percent. MATLAB DeePhys feature version 6 uses the same definition | accepted |
| 18 | Surrogates in burst detection | 50 per test (`bursts.n_surrogates`, was 20; bursts family version 3, MATLAB DeePhys feature version 7). They set the null of each unit's coupling and Gini z-scores and of the gain per ISI_N window size. With 20, a recording with a unit or threshold near its cut-off gave burst features that depended on the draws (StdFR up to 18 % between seeds, BurstFractionSpikes up to 0.08 for single units); with 50 the largest spread was 6 % and no unit moved by more than 0.05, at about twice the detection time. 100 or 200 did not reduce it further. 20 stays available for recordings with clear bursts | accepted |
| 19 | Cell-type label output | Graph labels (propagation from the seeds) are the `label` column; the per-culture composition labels are extra columns (`label_composition`, `p_inhibitory_composition`) | accepted |
| 20 | `spikeRhythmicity` (MATLAB, used only by the hiPSC ACG analysis) | Not ported. On real units it calls 82–90 % of trains rhythmic, shuffled trains as often, so it detects single-unit regularity, which the activity (`LocalVariation`, `RevisedLocalVariation`, `CV2InterSpikeInterval`) and `unit_regularity` families already measure | accepted |
| 21 | Curation preset | `strict_curation` (Bombcell GOOD and Kilosort good; was `published_2026`, renamed with the removal of the published method) | accepted |
| 22 | QC power criterion | The largest squared FFT magnitude of the normalised peak waveform is taken as the same spike would have as an 82-sample template at 10 kHz, where the cut-off of 1.3 was set: zero-padded to at least 8.2 ms, bins up to 5 kHz, scaled by (10 kHz / fs)^2 / 82 (QC family version 2, MATLAB DeePhys feature version 7). The squared magnitude divided by the template length, used before, grows with the sampling rate and shrinks with the template length: the same spikes failed at 20 kHz (38 % of synthetic units, 0 % at 10 kHz), and 21-sample Kilosort 4 templates at 10 kHz got about 4 times the power of 82-sample Kilosort 2.5 templates (5.6 % of one well's units failed on power alone, none now). Unchanged for 82-sample templates at 10 kHz | accepted |
| 23 | Bombcell parameters for MEA cultures | Preset `mea_bombcell` (`deephys/acquisition/bombcell_mea.json`): the thresholds of Table S1 of the 2026 cell-type paper without the parameters that follow the template length or come from the data. `minNumSpikes` is 0.05 per second of the sorting (rec_s / 20); the refractory-period sweep starts at 1.5 ms, because Hill's estimate is undefined at tauR = tauC = 1 ms (Bombcell 0.94 fails there; MATLAB's estimate was infinite and never chosen). Bombcell's own defaults stay the default. On two local Kilosort 4 wells Table S1 raises GOOD from 1 to 9 of 202 and from 15 to 87 of 855 units (mostly former MUA); most rejections are still noise and non-somatic labels from waveform-shape criteria (failed peak detection, positive peak above 0.8 of the trough) that the table does not change | accepted |
| 24 | Transfer of cell-type labels to external data | Inductive by default (`classify_external_units(..., method="knn")`, MATLAB `classifyExternalUnits(..., Method="knn")`): each external unit gets the mean P(inhibitory) of its k nearest training units (k = the pipeline's `n_neighbors`, 50), weighted by 1 / distance. Label propagation over the joint graph of training and external units stays available (`"propagation"`). On mouse CellExplorer units half the units had no graph edge to a training unit and the training units they reached were 58 % inhibitory, so propagation gave every unit about the same probability (interneurons median 0.78, pyramidal 0.55; balanced accuracy 0.71 at the cut-off 0.5). The kNN transfer gives 0.92 / 0.36 and balanced accuracy 0.85–0.88 at 0.5 for k = 15 to 100 and two training seeds (0.84–0.90 with the inferred cut-off); rat in vivo stays at 30–32 % inhibitory | accepted |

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
