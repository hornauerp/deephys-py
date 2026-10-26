# Design decisions

Decisions taken at the start of the port. Each can be revisited; a change that alters results
bumps the affected stage or feature version.

| # | Topic | Decision | Status |
|---|---|---|---|
| 1 | Raw data for from-raw validation | Restore one archived recording date and re-sort 3–4 wells | waiting for restore |
| 2 | From-raw reproduction of combined network + axon-scan sortings | Network-only sorting first; combined sorting on common electrodes later | default |
| 3 | Waveform source | Kilosort templates (unwhitened, µV) until analyzer templates are validated against them | default |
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
| 14 | Published cell-type method | Kept outside the default pipeline in `deephys.celltype.published` (`published_2026()`, extra `published`): supervised UMAP (umap-learn), isolation-forest seeds, distance counterexamples, with the reference run's parameters. umap-learn is not MATLAB's UMAP, so labels agree only approximately | default |

## Conventions

- **Hashes:** SHA-256 of canonical JSON (`deephys.pipeline.hashing`). MATLAB `paramHash` IDs
  are not reproducible and are not used.
- **Randomness:** generators derive from the base seed and stable keys (well ID, stage), never
  from iteration order (`deephys.pipeline.rng`).
- **Caching:** a stage reruns when its parameters, version, input identity or any upstream
  key changes (`deephys.pipeline.manifest`, `deephys.pipeline.stages`).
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
