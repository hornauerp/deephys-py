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

## Conventions

- **Hashes:** SHA-256 of canonical JSON (`deephys.pipeline.hashing`). MATLAB `paramHash` IDs
  are not reproducible and are not used.
- **Randomness:** generators derive from the base seed and stable keys (well ID, stage), never
  from iteration order (`deephys.pipeline.rng`).
- **Caching:** a stage reruns when its parameters, version, input identity or any upstream
  key changes (`deephys.pipeline.manifest`, `deephys.pipeline.stages`).
- **Inputs are read-only:** outputs go under `--out`, never next to a sorting or recording.
- **Indices** are 0-based everywhere, including in the golden files.
