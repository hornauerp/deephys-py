# DeePhys golden reference files

Inputs and outputs of deterministic DeePhys (MATLAB) functions on small synthetic data,
for checking another implementation numerically. Written by `Tests/export_reference.m`.
`SOURCE.json` records the repository commit (`git describe`), MATLAB and toolbox versions,
the export date and the list of cases. Everything is derived from fixed seeds, so a second
export gives identical numbers (only the date in `SOURCE.json` differs).

## Layout

    <function>/<case>.h5                    one HDF5 file per case
    <function>/<case>_<name>.parquet        tables of that case

`<function>` is the MATLAB function (static wrappers: `buildKNNGraph` = `CellTypeClassifier.knnGraph`,
`propagateLabels`, `communityEnrichmentTest` = `CellTypeClassifier.communityEnrichment`,
`computeACG` = `CellTypeClassifier.computeACG`; `ComBat` = the `combat` step of `NormalizationPipeline`
(fit_transform / transform); `weight_conversion_lengths` = `weight_conversion(W, 'lengths')`).

## HDF5 file

- Datasets `/inputs/<name>` and `/outputs/<name>`; structs become groups (`/outputs/info/Landscape/N`),
  cell arrays and struct arrays become groups with datasets `0`, `1`, ... (0-based).
- Arrays are stored as written by MATLAB `h5create` / `h5write` (column-major). h5py shows them
  with reversed axes: a MATLAB array of size [r c] is read as shape (c, r), a 3-D array [a b c] as
  (c, b, a). The root attribute `layout = "matlab-column-major"` marks this; a Python loader has to
  transpose every dataset (`a.T`, i.e. reverse all axes) to recover the MATLAB array. Vectors are
  therefore (1, n) or (n, 1) as in MATLAB; scalars are (1, 1).
- Logical values are `uint8` (0 / 1). NaN is stored as NaN. Numeric class is kept (double, single,
  uint16 for CCG counts, ...).
- Root attributes (all JSON strings except `layout`, `function`, `case`):
  - `options`      options / parameters the function was called with (NaN becomes null)
  - `strings`      map dataset path -> list of strings (strings and cellstr are not datasets)
  - `tables`       map dataset path -> parquet file name next to the h5 file
  - `empty`        map dataset path -> MATLAB size of an empty array / table that was not written
  - `lists`        map group path -> number of elements (cell arrays, struct arrays)
  - `index_valued` datasets / table columns that hold indices (see below)
- Sparse matrices are written dense.

## Indices are 0-based

MATLAB counts from 1. Every index of a unit, template, channel, community or seed written here
was converted to 0-based (value - 1) and is listed in the root attribute `index_valued`:

| function | index-valued data |
| --- | --- |
| CCG, computeConnectivityCCG | `inputs/spike_units` (unit of each spike); output `ccg` / `CCGs` axes 2 and 3 follow this unit order; `outputs/ExcitatoryConnection`, `outputs/InhibitoryConnection` ([source, target] unit pairs) |
| computeActivityFeatures, sttc (all-pairs cases) | `inputs/spike_units` |
| computeWaveformFeatures | `inputs/peak_channel` (channel of each unit's template used for the waveform) |
| detectNetworkBursts | `inputs/spike_units`, `outputs/bursts/Superburst` (index into the superburst list, -1 = not part of a superburst), `outputs/info/Units` column `Unit` |
| propagateLabels | `inputs/seed_idx` (seed nodes) |
| communityEnrichmentTest | `inputs/M` (community of each unit), `outputs/T` column `Community`, `outputs/inh_comm`, `outputs/exc_comm` |
| zscoreByGroup | `outputs/fallback` (group indices) |

Not converted: labels without index meaning (`inputs/strata`, ComBat batch labels, `seed_y` classes
1 = excitatory / 2 = inhibitory), `Level` and `Scales` numbering in detectNetworkBursts tables,
and graph-theory outputs that count nodes (`N`, `K`, `Nk`, `n_iter`). Matrix rows / columns of
graphs are the node order; node k of a matrix is unit k - 1.

## Tables

MATLAB tables are written with `parquetwrite` to `<case>_<name>.parquet` (`<name>` = path below
`inputs/` or `outputs/`, `/` replaced by `_`) and listed in the root attribute `tables`. Index
columns are converted as above.

## Not exported

Stochastic functions are not exported: `community_louvain` (random node order), the surrogate based
significance of `computeConnectivitySTTC`, `randmio_*` rewiring and hence `computeGraphFeatures`
(Louvain modularity, small-worldness), and the bootstrap / permutation functions.
