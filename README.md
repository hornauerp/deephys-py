# deephys

Python successor of [DeePhys](https://github.com/hornauerp/DeePhys): from a raw HD-MEA recording
(MaxWell `.raw.h5`) to unit and network features, cell types and phenotype classification, with
SpikeInterface, Kilosort 4 and Bombcell inside the pipeline.

**Status:** early development (Phase 0/1). The MATLAB DeePhys release recorded in
[`tests/golden/SOURCE.json`](tests/golden/SOURCE.json) is the parity reference.

## Install

Analysis environment (features, ML, import of existing sortings):

```
pip install -e ".[test]"
```

Sorting environment (Kilosort 4 on a CUDA GPU, Bombcell): see `environment-sorting.yml`.

## Layout

| Package | Content |
|---|---|
| `deephys.acquisition` | discover raw files, metadata, load/window/concatenate, sort, curate, analyze, split |
| `deephys.model` | typed unit/network tables and unit links |
| `deephys.features` | feature registry and feature families |
| `deephys.pipeline` | stages, manifest, content-addressed cache, runners |
| `deephys.ml` | normalisation, cross-validation, estimators, importance |
| `deephys.celltype` | responders, graph, seeds, label propagation, composition |
| `deephys.ei` | E/I analyses |
| `deephys.plotting` | figures from returned diagnostics |
| `deephys.config` | validated configuration and presets |

## Licence

GPL-3.0-or-later (see `LICENSE`).
