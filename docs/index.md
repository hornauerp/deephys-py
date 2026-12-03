# deephys

Python successor of [DeePhys](https://github.com/hornauerp/DeePhys): from a raw HD-MEA recording
(MaxWell `.raw.h5`) to unit and network features, cell types and phenotype classification, with
SpikeInterface, Kilosort 4 and Bombcell inside the pipeline.

## Install

Analysis environment (features, ML, import of existing sortings):

```bash
pip install -e ".[test]"        # optional extras: plots, slurm, docs
```

Sorting environment (Kilosort 4 on a CUDA GPU, Bombcell): see `environment-sorting.yml`, and
point `runner.sorting_python` to its interpreter.

## Quick start

```bash
deephys plan <raw_path>                                   # wells found, nothing run
deephys run <raw_path> --out <project> --metadata meta.csv
deephys import <sorter folders> --out <project>           # existing Kilosort sortings
deephys track <project>                                   # same units across sessions (experimental)
```

```python
from deephys.ml.experiment import Experiment

exp = Experiment.from_project("<project>")
X, y, ids = exp.matrix("recording", features=["bursts"], unit_summary=["median"])
```

Each well gets `<project>/wells/<well_id>/` with its stage outputs and a `manifest.json`;
reruns skip stages whose inputs, parameters and versions are unchanged.

## Where to go next

- [Workflows](workflows.md): the analyses of the MATLAB tutorials in deephys.
- [Tutorials](tutorials/index.md): notebooks from a raw recording to results.
- [Example metadata](examples/README.md): metadata tables for common experimental designs.
- [Decisions](decisions.md): defaults, their reasons and the differences from MATLAB DeePhys.
- [API reference](api/config.md).
