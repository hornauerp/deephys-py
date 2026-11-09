# Validation on real data

Scripts that check deephys against MATLAB DeePhys and against independent labels on real
recordings. They are run by hand: they need data, and the parity script needs MATLAB with a
MATLAB DeePhys checkout. The test suite covers their helpers on synthetic data
(`tests/validation`).

Keep configurations, outputs and reports **outside this repository**: they name datasets and
hold results. Inputs are only read; every script refuses an output folder inside an input.

## Feature parity with MATLAB DeePhys

```
python validation/feature_parity.py <config.yaml> [--steps import windows matlab compare]
```

For each listed Kilosort sorting: `deephys import` into `<out>/project`; the frames of the
chosen segments in the parent sorting go to `<out>/windows.csv`; MATLAB DeePhys runs
`RecordingProcessor.runAll` on exactly those windows (`matlab/deephys_windows.m`, spikes cut
in memory, QC rates from the whole parent sorting, as deephys does); then unit features of
the common units, network features and the CCG / STTC matrices are compared column by column.
`<out>/report.md` lists both commits, the unit counts and every column beyond 1e-6.

Tiers (largest relative difference per column): exact ≤ 1e-9, close ≤ 1e-6, numeric ≤ 1e-3,
otherwise differs; `nan_mismatch` when a value is NaN in one implementation only. Columns
that depend on random draws or differ by design (see "Known differences" in
`docs/decisions.md`) are marked `known` and do not count as failures.

```yaml
out: <output folder>                 # project, MATLAB tables, comparison, report
deephys_matlab: <MATLAB DeePhys checkout>
matlab: <matlab executable>          # default: matlab on PATH
config: <deephys config YAML>        # optional, for the import (e.g. existing.gain_to_uv)
sortings:                            # Kilosort sorter folders (parent sortings), read only
  - path: <sorter folder>
    segments: [0]                    # segment indices to compare (default [0])
matlab_options:
  bombcell: true                     # filter units by Bombcell types 1 and 2, as the import does
  sttc_surrogates: 100
  small_world_iterations: 10
```

The import needs Bombcell's `cluster_bc_unitType.tsv` in each sorter folder. Kilosort 4
output carries no gain: set `existing.gain_to_uv` to the value MATLAB DeePhys uses
(`QC.LSB`) so both apply the same amplitude criterion.

## Cell-type benchmark

```
python validation/celltype_benchmark.py <project> --out <folder> --group-column <column>
    --candidate <value> [--control <value> --validation <value>] [--by <column>]
    [--identity-keys ...] [--qc strict|loose] [--seeds 42 1]
```

Runs the default cell-type path on a dose-response project and reports the inhibitory
fraction pooled, per culture group and per `--by` group. With `--control` and `--validation`
it builds an independent validation set from the validation cultures' responders (thresholds
calibrated on the control cultures; see the script's docstring) and reports AUC and balanced
accuracy of the labels on it.

`--method published` runs `deephys.celltype.published` (the published 2026 route; needs
umap-learn) instead of the default path; `--norm-column` sets its normalisation groups. It gives
labels only, so the validation set scores balanced accuracy, not AUC.

## Cell types: MATLAB DeePhys on the same recordings

```
python validation/celltype_matlab.py <project> <celltype_benchmark output> --out <folder>
    --deephys-matlab <checkout> --group-column <column> --candidate <v> --control <v>
    --validation <v> [--identity-keys ...] [--seed 42]
```

Exports every recording with a dose as frames of its parent sorting, runs MATLAB DeePhys's
default cell-type path on them (`matlab/celltype_windows.m`, including
`validateIndependentResponders`) and compares stage by stage with the deephys run: responders,
seeds, labels, and the AUC of each classifier's P(inhibitory) on both validation sets (deephys's
and MATLAB's).

## Transfer to other preparations

```
python validation/transfer_benchmark.py <project> --out <folder> --group-column <column>
    --candidate <v> --waveforms <csv> --sampling-rate <Hz>
    (--acgs <csv> --acg-bin <s> --acg-lag <s> | --spikes <csv>)
    [--units <csv> --group <column> --label-column <column> --inhibitory ... --excitatory ...]
    [--setting default|transfer] [--acg-smoothing <ms>|auto] [--cutoff auto|<p>]
```

Trains the default cell-type path on the project, maps external units (raw waveforms, ACGs or
spike times) into its feature space and labels them through the joint graph, with the
label-free cut-off by default. Reports the inhibitory fraction and, with ground-truth labels,
AUC, balanced accuracy and the confusion matrix. `transfer` drops the per-group z-score and uses
±50 ms ACGs and a short waveform window, for data whose class composition is not representative
or whose waveforms are short.
