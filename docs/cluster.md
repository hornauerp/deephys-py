# Running on a SLURM cluster

`deephys run` can submit a run as SLURM job arrays instead of running it on one machine.
Each stage (`prepare`, `sort`, `curate`, `analyze`, `split`, `features`) becomes one array
with one task per well. Sorting runs on a GPU partition, the other stages on CPU nodes.

**Status: experimental, untested on a real cluster.** The runner is covered by tests with a
mocked submitter only; report problems from a first real run.

## Requirements

- `submitit` in the environment that runs `deephys` on the login node and in the tasks
  (`pip install deephys[slurm]`).
- The project folder (`--out`), the raw data and the environments on a filesystem that the
  login and compute nodes share.
- Kilosort 4 and Bombcell in a separate environment; `runner.sorting_python` points to its
  interpreter, and `sort` and `curate` use it, as in a local run.

## Configuration

```yaml
roots:                       # optional: lets a configuration written on Windows work here
  group:
    windows: 'S:\group'
    linux: /net/server/group

runner:
  mode: slurm
  sorting_python: /net/server/group/envs/sorting/bin/python
  slurm:
    partitions: {gpu: gpu, cpu: cpu}
    account: mylab
    qos: null
    array_parallelism: 16    # tasks of one stage running at once
    log_folder: null         # default: <out>/slurm
    setup:                   # shell lines run before each task
      - module load cuda
      - source activate deephys
    extra_sbatch: {constraint: a100}
    resources:               # per stage; shown with the defaults of sort and curate
      sort:   {cpus: 8, mem_gb: 64, time: "12:00:00", gpus: 1, tmp_gb: 400}
      curate: {cpus: 4, mem_gb: 32, time: "04:00:00"}
```

Unknown keys, stages and malformed time limits are errors. `time` is `MM`, `HH:MM:SS` or
`D-HH:MM:SS`; `tmp_gb` requests node-local scratch (`sbatch --tmp`); `extra_sbatch` options
override the ones set by the other keys.

## Running

```
deephys run /net/server/group/raw --metadata meta.csv --config cluster.yml --out /net/server/group/out
deephys run ... --wait        # block until all jobs ended, then print the status per well
```

Without `--wait` the command prints the job ids per stage and returns. Paths given in
another operating system's form (e.g. `S:\group\raw`) are mapped through `roots`.

## How the jobs depend on each other

- Array `k` of a stage depends on array `k` of the previous stage with `aftercorr`, so
  well *i*'s curation starts as soon as well *i*'s sorting is done.
- Stages that are current (their cache key in the well's manifest matches) are not
  submitted, and wells with nothing left to do are not submitted at all. Wells that start at
  the same stage share their arrays, so a rerun after a parameter change submits only the
  affected stages.
- A failed task cancels the later stages of its well (`--kill-on-invalid-dep=yes`); the other
  wells go on. The error is in the well's manifest and in `<out>/wells/<well>/logs/`; a task
  killed by SLURM (time limit, memory) is recorded as failed by `--wait`, and shows in
  `sacct` otherwise. Rerunning the command resumes where the wells stopped.
- Tasks write their well's manifest (one task per well at a time) and update the project
  registry with short, retried transactions. If the registry stays locked, the manifests are
  the source of truth and `Registry.rebuild` restores the index.
