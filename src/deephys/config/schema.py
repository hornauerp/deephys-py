"""Validated run configuration.

One YAML file covers sorting, curation and analysis. Unknown keys and invalid values raise
errors instead of being ignored, and the resolved configuration is saved with every output.
Feature, ML and cell-type sections are added with their phases.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SortingConfig(_Strict):
    sorter: Literal["kilosort4"] = "kilosort4"
    preset: str = "hdmea"
    overrides: dict[str, Any] = Field(default_factory=dict)
    use_binary_file: bool = True
    keep_binary: bool = False
    scratch: Path | None = None
    scratch_quota_gb: float | None = Field(default=None, gt=0)


#: Bombcell thresholds for MEA cultures shipped with deephys (``curation.bombcell_params: mea``).
MEA_BOMBCELL_PARAMS = Path(__file__).parents[1] / "acquisition" / "bombcell_mea.json"


class MergeConfig(_Strict):
    # Merge oversplit accepted units and remove duplicates (deephys.acquisition.merge), on
    # sortings from raw data; imported sortings are used as they are.
    enabled: bool = True
    preset: str = "similarity_correlograms"  # spikeinterface compute_merge_unit_groups preset
    remove_redundant: bool = True
    # Share of shared spikes from which a unit counts as a duplicate and is removed. Use 0.8 for a
    # more conservative removal (e.g. when only few units are present to begin with).
    duplicate_threshold: float = Field(default=0.6, gt=0, le=1)
    # pairs are compared from this share of shared spikes (SpikeInterface's 0.2 misses small copies)
    agreement_threshold: float = Field(default=0.05, gt=0, le=1)
    censor_ms: float | None = Field(default=0.4, ge=0)  # merged spikes this close count once
    max_spikes_per_unit: int = Field(default=500, gt=0)  # spikes per unit for the templates
    highpass_hz: float = Field(default=150.0, gt=0)  # filter for the templates (as analyze's)


class CurationConfig(_Strict):
    # Bombcell parameters: "mea" (the MEA culture thresholds shipped with deephys), a JSON file
    # of Bombcell parameters, or None for Bombcell's own defaults. "mea" is resolved on the
    # machine that runs the stage, so a project config stays valid across installations.
    bombcell_params: Literal["mea"] | Path | None = "mea"
    accepted_types: tuple[int, ...] = (1, 2)  # 0 noise, 1 good, 2 MUA, 3/4 non-somatic
    require_ks_good: bool = False
    # Bombcell reads raw waveforms from an int16 binary only. "binary": keep the sorter's
    # binary until curation, then delete it (unless sorting.keep_binary); "recording": write
    # a temporary copy of the recording; "none": skip raw-waveform metrics.
    raw_metrics: Literal["binary", "recording", "none"] = "binary"
    # Spatial decay fitted over the channels within this distance (µm, 2D) of the peak channel
    # instead of Bombcell's linear-probe channel column; None keeps Bombcell's fit.
    spatial_decay_radius_um: float | None = Field(default=50.0, gt=0)
    # A unit's spikes this close after its previous spike are double detections and dropped
    # wherever the sorting is read (sortings from raw data; None keeps them).
    duplicate_censor_ms: float | None = Field(default=0.3, ge=0)
    merge: MergeConfig = MergeConfig()

    @model_validator(mode="after")
    def _check_types(self) -> CurationConfig:
        bad = [t for t in self.accepted_types if t not in (0, 1, 2, 3, 4)]
        if bad or not self.accepted_types:
            raise ValueError(f"accepted_types must be a non-empty subset of 0-4, got {bad}")
        return self

    @property
    def bombcell_params_file(self) -> Path | None:
        """The Bombcell parameter file to use; None for Bombcell's defaults."""
        return MEA_BOMBCELL_PARAMS if self.bombcell_params == "mea" else self.bombcell_params


class AnalyzeConfig(_Strict):
    # "auto": analyzer templates (mean filtered spikes, uV), else the sorter's templates.npy
    waveform_source: Literal["auto", "analyzer", "kilosort"] = "auto"
    highpass_hz: float = Field(default=150.0, gt=0)
    max_spikes_per_unit: int = Field(default=500, gt=0)
    sparsity_radius_um: float = Field(default=100.0, gt=0)
    auto_merge: bool = False
    # Dense templates of the first and second half of the recording (templates_halves.npz),
    # the input of unit tracking across sessions; always on with tracking.enabled.
    split_half_templates: bool = False


class ExistingConfig(_Strict):
    """Import of existing sortings without raw data (``deephys import``)."""

    # "templates": units are spike_templates, as MATLAB DeePhys reads sortings;
    # "clusters": units are spike_clusters (phy curation applied).
    unit_key: Literal["templates", "clusters"] = "templates"
    # uV per recording unit when spikeinterface_recording.json has none.
    gain_to_uv: float | None = Field(default=None, gt=0)


class FeaturesConfig(_Strict):
    """Feature families to compute and their parameters (validated by each family)."""

    # As MATLAB DeePhys's defaults; "ddc" is available but off (as Analyses.Connectivity).
    # MATLAB runs catch22 whenever its compiled functions exist; pycatch22 is a dependency here.
    families: tuple[str, ...] = ("qc", "activity", "unit_regularity", "network_regularity",
                                 "waveform", "acg", "bursts", "ccg", "sttc", "graph", "spatial", "catch22")
    params: dict[str, dict[str, Any]] = Field(default_factory=dict)


class ScanConfig(_Strict):
    """Axon scans of the same wells (needs the ``axon`` extra, i.e. axon_tracking).

    When enabled, every network well is paired with the axon scan of the same session, chip
    and well, which is sorted on its fixed electrodes and turned into unit footprints
    (``scan_sort`` and ``scan_units`` stages), matched to the network units (``match``) and
    described by footprint features (``axon_features``). Wells without an axon scan are unaffected.
    """

    enabled: bool = False
    # A network well pairs with axon scans of the same chip (chip ID, else wellplate ID) and
    # well recorded at most max_gap_h hours apart; without a chip ID, only within the same
    # session folder. Several candidates: the closest in time ("closest"), or the first one
    # after the network recording ("after", falling back to closest).
    pairing: Literal["closest", "after"] = "closest"
    max_gap_h: float = Field(default=24.0, gt=0)
    # Where to look for axon scans besides the raw path given to `deephys run` (a file,
    # folder or glob), e.g. when network recordings and scans are in different folders.
    search_path: str | None = None
    # Overrides of axon_tracking.scan.hdmea_sorter_params (e.g. {"block_channels": 16}).
    sorter_overrides: dict[str, Any] = Field(default_factory=dict)
    # Overrides of axon_tracking.scan.SCAN_QC_PARAMS / SCAN_TE_PARAMS.
    qc: dict[str, Any] = Field(default_factory=dict)
    templates: dict[str, Any] = Field(default_factory=dict)
    # Network units whose soma is not covered by the scan's units become extra regressors of
    # the footprint deconvolution.
    network_regressors: bool = True
    network_exclusion_um: float = Field(default=35.0, gt=0)
    # Sparse footprints: electrodes above sparse_z x noise and above the level that a share
    # sparse_null_share of the unit's null footprint reaches, plus all within ring_um of the soma.
    sparse_z: float = Field(default=3.0, gt=0)
    sparse_null_share: float = Field(default=0.01, ge=0, le=1)
    ring_um: float = Field(default=52.5, ge=0)
    # Also keep the dense footprints as electrode grids (about 7 MB per unit).
    keep_grids: bool = False
    # Overrides of deephys.axon.match.MatchParams (e.g. {"min_score": 0.7}).
    match: dict[str, Any] = Field(default_factory=dict)
    # Overrides of deephys.axon.footprint.FootprintParams (e.g. {"z_threshold": 6}).
    footprint: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check_overrides(self) -> ScanConfig:
        from ..axon.footprint import FootprintParams
        from ..axon.match import MatchParams

        for name, cls in (("match", MatchParams), ("footprint", FootprintParams)):
            try:
                cls(**getattr(self, name))
            except TypeError as err:
                raise ValueError(f"scans.{name}: {err}") from err
        return self


class TrackingConfig(_Strict):
    """The same units across sessions of one chip and well (``deephys track``; experimental).

    Wells form a track group by chip (chip ID, else wellplate ID) and stream, or by the
    metadata column ``track_group``. Every selected pair of sessions of a group is compared by
    template matching on the electrodes the two share (``deephys.tracking.template``), and
    the accepted pairs are joined into tracks. Validated on sessions cut from one recording
    only; drift and changes of the culture over days are not.
    """

    # Also run at the end of `deephys run`; turns analyze.split_half_templates on.
    enabled: bool = False
    # Session pairs to compare: every pair, or only neighbours in recording order.
    pairs: Literal["all", "adjacent"] = "all"
    max_gap_days: float | None = Field(default=None, gt=0)  # skip pairs further apart
    # Density guard: matching is validated on dense electrode layouts only. A pair whose units
    # have a median of fewer shared electrodes within channel_radius_um of their soma is
    # refused ("refuse") or run and marked ("flag").
    channel_radius_um: float = Field(default=150.0, gt=0)
    min_shared_electrodes: float = Field(default=15.0, ge=0)
    density_action: Literal["refuse", "flag"] = "refuse"
    # Warn when two sessions share less than this share of the smaller layout.
    min_electrode_overlap: float = Field(default=0.5, ge=0, le=1)
    # Units need this many spikes in each half of their session to be compared.
    min_spikes_per_half: int = Field(default=20, ge=1)
    # Overrides of deephys.tracking.match.MatchParams (e.g. {"min_score": 0.7}).
    template: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check_template(self) -> TrackingConfig:
        from ..tracking.match import MatchParams

        try:
            MatchParams(**self.template)
        except TypeError as err:
            raise ValueError(f"tracking.template: {err}") from err
        return self


class AcquisitionConfig(_Strict):
    bit_depth: int = Field(default=10, ge=8, le=16)
    session_level: Literal["date_folder", "parent"] = "date_folder"
    remove_saturated: bool = True


class SlurmResources(_Strict):
    """Resources of one stage's array tasks (one task per well)."""

    cpus: int = Field(default=1, ge=1)
    mem_gb: float = Field(default=8.0, gt=0)
    # sbatch time limit: "MM", "HH:MM:SS" or "D-HH:MM:SS".
    time: str = "01:00:00"
    gpus: int = Field(default=0, ge=0)
    tmp_gb: float | None = Field(default=None, gt=0)  # node-local scratch (sbatch --tmp)

    @model_validator(mode="after")
    def _check_time(self) -> SlurmResources:
        time_to_minutes(self.time)
        return self


def time_to_minutes(value: str) -> int:
    """Minutes of an sbatch time limit (``MM``, ``HH:MM:SS`` or ``D-HH:MM:SS``), rounded up."""
    m = re.fullmatch(r"(?:(\d+)-)?(\d+)(?::(\d+)(?::(\d+))?)?", value.strip())
    if m is None:
        raise ValueError(f"Invalid time limit {value!r}; use MM, HH:MM:SS or D-HH:MM:SS")
    has_days = m.group(1) is not None
    days = int(m.group(1) or 0)
    a, b, c = (int(x) if x is not None else None for x in m.groups()[1:])
    if has_days:  # D-HH, D-HH:MM or D-HH:MM:SS
        h, mi, sec = a, b or 0, c or 0
    elif b is None:  # MM
        h, mi, sec = 0, a, 0
    elif c is None:  # MM:SS
        h, mi, sec = 0, a, b
    else:  # HH:MM:SS
        h, mi, sec = a, b, c
    total = days * 1440 + h * 60 + mi + (1 if sec else 0)
    if total <= 0:
        raise ValueError(f"Time limit {value!r} must be positive")
    return total


class SlurmPartitions(_Strict):
    gpu: str | None = None  # sorting; None: the cluster's default partition
    cpu: str | None = None  # all other stages


class SlurmStageResources(_Strict):
    """Per-stage resources; sorting needs a GPU and scratch, the rest runs on CPUs."""

    prepare: SlurmResources = SlurmResources(cpus=2, mem_gb=8, time="02:00:00")
    sort: SlurmResources = SlurmResources(cpus=8, mem_gb=64, time="12:00:00", gpus=1)
    curate: SlurmResources = SlurmResources(cpus=4, mem_gb=32, time="04:00:00")
    analyze: SlurmResources = SlurmResources(cpus=4, mem_gb=32, time="04:00:00")
    split: SlurmResources = SlurmResources(cpus=2, mem_gb=16, time="02:00:00")
    features: SlurmResources = SlurmResources(cpus=4, mem_gb=32, time="04:00:00")
    scan_sort: SlurmResources = SlurmResources(cpus=8, mem_gb=64, time="12:00:00", gpus=1)
    scan_units: SlurmResources = SlurmResources(cpus=8, mem_gb=64, time="08:00:00")
    match: SlurmResources = SlurmResources(cpus=2, mem_gb=16, time="01:00:00")
    axon_features: SlurmResources = SlurmResources(cpus=1, mem_gb=8, time="01:00:00")


class SlurmConfig(_Strict):
    """Job arrays on a SLURM cluster (``runner.mode: slurm``, needs the ``slurm`` extra)."""

    partitions: SlurmPartitions = SlurmPartitions()
    resources: SlurmStageResources = SlurmStageResources()
    account: str | None = None
    qos: str | None = None
    # Further sbatch options as {name: value}, e.g. {"constraint": "a100"}; they override the
    # options set above.
    extra_sbatch: dict[str, str | int | float | bool] = Field(default_factory=dict)
    # Maximum number of array tasks of one stage running at once (sbatch --array=..%N).
    array_parallelism: int = Field(default=16, ge=1)
    # Folder for submission files and job logs; None: "slurm" in the project's output folder.
    log_folder: Path | None = None
    # Shell lines run before the task, e.g. "module load cuda" or "source activate deephys".
    setup: tuple[str, ...] = ()


class RunnerConfig(_Strict):
    gpus: tuple[int, ...] | Literal["auto"] = "auto"
    cpu_workers: int = Field(default=2, ge=1)
    # Interpreter of the sorting environment; None: this interpreter, which then needs
    # kilosort and bombcell installed.
    sorting_python: Path | None = None
    # "subprocess": each stage runs in its own process (isolates GPU memory and crashes);
    # "inline": in this process, for debugging and tests.
    # "slurm": one job array per stage on a cluster (see ``slurm``; experimental, untested on a
    # real cluster).
    mode: Literal["subprocess", "inline", "slurm"] = "subprocess"
    slurm: SlurmConfig = SlurmConfig()


class RunConfig(_Strict):
    seed: int = Field(default=0, ge=0)
    preset: str = "default"
    roots: dict[str, dict[str, str]] = Field(default_factory=dict)
    acquisition: AcquisitionConfig = AcquisitionConfig()
    sorting: SortingConfig = SortingConfig()
    curation: CurationConfig = CurationConfig()
    analyze: AnalyzeConfig = AnalyzeConfig()
    existing: ExistingConfig = ExistingConfig()
    features: FeaturesConfig = FeaturesConfig()
    scans: ScanConfig = ScanConfig()
    tracking: TrackingConfig = TrackingConfig()
    runner: RunnerConfig = RunnerConfig()


# Presets are partial configurations applied before the user's file.
PRESETS: dict[str, dict[str, Any]] = {
    "default": {},
    # Strict unit selection: Bombcell GOOD (no MUA) and Kilosort good.
    "strict_curation": {"curation": {"accepted_types": [1], "require_ks_good": True}},
    # Bombcell thresholds of the 2026 cell-type paper (Table S1) for MEA cultures; now the
    # default, kept so that existing configurations still resolve.
    "mea_bombcell": {"curation": {"bombcell_params": "mea"}},
    # Bombcell's own default thresholds (the previous default).
    "bombcell_defaults": {"curation": {"bombcell_params": None}},
}


def _merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict) and k not in ("overrides", "roots",
                                                                              "params"):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def resolve_config(user: dict[str, Any] | None = None, preset: str | None = None) -> RunConfig:
    """Preset (from the argument, else from ``user["preset"]``, else default) + user values."""
    user = dict(user or {})
    name = preset or user.get("preset", "default")
    if name not in PRESETS:
        raise ValueError(f"Unknown preset {name!r}; available: {sorted(PRESETS)}")
    merged = _merge(PRESETS[name], user)
    merged["preset"] = name
    return RunConfig.model_validate(merged)


def load_config(path: str | Path | None = None, preset: str | None = None) -> RunConfig:
    user: dict[str, Any] = {}
    if path is not None:
        with open(path, encoding="utf-8") as f:
            user = yaml.safe_load(f) or {}
        if not isinstance(user, dict):
            raise ValueError(f"{path}: top level must be a mapping")
    return resolve_config(user, preset)


def dump_config(config: RunConfig) -> dict[str, Any]:
    """JSON-compatible resolved configuration, for manifests and outputs."""
    return config.model_dump(mode="json")
