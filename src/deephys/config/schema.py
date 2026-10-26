"""Validated run configuration.

One YAML file covers sorting, curation and analysis. Unknown keys and invalid values raise
errors instead of being ignored, and the resolved configuration is saved with every output.
Feature, ML and cell-type sections are added with their phases.
"""

from __future__ import annotations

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


class CurationConfig(_Strict):
    bombcell_params: Path | None = None  # None: defaults from the published Table S1
    accepted_types: tuple[int, ...] = (1, 2)  # 0 noise, 1 good, 2 MUA, 3/4 non-somatic
    require_ks_good: bool = False
    # Bombcell reads raw waveforms from an int16 binary only. "binary": keep the sorter's
    # binary until curation, then delete it (unless sorting.keep_binary); "recording": write
    # a temporary copy of the recording; "none": skip raw-waveform metrics.
    raw_metrics: Literal["binary", "recording", "none"] = "binary"

    @model_validator(mode="after")
    def _check_types(self) -> CurationConfig:
        bad = [t for t in self.accepted_types if t not in (0, 1, 2, 3, 4)]
        if bad or not self.accepted_types:
            raise ValueError(f"accepted_types must be a non-empty subset of 0-4, got {bad}")
        return self


class AnalyzeConfig(_Strict):
    waveform_source: Literal["kilosort", "analyzer"] = "kilosort"
    highpass_hz: float = Field(default=150.0, gt=0)
    max_spikes_per_unit: int = Field(default=500, gt=0)
    sparsity_radius_um: float = Field(default=100.0, gt=0)
    auto_merge: bool = False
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


class AcquisitionConfig(_Strict):
    bit_depth: int = Field(default=10, ge=8, le=16)
    session_level: Literal["date_folder", "parent"] = "date_folder"
    remove_saturated: bool = True


class RunnerConfig(_Strict):
    gpus: tuple[int, ...] | Literal["auto"] = "auto"
    cpu_workers: int = Field(default=2, ge=1)
    # Interpreter of the sorting environment; None: this interpreter, which then needs
    # kilosort and bombcell installed.
    sorting_python: Path | None = None
    # "subprocess": each stage runs in its own process (isolates GPU memory and crashes);
    # "inline": in this process, for debugging and tests.
    mode: Literal["subprocess", "inline"] = "subprocess"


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
    runner: RunnerConfig = RunnerConfig()


# Presets are partial configurations applied before the user's file.
PRESETS: dict[str, dict[str, Any]] = {
    "default": {},
    # Unit selection as in the 2026 cell-type paper: good in both Kilosort and Bombcell.
    "published_2026": {"curation": {"accepted_types": [1], "require_ks_good": True}},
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
