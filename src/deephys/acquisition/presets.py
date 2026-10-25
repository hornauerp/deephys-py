"""Kilosort 4 parameter presets for planar HD-MEA recordings.

Time-based parameters are stored in milliseconds and converted to samples with the
recording's sampling rate, so a preset stays valid when the acquisition rate changes.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any


def _default_export() -> dict[str, Any]:
    # Export of the recording to a binary file for Kilosort (SpikeInterface sorter options).
    return dict(
        use_binary_file=True,
        delete_recording_dat=True,
        n_jobs=8,
        pool_engine="thread",
        chunk_duration="1s",
    )


@dataclass(frozen=True)
class KilosortPreset:
    """Kilosort 4 settings; ``None`` leaves a parameter at the Kilosort default.

    Attributes
    ----------
    nblocks, do_correction
        Drift correction (off for cultures on a chip).
    dmin, dminx
        Template centre spacing in µm (the electrode pitch).
    x_centers
        Number of template centre columns.
    block_channels
        Channels used for local whitening and detection (``whitening_range`` and
        ``nearest_chans``).
    nt_ms, nt0min_ms
        Template length and trough position in ms.
    th_universal, th_learned
        Detection thresholds.
    batch_ms
        Batch duration in ms.
    export
        SpikeInterface options for exporting the recording to a binary file.
    """

    name: str
    nblocks: int | None = None
    do_correction: bool | None = None
    dmin: float | None = None
    dminx: float | None = None
    x_centers: int | None = None
    block_channels: int | None = None
    nt_ms: float | None = None
    nt0min_ms: float | None = None
    th_universal: float | None = None
    th_learned: float | None = None
    batch_ms: float | None = None
    export: dict[str, Any] = field(default_factory=_default_export)

    def to_kilosort_params(self, fs: float, **overrides: Any) -> dict[str, Any]:
        """Sorter parameters for a recording with sampling rate ``fs`` (Hz).

        Sample counts are rounded to integers; the template length ``nt`` is rounded up to
        an odd number, which Kilosort requires. ``overrides`` replace entries of the result.
        """

        def samples(ms: float) -> int:
            return int(round(ms * fs / 1000.0))

        params: dict[str, Any] = {}
        for key in ("nblocks", "do_correction", "dmin", "dminx", "x_centers"):
            if getattr(self, key) is not None:
                params[key] = getattr(self, key)
        if self.block_channels is not None:
            params["whitening_range"] = self.block_channels
            params["nearest_chans"] = self.block_channels
        if self.nt_ms is not None:
            params["nt"] = samples(self.nt_ms) | 1
        if self.nt0min_ms is not None:
            params["nt0min"] = samples(self.nt0min_ms)
        if self.th_universal is not None:
            params["Th_universal"] = self.th_universal
        if self.th_learned is not None:
            params["Th_learned"] = self.th_learned
        if self.batch_ms is not None:
            params["batch_size"] = samples(self.batch_ms)
        params.update(self.export)
        params.update(overrides)
        return params


HDMEA = KilosortPreset(
    name="hdmea",
    nblocks=0,
    do_correction=False,
    dmin=17.5,
    dminx=17.5,
    x_centers=16,
    block_channels=16,
    nt_ms=2.1,
    nt0min_ms=0.7,
    th_universal=7,
    th_learned=6,
    batch_ms=2000,
)

PRESETS: dict[str, KilosortPreset] = {
    "hdmea": HDMEA,
    "hdmea_th9_8": replace(HDMEA, name="hdmea_th9_8", th_universal=9, th_learned=8),
    "hdmea_th6_5": replace(HDMEA, name="hdmea_th6_5", th_universal=6, th_learned=5),
    "neuropixels_defaults": KilosortPreset(name="neuropixels_defaults"),
}
DEFAULT_PRESET = "hdmea"


def get_preset(name: str = DEFAULT_PRESET) -> KilosortPreset:
    """Preset by name; raises ``KeyError`` listing the available names."""
    try:
        return PRESETS[name]
    except KeyError:
        raise KeyError(f"Unknown preset {name!r}; available: {sorted(PRESETS)}") from None
