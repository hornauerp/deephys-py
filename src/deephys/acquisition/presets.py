"""Kilosort 4 parameter presets for planar HD-MEA recordings.

Time-based parameters are stored in milliseconds and converted to samples with the
recording's sampling rate, so a preset stays valid when the acquisition rate changes.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np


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
    adapt_to_pitch
        Use the recording's electrode pitch for ``dmin`` / ``dminx`` when it is clearly coarser
        than the preset's (sparse electrode selections). Kilosort places a template centre
        every half spacing within reach of an electrode and compares every pair of centres, so
        a dense spacing on a sparse layout multiplies the work without adding information.
    x_centers
        Number of template centre columns.
    block_channels
        Channels used for local whitening and detection (``whitening_range`` and
        ``nearest_chans``).
    nt_ms, nt0min_ms
        Template length and trough position in ms. ``hdmea``: 1 ms before and 2 ms after the
        trough, the window of the analyzer templates, so that the curation's waveform metrics
        see the whole spike (Kilosort's own 2 ms with the trough at 0.67 ms cut the
        repolarisation and the baseline).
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
    adapt_to_pitch: bool = False
    x_centers: int | None = None
    block_channels: int | None = None
    nt_ms: float | None = None
    nt0min_ms: float | None = None
    th_universal: float | None = None
    th_learned: float | None = None
    batch_ms: float | None = None
    export: dict[str, Any] = field(default_factory=_default_export)

    def to_kilosort_params(self, fs: float, pitch_um: float | None = None,
                           **overrides: Any) -> dict[str, Any]:
        """Sorter parameters for a recording with sampling rate ``fs`` (Hz).

        Sample counts are rounded to integers; the template length ``nt`` is rounded up to
        an odd number, which Kilosort requires. ``pitch_um``: the recording's electrode pitch
        (see ``adapt_to_pitch``). ``overrides`` replace entries of the result.
        """

        def samples(ms: float) -> int:
            return int(round(ms * fs / 1000.0))

        params: dict[str, Any] = {}
        for key in ("nblocks", "do_correction", "dmin", "dminx", "x_centers"):
            if getattr(self, key) is not None:
                params[key] = getattr(self, key)
        if (self.adapt_to_pitch and pitch_um is not None and np.isfinite(pitch_um)
                and self.dmin is not None and pitch_um > 1.5 * self.dmin):
            params["dmin"] = params["dminx"] = float(pitch_um)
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
    adapt_to_pitch=True,
    x_centers=16,
    block_channels=16,
    nt_ms=3.1,
    nt0min_ms=1.0,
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


def electrode_pitch(locations) -> float:
    """Median distance (µm) from each electrode to its nearest neighbour; NaN for < 2."""
    xy = np.asarray(locations, dtype=float).reshape(-1, 2)
    if len(xy) < 2:
        return float("nan")
    from scipy.spatial import cKDTree

    d, _ = cKDTree(xy).query(xy, k=2)
    return float(np.median(d[:, 1]))


def get_preset(name: str = DEFAULT_PRESET) -> KilosortPreset:
    """Preset by name; raises ``KeyError`` listing the available names."""
    try:
        return PRESETS[name]
    except KeyError:
        raise KeyError(f"Unknown preset {name!r}; available: {sorted(PRESETS)}") from None
