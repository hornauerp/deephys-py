"""Axon scans of network wells: sorting and unit footprints with axon_tracking.

Needs the ``axon`` extra (``axon_tracking``). The scan of a well is sorted on its fixed
electrodes (recorded in every configuration) and its units get footprints on all electrodes
of the scan, saved in axon_tracking's ``ScanUnits`` format. The network recording's units
(from ``analyze``) can serve as extra regressors of the footprint deconvolution, which removes
the signal of co-active neurons that the scan did not sort.
"""

from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path
from typing import Any

import numpy as np

log = logging.getLogger(__name__)


def axon_tracking_module():
    """``axon_tracking.scan``, or an ImportError that says how to install it."""
    try:
        import axon_tracking.scan as scan
    except ImportError as err:
        raise ImportError("Axon scans need axon_tracking: install deephys with the 'axon' extra "
                          "(pip install 'deephys[axon]')") from err
    return scan


def axon_tracking_identity() -> dict[str, Any] | None:
    """Version and output contract of the installed axon_tracking (for stage keys)."""
    try:
        scan = axon_tracking_module()
    except ImportError:
        return None
    from importlib.metadata import PackageNotFoundError, version

    try:
        v = version("axon_tracking")
    except PackageNotFoundError:
        v = None
    return {"version": v, "contract": scan.CONTRACT_VERSION}


def _rel(path: Path, base: Path) -> str:
    return Path(path).resolve().relative_to(Path(base).resolve()).as_posix()


def run_scan_sort(scan_input: dict[str, Any], folder: str | Path, well_folder: str | Path,
                  sorter_overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Sort the axon scan of a well (``scan_input``: ``path``, ``stream_id``) into ``folder``.

    Any previous content of ``folder`` is replaced. Paths in the result are relative to
    ``well_folder``.
    """
    scan = axon_tracking_module()
    from .recording import install_maxwell_plugin

    install_maxwell_plugin()  # axon scans are stored compressed
    folder = Path(folder)
    if folder.exists():
        shutil.rmtree(folder)
    sorter_output = scan.sort_scan(scan_input["path"], scan_input["stream_id"], folder,
                                   sorter_params=dict(sorter_overrides or {}), overwrite=True)
    with open(folder / scan.SORT_INFO_FILE, encoding="utf-8") as f:
        info = json.load(f)
    labels = sorter_output / "cluster_KSLabel.tsv"
    n_units = n_good = 0
    if labels.exists():
        import pandas as pd

        lab = pd.read_csv(labels, sep="\t")
        n_units, n_good = len(lab), int((lab["KSLabel"] == "good").sum())
    return {"sorting_folder": _rel(folder, well_folder), "sorter_output": _rel(sorter_output, well_folder),
            "n_units": n_units, "n_good": n_good, "n_fixed_electrodes": len(info["fixed_electrodes"]),
            "n_configurations": len(info["rec_names"]), "block_channels": info["block_channels"],
            "duration_s": info["duration_s"]}


def network_templates(templates, electrodes: np.ndarray, sampling_frequency: float,
                      max_trough_offset: int = 3):
    """Network units (``analyze`` templates in uV) as axon_tracking ``NetworkTemplates``.

    ``electrodes`` are the electrode IDs of the network recording's channels, in channel order
    (channel IDs are 0..n-1 after electrode selection). The common alignment is the median
    trough sample; units whose trough lies more than ``max_trough_offset`` samples from it are
    left out, as axon_tracking does for its own network templates.
    """
    from axon_tracking.network_units import NetworkTemplates

    T = np.asarray(templates.templates_uv, np.float32)
    channels = np.array([int(c) for c in templates.channel_ids])
    if channels.max(initial=-1) >= len(electrodes):
        raise ValueError("template channels do not match the recording's electrodes")
    peak = np.asarray(templates.peak_channel, int)
    troughs = np.argmin(T[np.arange(len(T)), :, peak], axis=1)
    nbefore = int(np.median(troughs)) if len(T) else 0
    aligned = np.abs(troughs - nbefore) <= max_trough_offset
    return NetworkTemplates(templates=T[aligned], electrodes=np.asarray(electrodes)[channels],
                            unit_ids=np.asarray(templates.unit_ids)[aligned],
                            fs=float(sampling_frequency), nbefore=nbefore)


def run_scan_units(sorter_output: str | Path, folder: str | Path, well_folder: str | Path, scans,
                   network=None) -> dict[str, Any]:
    """Unit QC and footprints of a sorted axon scan (``scans``: the ``ScanConfig``)."""
    scan = axon_tracking_module()
    from .recording import install_maxwell_plugin

    install_maxwell_plugin()
    folder = Path(folder)
    if folder.exists():
        shutil.rmtree(folder)
    units = scan.extract_scan_units(sorter_output, folder, qc_params=dict(scans.qc),
                                    te_params=dict(scans.templates), network=network,
                                    network_exclusion_um=scans.network_exclusion_um,
                                    sparse_z=scans.sparse_z, ring_um=scans.ring_um,
                                    keep_grids=scans.keep_grids,
                                    sparse_null_share=scans.sparse_null_share)
    return {"scan_units_folder": _rel(folder, well_folder), "n_units": int(units.n_units),
            "n_network_units": None if network is None else int(len(network.unit_ids)),
            "network_regressors": units.meta.get("network_units"),
            "contract_version": scan.CONTRACT_VERSION}


def load_scan_units(well_folder: str | Path, outputs: dict[str, Any]):
    """The ``ScanUnits`` written by the ``scan_units`` stage."""
    scan = axon_tracking_module()
    return scan.ScanUnits.load(Path(well_folder) / outputs["scan_units_folder"])
