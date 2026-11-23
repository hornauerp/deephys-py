"""Merging of the accepted units: oversplit units are merged and duplicates removed.

Kilosort splits some neurons into several units, and some units are copies of others with
shifted spikes. Both inflate unit counts, and the copies make two units look alike that should
be different neurons. After Bombcell, the accepted units are therefore

0. cleared of double detections: a unit's spikes within ``duplicate_censor_ms`` of its previous
   spike are dropped (SpikeInterface ``remove_duplicated_spikes``),
1. merged by SpikeInterface's ``compute_merge_unit_groups`` (preset ``similarity_correlograms``:
   similar templates and a correlogram consistent with one neuron); spikes of a merged unit
   within ``censor_ms`` of each other are dropped, so that the shared spikes of a duplicate pair
   are not counted twice, then
2. reduced by ``remove_redundant_units``: of two units that share at least
   ``duplicate_threshold`` (0.6) of their spikes, the one with the larger template shift is
   removed; 0.8 removes more conservatively (e.g. when only few units are present to begin with).
   Pairs are only compared when their shared spikes reach ``agreement_threshold`` of the pair's
   spikes; SpikeInterface's default (0.2) misses a small unit copied inside a large one.

A merged unit keeps the id of its member with the most spikes, so ids never collide with other
units of the sorting. The result is a description (settings, groups and removed units) that
:func:`apply_merges` applies to the saved sorting wherever spikes are read.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

log = logging.getLogger(__name__)


def remove_double_detections(sorting, censor_ms: float | None):
    """``sorting`` without spikes that follow the same unit's previous spike within ``censor_ms``."""
    if not censor_ms:
        return sorting
    from spikeinterface.curation import remove_duplicated_spikes

    return remove_duplicated_spikes(sorting, censored_period_ms=float(censor_ms), method="keep_first")


def find_merges(sorting, recording, unit_ids, preset: str = "similarity_correlograms",
                remove_redundant: bool = True, duplicate_threshold: float = 0.6,
                agreement_threshold: float = 0.05, censor_ms: float | None = 0.4,
                duplicate_censor_ms: float | None = 0.3, max_spikes_per_unit: int = 500, seed: int = 0,
                n_jobs: int = 1) -> dict[str, Any]:
    """Merge groups and redundant units among ``unit_ids``.

    ``recording``: the filtered recording the templates are computed on (in uV units after gain).
    Returns ``{"groups": [[kept, merged, ...], ...], "removed": [...], "censor_ms": ...,
    "duplicate_censor_ms": ...}``, ids as ints; the first id of each group is the one that is kept.
    """
    import spikeinterface.core as sc
    import spikeinterface.curation as scur

    unit_ids = [int(u) for u in unit_ids]
    out: dict[str, Any] = {"groups": [], "removed": [], "censor_ms": censor_ms,
                           "duplicate_censor_ms": duplicate_censor_ms}
    if len(unit_ids) < 2:
        return out
    job = dict(n_jobs=n_jobs, progress_bar=False)
    selected = remove_double_detections(sorting.select_units(unit_ids), duplicate_censor_ms)
    analyzer = sc.create_sorting_analyzer(selected, recording, sparse=True, format="memory",
                                          return_in_uV=True, **job)
    analyzer.compute("random_spikes", max_spikes_per_unit=max_spikes_per_unit, seed=seed)
    analyzer.compute(["templates", "unit_locations", "template_similarity", "correlograms"], **job)
    counts = selected.count_num_spikes_per_unit()
    raw = scur.compute_merge_unit_groups(analyzer, preset=preset, **job)
    groups = [sorted((int(u) for u in g), key=lambda u: (-counts[u], u)) for g in raw]
    groups = sorted(groups, key=lambda g: g[0])
    merged = analyzer
    if groups:
        merged = analyzer.merge_units(merge_unit_groups=groups, new_unit_ids=[g[0] for g in groups],
                                      censor_ms=censor_ms, merging_mode="hard", **job)
    removed: list[int] = []
    if remove_redundant and merged.get_num_units() > 1:
        final = scur.remove_redundant_units(merged, duplicate_threshold=duplicate_threshold,
                                            agreement_threshold=agreement_threshold,
                                            remove_strategy="minimum_shift")
        kept = {int(u) for u in getattr(final, "sorting", final).unit_ids}
        removed = sorted(int(u) for u in merged.unit_ids if int(u) not in kept)
    log.info("merge: %d groups (%d units into %d), %d redundant units removed", len(groups),
             sum(len(g) for g in groups), len(groups), len(removed))
    out.update(groups=groups, removed=removed)
    return out


def apply_merges(sorting, merges: dict[str, Any] | None):
    """``sorting`` with the double-detection removal and merges of :func:`find_merges` applied
    (unchanged without them)."""
    if not merges:
        return sorting
    sorting = remove_double_detections(sorting, merges.get("duplicate_censor_ms"))
    if not (merges.get("groups") or merges.get("removed")):
        return sorting
    from spikeinterface.core.sorting_tools import apply_merges_to_sorting

    groups = [[int(u) for u in g] for g in merges.get("groups", [])]
    out = sorting
    if groups:
        out = apply_merges_to_sorting(sorting, groups, new_unit_ids=[g[0] for g in groups],
                                      censor_ms=merges.get("censor_ms"))
    present = set(np.asarray(out.unit_ids).tolist())
    removed = [u for u in (int(x) for x in merges.get("removed", [])) if u in present]
    return out.remove_units(removed) if removed else out


def merge_columns(unit_ids, merges: dict[str, Any] | None) -> tuple[list[Any], list[bool]]:
    """Per unit id: the id it was merged into (None if not merged away) and whether it was removed
    as redundant."""
    into: dict[int, int] = {}
    for g in (merges or {}).get("groups", []):
        for u in g[1:]:
            into[int(u)] = int(g[0])
    removed = {int(u) for u in (merges or {}).get("removed", [])}
    ids = [int(u) for u in unit_ids]
    return [into.get(u) for u in ids], [u in removed for u in ids]


def load_curated_sorting(well_folder, outputs):
    """The saved sorting with the curate stage's merges applied. ``outputs``: the stage outputs
    by stage name (at least ``sort``; ``curate`` if it merged units)."""
    from .sort import load_sorting

    sorting = load_sorting(well_folder, outputs["sort"])
    return apply_merges(sorting, (outputs.get("curate") or {}).get("merges"))
