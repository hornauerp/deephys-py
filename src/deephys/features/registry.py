"""Feature registry: one decorated pure function per feature family.

A family declares its level (unit and/or network outputs), a frozen pydantic params model, a
version (bumped when its numbers change) and the families it reads from. ``compute_families``
runs the requested families in dependency order on one :class:`FeatureContext` (one split
piece of a sorting) and returns their results.

This replaces MATLAB DeePhys's column-name conventions (prefixes, ``isUnitStepColumn``)
and its single global feature version.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict


class FamilyParams(BaseModel):
    """Base class of family parameters: frozen, unknown keys rejected."""

    model_config = ConfigDict(extra="forbid", frozen=True)


@dataclass
class ArrayFeature:
    """A vector feature per unit, e.g. an ACG: ``values[unit, k]`` at coordinates ``coords[k]``."""

    values: np.ndarray
    coords: np.ndarray
    unit: str = ""  # unit of the coordinates, e.g. "s"


@dataclass
class FamilyResult:
    """Output of one family on one piece.

    ``unit``: one row per unit (index ``unit_id``) with scalar columns. ``network``: scalar
    features of the whole piece. ``arrays``: vector features per unit (rows in ``unit_ids``
    order). ``mask``: for filtering families (QC), the units that pass. ``extra``: anything
    later families need (e.g. detected bursts), not written as features.
    """

    unit: pd.DataFrame | None = None
    network: dict[str, float] = field(default_factory=dict)
    arrays: dict[str, ArrayFeature] = field(default_factory=dict)
    mask: pd.Series | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class FeatureContext:
    """Everything a family may read for one piece of a sorting.

    Spike times are in seconds from the piece start (``parent_spike_times``: from the start
    of the whole sorting). Template arrays are ``[unit, sample, channel]`` with rows in
    ``unit_ids`` order: ``templates_raw`` as the sorter stored them (Kilosort: whitened, as
    MATLAB DeePhys reads them), ``templates_uv`` unwhitened in uV.
    """

    unit_ids: np.ndarray
    spike_times: dict[int, np.ndarray]
    duration: float
    sampling_frequency: float
    parent_spike_times: dict[int, np.ndarray] | None = None
    parent_duration: float | None = None
    templates_raw: np.ndarray | None = None
    templates_uv: np.ndarray | None = None
    amplitude_uv: np.ndarray | None = None
    channel_locations: np.ndarray | None = None  # [channel, 2] in um
    channel_ids: np.ndarray | None = None
    seed: int = 0
    results: dict[str, FamilyResult] = field(default_factory=dict)

    def subset(self, keep: Iterable[int]) -> FeatureContext:
        """Context restricted to ``keep`` (unit IDs), in the current order."""
        keep = set(int(k) for k in keep)
        rows = np.array([i for i, u in enumerate(self.unit_ids) if int(u) in keep], dtype=int)

        def pick(a):
            return None if a is None else np.asarray(a)[rows]

        return FeatureContext(
            unit_ids=np.asarray(self.unit_ids)[rows],
            spike_times={u: t for u, t in self.spike_times.items() if u in keep},
            duration=self.duration, sampling_frequency=self.sampling_frequency,
            parent_spike_times=None if self.parent_spike_times is None else
            {u: t for u, t in self.parent_spike_times.items() if u in keep},
            parent_duration=self.parent_duration, templates_raw=pick(self.templates_raw),
            templates_uv=pick(self.templates_uv), amplitude_uv=pick(self.amplitude_uv),
            channel_locations=self.channel_locations, channel_ids=self.channel_ids,
            seed=self.seed, results=dict(self.results))

    def sorted_spikes(self, parent: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """All spikes as (times, unit index into ``unit_ids``), sorted by time."""
        trains = self.parent_spike_times if parent else self.spike_times
        if trains is None:
            raise ValueError("No parent spike trains in this context")
        times, units = [], []
        for i, u in enumerate(self.unit_ids):
            t = np.asarray(trains.get(int(u), np.empty(0)), dtype=float)
            times.append(t)
            units.append(np.full(t.size, i))
        t = np.concatenate(times) if times else np.empty(0)
        u = np.concatenate(units) if units else np.empty(0, dtype=int)
        o = np.argsort(t, kind="stable")
        return t[o], u[o]


FamilyFn = Callable[[FeatureContext, Any], FamilyResult]


@dataclass(frozen=True)
class FeatureFamily:
    name: str
    version: str
    params: type[FamilyParams]
    fn: FamilyFn
    level: tuple[str, ...]  # subset of ("unit", "network")
    depends_on: tuple[str, ...] = ()
    filters_units: bool = False  # QC-like: later families see only units in its mask
    description: str = ""


REGISTRY: dict[str, FeatureFamily] = {}


def register(name: str, version: str, params: type[FamilyParams], level: Iterable[str],
             depends_on: Iterable[str] = (), filters_units: bool = False) -> Callable[[FamilyFn], FamilyFn]:
    """Decorator registering a family function under ``name``."""
    level = tuple(level)
    if not set(level) <= {"unit", "network"} or not level:
        raise ValueError(f"level must be a non-empty subset of unit/network, got {level}")

    def deco(fn: FamilyFn) -> FamilyFn:
        if name in REGISTRY and REGISTRY[name].fn is not fn:
            raise ValueError(f"Feature family {name!r} registered twice")
        REGISTRY[name] = FeatureFamily(name, version, params, fn, level, tuple(depends_on),
                                       filters_units, (fn.__doc__ or "").strip().split("\n")[0])
        return fn

    return deco


def load_builtin_families() -> None:
    """Import the modules that register the built-in families."""
    import importlib
    import pkgutil

    from .. import features

    for mod in pkgutil.iter_modules(features.__path__):
        if mod.name not in ("registry", "compute"):
            importlib.import_module(f"{features.__name__}.{mod.name}")


def resolve_order(names: Iterable[str]) -> list[FeatureFamily]:
    """Requested families plus their dependencies, dependencies first."""
    load_builtin_families()
    order: list[FeatureFamily] = []
    state: dict[str, int] = {}

    def visit(n: str) -> None:
        if state.get(n) == 2:
            return
        if state.get(n) == 1:
            raise ValueError(f"Cycle in feature dependencies at {n!r}")
        if n not in REGISTRY:
            raise KeyError(f"Unknown feature family {n!r}; known: {sorted(REGISTRY)}")
        state[n] = 1
        for d in REGISTRY[n].depends_on:
            visit(d)
        state[n] = 2
        order.append(REGISTRY[n])

    for n in names:
        visit(n)
    # Unit filters (QC) run before everything that does not depend on them, so that the
    # remaining families see the same units.
    filters = [f for f in order if f.filters_units]
    return filters + [f for f in order if not f.filters_units]


def family_params(name: str, values: Mapping[str, Any] | None = None) -> FamilyParams:
    load_builtin_families()
    return REGISTRY[name].params.model_validate(dict(values or {}))


def compute_families(ctx: FeatureContext, names: Iterable[str],
                     params: Mapping[str, Mapping[str, Any]] | None = None) -> dict[str, FamilyResult]:
    """Run families on ``ctx``. Filtering families restrict the units of all later ones."""
    params = params or {}
    unknown = set(params) - set(n.name for n in resolve_order(list(names) + list(params)))
    if unknown:
        raise KeyError(f"Parameters for families that do not run: {sorted(unknown)}")
    current = ctx
    for fam in resolve_order(names):
        p = fam.params.model_validate(dict(params.get(fam.name, {})))
        if len(current.unit_ids) == 0 and not fam.filters_units:
            # e.g. QC rejected every unit: nothing to compute, features stay missing (NaN)
            empty = pd.DataFrame(index=pd.Index([], name="unit_id", dtype=np.int64))
            current.results[fam.name] = FamilyResult(
                unit=empty if "unit" in fam.level else None, extra={"skipped": "no units"})
            continue
        result = fam.fn(current, p)
        if not isinstance(result, FamilyResult):
            raise TypeError(f"Family {fam.name!r} returned {type(result).__name__}")
        current.results[fam.name] = result
        if fam.filters_units:
            if result.mask is None:
                raise ValueError(f"Filtering family {fam.name!r} returned no mask")
            keep = result.mask[result.mask.astype(bool)].index
            results = current.results
            current = current.subset(keep)
            current.results = results
    return current.results


def versions(names: Iterable[str]) -> dict[str, str]:
    return {f.name: f.version for f in resolve_order(names)}
