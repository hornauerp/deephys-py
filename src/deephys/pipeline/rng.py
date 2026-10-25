"""Random number generators seeded from stable keys.

Each stochastic stage gets its own generator, derived from the run's base seed and stable
keys such as the well ID and stage name. Adding or removing a well therefore leaves the
other wells' random streams unchanged, which spawning in iteration order would not.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .hashing import stable_hash


def _key_to_int(key: Any) -> int:
    if isinstance(key, (int, np.integer)) and not isinstance(key, bool) and key >= 0:
        return int(key)
    return int(stable_hash(key, length=16), 16)


def seed_sequence(base_seed: int, *keys: Any) -> np.random.SeedSequence:
    """SeedSequence for ``base_seed`` and a path of stable keys (strings, ints, tuples)."""
    if base_seed < 0:
        raise ValueError("base_seed must be non-negative")
    return np.random.SeedSequence(base_seed, spawn_key=tuple(_key_to_int(k) for k in keys))


def make_rng(base_seed: int, *keys: Any) -> np.random.Generator:
    """Independent ``np.random.Generator`` for ``base_seed`` and ``keys``."""
    return np.random.Generator(np.random.PCG64(seed_sequence(base_seed, *keys)))


def int_seed(base_seed: int, *keys: Any) -> int:
    """32-bit integer seed, for libraries that take an int (sklearn, leidenalg, umap)."""
    return int(seed_sequence(base_seed, *keys).generate_state(1, dtype=np.uint32)[0])
