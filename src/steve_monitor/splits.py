"""World-seed generation and train/val/test assignment.

Seeds are assigned to splits before any gameplay exists, and a world's two task
trials always share its split (proposal section 4.3). The result is written to
configs/splits.json and committed, so the split never depends on collection order.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def make_world_splits(n_seeds: int, fractions: dict[str, float], rng_seed: int) -> dict[str, list[int]]:
    """Draw distinct 31-bit world seeds and partition them by the given fractions."""
    if not np.isclose(sum(fractions.values()), 1.0):
        raise ValueError(f"split fractions must sum to 1, got {fractions}")
    rng = np.random.default_rng(rng_seed)
    seeds = rng.choice(2**31 - 1, size=n_seeds, replace=False) + 1  # positive, distinct

    names = list(fractions)
    sizes = [int(round(fractions[name] * n_seeds)) for name in names]
    sizes[-1] = n_seeds - sum(sizes[:-1])  # absorb rounding so every seed is used once
    bounds = np.cumsum([0, *sizes])
    return {name: sorted(int(s) for s in seeds[bounds[i]:bounds[i + 1]]) for i, name in enumerate(names)}


def make_pilot_seeds(n_seeds: int, rng_seed: int, exclude: set[int]) -> list[int]:
    """Pilot world seeds, disjoint from the study worlds so pilot decisions never see val/test worlds."""
    rng = np.random.default_rng(rng_seed)
    pilot: set[int] = set()
    while len(pilot) < n_seeds:
        seed = int(rng.integers(1, 2**31))
        if seed not in exclude:
            pilot.add(seed)
    return sorted(pilot)


def write_splits(splits: dict[str, list[int]], path: Path) -> None:
    path.write_text(json.dumps(splits, indent=1) + "\n", encoding="utf-8")


def load_splits(path: Path) -> dict[str, list[int]]:
    return json.loads(path.read_text(encoding="utf-8"))
