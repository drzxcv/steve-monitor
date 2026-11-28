"""Completion labels from MineStudio inventory snapshots.

Inventory counts only define the 0/1 labels; they are never a monitor input
(proposal section 2). MineStudio reports info["inventory"] as
{slot: {"type": item_name, "quantity": n}} for slots 0..35, with type "none"
for empty slots.
"""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np

Inventory = Mapping[int, Mapping[str, object]]


def count_target_items(inventory: Inventory, task: str) -> int:
    """Total quantity of the items that count toward `task` ("logs" or "dirt")."""
    # TODO(human): decide which item types count for each task, then sum their quantities.
    raise NotImplementedError


def completion_labels(counts: np.ndarray, target: int) -> np.ndarray:
    """Per-step labels: 1 where the current count meets the target, else 0."""
    return (np.asarray(counts) >= target).astype(np.uint8)


def first_completion_step(labels: np.ndarray) -> int | None:
    """Index of the first positive step, or None if the target is never reached."""
    hits = np.flatnonzero(labels)
    return int(hits[0]) if hits.size else None


def label_flip_count(labels: np.ndarray) -> int:
    """Times the label falls from 1 back to 0, e.g. when the agent places dirt it collected."""
    return int(np.sum(np.diff(np.asarray(labels, dtype=np.int8)) == -1))
