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
    """Per-step labels: 1 from the first step where the count reaches the target onward (D6).

    Completion is an event: placing collected items afterwards doesn't undo it, and the
    stopping replay measures from that same first step.
    """
    return np.maximum.accumulate(np.asarray(counts) >= target).astype(np.uint8)


def first_completion_step(labels: np.ndarray) -> int | None:
    """Index of the first positive step, or None if the target is never reached."""
    hits = np.flatnonzero(labels)
    return int(hits[0]) if hits.size else None


def drop_back_count(counts: np.ndarray, target: int) -> int:
    """Times the count falls from >= target back below it, e.g. when the agent places dirt it
    collected. Labels latch, so these drops leave them unchanged; they are reported as a data property."""
    reached = (np.asarray(counts) >= target).astype(np.int8)
    return int(np.sum(np.diff(reached) == -1))
