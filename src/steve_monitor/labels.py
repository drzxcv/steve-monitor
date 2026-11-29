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

# Items that count toward each task. Logs: all six overworld species, since a birch forest
# yields birch_log (PLAN.md, "What we changed"). Dirt: the item itself; grass blocks drop it.
TARGET_ITEMS = {
    "logs": frozenset({"oak_log", "spruce_log", "birch_log", "jungle_log", "acacia_log", "dark_oak_log"}),
    "dirt": frozenset({"dirt"}),
}


def count_target_items(inventory: Inventory, task: str) -> int:
    """Total quantity of the items that count toward `task` ("logs" or "dirt")."""
    if task not in TARGET_ITEMS:
        raise ValueError(f"unknown task {task!r}; expected one of {sorted(TARGET_ITEMS)}")
    items = TARGET_ITEMS[task]
    return sum(int(slot.get("quantity", 0)) for slot in inventory.values() if slot.get("type") in items)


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
