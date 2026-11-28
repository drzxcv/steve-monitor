import numpy as np

from steve_monitor.labels import completion_labels, count_target_items, drop_back_count, first_completion_step


def inventory(*stacks):
    """A MineStudio-style 36-slot inventory holding the given (item, quantity) stacks."""
    slots = {i: {"type": "none", "quantity": 0} for i in range(36)}
    for i, (item, quantity) in enumerate(stacks):
        slots[i] = {"type": item, "quantity": quantity}
    return slots


def test_empty_inventory_counts_zero():
    assert count_target_items(inventory(), "logs") == 0
    assert count_target_items(inventory(), "dirt") == 0


def test_log_species_add_up():
    inv = inventory(("oak_log", 2), ("birch_log", 1), ("spruce_log", 1))
    assert count_target_items(inv, "logs") == 4


def test_unrelated_items_are_ignored():
    inv = inventory(("oak_sapling", 3), ("stick", 2), ("dirt", 5), ("apple", 1))
    assert count_target_items(inv, "logs") == 0
    assert count_target_items(inv, "dirt") == 5


def test_stacks_in_several_slots_are_summed():
    inv = inventory(("dirt", 10), ("cobblestone", 4), ("dirt", 7))
    assert count_target_items(inv, "dirt") == 17


def test_labels_latch_at_first_completion():
    counts = np.array([0, 1, 3, 4, 5, 3, 4])
    labels = completion_labels(counts, target=4)
    assert labels.tolist() == [0, 0, 0, 1, 1, 1, 1]   # dropping to 3 after completion doesn't undo it (D6)
    assert first_completion_step(labels) == 3
    assert drop_back_count(counts, target=4) == 1      # the drop is still counted, as a data property
    assert first_completion_step(np.zeros(5, dtype=np.uint8)) is None
