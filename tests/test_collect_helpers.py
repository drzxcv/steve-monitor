import numpy as np

from steve_monitor.collect import action_row, inventory_counts
from steve_monitor.hud_mask import BOXES, FILL, apply_mask
from steve_monitor.synthetic import ACTION_COLUMNS


def test_inventory_counts_sums_stacks_and_skips_empty_slots():
    inv = {
        0: {"type": "oak_log", "quantity": 3}, 1: {"type": "none", "quantity": 0},
        2: {"type": "oak_log", "quantity": 2}, 3: {"type": "dirt", "quantity": 7},
        4: {"type": "air", "quantity": 0},
    }
    assert inventory_counts(inv) == {"oak_log": 5, "dirt": 7}


def test_action_row_follows_column_order_and_reads_camera():
    # Shaped like MineStudio's env action after step(): numpy scalars, extra keys, camera in degrees.
    action = {c: np.array(0) for c in ACTION_COLUMNS if not c.startswith("camera")}
    action.update({"attack": np.array(1), "forward": 1, "camera": np.array([-2.5, 10.0]),
                   "inventory": 0, "hotbar.1": 0})
    row = action_row(action)
    assert row.shape == (len(ACTION_COLUMNS),)
    assert row[ACTION_COLUMNS.index("attack")] == 1 and row[ACTION_COLUMNS.index("forward")] == 1
    assert row[ACTION_COLUMNS.index("camera_pitch")] == -2.5
    assert row[ACTION_COLUMNS.index("camera_yaw")] == 10.0


def test_mask_fills_boxes_blanks_gui_frames_and_leaves_input_untouched():
    frames = np.zeros((3, 360, 640, 3), np.uint8)
    out = apply_mask(frames, [BOXES["hud"]], gui_open=np.array([False, True, False]))
    x0, y0, x1, y1 = BOXES["hud"]
    assert (out[0, y0:y1, x0:x1] == FILL).all() and (out[0, :y0] == 0).all()
    assert (out[1] == FILL).all()
    assert (frames == 0).all()


def test_hotbar_box_lies_inside_the_always_masked_hud_band():
    hx0, hy0, hx1, hy1 = BOXES["hotbar"]
    x0, y0, x1, y1 = BOXES["hud"]
    assert x0 <= hx0 and y0 <= hy0 and hx1 <= x1 and hy1 <= y1
