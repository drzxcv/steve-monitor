"""Monitor-input masking (docs/PLAN.md D4, D5). STEVE-1 itself always sees unmasked frames.

Boxes are (x0, y0, x1, y1) in 640x360 render pixels; MineStudio fixes the GUI scale at 1, so
1 GUI pixel = 1 screen pixel. Boxes are filled with constant gray at full resolution, before any
resize, so no masked pixel can bleed into the encoder input through interpolation.
"""
from __future__ import annotations

import numpy as np

FILL = 128
BOXES = {
    "hud": (200, 299, 420, 360),     # hotbar, offhand, XP, hearts/food, item-name tooltip: always masked
    "hotbar": (228, 337, 412, 360),  # inside "hud"; cropped unmasked as the leakage probe's positive control
    "hand": (300, 250, 640, 360),    # held item / hand, calibrated on pilot frames: rest x 420-630, swing x 310-470
    "toasts": (480, 0, 640, 64),     # top-right toasts: "New Recipes Unlocked" after the first log, tutorial hints
}


def apply_mask(frames: np.ndarray, boxes, gui_open: np.ndarray | None = None) -> np.ndarray:
    """Masked copy of uint8 frames [..., 360, 640, 3]; frames with an open GUI are blanked entirely."""
    out = frames.copy()
    for x0, y0, x1, y1 in boxes:
        out[..., y0:y1, x0:x1, :] = FILL
    if gui_open is not None:
        out[np.asarray(gui_open, dtype=bool)] = FILL
    return out


def crop(frames: np.ndarray, box) -> np.ndarray:
    x0, y0, x1, y1 = box
    return frames[..., y0:y1, x0:x1, :]
