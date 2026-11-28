"""Decoding recorded trials (frames.mp4 written by steve_monitor.collect)."""
from __future__ import annotations

from pathlib import Path

import numpy as np


def read_frames(path: Path, stride: int = 1) -> np.ndarray:
    """All frames (or every `stride`-th) as uint8 RGB [N, 360, 640, 3]."""
    import av

    with av.open(str(path)) as container:
        return np.stack([frame.to_ndarray(format="rgb24")
                         for i, frame in enumerate(container.decode(video=0)) if i % stride == 0])
