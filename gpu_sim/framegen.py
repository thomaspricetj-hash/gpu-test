"""Experimental frame-generation compensation for temporary tile bottlenecks.

Frame generation (FG) synthesizes intermediate frames from motion / prediction.
In this abstract model, when FG is enabled and engaged, a fraction of the frame
work that would normally be rendered is instead synthesized, reducing the
effective frame render time.  FG engages when a tile reaches a utilization
threshold (temporary bottleneck) or is forced on (``always``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional

from .models import FrameTiming

FG_OVERHEAD_RATIO = 0.005  # fraction of render time charged as (partially overlapped) FG overhead


@dataclass
class FrameGenConfig:
    enabled: bool = True
    efficacy: float = 0.25  # 0.0 .. 1.0 fraction of frame work that can be synthesized
    engage_threshold_util: float = 0.90  # engage when peak tile util >= threshold
    overhead_ratio: float = FG_OVERHEAD_RATIO
    always: bool = False


def should_engage(
    utilizations: Optional[Dict[int, float]],
    *,
    enabled: bool,
    engage_threshold_util: float,
    always: bool,
) -> bool:
    if not enabled:
        return False
    if always:
        return True
    if not utilizations:
        return False
    peak = max(utilizations.values()) if utilizations else 0.0
    return peak >= engage_threshold_util


def apply_framegen(
    timing: FrameTiming,
    *,
    engaged: bool,
    efficacy: float,
    overhead_ratio: float = FG_OVERHEAD_RATIO,
) -> tuple:
    """Return (final_frame_time_ns, engaged_flag)."""
    if not engaged:
        return timing.total_ns, False
    eff = min(1.0, max(0.0, efficacy))
    scaled = timing.total_ns * (1.0 - eff)
    final = scaled + timing.total_ns * overhead_ratio  # generation overhead (partially overlapped)
    return final, True
