"""Aggregate frame-time and FPS statistics."""

from __future__ import annotations

import math
from typing import List

from .models import FrameOutcome, FrameStats, FrameTiming


def _percentile(sorted_values: List[float], fraction: float) -> float:
    """Nearest-rank percentile."""
    if not sorted_values:
        return 0.0
    idx = max(1, math.ceil(fraction * len(sorted_values)) - 1)
    return sorted_values[min(idx, len(sorted_values) - 1)]


def summarize(outcomes: List[FrameOutcome], timing: FrameTiming | None = None) -> FrameStats:
    times = [o.final_frame_time_ns for o in outcomes]
    n = len(times)
    if n == 0:
        return FrameStats(frames_run=0)

    avg = sum(times) / n
    var = sum((t - avg) ** 2 for t in times) / n
    std = math.sqrt(var)
    cv = std / avg if avg > 0 else 0.0
    sorted_times = sorted(times)
    p99 = _percentile(sorted_times, 0.99)

    return FrameStats(
        frames_run=n,
        avg_frame_time_ns=avg,
        avg_fps=(1.0 / (avg / 1e9)) if avg > 0 else 0.0,
        frame_time_p99_ns=p99,
        fps_1pct_low=(1.0 / (p99 / 1e9)) if p99 > 0 else 0.0,
        frame_time_variance_ns2=var,
        frame_time_cv=cv,
        max_frame_time_ns=max(times) if times else 0.0,
        min_frame_time_ns=min(times) if times else 0.0,
        frames_using_framegen=sum(1 for o in outcomes if o.engaged_framegen),
    )


def format_frame_stats(stats: FrameStats, arch_name: str) -> str:
    lines = [
        f"  Architecture {arch_name}:",
        f"    Frames simulated          : {stats.frames_run}",
        f"    Average frame time        : {stats.avg_frame_time_ns:.3f} ns",
        f"    Average FPS               : {stats.avg_fps:.2f}",
        f"    1% low FPS                : {stats.fps_1pct_low:.2f}",
        f"    Frame time variance      : {stats.frame_time_variance_ns2:.3f} ns^2",
        f"    Frame time CV (spread)   : {stats.frame_time_cv:.4f}",
        f"    Frame time (min / max)   : {stats.min_frame_time_ns:.3f} / {stats.max_frame_time_ns:.3f} ns",
        f"    Frames using framegen    : {stats.frames_using_framegen}",
    ]
    return "\n".join(lines)
