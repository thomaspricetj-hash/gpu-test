"""Frame-level simulation loop."""

from __future__ import annotations

import random
from typing import Dict, List, Tuple

from .frame import compute_frame_timing
from .framegen import FrameGenConfig, apply_framegen, should_engage
from .metrics import summarize
from .models import Architecture, FrameOutcome, FrameStats, WorkloadCost, WorkloadMix


def run_frame_simulation(
    arch: Architecture,
    mix: WorkloadMix,
    costs: Dict[str, WorkloadCost],
    *,
    frames: int = 10_000,
    seed: int = 1234,
    fg: FrameGenConfig | None = None,
    cpu_limited: bool = False,
    jitter_sd: float = 0.05,
) -> Tuple[List[FrameOutcome], FrameStats]:
    """Simulate ``frames`` rendered frames for one architecture / workload mix."""

    if fg is None:
        fg = FrameGenConfig()

    rng = random.Random(seed)
    outcomes: List[FrameOutcome] = []

    for i in range(frames):
        timing = compute_frame_timing(arch, mix, costs, cpu_limited=cpu_limited)
        engaged = should_engage(
            timing.tile_utilization,
            enabled=fg.enabled,
            engage_threshold_util=fg.engage_threshold_util,
            always=fg.always,
        )
        final_ns, engaged_flag = apply_framegen(
            timing,
            engaged=engaged,
            efficacy=fg.efficacy,
            overhead_ratio=fg.overhead_ratio,
        )
        t_final = final_ns * (1.0 + rng.gauss(0.0, jitter_sd))
        outcomes.append(
            FrameOutcome(
                frame_index=i,
                final_frame_time_ns=t_final,
                raw_frame_time_ns=timing.total_ns,
                engaged_framegen=engaged_flag,
                timing=timing,
                utilizations=timing.tile_utilization,
            )
        )

    stats = summarize(outcomes)
    return outcomes, stats
