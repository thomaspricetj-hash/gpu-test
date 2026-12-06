"""Parameter sweeps and break-even analysis."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

from .architectures import create_architecture_a, create_architecture_b
from .frame import compute_frame_timing
from .framegen import FrameGenConfig
from .metrics import summarize
from .models import Architecture, FrameStats, WorkloadCost, WorkloadMix
from .simulation import run_frame_simulation


SWEEP_INTERCONNECT_LATENCIES_NS: Tuple[float, ...] = (1.0, 2.0, 5.0, 10.0, 25.0, 50.0, 100.0)
SWEEP_SCHEDULER_OVERHEADS: Tuple[float, ...] = (0.50, 0.35, 0.20, 0.05, 0.00)
SWEEP_LOAD_BALANCING_GAINS: Tuple[float, ...] = (0.0, 0.03, 0.06, 0.10, 0.15)
SWEEP_FRAMEGEN_EFFICACIES: Tuple[float, ...] = (0.0, 0.25, 0.50, 0.75, 1.0)


@dataclass
class SweepPoint:
    interconnect_latency_ns: float
    scheduler_overhead: float
    load_balancing_gain: float
    framegen_efficacy: float
    t_a_ns: float
    t_b_ns: float
    tiled_faster: bool
    winner: str  # "A", "B" or "tie"


def _avg_frame_time(outcomes) -> float:
    if not outcomes:
        return 0.0
    times = [o.final_frame_time_ns for o in outcomes]
    return sum(times) / len(times)


def run_sweep(
    mix: WorkloadMix,
    costs: dict,
    *,
    profile_name: str = "esports",
    frames: int = 400,
    seed: int = 7,
) -> List[SweepPoint]:
    """Grid sweep over interconnect latency, scheduler overhead / load-balancing gain and FG efficacy."""

    results: List[SweepPoint] = []
    for inter in SWEEP_INTERCONNECT_LATENCIES_NS:
        for overhead in SWEEP_SCHEDULER_OVERHEADS:
            for gain in SWEEP_LOAD_BALANCING_GAINS:
                for fg_eff in SWEEP_FRAMEGEN_EFFICACIES:
                    arch_a = create_architecture_a()
                    arch_a.inter_tile_latency_ns = inter
                    arch_a.scheduler_overhead = 0.0
                    arch_a.load_balancing_gain = 0.0
                    arch_b = create_architecture_b()
                    arch_b.inter_tile_latency_ns = inter
                    arch_b.scheduler_overhead = overhead
                    arch_b.load_balancing_gain = gain
                    outcomes_a, stats_a = run_frame_simulation(
                        arch_a,
                        mix,
                        costs,
                        frames=frames,
                        seed=seed,
                        fg=FrameGenConfig(enabled=True, efficacy=fg_eff, always=True),
                        cpu_limited=False,
                        jitter_sd=0.0,
                    )
                    outcomes_b, stats_b = run_frame_simulation(
                        arch_b,
                        mix,
                        costs,
                        frames=frames,
                        seed=seed,
                        fg=FrameGenConfig(enabled=True, efficacy=fg_eff, always=True),
                        cpu_limited=False,
                        jitter_sd=0.0,
                    )
                    t_a = _avg_frame_time(outcomes_a)
                    t_b = _avg_frame_time(outcomes_b)
                    results.append(
                        SweepPoint(
                            interconnect_latency_ns=inter,
                            scheduler_overhead=overhead,
                            load_balancing_gain=gain,
                            framegen_efficacy=fg_eff,
                            t_a_ns=t_a,
                            t_b_ns=t_b,
                            tiled_faster=t_b < t_a,
                            winner=("B" if t_b < t_a else "A") if t_b != t_a else "tie",
                        )
                    )
    return results


def find_break_even(results: List[SweepPoint]) -> List[tuple]:
    """For each frame-generation efficacy, find the minimum interconnect latency
    at which the tiled architecture becomes faster than the monolithic one."""
    by_fg: dict = {}
    for r in results:
        by_fg.setdefault(r.framegen_efficacy, []).append(r)

    break_evens = []
    for fg_eff in sorted(by_fg):
        pts = sorted(by_fg[fg_eff], key=lambda p: p.interconnect_latency_ns)
        threshold = None
        for p in pts:
            if p.tiled_faster:
                threshold = p.interconnect_latency_ns
                break
        break_evens.append((fg_eff, threshold))
    return break_evens


def find_min_fg_efficacy_for_latency(results: List[SweepPoint], inter_ns: float) -> float | None:
    pts = [p for p in results if p.interconnect_latency_ns == inter_ns and p.tiled_faster]
    if not pts:
        return None
    return min(p.framegen_efficacy for p in pts)
