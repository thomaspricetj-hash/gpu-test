"""Core abstract frame-time model.

Frame time is the sum of:
  * compute_ns        -- shader compute through the render pipeline
  * memory_ns         -- DRAM bandwidth + memory access latency
  * sync_ns           -- pipeline / tile barrier synchronization overhead
  * interconnect_ns   -- tile-to-tile data movement over the interconnect
  * cpu_stage_ns      -- optional CPU command-fetch stage (CPU-limited case)

All times are expressed in nanoseconds.

A monolithic design runs all workload phases through a single render pipeline.
A tiled design spreads phase work across tiles; the frame time is then bounded by
the slowest tile plus inter-tile communication.

Tile utilization is reported as the fraction of frame wall-time that a tile spends
actively in compute (busy / frame time), capped at 1.0.
"""

from __future__ import annotations

from typing import Dict

from .models import Architecture, FrameTiming, WorkloadCost, WorkloadMix

# Average fraction of theoretical compute that is actually used.
COMPUTE_UTIL = 0.85
# CPU clock (abstract) for the optional CPU command-fetch stage.
CPU_CLOCK_HZ = 4.0e9


def _scheduler_efficiency(arch: Architecture) -> float:
    """Effective scheduler efficiency.

    For the tiled design this is a *layered* value:
        1 - fixed scheduler overhead + load-balancing gain (predictive / sliding-window rebalancing)
    For the monolithic design the single scheduler is the baseline (efficiency = 1.0).
    """
    if arch.is_tiled and arch.tile_count > 1:
        return max(0.0, 1.0 - arch.scheduler_overhead + arch.load_balancing_gain)
    return arch.scheduler_efficiency


def compute_frame_timing(
    arch: Architecture,
    mix: WorkloadMix,
    costs: Dict[str, WorkloadCost],
    *,
    cpu_limited: bool = False,
) -> FrameTiming:
    fr = mix.fractions()
    phases = [
        (k, fr[k] * costs[k].cycles, fr[k] * costs[k].bytes, fr[k] * costs[k].accesses)
        for k in (
            "geometry",
            "rasterization",
            "ray_tracing",
            "ai_framegen",
        )
        if fr[k] > 0.0
    ]

    t_compute = 0.0
    t_sync = 0.0
    t_interconnect = 0.0
    tile_compute: Dict[int, float] = {}
    tile_utilization: Dict[int, float] = {0: 0.0}
    cross_tile_transfers = 0
    assignment: Dict[str, int] = {}

    if arch.is_tiled and arch.tile_count > 1:
        n_tiles = arch.tile_count
        total_cycles = sum(p[1] for p in phases)
        # Dynamic scheduler spreads frame work evenly across tiles (load balancing).
        loads = {j: (total_cycles / n_tiles) for j in range(n_tiles)}
        assign = {}
        for i, phase in enumerate(phases):
            tile_id = i % n_tiles
            assign[phase[0]] = tile_id
        eff_sched = _scheduler_efficiency(arch)
        for j in range(n_tiles):
            t_tile = (
                loads[j]
                / (arch.cus_per_tile * arch.clock_hz * eff_sched * COMPUTE_UTIL)
            )
            tile_compute[j] = t_tile * 1e9  # -> ns
        t_compute = max(tile_compute.values()) if tile_compute else 0.0
        for prev, nxt in zip(phases, phases[1:]):
            if assign.get(prev[0], -1) != assign.get(nxt[0], -1):
                cross_tile_transfers += 1
        t_interconnect = cross_tile_transfers * arch.inter_tile_latency_ns
        t_sync = arch.sync_overhead_ns * arch.tile_count
    else:
        t_compute = (
            sum(p[1] for p in phases)
            / (arch.usable_cus * arch.clock_hz * COMPUTE_UTIL)
        ) * 1e9  # -> ns
        # `usable_cus` already folds the effective scheduler efficiency in.
        t_sync = arch.sync_overhead_ns * max(0, len(phases) - 1)

    t_memory = (
        sum(p[2] for p in phases) / arch.mem_bandwidth_bps * 1e9  # -> ns
        + sum(p[3] for p in phases) * arch.mem_latency_ns  # accesses * ns/access
    )

    t_cpu = 0.0
    if cpu_limited and phases:
        t_cpu = phases[0][1] / CPU_CLOCK_HZ * 1e9  # -> ns

    t_total = t_compute + t_memory + t_sync + t_interconnect + t_cpu

    if arch.is_tiled and arch.tile_count > 1:
        for j, t_tile in tile_compute.items():
            tile_utilization[j] = min(1.0, t_tile / t_total) if t_total > 0 else 0.0
    else:
        tile_utilization[0] = min(1.0, t_compute / t_total) if t_total > 0 else 0.0

    return FrameTiming(
        frame_time_ns=t_total,
        compute_ns=t_compute,
        memory_ns=t_memory,
        sync_ns=t_sync,
        interconnect_ns=t_interconnect,
        cpu_stage_ns=t_cpu,
        total_ns=t_total,
        tile_compute_ns=tile_compute,
        tile_utilization=tile_utilization,
    )
