"""Abstract performance-model primitives for the GPU architecture simulator.

Everything in this module is intentionally hardware-agnostic.  All numbers are
model parameters (compute units, clock, bandwidth, latency, ...) that a user of
the simulator can tune.  No real GPU vendor / part number is referenced.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional


WORKLOAD_ORDER: tuple = (
    "geometry",
    "rasterization",
    "ray_tracing",
    "ai_framegen",
)


@dataclass(frozen=True)
class WorkloadCost:
    """Reference full-frame cost of a workload type (abstract units).

    ``cycles``    -- compute cycles needed for a full frame of this type.
    ``bytes``     -- memory traffic (bytes) needed for a full frame of this type.
    ``accesses``  -- memory transactions needed for a full frame of this type.
    """

    cycles: float = 0.0
    bytes: float = 0.0
    accesses: float = 0.0


@dataclass
class WorkloadMix:
    """Fraction of frame work allocated to each workload type (sums to ~1)."""

    geometry: float = 0.25
    rasterization: float = 0.25
    ray_tracing: float = 0.25
    ai_framegen: float = 0.25

    def fractions(self) -> Dict[str, float]:
        return {
            "geometry": self.geometry,
            "rasterization": self.rasterization,
            "ray_tracing": self.ray_tracing,
            "ai_framegen": self.ai_framegen,
        }

    def total(self) -> float:
        return (
            self.geometry
            + self.rasterization
            + self.ray_tracing
            + self.ai_framegen
        )

    def frame_cycles(self, costs: Dict[str, WorkloadCost]) -> float:
        fr = self.fractions()
        return sum(fr[k] * costs[k].cycles for k in WORKLOAD_ORDER)

    def frame_bytes(self, costs: Dict[str, WorkloadCost]) -> float:
        fr = self.fractions()
        return sum(fr[k] * costs[k].bytes for k in WORKLOAD_ORDER)

    def frame_accesses(self, costs: Dict[str, WorkloadCost]) -> float:
        fr = self.fractions()
        return sum(fr[k] * costs[k].accesses for k in WORKLOAD_ORDER)


@dataclass
class Architecture:
    """Abstract GPU architecture under test.

    ``pipeline`` selects the execution strategy:
      * ``"monolithic"`` -- one scheduler + one render pipeline, shared memory.
      * ``"tiled"``      -- N tiles with a unified scheduler / VRAM pool and a
                            high-speed tile interconnect.
    """

    name: str = "monolithic"
    pipeline: str = "monolithic"
    total_cus: float = 100.0
    clock_hz: float = 2.0e9
    mem_bandwidth_bps: float = 8.0e11
    mem_latency_ns: float = 10.0
    shared_memory_bytes: float = 5.0e7
    tile_count: int = 1
    cus_per_tile: float = 0.0
    inter_tile_latency_ns: float = 0.0
    sync_overhead_ns: float = 2.0
    scheduler_efficiency: float = 1.0
    dynamic_load_balancing: bool = False
    scheduler_overhead: float = 0.05  # fixed scheduling inefficiency (fraction)
    load_balancing_gain: float = 0.0  # predictive / sliding-window rebalancing gain (fraction)

    @property
    def is_tiled(self) -> bool:
        return self.pipeline == "tiled" and self.tile_count > 1

    @property
    def usable_cus(self) -> float:
        """Effective single-pipeline compute budget (scheduler efficiency applied)."""
        eff = (
            1.0 - self.scheduler_overhead + self.load_balancing_gain
            if self.is_tiled and self.tile_count > 1
            else self.scheduler_efficiency
        )
        if self.is_tiled and self.tile_count > 1:
            return self.tile_count * self.cus_per_tile * eff
        return self.total_cus * eff


@dataclass
class FrameTiming:
    """Component breakdown of one rendered frame (nanoseconds)."""

    frame_time_ns: float = 0.0
    compute_ns: float = 0.0
    memory_ns: float = 0.0
    sync_ns: float = 0.0
    interconnect_ns: float = 0.0
    cpu_stage_ns: float = 0.0
    total_ns: float = 0.0
    tile_compute_ns: Dict[int, float] = field(default_factory=dict)
    tile_utilization: Dict[int, float] = field(default_factory=dict)


@dataclass
class FrameOutcome:
    """Result of simulating a single frame for one architecture."""

    frame_index: int = 0
    final_frame_time_ns: float = 0.0
    raw_frame_time_ns: float = 0.0
    engaged_framegen: bool = False
    timing: Optional[FrameTiming] = None
    utilizations: Optional[Dict[int, float]] = None


@dataclass
class FrameStats:
    """Aggregate frame-time statistics for one architecture / workload."""

    frames_run: int = 0
    avg_frame_time_ns: float = 0.0
    avg_fps: float = 0.0
    frame_time_p99_ns: float = 0.0
    fps_1pct_low: float = 0.0
    frame_time_variance_ns2: float = 0.0
    frame_time_cv: float = 0.0
    max_frame_time_ns: float = 0.0
    min_frame_time_ns: float = 0.0
    frames_using_framegen: int = 0
