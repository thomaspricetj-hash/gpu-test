"""Abstract GPU architectures under test (no real part numbers)."""

from __future__ import annotations

from .models import Architecture


def create_architecture_a() -> Architecture:
    """Architecture A: traditional monolithic GPU.

    - 100 compute units
    - shared memory subsystem
    - single render pipeline / single scheduler
    """
    return Architecture(
        name="A_monolithic",
        pipeline="monolithic",
        total_cus=100.0,
        clock_hz=2.0e9,
        mem_bandwidth_bps=8.0e11,
        mem_latency_ns=10.0,
        shared_memory_bytes=5.0e7,
        tile_count=1,
        inter_tile_latency_ns=0.0,
        sync_overhead_ns=2.0,
        scheduler_efficiency=1.0,
        dynamic_load_balancing=False,
    )


def create_architecture_b() -> Architecture:
    """Architecture B: four GPU tiles with unified VRAM + high-speed interconnect."""

    return Architecture(
        name="B_tiled_4x25",
        pipeline="tiled",
        total_cus=100.0,
        clock_hz=2.0e9,
        mem_bandwidth_bps=8.0e11,
        mem_latency_ns=10.0,
        shared_memory_bytes=5.0e7,
        tile_count=4,
        cus_per_tile=25.0,
        inter_tile_latency_ns=2.0,
        sync_overhead_ns=2.0,
        scheduler_efficiency=0.95,
        dynamic_load_balancing=True,
    )
