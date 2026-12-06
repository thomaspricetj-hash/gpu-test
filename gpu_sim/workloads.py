"""Game workload profiles and abstract per-workload cost tables."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict

from .models import WORKLOAD_ORDER, WorkloadCost, WorkloadMix


# Reference full-frame costs for a workload type.  Units are abstract: cycles,
# bytes of DRAM traffic and memory accesses for a *full* frame of that type.
DEFAULT_COSTS: Dict[str, WorkloadCost] = {
    "geometry": WorkloadCost(cycles=6.4e8, bytes=1.2e6, accesses=300.0),
    "rasterization": WorkloadCost(cycles=1.52e9, bytes=12.0e6, accesses=1500.0),
    "ray_tracing": WorkloadCost(cycles=9.6e8, bytes=3.0e6, accesses=900.0),
    "ai_framegen": WorkloadCost(cycles=7.2e8, bytes=1.5e6, accesses=300.0),
}


@dataclass(frozen=True)
class GameProfile:
    name: str
    mix: WorkloadMix
    cpu_limited: bool = False
    description: str = ""


def esports_profile() -> GameProfile:
    # Geometry light, raster-bound, tiny RT, some AI/frame-gen share.
    return GameProfile(
        name="esports",
        mix=WorkloadMix(
            geometry=0.10, rasterization=0.70, ray_tracing=0.05, ai_framegen=0.20
        ),
        description="Fast-paced competitive shooter; raster + tiny RT + minimal geometry.",
    )


def open_world_profile() -> GameProfile:
    # Geometry and AI/NPC-heavy; memory-bandwidth bound.
    return GameProfile(
        name="open_world",
        mix=WorkloadMix(
            geometry=0.25, rasterization=0.20, ray_tracing=0.05, ai_framegen=0.50
        ),
        description="Open-world title; heavy scene geometry and NPC/AI work loads.",
    )


def ray_traced_aaa_profile() -> GameProfile:
    # Ray tracing dominant.
    return GameProfile(
        name="ray_traced_aaa",
        mix=WorkloadMix(
            geometry=0.10, rasterization=0.30, ray_tracing=0.50, ai_framegen=0.10
        ),
        description="Ray-traced AAA title; RT and rasterization dominate frame cost.",
    )


def cpu_limited_profile() -> GameProfile:
    # Geometry/feeding bound; CPU cannot supply work fast enough.
    return GameProfile(
        name="cpu_limited",
        mix=WorkloadMix(
            geometry=0.35, rasterization=0.15, ray_tracing=0.05, ai_framegen=0.45
        ),
        cpu_limited=True,
        description="CPU-limited scenario; geometry/command generation is the bottleneck.",
    )


ALL_PROFILES: tuple = (
    esports_profile(),
    open_world_profile(),
    ray_traced_aaa_profile(),
    cpu_limited_profile(),
)
