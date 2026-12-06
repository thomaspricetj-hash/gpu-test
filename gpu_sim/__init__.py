"""Abstract GPU architecture performance simulator."""

from .architectures import create_architecture_a, create_architecture_b
from .frame import compute_frame_timing
from .framegen import FrameGenConfig
from .metrics import summarize
from .models import Architecture, FrameOutcome, FrameStats, WorkloadCost, WorkloadMix
from .simulation import run_frame_simulation
from .sweep import run_sweep
from .workloads import ALL_PROFILES, DEFAULT_COSTS, GameProfile

__all__ = [
    "Architecture",
    "FrameGenConfig",
    "FrameOutcome",
    "FrameStats",
    "GameProfile",
    "WorkloadCost",
    "WorkloadMix",
    "ALL_PROFILES",
    "DEFAULT_COSTS",
    "compute_frame_timing",
    "create_architecture_a",
    "create_architecture_b",
    "run_frame_simulation",
    "run_sweep",
    "summarize",
]
