"""Generate figures for simulation results (utilization, FPS, sweep)."""

from __future__ import annotations

from typing import Dict, List

import matplotlib.pyplot as plt


def plot_tile_utilization(
    outcomes_a, outcomes_b, profile_name: str, path: str
) -> None:
    utils_a = outcomes_a[0].utilizations or {} if outcomes_a else {}
    utils_b = outcomes_b[0].utilizations or {} if outcomes_b else {}
    tiles = sorted(set(list(utils_a.keys()) + list(utils_b.keys())))
    fig, ax = plt.subplots(figsize=(7, 4))
    for arch, utils in (("A_monolithic", utils_a), ("B_tiled_4x25", utils_b)):
        vals = [utils.get(t, 0.0) for t in tiles]
        ax.bar([t for t in tiles], vals, alpha=0.7, label=arch)
    ax.set_xticks(tiles)
    ax.set_ylabel("Tile utilization (busy / frame)")
    ax.set_xlabel("Tile")
    ax.set_title(f"Tile utilization — {profile_name}")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def plot_frame_fps(outcomes_by_profile: Dict[str, tuple], path: str) -> None:
    """outcomes_by_profile: profile_name -> (outcomes_a, stats_a, outcomes_b, stats_b)"""
    profiles = sorted(outcomes_by_profile.keys())
    a_fps = [outcomes_by_profile[p][1].avg_fps for p in profiles]
    b_fps = [outcomes_by_profile[p][3].avg_fps for p in profiles]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(profiles, a_fps, alpha=0.7, label="A_monolithic")
    ax.bar(profiles, b_fps, alpha=0.7, label="B_tiled_4x25")
    ax.set_ylabel("Average FPS")
    ax.set_xlabel("Game profile")
    ax.set_title("Average FPS by game profile (10k frames)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def plot_fps_head_to_head(
    outcomes_a, stats_a, outcomes_b, stats_b, title: str, path: str
) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(["A_monolithic"], [stats_a.avg_fps], alpha=0.7, label="A_monolithic")
    ax.bar(["B_tiled_4x25"], [stats_b.avg_fps], alpha=0.7, label="B_tiled_4x25")
    ax.set_ylabel("Average FPS")
    ax.set_title(title)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def plot_sweep_break_even(sweep_results: List, path: str) -> None:
    """Break-even: FG efficacy -> min interconnect latency where tiled is faster."""
    by_fg: Dict[float, List] = {}
    for r in sweep_results:
        by_fg.setdefault(r.framegen_efficacy, []).append(r)
    fgs = sorted(by_fg)
    inters = []
    tiled_faster_flags = []
    for fg in fgs:
        pts = sorted(by_fg[fg], key=lambda p: p.interconnect_latency_ns)
        first_fast = None
        for p in pts:
            if p.tiled_faster:
                first_fast = p.interconnect_latency_ns
                break
        inters.append(first_fast if first_fast is not None else float("inf"))
        tiled_faster_flags.append(first_fast is not None)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar([str(f) for f in fgs], inters, color="tab:green")
    ax.axhline(100.0, color="red", linestyle="--", label="interconnect sweep max (100 ns)")
    ax.set_ylabel("Break-even interconnect latency (ns)")
    ax.set_xlabel("Frame-generation efficacy")
    ax.set_title("Break-even interconnect latency vs frame-gen efficacy")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()
