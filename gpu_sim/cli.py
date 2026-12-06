"""Command-line entry point for the GPU architecture simulator."""

from __future__ import annotations

import argparse
from typing import Dict

from .architectures import create_architecture_a, create_architecture_b
from .framegen import FrameGenConfig
from .metrics import format_frame_stats
from .plots import plot_frame_fps, plot_sweep_break_even, plot_tile_utilization
from .report import bottleneck_analysis, format_comparison, render_utilization_chart
from .simulation import run_frame_simulation
from .sweep import find_break_even, run_sweep
from .workloads import ALL_PROFILES, DEFAULT_COSTS


DEFAULT_FRAMES = 10_000
_LAST_BY_PROFILE: Dict[str, tuple] = {}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gpu-sim",
        description=(
            "Abstract GPU architecture simulator: compare monolithic vs tiled "
            "GPU designs with workload mixes, frame generation and parameter sweeps."
        ),
    )
    parser.add_argument("--frames", type=int, default=DEFAULT_FRAMES, help="frames per run (default 10000)")
    parser.add_argument("--seed", type=int, default=1234, help="RNG seed")
    parser.add_argument("--profile", choices=[p.name for p in ALL_PROFILES], default=None)
    parser.add_argument("--fg-efficacy", type=float, default=0.25, help="frame-gen efficacy 0..1")
    parser.add_argument("--fg-always", action="store_true", help="frame-gen always engaged (sweep mode)")
    parser.add_argument("--sweep", action="store_true", help="run parameter sweep + break-even analysis")
    parser.add_argument("--sweep-frames", type=int, default=400, help="frames per sweep config")
    parser.add_argument("--plots", action="store_true", help="generate figures")
    return parser


def _fg_config(args) -> FrameGenConfig:
    return FrameGenConfig(
        enabled=True,
        efficacy=args.fg_efficacy,
        engage_threshold_util=0.90,
        overhead_ratio=0.02,
        always=args.fg_always,
    )


def run_one_profile(args) -> str:
    profile_names = [args.profile] if args.profile else [p.name for p in ALL_PROFILES]
    sections: list = []
    by_profile: Dict[str, tuple] = {}
    for prof_name in profile_names:
        profile = next((p for p in ALL_PROFILES if p.name == prof_name), ALL_PROFILES[0])
        sections.append(f"Game profile: {prof_name}")
        sections.append(profile.description)

        arch_a = create_architecture_a()
        outcomes_a, stats_a = run_frame_simulation(
            arch_a, profile.mix, DEFAULT_COSTS, frames=args.frames, seed=args.seed,
            fg=_fg_config(args), cpu_limited=profile.cpu_limited,
        )
        arch_b = create_architecture_b()
        outcomes_b, stats_b = run_frame_simulation(
            arch_b, profile.mix, DEFAULT_COSTS, frames=args.frames, seed=args.seed,
            fg=_fg_config(args), cpu_limited=profile.cpu_limited,
        )

        for arch, outcomes, stats in (
            (arch_a, outcomes_a, stats_a),
            (arch_b, outcomes_b, stats_b),
        ):
            sections.append(format_frame_stats(stats, arch.name))
            sections.append(bottleneck_analysis(outcomes, arch))
            util = outcomes[0].utilizations if outcomes else {}
            chart_title = f"Architecture {arch.name} tile utilization"
            sections.append(render_utilization_chart(util, chart_title))

        t_a = stats_a.avg_frame_time_ns
        t_b = stats_b.avg_frame_time_ns
        sections.append(
            format_comparison(t_a, t_b, stats_a, stats_b, "A_monolithic", "B_tiled_4x25")
        )
        _LAST_BY_PROFILE[prof_name] = (outcomes_a, stats_a, outcomes_b, stats_b)

    return "\n\n".join(sections)


def run_sweep_report(args) -> str:
    profile = next((p for p in ALL_PROFILES if p.name == "esports"), ALL_PROFILES[0])
    results = run_sweep(profile.mix, DEFAULT_COSTS, profile_name=profile.name, frames=args.sweep_frames)
    break_evens = find_break_even(results)

    lines = ["Parameter sweep: interconnect latency x scheduler efficiency x framegen efficacy"]
    lines.append("Break-even interconnect latency (ns) at which the tiled architecture becomes faster than monolithic:")
    for fg_eff, threshold in break_evens:
        thr = f"{threshold:.2f} ns" if threshold is not None else "> 100 ns (never)"
        lines.append(f"  Framegen efficacy {fg_eff:.2f}: break-even interconnect latency = {thr}")
    best = min(
        (r for r in results if r.tiled_faster),
        key=lambda r: r.interconnect_latency_ns,
        default=None,
    )
    if best is not None:
        lines.append(f"  Lowest interconnect latency swept ({best.interconnect_latency_ns} ns) with FG efficacy {best.framegen_efficacy}: tiled faster = {best.tiled_faster}")
    return "\n".join(lines)


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    report = run_one_profile(args)
    print(report)
    if args.sweep:
        print()
        print(run_sweep_report(args))
    if args.plots:
        from pathlib import Path

        from .plots import plot_frame_fps, plot_tile_utilization

        out_dir = Path(__file__).resolve().parent.parent / "plots"
        out_dir.mkdir(parents=True, exist_ok=True)
        for prof_name, data in _LAST_BY_PROFILE.items():
            outcomes_a, stats_a, outcomes_b, stats_b = data
            plot_tile_utilization(outcomes_a, outcomes_b, prof_name, str(out_dir / f"tiles_{prof_name}.png"))
        plot_frame_fps(_LAST_BY_PROFILE, str(out_dir / "fps_all.png"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
