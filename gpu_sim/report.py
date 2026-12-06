"""Report rendering: stats tables, utilization charts, bottleneck analysis."""

from __future__ import annotations

from typing import Dict, List

from .models import Architecture, FrameOutcome


def render_utilization_chart(
    utilizations: Dict[int, float], title: str, max_width: int = 50
) -> str:
    lines = [f"Tile utilization ({title})"]
    if not utilizations:
        return "\n".join(lines) + "\n    (no data)"
    peak = max(utilizations.values()) if utilizations else 0.0
    scale = max_width / peak if peak > 0 else 1.0
    for tile_id in sorted(utilizations):
        u = utilizations[tile_id]
        bar_len = int(min(1.0, u) * scale)
        bar = "#" * bar_len
        lines.append(f"  Tile {tile_id}: {bar:<{max_width}} {u * 100.0:.1f}%")
    return "\n".join(lines)


def average_components(outcomes: List[FrameOutcome]) -> Dict[str, float]:
    totals = {
        "compute": 0.0,
        "memory": 0.0,
        "sync": 0.0,
        "interconnect": 0.0,
        "cpu": 0.0,
    }
    count = len(outcomes) or 1
    for o in outcomes:
        t = o.timing
        if t is None:
            continue
        totals["compute"] += t.compute_ns
        totals["memory"] += t.memory_ns
        totals["sync"] += t.sync_ns
        totals["interconnect"] += t.interconnect_ns
        totals["cpu"] += t.cpu_stage_ns
    return {k: v / count for k, v in totals.items()}


def bottleneck_analysis(outcomes: List[FrameOutcome], arch: Architecture) -> str:
    if not outcomes or not outcomes[0].timing:
        return "No timing data."
    comp = average_components(outcomes)
    n = max(1, len(outcomes))
    components = [
        ("Compute", comp["compute"] * n),
        ("Memory bandwidth / latency", comp["memory"] * n),
        ("Synchronization", comp["sync"] * n),
        ("Interconnect", comp["interconnect"] * n),
        ("CPU stage", comp["cpu"] * n),
    ]
    worst = max(components, key=lambda c: c[1])
    line = f"  Bottleneck component: {worst[0]} ({worst[1] / n:.3f} ns avg)"

    if arch.is_tiled and arch.tile_count > 1 and outcomes[0].utilizations is not None:
        worst_tile = max(outcomes[0].utilizations.items(), key=lambda kv: kv[1])
        line += f"; peak tile {worst_tile[0]} utilization {worst_tile[1]:.3f}"
    return line


def format_comparison(
    t_a_ns: float, t_b_ns: float, stats_a, stats_b, arch_a_name: str, arch_b_name: str, total_cus: float = 100.0
) -> str:
    faster = "B" if t_b_ns < t_a_ns else "A"
    speedup = (t_a_ns / t_b_ns) if t_b_ns > 0 else float("inf")
    lines = [
        f"  Frame time (avg)  A: {t_a_ns:.3f} ns   B: {t_b_ns:.3f} ns",
        f"  Average FPS      A: {stats_a.avg_fps:.2f}   B: {stats_b.avg_fps:.2f}",
        f"  Total CUs        : {total_cus:.0f} (both architectures)",
        f"  Architecture    : {arch_a_name} vs {arch_b_name}",
        f"  Tiled faster     : {faster}",
        f"  Speedup (B/A)    : {speedup:.2f}x",
    ]
    return "\n".join(lines)
