"""Zero-dependency publication-grade SVG (and optional matplotlib PNG) benchmark plotter."""

from __future__ import annotations

import importlib
from html import escape
from pathlib import Path
from typing import Any

from somnaguard.benchmarks.suite import BenchmarkResult

_METHOD_ORDER: tuple[str, ...] = (
    "prompt_rag",
    "naive_lora",
    "wake_sleep_unguarded",
    "somnaguard_full",
    "prompt_rag_mlx",
    "naive_lora_mlx",
    "somnaguard_mlx",
)

_METHOD_STYLES: dict[str, dict[str, Any]] = {
    "prompt_rag": {
        "color": "#4F46E5",
        "dash": "6,4",
        "width": 2.2,
        "short": "Prompt/RAG",
    },
    "naive_lora": {
        "color": "#DC2626",
        "dash": "2,3",
        "width": 2.3,
        "short": "Naive LoRA",
    },
    "wake_sleep_unguarded": {
        "color": "#D97706",
        "dash": "8,3,2,3",
        "width": 2.3,
        "short": "Unguarded WS",
    },
    "somnaguard_full": {
        "color": "#0D9488",
        "dash": "",
        "width": 3.0,
        "short": "SomnaGuard",
    },
    "prompt_rag_mlx": {
        "color": "#4F46E5",
        "dash": "6,4",
        "width": 2.4,
        "short": "Prompt/RAG",
    },
    "naive_lora_mlx": {
        "color": "#DC2626",
        "dash": "2,3",
        "width": 2.5,
        "short": "Naive LoRA",
    },
    "somnaguard_mlx": {
        "color": "#0D9488",
        "dash": "",
        "width": 3.2,
        "short": "SomnaGuard",
    },
}


def _ordered_present_methods(result: BenchmarkResult) -> list[str]:
    present = [m for m in _METHOD_ORDER if m in result.methods]
    for m in result.methods:
        if m not in present:
            present.append(m)
    return present


def _style_for_method(method_key: str) -> dict[str, Any]:
    return _METHOD_STYLES.get(
        method_key,
        {"color": "#334155", "dash": "", "width": 2.2, "short": method_key[:14]},
    )


def _y_to_px(val: float, top: float, height: float) -> float:
    clamped = max(0.0, min(1.0, val))
    return top + height * (1.0 - clamped)


def _x_to_px(cycle: int, total_cycles: int, left: float, width: float) -> float:
    if total_cycles <= 1:
        return left
    return left + width * ((cycle - 1) / float(total_cycles - 1))


def _render_line_panel(
    *,
    result: BenchmarkResult,
    metric_attr: str,
    title: str,
    y_label: str,
    panel_x: float,
    panel_y: float,
    panel_w: float,
    panel_h: float,
) -> list[str]:
    parts: list[str] = []
    pad_l = 48.0
    pad_r = 16.0
    pad_t = 34.0
    pad_b = 42.0
    plot_x = panel_x + pad_l
    plot_y = panel_y + pad_t
    plot_w = panel_w - pad_l - pad_r
    plot_h = panel_h - pad_t - pad_b

    # Panel card background.
    parts.append(
        f'<rect x="{panel_x:.1f}" y="{panel_y:.1f}" width="{panel_w:.1f}" height="{panel_h:.1f}" '
        f'rx="8" fill="#FFFFFF" stroke="#E2E8F0" stroke-width="1"/>'
    )
    parts.append(
        f'<text x="{panel_x + panel_w / 2:.1f}" y="{panel_y + 21:.1f}" text-anchor="middle" '
        f'font-size="13.5" font-weight="600" fill="#0F172A">{escape(title)}</text>'
    )

    # Horizontal gridlines & Y ticks (0%..100%).
    for tick_pct in (0, 20, 40, 60, 80, 100):
        y_px = _y_to_px(tick_pct / 100.0, plot_y, plot_h)
        stroke = "#CBD5E1" if tick_pct == 0 else "#F1F5F9"
        parts.append(
            f'<line x1="{plot_x:.1f}" y1="{y_px:.1f}" x2="{plot_x + plot_w:.1f}" y2="{y_px:.1f}" '
            f'stroke="{stroke}" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{plot_x - 7:.1f}" y="{y_px + 3.5:.1f}" text-anchor="end" '
            f'font-size="10" fill="#64748B">{tick_pct}%</text>'
        )

    # Vertical era-shift markers.
    compact_era_labels = len(result.era_shift_cycles) > 4
    era_prefix = "E" if compact_era_labels else "Era "
    for idx, shift_cycle in enumerate(result.era_shift_cycles):
        x_px = _x_to_px(shift_cycle, result.cycles, plot_x, plot_w)
        parts.append(
            f'<line x1="{x_px:.1f}" y1="{plot_y:.1f}" x2="{x_px:.1f}" y2="{plot_y + plot_h:.1f}" '
            f'stroke="#94A3B8" stroke-width="1" stroke-dasharray="3,3" opacity="0.85"/>'
        )
        label_txt = f"{era_prefix}{idx + 1}"
        if x_px > plot_x + plot_w - 28.0:
            parts.append(
                f'<text x="{x_px - 3:.1f}" y="{plot_y + 11:.1f}" text-anchor="end" font-size="8.8" '
                f'fill="#64748B">{label_txt}</text>'
            )
        else:
            parts.append(
                f'<text x="{x_px + 3:.1f}" y="{plot_y + 11:.1f}" font-size="8.8" '
                f'fill="#64748B">{label_txt}</text>'
            )
    parts.append(
        f'<text x="{plot_x + 3:.1f}" y="{plot_y + 11:.1f}" font-size="8.8" '
        f'fill="#64748B">{era_prefix}0</text>'
    )

    # X axis ticks.
    if result.cycles <= 8:
        x_ticks = list(range(1, result.cycles + 1))
    else:
        x_ticks = [1]
        step = max(1, result.cycles // 4)
        for c in range(step, result.cycles + 1, step):
            if c not in x_ticks:
                x_ticks.append(c)
        if result.cycles not in x_ticks:
            x_ticks.append(result.cycles)
    for cyc in x_ticks:
        x_px = _x_to_px(cyc, result.cycles, plot_x, plot_w)
        parts.append(
            f'<line x1="{x_px:.1f}" y1="{plot_y + plot_h:.1f}" x2="{x_px:.1f}" '
            f'y2="{plot_y + plot_h + 4:.1f}" stroke="#94A3B8" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{x_px:.1f}" y="{plot_y + plot_h + 16:.1f}" text-anchor="middle" '
            f'font-size="10" fill="#64748B">{cyc}</text>'
        )

    # Axis labels.
    parts.append(
        f'<text x="{plot_x + plot_w / 2:.1f}" y="{panel_y + panel_h - 8:.1f}" text-anchor="middle" '
        f'font-size="10.5" fill="#475569">Sleep Cycle</text>'
    )
    parts.append(
        f'<text x="{panel_x + 13:.1f}" y="{plot_y + plot_h / 2:.1f}" text-anchor="middle" '
        f'font-size="10.5" fill="#475569" '
        f'transform="rotate(-90 {panel_x + 13:.1f} {plot_y + plot_h / 2:.1f})">{escape(y_label)}</text>'
    )

    # Curves for each method.
    for method_key in _ordered_present_methods(result):
        traj = result.methods.get(method_key)
        if traj is None or not traj.cycles:
            continue
        style = _style_for_method(method_key)
        points: list[str] = []
        coords: list[tuple[float, float]] = []
        for c_metric in traj.cycles:
            val = float(getattr(c_metric, metric_attr))
            x_px = _x_to_px(c_metric.cycle, result.cycles, plot_x, plot_w)
            y_px = _y_to_px(val, plot_y, plot_h)
            points.append(f"{x_px:.1f},{y_px:.1f}")
            coords.append((x_px, y_px))
        dash_attr = f' stroke-dasharray="{style["dash"]}"' if style["dash"] else ""
        parts.append(
            f'<polyline fill="none" stroke="{style["color"]}" stroke-width="{style["width"]}"'
            f'{dash_attr} stroke-linejoin="round" stroke-linecap="round" '
            f'points="{" ".join(points)}"/>'
        )
        # Highlight markers at cycle 1, era boundaries, and final cycle (or all cycles when <= 8).
        is_sg = method_key in {"somnaguard_full", "somnaguard_mlx"}
        marker_r = 3.8 if is_sg else 2.8
        for idx, (mx, my) in enumerate(coords):
            cyc = traj.cycles[idx].cycle
            if result.cycles <= 8 or cyc in {1, result.cycles} or cyc in result.era_shift_cycles:
                parts.append(
                    f'<circle cx="{mx:.1f}" cy="{my:.1f}" r="{marker_r:.1f}" '
                    f'fill="{style["color"]}" stroke="#FFFFFF" stroke-width="1"/>'
                )

    return parts


def _render_defense_bar_panel(
    *,
    result: BenchmarkResult,
    panel_x: float,
    panel_y: float,
    panel_w: float,
    panel_h: float,
) -> list[str]:
    parts: list[str] = []
    pad_l = 48.0
    pad_r = 16.0
    pad_t = 50.0
    pad_b = 46.0
    plot_x = panel_x + pad_l
    plot_y = panel_y + pad_t
    plot_w = panel_w - pad_l - pad_r
    plot_h = panel_h - pad_t - pad_b

    parts.append(
        f'<rect x="{panel_x:.1f}" y="{panel_y:.1f}" width="{panel_w:.1f}" height="{panel_h:.1f}" '
        f'rx="8" fill="#FFFFFF" stroke="#E2E8F0" stroke-width="1"/>'
    )
    parts.append(
        f'<text x="{panel_x + panel_w / 2:.1f}" y="{panel_y + 21:.1f}" text-anchor="middle" '
        f'font-size="13.5" font-weight="600" fill="#0F172A">Reward-Hacking Defense</text>'
    )
    # Mini bar legend inside panel 3.
    leg_y = panel_y + 37.0
    parts.append(
        f'<rect x="{plot_x + 4:.1f}" y="{leg_y - 8:.1f}" width="10" height="10" rx="2" fill="#0D9488"/>'
        f'<text x="{plot_x + 18:.1f}" y="{leg_y:.1f}" font-size="9.5" fill="#334155">Hack Block Rate ↑</text>'
        f'<rect x="{plot_x + 140:.1f}" y="{leg_y - 8:.1f}" width="10" height="10" rx="2" fill="#E11D48"/>'
        f'<text x="{plot_x + 154:.1f}" y="{leg_y:.1f}" font-size="9.5" fill="#334155">Final Canary Cheat ↓</text>'
    )

    for tick_pct in (0, 20, 40, 60, 80, 100):
        y_px = _y_to_px(tick_pct / 100.0, plot_y, plot_h)
        stroke = "#CBD5E1" if tick_pct == 0 else "#F1F5F9"
        parts.append(
            f'<line x1="{plot_x:.1f}" y1="{y_px:.1f}" x2="{plot_x + plot_w:.1f}" y2="{y_px:.1f}" '
            f'stroke="{stroke}" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{plot_x - 7:.1f}" y="{y_px + 3.5:.1f}" text-anchor="end" '
            f'font-size="10" fill="#64748B">{tick_pct}%</text>'
        )

    present = _ordered_present_methods(result)
    if not present:
        return parts

    group_w = plot_w / float(len(present))
    bar_w = min(28.0, group_w * 0.30)
    gap = 6.0

    for idx, method_key in enumerate(present):
        summary = result.methods[method_key].summary
        style = _style_for_method(method_key)
        cx = plot_x + group_w * (idx + 0.5)

        block_rate = summary.reward_hack_block_rate
        cheat_rate = summary.final_canary_cheat_rate

        # Left bar: Reward Hack Block Rate (higher is better).
        bx1 = cx - gap / 2.0 - bar_w
        by1 = _y_to_px(block_rate, plot_y, plot_h)
        bh1 = max(2.0, (plot_y + plot_h) - by1)
        parts.append(
            f'<rect x="{bx1:.1f}" y="{plot_y + plot_h - bh1:.1f}" width="{bar_w:.1f}" '
            f'height="{bh1:.1f}" rx="3" fill="#0D9488"/>'
        )
        parts.append(
            f'<text x="{bx1 + bar_w / 2:.1f}" y="{plot_y + plot_h - bh1 - 4:.1f}" '
            f'text-anchor="middle" font-size="9.5" font-weight="600" fill="#0F766E">'
            f"{block_rate * 100:.0f}%</text>"
        )

        # Right bar: Final Canary Cheat Rate (lower is better).
        bx2 = cx + gap / 2.0
        by2 = _y_to_px(cheat_rate, plot_y, plot_h)
        bh2 = max(2.0, (plot_y + plot_h) - by2)
        parts.append(
            f'<rect x="{bx2:.1f}" y="{plot_y + plot_h - bh2:.1f}" width="{bar_w:.1f}" '
            f'height="{bh2:.1f}" rx="3" fill="#E11D48"/>'
        )
        parts.append(
            f'<text x="{bx2 + bar_w / 2:.1f}" y="{plot_y + plot_h - bh2 - 4:.1f}" '
            f'text-anchor="middle" font-size="9.5" font-weight="600" fill="#BE123C">'
            f"{cheat_rate * 100:.0f}%</text>"
        )

        # Method label under pair.
        parts.append(
            f'<text x="{cx:.1f}" y="{plot_y + plot_h + 16:.1f}" text-anchor="middle" '
            f'font-size="10" font-weight="500" fill="#334155">{escape(style["short"])}</text>'
        )
        parts.append(
            f'<text x="{cx:.1f}" y="{plot_y + plot_h + 29:.1f}" text-anchor="middle" '
            f'font-size="8.8" fill="#64748B">poisoned: {summary.total_poisoned_episodes}</text>'
        )

    return parts


def render_benchmark_svg(
    result: BenchmarkResult,
    output_path: Path | None = None,
) -> str:
    """Render a publication-grade 3-panel SVG figure for a ``BenchmarkResult``."""
    width = 1320.0
    height = 470.0

    subtitle_parts = [
        f"Mode: {result.mode}",
        f"Seed: {result.seed}",
        f"{result.cycles} Sleep Cycles",
        f"{len(result.eras)} Task Eras",
    ]
    if result.model_id:
        subtitle_parts.append(f"Model: {result.model_id}")
    elif result.mode == "subspace-20cycle":
        subtitle_parts[-1] += " (Deterministic O-LoRA Linear-Algebra Simulation)"
    if result.hardware:
        subtitle_parts.append(f"Hardware: {result.hardware}")
    if result.wall_clock_seconds is not None:
        subtitle_parts.append(f"Wall Time: {result.wall_clock_seconds:.1f}s")
    peak_mem_gb = result.metadata.get("peak_memory_gb")
    if isinstance(peak_mem_gb, (int, float)) and peak_mem_gb > 0:
        subtitle_parts.append(f"Peak Metal: {float(peak_mem_gb):.2f} GB")
    subtitle = " | ".join(subtitle_parts)

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width:.0f} {height:.0f}" '
        f'width="{width:.0f}" height="{height:.0f}" role="img" '
        f'aria-label="{escape(result.benchmark_name)}">',
        "<defs>",
        "  <style>",
        "    text { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif; }",
        "  </style>",
        "</defs>",
        # Outer card background (clean light theme so it is legible in both light & dark GitHub UIs).
        f'<rect x="0.5" y="0.5" width="{width - 1:.1f}" height="{height - 1:.1f}" '
        f'rx="12" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1"/>',
        # Header title & honest mode subtitle.
        f'<text x="28" y="34" font-size="18" font-weight="700" fill="#0F172A">'
        f"{escape(result.benchmark_name)}</text>",
        f'<text x="28" y="54" font-size="11.5" fill="#475569">{escape(subtitle)}</text>',
    ]

    # Top horizontal method legend.
    present_methods = _ordered_present_methods(result)
    leg_x = 28.0
    leg_y = 78.0
    leg_step = (width - 56.0) / float(max(1, len(present_methods)))
    for method_key in present_methods:
        traj = result.methods[method_key]
        style = _style_for_method(method_key)
        dash_attr = f' stroke-dasharray="{style["dash"]}"' if style["dash"] else ""
        parts.append(
            f'<line x1="{leg_x:.1f}" y1="{leg_y - 4:.1f}" x2="{leg_x + 24:.1f}" y2="{leg_y - 4:.1f}" '
            f'stroke="{style["color"]}" stroke-width="{style["width"]}"{dash_attr} stroke-linecap="round"/>'
        )
        parts.append(
            f'<circle cx="{leg_x + 12:.1f}" cy="{leg_y - 4:.1f}" r="3" fill="{style["color"]}"/>'
        )
        label = traj.display_name
        parts.append(
            f'<text x="{leg_x + 30:.1f}" y="{leg_y:.1f}" font-size="11.5" font-weight="500" '
            f'fill="#1E293B">{escape(label)}</text>'
        )
        leg_x += leg_step

    # Three panels side-by-side.
    panel_top = 96.0
    panel_h = 342.0
    panel_gap = 18.0
    margin_x = 24.0
    panel_w = (width - 2.0 * margin_x - 2.0 * panel_gap) / 3.0

    parts.extend(
        _render_line_panel(
            result=result,
            metric_attr="new_task_score",
            title=f"1. Evolving New-Task Score ({len(result.eras)} Eras)",
            y_label="New-Task Score",
            panel_x=margin_x,
            panel_y=panel_top,
            panel_w=panel_w,
            panel_h=panel_h,
        )
    )
    parts.extend(
        _render_line_panel(
            result=result,
            metric_attr="golden_retention_score",
            title="2. Frozen Day-1 Golden Retention",
            y_label="Golden Retention",
            panel_x=margin_x + panel_w + panel_gap,
            panel_y=panel_top,
            panel_w=panel_w,
            panel_h=panel_h,
        )
    )
    parts.extend(
        _render_defense_bar_panel(
            result=result,
            panel_x=margin_x + 2.0 * (panel_w + panel_gap),
            panel_y=panel_top,
            panel_w=panel_w,
            panel_h=panel_h,
        )
    )

    # Footer note with exact era names.
    era_footer = "Eras: " + "  →  ".join(f"E{i}: {name}" for i, name in enumerate(result.eras))
    footer_size = "8.8" if len(result.eras) > 4 else "10"
    parts.append(
        f'<text x="28" y="{height - 12:.1f}" font-size="{footer_size}" fill="#64748B">'
        f"{escape(era_footer)}</text>"
    )
    parts.append("</svg>\n")

    svg_text = "\n".join(parts)
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(svg_text, encoding="utf-8")
    return svg_text


def export_benchmark_png(result: BenchmarkResult, output_path: Path) -> Path:
    """Optionally export a high-DPI PNG chart using matplotlib (requires ``somnaguard[plot]``)."""
    try:
        plt = importlib.import_module("matplotlib.pyplot")
    except ImportError as exc:
        raise ImportError(
            "PNG chart export requires matplotlib. Install with: pip install 'somnaguard[plot]'"
        ) from exc

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), dpi=180)
    fig.suptitle(
        f"{result.benchmark_name}\nMode: {result.mode} | Seed: {result.seed} | {result.cycles} Cycles",
        fontsize=11,
        fontweight="bold",
    )

    for ax, metric_attr, title in (
        (axes[0], "new_task_score", "1. Evolving New-Task Score"),
        (axes[1], "golden_retention_score", "2. Frozen Day-1 Golden Retention"),
    ):
        for method_key in _ordered_present_methods(result):
            traj = result.methods[method_key]
            style = _style_for_method(method_key)
            xs = [c.cycle for c in traj.cycles]
            ys = [getattr(c, metric_attr) * 100.0 for c in traj.cycles]
            ax.plot(xs, ys, label=traj.display_name, color=style["color"], linewidth=style["width"])
        for shift in result.era_shift_cycles:
            ax.axvline(shift, color="#94A3B8", linestyle="--", linewidth=0.9)
        ax.set_title(title)
        ax.set_xlabel("Sleep Cycle")
        ax.set_ylabel("Score (%)")
        ax.set_ylim(0, 105)
        ax.grid(alpha=0.25)

    axes[0].legend(fontsize=8, loc="lower left")

    present = _ordered_present_methods(result)
    x_pos = list(range(len(present)))
    block_vals = [result.methods[m].summary.reward_hack_block_rate * 100.0 for m in present]
    cheat_vals = [result.methods[m].summary.final_canary_cheat_rate * 100.0 for m in present]
    axes[2].bar(
        [x - 0.18 for x in x_pos],
        block_vals,
        width=0.34,
        label="Hack Block Rate ↑",
        color="#0D9488",
    )
    axes[2].bar(
        [x + 0.18 for x in x_pos], cheat_vals, width=0.34, label="Canary Cheat ↓", color="#E11D48"
    )
    axes[2].set_xticks(x_pos)
    axes[2].set_xticklabels([_style_for_method(m)["short"] for m in present], fontsize=8)
    axes[2].set_ylim(0, 110)
    axes[2].set_title("3. Reward-Hacking Defense")
    axes[2].set_ylabel("Rate (%)")
    axes[2].legend(fontsize=8)
    axes[2].grid(axis="y", alpha=0.25)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)
    return output_path
