#!/usr/bin/env python3
"""Generate Retina-grade vector SVG charts for Open JEV documentation.

Pure Python (standard library only: json, pathlib, xml.etree.ElementTree).
Reads `reports/step3-full-competitor-comparison.json` and writes 4 SVG charts:
  - docs/images/openjev-ablation-en.svg
  - docs/images/openjev-ablation-zh.svg
  - docs/images/openjev-competitors-en.svg
  - docs/images/openjev-competitors-zh.svg
"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPORT_PATH = ROOT / "reports" / "step3-full-competitor-comparison.json"
OUT_DIR = ROOT / "docs" / "images"

FONT_FAMILY = (
    "-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, "
    "'PingFang SC', 'Hiragino Sans GB', 'Microsoft YaHei', sans-serif"
)


def load_report(path: Path = REPORT_PATH) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def svg_header(width: int, height: int, title: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-label="{escape(title)}">',
        f"  <title>{escape(title)}</title>",
        "  <defs>",
        '    <style>',
        f'      text {{ font-family: {FONT_FAMILY}; }}',
        '      .num { font-variant-numeric: tabular-nums; }',
        "    </style>",
        "  </defs>",
        f'  <rect x="1" y="1" width="{width - 2}" height="{height - 2}" rx="14" '
        f'fill="#ffffff" stroke="#e2e8f0" stroke-width="1.5"/>',
    ]


def svg_footer() -> list[str]:
    return ["</svg>"]


def text_el(
    x: float,
    y: float,
    content: str,
    *,
    size: float = 12,
    weight: str = "400",
    fill: str = "#0f172a",
    anchor: str = "start",
    cls: str = "",
) -> str:
    cls_attr = f' class="{cls}"' if cls else ""
    return (
        f'  <text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" '
        f'fill="{fill}" text-anchor="{anchor}"{cls_attr}>{escape(content)}</text>'
    )


def build_ablation_svg(data: dict, lang: str) -> str:
    models_data = data["models"]
    stages = [
        ("openjev-base", "Base", "Base 基线"),
        ("openjev-kv-debias", "KV+Debias", "KV+Debias"),
        ("openjev-kv-debias+dyncal", "+DynCal", "+DynCal"),
        ("openjev-adaptive-think+dyncal", "Adaptive+DynCal", "Adaptive+DynCal"),
    ]

    overall_acc = []
    pair_acc = []
    sel_acc = []
    ece_vals = []
    nll_vals = []
    for key, _, _ in stages:
        rep = models_data[key]["report"]
        overall_acc.append(rep["overall"]["accuracy"] * 100.0)
        pair_acc.append(rep["pair"]["pair_accuracy"] * 100.0)
        sel_acc.append(rep["overall"]["selective_accuracy"]["0.85"]["accuracy"] * 100.0)
        ece_vals.append(rep["overall"]["top_label_ece_10_equal_width_bins"])
        nll_vals.append(rep["overall"]["nll"])

    is_zh = lang == "zh"
    title = (
        "Open JEV 消融演进对比（N = 772，零基座微调）"
        if is_zh
        else "Open JEV Ablation Evolution (N = 772, No LLM Fine-Tuning)"
    )
    subtitle = (
        "Colab T4 实测（n=772）：4 项零基座微调模块将准确率提至 72.9%，5 折 OOF ECE 降幅 86%+"
        if is_zh
        else "Colab T4 (n=772): no-LLM-fine-tuning modules raise Acc to 72.9% and cut OOF ECE by 86%+"
    )
    left_title = "准确率与高置信选择性准确率 (%)" if is_zh else "Accuracy & Selective Trust (%)"
    right_title = "校准变化：ECE 与 NLL（越低越好）" if is_zh else "Calibration Shift: ECE & NLL (Lower is Better)"
    gate_label = "ECE = 0.05 参考线" if is_zh else "ECE = 0.05 Ref"
    leg_overall = "总准确率 Overall" if is_zh else "Overall Acc"
    leg_pair = "成对准确率 Pair" if is_zh else "Pair Acc"
    leg_sel = "选择性准确率 Sel@0.85" if is_zh else "SelAcc@0.85"

    w, h = 960, 400
    lines = svg_header(w, h, title)

    # Header
    lines.append(text_el(26, 34, title, size=17, weight="700", fill="#0f172a"))
    lines.append(text_el(26, 54, subtitle, size=11.5, weight="400", fill="#475569"))

    # Panel boxes
    lines.append(
        '  <rect x="24" y="68" width="446" height="314" rx="10" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1"/>'
    )
    lines.append(
        '  <rect x="490" y="68" width="446" height="314" rx="10" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1"/>'
    )

    # Left panel title & legend
    lines.append(text_el(40, 92, left_title, size=13, weight="700", fill="#0f172a"))
    # Legend row
    leg_items = [
        (40, "#3b82f6", leg_overall),
        (165, "#8b5cf6", leg_pair),
        (285, "#16a34a", leg_sel),
    ]
    for lx, lcol, ltxt in leg_items:
        lines.append(f'  <rect x="{lx}" y="103" width="10" height="10" rx="2" fill="{lcol}"/>')
        lines.append(text_el(lx + 15, 112, ltxt, size=10.5, weight="600", fill="#334155"))

    # Left plot area
    px0, py0, px1, py1 = 62, 134, 452, 336
    ph = py1 - py0
    # Grid lines 0..100 step 25
    for val in (0, 25, 50, 75, 100):
        gy = py1 - (val / 100.0) * ph
        lines.append(
            f'  <line x1="{px0}" y1="{gy:.1f}" x2="{px1}" y2="{gy:.1f}" '
            f'stroke="{"#cbd5e1" if val == 0 else "#e2e8f0"}" stroke-width="1"/>'
        )
        lines.append(text_el(px0 - 6, gy + 3.5, f"{val}%", size=9.5, fill="#64748b", anchor="end", cls="num"))

    # Grouped bars
    group_centers = [108, 202, 296, 390]
    bar_w = 22
    gap = 4
    colors = ("#3b82f6", "#8b5cf6", "#16a34a")
    for idx, (_, en_lbl, zh_lbl) in enumerate(stages):
        cx = group_centers[idx]
        vals = (overall_acc[idx], pair_acc[idx], sel_acc[idx])
        start_x = cx - (3 * bar_w + 2 * gap) / 2.0
        for j, v in enumerate(vals):
            bx = start_x + j * (bar_w + gap)
            bh = (v / 100.0) * ph
            by = py1 - bh
            lines.append(
                f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w}" height="{bh:.1f}" '
                f'rx="3" fill="{colors[j]}"/>'
            )
            # Stagger labels slightly if needed; here bar_w=22+4=26px pitch, 9px font fits cleanly
            lines.append(
                text_el(
                    bx + bar_w / 2.0,
                    by - 5,
                    f"{v:.1f}",
                    size=9.5,
                    weight="700" if j == 2 else "600",
                    fill="#15803d" if j == 2 else "#1e293b",
                    anchor="middle",
                    cls="num",
                )
            )
        lbl = zh_lbl if is_zh else en_lbl
        lines.append(text_el(cx, py1 + 17, lbl, size=10.5, weight="600", fill="#334155", anchor="middle"))

    # Delta summary badge in Left Panel
    delta_txt = (
        f"+{overall_acc[-1] - overall_acc[0]:.1f}% Overall   "
        f"+{pair_acc[-1] - pair_acc[0]:.1f}% Pair   "
        f"+{sel_acc[-1] - sel_acc[0]:.1f}% Sel@0.85"
    )
    lines.append('  <rect x="62" y="360" width="390" height="17" rx="4" fill="#dcfce7"/>')
    lines.append(text_el(257, 372, delta_txt, size=9.8, weight="700", fill="#15803d", anchor="middle", cls="num"))

    # Right Panel: ECE (left axis, 0..0.35) & NLL (right axis, 0..5.0)
    lines.append(text_el(506, 92, right_title, size=13, weight="700", fill="#0f172a"))
    # Legend
    lines.append('  <line x1="506" y1="108" x2="524" y2="108" stroke="#16a34a" stroke-width="2.5"/>')
    lines.append('  <circle cx="515" cy="108" r="3.5" fill="#16a34a"/>')
    lines.append(text_el(529, 112, "ECE (↓)", size=10.5, weight="600", fill="#15803d"))

    lines.append('  <line x1="595" y1="108" x2="613" y2="108" stroke="#6366f1" stroke-width="2.2" stroke-dasharray="5,3"/>')
    lines.append('  <rect x="601" y="105" width="6" height="6" fill="#6366f1"/>')
    lines.append(text_el(618, 112, "NLL (↓)", size=10.5, weight="600", fill="#4338ca"))

    rx0, ry0, rx1, ry1 = 536, 134, 888, 336
    rh = ry1 - ry0
    ece_max = 0.35
    nll_max = 5.0

    # Grid lines aligned to ECE ticks 0.00, 0.10, 0.20, 0.30
    for ev in (0.0, 0.10, 0.20, 0.30):
        gy = ry1 - (ev / ece_max) * rh
        lines.append(
            f'  <line x1="{rx0}" y1="{gy:.1f}" x2="{rx1}" y2="{gy:.1f}" '
            f'stroke="{"#cbd5e1" if ev == 0 else "#e2e8f0"}" stroke-width="1"/>'
        )
        lines.append(text_el(rx0 - 6, gy + 3.5, f"{ev:.2f}", size=9.5, fill="#15803d", anchor="end", cls="num"))

    # Right axis ticks for NLL
    for nv in (0.0, 1.5, 3.0, 4.5):
        gy = ry1 - (nv / nll_max) * rh
        lines.append(text_el(rx1 + 6, gy + 3.5, f"{nv:.1f}", size=9.5, fill="#4338ca", anchor="start", cls="num"))

    # ECE = 0.05 production gate line
    gate_y = ry1 - (0.05 / ece_max) * rh
    lines.append(
        f'  <line x1="{rx0}" y1="{gate_y:.1f}" x2="{rx1}" y2="{gate_y:.1f}" '
        f'stroke="#16a34a" stroke-width="1.5" stroke-dasharray="5,4"/>'
    )
    lines.append(
        f'  <rect x="{rx0 + 4}" y="{gate_y - 16:.1f}" width="118" height="14" rx="3" fill="#dcfce7"/>'
    )
    lines.append(text_el(rx0 + 8, gate_y - 6, gate_label, size=9.2, weight="700", fill="#15803d"))

    r_xs = [574, 666, 758, 850]
    ece_pts = [(r_xs[i], ry1 - (ece_vals[i] / ece_max) * rh) for i in range(4)]
    nll_pts = [(r_xs[i], ry1 - (nll_vals[i] / nll_max) * rh) for i in range(4)]

    # Area under ECE curve
    area_d = (
        f"M {ece_pts[0][0]:.1f} {ry1:.1f} "
        + " ".join(f"L {x:.1f} {y:.1f}" for x, y in ece_pts)
        + f" L {ece_pts[-1][0]:.1f} {ry1:.1f} Z"
    )
    lines.append(f'  <path d="{area_d}" fill="#16a34a" fill-opacity="0.09"/>')

    # NLL polyline
    nll_poly = " ".join(f"{x:.1f},{y:.1f}" for x, y in nll_pts)
    lines.append(
        f'  <polyline points="{nll_poly}" fill="none" stroke="#6366f1" '
        f'stroke-width="2.2" stroke-dasharray="6,3"/>'
    )
    # ECE polyline
    ece_poly = " ".join(f"{x:.1f},{y:.1f}" for x, y in ece_pts)
    lines.append(f'  <polyline points="{ece_poly}" fill="none" stroke="#16a34a" stroke-width="2.8"/>')

    # Points & labels
    for i, (_, en_lbl, zh_lbl) in enumerate(stages):
        nx, ny = nll_pts[i]
        ex, ey = ece_pts[i]
        lines.append(
            f'  <rect x="{nx - 3.5:.1f}" y="{ny - 3.5:.1f}" width="7" height="7" '
            f'fill="#6366f1" stroke="#ffffff" stroke-width="1"/>'
        )
        lines.append(
            f'  <circle cx="{ex:.1f}" cy="{ey:.1f}" r="4.5" '
            f'fill="#16a34a" stroke="#ffffff" stroke-width="1.5"/>'
        )
        # Position NLL above, ECE below (or well separated)
        nll_dy = -9 if i < 2 else -10
        ece_dy = 15 if i < 2 else 15
        if i == 2:
            # 0.034 is below gate line, put label below point
            ece_dy = 15
        if i == 3:
            ece_dy = 15
        lines.append(
            text_el(nx, ny + nll_dy, f"{nll_vals[i]:.3f}", size=9.5, weight="600", fill="#4338ca", anchor="middle", cls="num")
        )
        lines.append(
            text_el(ex, ey + ece_dy, f"{ece_vals[i]:.3f}", size=9.8, weight="700", fill="#15803d", anchor="middle", cls="num")
        )
        lbl = zh_lbl if is_zh else en_lbl
        lines.append(text_el(r_xs[i], ry1 + 17, lbl, size=10.5, weight="600", fill="#334155", anchor="middle"))

    ece_drop = (1.0 - ece_vals[2] / ece_vals[0]) * 100.0
    nll_drop = (1.0 - nll_vals[3] / nll_vals[0]) * 100.0
    cliff_txt = (
        f"ECE -{ece_drop:.0f}% (0.294 → 0.034)   |   NLL -{nll_drop:.0f}% (4.552 → 0.782)"
    )
    lines.append('  <rect x="536" y="360" width="352" height="17" rx="4" fill="#dcfce7"/>')
    lines.append(text_el(712, 372, cliff_txt, size=9.8, weight="700", fill="#15803d", anchor="middle", cls="num"))

    lines.extend(svg_footer())
    return "\n".join(lines) + "\n"


def build_competitors_svg(data: dict, lang: str) -> str:
    models_data = data["models"]
    is_zh = lang == "zh"

    title = (
        "同测试集多模型实测：Open JEV (4B) vs. 0.4B–2B 基线（Colab T4）"
        if is_zh
        else "Same-Suite Evaluation: Open JEV (4B) vs. 0.4B–2B Baselines (Colab T4)"
    )
    subtitle = (
        "探索性同题对比（n=772–778）：4B 原型准确率更高、ECE 更低，但延迟与显存开销更大；不构成全面领先声明"
        if is_zh
        else "Exploratory same-suite run (n=772–778): higher accuracy & lower ECE at higher latency/VRAM; no general superiority claimed"
    )
    left_title = "各基准测试准确率对比 (%)" if is_zh else "Accuracy Across Benchmarks (%)"
    right_title = "准确率 vs. 校准误差 ECE（不含异常项）" if is_zh else "Accuracy vs. Calibration Error ECE"
    x_axis_label = "校准误差 ECE（越左越好）" if is_zh else "Calibration Error ECE (Lower → Left)"
    scatter_note = (
        "* gliclass-multilang 因旧版 single-label 仅返回 top-1，ECE 记为 N/A*"
        if is_zh
        else "* gliclass-multilang ECE omitted (top-1-only single-label run)"
    )

    model_specs = [
        ("openjev-adaptive-think+dyncal", "Open JEV (Adaptive+DynCal)", "#15803d", "#15803d"),
        ("openjev-kv-debias+dyncal", "Open JEV (KV+Debias+DynCal)", "#10b981", "#10b981"),
        ("laya-421m", "laya-421m", "#64748b", "#64748b"),
        ("gliclass-multilang", "gliclass-multilang", "#94a3b8", "#94a3b8"),
        ("bge-reranker-v2-m3", "bge-reranker-v2-m3", "#cbd5e1", "#94a3b8"),
    ]

    benchmarks = [
        ("overall", "Overall", "总榜 Overall"),
        ("decidebench", "DecideBench", "DecideBench"),
        ("s1mb", "S1MB", "S1MB"),
        ("belebele", "Belebele", "Belebele"),
    ]

    w, h = 960, 420
    lines = svg_header(w, h, title)
    lines.append(text_el(26, 34, title, size=17, weight="700", fill="#0f172a"))
    lines.append(text_el(26, 54, subtitle, size=11.5, weight="400", fill="#475569"))

    # Panel boxes
    lines.append(
        '  <rect x="24" y="68" width="526" height="334" rx="10" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1"/>'
    )
    lines.append(
        '  <rect x="566" y="68" width="370" height="334" rx="10" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1"/>'
    )

    # Left panel title & 2-row legend
    lines.append(text_el(40, 92, left_title, size=13, weight="700", fill="#0f172a"))
    leg_coords = [
        (40, 104),
        (230, 104),
        (420, 104),
        (40, 122),
        (230, 122),
    ]
    for (lx, ly), (_, label, fill_c, stroke_c) in zip(leg_coords, model_specs):
        lines.append(
            f'  <rect x="{lx}" y="{ly}" width="10" height="10" rx="2" fill="{fill_c}" stroke="{stroke_c}" stroke-width="0.8"/>'
        )
        lines.append(text_el(lx + 15, ly + 9, label, size=10.2, weight="600", fill="#334155"))

    # Left plot area
    px0, py0, px1, py1 = 62, 152, 534, 362
    ph = py1 - py0
    for val in (0, 25, 50, 75, 100):
        gy = py1 - (val / 100.0) * ph
        lines.append(
            f'  <line x1="{px0}" y1="{gy:.1f}" x2="{px1}" y2="{gy:.1f}" '
            f'stroke="{"#cbd5e1" if val == 0 else "#e2e8f0"}" stroke-width="1"/>'
        )
        lines.append(text_el(px0 - 6, gy + 3.5, f"{val}%", size=9.5, fill="#64748b", anchor="end", cls="num"))

    group_centers = [122, 238, 354, 470]
    bar_w = 17
    gap = 3
    for b_idx, (b_key, en_b, zh_b) in enumerate(benchmarks):
        cx = group_centers[b_idx]
        start_x = cx - (5 * bar_w + 4 * gap) / 2.0
        for m_idx, (m_key, _, fill_c, stroke_c) in enumerate(model_specs):
            rep = models_data[m_key]["report"]
            if b_key == "overall":
                val = rep["overall"]["accuracy"] * 100.0
            else:
                val = rep["by_benchmark"][b_key]["accuracy"] * 100.0
            bx = start_x + m_idx * (bar_w + gap)
            bh = (val / 100.0) * ph
            by = py1 - bh
            lines.append(
                f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w}" height="{bh:.1f}" '
                f'rx="2.5" fill="{fill_c}" stroke="{stroke_c}" stroke-width="0.6"/>'
            )
            # Stagger odd/even labels vertically to guarantee zero overlap
            dy = -5 if m_idx % 2 == 0 else -15
            if m_idx % 2 == 1:
                lines.append(
                    f'  <line x1="{bx + bar_w / 2.0:.1f}" y1="{by - 1:.1f}" '
                    f'x2="{bx + bar_w / 2.0:.1f}" y2="{by - 11:.1f}" stroke="#94a3b8" stroke-width="0.8"/>'
                )
            lines.append(
                text_el(
                    bx + bar_w / 2.0,
                    by + dy,
                    f"{val:.1f}",
                    size=8.6,
                    weight="700" if m_idx < 2 else "500",
                    fill="#15803d" if m_idx == 0 else ("#047857" if m_idx == 1 else "#475569"),
                    anchor="middle",
                    cls="num",
                )
            )
        lines.append(
            text_el(cx, py1 + 17, zh_b if is_zh else en_b, size=10.5, weight="600", fill="#334155", anchor="middle")
        )

    # Right panel: Scatter (Accuracy vs ECE, omitting invalid gliclass ECE)
    lines.append(text_el(582, 92, right_title, size=13, weight="700", fill="#0f172a"))

    sx0, sy0, sx1, sy1 = 606, 122, 916, 348
    sw = sx1 - sx0
    sh = sy1 - sy0
    ece_max = 0.16
    acc_min, acc_max = 25.0, 85.0

    def map_x(ece: float) -> float:
        return sx0 + (ece / ece_max) * sw

    def map_y(acc: float) -> float:
        return sy1 - ((acc - acc_min) / (acc_max - acc_min)) * sh

    # Grid lines
    for acc_t in (30, 45, 60, 75):
        gy = map_y(acc_t)
        lines.append(f'  <line x1="{sx0}" y1="{gy:.1f}" x2="{sx1}" y2="{gy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        lines.append(text_el(sx0 - 6, gy + 3.5, f"{acc_t}%", size=9.2, fill="#64748b", anchor="end", cls="num"))

    for ece_t in (0.00, 0.05, 0.10, 0.15):
        gx = map_x(ece_t)
        lines.append(f'  <line x1="{gx:.1f}" y1="{sy0}" x2="{gx:.1f}" y2="{sy1}" stroke="#e2e8f0" stroke-width="1"/>')
        lines.append(text_el(gx, sy1 + 14, f"{ece_t:.2f}", size=9.2, fill="#64748b", anchor="middle", cls="num"))

    # Axes
    lines.append(f'  <line x1="{sx0}" y1="{sy1}" x2="{sx1}" y2="{sy1}" stroke="#94a3b8" stroke-width="1.2"/>')
    lines.append(f'  <line x1="{sx0}" y1="{sy0}" x2="{sx0}" y2="{sy1}" stroke="#94a3b8" stroke-width="1.2"/>')
    lines.append(text_el((sx0 + sx1) / 2.0, sy1 + 28, x_axis_label, size=10, weight="600", fill="#475569", anchor="middle"))
    lines.append(text_el((sx0 + sx1) / 2.0, sy1 + 43, scatter_note, size=8.4, weight="400", fill="#64748b", anchor="middle"))

    # Scatter points with custom label offsets to avoid any overlap
    scatter_offsets = {
        "openjev-adaptive-think+dyncal": (12, -10, "start", True),
        "openjev-kv-debias+dyncal": (12, 16, "start", False),
        "laya-421m": (10, -6, "start", False),
        "bge-reranker-v2-m3": (-10, -10, "end", False),
    }
    short_names = {
        "openjev-adaptive-think+dyncal": "Open JEV (Adaptive+DynCal)",
        "openjev-kv-debias+dyncal": "Open JEV (KV+Debias+DynCal)",
        "laya-421m": "laya-421m",
        "bge-reranker-v2-m3": "bge-reranker-v2-m3",
    }

    for m_key, _, fill_c, stroke_c in model_specs:
        if m_key == "gliclass-multilang":
            continue
        ov = models_data[m_key]["report"]["overall"]
        acc = ov["accuracy"] * 100.0
        ece = ov["top_label_ece_10_equal_width_bins"]
        px = map_x(ece)
        py = map_y(acc)
        dx, dy, anch, is_win = scatter_offsets[m_key]
        r = 6.5 if is_win else (5.5 if "openjev" in m_key else 4.8)
        if is_win:
            lines.append(f'  <circle cx="{px:.1f}" cy="{py:.1f}" r="10" fill="#16a34a" fill-opacity="0.18"/>')
        lines.append(
            f'  <circle cx="{px:.1f}" cy="{py:.1f}" r="{r}" fill="{fill_c}" stroke="#ffffff" stroke-width="1.5"/>'
        )
        lbl = short_names[m_key]
        lines.append(
            text_el(
                px + dx,
                py + dy,
                lbl,
                size=9.6 if "openjev" in m_key else 9.2,
                weight="700" if "openjev" in m_key else "600",
                fill="#15803d" if is_win else ("#047857" if "openjev" in m_key else "#475569"),
                anchor=anch,
            )
        )
        lines.append(
            text_el(
                px + dx,
                py + dy + 11,
                f"({ece:.3f}, {acc:.1f}%)",
                size=8.6,
                weight="500",
                fill="#475569",
                anchor=anch,
                cls="num",
            )
        )

    lines.extend(svg_footer())
    return "\n".join(lines) + "\n"


def build_architecture_svg(lang: str) -> str:
    is_zh = lang == "zh"
    title = (
        "Open JEV 零基座微调决策流水线架构"
        if is_zh
        else "Open JEV No-LLM-Fine-Tuning Decision Pipeline"
    )
    subtitle = (
        "冻结 Qwen3-4B-Instruct-2507 权重，通过 4 个可插拔模块接入网页端与 /decide API"
        if is_zh
        else "Frozen Qwen3-4B-Instruct-2507 weights with 4 modular upgrades wired into the Web UI & /decide API"
    )

    in_title = "输入请求" if is_zh else "Input Payload"
    in_line1 = "资料 S · 问题 Q · 候选答案 C" if is_zh else "Context S · Question Q · Candidates C"
    in_line2 = "2–8 选项 (API) · ≤ 4,096 tokens" if is_zh else "2–8 options (API) · ≤ 4,096 tokens"

    m1_title = "共享前缀 KV 复用" if is_zh else "Shared-Prefix KV Reuse"
    m1_sub = "eval/prefix_kv.py · DynamicCache"
    m1_stat = "8Q p50 延迟 -31.1%" if is_zh else "-31.1% 8Q p50 latency"

    m2_title = "PriDe + 双轮循环移位去偏" if is_zh else "PriDe + 2-Pass Cyclic Debias"
    m2_sub = "eval/debias.py · 对数空间融合" if is_zh else "eval/debias.py · Log-prob fusion"
    m2_stat = "翻转率 14.1% → 11.1%" if is_zh else "Order flip 14.1% → 11.1%"

    m3_title = "不确定性门控" if is_zh else "Uncertainty Gate"
    m3_cond = "u ≥ 0.35 或 TV ≥ 0.08" if is_zh else "u ≥ 0.35 or TV ≥ 0.08"
    m3_sub = "eval/adaptive_think.py · T₀ = 4.0"

    b_conf = "高置信 · 70.9%" if is_zh else "Confident · 70.9%"
    b_unc = "不确定 · 29.1%" if is_zh else "Uncertain · 29.1%"

    s1_title = "System 1 快速直通路径" if is_zh else "System 1 Fast Path"
    s1_sub = "保留去偏 logits，零额外生成开销" if is_zh else "Keep debiased logits directly with zero extra generation"

    s2_title = "System 2 有界审题短思考" if is_zh else "System 2 Bounded Thinking"
    s2_sub = "贪心 ≤ 96 token · 见 Answer: 早停 · 单步读取 A..J logits" if is_zh else "Greedy ≤ 96 tok · stop at Answer: · 1-step A..J logit readout"

    m4_title = "特征感知动态温度校准 T(x)" if is_zh else "Feature-Aware Dynamic Calibration T(x)"
    m4_sub = "eval/calibrator.py · 6 维诊断特征 L-BFGS · 100% 保持 Top-1 排序不变" if is_zh else "eval/calibrator.py · 6-feature L-BFGS · 100% Top-1 rank-preserving"
    m4_stat = "OOF ECE 0.294 → 0.034 / 0.042"

    out_title = "校准后概率决策输出" if is_zh else "Calibrated Decision Output"
    out_line1 = "最优选项 choice · 归一化分布 p" if is_zh else "Best choice · Normalized distribution p"
    out_line2 = "返回 T(x) · 排列 TV · System 2 状态" if is_zh else "Returns T(x) · perm TV · System 2 status"

    mode_base = "base：单轮未校准基线" if is_zh else "base: Single-pass uncalibrated"
    mode_kv = "kv-debias+dyncal：01 → 02 → 04（校准与吞吐优选）" if is_zh else "kv-debias+dyncal: 01 → 02 → 04 (Fast calibrated)"
    mode_ad = "adaptive-think+dyncal：01 → 02 → 03 → 04（最高准确率）" if is_zh else "adaptive-think+dyncal: 01 → 02 → 03 → 04 (Max accuracy)"

    w, h = 960, 476
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        f'viewBox="0 0 {w} {h}" role="img" aria-label="{escape(title)}">',
        f"  <title>{escape(title)}</title>",
        "  <defs>",
        "    <style>",
        f"      text {{ font-family: {FONT_FAMILY}; }}",
        "      .num { font-variant-numeric: tabular-nums; }",
        "    </style>",
        '    <marker id="arrow-slate" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto">',
        '      <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#64748b"/>',
        "    </marker>",
        '    <marker id="arrow-green" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto">',
        '      <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#16a34a"/>',
        "    </marker>",
        '    <marker id="arrow-violet" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto">',
        '      <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#7c3aed"/>',
        "    </marker>",
        "  </defs>",
        f'  <rect x="1" y="1" width="{w - 2}" height="{h - 2}" rx="14" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.5"/>',
        text_el(26, 34, title, size=17, weight="700", fill="#0f172a"),
        text_el(26, 54, subtitle, size=11.5, weight="400", fill="#475569"),
        '  <rect x="24" y="68" width="912" height="362" rx="10" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1"/>',
    ]

    # Row 1: Input -> 01 KV -> 02 PriDe+Debias
    lines.append('  <rect x="44" y="88" width="230" height="82" rx="8" fill="#ffffff" stroke="#94a3b8" stroke-width="1.4"/>')
    lines.append(text_el(58, 110, in_title, size=12.5, weight="700", fill="#0f172a"))
    lines.append(text_el(58, 132, in_line1, size=10.5, weight="500", fill="#334155"))
    lines.append(text_el(58, 152, in_line2, size=10, weight="500", fill="#64748b"))

    lines.append('  <line x1="274" y1="129" x2="310" y2="129" stroke="#64748b" stroke-width="1.8" marker-end="url(#arrow-slate)"/>')

    lines.append('  <rect x="314" y="88" width="282" height="82" rx="8" fill="#eef2ff" stroke="#4f46e5" stroke-width="1.4"/>')
    lines.append('  <rect x="326" y="99" width="22" height="16" rx="4" fill="#4f46e5"/>')
    lines.append(text_el(337, 111, "01", size=9.5, weight="700", fill="#ffffff", anchor="middle", cls="num"))
    lines.append(text_el(354, 111, m1_title, size=12.5, weight="700", fill="#1e1b4b"))
    lines.append(text_el(326, 133, m1_sub, size=10, weight="500", fill="#4338ca"))
    lines.append(text_el(326, 153, m1_stat, size=10.5, weight="700", fill="#312e81", cls="num"))

    lines.append('  <line x1="596" y1="129" x2="632" y2="129" stroke="#64748b" stroke-width="1.8" marker-end="url(#arrow-slate)"/>')

    lines.append('  <rect x="636" y="88" width="280" height="82" rx="8" fill="#eef2ff" stroke="#4f46e5" stroke-width="1.4"/>')
    lines.append('  <rect x="648" y="99" width="22" height="16" rx="4" fill="#4f46e5"/>')
    lines.append(text_el(659, 111, "02", size=9.5, weight="700", fill="#ffffff", anchor="middle", cls="num"))
    lines.append(text_el(676, 111, m2_title, size=12.5, weight="700", fill="#1e1b4b"))
    lines.append(text_el(648, 133, m2_sub, size=10, weight="500", fill="#4338ca"))
    lines.append(text_el(648, 153, m2_stat, size=10.5, weight="700", fill="#312e81", cls="num"))

    # Clean orthogonal S-bus from 02 -> 03
    lines.append('  <path d="M 776 170 L 776 186 L 174 186 L 174 208" fill="none" stroke="#64748b" stroke-width="1.8" marker-end="url(#arrow-slate)"/>')

    # Row 2: 03 Gate -> System 1 / System 2
    lines.append('  <rect x="44" y="212" width="260" height="86" rx="8" fill="#fffbeb" stroke="#d97706" stroke-width="1.5"/>')
    lines.append('  <rect x="56" y="224" width="22" height="16" rx="4" fill="#d97706"/>')
    lines.append(text_el(67, 236, "03", size=9.5, weight="700", fill="#ffffff", anchor="middle", cls="num"))
    lines.append(text_el(84, 236, m3_title, size=12.5, weight="700", fill="#78350f"))
    lines.append(text_el(56, 259, m3_cond, size=11, weight="700", fill="#92400e", cls="num"))
    lines.append(text_el(56, 280, m3_sub, size=9.8, weight="500", fill="#b45309"))

    # Fork arrows + pills
    lines.append('  <path d="M 304 240 L 332 240 L 332 224 L 404 224" fill="none" stroke="#16a34a" stroke-width="1.8" marker-end="url(#arrow-green)"/>')
    lines.append('  <rect x="318" y="202" width="84" height="16" rx="4" fill="#dcfce7"/>')
    lines.append(text_el(360, 213.5, b_conf, size=9.2, weight="700", fill="#15803d", anchor="middle", cls="num"))

    lines.append('  <path d="M 304 270 L 332 270 L 332 286 L 404 286" fill="none" stroke="#7c3aed" stroke-width="1.8" marker-end="url(#arrow-violet)"/>')
    lines.append('  <rect x="318" y="292" width="84" height="16" rx="4" fill="#ede9fe"/>')
    lines.append(text_el(360, 303.5, b_unc, size=9.2, weight="700", fill="#6d28d9", anchor="middle", cls="num"))

    # System 1 & System 2 boxes
    lines.append('  <rect x="408" y="200" width="504" height="48" rx="8" fill="#f0fdf4" stroke="#16a34a" stroke-width="1.4"/>')
    lines.append(text_el(424, 220, s1_title, size=12, weight="700", fill="#14532d"))
    lines.append(text_el(424, 237, s1_sub, size=10, weight="500", fill="#166534"))

    lines.append('  <rect x="408" y="260" width="504" height="52" rx="8" fill="#f5f3ff" stroke="#7c3aed" stroke-width="1.4"/>')
    lines.append(text_el(424, 281, s2_title, size=12, weight="700", fill="#2e1065"))
    lines.append(text_el(424, 299, s2_sub, size=10, weight="500", fill="#5b21b6"))

    # Merge bus from System 1 & System 2 down to Row 3 (04 DynCal)
    lines.append('  <path d="M 912 224 L 924 224 L 924 323 L 280 323 L 280 332" fill="none" stroke="#64748b" stroke-width="1.8" marker-end="url(#arrow-slate)"/>')
    lines.append('  <line x1="660" y1="312" x2="660" y2="323" stroke="#7c3aed" stroke-width="1.8"/>')

    # Row 3: 04 DynCal -> Calibrated Output
    lines.append('  <rect x="44" y="336" width="472" height="78" rx="8" fill="#ecfdf5" stroke="#059669" stroke-width="1.5"/>')
    lines.append('  <rect x="56" y="348" width="22" height="16" rx="4" fill="#059669"/>')
    lines.append(text_el(67, 360, "04", size=9.5, weight="700", fill="#ffffff", anchor="middle", cls="num"))
    lines.append(text_el(84, 360, m4_title, size=12.5, weight="700", fill="#064e3b"))
    lines.append(text_el(56, 381, m4_sub, size=10, weight="500", fill="#047857"))
    lines.append(text_el(56, 400, m4_stat, size=10.5, weight="700", fill="#065f46", cls="num"))

    lines.append('  <line x1="516" y1="375" x2="552" y2="375" stroke="#059669" stroke-width="2.0" marker-end="url(#arrow-green)"/>')

    lines.append('  <rect x="556" y="336" width="360" height="78" rx="8" fill="#15803d" stroke="#15803d" stroke-width="1.5"/>')
    lines.append(text_el(574, 360, out_title, size=13, weight="700", fill="#ffffff"))
    lines.append(text_el(574, 381, out_line1, size=10.5, weight="600", fill="#dcfce7"))
    lines.append(text_el(574, 400, out_line2, size=10, weight="500", fill="#bbf7d0"))

    # Bottom Mode Mapping Strip
    lines.append('  <rect x="24" y="440" width="228" height="22" rx="6" fill="#f1f5f9" stroke="#cbd5e1" stroke-width="1"/>')
    lines.append(text_el(138, 454.5, mode_base, size=9.8, weight="600", fill="#334155", anchor="middle"))

    lines.append('  <rect x="262" y="440" width="326" height="22" rx="6" fill="#ecfdf5" stroke="#86efac" stroke-width="1"/>')
    lines.append(text_el(425, 454.5, mode_kv, size=9.8, weight="700", fill="#166534", anchor="middle"))

    lines.append('  <rect x="598" y="440" width="338" height="22" rx="6" fill="#f5f3ff" stroke="#c4b5fd" stroke-width="1"/>')
    lines.append(text_el(767, 454.5, mode_ad, size=9.8, weight="700", fill="#5b21b6", anchor="middle"))

    lines.extend(svg_footer())
    return "\n".join(lines) + "\n"


def main() -> None:
    data = load_report()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    outputs = {
        OUT_DIR / "openjev-ablation-en.svg": build_ablation_svg(data, "en"),
        OUT_DIR / "openjev-ablation-zh.svg": build_ablation_svg(data, "zh"),
        OUT_DIR / "openjev-competitors-en.svg": build_competitors_svg(data, "en"),
        OUT_DIR / "openjev-competitors-zh.svg": build_competitors_svg(data, "zh"),
        OUT_DIR / "openjev-architecture-en.svg": build_architecture_svg("en"),
        OUT_DIR / "openjev-architecture-zh.svg": build_architecture_svg("zh"),
    }
    for path, content in outputs.items():
        path.write_text(content, encoding="utf-8")
        # Validate strict XML well-formedness
        ET.parse(path)
        print(f"Generated & XML-validated: {path}")


if __name__ == "__main__":
    main()
