"""Generate publication-grade SVG charts directly from saved benchmark results."""

import csv
import html
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
ASSETS_DIR = ROOT / "assets"

FONT_STACK = (
    '-apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, '
    "Helvetica, Arial, sans-serif"
)

COLORS = {
    "bg": "#ffffff",
    "border": "#e5e7eb",
    "title": "#111827",
    "subtitle": "#4b5563",
    "text": "#374151",
    "muted": "#6b7280",
    "grid": "#f3f4f6",
    "axis": "#d1d5db",
    "navy": "#1e3a5f",
    "teal": "#0f766e",
    "teal_soft": "#ecfdf5",
    "teal_border": "#a7f3d0",
    "blue": "#2563eb",
    "indigo": "#4f46e5",
    "amber": "#d97706",
    "amber_soft": "#fffbeb",
    "red": "#dc2626",
    "red_soft": "#fef2f2",
    "slate": "#94a3b8",
    "band": "#f9fafb",
}

SUBTYPE_ORDER = (
    ("same", "compound_edit_same"),
    ("same", "grammar_paraphrase"),
    ("same", "grammar_with_edits"),
    ("same", "lexical_paraphrase"),
    ("same", "lexical_vs_complement_same"),
    ("same", "one_sided_edit_same"),
    ("near", "close_grammar_or_role_contrast"),
    ("near", "compound_edit_split"),
    ("near", "one_sided_edit_distinct"),
    ("near", "polysemy_distinct"),
    ("near", "same_form_diff_function"),
    ("near", "synonym_distinct"),
    ("far", "far_description_only"),
    ("far", "far_with_edits"),
)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, strict=True))


def esc(value):
    return html.escape(str(value), quote=True)


def svg_header(width, height, aria_label):
    return [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
            f'width="{width}" height="{height}" role="img" aria-label="{esc(aria_label)}" '
            f'font-family="{esc(FONT_STACK)}">'
        ),
        (
            f'<rect x="1" y="1" width="{width - 2}" height="{height - 2}" '
            f'rx="14" fill="{COLORS["bg"]}" stroke="{COLORS["border"]}" stroke-width="1.5"/>'
        ),
    ]


def svg_text(x, y, text, size=12, weight=400, fill=None, anchor="start", extra=""):
    color = fill or COLORS["text"]
    attrs = f' {extra}' if extra else ""
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" '
        f'fill="{color}" text-anchor="{anchor}"{attrs}>{esc(text)}</text>'
    )


def compute_binary_metrics(rows, predicate):
    tp = tn = fp = fn = 0
    for row in rows:
        truth = row["expected"] == "merge"
        pred = predicate(row)
        if truth and pred:
            tp += 1
        elif not truth and not pred:
            tn += 1
        elif not truth and pred:
            fp += 1
        else:
            fn += 1
    total = tp + tn + fp + fn
    acc = (tp + tn) / total if total else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    return {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "fp": fp,
        "fn": fn,
    }


def load_data():
    summary = read_json(RESULTS_DIR / "summary.json")
    raw_results = read_csv(RESULTS_DIR / "results.csv")
    for row in raw_results:
        row["cosineSimilarity"] = float(row["cosineSimilarity"])
        row["decisionScore"] = float(row["decisionScore"])
    subtypes_csv = read_csv(RESULTS_DIR / "subtypes.csv")
    grid_csv = read_csv(RESULTS_DIR / "threshold-grid.csv")
    for row in grid_csv:
        for field in (
            "embeddingThreshold",
            "decisionThreshold",
            "accuracy",
            "precision",
            "recall",
            "f1",
            "passRate",
            "estimatedHybridCostPer1kUsd",
        ):
            row[field] = float(row[field])
        row["fp"] = int(row["fp"])
        row["fn"] = int(row["fn"])
    return summary, raw_results, subtypes_csv, grid_csv


def build_architecture_comparison_svg(summary, grid_csv):
    width, height = 960, 440
    lines = svg_header(
        width,
        height,
        "Four-way architecture comparison: accuracy, precision, recall, false positives, and cost per 1,000 pairs",
    )

    grid_lookup = {
        (row["embeddingThreshold"], row["decisionThreshold"]): row
        for row in grid_csv
    }
    methods = summary["methods"]
    hybrid_070 = grid_lookup[(0.68, 0.70)]

    entries = [
        ("Vector", "@ 0.68", methods["vector_only_068"], methods["vector_only_068"]["costPer1kUsd"]),
        ("Vector", "@ 0.80", methods["vector_only_best_f1"], methods["vector_only_best_f1"]["costPer1kUsd"]),
        ("Flash Lite", "LLM only", methods["flash_lite_only"], methods["flash_lite_only"]["costPer1kUsd"]),
        ("Decision", "@ 0.90", methods["decision_only_090"], methods["decision_only_090"]["costPer1kUsd"]),
        ("Hybrid", "0.68 / 0.90", methods["linjoy_hybrid_068_090"], methods["linjoy_hybrid_068_090"]["costPer1kUsd"]),
        ("Hybrid", "0.68 / 0.70", hybrid_070, hybrid_070["estimatedHybridCostPer1kUsd"]),
    ]

    # Header
    lines.append(svg_text(30, 36, "Architecture Comparison (2,300 Multilingual Pairs)", size=18, weight=700, fill=COLORS["title"]))
    lines.append(svg_text(30, 56, "Quality metrics (left) vs. false-merge safety and API cost per 1,000 pairs (right, linear bars)", size=12, fill=COLORS["subtitle"]))

    # Left panel: grouped bars (Accuracy, Precision, Recall)
    px, py, pw, ph = 58, 120, 466, 224
    lines.append(svg_text(px, 86, "Accuracy, Precision & Recall (%)", size=13, weight=600, fill=COLORS["title"]))

    # Legend for left panel
    legend_items = [
        ("Accuracy", COLORS["navy"]),
        ("Precision", COLORS["teal"]),
        ("Recall", COLORS["blue"]),
    ]
    lx = px
    for label, color in legend_items:
        lines.append(f'<rect x="{lx}" y="97" width="11" height="11" rx="2.5" fill="{color}"/>')
        lines.append(svg_text(lx + 16, 107, label, size=11, weight=500, fill=COLORS["subtitle"]))
        lx += 86

    # Horizontal grid lines (0..100%)
    for tick in (0, 20, 40, 60, 80, 100):
        gy = py + ph - (tick / 100.0) * ph
        stroke = COLORS["axis"] if tick == 0 else COLORS["grid"]
        lines.append(f'<line x1="{px}" y1="{gy:.1f}" x2="{px + pw}" y2="{gy:.1f}" stroke="{stroke}" stroke-width="1"/>')
        lines.append(svg_text(px - 8, gy + 4, f"{tick}%", size=10.5, fill=COLORS["muted"], anchor="end"))

    group_w = pw / len(entries)
    bar_w = 16
    bar_gap = 4
    total_bars_w = 3 * bar_w + 2 * bar_gap

    for idx, (label1, label2, stats, _) in enumerate(entries):
        cx = px + (idx + 0.5) * group_w
        start_x = cx - total_bars_w / 2
        if idx >= 4:
            # Subtle highlight behind hybrid columns
            lines.append(
                f'<rect x="{cx - group_w * 0.44:.1f}" y="{py - 4}" '
                f'width="{group_w * 0.88:.1f}" height="{ph + 4}" rx="6" '
                f'fill="{COLORS["teal_soft"]}" opacity="0.55"/>'
            )

        values = [
            (stats["accuracy"], COLORS["navy"]),
            (stats["precision"], COLORS["teal"]),
            (stats["recall"], COLORS["blue"]),
        ]
        for b_idx, (val, color) in enumerate(values):
            bh = val * ph
            bx = start_x + b_idx * (bar_w + bar_gap)
            by = py + ph - bh
            lines.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w}" height="{bh:.1f}" rx="2.5" fill="{color}"/>')

        lines.append(svg_text(cx, py + ph + 18, label1, size=10.5, weight=600, fill=COLORS["title"], anchor="middle"))
        lines.append(svg_text(cx, py + ph + 32, label2, size=10, fill=COLORS["muted"], anchor="middle"))

    # Divider between panels
    lines.append(f'<line x1="546" y1="78" x2="546" y2="394" stroke="{COLORS["border"]}" stroke-width="1"/>')

    # Right panel: Horizontal False Positives + Cost/1K table
    rx = 566
    lines.append(svg_text(rx, 86, "False Positives (FP) & Cost / 1K Pairs", size=13, weight=600, fill=COLORS["title"]))
    lines.append(svg_text(rx, 107, "Method", size=10.5, weight=600, fill=COLORS["muted"]))
    lines.append(svg_text(672, 107, "False merges (FP)", size=10.5, weight=600, fill=COLORS["muted"]))
    lines.append(svg_text(930, 107, "USD / 1K", size=10.5, weight=600, fill=COLORS["muted"], anchor="end"))
    lines.append(f'<line x1="{rx}" y1="116" x2="930" y2="116" stroke="{COLORS["axis"]}" stroke-width="1"/>')

    max_fp = max(stats["fp"] for _, _, stats, _ in entries)
    max_cost = max(cost for _, _, _, cost in entries)
    fp_bar_x = 672
    fp_bar_max_w = 132
    cost_bar_x = 856
    cost_bar_max_w = 74

    row_top = 128
    row_step = 41
    for idx, (label1, label2, stats, cost_1k) in enumerate(entries):
        ry = row_top + idx * row_step
        fp = stats["fp"]

        if idx >= 4:
            lines.append(
                f'<rect x="{rx - 4}" y="{ry - 4}" width="372" height="35" rx="6" '
                f'fill="{COLORS["teal_soft"]}" opacity="0.7"/>'
            )

        lines.append(svg_text(rx, ry + 11, label1, size=11, weight=600, fill=COLORS["title"]))
        lines.append(svg_text(rx, ry + 24, label2, size=9.8, fill=COLORS["muted"]))

        # FP horizontal bar or zero-FP pill badge
        if fp == 0:
            lines.append(
                f'<rect x="{fp_bar_x}" y="{ry + 4}" width="52" height="19" rx="9.5" '
                f'fill="{COLORS["teal_soft"]}" stroke="{COLORS["teal_border"]}" stroke-width="1"/>'
            )
            lines.append(svg_text(fp_bar_x + 26, ry + 17.2, "0 FP", size=10.5, weight=700, fill=COLORS["teal"], anchor="middle"))
        else:
            bar_color = COLORS["amber"] if "Flash" in label1 else COLORS["red"]
            bw = max(6.0, (fp / max_fp) * fp_bar_max_w)
            lines.append(f'<rect x="{fp_bar_x}" y="{ry + 6}" width="{bw:.1f}" height="14" rx="3" fill="{bar_color}"/>')
            lines.append(svg_text(fp_bar_x + bw + 6, ry + 17, f"{fp} FP", size=10.5, weight=600, fill=bar_color))

        # Cost text + subtle mini bar beneath
        lines.append(svg_text(930, ry + 15, f"${cost_1k:.3f}", size=11, weight=600, fill=COLORS["title"], anchor="end"))
        cbw = max(4.0, (cost_1k / max_cost) * cost_bar_max_w)
        c_color = COLORS["amber"] if "Flash" in label1 else (COLORS["teal"] if cost_1k < 0.03 else COLORS["slate"])
        lines.append(f'<rect x="{cost_bar_x}" y="{ry + 21}" width="{cost_bar_max_w}" height="4" rx="2" fill="{COLORS["grid"]}"/>')
        lines.append(f'<rect x="{cost_bar_x}" y="{ry + 21}" width="{cbw:.1f}" height="4" rx="2" fill="{c_color}"/>')

        if idx < len(entries) - 1 and idx != 3:
            lines.append(f'<line x1="{rx}" y1="{ry + 34}" x2="930" y2="{ry + 34}" stroke="{COLORS["grid"]}" stroke-width="1"/>')

    # Footer note
    lines.append(
        svg_text(
            30,
            height - 20,
            "Source: results/summary.json & results/threshold-grid.csv. Hybrid cost shown per-pair without index reuse; indexed production saves >99% vs. exhaustive Decision-Only.",
            size=10,
            fill=COLORS["muted"],
        )
    )
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def build_subtype_breakdown_svg(raw_results, subtypes_csv):
    width, height = 1020, 650
    lines = svg_header(
        width,
        height,
        "Accuracy across all 14 subtypes grouped by same, near hard negatives, and far negatives",
    )

    # Index CSV values for primary methods
    csv_acc = {}
    for row in subtypes_csv:
        csv_acc[(row["subtype"], row["method"])] = float(row["accuracy"])

    # Compute Hybrid 0.68/0.70 directly from pair-level scores
    by_subtype = defaultdict(list)
    for row in raw_results:
        by_subtype[row["subtype"]].append(row)

    hybrid_070_acc = {}
    for subtype, subset in by_subtype.items():
        stats = compute_binary_metrics(
            subset,
            lambda r: r["cosineSimilarity"] >= 0.68 and r["decisionScore"] >= 0.70,
        )
        hybrid_070_acc[subtype] = stats["accuracy"]

    # Header
    lines.append(svg_text(30, 36, "Subtype Accuracy Breakdown (All 14 Subtypes)", size=18, weight=700, fill=COLORS["title"]))
    lines.append(svg_text(30, 56, "Positive subtypes measure recall (errors = FN); negative subtypes measure specificity (errors = FP)", size=12, fill=COLORS["subtitle"]))

    # Legend
    series = [
        ("Vector @ 0.68", COLORS["slate"]),
        ("Flash Lite", COLORS["amber"]),
        ("Hybrid 0.68 / 0.90", COLORS["blue"]),
        ("Hybrid 0.68 / 0.70", COLORS["teal"]),
    ]
    lx = 30
    for label, color in series:
        lines.append(f'<rect x="{lx}" y="71" width="12" height="8" rx="2" fill="{color}"/>')
        lines.append(svg_text(lx + 17, 79, label, size=11, weight=500, fill=COLORS["subtitle"]))
        lx += 135

    chart_x = 278
    chart_w = 472
    y_cursor = 104

    # X-axis ticks at top of chart body
    for tick in (0, 25, 50, 75, 100):
        tx = chart_x + (tick / 100.0) * chart_w
        lines.append(svg_text(tx, y_cursor - 6, f"{tick}%", size=10, fill=COLORS["muted"], anchor="middle"))

    group_labels = {
        "same": "SAME — Equivalent pairs (6 subtypes, error = missed merge / FN)",
        "near": "NEAR — Hard negatives (6 subtypes, error = false merge / FP)",
        "far": "FAR — Easy negatives (2 subtypes, error = false merge / FP)",
    }

    annotations = {
        "compound_edit_split": ("Flash Lite 72.5% (38 FP) vs Hybrid 100%", COLORS["amber"]),
        "polysemy_distinct": ("Vector 0.0% (138 FP) vs Hybrid 100%", COLORS["red"]),
        "same_form_diff_function": ("Vector 3.5% (222 FP) vs Hybrid 100%", COLORS["red"]),
        "synonym_distinct": ("Vector 0.5% (183 FP) vs Hybrid 100%", COLORS["red"]),
        "one_sided_edit_same": ("Hybrid: 76.1% → 89.1% at 0.70", COLORS["teal"]),
        "grammar_paraphrase": ("Hybrid: 81.5% → 96.2% at 0.70", COLORS["teal"]),
    }

    current_group = None
    row_height = 31
    bar_h = 5.0
    bar_gap = 1.4

    # Collect vertical grid bounds after computing positions
    grid_top = y_cursor
    row_positions = []

    for cat, subtype in SUBTYPE_ORDER:
        if cat != current_group:
            if current_group is not None:
                y_cursor += 8
            lines.append(
                f'<rect x="26" y="{y_cursor}" width="{width - 52}" height="21" rx="4" fill="{COLORS["band"]}"/>'
            )
            badge_color = COLORS["blue"] if cat == "same" else (COLORS["red"] if cat == "near" else COLORS["muted"])
            lines.append(f'<rect x="26" y="{y_cursor}" width="4" height="21" rx="2" fill="{badge_color}"/>')
            lines.append(svg_text(38, y_cursor + 14.2, group_labels[cat], size=10.5, weight=700, fill=COLORS["title"]))
            y_cursor += 25
            current_group = cat

        row_positions.append((cat, subtype, y_cursor))
        y_cursor += row_height

    grid_bottom = y_cursor - 2

    # Vertical gridlines drawn behind bars
    for tick in (0, 25, 50, 75, 100):
        tx = chart_x + (tick / 100.0) * chart_w
        stroke = COLORS["axis"] if tick in (0, 100) else COLORS["grid"]
        sw = "1.2" if tick == 100 else "1"
        lines.append(f'<line x1="{tx:.1f}" y1="{grid_top}" x2="{tx:.1f}" y2="{grid_bottom}" stroke="{stroke}" stroke-width="{sw}"/>')

    # Highlight 100% line for negative bands
    for cat, subtype, ry in row_positions:
        count = len(by_subtype[subtype])
        label_text = f"{subtype}"
        lines.append(svg_text(chart_x - 36, ry + 17, label_text, size=10.5, weight=500, fill=COLORS["title"], anchor="end"))
        lines.append(svg_text(chart_x - 8, ry + 17, f"n={count}", size=9.2, fill=COLORS["muted"], anchor="end"))

        values = [
            (csv_acc[(subtype, "vector_only_068")], COLORS["slate"]),
            (csv_acc[(subtype, "flash_lite_only")], COLORS["amber"]),
            (csv_acc[(subtype, "linjoy_hybrid_068_090")], COLORS["blue"]),
            (hybrid_070_acc[subtype], COLORS["teal"]),
        ]
        top_offset = ry + (row_height - (4 * bar_h + 3 * bar_gap)) / 2
        for b_idx, (val, color) in enumerate(values):
            by = top_offset + b_idx * (bar_h + bar_gap)
            bw = max(2.0, val * chart_w)
            lines.append(f'<rect x="{chart_x}" y="{by:.1f}" width="{bw:.1f}" height="{bar_h:.1f}" rx="1.8" fill="{color}"/>')

        if subtype in annotations:
            note, note_color = annotations[subtype]
            lines.append(svg_text(chart_x + chart_w + 12, ry + 17, note, size=9.4, weight=600, fill=note_color))
        elif cat in ("near", "far"):
            lines.append(svg_text(chart_x + chart_w + 12, ry + 17, "Hybrid 100.0% (0 FP)", size=9.4, weight=500, fill=COLORS["teal"]))

        lines.append(f'<line x1="28" y1="{ry + row_height - 1}" x2="{chart_x + chart_w}" y2="{ry + row_height - 1}" stroke="{COLORS["grid"]}" stroke-width="0.7"/>')

    # Bottom X-axis ticks
    for tick in (0, 25, 50, 75, 100):
        tx = chart_x + (tick / 100.0) * chart_w
        lines.append(svg_text(tx, grid_bottom + 14, f"{tick}%", size=10, fill=COLORS["muted"], anchor="middle"))

    lines.append(
        svg_text(
            30,
            height - 18,
            "Source: results/subtypes.csv & results/results.csv. Both Hybrid settings maintain 100.00% accuracy (0 false merges) on all 8 negative subtypes.",
            size=10,
            fill=COLORS["muted"],
        )
    )
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def build_threshold_tradeoff_svg(grid_csv):
    width, height = 920, 440
    lines = svg_header(
        width,
        height,
        "Hybrid threshold trade-off curve at fixed embedding gate 0.68 across Decision cutoffs 0.95 to 0.70",
    )

    cutoffs = [0.95, 0.90, 0.85, 0.80, 0.75, 0.70]
    grid_lookup = {
        (row["embeddingThreshold"], row["decisionThreshold"]): row
        for row in grid_csv
    }
    points = [grid_lookup[(0.68, cutoff)] for cutoff in cutoffs]

    lines.append(svg_text(30, 36, "Threshold Trade-off at Fixed Embedding Gate (0.68)", size=18, weight=700, fill=COLORS["title"]))
    lines.append(svg_text(30, 56, "Relaxing Decision cutoff from 0.95 to 0.70 raises recall and F1 while holding Precision at 100.00% (0 FP)", size=12, fill=COLORS["subtitle"]))

    px, py, pw, ph = 66, 114, 790, 232
    y_min, y_max = 70.0, 102.0

    def x_pos(idx):
        return px + (idx / (len(cutoffs) - 1)) * pw

    def y_pos(pct):
        return py + ph - ((pct - y_min) / (y_max - y_min)) * ph

    # Legend
    legend = [
        ("Precision (flat 100%)", COLORS["teal"]),
        ("Accuracy", COLORS["navy"]),
        ("F1 Score", COLORS["indigo"]),
        ("Recall", COLORS["blue"]),
    ]
    lx = px
    for label, color in legend:
        lines.append(f'<line x1="{lx}" y1="88" x2="{lx + 20}" y2="88" stroke="{color}" stroke-width="2.8" stroke-linecap="round"/>')
        lines.append(f'<circle cx="{lx + 10}" cy="88" r="3.2" fill="{color}"/>')
        lines.append(svg_text(lx + 26, 92, label, size=11, weight=500, fill=COLORS["subtitle"]))
        lx += 140 if "Precision" not in label else 168

    # Horizontal gridlines
    for tick in (70, 75, 80, 85, 90, 95, 100):
        gy = y_pos(tick)
        stroke = COLORS["axis"] if tick == 70 else COLORS["grid"]
        lines.append(f'<line x1="{px}" y1="{gy:.1f}" x2="{px + pw}" y2="{gy:.1f}" stroke="{stroke}" stroke-width="1"/>')
        lines.append(svg_text(px - 10, gy + 4, f"{tick}%", size=10.5, fill=COLORS["muted"], anchor="end"))

    # Highlight vertical guides for annotated operating points
    guide_specs = (
        (1, "0.90", COLORS["navy"]),
        (2, "0.85", COLORS["indigo"]),
        (5, "0.70", COLORS["teal"]),
    )
    for idx, _, color in guide_specs:
        gx = x_pos(idx)
        lines.append(f'<line x1="{gx:.1f}" y1="{py}" x2="{gx:.1f}" y2="{py + ph}" stroke="{color}" stroke-width="1.2" stroke-dasharray="4 4" opacity="0.45"/>')

    # Draw lines and markers
    curves = [
        ("precision", COLORS["teal"], "solid"),
        ("accuracy", COLORS["navy"], "solid"),
        ("f1", COLORS["indigo"], "solid"),
        ("recall", COLORS["blue"], "solid"),
    ]
    for field, color, _ in curves:
        coords = [(x_pos(i), y_pos(pt[field] * 100.0)) for i, pt in enumerate(points)]
        path_d = " ".join(
            f"{'M' if i == 0 else 'L'} {cx:.1f} {cy:.1f}"
            for i, (cx, cy) in enumerate(coords)
        )
        lines.append(f'<path d="{path_d}" fill="none" stroke="{color}" stroke-width="2.6" stroke-linejoin="round" stroke-linecap="round"/>')
        for cx, cy in coords:
            lines.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4" fill="#ffffff" stroke="{color}" stroke-width="2.2"/>')

    # X-axis labels
    for i, cutoff in enumerate(cutoffs):
        cx = x_pos(i)
        lines.append(svg_text(cx, py + ph + 20, f"{cutoff:.2f}", size=11.5, weight=600, fill=COLORS["title"], anchor="middle"))
    lines.append(svg_text(px + pw / 2, py + ph + 40, "Decision Threshold (fixed embedding gate = 0.68)", size=11.5, weight=500, fill=COLORS["subtitle"], anchor="middle"))

    # Callout boxes placed strictly in open chart whitespace (no overlapping lines!)
    callouts = [
        {
            "anchor_x": x_pos(1),
            "anchor_y": y_pos(points[1]["recall"] * 100.0),
            "box_x": x_pos(1) - 128,
            "box_y": y_pos(81.0),
            "box_w": 176,
            "box_h": 42,
            "title": "0.90 · Production conservative",
            "detail": f"F1 {points[1]['f1']:.2%} · {points[1]['fn']} FN · 0 FP",
            "color": COLORS["navy"],
            "bg": "#f8fafc",
            "border": "#cbd5e1",
        },
        {
            "anchor_x": x_pos(2),
            "anchor_y": y_pos(points[2]["recall"] * 100.0),
            "box_x": x_pos(2) - 4,
            "box_y": y_pos(78.2),
            "box_w": 186,
            "box_h": 42,
            "title": "0.85 · Next candidate (−33.6% FN)",
            "detail": f"F1 {points[2]['f1']:.2%} · {points[2]['fn']} FN · 0 FP",
            "color": COLORS["indigo"],
            "bg": "#eef2ff",
            "border": "#c7d2fe",
        },
        {
            "anchor_x": x_pos(5),
            "anchor_y": y_pos(points[5]["recall"] * 100.0),
            "box_x": x_pos(5) - 184,
            "box_y": y_pos(84.2),
            "box_w": 184,
            "box_h": 42,
            "title": "0.70 · CV-validated peak F1",
            "detail": f"F1 {points[5]['f1']:.2%} · {points[5]['fn']} FN · 0 FP",
            "color": COLORS["teal"],
            "bg": COLORS["teal_soft"],
            "border": COLORS["teal_border"],
        },
    ]

    for c in callouts:
        target_x = min(max(c["anchor_x"], c["box_x"] + 12), c["box_x"] + c["box_w"] - 12)
        lines.append(
            f'<line x1="{c["anchor_x"]:.1f}" y1="{c["anchor_y"]:.1f}" '
            f'x2="{target_x:.1f}" y2="{c["box_y"]:.1f}" '
            f'stroke="{c["color"]}" stroke-width="1.2" opacity="0.7"/>'
        )
        lines.append(
            f'<rect x="{c["box_x"]:.1f}" y="{c["box_y"]:.1f}" '
            f'width="{c["box_w"]}" height="{c["box_h"]}" rx="7" '
            f'fill="{c["bg"]}" stroke="{c["border"]}" stroke-width="1.2"/>'
        )
        lines.append(svg_text(c["box_x"] + 10, c["box_y"] + 17, c["title"], size=10.2, weight=700, fill=c["color"]))
        lines.append(svg_text(c["box_x"] + 10, c["box_y"] + 33, c["detail"], size=9.8, fill=COLORS["text"]))

    # Footer
    lines.append(
        svg_text(
            30,
            height - 18,
            "Source: results/threshold-grid.csv. Pass rate (77.48%) and estimated cost ($0.026/1K) remain constant; max negative Decision score is 0.5331.",
            size=10,
            fill=COLORS["muted"],
        )
    )
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def main():
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    summary, raw_results, subtypes_csv, grid_csv = load_data()

    charts = {
        "architecture-comparison.svg": build_architecture_comparison_svg(summary, grid_csv),
        "subtype-breakdown.svg": build_subtype_breakdown_svg(raw_results, subtypes_csv),
        "threshold-tradeoff.svg": build_threshold_tradeoff_svg(grid_csv),
    }

    for filename, content in charts.items():
        target = ASSETS_DIR / filename
        target.write_text(content, encoding="utf-8")
        print(f"Generated {target.relative_to(ROOT)} ({len(content.encode('utf-8')):,} bytes)")


if __name__ == "__main__":
    main()
