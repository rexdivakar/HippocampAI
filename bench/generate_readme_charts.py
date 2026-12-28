"""Generate deterministic SVG benchmark charts for the GitHub README.

All values are read from published EvalReport metrics artifacts; no synthetic
or hand-typed benchmark results are embedded. Charts preserve fairness-track
and protocol labels so controlled baselines and native-engine measurements are
never presented as a merged leaderboard.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional

WIDTH = 960
PAD_X = 56
PAD_TOP = 78
PAD_BOTTOM = 76
COLORS = {
    "bg": "#ffffff",
    "panel": "#f6f8fa",
    "border": "#d0d7de",
    "text": "#1f2328",
    "muted": "#57606a",
    "pass": "#1a7f37",
    "fail": "#cf222e",
    "neutral": "#0969da",
    "target": "#8250df",
    "grid": "#d8dee4",
}


def _load(path: Path) -> Optional[dict[str, Any]]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def _latest_engine_dir(root: Path) -> Path:
    for name in ("phase60-certification", "phase46-60-certification", "phase38-certification"):
        candidate = root / "docs" / "benchmarks" / name
        if (candidate / "longmemeval_full_engine_metrics.json").is_file():
            return candidate
    raise SystemExit("No engine metrics artifacts found under docs/benchmarks/")


def _overall(report: Optional[dict[str, Any]]) -> dict[str, Any]:
    if not report:
        return {}
    overall = report.get("overall")
    return overall if isinstance(overall, dict) else {}


def _metric(report: Optional[dict[str, Any]], key: str, fallback: Any = None) -> Optional[float]:
    overall = _overall(report)
    value = overall.get(key)
    if value is None and report:
        value = ((report.get("by_category") or {}).get("multi_hop") or {}).get(key)
    if value is None:
        value = fallback
    return float(value) if isinstance(value, (int, float)) else None


def _category_metric(
    report: Optional[dict[str, Any]], category: str, key: str
) -> Optional[float]:
    if not report:
        return None
    value = ((report.get("by_category") or {}).get(category) or {}).get(key)
    return float(value) if isinstance(value, (int, float)) else None


def _ingestion(report: Optional[dict[str, Any]]) -> Optional[float]:
    if not report:
        return None
    value = (report.get("ingestion") or {}).get("records_per_sec")
    return float(value) if isinstance(value, (int, float)) else None


def _esc(value: Any) -> str:
    return (
        str(value)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def _svg_header(title: str, subtitle: str, height: int) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{height}" '
        f'viewBox="0 0 {WIDTH} {height}" role="img" aria-label="{_esc(title)}">',
        f'<rect width="{WIDTH}" height="{height}" rx="14" fill="{COLORS["bg"]}" '
        f'stroke="{COLORS["border"]}"/>',
        f'<text x="{PAD_X}" y="36" font-family="Inter,Segoe UI,sans-serif" font-size="22" '
        f'font-weight="700" fill="{COLORS["text"]}">{_esc(title)}</text>',
        f'<text x="{PAD_X}" y="59" font-family="Inter,Segoe UI,sans-serif" font-size="12.5" '
        f'fill="{COLORS["muted"]}">{_esc(subtitle)}</text>',
    ]


def _target_chart(
    path: Path,
    *,
    title: str,
    subtitle: str,
    rows: Iterable[tuple[str, Optional[float], Optional[float], str]],
) -> None:
    rows = list(rows)
    height = PAD_TOP + PAD_BOTTOM + len(rows) * 44
    lines = _svg_header(title, subtitle, height)
    chart_left = PAD_X + 205
    chart_right = WIDTH - 140
    chart_width = chart_right - chart_left
    lines.append(
        f'<line x1="{chart_left}" y1="{PAD_TOP - 8}" x2="{chart_left}" y2="{height - PAD_BOTTOM + 12}" '
        f'stroke="{COLORS["grid"]}" stroke-width="1"/>'
    )
    for pct in (0, 25, 50, 75, 100):
        x = chart_left + chart_width * pct / 100.0
        lines.append(
            f'<line x1="{x:.1f}" y1="{PAD_TOP - 8}" x2="{x:.1f}" y2="{height - PAD_BOTTOM + 12}" '
            f'stroke="{COLORS["grid"]}" stroke-width="1" stroke-dasharray="3,5"/>'
        )
        lines.append(
            f'<text x="{x:.1f}" y="{height - PAD_BOTTOM + 30}" text-anchor="middle" '
            f'font-family="Inter,Segoe UI,sans-serif" font-size="11" fill="{COLORS["muted"]}">'
            f"{pct}%</text>"
        )
    for index, (label, actual, target, note) in enumerate(rows):
        y = PAD_TOP + index * 44
        text_color = COLORS["text"]
        lines.append(
            f'<text x="{PAD_X + 195}" y="{y + 16}" text-anchor="end" '
            f'font-family="Inter,Segoe UI,sans-serif" font-size="12.5" font-weight="600" '
            f'fill="{text_color}">{_esc(label)}</text>'
        )
        lines.append(
            f'<rect x="{chart_left}" y="{y + 2}" width="{chart_width}" height="20" rx="5" '
            f'fill="{COLORS["panel"]}"/>'
        )
        value = max(0.0, min(1.0, float(actual))) if actual is not None else 0.0
        passed = target is not None and actual is not None and actual >= target
        color = COLORS["pass"] if passed else COLORS["fail"]
        if target is None:
            color = COLORS["neutral"]
        bar_width = max(2.0, chart_width * value)
        lines.append(
            f'<rect x="{chart_left}" y="{y + 2}" width="{bar_width:.1f}" height="20" rx="5" '
            f'fill="{color}"/>'
        )
        if target is not None:
            tx = chart_left + chart_width * max(0.0, min(1.0, float(target)))
            lines.append(
                f'<line x1="{tx:.1f}" y1="{y - 3}" x2="{tx:.1f}" y2="{y + 27}" '
                f'stroke="{COLORS["target"]}" stroke-width="2.5"/>'
            )
            lines.append(
                f'<text x="{chart_left + chart_width + 12}" y="{y + 16}" '
                f'font-family="Inter,Segoe UI,sans-serif" font-size="12" fill="{COLORS["text"]}">'
                f"{_esc(f'{actual:.1f}%' if actual is not None else 'n/a')} "
                f"{'PASS' if passed else 'FAIL'} (target {target * 100:.0f}%)</text>"
            )
            if note:
                lines.append(
                    f'<text x="{chart_left + chart_width + 12}" y="{y + 29}" '
                    f'font-family="Inter,Segoe UI,sans-serif" font-size="10.5" '
                    f'fill="{COLORS["muted"]}">{_esc(note)}</text>'
                )
        else:
            lines.append(
                f'<text x="{chart_left + chart_width + 12}" y="{y + 16}" '
                f'font-family="Inter,Segoe UI,sans-serif" font-size="12" fill="{COLORS["text"]}">'
                f"{_esc(f'{actual:.1f}%' if actual is not None else 'n/a')} measured</text>"
            )
    lines.append(
        f'<text x="{PAD_X}" y="{height - 18}" font-family="Inter,Segoe UI,sans-serif" '
        f'font-size="11" fill="{COLORS["muted"]}">Purple marker = target. Green = target met; '
        f'red = unmet; blue = informational. Actual dataset retrieval-only adapted protocol.</text>'
    )
    lines.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _performance_chart(
    path: Path,
    *,
    title: str,
    subtitle: str,
    throughput_rows: list[tuple[str, Optional[float], float]],
    latency_rows: list[tuple[str, Optional[float], float]],
) -> None:
    height = 520
    lines = _svg_header(title, subtitle, height)
    # Two panels side by side: throughput (higher better) and P95 latency (lower better).
    panels = [
        ("Ingestion records/sec", PAD_X, throughput_rows, "rec/s", True),
        ("Retrieval P95 latency (ms)", WIDTH // 2 + 8, latency_rows, "ms", False),
    ]
    panel_width = WIDTH // 2 - PAD_X - 8
    for panel_title, left, rows, unit, higher_better in panels:
        lines.append(
            f'<rect x="{left}" y="{PAD_TOP - 4}" width="{panel_width}" height="{height - PAD_TOP - 44}" '
            f'rx="10" fill="{COLORS["panel"]}" stroke="{COLORS["border"]}"/>'
        )
        lines.append(
            f'<text x="{left + 16}" y="{PAD_TOP + 22}" font-family="Inter,Segoe UI,sans-serif" '
            f'font-size="14" font-weight="700" fill="{COLORS["text"]}">{_esc(panel_title)}</text>'
        )
        if not rows:
            continue
        max_target = max((target for _, _, target in rows), default=1.0)
        scale_max = max(
            max_target * 1.35,
            max((actual or 0.0) for _, actual, _target in rows) * 1.15,
        )
        if not higher_better:
            scale_max = max(scale_max, max_target * 1.8)
        top_y = PAD_TOP + 54
        for index, (label, actual, target) in enumerate(rows):
            y = top_y + index * 74
            lines.append(
                f'<text x="{left + 16}" y="{y + 14}" font-family="Inter,Segoe UI,sans-serif" '
                f'font-size="12.5" font-weight="600" fill="{COLORS["text"]}">{_esc(label)}</text>'
            )
            lines.append(
                f'<rect x="{left + 16}" y="{y + 22}" width="{panel_width - 32}" height="17" rx="4" '
                f'fill="{COLORS["bg"]}"/>'
            )
            passed = (
                actual is not None
                and (
                    (higher_better and actual >= target)
                    or (not higher_better and actual <= target)
                )
            )
            color = COLORS["pass"] if passed else COLORS["fail"]
            width = 0.0
            if actual is not None:
                width = (panel_width - 32) * max(0.0, min(1.0, actual / scale_max))
            lines.append(
                f'<rect x="{left + 16}" y="{y + 22}" width="{max(2.0, width):.1f}" height="17" rx="4" '
                f'fill="{color}"/>'
            )
            target_x = left + 16 + (panel_width - 32) * max(0.0, min(1.0, target / scale_max))
            lines.append(
                f'<line x1="{target_x:.1f}" y1="{y + 18}" x2="{target_x:.1f}" y2="{y + 43}" '
                f'stroke="{COLORS["target"]}" stroke-width="2.5"/>'
            )
            verdict = "PASS" if passed else "FAIL"
            actual_text = f"{actual:.1f}" if actual is not None else "n/a"
            lines.append(
                f'<text x="{left + 16}" y="{y + 57}" font-family="Inter,Segoe UI,sans-serif" '
                f'font-size="11" fill="{COLORS["muted"]}">Measured {_esc(actual_text)} {unit} · '
                f'target {"≥" if higher_better else "≤"} {target:g} {unit} · '
                f'<tspan fill="{"#1a7f37" if passed else "#cf222e"}" font-weight="700">{verdict}</tspan>'
                f"</text>"
            )
    lines.append(
        f'<text x="{PAD_X}" y="{height - 18}" font-family="Inter,Segoe UI,sans-serif" '
        f'font-size="11" fill="{COLORS["muted"]}">Actual full-dataset runs on one local host; '
        f'latency is host/device dependent and not a universal hardware guarantee.</text>'
    )
    lines.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _comparison_chart(
    path: Path,
    *,
    title: str,
    subtitle: str,
    groups: list[tuple[str, list[tuple[str, Optional[float], str]]]],
) -> None:
    height = 430
    lines = _svg_header(title, subtitle, height)
    panel_count = max(1, len(groups))
    panel_width = (WIDTH - PAD_X * 2 - 16 * (panel_count - 1)) / panel_count
    for group_index, (group_label, bars) in enumerate(groups):
        left = PAD_X + group_index * (panel_width + 16)
        lines.append(
            f'<rect x="{left:.1f}" y="{PAD_TOP - 4}" width="{panel_width:.1f}" height="{height - PAD_TOP - 44}" '
            f'rx="10" fill="{COLORS["panel"]}" stroke="{COLORS["border"]}"/>'
        )
        lines.append(
            f'<text x="{left + 14:.1f}" y="{PAD_TOP + 22}" font-family="Inter,Segoe UI,sans-serif" '
            f'font-size="13.5" font-weight="700" fill="{COLORS["text"]}">{_esc(group_label)}</text>'
        )
        max_value = max((value or 0.0) for _, value, _ in bars) or 1.0
        scale_max = max(1.0, max_value * 1.12)
        bar_area_top = PAD_TOP + 40
        bar_height = 46
        gap = 16
        for index, (label, value, color_key) in enumerate(bars):
            y = bar_area_top + index * (bar_height + gap)
            lines.append(
                f'<text x="{left + 14:.1f}" y="{y + 12}" font-family="Inter,Segoe UI,sans-serif" '
                f'font-size="11.5" fill="{COLORS["text"]}">{_esc(label)}</text>'
            )
            lines.append(
                f'<rect x="{left + 14:.1f}" y="{y + 18}" width="{panel_width - 28:.1f}" '
                f'height="{bar_height - 22}" rx="4" fill="{COLORS["bg"]}"/>'
            )
            width = (
                (panel_width - 28) * max(0.0, min(1.0, (value or 0.0) / scale_max))
                if value is not None
                else 0.0
            )
            lines.append(
                f'<rect x="{left + 14:.1f}" y="{y + 18}" width="{max(2.0, width):.1f}" '
                f'height="{bar_height - 22}" rx="4" fill="{COLORS[color_key]}"/>'
            )
            text = f"{value * 100:.1f}%" if value is not None else "n/a"
            text_x = min(left + panel_width - 18, left + 20 + max(2.0, width))
            lines.append(
                f'<text x="{text_x:.1f}" y="{y + 34}" font-family="Inter,Segoe UI,sans-serif" '
                f'font-size="11" font-weight="600" fill="{COLORS["text"]}">{_esc(text)}</text>'
            )
    lines.append(
        f'<text x="{PAD_X}" y="{height - 18}" font-family="Inter,Segoe UI,sans-serif" '
        f'font-size="10.8" fill="{COLORS["muted"]}">Tracks A/B are shown side by side for '
        f'transparency and are never merged into one leaderboard. Missing native BEIR rerun is labelled historical.</text>'
    )
    lines.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _pareto_chart(
    path: Path,
    *,
    title: str,
    subtitle: str,
    panels: list[tuple[str, float, list[tuple[str, Optional[float], Optional[float], str]]]],
) -> None:
    """Recall@5 vs P95 latency scatter with log-scaled latency axis."""
    import math

    height = 430
    lines = _svg_header(title, subtitle, height)
    panel_count = max(1, len(panels))
    panel_width = (WIDTH - PAD_X * 2 - 16 * (panel_count - 1)) / panel_count
    for panel_index, (panel_label, target_recall, points) in enumerate(panels):
        left = PAD_X + panel_index * (panel_width + 16)
        top = PAD_TOP
        plot_left = left + 58
        plot_right = left + panel_width - 22
        plot_top = top + 44
        plot_bottom = height - 86
        lines.append(
            f'<rect x="{left:.1f}" y="{top - 4}" width="{panel_width:.1f}" height="{height - PAD_TOP - 44}" '
            f'rx="10" fill="{COLORS["panel"]}" stroke="{COLORS["border"]}"/>'
        )
        lines.append(
            f'<text x="{left + 14:.1f}" y="{top + 22}" font-family="Inter,Segoe UI,sans-serif" '
            f'font-size="13.5" font-weight="700" fill="{COLORS["text"]}">{_esc(panel_label)}</text>'
        )
        lat_values = [p[1] for p in points if p[1] is not None]
        min_log = math.log10(max(1.0, min(lat_values))) if lat_values else 0.0
        max_log = math.log10(max(10.0, max(lat_values) * 1.4)) if lat_values else 2.0
        if max_log <= min_log:
            max_log = min_log + 1.0

        def x_for(latency: float) -> float:
            frac = (math.log10(max(1.0, latency)) - min_log) / (max_log - min_log)
            return plot_left + (plot_right - plot_left) * max(0.0, min(1.0, frac))

        # y axis 0-100% recall
        for tick in (0, 25, 50, 75, 100):
            y = plot_bottom - (plot_bottom - plot_top) * tick / 100.0
            lines.append(
                f'<line x1="{plot_left}" y1="{y:.1f}" x2="{plot_right}" y2="{y:.1f}" '
                f'stroke="{COLORS["grid"]}" stroke-width="1" stroke-dasharray="3,5"/>'
            )
            lines.append(
                f'<text x="{plot_left - 8}" y="{y + 4:.1f}" text-anchor="end" '
                f'font-family="Inter,Segoe UI,sans-serif" font-size="10.5" '
                f'fill="{COLORS["muted"]}">{tick}%</text>'
            )
        target_y = plot_bottom - (plot_bottom - plot_top) * target_recall
        lines.append(
            f'<line x1="{plot_left}" y1="{target_y:.1f}" x2="{plot_right}" y2="{target_y:.1f}" '
            f'stroke="{COLORS["target"]}" stroke-width="2" stroke-dasharray="5,4"/>'
        )
        lines.append(
            f'<text x="{plot_right}" y="{target_y - 6:.1f}" text-anchor="end" '
            f'font-family="Inter,Segoe UI,sans-serif" font-size="10" '
            f'fill="{COLORS["target"]}">recall target {target_recall * 100:.0f}%</text>'
        )
        for index, (label, latency, recall, color_key) in enumerate(points):
            if latency is None or recall is None:
                continue
            x = x_for(latency)
            y = plot_bottom - (plot_bottom - plot_top) * max(0.0, min(1.0, recall))
            lines.append(
                f'<circle cx="{x:.1f}" cy="{y:.1f}" r="6" fill="{COLORS[color_key]}" '
                f'stroke="{COLORS["bg"]}" stroke-width="2"/>'
            )
            label_y = y - 12 - (index % 2) * 14
            lines.append(
                f'<text x="{x:.1f}" y="{label_y:.1f}" text-anchor="middle" '
                f'font-family="Inter,Segoe UI,sans-serif" font-size="10.5" '
                f'fill="{COLORS["text"]}">{_esc(label)} '
                f'({latency:.0f}ms, {recall * 100:.1f}%)</text>'
            )
        lines.append(
            f'<text x="{(plot_left + plot_right) / 2:.1f}" y="{height - 55}" text-anchor="middle" '
            f'font-family="Inter,Segoe UI,sans-serif" font-size="10.5" fill="{COLORS["muted"]}">'
            f'P95 latency (ms, log scale) →</text>'
        )
    lines.append(
        f'<text x="{PAD_X}" y="{height - 18}" font-family="Inter,Segoe UI,sans-serif" '
        f'font-size="10.8" fill="{COLORS["muted"]}">Honest Pareto view: controlled sparse BM25 '
        f'is much faster; native HippocampAI trades latency for higher retrieval recall/evidence '
        f'and memory lifecycle features. Tracks shown separately.</text>'
    )
    lines.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--engine-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    root = args.repo_root.resolve()
    engine_dir = args.engine_dir or _latest_engine_dir(root)
    out = args.output_dir or (root / "docs" / "assets" / "charts")
    lme = _load(engine_dir / "longmemeval_full_engine_metrics.json")
    locomo = _load(engine_dir / "locomo_full_engine_metrics.json")
    stamp = datetime.fromtimestamp(
        (engine_dir / "longmemeval_full_engine_metrics.json").stat().st_mtime,
        tz=timezone.utc,
    ).strftime("%Y-%m-%d")
    commit = (((lme or {}).get("provenance") or {}).get("git") or {}).get("commit") or ""
    commit_short = str(commit)[:7] if commit else "unknown"

    _target_chart(
        out / "longmemeval-targets.svg",
        title="HippocampAI · LongMemEval-S full retrieval (500 questions)",
        subtitle=(
            f"Actual dataset · adapted retrieval-only · Track B native engine · commit {commit_short} · "
            f"artifact date {stamp}"
        ),
        rows=[
            ("Recall@5", _metric(lme, "recall_at_5"), 0.95, "required 95%"),
            ("Recall@20", _metric(lme, "recall_at_20"), 0.99, "required 99%"),
            ("Complete evidence@5", _metric(lme, "complete_evidence_coverage_at_5"), 0.90, "required 90%"),
            ("Complete session@5", _metric(lme, "complete_session_coverage_at_5"), 0.92, "required 92%"),
            (
                "Complete returned evidence@5",
                _metric(lme, "complete_returned_evidence_coverage_at_5"),
                0.90,
                "required 90%",
            ),
        ],
    )
    _target_chart(
        out / "locomo-targets.svg",
        title="HippocampAI · LoCoMo full retrieval (all 10 conversations / 1,986 QA)",
        subtitle=(
            f"Actual dataset · adapted retrieval-only · Track B native engine · commit {commit_short} · "
            f"artifact date {stamp}"
        ),
        rows=[
            ("Recall@5", _metric(locomo, "recall_at_5"), 0.75, "required 75%"),
            (
                "Multi-hop Recall@5",
                _category_metric(locomo, "multi_hop", "recall_at_5"),
                0.50,
                "required 50%",
            ),
            ("Recall@20", _metric(locomo, "recall_at_20"), None, ""),
            ("Complete evidence@5", _metric(locomo, "complete_evidence_coverage_at_5"), None, ""),
        ],
    )
    _performance_chart(
        out / "performance-targets.svg",
        title="HippocampAI · Ingestion throughput and retrieval tail latency",
        subtitle=(
            f"Actual full-dataset runs · commit {commit_short} · local disposable Qdrant/Redis · "
            f"Apple M-series host"
        ),
        throughput_rows=[
            ("LongMemEval-S session ingestion", _ingestion(lme), 100.0),
            ("LoCoMo turn ingestion", _ingestion(locomo), 250.0),
        ],
        latency_rows=[
            ("LongMemEval-S P95", _metric(lme, "latency_p95_ms"), 100.0),
            ("LoCoMo P95", _metric(locomo, "latency_p95_ms"), 50.0),
        ],
    )

    base_lme_bm25 = _load(
        root
        / "docs/benchmarks/phase26-certification/artifacts/longmemeval_full_bm25_session/report.json"
    )
    base_locomo_bm25 = _load(
        root / "docs/benchmarks/phase26-certification/artifacts/locomo_full_bm25/report.json"
    )
    base_scifact_bm25 = _load(
        root / "docs/benchmarks/phase26-certification/artifacts/beir_scifact_bm25/report.json"
    )
    base_scifact_dense = _load(
        root / "docs/benchmarks/phase26-certification/artifacts/beir_scifact_dense_qdrant/report.json"
    )
    base_scifact_hybrid = _load(
        root / "docs/benchmarks/phase26-certification/artifacts/beir_scifact_hybrid/report.json"
    )
    base_scifact_engine = _load(
        root / "docs/benchmarks/phase26-certification/artifacts/beir_scifact_hippocampai/report.json"
    )
    _comparison_chart(
        out / "engine-comparison.svg",
        title="HippocampAI vs controlled sparse/dense/hybrid baselines on actual datasets",
        subtitle=(
            "Same raw records, embeddings and queries where paired; Track A controls vs Track B native "
            "engine; tracks are separated and never combined"
        ),
        groups=[
            (
                "LongMemEval Recall@5",
                [
                    ("HippocampAI native (current)", _metric(lme, "recall_at_5"), "neutral"),
                    ("BM25 sparse control", _metric(base_lme_bm25, "recall_at_5"), "pass"),
                ],
            ),
            (
                "LoCoMo Recall@5",
                [
                    ("HippocampAI native (current)", _metric(locomo, "recall_at_5"), "neutral"),
                    ("BM25 available-text control", _metric(base_locomo_bm25, "recall_at_5"), "pass"),
                ],
            ),
            (
                "BEIR SciFact nDCG@10",
                [
                    ("HippocampAI native (Phase26)", _metric(base_scifact_engine, "ndcg_at_k"), "neutral"),
                    ("BM25 sparse control", _metric(base_scifact_bm25, "ndcg_at_k"), "pass"),
                    ("Dense Qdrant control", _metric(base_scifact_dense, "ndcg_at_k"), "pass"),
                    ("Dense+BM25 hybrid control", _metric(base_scifact_hybrid, "ndcg_at_k"), "pass"),
                ],
            ),
        ],
    )
    _pareto_chart(
        out / "recall-latency-pareto.svg",
        title="HippocampAI recall-vs-latency Pareto view on actual datasets",
        subtitle=(
            "Full adapted retrieval-only runs; higher recall is better, lower P95 latency is better; "
            "controlled BM25 is Track A, native engine is Track B"
        ),
        panels=[
            (
                "LongMemEval-S Recall@5 vs P95",
                0.95,
                [
                    ("HippocampAI", _metric(lme, "latency_p95_ms"),
                     _metric(lme, "recall_at_5"), "neutral"),
                    ("BM25 control", _metric(base_lme_bm25, "latency_p95_ms"),
                     _metric(base_lme_bm25, "recall_at_5"), "pass"),
                ],
            ),
            (
                "LoCoMo Recall@5 vs P95",
                0.75,
                [
                    ("HippocampAI", _metric(locomo, "latency_p95_ms"),
                     _metric(locomo, "recall_at_5"), "neutral"),
                    ("BM25 control", _metric(base_locomo_bm25, "latency_p95_ms"),
                     _metric(base_locomo_bm25, "recall_at_5"), "pass"),
                ],
            ),
        ],
    )
    metadata = {
        "engine_dir": str(engine_dir),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "commit": commit,
        "charts": sorted(path.name for path in out.glob("*.svg")),
        "sources": {
            "longmemeval": str(engine_dir / "longmemeval_full_engine_metrics.json"),
            "locomo": str(engine_dir / "locomo_full_engine_metrics.json"),
        },
    }
    (out / "manifest.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"Wrote README charts to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
