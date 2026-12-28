"""Publish deterministic benchmark charts from validated manifests.

Charts are generated from measured EvalReport artifacts declared in an explicit
manifest (`bench/benchmark_manifest.json`). Thresholds come from centralized
quality gates (`bench/eval/quality_gates.json`), timestamps from report
provenance (never filesystem mtimes), and output manifests contain only
repository-relative paths. Detailed charts remain on the benchmark page; the
README embeds the compact summary chart.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Sequence

WIDTH = 1040
PAD_X = 54
PAD_TOP = 82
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
FONT = "Inter,Segoe UI,Arial,sans-serif"


def _esc(value: Any) -> str:
    return (
        str(value)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def _load_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"cannot load JSON artifact {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"artifact must be a JSON object: {path}")
    return data


def _safe_repo_path(root: Path, raw: Any) -> Path:
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"manifest path must be a non-empty string: {raw!r}")
    if raw.startswith(("/", "\\")) or "://" in raw:
        raise ValueError(f"manifest paths must be repository-relative: {raw!r}")
    candidate = (root / raw).resolve()
    try:
        candidate.relative_to(root.resolve())
    except ValueError as exc:
        raise ValueError(f"manifest path escapes repository root: {raw!r}") from exc
    if not candidate.is_file():
        raise ValueError(f"manifest artifact does not exist: {raw}")
    return candidate


def load_manifest(root: Path, manifest_path: Path) -> dict[str, Any]:
    manifest = _load_json(manifest_path)
    if manifest.get("schema_version") != 1:
        raise ValueError("unsupported benchmark manifest schema_version")
    if not isinstance(manifest.get("benchmark_set"), str) or not manifest["benchmark_set"]:
        raise ValueError("manifest benchmark_set is required")
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, dict):
        raise ValueError("manifest artifacts object is required")
    resolved: dict[str, Any] = {}
    for key in ("longmemeval", "locomo", "beir_native"):
        raw = artifacts.get(key)
        resolved[key] = _safe_repo_path(root, raw)
    baselines = artifacts.get("baselines")
    historical = artifacts.get("historical_controls")
    if not isinstance(baselines, dict) or not isinstance(historical, dict):
        raise ValueError("manifest baselines/historical_controls objects are required")
    resolved["baselines"] = {
        key: _safe_repo_path(root, value) for key, value in baselines.items()
    }
    resolved["historical_controls"] = {
        key: _safe_repo_path(root, value) for key, value in historical.items()
    }
    gates_raw = manifest.get("gates", "bench/eval/quality_gates.json")
    resolved["gates"] = _safe_repo_path(root, gates_raw)
    blocked = manifest.get("blocked_comparisons", [])
    if not isinstance(blocked, list):
        raise ValueError("manifest blocked_comparisons must be a list")
    resolved["manifest"] = manifest
    return resolved


def _parse_timestamp(value: Any) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("report provenance timestamp is required")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"invalid provenance timestamp: {value!r}") from exc
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _validate_report(report: dict[str, Any], *, name: str, legacy: bool = False) -> datetime:
    provenance = report.get("provenance")
    if not isinstance(provenance, dict):
        raise ValueError(f"{name}: missing provenance")
    timestamp = _parse_timestamp(provenance.get("timestamp"))
    git = provenance.get("git") if isinstance(provenance.get("git"), dict) else {}
    if not git.get("commit"):
        raise ValueError(f"{name}: missing provenance git commit")
    if not legacy:
        if provenance.get("evaluation_class") != "full_certification":
            raise ValueError(f"{name}: artifact is not full_certification")
        if git.get("dirty") is not False:
            raise ValueError(f"{name}: artifact was not produced on a clean tree")
        if report.get("results") and not isinstance(report.get("overall"), dict):
            raise ValueError(f"{name}: missing overall metrics")
    return timestamp


def _thresholds(gates: dict[str, Any], gate_name: str) -> dict[str, dict[str, Any]]:
    for gate in gates.get("gates", []):
        if gate.get("name") == gate_name:
            return dict(gate.get("metrics") or {})
    raise ValueError(f"quality gate not found: {gate_name}")


def _threshold(gates: dict[str, Any], gate_name: str, metric: str) -> Optional[dict[str, Any]]:
    return _thresholds(gates, gate_name).get(metric)


def _perf_targets(gates: dict[str, Any], dataset: str) -> dict[str, dict[str, Any]]:
    return dict((gates.get("performance_targets") or {}).get(dataset) or {})


def _overall(report: Optional[dict[str, Any]]) -> dict[str, Any]:
    if not report:
        return {}
    value = report.get("overall")
    return value if isinstance(value, dict) else {}


def _metric(report: Optional[dict[str, Any]], key: str) -> Optional[float]:
    value = _overall(report).get(key)
    return float(value) if isinstance(value, (int, float)) else None


def _category_metric(
    report: Optional[dict[str, Any]], category: str, key: str
) -> Optional[float]:
    value = (
        ((report or {}).get("by_category") or {}).get(category) or {}
    ).get(key)
    return float(value) if isinstance(value, (int, float)) else None


def _ingestion(report: Optional[dict[str, Any]]) -> Optional[float]:
    value = ((report or {}).get("ingestion") or {}).get("records_per_sec")
    return float(value) if isinstance(value, (int, float)) else None


def _target_status(actual: Optional[float], rule: Optional[dict[str, Any]]) -> str:
    if not rule or actual is None:
        return "MEASURED"
    if "min" in rule and actual < float(rule["min"]):
        return "FAIL"
    if "max" in rule and actual > float(rule["max"]):
        return "FAIL"
    return "PASS"


def _fmt_pct(value: Optional[float]) -> str:
    return f"{value * 100:.1f}%" if value is not None else "n/a"


def _fmt_ms(value: Optional[float]) -> str:
    return f"{value:.1f} ms" if value is not None else "n/a"


def _fmt_num(value: Optional[float], suffix: str = "") -> str:
    return f"{value:.1f}{suffix}" if value is not None else "n/a"


def _rule_text(rule: Optional[dict[str, Any]], pct: bool = False) -> str:
    if not rule:
        return "—"
    if "min" in rule:
        value = float(rule["min"])
        return f"≥ {value * 100:.0f}%" if pct else f"≥ {value:g}"
    if "max" in rule:
        value = float(rule["max"])
        return f"≤ {value:g}"
    return "—"


def _svg_header(title: str, subtitle: str, height: int, width: int = WIDTH) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-label="{_esc(title)}">',
        f'<rect width="{width}" height="{height}" rx="14" fill="{COLORS["bg"]}" '
        f'stroke="{COLORS["border"]}"/>',
        f'<text x="{PAD_X}" y="34" font-family="{FONT}" font-size="21" '
        f'font-weight="700" fill="{COLORS["text"]}">{_esc(title)}</text>',
        f'<text x="{PAD_X}" y="58" font-family="{FONT}" font-size="13" '
        f'fill="{COLORS["muted"]}">{_esc(subtitle)}</text>',
    ]


def _write_svg(path: Path, lines: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _summary_chart(
    path: Path,
    *,
    title: str,
    subtitle: str,
    rows: list[dict[str, Any]],
    blocked: list[dict[str, Any]],
) -> None:
    header_height = PAD_TOP + 26
    row_height = 31
    blocked_header = 54
    blocked_line_height = 22
    height = header_height + len(rows) * row_height + blocked_header + len(blocked) * blocked_line_height + 34
    lines = _svg_header(title, subtitle, height)
    col_x = [PAD_X, PAD_X + 285, PAD_X + 465, PAD_X + 635, PAD_X + 750]
    headers = ["Benchmark / metric", "Measured", "Target", "Status", "Protocol"]
    for x, label in zip(col_x, headers):
        lines.append(
            f'<text x="{x}" y="{PAD_TOP + 16}" font-family="{FONT}" font-size="12.5" '
            f'font-weight="700" fill="{COLORS["muted"]}">{_esc(label)}</text>'
        )
    y = header_height
    for index, row in enumerate(rows):
        if index % 2 == 0:
            lines.append(
                f'<rect x="{PAD_X - 12}" y="{y - 1}" width="{WIDTH - 2 * PAD_X + 24}" '
                f'height="{row_height - 2}" rx="5" fill="{COLORS["panel"]}"/>'
            )
        color_key = {"PASS": "pass", "FAIL": "fail"}.get(row["status"], "neutral")
        lines.append(
            f'<text x="{col_x[0]}" y="{y + 20}" font-family="{FONT}" font-size="13" '
            f'font-weight="600" fill="{COLORS["text"]}">{_esc(row["label"])}</text>'
        )
        lines.append(
            f'<text x="{col_x[1]}" y="{y + 20}" font-family="{FONT}" font-size="13" '
            f'fill="{COLORS["text"]}">{_esc(row["measured"])}</text>'
        )
        lines.append(
            f'<text x="{col_x[2]}" y="{y + 20}" font-family="{FONT}" font-size="13" '
            f'fill="{COLORS["muted"]}">{_esc(row["target"])}</text>'
        )
        lines.append(
            f'<text x="{col_x[3]}" y="{y + 20}" font-family="{FONT}" font-size="12.5" '
            f'font-weight="700" fill="{COLORS[color_key]}">{_esc(row["status"])}</text>'
        )
        lines.append(
            f'<text x="{col_x[4]}" y="{y + 20}" font-family="{FONT}" font-size="12" '
            f'fill="{COLORS["muted"]}">{_esc(row["protocol"])}</text>'
        )
        y += row_height
    y += 20
    lines.append(
        f'<text x="{PAD_X}" y="{y}" font-family="{FONT}" font-size="13" font-weight="700" '
        f'fill="{COLORS["text"]}">Blocked / unmeasured comparisons (no scores claimed)</text>'
    )
    y += 22
    for item in blocked:
        text = f"{item.get('name', 'comparison')}: {item.get('status', 'BLOCKED')}"
        lines.append(
            f'<text x="{PAD_X}" y="{y}" font-family="{FONT}" font-size="12" '
            f'fill="{COLORS["muted"]}">{_esc(text)}</text>'
        )
        y += blocked_line_height
    lines.append(
        f'<text x="{PAD_X}" y="{height - 18}" font-family="{FONT}" font-size="11.5" '
        f'fill="{COLORS["muted"]}">Actual-dataset retrieval-only adapted protocol; green = target met, '
        f'red = missed, blue = informational. This is not end-to-end answer accuracy.</text>'
    )
    lines.append("</svg>")
    _write_svg(path, lines)


def _target_chart(
    path: Path,
    *,
    title: str,
    subtitle: str,
    rows: list[tuple[str, Optional[float], Optional[float], str]],
) -> None:
    height = PAD_TOP + 58 + len(rows) * 46
    lines = _svg_header(title, subtitle, height)
    chart_left = PAD_X + 220
    chart_right = WIDTH - 200
    chart_width = chart_right - chart_left
    for pct in (0, 25, 50, 75, 100):
        x = chart_left + chart_width * pct / 100.0
        lines.append(
            f'<line x1="{x:.1f}" y1="{PAD_TOP + 14}" x2="{x:.1f}" y2="{height - 52}" '
            f'stroke="{COLORS["grid"]}" stroke-width="1" stroke-dasharray="3,5"/>'
        )
        lines.append(
            f'<text x="{x:.1f}" y="{height - 32}" text-anchor="middle" font-family="{FONT}" '
            f'font-size="12" fill="{COLORS["muted"]}">{pct}%</text>'
        )
    for index, (label, actual, target, _note) in enumerate(rows):
        y = PAD_TOP + 28 + index * 46
        lines.append(
            f'<text x="{PAD_X + 208}" y="{y + 17}" text-anchor="end" font-family="{FONT}" '
            f'font-size="13.5" font-weight="600" fill="{COLORS["text"]}">{_esc(label)}</text>'
        )
        lines.append(
            f'<rect x="{chart_left}" y="{y + 3}" width="{chart_width}" height="21" rx="5" '
            f'fill="{COLORS["panel"]}"/>'
        )
        value = max(0.0, min(1.0, float(actual))) if actual is not None else 0.0
        passed = target is not None and actual is not None and actual >= target
        color = COLORS["pass"] if passed else COLORS["fail"]
        if target is None:
            color = COLORS["neutral"]
        lines.append(
            f'<rect x="{chart_left}" y="{y + 3}" width="{max(2.0, chart_width * value):.1f}" '
            f'height="21" rx="5" fill="{color}"/>'
        )
        if target is not None:
            tx = chart_left + chart_width * max(0.0, min(1.0, float(target)))
            lines.append(
                f'<line x1="{tx:.1f}" y1="{y - 3}" x2="{tx:.1f}" y2="{y + 31}" '
                f'stroke="{COLORS["target"]}" stroke-width="2.5"/>'
            )
            lines.append(
                f'<text x="{chart_right + 14}" y="{y + 17}" font-family="{FONT}" font-size="13" '
                f'fill="{COLORS["text"]}">{_esc(_fmt_pct(actual))} '
                f'{"PASS" if passed else "FAIL"} (≥ {target * 100:.0f}%)</text>'
            )
        else:
            lines.append(
                f'<text x="{chart_right + 14}" y="{y + 17}" font-family="{FONT}" font-size="13" '
                f'fill="{COLORS["text"]}">{_esc(_fmt_pct(actual))} measured</text>'
            )
    lines.append(
        f'<text x="{PAD_X}" y="{height - 14}" font-family="{FONT}" font-size="11.5" '
        f'fill="{COLORS["muted"]}">Purple marker = target; green = met; red = missed; blue = informational. '
        f'Retrieval-only adapted protocol (not answer accuracy).</text>'
    )
    lines.append("</svg>")
    _write_svg(path, lines)


def _performance_chart(
    path: Path,
    *,
    title: str,
    subtitle: str,
    throughput_rows: list[tuple[str, Optional[float], float]],
    latency_rows: list[tuple[str, Optional[float], float]],
) -> None:
    height = 420
    lines = _svg_header(title, subtitle, height)
    panels = [
        ("Ingestion (records/sec, higher is better)", PAD_X, throughput_rows, "rec/s", True),
        ("Retrieval P95 latency (ms, lower is better)", WIDTH // 2 + 10, latency_rows, "ms", False),
    ]
    panel_width = WIDTH // 2 - PAD_X - 12
    for panel_title, left, rows, unit, higher_better in panels:
        lines.append(
            f'<rect x="{left}" y="{PAD_TOP - 4}" width="{panel_width}" height="{height - PAD_TOP - 42}" '
            f'rx="10" fill="{COLORS["panel"]}" stroke="{COLORS["border"]}"/>'
        )
        lines.append(
            f'<text x="{left + 16}" y="{PAD_TOP + 20}" font-family="{FONT}" font-size="13.5" '
            f'font-weight="700" fill="{COLORS["text"]}">{_esc(panel_title)}</text>'
        )
        max_target = max((target for _, _, target in rows), default=1.0)
        scale_max = max(
            max_target * 1.45,
            max((actual or 0.0) for _, actual, _ in rows) * 1.15,
        )
        top_y = PAD_TOP + 48
        for index, (label, actual, target) in enumerate(rows):
            y = top_y + index * 82
            lines.append(
                f'<text x="{left + 16}" y="{y + 16}" font-family="{FONT}" font-size="13" '
                f'font-weight="600" fill="{COLORS["text"]}">{_esc(label)}</text>'
            )
            lines.append(
                f'<rect x="{left + 16}" y="{y + 24}" width="{panel_width - 32}" height="18" rx="4" '
                f'fill="{COLORS["bg"]}"/>'
            )
            passed = actual is not None and (
                (higher_better and actual >= target) or (not higher_better and actual <= target)
            )
            color = COLORS["pass"] if passed else COLORS["fail"]
            bar_width = 0.0
            if actual is not None:
                bar_width = (panel_width - 32) * max(0.0, min(1.0, actual / scale_max))
            lines.append(
                f'<rect x="{left + 16}" y="{y + 24}" width="{max(2.0, bar_width):.1f}" '
                f'height="18" rx="4" fill="{color}"/>'
            )
            target_x = left + 16 + (panel_width - 32) * max(0.0, min(1.0, target / scale_max))
            lines.append(
                f'<line x1="{target_x:.1f}" y1="{y + 19}" x2="{target_x:.1f}" y2="{y + 47}" '
                f'stroke="{COLORS["target"]}" stroke-width="2.5"/>'
            )
            actual_text = f"{actual:.1f}" if actual is not None else "n/a"
            lines.append(
                f'<text x="{left + 16}" y="{y + 62}" font-family="{FONT}" font-size="12" '
                f'fill="{COLORS["muted"]}">Measured {_esc(actual_text)} {unit} · target '
                f'{"≥" if higher_better else "≤"} {target:g} {unit} · '
                f'<tspan fill="{COLORS["pass"] if passed else COLORS["fail"]}" font-weight="700">'
                f'{"PASS" if passed else "FAIL"}</tspan></text>'
            )
    lines.append(
        f'<text x="{PAD_X}" y="{height - 14}" font-family="{FONT}" font-size="11.5" '
        f'fill="{COLORS["muted"]}">Actual full-dataset retrieval-only runs on one local host; latency and '
        f'throughput depend on hardware and are not universal guarantees.</text>'
    )
    lines.append("</svg>")
    _write_svg(path, lines)


def _comparison_chart(
    path: Path,
    *,
    title: str,
    subtitle: str,
    groups: list[tuple[str, list[tuple[str, Optional[float], str]]]],
) -> None:
    height = 470
    lines = _svg_header(title, subtitle, height)
    panel_count = max(1, len(groups))
    panel_width = (WIDTH - PAD_X * 2 - 16 * (panel_count - 1)) / panel_count
    for group_index, (group_label, bars) in enumerate(groups):
        left = PAD_X + group_index * (panel_width + 16)
        lines.append(
            f'<rect x="{left:.1f}" y="{PAD_TOP - 4}" width="{panel_width:.1f}" '
            f'height="{height - PAD_TOP - 70}" rx="10" fill="{COLORS["panel"]}" '
            f'stroke="{COLORS["border"]}"/>'
        )
        lines.append(
            f'<text x="{left + 14:.1f}" y="{PAD_TOP + 20}" font-family="{FONT}" '
            f'font-size="13.5" font-weight="700" fill="{COLORS["text"]}">{_esc(group_label)}</text>'
        )
        max_value = max((value or 0.0) for _, value, _ in bars) or 1.0
        scale_max = max(1.0, max_value * 1.12)
        for index, (label, value, color_key) in enumerate(bars):
            y = PAD_TOP + 40 + index * 65
            lines.append(
                f'<text x="{left + 14:.1f}" y="{y + 13}" font-family="{FONT}" font-size="12" '
                f'fill="{COLORS["text"]}">{_esc(label)}</text>'
            )
            lines.append(
                f'<rect x="{left + 14:.1f}" y="{y + 20}" width="{panel_width - 28:.1f}" '
                f'height="22" rx="4" fill="{COLORS["bg"]}"/>'
            )
            width = (
                (panel_width - 28) * max(0.0, min(1.0, (value or 0.0) / scale_max))
                if value is not None
                else 0.0
            )
            lines.append(
                f'<rect x="{left + 14:.1f}" y="{y + 20}" width="{max(2.0, width):.1f}" '
                f'height="22" rx="4" fill="{COLORS[color_key]}"/>'
            )
            text = f"{value * 100:.1f}%" if value is not None else "n/a"
            text_x = min(left + panel_width - 20, left + 22 + max(2.0, width))
            lines.append(
                f'<text x="{text_x:.1f}" y="{y + 37}" font-family="{FONT}" font-size="12" '
                f'font-weight="600" fill="{COLORS["text"]}">{_esc(text)}</text>'
            )
    lines.append(
        f'<text x="{PAD_X}" y="{height - 46}" font-family="{FONT}" font-size="11.5" '
        f'fill="{COLORS["muted"]}">Tracks A/B are shown side by side and never merged into one leaderboard. '
        f'Dense/hybrid BEIR controls are historical Phase 26 runs; native BEIR is an adapted memory-engine '
        f'protocol.</text>'
    )
    lines.append(
        f'<text x="{PAD_X}" y="{height - 24}" font-family="{FONT}" font-size="11.5" '
        f'fill="{COLORS["muted"]}">All values are retrieval-only adapted-protocol measurements, not '
        f'end-to-end answer accuracy.</text>'
    )
    lines.append("</svg>")
    _write_svg(path, lines)


def _pareto_chart(
    path: Path,
    *,
    title: str,
    subtitle: str,
    panels: list[tuple[str, float, list[tuple[str, Optional[float], Optional[float], str]]]],
) -> None:
    import math

    height = 450
    lines = _svg_header(title, subtitle, height)
    panel_count = max(1, len(panels))
    panel_width = (WIDTH - PAD_X * 2 - 16 * (panel_count - 1)) / panel_count
    for panel_index, (panel_label, target_recall, points) in enumerate(panels):
        left = PAD_X + panel_index * (panel_width + 16)
        plot_left = left + 58
        plot_right = left + panel_width - 22
        plot_top = PAD_TOP + 44
        plot_bottom = height - 86
        lines.append(
            f'<rect x="{left:.1f}" y="{PAD_TOP - 4}" width="{panel_width:.1f}" '
            f'height="{height - PAD_TOP - 60}" rx="10" fill="{COLORS["panel"]}" '
            f'stroke="{COLORS["border"]}"/>'
        )
        lines.append(
            f'<text x="{left + 14:.1f}" y="{PAD_TOP + 20}" font-family="{FONT}" font-size="13.5" '
            f'font-weight="700" fill="{COLORS["text"]}">{_esc(panel_label)}</text>'
        )
        lat_values = [p[1] for p in points if p[1] is not None]
        min_log = math.log10(max(1.0, min(lat_values))) if lat_values else 0.0
        max_log = math.log10(max(10.0, max(lat_values) * 1.4)) if lat_values else 2.0
        if max_log <= min_log:
            max_log = min_log + 1.0

        def x_for(latency: float) -> float:
            frac = (math.log10(max(1.0, latency)) - min_log) / (max_log - min_log)
            return plot_left + (plot_right - plot_left) * max(0.0, min(1.0, frac))

        for tick in (0, 25, 50, 75, 100):
            y = plot_bottom - (plot_bottom - plot_top) * tick / 100.0
            lines.append(
                f'<line x1="{plot_left}" y1="{y:.1f}" x2="{plot_right}" y2="{y:.1f}" '
                f'stroke="{COLORS["grid"]}" stroke-width="1" stroke-dasharray="3,5"/>'
            )
            lines.append(
                f'<text x="{plot_left - 8}" y="{y + 4:.1f}" text-anchor="end" font-family="{FONT}" '
                f'font-size="11.5" fill="{COLORS["muted"]}">{tick}%</text>'
            )
        target_y = plot_bottom - (plot_bottom - plot_top) * target_recall
        lines.append(
            f'<line x1="{plot_left}" y1="{target_y:.1f}" x2="{plot_right}" y2="{target_y:.1f}" '
            f'stroke="{COLORS["target"]}" stroke-width="2" stroke-dasharray="5,4"/>'
        )
        lines.append(
            f'<text x="{plot_right}" y="{target_y - 7:.1f}" text-anchor="end" font-family="{FONT}" '
            f'font-size="11.5" fill="{COLORS["target"]}">recall target {target_recall * 100:.0f}%</text>'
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
            lines.append(
                f'<text x="{x:.1f}" y="{y - 12 - (index % 2) * 14:.1f}" text-anchor="middle" '
                f'font-family="{FONT}" font-size="12" fill="{COLORS["text"]}">{_esc(label)} '
                f'({latency:.0f}ms, {recall * 100:.1f}%)</text>'
            )
        lines.append(
            f'<text x="{(plot_left + plot_right) / 2:.1f}" y="{height - 52}" text-anchor="middle" '
            f'font-family="{FONT}" font-size="12" fill="{COLORS["muted"]}">P95 latency (ms, log scale) →</text>'
        )
    lines.append(
        f'<text x="{PAD_X}" y="{height - 18}" font-family="{FONT}" font-size="11.5" '
        f'fill="{COLORS["muted"]}">Retrieval-only adapted protocol. Controlled sparse BM25 is faster; native '
        f'HippocampAI trades latency for higher recall/evidence and memory lifecycle features. Tracks are '
        f'separate.</text>'
    )
    lines.append("</svg>")
    _write_svg(path, lines)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def generate(root: Path, manifest_path: Path, output_dir: Path) -> dict[str, Any]:
    root = root.resolve()
    manifest_path = manifest_path.resolve()
    if not manifest_path.is_file():
        raise ValueError(f"manifest not found: {manifest_path}")
    resolved = load_manifest(root, manifest_path)
    manifest = resolved["manifest"]
    gates = _load_json(resolved["gates"])

    reports: dict[str, dict[str, Any]] = {}
    timestamps: list[datetime] = []
    for key in ("longmemeval", "locomo", "beir_native"):
        report = _load_json(resolved[key])
        timestamps.append(_validate_report(report, name=key))
        reports[key] = report
    for key, path in resolved["baselines"].items():
        report = _load_json(path)
        timestamps.append(_validate_report(report, name=f"baseline:{key}"))
        reports[key] = report
    historical: dict[str, dict[str, Any]] = {}
    for key, path in resolved["historical_controls"].items():
        report = _load_json(path)
        _validate_report(report, name=f"historical:{key}", legacy=True)
        historical[key] = report

    lme = reports["longmemeval"]
    locomo = reports["locomo"]
    beir = reports["beir_native"]
    base_lme = reports["longmemeval_bm25"]
    base_locomo = reports["locomo_bm25"]
    base_beir = reports["beir_bm25"]
    base_dense = historical.get("beir_dense")
    base_hybrid = historical.get("beir_hybrid")

    measurement_ts = max(timestamps)
    measurement_iso = measurement_ts.isoformat()
    measurement_date = measurement_ts.strftime("%Y-%m-%d")
    commit = str(
        (((lme.get("provenance") or {}).get("git") or {}).get("commit") or "")
    )
    commit_short = commit[:7] if commit else "unknown"
    if commit != str((((locomo.get("provenance") or {}).get("git") or {}).get("commit") or "")):
        raise ValueError("engine artifacts have mismatched git commits in manifest")
    if commit != str((((beir.get("provenance") or {}).get("git") or {}).get("commit") or "")):
        raise ValueError("engine artifacts have mismatched git commits in manifest")

    out = output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)

    lme_r5 = _threshold(gates, "longmemeval-full-targets", "recall_at_5")
    lme_r20 = _threshold(gates, "longmemeval-full-targets", "recall_at_20")
    lme_ce = _threshold(gates, "longmemeval-full-targets", "complete_evidence_coverage_at_5")
    lme_cs = _threshold(gates, "longmemeval-full-targets", "complete_session_coverage_at_5")
    lme_cre = _threshold(
        gates, "longmemeval-full-targets", "complete_returned_evidence_coverage_at_5"
    )
    locomo_r5 = _threshold(gates, "locomo-full-targets", "recall_at_5")
    locomo_mh = _threshold(gates, "locomo-full-targets", "by_category.multi_hop.recall_at_5")
    beir_r5 = _threshold(gates, "beir-scifact-hippocampai-full", "recall_at_5")
    beir_ndcg = _threshold(gates, "beir-scifact-hippocampai-full", "ndcg_at_k")
    lme_perf = _perf_targets(gates, "longmemeval")
    locomo_perf = _perf_targets(gates, "locomo")
    lme_tokens = lme_perf.get("mean_context_tokens")
    lme_p95 = lme_perf.get("latency_p95_ms")
    lme_ing = lme_perf.get("records_per_sec")
    locomo_p95 = locomo_perf.get("latency_p95_ms")
    locomo_ing = locomo_perf.get("records_per_sec")

    summary_rows = [
        {
            "label": "LongMemEval Recall@5",
            "actual": _metric(lme, "recall_at_5"),
            "measured": _fmt_pct(_metric(lme, "recall_at_5")),
            "target": _fmt_pct((lme_r5 or {}).get("min")),
            "rule": lme_r5,
            "protocol": "retrieval",
        },
        {
            "label": "LongMemEval Recall@20",
            "actual": _metric(lme, "recall_at_20"),
            "measured": _fmt_pct(_metric(lme, "recall_at_20")),
            "target": _fmt_pct((lme_r20 or {}).get("min")),
            "rule": lme_r20,
            "protocol": "retrieval",
        },
        {
            "label": "LongMemEval complete evidence@5",
            "actual": _metric(lme, "complete_evidence_coverage_at_5"),
            "measured": _fmt_pct(_metric(lme, "complete_evidence_coverage_at_5")),
            "target": _fmt_pct((lme_ce or {}).get("min")),
            "rule": lme_ce,
            "protocol": "retrieval",
        },
        {
            "label": "LongMemEval complete session@5",
            "actual": _metric(lme, "complete_session_coverage_at_5"),
            "measured": _fmt_pct(_metric(lme, "complete_session_coverage_at_5")),
            "target": _fmt_pct((lme_cs or {}).get("min")),
            "rule": lme_cs,
            "protocol": "retrieval",
        },
        {
            "label": "LongMemEval returned evidence@5",
            "actual": _metric(lme, "complete_returned_evidence_coverage_at_5"),
            "measured": _fmt_pct(_metric(lme, "complete_returned_evidence_coverage_at_5")),
            "target": _fmt_pct((lme_cre or {}).get("min")),
            "rule": lme_cre,
            "protocol": "retrieval",
        },
        {
            "label": "LongMemEval mean context tokens",
            "actual": _metric(lme, "mean_context_tokens"),
            "measured": _fmt_num(_metric(lme, "mean_context_tokens"), " tok"),
            "target": f"≤ {(lme_tokens or {}).get('max', '—')} tok",
            "rule": lme_tokens,
            "protocol": "context",
        },
        {
            "label": "LongMemEval P95 latency",
            "actual": _metric(lme, "latency_p95_ms"),
            "measured": _fmt_ms(_metric(lme, "latency_p95_ms")),
            "target": f"≤ {lme_p95.get('max', '—')} ms" if lme_p95 else "—",
            "rule": lme_p95,
            "protocol": "latency",
        },
        {
            "label": "LongMemEval ingestion",
            "actual": _ingestion(lme),
            "measured": _fmt_num(_ingestion(lme), " rec/s"),
            "target": f"≥ {lme_ing.get('min', '—')} rec/s" if lme_ing else "—",
            "rule": lme_ing,
            "protocol": "ingestion",
        },
        {
            "label": "LoCoMo Recall@5",
            "actual": _metric(locomo, "recall_at_5"),
            "measured": _fmt_pct(_metric(locomo, "recall_at_5")),
            "target": _fmt_pct((locomo_r5 or {}).get("min")),
            "rule": locomo_r5,
            "protocol": "retrieval",
        },
        {
            "label": "LoCoMo multi-hop Recall@5",
            "actual": _category_metric(locomo, "multi_hop", "recall_at_5"),
            "measured": _fmt_pct(_category_metric(locomo, "multi_hop", "recall_at_5")),
            "target": _fmt_pct((locomo_mh or {}).get("min")),
            "rule": locomo_mh,
            "protocol": "retrieval",
        },
        {
            "label": "LoCoMo P95 latency",
            "actual": _metric(locomo, "latency_p95_ms"),
            "measured": _fmt_ms(_metric(locomo, "latency_p95_ms")),
            "target": f"≤ {locomo_p95.get('max', '—')} ms" if locomo_p95 else "—",
            "rule": locomo_p95,
            "protocol": "latency",
        },
        {
            "label": "LoCoMo ingestion",
            "actual": _ingestion(locomo),
            "measured": _fmt_num(_ingestion(locomo), " rec/s"),
            "target": f"≥ {locomo_ing.get('min', '—')} rec/s" if locomo_ing else "—",
            "rule": locomo_ing,
            "protocol": "ingestion",
        },
        {
            "label": "BEIR SciFact nDCG@10 (adapted)",
            "actual": _metric(beir, "ndcg_at_k"),
            "measured": _fmt_pct(_metric(beir, "ndcg_at_k")),
            "target": _fmt_pct((beir_ndcg or {}).get("min")),
            "rule": beir_ndcg,
            "protocol": "retrieval",
        },
        {
            "label": "BEIR SciFact Recall@5 (adapted)",
            "actual": _metric(beir, "recall_at_5"),
            "measured": _fmt_pct(_metric(beir, "recall_at_5")),
            "target": _fmt_pct((beir_r5 or {}).get("min")),
            "rule": beir_r5,
            "protocol": "retrieval",
        },
    ]
    for row in summary_rows:
        row["status"] = _target_status(row["actual"], row["rule"])

    _summary_chart(
        out / "benchmark-summary.svg",
        title="HippocampAI benchmark summary (actual datasets, retrieval-only)",
        subtitle=(
            f"Commit {commit_short} · full_certification · measured {measurement_date} · "
            f"adapted protocol · Track B native engine"
        ),
        rows=summary_rows,
        blocked=manifest.get("blocked_comparisons", []),
    )
    _target_chart(
        out / "longmemeval-targets.svg",
        title="HippocampAI · LongMemEval-S full retrieval (500 questions)",
        subtitle=(
            f"Actual dataset · adapted retrieval-only · Track B native · commit {commit_short} · "
            f"measured {measurement_date}"
        ),
        rows=[
            ("Recall@5", _metric(lme, "recall_at_5"), (lme_r5 or {}).get("min"), "required"),
            ("Recall@20", _metric(lme, "recall_at_20"), (lme_r20 or {}).get("min"), "required"),
            (
                "Complete evidence@5",
                _metric(lme, "complete_evidence_coverage_at_5"),
                (lme_ce or {}).get("min"),
                "required",
            ),
            (
                "Complete session@5",
                _metric(lme, "complete_session_coverage_at_5"),
                (lme_cs or {}).get("min"),
                "required",
            ),
            (
                "Complete returned evidence@5",
                _metric(lme, "complete_returned_evidence_coverage_at_5"),
                (lme_cre or {}).get("min"),
                "required",
            ),
        ],
    )
    _target_chart(
        out / "locomo-targets.svg",
        title="HippocampAI · LoCoMo full retrieval (10 conversations / 1,986 QA)",
        subtitle=(
            f"Actual dataset · adapted retrieval-only · Track B native · commit {commit_short} · "
            f"measured {measurement_date}"
        ),
        rows=[
            ("Recall@5", _metric(locomo, "recall_at_5"), (locomo_r5 or {}).get("min"), "required"),
            (
                "Multi-hop Recall@5",
                _category_metric(locomo, "multi_hop", "recall_at_5"),
                (locomo_mh or {}).get("min"),
                "required",
            ),
            ("Recall@20", _metric(locomo, "recall_at_20"), None, ""),
            (
                "Complete evidence@5",
                _metric(locomo, "complete_evidence_coverage_at_5"),
                None,
                "",
            ),
        ],
    )
    _performance_chart(
        out / "performance-targets.svg",
        title="HippocampAI · Ingestion throughput and retrieval tail latency",
        subtitle=(
            f"Actual full-dataset runs · commit {commit_short} · measured {measurement_date} · "
            f"local disposable Qdrant · Apple M2 Pro"
        ),
        throughput_rows=[
            ("LongMemEval-S session ingestion", _ingestion(lme), float((lme_ing or {}).get("min", 0))),
            (
                "LoCoMo turn ingestion",
                _ingestion(locomo),
                float((locomo_ing or {}).get("min", 0)),
            ),
        ],
        latency_rows=[
            ("LongMemEval-S P95", _metric(lme, "latency_p95_ms"), float((lme_p95 or {}).get("max", 0))),
            (
                "LoCoMo P95",
                _metric(locomo, "latency_p95_ms"),
                float((locomo_p95 or {}).get("max", 0)),
            ),
        ],
    )

    _comparison_chart(
        out / "engine-comparison.svg",
        title="HippocampAI vs controlled sparse/dense/hybrid baselines on actual datasets",
        subtitle=(
            "Same datasets; Track A controls vs Track B native engine; tracks separated and never combined"
        ),
        groups=[
            (
                "LongMemEval Recall@5",
                [
                    ("HippocampAI native (current)", _metric(lme, "recall_at_5"), "neutral"),
                    ("BM25 sparse control (current)", _metric(base_lme, "recall_at_5"), "pass"),
                ],
            ),
            (
                "LoCoMo Recall@5",
                [
                    ("HippocampAI native (current)", _metric(locomo, "recall_at_5"), "neutral"),
                    ("BM25 sparse control (current)", _metric(base_locomo, "recall_at_5"), "pass"),
                ],
            ),
            (
                "BEIR SciFact nDCG@10",
                [
                    ("HippocampAI native (adapted)", _metric(beir, "ndcg_at_k"), "neutral"),
                    ("BM25 sparse control (current)", _metric(base_beir, "ndcg_at_k"), "pass"),
                    ("Dense Qdrant (historical P26)", _metric(base_dense, "ndcg_at_k"), "pass"),
                    ("Dense+BM25 hybrid (historical P26)", _metric(base_hybrid, "ndcg_at_k"), "pass"),
                ],
            ),
        ],
    )
    _pareto_chart(
        out / "recall-latency-pareto.svg",
        title="HippocampAI recall vs latency (retrieval-only adapted protocol)",
        subtitle=(
            "Higher recall is better; lower P95 is better; Track A BM25 vs Track B native engine"
        ),
        panels=[
            (
                "LongMemEval-S Recall@5 vs P95",
                0.95,
                [
                    (
                        "HippocampAI",
                        _metric(lme, "latency_p95_ms"),
                        _metric(lme, "recall_at_5"),
                        "neutral",
                    ),
                    (
                        "BM25 control",
                        _metric(base_lme, "latency_p95_ms"),
                        _metric(base_lme, "recall_at_5"),
                        "pass",
                    ),
                ],
            ),
            (
                "LoCoMo Recall@5 vs P95",
                0.75,
                [
                    (
                        "HippocampAI",
                        _metric(locomo, "latency_p95_ms"),
                        _metric(locomo, "recall_at_5"),
                        "neutral",
                    ),
                    (
                        "BM25 control",
                        _metric(base_locomo, "latency_p95_ms"),
                        _metric(base_locomo, "recall_at_5"),
                        "pass",
                    ),
                ],
            ),
        ],
    )

    output_names = [
        "benchmark-summary.svg",
        "longmemeval-targets.svg",
        "locomo-targets.svg",
        "performance-targets.svg",
        "engine-comparison.svg",
        "recall-latency-pareto.svg",
    ]
    metadata = {
        "schema_version": 1,
        "benchmark_set": manifest["benchmark_set"],
        "source_manifest": manifest_path.relative_to(root).as_posix(),
        "measurement_timestamp": measurement_iso,
        "measurement_date": measurement_date,
        "commit": commit,
        "sources": {
            "longmemeval": resolved["longmemeval"].relative_to(root).as_posix(),
            "locomo": resolved["locomo"].relative_to(root).as_posix(),
            "beir_native": resolved["beir_native"].relative_to(root).as_posix(),
            "baselines": {
                key: path.relative_to(root).as_posix()
                for key, path in resolved["baselines"].items()
            },
            "historical_controls": {
                key: path.relative_to(root).as_posix()
                for key, path in resolved["historical_controls"].items()
            },
            "quality_gates": resolved["gates"].relative_to(root).as_posix(),
        },
        "charts": output_names,
        "sha256": {name: _sha256(out / name) for name in output_names},
        "blocked_comparisons": manifest.get("blocked_comparisons", []),
        "notes": [
            "All metrics are retrieval-only adapted-protocol measurements; no QA answer accuracy is claimed.",
            "Timestamps come from report provenance; output generation is deterministic without wall-clock fields.",
            "Generated manifest contains repository-relative paths only.",
        ],
    }
    (out / "manifest.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return metadata


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("bench/benchmark_manifest.json"),
        help="Explicit validated benchmark manifest (repository-relative or absolute)",
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    root = args.repo_root.resolve()
    manifest_path = args.manifest if args.manifest.is_absolute() else root / args.manifest
    out = args.output_dir.resolve() if args.output_dir else root / "docs" / "assets" / "charts"
    metadata = generate(root, manifest_path, out)
    print(
        f"Wrote deterministic benchmark charts to {out} "
        f"(commit {metadata['commit'][:7]}, measured {metadata['measurement_date']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
