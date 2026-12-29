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
    for group in ("additional_beir", "memoryagentbench"):
        mapping = artifacts.get(group) or {}
        if not isinstance(mapping, dict):
            raise ValueError(f"manifest artifacts.{group} must be an object")
        resolved[group] = {
            key: _safe_repo_path(root, value) for key, value in mapping.items()
        }
    for key in ("p99_latency", "variability", "loadtest_local"):
        raw = artifacts.get(key)
        resolved[key] = _safe_repo_path(root, raw) if raw else None
    reproducibility = manifest.get("reproducibility") or {}
    if not isinstance(reproducibility, dict):
        raise ValueError("manifest reproducibility must be an object")
    resolved["reproducibility"] = reproducibility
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


def _validate_report(
    report: dict[str, Any],
    *,
    name: str,
    legacy: bool = False,
    allowed_classes: Optional[Sequence[str]] = None,
) -> datetime:
    provenance = report.get("provenance")
    if not isinstance(provenance, dict):
        raise ValueError(f"{name}: missing provenance")
    timestamp = _parse_timestamp(provenance.get("timestamp"))
    git_value = provenance.get("git")
    git: dict[str, Any] = git_value if isinstance(git_value, dict) else {}
    if not git.get("commit"):
        raise ValueError(f"{name}: missing provenance git commit")
    if not legacy:
        allowed = tuple(allowed_classes or ("full_certification",))
        if provenance.get("evaluation_class") not in allowed:
            raise ValueError(f"{name}: unexpected evaluation class")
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


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _overall_ci(report: Optional[dict[str, Any]], metric: str) -> Optional[dict[str, Any]]:
    overall = (report or {}).get("confidence_intervals") or {}
    ci = (overall.get("overall") or {}).get(metric) if isinstance(overall, dict) else None
    return ci if isinstance(ci, dict) else None


def _pct_ci(report: Optional[dict[str, Any]], metric: str) -> str:
    value = _metric(report, metric)
    if value is None:
        return "unevaluated"
    ci = _overall_ci(report, metric)
    if ci and ci.get("low") is not None and ci.get("high") is not None:
        return f"{value:.4f} [{float(ci['low']):.4f}, {float(ci['high']):.4f}]"
    return f"{value:.4f}"


def _pct_plain(report: Optional[dict[str, Any]], metric: str) -> str:
    value = _metric(report, metric)
    if value is None:
        return "unevaluated"
    return f"{value:.4f}"


def _latency_triplet(report: Optional[dict[str, Any]]) -> str:
    p50 = _metric(report, "latency_p50_ms")
    p95 = _metric(report, "latency_p95_ms")
    p99 = _metric(report, "latency_p99_ms")
    if p50 is None and p95 is None and p99 is None:
        return "unevaluated"
    return " / ".join(
        "—" if value is None else f"{value:.1f}" for value in (p50, p95, p99)
    )


def _context_tokens(report: Optional[dict[str, Any]]) -> str:
    value = _metric(report, "mean_context_tokens")
    return "—" if value is None else f"{value:.1f}"


def _ingestion_rate(report: Optional[dict[str, Any]]) -> str:
    value = _ingestion(report)
    return "—" if value is None else f"{value:.1f}"


def _failures(report: Optional[dict[str, Any]]) -> str:
    provenance = (report or {}).get("provenance") or {}
    queries = provenance.get("failed_query_count")
    samples = provenance.get("failed_sample_count")
    if queries is None and samples is None:
        overall = (report or {}).get("overall") or {}
        queries = overall.get("failed_queries", 0)
        samples = overall.get("failed_samples", 0)
    return f"{int(queries or 0)}/{int(samples or 0)}"


def _metric_at_path(report: Optional[dict[str, Any]], path: str) -> Optional[float]:
    if report is None:
        return None
    if path in {"records_per_sec", "ingestion.records_per_sec"}:
        return _ingestion(report)
    if path.startswith("by_category."):
        parts = path.split(".")[1:]
        node: Any = report.get("by_category") or {}
        for part in parts:
            if not isinstance(node, dict) or part not in node:
                return None
            node = node[part]
        return float(node) if isinstance(node, (int, float)) else None
    value = (report.get("overall") or {}).get(path)
    return float(value) if isinstance(value, (int, float)) else None


def _gate_report(gate_name: str, reports: dict[str, dict[str, Any]]) -> Optional[dict[str, Any]]:
    if gate_name.startswith("longmemeval"):
        return reports.get("longmemeval")
    if gate_name.startswith("locomo"):
        return reports.get("locomo")
    if gate_name == "beir-scifact-bm25":
        return reports.get("beir_bm25")
    if gate_name == "beir-scifact-hippocampai-full":
        return reports.get("beir_native")
    return None


def _target_text(rule: Optional[dict[str, Any]]) -> str:
    if not rule:
        return "—"
    if "min" in rule:
        return f">= {float(rule['min']):g}"
    if "max" in rule:
        return f"<= {float(rule['max']):g}"
    return "—"


def _metric_display(path: str, value: Optional[float]) -> str:
    if value is None:
        return "—"
    if "latency_" in path:
        return f"{value:.1f} ms"
    if path == "mean_context_tokens":
        return f"{value:.1f} tokens"
    if "records_per_sec" in path:
        return f"{value:.2f} rec/s"
    return f"{value:.4f}"


def _gate_rows(
    gates: dict[str, Any], reports: dict[str, dict[str, Any]]
) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for gate in gates.get("gates", []):
        name = str(gate.get("name") or "")
        report = _gate_report(name, reports)
        if report is None:
            continue
        for metric, rule in (gate.get("metrics") or {}).items():
            value = _metric_at_path(report, metric)
            rows.append(
                {
                    "gate": name,
                    "metric": metric,
                    "target": _target_text(rule),
                    "measured": _metric_display(metric, value),
                    "status": _target_status(value, rule) if value is not None else "UNEVALUATED",
                }
            )
    for dataset, metrics in (gates.get("performance_targets") or {}).items():
        report = reports.get(dataset)
        if report is None:
            continue
        for metric, rule in (metrics or {}).items():
            value = _metric_at_path(report, metric)
            rows.append(
                {
                    "gate": f"{dataset} performance target",
                    "metric": metric,
                    "target": _target_text(rule),
                    "measured": _metric_display(metric, value),
                    "status": _target_status(value, rule) if value is not None else "UNEVALUATED",
                }
            )
    return rows


def _benchmark_entries(
    reports: dict[str, dict[str, Any]],
) -> list[tuple[str, str, str, Optional[dict[str, Any]]]]:
    entries: list[tuple[str, str, str, Optional[dict[str, Any]]]] = [
        ("LongMemEval-S full 500", "HippocampAI native", "Track B", reports.get("longmemeval")),
        ("LongMemEval-S full 500", "BM25 sparse control", "Track A", reports.get("longmemeval_bm25")),
        ("LoCoMo full 1,986 QA", "HippocampAI native", "Track B", reports.get("locomo")),
        ("LoCoMo full 1,986 QA", "BM25 sparse control", "Track A", reports.get("locomo_bm25")),
        ("BEIR SciFact full (5,183 docs / 300 q)", "HippocampAI native (adapted)", "Track B", reports.get("beir_native")),
        ("BEIR SciFact full (5,183 docs / 300 q)", "BM25 sparse control", "Track A", reports.get("beir_bm25")),
    ]
    for key, label in (
        ("beir_nfcorpus_hippocampai", "HippocampAI native (adapted)"),
        ("beir_nfcorpus_bm25", "BM25 sparse control"),
    ):
        report = (reports.get("additional_beir") or {}).get(key)
        if report:
            entries.append(
                ("BEIR NFCorpus full (3,633 docs / 323 q)", label, "Track B" if "hippocampai" in key else "Track A", report)
            )
    for key, label in (
        ("mab_conflict_resolution_hippocampai", "HippocampAI native (adapted)"),
        ("mab_conflict_resolution_bm25", "BM25 sparse control"),
    ):
        report = (reports.get("memoryagentbench") or {}).get(key)
        if report:
            entries.append(
                (
                    "MemoryAgentBench Conflict Resolution (8 rows / 800 q; retrieval-only, QA blocked)",
                    label,
                    "Track B" if "hippocampai" in key else "Track A",
                    report,
                )
            )
    return entries


def _render_markdown_tables(
    manifest: dict[str, Any],
    gates: dict[str, Any],
    reports: dict[str, dict[str, Any]],
) -> dict[str, str]:
    entries = _benchmark_entries(reports)
    compact_lines = [
        "| Dataset / track | Engine | Recall@5 | Recall@20 | Complete evidence@5 | P50 / P95 / P99 ms | Ingestion rec/s |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    detailed_lines = [
        "| Dataset / track | Engine | Recall@5 [95% CI] | Recall@10 | Recall@20 | nDCG@10 | Complete evidence@5 | Complete session@5 | Context tokens | P50 / P95 / P99 ms | Ingestion rec/s | Failed q/s |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for dataset, engine, _track, report in entries:
        compact_lines.append(
            f"| {dataset} | {engine} | {_pct_plain(report, 'recall_at_5')} | "
            f"{_pct_plain(report, 'recall_at_20')} | "
            f"{_pct_plain(report, 'complete_evidence_coverage_at_5')} | "
            f"{_latency_triplet(report)} | {_ingestion_rate(report)} |"
        )
        detailed_lines.append(
            f"| {dataset} | {engine} | {_pct_ci(report, 'recall_at_5')} | "
            f"{_pct_plain(report, 'recall_at_10')} | {_pct_plain(report, 'recall_at_20')} | "
            f"{_pct_ci(report, 'ndcg_at_k')} | "
            f"{_pct_plain(report, 'complete_evidence_coverage_at_5')} | "
            f"{_pct_plain(report, 'complete_session_coverage_at_5')} | "
            f"{_context_tokens(report)} | {_latency_triplet(report)} | "
            f"{_ingestion_rate(report)} | {_failures(report)} |"
        )
    detailed_lines.extend(
        [
            "",
            "Retrieval-only adapted protocol (no answer/judge LLM). `unevaluated` in "
            "MemoryAgentBench retrieval columns means upstream exports contain no "
            "per-chunk gold evidence labels; QA accuracy for LongMemEval/LoCoMo/"
            "MemoryAgentBench is BLOCKED and not claimed. Confidence intervals are 95% "
            "percentile bootstrap intervals recorded in each artifact's provenance; "
            "repeated-run variability is reported separately. Tracks A (controlled "
            "retrieval controls) and B (native memory engine) are kept separate and "
            "never merged into one leaderboard.",
        ]
    )

    gate_lines = [
        "| Gate / target family | Metric | Target | Measured | Outcome |",
        "| --- | --- | ---: | ---: | --- |",
    ]
    for row in _gate_rows(gates, reports):
        gate_lines.append(
            f"| {row['gate']} | {row['metric']} | {row['target']} | "
            f"{row['measured']} | {row['status']} |"
        )

    variability = reports.get("variability") or {}
    variability_lines = [
        "| Benchmark | Metric | Run 1 | Run 2 | Delta | Std dev | Range |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for benchmark, payload in (variability.get("repeats") or {}).items():
        for metric, row in (payload.get("metrics") or {}).items():
            is_rate = "records_per_sec" in metric
            is_ms = "latency" in metric
            digits = 2 if (is_rate or is_ms) else 4
            unit = " rec/s" if is_rate else " ms" if is_ms else ""
            variability_lines.append(
                f"| {benchmark} | {metric} | {float(row['run_1']):.{digits}f}{unit} | "
                f"{float(row['run_2']):.{digits}f}{unit} | {float(row['delta']):+.{digits}f}{unit} | "
                f"{float(row['stdev']):.{digits}f} | {float(row['range']):.{digits}f} |"
            )
    if len(variability_lines) == 2:
        variability_lines.append("| — | — | — | — | — | — | — |")

    blocked_lines = [
        "| Comparison / suite | Status | Reason |",
        "| --- | --- | --- |",
    ]
    for item in manifest.get("blocked_comparisons", []):
        reason = str(item.get("reason", "")).replace("|", "\\|")
        blocked_lines.append(
            f"| {item.get('name', 'comparison')} | {item.get('status', 'BLOCKED')} | {reason} |"
        )
    return {
        "summary": "\n".join(compact_lines),
        "detailed": "\n".join(detailed_lines),
        "gates": "\n".join(gate_lines),
        "variability": "\n".join(variability_lines),
        "blocked": "\n".join(blocked_lines),
    }


README_MARKERS = {
    "summary": (
        "<!-- BENCHMARK_SUMMARY_TABLE_START -->",
        "<!-- BENCHMARK_SUMMARY_TABLE_END -->",
    )
}
DOC_MARKERS = {
    "detailed": (
        "<!-- BENCHMARK_DETAIL_TABLE_START -->",
        "<!-- BENCHMARK_DETAIL_TABLE_END -->",
    ),
    "gates": (
        "<!-- BENCHMARK_GATES_TABLE_START -->",
        "<!-- BENCHMARK_GATES_TABLE_END -->",
    ),
    "variability": (
        "<!-- BENCHMARK_VARIABILITY_TABLE_START -->",
        "<!-- BENCHMARK_VARIABILITY_TABLE_END -->",
    ),
    "blocked": (
        "<!-- BENCHMARK_BLOCKED_TABLE_START -->",
        "<!-- BENCHMARK_BLOCKED_TABLE_END -->",
    ),
}


def _replace_marker_block(text: str, start: str, end: str, content: str) -> str:
    if text.count(start) != 1 or text.count(end) != 1:
        raise ValueError(f"expected exactly one marker block {start}")
    prefix, remainder = text.split(start, 1)
    _old, suffix = remainder.split(end, 1)
    return f"{prefix}{start}\n{content.strip()}\n{end}{suffix}"


def _update_doc_tables(
    root: Path,
    tables: dict[str, str],
    *,
    write: bool,
) -> list[str]:
    stale: list[str] = []
    targets = [
        (root / "README.md", README_MARKERS),
        (root / "docs" / "benchmarks.md", DOC_MARKERS),
    ]
    for path, markers in targets:
        text = path.read_text(encoding="utf-8")
        updated = text
        for key, (start, end) in markers.items():
            try:
                updated = _replace_marker_block(updated, start, end, tables[key])
            except ValueError as exc:
                raise ValueError(f"{path.relative_to(root)}: {exc}") from exc
        if updated != text:
            stale.append(path.relative_to(root).as_posix())
            if write:
                path.write_text(updated, encoding="utf-8")
    return stale


def generate(
    root: Path,
    manifest_path: Path,
    output_dir: Path,
    *,
    tables_out: Optional[dict[str, str]] = None,
) -> dict[str, Any]:
    root = root.resolve()
    manifest_path = manifest_path.resolve()
    if not manifest_path.is_file():
        raise ValueError(f"manifest not found: {manifest_path}")
    resolved = load_manifest(root, manifest_path)
    manifest = resolved["manifest"]
    gates = _load_json(resolved["gates"])

    reports: dict[str, Any] = {}
    timestamps: list[datetime] = []
    for key in ("longmemeval", "locomo", "beir_native"):
        report = _load_json(resolved[key])
        timestamps.append(_validate_report(report, name=key))
        reports[key] = report
    for key, path in resolved["baselines"].items():
        report = _load_json(path)
        timestamps.append(_validate_report(report, name=f"baseline:{key}"))
        reports[key] = report
    for group in ("additional_beir", "memoryagentbench"):
        reports[group] = {}
        for key, path in resolved[group].items():
            report = _load_json(path)
            timestamps.append(
                _validate_report(
                    report,
                    name=f"{group}:{key}",
                    allowed_classes=("full_certification", "diagnostic_ablation", "smoke_test"),
                )
            )
            reports[group][key] = report
    optional_json: dict[str, Any] = {}
    for key in ("p99_latency", "variability"):
        path = resolved.get(key)
        if path:
            optional_json[key] = _load_json(path)
    if resolved.get("loadtest_local"):
        optional_json["loadtest_local"] = _load_json(resolved["loadtest_local"])
    reports["variability"] = optional_json.get("variability") or {}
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
    for group in ("additional_beir", "memoryagentbench"):
        for key, report in reports[group].items():
            report_commit = str(
                (((report.get("provenance") or {}).get("git") or {}).get("commit") or "")
            )
            if report_commit != commit:
                raise ValueError(
                    f"additional artifact {group}:{key} commit mismatch in manifest"
                )
    for entry_key, entry in (optional_json.get("p99_latency") or {}).get("reports", {}).items():
        if entry.get("report_commit") != commit or entry.get("dirty") is not False:
            raise ValueError(f"p99 latency provenance mismatch for {entry_key}")
    variability_data = optional_json.get("variability") or {}
    if variability_data and variability_data.get("commit") != commit:
        raise ValueError("variability artifact commit mismatch in manifest")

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

    summary_rows: list[dict[str, Any]] = [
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
    nf_native = (reports.get("additional_beir") or {}).get("beir_nfcorpus_hippocampai")
    nf_bm25 = (reports.get("additional_beir") or {}).get("beir_nfcorpus_bm25")
    if nf_native:
        summary_rows.extend(
            [
                {
                    "label": "BEIR NFCorpus Recall@5 (adapted)",
                    "actual": _metric(nf_native, "recall_at_5"),
                    "measured": _fmt_pct(_metric(nf_native, "recall_at_5")),
                    "target": "—",
                    "rule": None,
                    "protocol": "retrieval",
                },
                {
                    "label": "BEIR NFCorpus nDCG@10 (adapted)",
                    "actual": _metric(nf_native, "ndcg_at_k"),
                    "measured": _fmt_pct(_metric(nf_native, "ndcg_at_k")),
                    "target": "—",
                    "rule": None,
                    "protocol": "retrieval",
                },
            ]
        )
    mab_native = (reports.get("memoryagentbench") or {}).get(
        "mab_conflict_resolution_hippocampai"
    )
    if mab_native:
        summary_rows.append(
            {
                "label": "MemoryAgentBench CR P95 (QA blocked)",
                "actual": _metric(mab_native, "latency_p95_ms"),
                "measured": _fmt_ms(_metric(mab_native, "latency_p95_ms")),
                "target": "—",
                "rule": None,
                "protocol": "retrieval latency",
            }
        )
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

    comparison_groups = [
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
    ]
    if nf_native and nf_bm25:
        comparison_groups.append(
            (
                "BEIR NFCorpus nDCG@10",
                [
                    ("HippocampAI native (adapted)", _metric(nf_native, "ndcg_at_k"), "neutral"),
                    ("BM25 sparse control (current)", _metric(nf_bm25, "ndcg_at_k"), "pass"),
                ],
            )
        )
    _comparison_chart(
        out / "engine-comparison.svg",
        title="HippocampAI vs controlled sparse/dense/hybrid baselines on actual datasets",
        subtitle=(
            "Same datasets; Track A controls vs Track B native engine; tracks separated and never combined"
        ),
        groups=comparison_groups,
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
    tables = _render_markdown_tables(manifest, gates, reports)
    if tables_out is not None:
        tables_out.update(tables)
    report_sources = {
        "longmemeval": resolved["longmemeval"].relative_to(root).as_posix(),
        "locomo": resolved["locomo"].relative_to(root).as_posix(),
        "beir_native": resolved["beir_native"].relative_to(root).as_posix(),
        "baselines": {
            key: path.relative_to(root).as_posix() for key, path in resolved["baselines"].items()
        },
        "historical_controls": {
            key: path.relative_to(root).as_posix()
            for key, path in resolved["historical_controls"].items()
        },
        "quality_gates": resolved["gates"].relative_to(root).as_posix(),
    }
    for group in ("additional_beir", "memoryagentbench"):
        if resolved[group]:
            report_sources[group] = {
                key: path.relative_to(root).as_posix()
                for key, path in resolved[group].items()
            }
    for key in ("p99_latency", "variability", "loadtest_local"):
        path = resolved.get(key)
        if path:
            report_sources[key] = path.relative_to(root).as_posix()
    metadata = {
        "schema_version": 1,
        "benchmark_set": manifest["benchmark_set"],
        "source_manifest": manifest_path.relative_to(root).as_posix(),
        "measurement_timestamp": measurement_iso,
        "measurement_date": measurement_date,
        "commit": commit,
        "sources": report_sources,
        "charts": output_names,
        "sha256": {name: _sha256(out / name) for name in output_names},
        "tables": {name: _sha256_text(content) for name, content in tables.items()},
        "blocked_comparisons": manifest.get("blocked_comparisons", []),
        "notes": [
            "All metrics are retrieval-only adapted-protocol measurements; no QA answer accuracy is claimed.",
            "Timestamps come from report provenance; output generation is deterministic without wall-clock fields.",
            "Generated manifest contains repository-relative paths only.",
        ],
    }
    if resolved["reproducibility"]:
        metadata["reproducibility"] = resolved["reproducibility"]
    (out / "manifest.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return metadata


def _check_generated(
    root: Path,
    manifest_path: Path,
    chart_dir: Path,
) -> list[str]:
    import tempfile

    problems: list[str] = []
    with tempfile.TemporaryDirectory(prefix="hippocampai-charts-") as tmp:
        expected_dir = Path(tmp)
        tables: dict[str, str] = {}
        metadata = generate(root, manifest_path, expected_dir, tables_out=tables)
        expected_files = sorted(path.name for path in expected_dir.iterdir())
        actual_files = sorted(path.name for path in chart_dir.iterdir()) if chart_dir.is_dir() else []
        if expected_files != actual_files:
            problems.append(
                f"chart directory file list is stale: expected {expected_files}, found {actual_files}"
            )
        for name in expected_files:
            existing = chart_dir / name
            if not existing.is_file() or existing.read_bytes() != (expected_dir / name).read_bytes():
                problems.append(f"docs/assets/charts/{name} is stale relative to benchmark manifest")
        doc_stale = _update_doc_tables(root, tables, write=False)
        for rel in doc_stale:
            problems.append(f"{rel} generated benchmark tables are stale relative to manifest")
        if not problems:
            print(
                "Benchmark charts and generated tables are up to date "
                f"(commit {metadata['commit'][:7]}, measured {metadata['measurement_date']})."
            )
    return problems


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
    parser.add_argument(
        "--check",
        action="store_true",
        help="Fail nonzero if committed charts or marked markdown tables are stale",
    )
    parser.add_argument(
        "--update-docs",
        action="store_true",
        help="Regenerate charts and update marked markdown tables in README/docs",
    )
    args = parser.parse_args(argv)
    root = args.repo_root.resolve()
    manifest_path = args.manifest if args.manifest.is_absolute() else root / args.manifest
    out = (
        args.output_dir.resolve()
        if args.output_dir
        else root / "docs" / "assets" / "charts"
    )
    if args.check and args.update_docs:
        parser.error("--check and --update-docs are mutually exclusive")
    if args.check:
        problems = _check_generated(root, manifest_path, out)
        if problems:
            for problem in problems:
                print(f"STALE: {problem}")
            return 1
        return 0
    tables: dict[str, str] = {}
    metadata = generate(root, manifest_path, out, tables_out=tables)
    if args.update_docs:
        stale_docs = _update_doc_tables(root, tables, write=True)
        if stale_docs:
            print(f"Updated generated benchmark tables in: {', '.join(stale_docs)}")
    print(
        f"Wrote deterministic benchmark charts to {out} "
        f"(commit {metadata['commit'][:7]}, measured {metadata['measurement_date']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
