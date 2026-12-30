"""Reusable, accessible, deterministic SVG chart primitives.

Design constraints for the HippocampAI benchmark publication:

- Flat colors only: no gradients, shadows, 3D effects or filters.
- Explicit background and text colors for light and dark GitHub themes.
- WCAG AA text contrast and at least 3:1 graphic contrast in both themes.
- Mobile-first canvas width (460px viewBox) with body text >= 12.5px so charts
  remain readable at 375-430px container widths.
- Every SVG carries ``role="img"`` plus ``<title>``/``<desc>`` metadata.
- Zero-based bar axes; percentage and time units are never mixed on one axis.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

CHART_WIDTH = 460
MARGIN_X = 18
FONT_FAMILY = "Inter, 'Segoe UI', 'Helvetica Neue', Arial, sans-serif"

THEMES: dict[str, dict[str, str]] = {
    "light": {
        "bg": "#FFFFFF",
        "panel": "#F8FAFC",
        "panel_alt": "#F1F5F9",
        "border": "#CBD5E1",
        "grid": "#E2E8F0",
        "text": "#0F172A",
        "muted": "#475569",
        # Restrained brand palette: deep indigo/blue primary, teal secondary,
        # slate neutral, green positive, amber warning.
        "primary": "#1D4ED8",
        "primary_deep": "#1E3A8A",
        "primary_light": "#DBEAFE",
        "secondary": "#0F766E",
        "secondary_light": "#CCFBF1",
        "positive": "#15803D",
        "positive_light": "#DCFCE7",
        "warning": "#B45309",
        "warning_light": "#FEF3C7",
        "negative": "#991B1B",
        "negative_light": "#FEE2E2",
        "unavailable": "#64748B",
    },
    "dark": {
        "bg": "#0B1220",
        "panel": "#111C2F",
        "panel_alt": "#17263C",
        "border": "#334155",
        "grid": "#263449",
        "text": "#F8FAFC",
        "muted": "#CBD5E1",
        "primary": "#60A5FA",
        "primary_deep": "#93C5FD",
        "primary_light": "#1E3A5F",
        "secondary": "#2DD4BF",
        "secondary_light": "#134E4A",
        "positive": "#4ADE80",
        "positive_light": "#14532D",
        "warning": "#FBBF24",
        "warning_light": "#422006",
        "negative": "#FCA5A5",
        "negative_light": "#450A0A",
        "unavailable": "#94A3B8",
    },
}


def esc(value: Any) -> str:
    return (
        str(value)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def _hex_to_rgb(value: str) -> tuple[int, int, int]:
    value = value.lstrip("#")
    if len(value) != 6:
        raise ValueError(f"expected 6-digit hex color, got {value!r}")
    return int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16)


def relative_luminance(hex_color: str) -> float:
    channels = []
    for channel in _hex_to_rgb(hex_color):
        srgb = channel / 255.0
        channels.append(
            srgb / 12.92 if srgb <= 0.04045 else ((srgb + 0.055) / 1.055) ** 2.4
        )
    r, g, b = channels
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast_ratio(foreground: str, background: str) -> float:
    def _ratio(a: float, b: float) -> float:
        lighter, darker = max(a, b), min(a, b)
        return (lighter + 0.05) / (darker + 0.05)

    return _ratio(relative_luminance(foreground), relative_luminance(background))


def wrap_text(text: str, max_width_px: float, font_size: float) -> list[str]:
    """Greedy wrap based on a conservative average glyph width."""
    max_chars = max(8, int(max_width_px / (font_size * 0.56)))
    words = str(text).split()
    if not words:
        return [""]
    lines: list[str] = []
    current = words[0]
    for word in words[1:]:
        candidate = f"{current} {word}"
        if len(candidate) <= max_chars:
            current = candidate
        else:
            lines.append(current)
            current = word
    lines.append(current)
    return lines


@dataclass
class SvgCanvas:
    """Small stateful helper around a single flat SVG document."""

    title: str
    description: str
    height: int
    theme: str = "light"
    width: int = CHART_WIDTH
    elements: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.theme not in THEMES:
            raise ValueError(f"unknown chart theme: {self.theme}")
        self.colors = THEMES[self.theme]
        self.elements.append(
            f'<rect width="{self.width}" height="{self.height}" fill="{self.colors["bg"]}"/>'
        )

    def add(self, element: str) -> None:
        self.elements.append(element)

    def text(
        self,
        x: float,
        y: float,
        value: Any,
        *,
        size: float = 14,
        color_key: str = "text",
        weight: int = 400,
        anchor: str = "start",
        fill: Optional[str] = None,
        opacity: Optional[float] = None,
    ) -> None:
        color = fill or self.colors[color_key]
        attrs = [
            f'x="{x:.1f}"',
            f'y="{y:.1f}"',
            f'font-family="{FONT_FAMILY}"',
            f'font-size="{size:g}"',
            f'fill="{color}"',
        ]
        if weight != 400:
            attrs.append(f'font-weight="{weight}"')
        if anchor != "start":
            attrs.append(f'text-anchor="{anchor}"')
        if opacity is not None:
            attrs.append(f'fill-opacity="{opacity:g}"')
        self.elements.append(f'<text {" ".join(attrs)}>{esc(value)}</text>')

    def rect(
        self,
        x: float,
        y: float,
        width: float,
        height: float,
        *,
        fill_key: Optional[str] = None,
        fill: Optional[str] = None,
        stroke_key: Optional[str] = None,
        stroke: Optional[str] = None,
        rx: float = 0,
        stroke_width: float = 1,
        dash: Optional[str] = None,
    ) -> None:
        attrs = [
            f'x="{x:.1f}"',
            f'y="{y:.1f}"',
            f'width="{max(0.0, width):.1f}"',
            f'height="{max(0.0, height):.1f}"',
            f'fill="{fill or (self.colors[fill_key] if fill_key else "none")}"',
        ]
        if rx:
            attrs.append(f'rx="{rx:g}"')
        stroke_color = stroke or (self.colors[stroke_key] if stroke_key else None)
        if stroke_color:
            attrs.append(f'stroke="{stroke_color}" stroke-width="{stroke_width:g}"')
            if dash:
                attrs.append(f'stroke-dasharray="{dash}"')
        self.elements.append(f'<rect {" ".join(attrs)}/>')

    def line(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        *,
        color_key: str = "grid",
        color: Optional[str] = None,
        width: float = 1,
        dash: Optional[str] = None,
        cap: str = "butt",
    ) -> None:
        attrs = [
            f'x1="{x1:.1f}"',
            f'y1="{y1:.1f}"',
            f'x2="{x2:.1f}"',
            f'y2="{y2:.1f}"',
            f'stroke="{color or self.colors[color_key]}"',
            f'stroke-width="{width:g}"',
        ]
        if dash:
            attrs.append(f'stroke-dasharray="{dash}"')
        if cap != "butt":
            attrs.append(f'stroke-linecap="{cap}"')
        self.elements.append(f'<line {" ".join(attrs)}/>')

    def circle(
        self,
        cx: float,
        cy: float,
        r: float,
        *,
        fill_key: str = "primary",
        fill: Optional[str] = None,
        stroke_key: Optional[str] = "bg",
        stroke: Optional[str] = None,
        stroke_width: float = 2,
    ) -> None:
        stroke_color = stroke if stroke is not None else (
            self.colors[stroke_key] if stroke_key else None
        )
        attrs = [
            f'cx="{cx:.1f}"',
            f'cy="{cy:.1f}"',
            f'r="{r:g}"',
            f'fill="{fill or self.colors[fill_key]}"',
        ]
        if stroke_color:
            attrs.append(f'stroke="{stroke_color}" stroke-width="{stroke_width:g}"')
        self.elements.append(f'<circle {" ".join(attrs)}/>')

    def diamond(
        self,
        cx: float,
        cy: float,
        radius: float,
        *,
        fill_key: str = "warning",
        fill: Optional[str] = None,
    ) -> None:
        color = fill or self.colors[fill_key]
        points = (
            f"{cx:.1f},{cy - radius:.1f} {cx + radius:.1f},{cy:.1f} "
            f"{cx:.1f},{cy + radius:.1f} {cx - radius:.1f},{cy:.1f}"
        )
        self.elements.append(f'<polygon points="{points}" fill="{color}"/>')

    def title_block(
        self,
        heading: str,
        subtitle: str,
        *,
        top: float = 18,
        subtitle_lines: Optional[Sequence[str]] = None,
    ) -> float:
        title_lines = wrap_text(heading, self.width - MARGIN_X * 2, 17)
        y = top + 12
        for line in title_lines:
            self.text(MARGIN_X, y, line, size=17, weight=700)
            y += 22
        y += 2
        lines = list(subtitle_lines) if subtitle_lines is not None else wrap_text(
            subtitle, self.width - MARGIN_X * 2, 12.5
        )
        for line in lines:
            self.text(MARGIN_X, y, line, size=12.5, color_key="muted")
            y += 16
        return y + 4

    def footnotes(self, notes: Sequence[str], *, bottom_pad: float = 14) -> float:
        """Append wrapped footnotes at the bottom and return the required height."""
        lines: list[str] = []
        for note in notes:
            lines.extend(wrap_text(note, CHART_WIDTH - MARGIN_X * 2, 12.5))
        height = len(lines) * 16 + bottom_pad
        y = self.height - height + 14
        for line in lines:
            self.text(MARGIN_X, y, line, size=12.5, color_key="muted")
            y += 16
        return height

    def finish(self) -> str:
        title_id = "chart-title"
        desc_id = "chart-desc"
        lines = [
            (
                f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.width}" '
                f'height="{self.height}" viewBox="0 0 {self.width} {self.height}" '
                f'role="img" aria-labelledby="{title_id} {desc_id}" '
                f'data-theme="{self.theme}" style="max-width:100%;height:auto">'
            ),
            f'<title id="{title_id}">{esc(self.title)}</title>',
            f'<desc id="{desc_id}">{esc(self.description)}</desc>',
            *self.elements,
            "</svg>",
        ]
        return "\n".join(lines) + "\n"


def nice_max(value: float) -> float:
    """Small helper to choose a clean zero-based axis maximum."""
    if value <= 0:
        return 1.0
    if value <= 1:
        return 1.0
    if value <= 10:
        return float(((int(value) + 1 + 1) // 2) * 2)
    magnitude = 10 ** max(0, len(str(int(value))) - 1)
    for step in (1, 2, 2.5, 4, 5, 10):
        candidate = step * magnitude
        if candidate >= value:
            return float(candidate)
    return float(value)


def nice_ticks(value: float, target: int = 4) -> tuple[float, list[float]]:
    """Return a zero-based clean axis maximum and tick list."""
    if value <= 0:
        return 1.0, [0.0, 0.25, 0.5, 0.75, 1.0]
    raw_step = value / max(1, target)
    magnitude = 10 ** math.floor(math.log10(raw_step))
    step = magnitude
    for candidate in (1, 2, 2.5, 5, 10):
        step = candidate * magnitude
        if step >= raw_step:
            break
    max_tick = math.ceil(value / step) * step
    if max_tick <= value:
        max_tick += step
    ticks = [round(step * i, 10) for i in range(int(round(max_tick / step)) + 1)]
    return float(max_tick), ticks


def draw_legend(
    canvas: SvgCanvas,
    y: float,
    items: Sequence[tuple[str, str, str]],
    *,
    width: Optional[float] = None,
) -> float:
    """Draw legend items ``(label, color_hex, shape)`` where shape is rect|circle|diamond.

    Returns the y coordinate after the legend (wraps onto extra rows when needed).
    """
    max_x = canvas.width - MARGIN_X
    x = MARGIN_X
    row_y = y
    for label, color, shape in items:
        estimate = 20 + len(label) * 7.2 + 10
        if x + estimate > max_x and x > MARGIN_X:
            x = MARGIN_X
            row_y += 20
        if shape == "circle":
            canvas.circle(x + 5, row_y - 4, 4.5, fill=color, stroke=None)
        elif shape == "diamond":
            canvas.diamond(x + 5, row_y - 4, 5, fill=color)
        else:
            canvas.rect(x, row_y - 10, 10, 10, fill=color, rx=2)
        canvas.text(x + 16, row_y - 0.5, label, size=12.5, color_key="text")
        x += estimate
    return row_y + 14


def draw_grouped_bar_panel(
    canvas: SvgCanvas,
    top: float,
    title: str,
    groups: Sequence[dict[str, Any]],
    series: Sequence[dict[str, str]],
    *,
    max_value: float,
    y_ticks: Sequence[float],
    tick_format: str = "{:.0f}%",
    panel_height: int = 176,
    targets: Optional[dict[str, float]] = None,
    unit_label: str = "",
) -> float:
    """Draw one zero-based grouped vertical bar panel and return the next y."""
    colors = canvas.colors
    panel_left = MARGIN_X
    panel_width = canvas.width - MARGIN_X * 2
    canvas.rect(
        panel_left,
        top,
        panel_width,
        panel_height,
        fill_key="panel",
        stroke_key="border",
        rx=10,
    )
    canvas.text(panel_left + 12, top + 20, title, size=14, weight=700)

    plot_left = panel_left + 44
    plot_right = panel_left + panel_width - 12
    plot_top = top + 40
    plot_bottom = top + panel_height - 34
    plot_height = plot_bottom - plot_top

    for tick in y_ticks:
        frac = tick / max_value if max_value else 0.0
        y = plot_bottom - plot_height * frac
        canvas.line(plot_left, y, plot_right, y, dash=None if tick == 0 else "2,4")
        canvas.text(
            plot_left - 7,
            y + 4,
            tick_format.format(tick),
            size=12.5,
            color_key="muted",
            anchor="end",
        )
    if unit_label:
        canvas.text(plot_left - 7, plot_top - 8, unit_label, size=12, color_key="muted", anchor="start")

    group_count = max(1, len(groups))
    group_width = (plot_right - plot_left) / group_count
    bar_gap = 3
    bar_width = max(10.0, min(24.0, (group_width - 14) / max(1, len(series)) - bar_gap))
    cluster_width = (bar_width * len(series)) + bar_gap * (len(series) - 1)
    for index, group in enumerate(groups):
        center = plot_left + group_width * (index + 0.5)
        cluster_left = center - cluster_width / 2
        if targets and group["label"] in targets:
            target = targets[group["label"]]
            y_target = plot_bottom - plot_height * max(0.0, min(1.0, target / max_value))
            canvas.line(
                center - group_width * 0.42,
                y_target,
                center + group_width * 0.42,
                y_target,
                color=colors["warning"],
                width=1.5,
                dash="4,3",
            )
            canvas.diamond(center + group_width * 0.42, y_target, 3.5, fill_key="warning")
        for s_index, s in enumerate(series):
            entry = (group.get("values") or {}).get(s["key"])
            x = cluster_left + s_index * (bar_width + bar_gap)
            if entry is None or entry.get("value") is None:
                canvas.text(x + bar_width / 2, plot_bottom - 4, "n/a", size=12, color_key="muted", anchor="middle")
                continue
            value = float(entry["value"])
            frac = max(0.0, min(1.0, value / max_value if max_value else 0.0))
            bar_height = plot_height * frac
            y = plot_bottom - bar_height
            canvas.rect(x, y, bar_width, max(1.5, bar_height), fill=s["color"], rx=2)
            ci = entry.get("ci")
            if ci and ci[0] is not None and ci[1] is not None:
                low = float(ci[0])
                high = float(ci[1])
                y_low = plot_bottom - plot_height * max(0.0, min(1.0, low / max_value))
                y_high = plot_bottom - plot_height * max(0.0, min(1.0, high / max_value))
                cx = x + bar_width / 2
                canvas.line(cx, y_low, cx, y_high, color_key="text", width=1.1)
                canvas.line(cx - 3, y_low, cx + 3, y_low, color_key="text", width=1.1)
                canvas.line(cx - 3, y_high, cx + 3, y_high, color_key="text", width=1.1)
        label_lines = wrap_text(group["label"], group_width - 6, 12.5)
        for line_index, line in enumerate(label_lines[:2]):
            canvas.text(
                center,
                plot_bottom + 16 + line_index * 14,
                line,
                size=12,
                color_key="text",
                anchor="middle",
            )
    return top + panel_height + 12


def draw_horizontal_bar_panel(
    canvas: SvgCanvas,
    top: float,
    title: str,
    rows: Sequence[dict[str, Any]],
    *,
    max_value: float,
    ticks: Sequence[float],
    tick_format: str,
    bar_color_key: str = "primary",
    target_values: Optional[dict[str, float]] = None,
    row_height: int = 40,
    header_note: Optional[str] = None,
) -> float:
    """Draw a zero-based horizontal bar panel with explicit units."""
    panel_left = MARGIN_X
    panel_width = canvas.width - MARGIN_X * 2
    extra_header = 16 if header_note else 0
    panel_height = 44 + extra_header + len(rows) * row_height + 26
    canvas.rect(
        panel_left,
        top,
        panel_width,
        panel_height,
        fill_key="panel",
        stroke_key="border",
        rx=10,
    )
    canvas.text(panel_left + 12, top + 20, title, size=14, weight=700)
    y_cursor = top + 38
    if header_note:
        canvas.text(panel_left + 12, y_cursor, header_note, size=12.5, color_key="muted")
        y_cursor += 14
    plot_left = panel_left + 132
    plot_right = panel_left + panel_width - 16
    plot_width = plot_right - plot_left
    plot_top = y_cursor + 18
    plot_bottom = plot_top + len(rows) * row_height - 8
    for tick in ticks:
        x = plot_left + plot_width * (tick / max_value if max_value else 0.0)
        canvas.line(x, plot_top - 4, x, plot_bottom + 4, dash="2,4")
        tick_label = tick_format(tick) if callable(tick_format) else tick_format.format(tick)
        canvas.text(x, plot_bottom + 16, tick_label, size=12, color_key="muted", anchor="middle")
    for index, row in enumerate(rows):
        y = plot_top + index * row_height
        canvas.text(panel_left + 12, y + 16, row["label"], size=13, color_key="text", weight=600)
        value = row.get("value")
        bar_y = y + 5
        bar_height = 18
        target_x: Optional[float] = None
        if target_values and row["label"] in target_values:
            target_x = plot_left + plot_width * max(0.0, min(1.0, target_values[row["label"]] / max_value))
            canvas.line(target_x, bar_y - 4, target_x, bar_y + bar_height + 4, color_key="warning", width=1.5, dash="4,3")
            canvas.diamond(target_x, bar_y - 6, 3.5, fill_key="warning")
        if value is not None:
            width = plot_width * max(0.0, min(1.0, float(value) / max_value if max_value else 0.0))
            canvas.rect(plot_left, bar_y, max(2.0, width), bar_height, fill_key=bar_color_key, rx=2)
            value_label = row.get("value_label") or f"{float(value):.1f}"
            label_x = min(plot_right - 2, plot_left + max(2.0, width) + 5)
            approx_label_width = len(value_label) * 6.8
            collides_with_target = (
                target_x is not None
                and label_x <= target_x + 8
                and label_x + approx_label_width >= target_x - 8
            )
            near_right = label_x > plot_right - 48 or label_x + approx_label_width > plot_right
            if collides_with_target or near_right:
                label_x = min(plot_right - 2, plot_left + max(2.0, width) + 3)
                canvas.text(label_x, bar_y + bar_height + 12, value_label, size=12, color_key="text", weight=600, anchor="end")
            else:
                canvas.text(label_x, bar_y + 13, value_label, size=12, color_key="text", weight=600)
    return top + panel_height + 12


def draw_vertical_bar_panel(
    canvas: SvgCanvas,
    top: float,
    title: str,
    categories: Sequence[dict[str, Any]],
    *,
    max_value: float,
    y_ticks: Sequence[float],
    tick_format: str,
    panel_height: int = 170,
    target_value: Optional[float] = None,
    target_label: Optional[str] = None,
) -> float:
    """Draw a zero-based vertical bar panel with explicit unavailable slots.

    Each category is ``{"label", "value", "color_key", "suffix", "status"}``.
    Categories with ``value=None`` and ``status`` are drawn as explicit
    unavailable labels, never as zero-height data bars.
    """
    panel_left = MARGIN_X
    panel_width = canvas.width - MARGIN_X * 2
    canvas.rect(
        panel_left,
        top,
        panel_width,
        panel_height,
        fill_key="panel",
        stroke_key="border",
        rx=10,
    )
    canvas.text(panel_left + 12, top + 20, title, size=14, weight=700)
    plot_left = panel_left + 40
    plot_right = panel_left + panel_width - 12
    plot_top = top + 40
    plot_bottom = top + panel_height - 42
    plot_height = plot_bottom - plot_top
    for tick in y_ticks:
        frac = tick / max_value if max_value else 0.0
        y = plot_bottom - plot_height * frac
        canvas.line(plot_left, y, plot_right, y, dash=None if tick == 0 else "2,4")
        canvas.text(plot_left - 6, y + 4, tick_format.format(tick), size=12, color_key="muted", anchor="end")
    if target_value is not None:
        y_target = plot_bottom - plot_height * max(0.0, min(1.0, target_value / max_value))
        canvas.line(plot_left, y_target, plot_right, y_target, color_key="warning", width=1.3, dash="4,3")
        canvas.diamond(plot_left + 1, y_target, 3.2, fill_key="warning")
        if target_label:
            canvas.text(plot_left + 8, y_target - 6, target_label, size=12, color_key="muted", anchor="start")
    count = max(1, len(categories))
    slot_width = (plot_right - plot_left) / count
    bar_width = max(14.0, min(34.0, slot_width - 14))
    for index, cat in enumerate(categories):
        center = plot_left + slot_width * (index + 0.5)
        value = cat.get("value")
        if value is None:
            status = cat.get("status") or "Unavailable"
            canvas.rect(
                center - slot_width * 0.34,
                plot_top + 6,
                slot_width * 0.68,
                plot_bottom - plot_top - 6,
                stroke_key="unavailable",
                rx=4,
                dash="4,3",
            )
            lines = wrap_text(status, slot_width * 0.82, 11)
            for li, line in enumerate(lines[:2]):
                canvas.text(center, plot_bottom - 12 - (len(lines[:2]) - 1 - li) * 13, line, size=12, color_key="muted", anchor="middle")
        else:
            frac = max(0.0, min(1.0, float(value) / max_value if max_value else 0.0))
            bar_height = plot_height * frac
            y = plot_bottom - bar_height
            color_key = cat.get("color_key") or "primary"
            canvas.rect(center - bar_width / 2, y, bar_width, max(2.0, bar_height), fill_key=color_key, rx=2)
            label = cat.get("value_label") or f"{float(value):.1f}"
            canvas.text(center, y - 6, label, size=12, color_key="text", weight=600, anchor="middle")
            if cat.get("suffix"):
                canvas.text(center, y - 20, cat["suffix"], size=12, color_key="muted", anchor="middle")
        lines = wrap_text(cat["label"], slot_width - 4, 12)
        for line_index, line in enumerate(lines[:2]):
            canvas.text(center, plot_bottom + 16 + line_index * 14, line, size=12, color_key="text", anchor="middle")
    return top + panel_height + 12


def draw_scatter_panel(
    canvas: SvgCanvas,
    top: float,
    title: str,
    points: Sequence[dict[str, Any]],
    *,
    x_min: float,
    x_max: float,
    x_ticks: Sequence[float],
    y_max: float,
    y_ticks: Sequence[float],
    panel_height: int = 310,
    x_label: str = "",
    y_label: str = "",
) -> float:
    """Draw a log-x / linear-y scatter panel with optional CI error bars."""
    import math

    colors = canvas.colors
    panel_left = MARGIN_X
    panel_width = canvas.width - MARGIN_X * 2
    canvas.rect(panel_left, top, panel_width, panel_height, fill_key="panel", stroke_key="border", rx=10)
    canvas.text(panel_left + 12, top + 20, title, size=14, weight=700)
    plot_left = panel_left + 46
    plot_right = panel_left + panel_width - 16
    plot_top = top + 42
    plot_bottom = top + panel_height - 44
    plot_height = plot_bottom - plot_top

    def x_for(value: float) -> float:
        lo = math.log10(max(0.1, x_min))
        hi = math.log10(max(x_min * 1.1, x_max))
        frac = (math.log10(max(0.1, value)) - lo) / (hi - lo)
        return plot_left + (plot_right - plot_left) * max(0.0, min(1.0, frac))

    def y_for(value: float) -> float:
        frac = max(0.0, min(1.0, value / y_max if y_max else 0.0))
        return plot_bottom - plot_height * frac

    for tick in y_ticks:
        y = y_for(tick)
        canvas.line(plot_left, y, plot_right, y, dash=None if tick == 0 else "2,4")
        canvas.text(plot_left - 7, y + 4, f"{tick * 100:.0f}%", size=12, color_key="muted", anchor="end")
    for tick in x_ticks:
        x = x_for(tick)
        canvas.line(x, plot_top, x, plot_bottom, dash="2,4")
        label = f"{tick:g}"
        canvas.text(x, plot_bottom + 16, label, size=12, color_key="muted", anchor="middle")
    canvas.text((plot_left + plot_right) / 2, top + panel_height - 8, x_label, size=12, color_key="muted", anchor="middle")
    if y_label:
        canvas.text(plot_left - 34, plot_top - 10, y_label, size=12, color_key="muted")

    for point in points:
        x_val = point.get("x")
        y_val = point.get("y")
        if x_val is None or y_val is None:
            continue
        cx = x_for(float(x_val))
        cy = y_for(float(y_val))
        x_ci = point.get("x_ci")
        y_ci = point.get("y_ci")
        if x_ci and x_ci[0] is not None and x_ci[1] is not None:
            x0, x1 = x_for(float(x_ci[0])), x_for(float(x_ci[1]))
            canvas.line(x0, cy, x1, cy, color_key="text", width=1.0)
            canvas.line(x0, cy - 3, x0, cy + 3, color_key="text", width=1.0)
            canvas.line(x1, cy - 3, x1, cy + 3, color_key="text", width=1.0)
        if y_ci and y_ci[0] is not None and y_ci[1] is not None:
            y0, y1 = y_for(float(y_ci[0])), y_for(float(y_ci[1]))
            canvas.line(cx, y0, cx, y1, color_key="text", width=1.0)
            canvas.line(cx - 3, y0, cx + 3, y0, color_key="text", width=1.0)
            canvas.line(cx - 3, y1, cx + 3, y1, color_key="text", width=1.0)
        color = point.get("color") or colors["primary"]
        canvas.circle(cx, cy, 5, fill=color)
        label = point.get("label")
        if label:
            dx = float(point.get("label_dx", 8))
            dy = float(point.get("label_dy", -8))
            anchor = point.get("label_anchor", "start")
            canvas.text(cx + dx, cy + dy, label, size=12, color_key="text", weight=600, anchor=anchor)
    return top + panel_height + 12


def draw_range_panel(
    canvas: SvgCanvas,
    top: float,
    title: str,
    points: Sequence[dict[str, Any]],
    *,
    y_max: float,
    y_ticks: Sequence[float],
    tick_format: str,
    panel_height: int = 152,
) -> float:
    """Draw an evolution-style range/dot panel for equivalent configs."""
    colors = canvas.colors
    panel_left = MARGIN_X
    panel_width = canvas.width - MARGIN_X * 2
    canvas.rect(panel_left, top, panel_width, panel_height, fill_key="panel", stroke_key="border", rx=10)
    canvas.text(panel_left + 12, top + 20, title, size=14, weight=700)
    plot_left = panel_left + 46
    plot_right = panel_left + panel_width - 14
    plot_top = top + 40
    plot_bottom = top + panel_height - 46
    plot_height = plot_bottom - plot_top

    def y_for(value: float) -> float:
        return plot_bottom - plot_height * max(0.0, min(1.0, value / y_max if y_max else 0.0))

    for tick in y_ticks:
        y = y_for(tick)
        canvas.line(plot_left, y, plot_right, y, dash=None if tick == 0 else "2,4")
        canvas.text(plot_left - 7, y + 4, tick_format.format(tick), size=12, color_key="muted", anchor="end")
    count = max(1, len(points))
    slot = (plot_right - plot_left) / count
    for index, point in enumerate(points):
        cx = plot_left + slot * (index + 0.5)
        value = point["value"]
        cy = y_for(float(value))
        color = point.get("color") or colors["primary"]
        rng = point.get("range")
        if rng and rng[0] is not None and rng[1] is not None:
            y0 = y_for(float(rng[0]))
            y1 = y_for(float(rng[1]))
            canvas.line(cx, y0, cx, y1, color=color, width=2)
            canvas.line(cx - 6, y0, cx + 6, y0, color=color, width=2)
            canvas.line(cx - 6, y1, cx + 6, y1, color=color, width=2)
        if point.get("shape") == "diamond":
            canvas.diamond(cx, cy, 5.5, fill=color)
        else:
            canvas.circle(cx, cy, 5, fill=color)
        value_text = point.get("value_label") or f"{float(value):.1f}"
        canvas.text(cx, min(plot_top + 10, cy - 10), value_text, size=12, color_key="text", weight=600, anchor="middle")
        label_lines = wrap_text(point["label"], slot - 4, 12)
        for li, line in enumerate(label_lines[:2]):
            canvas.text(cx, plot_bottom + 15 + li * 13, line, size=12, color_key="text", anchor="middle")
    return top + panel_height + 10


__all__ = [
    "CHART_WIDTH",
    "FONT_FAMILY",
    "MARGIN_X",
    "THEMES",
    "SvgCanvas",
    "contrast_ratio",
    "draw_grouped_bar_panel",
    "draw_horizontal_bar_panel",
    "draw_legend",
    "draw_range_panel",
    "draw_scatter_panel",
    "draw_vertical_bar_panel",
    "esc",
    "nice_max",
    "nice_ticks",
    "relative_luminance",
    "wrap_text",
]
