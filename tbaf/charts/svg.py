"""Dependency-free SVG chart primitives.

Charts are derived artifacts. Every chart produced by TBAF is traceable to a
sealed JSON evidence file plus a hash-verified raw CSV; this module only draws
values it is given and never invents data.
"""
from __future__ import annotations

import math
from xml.sax.saxutils import escape

FONT = "Segoe UI, Arial, Helvetica, sans-serif"
PALETTE = [
    "#1f77b4",
    "#d62728",
    "#2ca02c",
    "#9467bd",
    "#ff7f0e",
    "#8c564b",
    "#17becf",
    "#7f7f7f",
]
MUTED = "#6b7280"
GRID = "#e5e7eb"
INK = "#111827"
MISSING = "#d1d5db"


def _fmt(value: float | None, formatter) -> str:
    if value is None:
        return "NOT MEASURED"
    return formatter(value)


def _header(title: str, subtitle: str, width: int, margin: int) -> str:
    return (
        f'<text x="{margin}" y="34" font-family="{FONT}" font-size="20" font-weight="600" fill="{INK}">{escape(title)}</text>'
        f'<text x="{margin}" y="56" font-family="{FONT}" font-size="12" fill="{MUTED}">{escape(subtitle)}</text>'
    )


def _footer(footer: str, height: int, width: int, margin: int) -> str:
    return (
        f'<text x="{margin}" y="{height - 16}" font-family="{FONT}" font-size="10" fill="{MUTED}">'
        f"{escape(footer[:220])}</text>"
    )


def bar_chart(
    *,
    title: str,
    subtitle: str,
    categories: list[str],
    series: list[dict],
    y_label: str,
    formatter=lambda value: f"{value:.3g}",
    footer: str = "",
    width: int = 960,
    height: int = 560,
    note: str | None = None,
    legend_entries: list[dict] | None = None,
) -> str:
    margin_left, margin_right, margin_top, margin_bottom = 90, 30, 90, 130
    plot_width = width - margin_left - margin_right
    plot_height = height - margin_top - margin_bottom
    values = [value for item in series for value in item["values"] if value is not None]
    maximum = max(values) if values else 1.0
    if maximum <= 0:
        maximum = 1.0
    maximum *= 1.15

    parts: list[str] = []
    parts.append(_header(title, subtitle, width, margin_left))
    parts.append(
        f'<line x1="{margin_left}" y1="{margin_top + plot_height}" x2="{margin_left + plot_width}" '
        f'y2="{margin_top + plot_height}" stroke="{INK}" stroke-width="1"/>'
    )
    parts.append(
        f'<line x1="{margin_left}" y1="{margin_top}" x2="{margin_left}" '
        f'y2="{margin_top + plot_height}" stroke="{INK}" stroke-width="1"/>'
    )

    ticks = 5
    for tick in range(ticks + 1):
        value = maximum * tick / ticks
        y = margin_top + plot_height - (value / maximum) * plot_height
        parts.append(
            f'<line x1="{margin_left}" y1="{y:.1f}" x2="{margin_left + plot_width}" y2="{y:.1f}" '
            f'stroke="{GRID}" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{margin_left - 8}" y="{y + 4:.1f}" font-family="{FONT}" font-size="10" '
            f'text-anchor="end" fill="{MUTED}">{escape(formatter(value))}</text>'
        )
    parts.append(
        f'<text x="18" y="{margin_top + plot_height / 2:.1f}" font-family="{FONT}" font-size="11" '
        f'fill="{MUTED}" transform="rotate(-90 18 {margin_top + plot_height / 2:.1f})" '
        f'text-anchor="middle">{escape(y_label)}</text>'
    )

    group_width = plot_width / max(1, len(categories))
    bar_width = min(56.0, group_width * 0.8 / max(1, len(series)))
    for category_index, category in enumerate(categories):
        group_center = margin_left + group_width * (category_index + 0.5)
        for series_index, item in enumerate(series):
            value = item["values"][category_index]
            colors = item.get("colors")
            color = (
                (colors[category_index] if colors and category_index < len(colors) else None)
                or item.get("color")
                or PALETTE[series_index % len(PALETTE)]
            )
            offset = (series_index - (len(series) - 1) / 2) * bar_width
            x = group_center + offset - bar_width / 2
            if value is None:
                bar_height = 4.0
                y = margin_top + plot_height - bar_height
                parts.append(
                    f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_width:.1f}" height="{bar_height}" '
                    f'fill="{MISSING}" stroke="{MUTED}" stroke-width="0.5"/>'
                )
                parts.append(
                    f'<text x="{x + bar_width / 2:.1f}" y="{y - 6:.1f}" font-family="{FONT}" '
                    f'font-size="9" text-anchor="middle" fill="{MUTED}">NM</text>'
                )
            else:
                bar_height = max(1.0, (value / maximum) * plot_height)
                y = margin_top + plot_height - bar_height
                parts.append(
                    f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_width:.1f}" height="{bar_height:.1f}" '
                    f'fill="{color}"/>'
                )
                parts.append(
                    f'<text x="{x + bar_width / 2:.1f}" y="{y - 5:.1f}" font-family="{FONT}" '
                    f'font-size="9" text-anchor="middle" fill="{INK}">{escape(formatter(value))}</text>'
                )
        label = category if len(category) <= 18 else category[:17] + "…"
        parts.append(
            f'<text x="{group_center:.1f}" y="{margin_top + plot_height + 18}" font-family="{FONT}" '
            f'font-size="10" text-anchor="end" fill="{INK}" transform="rotate(-25 {group_center:.1f} '
            f'{margin_top + plot_height + 18})">{escape(label)}</text>'
        )

    legend_y = height - 84
    legend_x = margin_left
    entries = legend_entries if legend_entries is not None else [
        {"name": item["name"], "color": item.get("color") or PALETTE[series_index % len(PALETTE)]}
        for series_index, item in enumerate(series)
    ]
    for entry in entries:
        color = entry["color"]
        parts.append(
            f'<rect x="{legend_x}" y="{legend_y - 10}" width="12" height="12" fill="{color}"/>'
        )
        parts.append(
            f'<text x="{legend_x + 18}" y="{legend_y}" font-family="{FONT}" font-size="11" fill="{INK}">'
            f'{escape(entry["name"])}</text>'
        )
        legend_x += 20 + 8 * len(entry["name"]) + 18
    if any(value is None for item in series for value in item["values"]):
        parts.append(
            f'<text x="{margin_left}" y="{height - 50}" font-family="{FONT}" font-size="10" '
            f'fill="{MUTED}">NM = NOT MEASURED (no data; never zero)</text>'
        )
    if note:
        parts.append(
            f'<text x="{margin_left}" y="{height - 64}" font-family="{FONT}" font-size="10" '
            f'fill="{MUTED}">{escape(note[:180])}</text>'
        )
    parts.append(_footer(footer, height, width, margin_left))
    return _wrap(width, height, parts)


def line_chart(
    *,
    title: str,
    subtitle: str,
    series: list[dict],
    x_label: str,
    y_label: str,
    formatter=lambda value: f"{value:.1f}",
    footer: str = "",
    width: int = 960,
    height: int = 560,
) -> str:
    margin_left, margin_right, margin_top, margin_bottom = 90, 150, 90, 100
    plot_width = width - margin_left - margin_right
    plot_height = height - margin_top - margin_bottom
    xs = [point[0] for item in series for point in item["points"] if point[1] is not None]
    ys = [point[1] for item in series for point in item["points"] if point[1] is not None]
    if not xs or not ys:
        xs, ys = [0, 1], [0, 1]
    x_min, x_max = min(xs), max(xs)
    if x_min == x_max:
        x_max = x_min + 1
    y_max = max(ys) if max(ys) > 0 else 1.0
    y_max *= 1.15

    parts: list[str] = [_header(title, subtitle, width, margin_left)]
    parts.append(
        f'<line x1="{margin_left}" y1="{margin_top + plot_height}" x2="{margin_left + plot_width}" '
        f'y2="{margin_top + plot_height}" stroke="{INK}" stroke-width="1"/>'
    )
    parts.append(
        f'<line x1="{margin_left}" y1="{margin_top}" x2="{margin_left}" y2="{margin_top + plot_height}" '
        f'stroke="{INK}" stroke-width="1"/>'
    )
    ticks = 5
    for tick in range(ticks + 1):
        value = y_max * tick / ticks
        y = margin_top + plot_height - (value / y_max) * plot_height
        parts.append(
            f'<line x1="{margin_left}" y1="{y:.1f}" x2="{margin_left + plot_width}" y2="{y:.1f}" '
            f'stroke="{GRID}" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{margin_left - 8}" y="{y + 4:.1f}" font-family="{FONT}" font-size="10" '
            f'text-anchor="end" fill="{MUTED}">{escape(formatter(value))}</text>'
        )
    for tick in range(ticks + 1):
        value = x_min + (x_max - x_min) * tick / ticks
        x = margin_left + plot_width * tick / ticks
        parts.append(
            f'<text x="{x:.1f}" y="{margin_top + plot_height + 18}" font-family="{FONT}" font-size="10" '
            f'text-anchor="middle" fill="{MUTED}">{escape(formatter(value))}</text>'
        )
    parts.append(
        f'<text x="{margin_left + plot_width / 2:.1f}" y="{height - 60}" font-family="{FONT}" '
        f'font-size="11" fill="{MUTED}" text-anchor="middle">{escape(x_label)}</text>'
    )
    parts.append(
        f'<text x="18" y="{margin_top + plot_height / 2:.1f}" font-family="{FONT}" font-size="11" '
        f'fill="{MUTED}" transform="rotate(-90 18 {margin_top + plot_height / 2:.1f})" '
        f'text-anchor="middle">{escape(y_label)}</text>'
    )

    def px(value: float) -> float:
        return margin_left + (value - x_min) / (x_max - x_min) * plot_width

    def py(value: float) -> float:
        return margin_top + plot_height - (value / y_max) * plot_height

    for series_index, item in enumerate(series):
        color = item.get("color") or PALETTE[series_index % len(PALETTE)]
        segment: list[str] = []
        for x_value, y_value in item["points"]:
            if y_value is None:
                if len(segment) > 1:
                    parts.append(
                        f'<polyline points="{" ".join(segment)}" fill="none" stroke="{color}" stroke-width="2"/>'
                    )
                segment = []
                continue
            segment.append(f"{px(x_value):.1f},{py(y_value):.1f}")
            parts.append(f'<circle cx="{px(x_value):.1f}" cy="{py(y_value):.1f}" r="3" fill="{color}"/>')
        if len(segment) > 1:
            parts.append(
                f'<polyline points="{" ".join(segment)}" fill="none" stroke="{color}" stroke-width="2"/>'
            )
        parts.append(
            f'<rect x="{width - margin_right + 15}" y="{margin_top + 10 + series_index * 22}" width="12" '
            f'height="12" fill="{color}"/>'
        )
        parts.append(
            f'<text x="{width - margin_right + 33}" y="{margin_top + 20 + series_index * 22}" '
            f'font-family="{FONT}" font-size="11" fill="{INK}">{escape(item["name"])}</text>'
        )
    if any(point[1] is None for item in series for point in item["points"]):
        parts.append(
            f'<text x="{margin_left}" y="{height - 44}" font-family="{FONT}" font-size="10" '
            f'fill="{MUTED}">NM = NOT MEASURED (no data; never zero)</text>'
        )
    parts.append(_footer(footer, height, width, margin_left))
    return _wrap(width, height, parts)


def status_matrix(
    *,
    title: str,
    subtitle: str,
    rows: list[str],
    columns: list[str],
    cells: list[list[dict]],
    footer: str = "",
    width: int = 960,
    height: int = 560,
) -> str:
    margin_left, margin_top, margin_right, margin_bottom = 170, 110, 30, 80
    plot_width = width - margin_left - margin_right
    plot_height = height - margin_top - margin_bottom
    column_width = plot_width / max(1, len(columns))
    row_height = plot_height / max(1, len(rows))
    state_fill = {
        "MEASURED": "#bbf7d0",
        "SUPPORTED": "#bbf7d0",
        "NOT APPLICABLE": "#e5e7eb",
        "NOT SUPPORTED": "#fecaca",
        "NOT MEASURED": "#fde68a",
        "PARTIAL": "#fde68a",
    }
    parts: list[str] = [_header(title, subtitle, width, margin_left)]
    for column_index, column in enumerate(columns):
        x = margin_left + column_index * column_width + column_width / 2
        parts.append(
            f'<text x="{x:.1f}" y="{margin_top - 14}" font-family="{FONT}" font-size="10" '
            f'text-anchor="middle" fill="{INK}">{escape(column[:22])}</text>'
        )
    for row_index, row in enumerate(rows):
        y = margin_top + row_index * row_height
        parts.append(
            f'<text x="{margin_left - 10}" y="{y + row_height / 2 + 4:.1f}" font-family="{FONT}" '
            f'font-size="11" text-anchor="end" fill="{INK}">{escape(row)}</text>'
        )
        for column_index, cell in enumerate(cells[row_index]):
            x = margin_left + column_index * column_width
            status = cell.get("status", "NOT MEASURED")
            fill = state_fill.get(status, "#f3f4f6")
            parts.append(
                f'<rect x="{x + 2:.1f}" y="{y + 2:.1f}" width="{column_width - 4:.1f}" '
                f'height="{row_height - 4:.1f}" fill="{fill}" stroke="#ffffff" stroke-width="2"/>'
            )
            label = cell.get("label", status)
            parts.append(
                f'<text x="{x + column_width / 2:.1f}" y="{y + row_height / 2 + 4:.1f}" '
                f'font-family="{FONT}" font-size="10" text-anchor="middle" fill="{INK}">{escape(label[:18])}</text>'
            )
    parts.append(_footer(footer, height, width, margin_left))
    return _wrap(width, height, parts)


def _wrap(width: int, height: int, parts: list[str]) -> str:
    body = "\n".join(parts)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img">\n'
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>\n'
        f"{body}\n</svg>\n"
    )


def ticks_label(value: float) -> str:
    if value == 0:
        return "0"
    if abs(value) >= 1_000_000:
        return f"{value / 1_000_000:.1f}M"
    if abs(value) >= 1_000:
        return f"{value / 1_000:.1f}k"
    if abs(value) < 0.01:
        return f"{value:.2e}"
    if abs(value) < 1:
        return f"{value:.2f}"
    return f"{value:.0f}"


def ms(value: float) -> str:
    return f"{value / 1e6:.2f} ms"


def mbps(value: float) -> str:
    return f"{value / 1e6:.1f} MB/s"


def percent(value: float) -> str:
    return f"{100 * value:.1f}%"


def number(value: float) -> str:
    return f"{value:.2f}"


__all__ = [
    "bar_chart",
    "line_chart",
    "status_matrix",
    "ticks_label",
    "ms",
    "mbps",
    "percent",
    "number",
    "PALETTE",
    "math",
]
