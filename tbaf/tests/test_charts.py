"""Tests for dependency-free SVG rendering and chart provenance."""
from __future__ import annotations

import xml.etree.ElementTree as ET

from charts import svg
from charts.build import _num
from tbaf_common.hashing import sha256_file
from tbaf_common.jsonio import read_json
from tbaf_common.validation import validate


def test_bar_chart_is_valid_svg_and_escapes_markup():
    content = svg.bar_chart(
        title="<script>alert(1)</script>",
        subtitle="a & b",
        categories=["arm<1>"],
        series=[{"name": "x", "values": [1.0, 2.0], "colors": ["#111111", "#222222"]}],
        y_label="value",
        footer="footer",
    )
    assert content.startswith("<svg ")
    assert content.endswith("</svg>\n")
    assert "<script>" not in content
    assert "&lt;script&gt;" in content
    ET.fromstring(content)


def test_bar_chart_keeps_missing_values_visible_as_not_measured():
    content = svg.bar_chart(
        title="t",
        subtitle="s",
        categories=["a", "b"],
        series=[{"name": "x", "values": [1.0, None]}],
        y_label="value",
    )
    assert "NOT MEASURED" in content


def test_line_chart_and_status_matrix_are_valid_svg():
    line = svg.line_chart(
        title="line",
        subtitle="s",
        series=[{"name": "arm", "color": "#123456", "points": [(1, 2.0), (2, 4.0)]}],
        x_label="x",
        y_label="y",
    )
    ET.fromstring(line)
    matrix = svg.status_matrix(
        title="matrix",
        subtitle="s",
        rows=["arm"],
        columns=["round trip"],
        cells=[[{"status": "NOT SUPPORTED", "label": "NOT SUPPORTED"}]],
    )
    ET.fromstring(matrix)
    assert "NOT SUPPORTED" in matrix


def test_numeric_helpers_do_not_turn_missing_into_zero():
    assert _num(None) is None
    assert _num("") is None
    assert _num("NOT MEASURED") is None
    assert _num("NOT APPLICABLE") is None
    assert _num("NOT SUPPORTED") is None
    assert _num("0") == 0.0
    assert _num("1.5") == 1.5


def test_chart_evidence_is_complete_and_hash_verified(ctx, evidence):
    charts = evidence["charts"]
    assert charts["status"] == "COMPLETE"
    assert charts["failures"] == []
    assert charts["failed_chart_count"] == 0
    assert charts["generated_chart_count"] == len(charts["charts"]) == 13
    assert charts["formats"] == ["svg"]
    ids = set()
    for chart in charts["charts"]:
        assert chart["status"] == "generated"
        assert chart["id"] not in ids
        ids.add(chart["id"])
        assert len(chart["sha256"]) == 64
        assert len(chart["script_sha256"]) == 64
        assert len(chart["config_sha256"]) == 64
        assert chart["sources"]
        path = ctx.project_root / chart["path"]
        assert path.exists()
        assert sha256_file(path) == chart["sha256"]
        assert path.stat().st_size == chart["bytes"]
        content = path.read_text(encoding="utf-8")
        ET.fromstring(content)
        assert "NaN" not in content and "Infinity" not in content
        for source in chart["sources"]:
            source_path = ctx.project_root / source["path"]
            assert source_path.exists()
            assert sha256_file(source_path) == source["sha256"]


def test_chart_manifest_validates_against_schema(ctx, evidence):
    schema = read_json(ctx.project_root / "schemas" / "chart_manifest.schema.json")
    assert validate(evidence["charts"], schema) == []
