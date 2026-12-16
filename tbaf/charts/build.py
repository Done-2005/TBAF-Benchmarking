"""Chart generation from verified evidence.

Charts read only sealed evidence documents and their hash-verified raw CSVs.
Every chart records its sources, source hashes, script hash, config hash and
status. Failures are preserved with tracebacks and produce no chart file.
"""
from __future__ import annotations

import statistics
import traceback
from pathlib import Path
from typing import Any, Callable

from charts import svg
from tbaf_common.context import Context
from tbaf_common.errors import HashMismatchError
from tbaf_common.hashing import sha256_bytes, sha256_file
from tbaf_common.integrity import seal
from tbaf_common.jsonio import read_csv, write_json
from performance.bench import describe
from tbaf_common.runrecord import failure_details


def _num(value: Any) -> float | None:
    if value in (None, "", "NOT MEASURED", "NOT APPLICABLE", "NOT SUPPORTED"):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _arm_colors(arms: list[str]) -> dict[str, str]:
    return {arm: svg.PALETTE[index % len(svg.PALETTE)] for index, arm in enumerate(arms)}


def _check_recorded(payload: dict[str, Any], key: str, actual: str, label: str) -> None:
    recorded = (payload.get("integrity", {}).get("inputs", {}).get(key) or {}).get("sha256")
    if recorded != actual:
        raise HashMismatchError(f"{label} changed since {payload.get('schema')} was sealed")


def load_verified_inputs(ctx: Context) -> dict[str, Any]:
    intrinsic = ctx.load_sealed("intrinsic/tokenizer_quality.json")
    performance = ctx.load_sealed("performance/performance_raw.json")
    robustness = ctx.load_sealed("robustness/robustness.json")

    intrinsic_csv = ctx.evidence_root / "intrinsic" / "tokenizer_quality.csv"
    performance_csv = ctx.evidence_root / "performance" / "performance_raw.csv"
    intrinsic_csv_hash = sha256_file(intrinsic_csv)
    performance_csv_hash = sha256_file(performance_csv)
    if intrinsic.get("artifacts", {}).get("csv", {}).get("sha256") != intrinsic_csv_hash:
        raise HashMismatchError("intrinsic CSV hash does not match its sealed JSON record")
    if performance.get("artifacts", {}).get("raw_csv", {}).get("sha256") != performance_csv_hash:
        raise HashMismatchError("performance CSV hash does not match its sealed JSON record")

    _check_recorded(
        performance,
        "tokenizer_quality",
        sha256_file(ctx.evidence_root / "intrinsic" / "tokenizer_quality.json"),
        "intrinsic/tokenizer_quality.json",
    )
    _check_recorded(
        performance,
        "tokenizer_identity",
        sha256_file(ctx.evidence_root / "tokenizer_identity" / "tokenizer_identity.json"),
        "tokenizer_identity/tokenizer_identity.json",
    )
    _check_recorded(
        robustness,
        "performance",
        sha256_file(ctx.evidence_root / "performance" / "performance_raw.json"),
        "performance/performance_raw.json",
    )
    _check_recorded(
        robustness,
        "intrinsic",
        sha256_file(ctx.evidence_root / "intrinsic" / "tokenizer_quality.json"),
        "intrinsic/tokenizer_quality.json",
    )

    return {
        "intrinsic": intrinsic,
        "performance": performance,
        "robustness": robustness,
        "intrinsic_json_sha": sha256_file(ctx.evidence_root / "intrinsic" / "tokenizer_quality.json"),
        "intrinsic_csv_sha": intrinsic_csv_hash,
        "performance_json_sha": sha256_file(ctx.evidence_root / "performance" / "performance_raw.json"),
        "performance_csv_sha": performance_csv_hash,
        "robustness_json_sha": sha256_file(ctx.evidence_root / "robustness" / "robustness.json"),
        "intrinsic_rows": read_csv(intrinsic_csv),
        "performance_rows": read_csv(performance_csv),
    }


def _sources(kind: str, inputs: dict[str, Any]) -> list[dict[str, str]]:
    intrinsic = [
        {"path": "evidence/intrinsic/tokenizer_quality.json", "sha256": inputs["intrinsic_json_sha"]},
        {"path": "evidence/intrinsic/tokenizer_quality.csv", "sha256": inputs["intrinsic_csv_sha"]},
    ]
    performance = [
        {"path": "evidence/performance/performance_raw.json", "sha256": inputs["performance_json_sha"]},
        {"path": "evidence/performance/performance_raw.csv", "sha256": inputs["performance_csv_sha"]},
    ]
    robustness = [{"path": "evidence/robustness/robustness.json", "sha256": inputs["robustness_json_sha"]}]
    if kind == "intrinsic":
        return intrinsic
    if kind == "performance":
        return performance
    if kind == "robustness":
        return robustness
    return intrinsic + performance


def _intrinsic_value(rows: list[dict[str, str]], arm: str, split: str, column: str) -> float | None:
    for row in rows:
        if row["arm_id"] == arm and row["split"] == split:
            return _num(row.get(column))
    return None


def _latency_samples(rows: list[dict[str, str]], arm: str, phase: str) -> list[int]:
    return [
        int(row[phase])
        for row in rows
        if row["arm_id"] == arm and row["measurement"] == "document" and row[phase] not in ("", "None")
    ]


def _scaling_values(rows: list[dict[str, str]], arm: str) -> list[tuple[int, float]]:
    grouped: dict[int, list[int]] = {}
    for row in rows:
        if row["arm_id"] == arm and row["measurement"] == "scaling":
            words = int(row["document_words"])
            grouped.setdefault(words, []).append(int(row["encode_ns"]))
    return [(words, statistics.median(values)) for words, values in sorted(grouped.items())]


def build_charts(ctx: Context, inputs: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    intrinsic = inputs["intrinsic"]
    performance = inputs["performance"]
    robustness = inputs["robustness"]
    intrinsic_rows = inputs["intrinsic_rows"]
    performance_rows = inputs["performance_rows"]
    arms = [definition["arm_id"] for definition in ctx.config["arms"]]
    colors = _arm_colors(arms)
    primary = ctx.config["intrinsic"]["primary_split"]
    split = performance.get("split") or ctx.config["performance"]["split"]

    charts: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    script_hash = sha256_bytes(
        (ctx.project_path("charts/svg.py")).read_bytes() + (ctx.project_path("charts/build.py")).read_bytes()
    )
    footer_base = f"config sha256={ctx.config_sha256[:16]}…  code sha256={ctx.code_sha256[:16]}…  script sha256={script_hash[:16]}…"

    def emit(
        chart_id: str,
        title: str,
        banner: str,
        kind: str,
        builder: Callable[[], tuple[str, dict[str, Any]]],
        note: str | None = None,
    ) -> None:
        try:
            content, summary = builder()
            path = ctx.project_root / "charts" / f"{chart_id}.svg"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8", newline="\n")
            charts.append(
                {
                    "id": chart_id,
                    "title": title,
                    "status": "generated",
                    "path": f"charts/{chart_id}.svg",
                    "sha256": sha256_file(path),
                    "bytes": path.stat().st_size,
                    "width": ctx.config["charts"]["width"],
                    "height": ctx.config["charts"]["height"],
                    "sources": _sources(kind, inputs),
                    "script_sha256": script_hash,
                    "config_sha256": ctx.config_sha256,
                    "code_sha256": ctx.code_sha256,
                    "data_summary": summary,
                    "note": note,
                }
            )
        except Exception as exc:  # noqa: BLE001 - preserved, not hidden
            failures.append(
                {
                    "id": chart_id,
                    "title": title,
                    "status": "failed",
                    "sources": _sources(kind, inputs),
                    "script_sha256": script_hash,
                    "config_sha256": ctx.config_sha256,
                    "error": failure_details(exc),
                }
            )

    def single_metric(
        column: str,
        title: str,
        subtitle: str,
        y_label: str,
        formatter,
        note: str | None = None,
        extra_status_column: str | None = None,
    ):
        def builder():
            values = [_intrinsic_value(intrinsic_rows, arm, primary, column) for arm in arms]
            summary = {"split": primary, "column": column, "values": dict(zip(arms, values))}
            if extra_status_column:
                summary["statuses"] = {
                    arm: next(
                        (
                            row.get(extra_status_column)
                            for row in intrinsic_rows
                            if row["arm_id"] == arm and row["split"] == primary
                        ),
                        None,
                    )
                    for arm in arms
                }
            content = svg.bar_chart(
                title=title,
                subtitle=subtitle,
                categories=arms,
                series=[{"name": column, "values": values, "colors": [colors[arm] for arm in arms]}],
                y_label=y_label,
                formatter=formatter,
                footer=footer_base,
                width=ctx.config["charts"]["width"],
                height=ctx.config["charts"]["height"],
                note=note,
                legend_entries=[{"name": arm, "color": colors[arm]} for arm in arms],
            )
            return content, summary

        return builder

    emit(
        "vocab_size_by_arm",
        "Vocabulary size by tokenizer identity",
        f"Declared vocabulary size · split={primary}",
        "intrinsic",
        single_metric("vocab_size", "Vocabulary size by tokenizer identity", f"Declared vocabulary size · split={primary}", "tokens", svg.ticks_label, "Vocabulary sizes are not comparable as quality: granularity differs by design."),
        note="Vocabulary size is a design property, not a quality score.",
    )
    emit(
        "tokens_per_100_words",
        "Token fertility: tokens per 100 words",
        f"Primary split: {primary} · all emitted tokens including EOS",
        "intrinsic",
        single_metric("tokens_per_100_words", "Token fertility: tokens per 100 words", f"Primary split: {primary} · all emitted tokens including EOS", "tokens per 100 words", svg.number, "Higher values mean finer granularity; not inherently better or worse."),
    )
    emit(
        "bytes_per_token",
        "Bytes per token",
        f"Primary split: {primary} · UTF-8 source bytes / emitted tokens",
        "intrinsic",
        single_metric("bytes_per_token", "Bytes per token", f"Primary split: {primary} · UTF-8 source bytes / emitted tokens", "bytes/token", svg.number),
    )
    emit(
        "unknown_token_rate",
        "Unknown-token rate",
        f"Primary split: {primary} · emitted UNK IDs / emitted tokens; NOT MEASURED remains visible",
        "intrinsic",
        single_metric("unknown_token_rate", "Unknown-token rate", f"Primary split: {primary} · emitted UNK IDs / emitted tokens; NOT MEASURED remains visible", "rate", svg.percent, "Byte-level tokenizers have no UNK by construction; char-level UNK counts unseen characters."),
    )
    emit(
        "exact_round_trip_rate",
        "Exact round-trip rate under each declared contract",
        f"Primary split: {primary} · null bars mean the contract is NOT SUPPORTED, not zero",
        "intrinsic",
        single_metric("exact_round_trip_rate", "Exact round-trip rate under each declared contract", f"Primary split: {primary} · null bars mean the contract is NOT SUPPORTED, not zero", "fraction exact", svg.percent, "RTF decodes to structured atoms; source-text round-trip is not a declared capability.", extra_status_column="round_trip_status"),
        note="NOT SUPPORTED is not zero: see evidence/intrinsic/tokenizer_quality.json.",
    )
    emit(
        "char_preservation",
        "Character preservation (multiset F1)",
        f"Primary split: {primary} · derived surface text vs source; RTF omits structural atoms",
        "intrinsic",
        single_metric("mean_char_multiset_f1", "Character preservation (multiset F1)", f"Primary split: {primary} · derived surface text vs source; RTF omits structural atoms", "F1", svg.percent, "Derived diagnostic, not a round-trip claim."),
    )

    def latency_builder():
        series = []
        summary: dict[str, Any] = {"split": split, "unit": "milliseconds", "values": {}}
        for phase, colour in (("p50_ns", "#1f77b4"), ("p95_ns", "#ff7f0e"), ("p99_ns", "#d62728")):
            values = []
            for arm in arms:
                samples = _latency_samples(performance_rows, arm, "encode_ns")
                values.append(describe(samples).get(phase))
            series.append({"name": phase.replace("_ns", "").upper(), "values": values, "color": colour})
        for arm in arms:
            samples = _latency_samples(performance_rows, arm, "encode_ns")
            summary["values"][arm] = describe(samples)
        content = svg.bar_chart(
            title="Encode latency percentiles",
            subtitle=f"Per document · split={split} · nearest-rank percentiles · runs={performance.get('runs')}",
            categories=arms,
            series=series,
            y_label="milliseconds",
            formatter=svg.ms,
            footer=footer_base,
            width=ctx.config["charts"]["width"],
            height=ctx.config["charts"]["height"],
            note="Host-dependent microbenchmark; not a transferable performance claim.",
        )
        return content, summary

    emit(
        "encode_latency_percentiles",
        "Encode latency percentiles",
        f"Per document · split={split} · live host",
        "performance",
        latency_builder,
    )

    def decode_latency_builder():
        series = []
        summary: dict[str, Any] = {"split": split, "unit": "milliseconds", "values": {}}
        for phase, colour in (("p50_ns", "#1f77b4"), ("p95_ns", "#ff7f0e"), ("p99_ns", "#d62728")):
            values = []
            for arm in arms:
                samples = _latency_samples(performance_rows, arm, "decode_ns")
                values.append(describe(samples).get(phase))
            series.append({"name": phase.replace("_ns", "").upper(), "values": values, "color": colour})
        for arm in arms:
            summary["values"][arm] = describe(_latency_samples(performance_rows, arm, "decode_ns"))
        content = svg.bar_chart(
            title="Decode latency percentiles",
            subtitle=f"Per document · split={split} · nearest-rank percentiles · runs={performance.get('runs')}",
            categories=arms,
            series=series,
            y_label="milliseconds",
            formatter=svg.ms,
            footer=footer_base,
            width=ctx.config["charts"]["width"],
            height=ctx.config["charts"]["height"],
            note="Decode outputs differ structurally by tokenizer; latency alone is not a quality claim.",
        )
        return content, summary

    emit("decode_latency_percentiles", "Decode latency percentiles", f"Per document · split={split}", "performance", decode_latency_builder)

    def throughput_builder():
        values = []
        for arm in arms:
            result = performance.get("results", {}).get(arm, {})
            values.append((result.get("throughput") or {}).get("encode_bytes_per_second"))
        content = svg.bar_chart(
            title="Encode throughput",
            subtitle=f"UTF-8 source bytes per second · split={split}",
            categories=arms,
            series=[{"name": "MB/s", "values": values, "colors": [colors[arm] for arm in arms]}],
            y_label="MB/s",
            formatter=svg.mbps,
            footer=footer_base,
            width=ctx.config["charts"]["width"],
            height=ctx.config["charts"]["height"],
            legend_entries=[{"name": arm, "color": colors[arm]} for arm in arms],
        )
        return content, {"split": split, "values": dict(zip(arms, values))}

    emit("encode_throughput", "Encode throughput", f"UTF-8 bytes/s · split={split}", "performance", throughput_builder)

    def memory_builder():
        values = []
        for arm in arms:
            memory = (performance.get("results", {}).get(arm, {}) or {}).get("memory", {})
            values.append(memory.get("encode_peak_bytes"))
        content = svg.bar_chart(
            title="Peak Python allocation during full-split encode",
            subtitle="tracemalloc peak · not process RSS",
            categories=arms,
            series=[{"name": "peak bytes", "values": values, "colors": [colors[arm] for arm in arms]}],
            y_label="megabytes",
            formatter=lambda value: f"{value / 1e6:.2f} MB",
            footer=footer_base,
            width=ctx.config["charts"]["width"],
            height=ctx.config["charts"]["height"],
            legend_entries=[{"name": arm, "color": colors[arm]} for arm in arms],
            note="Excludes interpreter baseline and native allocations not tracked by tracemalloc.",
        )
        return content, {"values": dict(zip(arms, values))}

    emit("encode_peak_memory", "Peak allocation during full-split encode", "tracemalloc · not process RSS", "performance", memory_builder)

    def scaling_builder():
        series = []
        summary: dict[str, Any] = {"values_ms": {}}
        for arm in arms:
            points = _scaling_values(performance_rows, arm)
            series.append(
                {
                    "name": arm,
                    "color": colors[arm],
                    "points": [(words, value / 1e6) for words, value in points],
                }
            )
            summary["values_ms"][arm] = {str(words): value / 1e6 for words, value in points}
        content = svg.line_chart(
            title="Encode latency vs input length",
            subtitle="Median encode latency over repeated inputs · split=" + split,
            series=series,
            x_label="input words",
            y_label="median encode latency (ms)",
            formatter=svg.ticks_label,
            footer=footer_base,
            width=ctx.config["charts"]["width"],
            height=ctx.config["charts"]["height"],
        )
        return content, summary

    emit("encode_length_scaling", "Encode latency vs input length", "Input-length scaling", "performance", scaling_builder)

    def status_builder():
        column_map = [
            ("byte coverage", "byte_coverage_status"),
            ("word-form coverage", "word_form_coverage_status"),
            ("round trip", None),
            ("source-word OOV", None),
        ]
        cells: list[list[dict]] = []
        for arm in arms:
            arm_result = intrinsic.get("results", {}).get(arm, {}).get("splits", {}).get(primary, {})
            row = []
            for _, column in column_map:
                if column is not None:
                    status = arm_result.get(column, "NOT MEASURED")
                elif _ == "round trip":
                    status = (arm_result.get("round_trip") or {}).get("status", "NOT MEASURED")
                else:
                    status = (arm_result.get("source_word_oov") or {}).get("status", "NOT MEASURED")
                row.append({"status": status, "label": status})
            cells.append(row)
        content = svg.status_matrix(
            title="Capability status matrix",
            subtitle=f"Primary split: {primary} · statuses distinguish NOT SUPPORTED, NOT APPLICABLE and NOT MEASURED",
            rows=arms,
            columns=[name for name, _ in column_map],
            cells=cells,
            footer=footer_base,
            width=ctx.config["charts"]["width"],
            height=ctx.config["charts"]["height"],
        )
        return content, {"cells": cells, "columns": [name for name, _ in column_map]}

    emit("capability_status_matrix", "Capability status matrix", "Measured vs not supported vs not applicable", "intrinsic", status_builder)

    def findings_builder():
        values = []
        for arm in arms:
            summary = (robustness.get("results", {}).get(arm, {}) or {}).get("summary", {})
            values.append(summary.get("finding_count"))
        content = svg.bar_chart(
            title="Robustness findings by tokenizer identity",
            subtitle="Count of recorded probe findings; not a severity score",
            categories=arms,
            series=[{"name": "findings", "values": values, "colors": [colors[arm] for arm in arms]}],
            y_label="findings",
            formatter=svg.ticks_label,
            footer=footer_base,
            width=ctx.config["charts"]["width"],
            height=ctx.config["charts"]["height"],
            legend_entries=[{"name": arm, "color": colors[arm]} for arm in arms],
            note="A count of recorded observations, not a quality ranking.",
        )
        return content, {"values": dict(zip(arms, values))}

    emit("robustness_findings", "Robustness findings by tokenizer identity", "Recorded probe findings", "robustness", findings_builder)

    return charts, failures


def run(ctx: Context, run_id: str) -> dict[str, Any]:
    inputs = load_verified_inputs(ctx)
    charts, failures = build_charts(ctx, inputs)
    payload = {
        "schema": "tbaf.chart_manifest.v1",
        "status": "COMPLETE" if not failures else "PARTIAL",
        "formats": ctx.config["charts"]["formats"],
        "charts": charts,
        "failures": failures,
        "generated_chart_count": len(charts),
        "failed_chart_count": len(failures),
        "policy": [
            "Charts are derived artifacts generated only from sealed evidence with hash-verified raw CSVs.",
            "A failed chart is preserved with its traceback and does not produce an SVG.",
            "No chart converts a missing measurement into zero.",
        ],
        "inputs": {
            "intrinsic_json": inputs["intrinsic_json_sha"],
            "intrinsic_csv": inputs["intrinsic_csv_sha"],
            "performance_json": inputs["performance_json_sha"],
            "performance_csv": inputs["performance_csv_sha"],
            "robustness_json": inputs["robustness_json_sha"],
        },
    }
    sealed = seal(
        payload,
        run_id=run_id,
        config_sha256=ctx.config_sha256,
        code_sha256=ctx.code_sha256,
        inputs={
            "intrinsic": {"path": "intrinsic/tokenizer_quality.json", "sha256": inputs["intrinsic_json_sha"]},
            "performance": {"path": "performance/performance_raw.json", "sha256": inputs["performance_json_sha"]},
            "robustness": {"path": "robustness/robustness.json", "sha256": inputs["robustness_json_sha"]},
            "config": {
                "path": "configs/tbaf_config.json",
                "sha256": sha256_file(ctx.project_root / "configs" / "tbaf_config.json"),
            },
        },
    )
    write_json(ctx.evidence_path("charts", "chart_manifest.json"), sealed)
    return sealed
