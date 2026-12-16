"""Tests for performance benchmarking, percentile rules and evidence."""
from __future__ import annotations

from tbaf_common.documents import split_text
from tbaf_common.jsonio import read_csv
from performance.bench import benchmark_arm, describe, percentile


def test_percentile_uses_nearest_rank():
    values = list(range(1, 11))
    assert percentile(values, 0) == 1
    assert percentile(values, 50) == 5
    assert percentile(values, 95) == 10
    assert percentile(values, 99) == 10
    assert percentile(values, 100) == 10
    assert percentile([], 50) is None


def test_describe_reports_counts_and_dispersion():
    stats = describe([3, 1, 2])
    assert stats["n"] == 3
    assert stats["min_ns"] == 1
    assert stats["max_ns"] == 3
    assert stats["p50_ns"] == 2
    assert stats["stdev_ns"] is not None
    assert describe([7])["stdev_ns"] is None


def test_benchmark_arm_collects_required_samples(ctx, char_adapter, test_documents):
    documents = test_documents[:6]
    result = benchmark_arm(
        char_adapter,
        documents,
        runs=5,
        warmup_runs=1,
        scaling_lengths=[4, 8],
        scaling_repeats=3,
        words_pool=split_text(ctx, "test").split(),
    )
    assert result["documents_per_run"] == len(documents)
    assert result["runs"] == 5
    assert result["warmup_runs"] == 1
    assert result["samples"]["encode"] == len(documents) * 5
    assert result["samples"]["decode"] == len(documents) * 5
    assert len(result["raw_rows"]) == len(documents) * 5 + 2 * 3
    assert [point["input_words"] for point in result["scaling"]] == [4, 8]
    assert all(point["encode"]["n"] == 3 for point in result["scaling"])
    assert result["latency"]["encode"]["p50_ns"] <= result["latency"]["encode"]["p95_ns"]
    assert result["throughput"]["encode_bytes_per_second"] > 0
    assert result["memory"]["encode_peak_bytes"] > 0
    assert result["determinism_within_process"]["identical"] is True
    assert result["methodology"]["timer"] == "time.perf_counter_ns"


def test_benchmark_rejects_scaling_length_beyond_input(char_adapter):
    try:
        benchmark_arm(
            char_adapter,
            [],
            runs=5,
            warmup_runs=0,
            scaling_lengths=[5],
            scaling_repeats=1,
            words_pool=["a", "b"],
        )
    except ValueError as exc:
        assert "not enough words" in str(exc)
    else:  # pragma: no cover - explicit failure if the guard disappears
        raise AssertionError("benchmark accepted an impossible scaling length")


def test_configured_run_count_meets_minimum(ctx):
    performance = ctx.config["performance"]
    assert performance["runs"] >= 5
    assert performance["runs"] >= performance["min_runs"]
    assert performance["warmup_runs"] >= 0
    assert performance["scaling_repeats"] >= 1


def test_performance_evidence_is_complete_and_consistent(ctx, evidence):
    performance = evidence["performance"]
    assert performance["status"] == "COMPLETE"
    assert performance["failures"] == []
    assert performance["missing_required_arms"] == []
    assert performance["runs"] >= 5
    assert performance["warmup_runs"] == 2
    assert set(performance["results"]) == {
        "rtf_published",
        "rtf_candidate",
        "aww_candidate",
        "bpe_reference",
        "char_reference",
    }
    for arm, result in performance["results"].items():
        assert result["samples"]["encode"] == result["documents_per_run"] * result["runs"]
        assert result["samples"]["decode"] == result["documents_per_run"] * result["runs"]
        assert result["latency"]["encode"]["p50_ns"] <= result["latency"]["encode"]["p95_ns"]
        assert result["latency"]["encode"]["p95_ns"] <= result["latency"]["encode"]["p99_ns"]
        assert result["throughput"]["encode_bytes_per_second"] > 0
        assert result["memory"]["encode_peak_bytes"] > 0
        assert result["determinism_within_process"]["identical"] is True
        assert len(result["scaling"]) == len(ctx.config["performance"]["scaling_word_lengths"])
        for point in result["scaling"]:
            assert point["encode"]["n"] == ctx.config["performance"]["scaling_repeats"]
        assert performance["sample_counts"][arm]["encode"] == result["samples"]["encode"]
    assert performance["hardware"]["cpu"]["logical_cores"] >= 1
    assert performance["environment"]["python"]["ver"][0] == 3
    assert "not process RSS" in performance["memory_method"]


def test_performance_csv_hashes_and_row_counts(ctx, evidence):
    performance = evidence["performance"]
    rows = read_csv(ctx.evidence_root / "performance" / "performance_raw.csv")
    expected = sum(
        result["documents_per_run"] * result["runs"]
        + len(result["scaling"]) * ctx.config["performance"]["scaling_repeats"]
        for result in performance["results"].values()
    )
    assert len(rows) == expected
    assert performance["artifacts"]["raw_csv"]["rows"] == expected
    assert {row["measurement"] for row in rows} == {"document", "scaling"}
    assert all(int(row["encode_ns"]) >= 0 for row in rows)
    assert all(int(row["decode_ns"]) >= 0 for row in rows)
