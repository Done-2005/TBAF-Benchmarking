"""Research-report generation from sealed evidence.

The report separates measured results from interpretation, hypotheses,
limitations, confounders, unanswered questions and explicitly NOT MEASURED
fields. It never computes an aggregate score and never declares a winner.
"""
from __future__ import annotations

import datetime as _dt
from typing import Any

from tbaf_common.context import Context
from tbaf_common.errors import HashMismatchError
from tbaf_common.hashing import sha256_file
from tbaf_common.integrity import input_record, seal
from tbaf_common.jsonio import write_json


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "NOT MEASURED"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        if value == 0:
            return "0"
        if abs(value) >= 1000:
            return f"{value:,.2f}"
        if abs(value) < 0.001:
            return f"{value:.3e}"
        return f"{value:.{digits}f}"
    return str(value)


def _status(value: Any) -> str:
    return str(value) if value is not None else "NOT MEASURED"


def _table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(cell).replace("|", "\\|") for cell in row) + " |")
    return "\n".join(lines)


def _verify_chain(ctx: Context) -> dict[str, Any]:
    corpus = ctx.load_sealed("corpus/corpus_manifest.json")
    identity = ctx.load_sealed("tokenizer_identity/tokenizer_identity.json")
    intrinsic = ctx.load_sealed("intrinsic/tokenizer_quality.json")
    performance = ctx.load_sealed("performance/performance_raw.json")
    robustness = ctx.load_sealed("robustness/robustness.json")
    charts = ctx.load_sealed("charts/chart_manifest.json")

    intrinsic_csv = ctx.evidence_root / "intrinsic" / "tokenizer_quality.csv"
    performance_csv = ctx.evidence_root / "performance" / "performance_raw.csv"
    if intrinsic["artifacts"]["csv"]["sha256"] != sha256_file(intrinsic_csv):
        raise HashMismatchError("intrinsic CSV no longer matches its sealed record")
    if performance["artifacts"]["raw_csv"]["sha256"] != sha256_file(performance_csv):
        raise HashMismatchError("performance CSV no longer matches its sealed record")

    for chart in charts.get("charts", []):
        path = ctx.project_root / chart["path"]
        if not path.exists():
            raise HashMismatchError(f"recorded chart is missing: {chart['path']}")
        if sha256_file(path) != chart["sha256"]:
            raise HashMismatchError(f"chart changed after the chart manifest was sealed: {chart['path']}")

    return {
        "corpus": corpus,
        "identity": identity,
        "intrinsic": intrinsic,
        "performance": performance,
        "robustness": robustness,
        "charts": charts,
        "hashes": {
            "corpus_manifest": sha256_file(ctx.evidence_root / "corpus" / "corpus_manifest.json"),
            "tokenizer_identity": sha256_file(ctx.evidence_root / "tokenizer_identity" / "tokenizer_identity.json"),
            "tokenizer_quality_json": sha256_file(ctx.evidence_root / "intrinsic" / "tokenizer_quality.json"),
            "tokenizer_quality_csv": sha256_file(intrinsic_csv),
            "performance_json": sha256_file(ctx.evidence_root / "performance" / "performance_raw.json"),
            "performance_csv": sha256_file(performance_csv),
            "robustness_json": sha256_file(ctx.evidence_root / "robustness" / "robustness.json"),
            "chart_manifest": sha256_file(ctx.evidence_root / "charts" / "chart_manifest.json"),
        },
    }


def build_report(ctx: Context, run_id: str) -> tuple[str, dict[str, Any]]:
    chain = _verify_chain(ctx)
    corpus = chain["corpus"]
    identity = chain["identity"]
    intrinsic = chain["intrinsic"]
    performance = chain["performance"]
    robustness = chain["robustness"]
    charts = chain["charts"]
    primary = intrinsic["primary_split"]
    arms = [definition["arm_id"] for definition in ctx.config["arms"]]
    generated_at = _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")

    lines: list[str] = []
    lines.append(f"# {ctx.config['reports']['title']}")
    lines.append("")
    lines.append(
        "Tokenizer-intrinsic benchmarking and analysis only. This report contains no downstream "
        "model-behaviour measurement, no aggregate quality score, and no winner declaration."
    )
    lines.append("")
    lines.append("## Document control")
    lines.append("")
    lines.append(
        _table(
            ["Field", "Value"],
            [
                ["Report run ID", run_id],
                ["Generated at (UTC)", generated_at],
                ["Protocol version", ctx.config["protocol_version"]],
                ["Config SHA-256", ctx.config_sha256],
                ["Code SHA-256", ctx.code_sha256],
                ["Corpus manifest SHA-256", chain["hashes"]["corpus_manifest"]],
                ["Tokenizer identity SHA-256", chain["hashes"]["tokenizer_identity"]],
                ["Overall identity SHA-256", identity["overall_identity_sha256"]],
                ["Intrinsic JSON SHA-256", chain["hashes"]["tokenizer_quality_json"]],
                ["Intrinsic CSV SHA-256", chain["hashes"]["tokenizer_quality_csv"]],
                ["Performance JSON SHA-256", chain["hashes"]["performance_json"]],
                ["Performance CSV SHA-256", chain["hashes"]["performance_csv"]],
                ["Robustness JSON SHA-256", chain["hashes"]["robustness_json"]],
                ["Chart manifest SHA-256", chain["hashes"]["chart_manifest"]],
            ],
        )
    )
    lines.append("")
    lines.append("Raw machine-readable evidence is the source of truth. Charts and this report are derived artifacts.")
    lines.append("")

    lines.append("## Scope and preregistered protocol")
    lines.append("")
    lines.append(
        "The unit of measurement is a fixed word window of "
        f"{ctx.config['fitting']['document_words']} whitespace-delimited words. All tokenizers are fitted "
        f"on the `{ctx.config['fitting']['split']}` split only. Intrinsic metrics are reported for the "
        f"`{', '.join(intrinsic['splits'])}` splits, with `{primary}` designated as the primary reporting split. "
        f"Performance is measured on the `{performance['split']}` split over {performance['runs']} runs after "
        f"{performance['warmup_runs']} warm-up runs. No test split is used for fitting."
    )
    lines.append("")
    lines.append(
        "The following outcomes were fixed before measurement: tokenizer-intrinsic metrics and downstream "
        "model-behaviour metrics are never combined; no aggregate score is computed; a missing capability is "
        "reported as NOT SUPPORTED, NOT APPLICABLE or NOT MEASURED and is never converted to zero."
    )
    lines.append("")

    lines.append("## Corpus")
    lines.append("")
    lines.append(
        _table(
            ["Split", "Words", "Characters", "Unique words", "Bytes", "SHA-256"],
            [
                [
                    split,
                    record["statistics"]["words"],
                    record["statistics"]["characters"],
                    record["statistics"]["unique_words"],
                    record["file"]["bytes"],
                    record["file"]["sha256"],
                ]
                for split, record in corpus["splits"].items()
            ],
        )
    )
    lines.append("")
    provenance = corpus["provenance"]
    lines.append(
        f"Source: {provenance['source']} ({provenance['license']}). Rights basis: {provenance['rights_basis']} "
        f"Declared domain labels: {', '.join(corpus['domain_labels'])}. Upstream raw hash verification status: "
        f"{corpus['upstream_verification'].get('status')}."
    )
    lines.append("")
    overlap_rows = []
    for split, record in corpus["splits"].items():
        overlap = record.get("overlap_vs_train")
        if overlap:
            overlap_rows.append(
                [
                    split,
                    overlap["types"],
                    overlap["types_unseen_in_train"],
                    _fmt(overlap["type_oov_rate_vs_train"]),
                    overlap["tokens"],
                    overlap["tokens_unseen_in_train"],
                    _fmt(overlap["token_oov_rate_vs_train"]),
                ]
            )
    if overlap_rows:
        lines.append("Train-to-evaluation word-form overlap (a corpus property, not a tokenizer property):")
        lines.append("")
        lines.append(
            _table(
                ["Split", "Types", "Types unseen in train", "Type OOV rate", "Tokens", "Tokens unseen in train", "Token OOV rate"],
                overlap_rows,
            )
        )
        lines.append("")
    lines.append(
        "Excluded candidates: "
        + "; ".join(
            f"{item['path']} ({item['status']}: {item['reason']})" for item in corpus["excluded_candidates"]
        )
        + "."
    )
    lines.append("")

    lines.append("## Tokenizer identities")
    lines.append("")
    identity_rows = []
    for arm in identity["arms"]:
        identity_rows.append(
            [
                arm["arm_id"],
                arm["role"],
                arm.get("version"),
                arm["identity_status"],
                arm["artifact"]["actual_sha256"][:16] + "…",
                arm["artifact"]["hash_status"],
                arm["vocab_size"],
                arm["vocab_sha256"][:16] + "…",
                arm["declared_round_trip"]["contract"],
                _status(arm["declared_round_trip"]["status"]),
            ]
        )
    lines.append(
        _table(
            ["Arm", "Role", "Version", "Identity status", "Artifact SHA-256", "Hash", "Vocab", "Vocab SHA-256", "Declared round-trip", "Status"],
            identity_rows,
        )
    )
    lines.append("")
    lines.append(
        "Published, candidate and reference identities are kept separate. Each identity was loaded from its "
        "declared artifact, hash-verified, and fitted on the declared training split. Failures are recorded in "
        "`evidence/tokenizer_identity/tokenizer_identity.json`; there is no fallback tokenizer."
    )
    lines.append("")
    if identity.get("failures"):
        lines.append("Identity failures:")
        lines.append("")
        for failure in identity["failures"]:
            lines.append(f"- `{failure['arm_id']}`: {failure['error']['type']}: {failure['error']['message']}")
        lines.append("")

    lines.append("## Measured intrinsic results")
    lines.append("")
    lines.append(
        "Tokens include every emitted ID, including EOS and other specials. A word is a `str.split()` token of "
        "the declared split. `source_word_oov` is a closed-vocabulary measure and is NOT APPLICABLE to "
        "compositional tokenizers. Byte coverage is only defined for tokenizers that declare a byte-fallback "
        "contract."
    )
    lines.append("")
    for split in intrinsic["splits"]:
        rows = []
        for arm in arms:
            result = intrinsic["results"].get(arm, {}).get("splits", {}).get(split)
            if result is None:
                rows.append([arm, "NOT MEASURED", "", "", "", "", "", "", ""])
                continue
            rows.append(
                [
                    arm,
                    result["tokens"],
                    _fmt(result["tokens_per_100_words"], 3),
                    _fmt(result["tokens_per_byte"], 5),
                    _fmt(result["bytes_per_token"], 4),
                    _fmt(result["unknown_token_rate"]),
                    _status(result["round_trip"]["status"]),
                    _fmt(result["round_trip"]["exact_rate"]),
                    _fmt(result["char_metrics"]["mean_char_multiset_f1"]),
                ]
            )
        lines.append(f"### Split: `{split}`" + (" (primary)" if split == primary else ""))
        lines.append("")
        lines.append(
            _table(
                ["Arm", "Tokens", "Tokens/100 words", "Tokens/byte", "Bytes/token", "UNK token rate", "Round-trip contract status", "Exact round-trip rate", "Char multiset F1"],
                rows,
            )
        )
        lines.append("")
        status_rows = []
        for arm in arms:
            result = intrinsic["results"].get(arm, {}).get("splits", {}).get(split)
            if result is None:
                status_rows.append([arm, "NOT MEASURED", "NOT MEASURED", "NOT MEASURED", "NOT MEASURED", "NOT MEASURED"])
                continue
            oov = result["source_word_oov"]
            status_rows.append(
                [
                    arm,
                    _status(result["byte_coverage_status"]),
                    _fmt(result["byte_coverage"]),
                    _status(result["word_form_coverage_status"]),
                    _fmt(result["word_form_coverage"]),
                    f"{_status(oov['status'])}" + (f" ({_fmt(oov.get('unknown_token_rate'))})" if oov["status"] == "MEASURED" else ""),
                ]
            )
        lines.append(
            _table(
                ["Arm", "Byte coverage status", "Byte coverage", "Word-form coverage status", "Word-form coverage", "Source-word OOV status (token rate)"],
                status_rows,
            )
        )
        lines.append("")
        lines.append(
            "Unknown-token rates use each adapter's declared UNK ID. `NOT APPLICABLE` means the concept does not "
            "exist for that tokenizer; `NOT MEASURED` means the capability was absent or undefined. Neither is zero."
        )
        lines.append("")

    lines.append("## Measured performance results")
    lines.append("")
    performance_rows = []
    for arm in arms:
        result = performance["results"].get(arm)
        if result is None:
            performance_rows.append([arm, "NOT MEASURED", "NOT MEASURED", "NOT MEASURED", "NOT MEASURED", "NOT MEASURED", "NOT MEASURED"])
            continue
        performance_rows.append(
            [
                arm,
                _fmt(result["latency"]["encode"]["p50_ns"] / 1e6, 4) + " ms",
                _fmt(result["latency"]["encode"]["p95_ns"] / 1e6, 4) + " ms",
                _fmt(result["latency"]["encode"]["p99_ns"] / 1e6, 4) + " ms",
                _fmt(result["latency"]["decode"]["p50_ns"] / 1e6, 4) + " ms",
                _fmt(result["throughput"]["encode_bytes_per_second"] / 1e6, 3) + " MB/s",
                _fmt(result["memory"]["encode_peak_bytes"] / 1e6, 3) + " MB",
            ]
        )
    lines.append(
        _table(
            ["Arm", "Encode p50", "Encode p95", "Encode p99", "Decode p50", "Encode throughput", "Peak Python allocation (encode)"],
            performance_rows,
        )
    )
    lines.append("")
    lines.append(
        f"Timing uses `{performance['percentile_method']}`. Peak memory uses `{performance['memory_method']}`. "
        "Measurements were taken on the host recorded in the sealed performance document and are not "
        "transferable performance claims."
    )
    lines.append("")
    determinism = {
        arm: (performance["results"].get(arm) or {}).get("determinism_within_process", {}).get("identical")
        for arm in arms
    }
    lines.append(
        "Within-process determinism: "
        + ", ".join(f"`{arm}`={_fmt(value)}" for arm, value in determinism.items())
        + "."
    )
    lines.append("")
    scaling_rows = []
    for arm in arms:
        result = performance["results"].get(arm)
        if result is None:
            continue
        for point in result.get("scaling", []):
            scaling_rows.append(
                [
                    arm,
                    point["input_words"],
                    point["tokens"],
                    _fmt(point["encode"]["p50_ns"] / 1e6, 4),
                    _fmt(point["decode"]["p50_ns"] / 1e6, 4),
                ]
            )
    if scaling_rows:
        lines.append("Input-length scaling (median of repeated single inputs):")
        lines.append("")
        lines.append(
            _table(
                ["Arm", "Input words", "Tokens", "Encode p50 (ms)", "Decode p50 (ms)"],
                scaling_rows,
            )
        )
        lines.append("")

    lines.append("## Measured robustness results")
    lines.append("")
    robustness_rows = []
    for arm in arms:
        result = robustness["results"].get(arm)
        if result is None:
            robustness_rows.append([arm, "NOT MEASURED", "NOT MEASURED", "NOT MEASURED"])
            continue
        summary = result["summary"]
        robustness_rows.append(
            [
                arm,
                summary["probe_count"],
                summary["finding_count"],
                "yes" if (result["probes"].get("repeated_cycles") or {}).get("all_encode_identical") else "no",
            ]
        )
    lines.append(_table(["Arm", "Probe groups", "Recorded findings", "Repeated encode identical"], robustness_rows))
    lines.append("")
    if robustness.get("findings"):
        lines.append("Recorded observations (not a severity ranking):")
        lines.append("")
        for finding in robustness["findings"]:
            lines.append(f"- {finding}")
        lines.append("")
    else:
        lines.append("No robustness findings were recorded.")
        lines.append("")
    lines.append(
        "Expected errors are retained verbatim. Malformed serialized states that are accepted are reported as "
        "unexpected acceptances; unexpected errors are not suppressed. Cross-process checks compare a fresh "
        "child-process encode against the parent encode."
    )
    lines.append("")

    lines.append("## Charts")
    lines.append("")
    chart_rows = []
    for chart in charts.get("charts", []):
        chart_rows.append(
            [
                f"`{chart['path']}`",
                chart["data_summary"]["split"] if isinstance(chart.get("data_summary"), dict) and "split" in chart["data_summary"] else "—",
                chart["sha256"][:16] + "…",
                ", ".join(source["path"] for source in chart["sources"]),
            ]
        )
    lines.append(_table(["Chart", "Split", "SHA-256", "Sources"], chart_rows))
    lines.append("")
    if charts.get("failures"):
        lines.append("Failed chart attempts (preserved with tracebacks in the chart manifest):")
        lines.append("")
        for failure in charts["failures"]:
            lines.append(f"- `{failure['id']}`: {failure['error']['type']}: {failure['error']['message']}")
        lines.append("")

    lines.append("## Interpretation")
    lines.append("")
    lines.append(
        "These are descriptive observations about tokenizer-intrinsic behaviour on one small English literary "
        "corpus. They are not a ranking, because tokenizer-intrinsic properties are not interchangeable with "
        "downstream model quality and no downstream measurement was authorized or executed."
    )
    lines.append("")
    lines.append(
        "- On the primary split, token granularity differs substantially between identities. Higher tokens per "
        "100 words means a more fragmented representation of the same source text; it is a design property, not "
        "a quality score."
    )
    lines.append(
        "- The byte-level BPE reference reports zero unknown tokens by construction because it has byte fallback; "
        "this is not evidence that it preserves lexical identity or semantics."
    )
    lines.append(
        "- The character reference reports non-zero UNK only when evaluation text contains characters unseen "
        "during fitting; any such case is a visible lossy case, not a zero."
    )
    lines.append(
        "- RTF decodes to structured atom symbols, so a source-text round-trip is not a declared capability. "
        "The reported character metrics for RTF are computed on an explicitly derived value-only surface and "
        "must not be read as a round-trip result."
    )
    lines.append(
        "- The AWW candidate declares NFC-normalized, whitespace-delimited whole-word atoms with `<unk>` for "
        "unknown words. Its exact-normalized round-trip rate is expected to fall on splits containing words "
        "unseen during fitting; the measured values and OOV counts are reported above."
    )
    lines.append(
        "- Source-word OOV is a closed-vocabulary corpus-vs-vocabulary measure. It does not exist for "
        "compositional or atom-based tokenizers, so it is reported as NOT APPLICABLE there rather than as zero."
    )
    lines.append("")

    lines.append("## Hypotheses (not tested here)")
    lines.append("")
    lines.append(
        "- Tokenization granularity and OOV handling may affect downstream learning efficiency or generation "
        "behaviour, but this report makes no such measurement and provides no evidence for or against it."
    )
    lines.append(
        "- Source-word OOV differences between the closed-vocabulary identities may translate into different "
        "downstream robustness to unseen vocabulary; that is a model-behaviour question for a separate, "
        "authorized workstream."
    )
    lines.append(
        "- Host-dependent latency differences observed here may not persist across machines, Python versions, "
        "or optimized implementations."
    )
    lines.append("")

    lines.append("## Limitations and confounders")
    lines.append("")
    limitations = list(corpus.get("warnings", []))
    limitations += [
        "Single source, single domain and small corpus: no cross-domain or population-level generalization.",
        "Word windows and document boundaries are an analysis convention; token counts depend on that convention.",
        "Token counts include EOS/specials, which slightly changes tokens per 100 words relative to a "
        "content-only count.",
        "The tokenizers are implemented in different languages/libraries and at different levels of "
        "optimization; latency comparisons are not implementation-neutral.",
        "Microbenchmark timings are host-dependent and were collected on one machine in one environment.",
        "Tracemalloc peak Python allocation excludes interpreter baseline and untracked native allocations; "
        "it is not process RSS.",
        "RTF character metrics use a derived value-only reconstruction and omit structural atoms.",
        "No statistical significance testing is performed; descriptive statistics and sample counts are "
        "reported instead.",
        "No downstream model training, inference, calibration or evaluation was performed.",
    ]
    for item in limitations:
        lines.append(f"- {item}")
    lines.append("")

    lines.append("## NOT MEASURED")
    lines.append("")
    lines.append(
        "The following capabilities or questions are explicitly not measured. They are not zero and they are "
        "not silently omitted."
    )
    lines.append("")
    not_measured_rows = []
    for item in intrinsic.get("not_measured", []):
        not_measured_rows.append([item["arm_id"], item["split"], ", ".join(item["fields"])])
    if not_measured_rows:
        lines.append(_table(["Arm", "Split", "Not-measured fields"], not_measured_rows))
        lines.append("")
    lines.append(
        "- Downstream model behaviour, including training, inference, fine-tuning, generation quality, "
        "calibration and task accuracy: NOT MEASURED (separate workstream, interface only, execution not authorized)."
    )
    lines.append("- Cross-domain generalization: NOT MEASURED (no second domain in the measured corpus).")
    lines.append("- Tokenizer semantic fidelity beyond the declared contracts: NOT MEASURED.")
    lines.append("- Process RSS and native memory: NOT MEASURED (tracemalloc covers Python allocations only).")
    lines.append("- Statistical uncertainty for token-count metrics: NOT MEASURED (descriptive counts only).")
    lines.append("")

    lines.append("## Unanswered questions")
    lines.append("")
    lines.append("- Would the observed intrinsic differences persist on a multi-domain corpus?")
    lines.append("- How do the declared contracts map to downstream model quality under a fixed training budget?")
    lines.append("- Are the latency differences stable under an implementation-matched benchmark?")
    lines.append("- Does the observed source-word OOV rate affect generation or comprehension behaviour?")
    lines.append("")

    lines.append("## Evidence integrity")
    lines.append("")
    lines.append(
        "Every evidence document is sealed with the run ID, config hash, code hash, input hashes and a payload "
        "self-hash. This report verified the self-hash of each upstream document, the intrinsic and performance "
        "CSV hashes, and every recorded chart file hash before writing. A failure at any verification step "
        "aborts report generation rather than emitting a partial claim."
    )
    lines.append("")
    lines.append(
        "No winner is declared. No aggregate score is computed. Tokenizer-intrinsic results and downstream "
        "model behaviour remain permanently separate."
    )
    lines.append("")
    lines.append("## Reproducibility")
    lines.append("")
    lines.append("Run the pipeline with:")
    lines.append("")
    lines.append("```powershell")
    lines.append("$env:PYTHONIOENCODING=\"utf-8\"")
    lines.append("py -3 run_all.py")
    lines.append("```")
    lines.append("")
    lines.append(
        "The pipeline writes a preregistration lock before measurement, records run identity and environment, "
        "preserves raw outputs, and writes `MANIFEST.sha256` last. Re-running without changing config or protocol "
        "regenerates evidence; changed config or protocol requires an explicit deviation record."
    )
    lines.append("")

    markdown = "\n".join(lines)
    summary = {
        "schema": "tbaf.report.v1",
        "status": "COMPLETE",
        "generated_at": generated_at,
        "primary_split": primary,
        "arms": arms,
        "sections": [
            "Document control",
            "Scope and preregistered protocol",
            "Corpus",
            "Tokenizer identities",
            "Measured intrinsic results",
            "Measured performance results",
            "Measured robustness results",
            "Charts",
            "Interpretation",
            "Hypotheses (not tested here)",
            "Limitations and confounders",
            "NOT MEASURED",
            "Unanswered questions",
            "Evidence integrity",
            "Reproducibility",
        ],
        "not_measured": intrinsic.get("not_measured", []),
        "no_winner_declared": True,
        "aggregate_score_computed": False,
        "model_behavior_measured": False,
        "evidence_hashes": chain["hashes"],
    }
    return markdown, summary


def run(ctx: Context, run_id: str) -> dict[str, Any]:
    markdown, summary = build_report(ctx, run_id)
    report_path = ctx.project_root / "reports" / "TBAF_REPORT.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(markdown + "\n", encoding="utf-8", newline="\n")

    payload = dict(summary)
    payload["report"] = {
        "path": "reports/TBAF_REPORT.md",
        "sha256": sha256_file(report_path),
        "bytes": report_path.stat().st_size,
        "lines": markdown.count("\n") + 1,
    }
    payload["protocol"] = {
        "protocol_version": ctx.config["protocol_version"],
        "no_winner_policy": ctx.config["project"]["no_winner_policy"],
        "product_code_read_only": ctx.config["project"]["product_code_read_only"],
    }
    sealed = seal(
        payload,
        run_id=run_id,
        config_sha256=ctx.config_sha256,
        code_sha256=ctx.code_sha256,
        inputs={
            "corpus_manifest": input_record(
                "corpus/corpus_manifest.json", sha256_file(ctx.evidence_root / "corpus" / "corpus_manifest.json")
            ),
            "tokenizer_identity": input_record(
                "tokenizer_identity/tokenizer_identity.json",
                sha256_file(ctx.evidence_root / "tokenizer_identity" / "tokenizer_identity.json"),
            ),
            "tokenizer_quality": input_record(
                "intrinsic/tokenizer_quality.json",
                sha256_file(ctx.evidence_root / "intrinsic" / "tokenizer_quality.json"),
            ),
            "performance": input_record(
                "performance/performance_raw.json",
                sha256_file(ctx.evidence_root / "performance" / "performance_raw.json"),
            ),
            "robustness": input_record(
                "robustness/robustness.json", sha256_file(ctx.evidence_root / "robustness" / "robustness.json")
            ),
            "charts": input_record(
                "charts/chart_manifest.json", sha256_file(ctx.evidence_root / "charts" / "chart_manifest.json")
            ),
        },
    )
    write_json(ctx.evidence_path("reports", "report_manifest.json"), sealed)
    return sealed
