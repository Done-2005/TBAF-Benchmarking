"""Performance evidence generation."""
from __future__ import annotations

from typing import Any

from tbaf_common.context import Context
from tbaf_common.documents import documents_for_split, split_text
from tbaf_common.environment import collect_environment, collect_hardware
from tbaf_common.errors import HashMismatchError
from tbaf_common.hashing import sha256_file
from tbaf_common.integrity import input_record, seal
from tbaf_common.jsonio import write_csv, write_json
from tbaf_common.runrecord import failure_details
from performance.bench import benchmark_arm
from tokenizer_adapters.registry import load_adapter

RAW_COLUMNS = [
    "arm_id",
    "measurement",
    "run_index",
    "sample_index",
    "document_words",
    "source_bytes",
    "tokens",
    "encode_ns",
    "decode_ns",
    "decoded_characters",
]


def run(ctx: Context, run_id: str) -> dict[str, Any]:
    identity = ctx.load_sealed("tokenizer_identity/tokenizer_identity.json")
    intrinsic = ctx.load_sealed("intrinsic/tokenizer_quality.json")
    ctx.load_sealed("corpus/corpus_manifest.json")

    if intrinsic.get("identities", {}).get("overall_identity_sha256") != identity.get("overall_identity_sha256"):
        raise HashMismatchError("intrinsic evidence and tokenizer identity disagree on overall identity hash")
    csv_path = ctx.evidence_root / "intrinsic" / "tokenizer_quality.csv"
    recorded_csv = intrinsic.get("artifacts", {}).get("csv", {}).get("sha256")
    if recorded_csv != sha256_file(csv_path):
        raise HashMismatchError("intrinsic CSV changed after its JSON was sealed")

    perf = ctx.config["performance"]
    runs = int(perf["runs"])
    if runs < int(perf["min_runs"]):
        raise ValueError(f"configured runs={runs} is below minimum {perf['min_runs']}")
    if runs < 5:
        raise ValueError("at least 5 latency runs are required for research-quality evidence")

    split = perf["split"]
    documents = documents_for_split(ctx, split)
    words_pool = split_text(ctx, split).split()
    train_documents = documents_for_split(ctx, ctx.config["fitting"]["split"])

    loaded_ids = {arm["arm_id"] for arm in identity.get("arms", [])}
    results: dict[str, Any] = {}
    failures: list[dict[str, Any]] = []
    raw_rows: list[dict[str, Any]] = []

    for definition in ctx.config["arms"]:
        arm_id = definition["arm_id"]
        if arm_id not in loaded_ids:
            failures.append(
                {
                    "arm_id": arm_id,
                    "stage": "not_loaded_at_identity",
                    "error": {"type": "NotLoaded", "message": "arm was not loaded during identity construction"},
                }
            )
            continue
        adapter = load_adapter(ctx, definition)
        try:
            with adapter:
                adapter.fit(train_documents)
                result = benchmark_arm(
                    adapter,
                    documents,
                    runs=runs,
                    warmup_runs=int(perf["warmup_runs"]),
                    scaling_lengths=[int(value) for value in perf["scaling_word_lengths"]],
                    scaling_repeats=int(perf["scaling_repeats"]),
                    words_pool=words_pool,
                )
                rows = result.pop("raw_rows")
                for row in rows:
                    row["arm_id"] = arm_id
                    raw_rows.append(row)
                results[arm_id] = result
        except Exception as exc:  # noqa: BLE001 - recorded, never suppressed
            failures.append({"arm_id": arm_id, "stage": "benchmark", "error": failure_details(exc)})

    csv_record = write_csv(ctx.evidence_path("performance", "performance_raw.csv"), raw_rows, RAW_COLUMNS)

    required = [definition["arm_id"] for definition in ctx.config["arms"] if definition.get("required")]
    missing_required = [arm_id for arm_id in required if arm_id not in results]
    payload = {
        "schema": "tbaf.performance_raw.v1",
        "status": "COMPLETE" if not failures and not missing_required else "PARTIAL",
        "split": split,
        "runs": runs,
        "warmup_runs": int(perf["warmup_runs"]),
        "min_runs": int(perf["min_runs"]),
        "percentile_method": perf["percentile_method"],
        "memory_method": perf["memory_method"],
        "results": results,
        "failures": failures,
        "missing_required_arms": missing_required,
        "sample_counts": {
            arm_id: result["samples"] for arm_id, result in results.items()
        },
        "hardware": collect_hardware(),
        "environment": collect_environment(ctx.project_root),
        "artifacts": {
            "raw_csv": {
                "path": "performance/performance_raw.csv",
                "sha256": csv_record["sha256"],
                "rows": csv_record["rows"],
            }
        },
        "notes": [
            "Latency samples are per fixed-window document and per scaling input.",
            "Warm-up runs are executed and excluded from statistics.",
            "Tracemalloc peaks are Python allocations, not process RSS.",
            "Microbenchmark timings depend on host load and are not transferable performance claims.",
        ],
        "warnings": [
            "Corpus is small and single-domain; scaling curves are descriptive for this corpus only."
        ],
    }

    sealed = seal(
        payload,
        run_id=run_id,
        config_sha256=ctx.config_sha256,
        code_sha256=ctx.code_sha256,
        inputs={
            "tokenizer_identity": input_record(
                "tokenizer_identity/tokenizer_identity.json",
                sha256_file(ctx.evidence_root / "tokenizer_identity" / "tokenizer_identity.json"),
            ),
            "tokenizer_quality": input_record(
                "intrinsic/tokenizer_quality.json",
                sha256_file(ctx.evidence_root / "intrinsic" / "tokenizer_quality.json"),
            ),
            "corpus_manifest": input_record(
                "corpus/corpus_manifest.json",
                sha256_file(ctx.evidence_root / "corpus" / "corpus_manifest.json"),
            ),
            "config": input_record(
                "configs/tbaf_config.json", sha256_file(ctx.project_root / "configs" / "tbaf_config.json")
            ),
        },
    )
    write_json(ctx.evidence_path("performance", "performance_raw.json"), sealed)
    return sealed
