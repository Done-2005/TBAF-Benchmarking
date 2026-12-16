"""Intrinsic-quality evidence generation."""
from __future__ import annotations

from typing import Any

from tbaf_common.context import Context
from tbaf_common.documents import documents_for_split
from tbaf_common.errors import HashMismatchError
from tbaf_common.hashing import sha256_file, sha256_json
from tbaf_common.integrity import input_record, seal
from tbaf_common.jsonio import write_csv, write_json
from tbaf_common.runrecord import failure_details
from intrinsic_metrics.metrics import measure_split, not_measured_fields
from tokenizer_adapters.registry import load_adapter

CSV_COLUMNS = [
    "arm_id",
    "role",
    "split",
    "documents",
    "source_words",
    "source_bytes",
    "tokens",
    "vocab_size",
    "tokens_per_100_words",
    "tokens_per_byte",
    "bytes_per_token",
    "unknown_tokens",
    "unknown_token_rate",
    "unknown_token_status",
    "source_word_oov_status",
    "source_word_oov_unique_types",
    "source_word_oov_type_rate",
    "source_word_oov_token_occurrences",
    "source_word_oov_token_rate",
    "special_tokens",
    "special_token_rate",
    "byte_coverage",
    "byte_coverage_status",
    "word_form_coverage",
    "word_form_coverage_status",
    "round_trip_contract",
    "round_trip_status",
    "exact_round_trip_rate",
    "mean_char_sequence_similarity",
    "mean_char_multiset_f1",
    "exact_surface_match_rate",
    "mean_word_multiset_f1",
    "char_metrics_basis",
    "not_measured_fields",
    "notes",
]


def _csv_value(value: Any) -> Any:
    if value is None:
        return "NOT MEASURED"
    return value


def flatten_row(arm_id: str, role: str, split: str, metrics: dict[str, Any], notes: list[str]) -> dict[str, Any]:
    oov = metrics["source_word_oov"]
    return {
        "arm_id": arm_id,
        "role": role,
        "split": split,
        "documents": metrics["documents"],
        "source_words": metrics["source_words"],
        "source_bytes": metrics["source_bytes"],
        "tokens": metrics["tokens"],
        "vocab_size": metrics["vocab_size"],
        "tokens_per_100_words": _csv_value(metrics["tokens_per_100_words"]),
        "tokens_per_byte": _csv_value(metrics["tokens_per_byte"]),
        "bytes_per_token": _csv_value(metrics["bytes_per_token"]),
        "unknown_tokens": _csv_value(metrics["unknown_tokens"]),
        "unknown_token_rate": _csv_value(metrics["unknown_token_rate"]),
        "unknown_token_status": metrics["unknown_token_status"],
        "source_word_oov_status": oov["status"],
        "source_word_oov_unique_types": _csv_value(oov.get("unique_unknown_types")),
        "source_word_oov_type_rate": _csv_value(oov.get("unknown_type_rate")),
        "source_word_oov_token_occurrences": _csv_value(oov.get("unknown_token_occurrences")),
        "source_word_oov_token_rate": _csv_value(oov.get("unknown_token_rate")),
        "special_tokens": metrics["special_tokens"],
        "special_token_rate": _csv_value(metrics["special_token_rate"]),
        "byte_coverage": _csv_value(metrics["byte_coverage"]),
        "byte_coverage_status": metrics["byte_coverage_status"],
        "word_form_coverage": _csv_value(metrics["word_form_coverage"]),
        "word_form_coverage_status": metrics["word_form_coverage_status"],
        "round_trip_contract": metrics["round_trip"]["contract"],
        "round_trip_status": metrics["round_trip"]["status"],
        "exact_round_trip_rate": _csv_value(metrics["round_trip"]["exact_rate"]),
        "mean_char_sequence_similarity": _csv_value(metrics["char_metrics"]["mean_char_sequence_similarity"]),
        "mean_char_multiset_f1": _csv_value(metrics["char_metrics"]["mean_char_multiset_f1"]),
        "exact_surface_match_rate": _csv_value(metrics["char_metrics"]["exact_surface_match_rate"]),
        "mean_word_multiset_f1": _csv_value(metrics["word_metrics"]["mean_word_multiset_f1"]),
        "char_metrics_basis": metrics["char_metrics"]["basis"],
        "not_measured_fields": ";".join(not_measured_fields(metrics)) or "none",
        "notes": ";".join(notes) or "",
    }


def verify_identity_document(identity: dict[str, Any]) -> None:
    for arm in identity.get("arms", []):
        recorded = arm.get("identity_sha256")
        body = {key: value for key, value in arm.items() if key != "identity_sha256"}
        actual = sha256_json(body)
        if recorded != actual:
            raise HashMismatchError(
                f"arm identity hash mismatch for {arm.get('arm_id')!r}: recorded={recorded!r} actual={actual!r}"
            )
    expected_overall = sha256_json({arm["arm_id"]: arm["identity_sha256"] for arm in identity.get("arms", [])})
    if identity.get("overall_identity_sha256") != expected_overall:
        raise HashMismatchError("overall tokenizer identity hash mismatch")


def run(ctx: Context, run_id: str) -> dict[str, Any]:
    identity = ctx.load_sealed("tokenizer_identity/tokenizer_identity.json")
    verify_identity_document(identity)
    ctx.load_sealed("corpus/corpus_manifest.json")

    manifest_path = ctx.evidence_root / "corpus" / "corpus_manifest.json"
    manifest_sha = sha256_file(manifest_path)
    recorded_manifest_sha = identity.get("prerequisite", {}).get("corpus_manifest_sha256")
    if recorded_manifest_sha != manifest_sha:
        raise HashMismatchError(
            "corpus manifest changed after tokenizer identity was built: "
            f"identity recorded {recorded_manifest_sha!r}, file is {manifest_sha!r}"
        )

    splits = list(ctx.config["intrinsic"]["splits"])
    primary = ctx.config["intrinsic"]["primary_split"]
    if primary not in splits:
        raise ValueError(f"primary split {primary!r} is not in intrinsic splits {splits!r}")

    documents = {split: documents_for_split(ctx, split) for split in splits}
    train_documents = documents_for_split(ctx, ctx.config["fitting"]["split"])

    results: dict[str, dict[str, Any]] = {}
    failures: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    identities: dict[str, str] = {}

    for definition in ctx.config["arms"]:
        arm_id = definition["arm_id"]
        role = definition["role"]
        adapter = load_adapter(ctx, definition)
        try:
            with adapter:
                adapter.fit(train_documents)
                per_split: dict[str, Any] = {}
                for split in splits:
                    metrics = measure_split(adapter, documents[split])
                    per_split[split] = metrics
                    rows.append(flatten_row(arm_id, role, split, metrics, list(definition.get("notes", []))))
                results[arm_id] = {
                    "role": role,
                    "identity_status": definition.get("identity_status"),
                    "splits": per_split,
                }
                identity_entry = next(
                    (arm for arm in identity.get("arms", []) if arm.get("arm_id") == arm_id), None
                )
                identities[arm_id] = (
                    identity_entry["identity_sha256"] if identity_entry is not None else "NOT IDENTIFIED"
                )
        except Exception as exc:  # noqa: BLE001 - recorded, never suppressed
            failures.append(
                {
                    "arm_id": arm_id,
                    "role": role,
                    "error": failure_details(exc),
                }
            )

    csv_record = write_csv(ctx.evidence_path("intrinsic", "tokenizer_quality.csv"), rows, CSV_COLUMNS)

    not_measured = [
        {"arm_id": arm_id, "split": split, "fields": not_measured_fields(metrics)}
        for arm_id, arm_data in results.items()
        for split, metrics in arm_data["splits"].items()
        if not_measured_fields(metrics)
    ]

    payload = {
        "schema": "tbaf.tokenizer_quality.v1",
        "status": ("COMPLETE" if not failures and identity.get("status") == "COMPLETE" else "PARTIAL"),
        "primary_split": primary,
        "splits": splits,
        "fit_protocol": {
            "split": ctx.config["fitting"]["split"],
            "documents": len(train_documents),
            "document_words": ctx.config["fitting"]["document_words"],
            "documents_sha256": sha256_json(train_documents),
        },
        "definitions": {
            "word": "Python str.split() token of the declared corpus split",
            "document": "fixed word window (config fitting.document_words)",
            "tokens": "all emitted token IDs, including EOS and other specials",
            "unknown_token_rate": "emitted IDs equal to the adapter's declared UNK id, divided by emitted tokens",
            "source_word_oov": "closed-vocabulary measure over unique source word types; not applicable to compositional tokenizers",
            "byte_coverage": "representability of source bytes under a declared byte-fallback contract",
        },
        "results": results,
        "arms_summary": rows,
        "identities": {
            "overall_identity_sha256": identity.get("overall_identity_sha256"),
            "per_arm": identities,
        },
        "failures": failures,
        "not_measured": not_measured,
        "artifacts": {"csv": {"path": "intrinsic/tokenizer_quality.csv", "sha256": csv_record["sha256"], "rows": csv_record["rows"]}},
        "no_winner_policy": "No aggregate score is computed and no tokenizer is declared a winner.",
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
            "corpus_manifest": input_record("corpus/corpus_manifest.json", manifest_sha),
            "config": input_record(
                "configs/tbaf_config.json", sha256_file(ctx.project_root / "configs" / "tbaf_config.json")
            ),
        },
    )
    write_json(ctx.evidence_path("intrinsic", "tokenizer_quality.json"), sealed)
    return sealed
