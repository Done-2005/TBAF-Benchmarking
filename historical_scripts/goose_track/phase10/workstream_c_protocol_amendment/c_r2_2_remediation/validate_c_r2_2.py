#!/usr/bin/env python3
"""Static/documentary validator for the C-R2.2 remediation package.

Read-only with respect to evidence: this script reads the package and the
source artifacts, then writes exactly one file, STATIC_VALIDATION_REPORT.json,
inside the package. It never executes a benchmark, pilot, corpus download or
environment change.

The report is deterministic given the package contents (its `generated`
field is copied from C_R2_2_REMEDIATION_SUMMARY.json, not from the clock), so
re-running the validator after the summary status is finalized does not change
the report bytes.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

REPO = Path(r"C:\Users\Done m s\RTF-V5")
PKG = (
    REPO
    / "NRTF_GOOSE_MODEL_RESEARCH_001"
    / "evidence"
    / "phase10"
    / "workstream_c_protocol_amendment"
    / "c_r2_2_remediation"
)
PROTOCOL = (
    REPO
    / "NRTF_GOOSE_MODEL_RESEARCH_001"
    / "evidence"
    / "phase10"
    / "planning"
    / "BENCHMARK_PROTOCOL.md"
)

CONTENT_FILES = [
    "SOURCE_ARTIFACT_INVENTORY.json",
    "STATISTICAL_DESIGN_REVISION.md",
    "CROSS_TOKENIZER_COMPARABILITY_REVISION.md",
    "ENVIRONMENT_CONTROL_REVISION.md",
    "PRESERVATION_MATRIX_REVISION.json",
    "GATE_ENTRY_AND_HASH_SCHEMA_REVISION.json",
    "AMENDMENT_CONDITIONS.json",
    "AMENDMENT_CONDITIONS_BINDING.json",
    "REMEDIATION_ACCEPTANCE_TESTS.json",
    "REVIEW_FINDING_TRACEABILITY.json",
    "FINDING_TO_CORRECTION_TRACEABILITY.json",
    "OPEN_CONDITIONS_AND_BLOCKERS.json",
    "C_R2_2_REMEDIATION_SUMMARY.json",
    "C_R2_2_REMEDIATION_REPORT.md",
    "CHANGED_FILE_REGISTER.json",
    "validate_c_r2_2.py",
]
ALL_REGISTERED = CONTENT_FILES + ["STATIC_VALIDATION_REPORT.json", "C_R2_2_MANIFEST.sha256"]

checks: list[dict] = []


def record(check_id: str, description: str, ok: bool, detail: str) -> None:
    checks.append(
        {
            "check_id": check_id,
            "description": description,
            "status": "PASS" if ok else "FAIL",
            "detail": detail,
        }
    )


def load_json(name: str) -> dict:
    return json.loads((PKG / name).read_text(encoding="utf-8"))


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    # ------------------------------------------------------------------ C01
    missing = [n for n in CONTENT_FILES if not (PKG / n).is_file()]
    record(
        "C01",
        "All 15 content artifacts (excluding the self-referential validation report and the last-generated manifest) exist",
        not missing,
        "present" if not missing else f"missing: {missing}",
    )

    conditions = load_json("AMENDMENT_CONDITIONS.json")
    binding = load_json("AMENDMENT_CONDITIONS_BINDING.json")
    tests = load_json("REMEDIATION_ACCEPTANCE_TESTS.json")
    preservation = load_json("PRESERVATION_MATRIX_REVISION.json")
    gate = load_json("GATE_ENTRY_AND_HASH_SCHEMA_REVISION.json")
    trace = load_json("REVIEW_FINDING_TRACEABILITY.json")
    blockers = load_json("OPEN_CONDITIONS_AND_BLOCKERS.json")
    summary = load_json("C_R2_2_REMEDIATION_SUMMARY.json")
    inventory = load_json("SOURCE_ARTIFACT_INVENTORY.json")
    register = load_json("CHANGED_FILE_REGISTER.json")

    pkg_conds = conditions["package_conditions"]
    all_conds = pkg_conds + [c for a in conditions["amendments"] for c in a["conditions"]]
    cond_ids = [c["condition_id"] for c in all_conds]

    # ------------------------------------------------------------------ C02
    required_fields = {
        "condition_id",
        "title",
        "finding_ids",
        "exact_predicate",
        "closure_test",
        "evidence_artifact",
        "blocking_scope",
        "failure_consequence",
        "remaining_dependencies",
        "new_independent_review_required",
        "status_after_revision",
        "owner",
        "current_disposition",
        "required_evidence_for_closure",
    }
    missing_fields = [
        c["condition_id"] for c in all_conds if not required_fields.issubset(c.keys())
    ]
    amendments = conditions["amendments"]
    cwc = [a for a in amendments if a["reviewer_verdict"] == "ACCEPT_WITH_CONDITIONS"]
    accept = [a for a in amendments if a["reviewer_verdict"] == "ACCEPT"]
    ok_c02 = (
        len(all_conds) == 45
        and len(cond_ids) == len(set(cond_ids)) == 45
        and len(pkg_conds) == 3
        and len(amendments) == 10
        and len(cwc) == 8
        and len(accept) == 2
        and not missing_fields
        and all(len(a["conditions"]) > 0 for a in cwc)
        and all(len(a["conditions"]) == 0 for a in accept)
        and {a["amendment_id"] for a in accept} == {"AMD-08", "AMD-09"}
    )
    record(
        "C02",
        "Exactly 45 unique conditions (3 package + 42 amendment), 10 amendments, 8 conditional, 2 unconditional, all required fields present",
        ok_c02,
        f"total={len(all_conds)} unique={len(set(cond_ids))} pkg={len(pkg_conds)} "
        f"amendments={len(amendments)} cwc={len(cwc)} accept={len(accept)} missing_fields={len(missing_fields)}",
    )

    # ------------------------------------------------------------------ C03
    statuses: dict[str, int] = {}
    for c in all_conds:
        statuses[c["status_after_revision"]] = statuses.get(c["status_after_revision"], 0) + 1
    vocab = set(conditions["condition_status_vocabulary"].keys())
    bad_status = [c["condition_id"] for c in all_conds if c["status_after_revision"] not in vocab]
    cond_02_02 = next(
        c for c in all_conds if c["condition_id"] == "COND-02-02"
    )["status_after_revision"]
    false_satisfied = [
        c["condition_id"]
        for c in all_conds
        if c["condition_id"] == "COND-02-02"
        and c["status_after_revision"] == "SATISFIED_IN_REVISION_PENDING_REVIEW"
    ]
    ok_c03 = (
        statuses.get("SATISFIED_IN_REVISION_PENDING_REVIEW", 0) == 29
        and statuses.get("PENDING_LOCK_RESOLUTION", 0) == 8
        and statuses.get("PENDING_EXECUTION", 0) == 8
        and cond_02_02 == "PENDING_EXECUTION"
        and not bad_status
        and not false_satisfied
        and conditions["summary"]["conditions_total"] == 45
        and conditions["summary"]["false_satisfied_conditions"] == 0
    )
    record(
        "C03",
        "Condition status split is 29/8/8, COND-02-02 is PENDING_EXECUTION, and no false-satisfied condition exists",
        ok_c03,
        f"statuses={statuses} cond_02_02={cond_02_02} bad_status={bad_status}",
    )

    # ------------------------------------------------------------------ C04
    cond_raw = (PKG / "AMENDMENT_CONDITIONS.json").read_bytes()
    cond_sha = sha256_bytes(cond_raw)
    bound_ids = binding["bound_condition_ids"]
    ok_c04 = (
        cond_sha == binding["conditions_file"]["sha256"]
        and binding["conditions_file"]["size_bytes"] == len(cond_raw)
        and binding["bound_condition_count"] == 45
        and len(bound_ids) == 45
        and len(set(bound_ids)) == 45
        and set(bound_ids) == set(cond_ids)
        and binding["plan_lock_binding"]["required_field"]
        == "amendment_conditions_file_sha256"
        and binding["plan_lock_binding"]["required_value"] == cond_sha
    )
    record(
        "C04",
        "AMENDMENT_CONDITIONS_BINDING.json records the raw-byte SHA-256 and binds all 45 IDs into the plan-lock field",
        ok_c04,
        f"sha256={cond_sha} bound={len(bound_ids)}",
    )

    # ------------------------------------------------------------------ C05
    test_list = tests["acceptance_tests"]
    test_ids = [t["test_id"] for t in test_list]
    by_id = {t["test_id"]: t for t in test_list}
    at01 = by_id.get("AT-01", {})
    at07 = by_id.get("AT-07", {})
    at15 = by_id.get("AT-15", {})
    at01_text = json.dumps(at01, ensure_ascii=False)
    at07_text = json.dumps(at07, ensure_ascii=False)
    ok_c05 = (
        len(test_list) == 16
        and test_ids == [f"AT-{i:02d}" for i in range(1, 17)]
        and "45" in at01_text
        and "unique" in at01_text
        and "46" in at07_text
        and "6 corpus-table" in at07_text
        and at15.get("status") == "DEFINED_PENDING_EXECUTION"
        and at15.get("requires_execution") is True
        and tests["summary"]["tests_passed_by_author"] == 0
        and tests["summary"]["author_verification_claimed"] is False
        and tests["summary"]["at_15_passed"] is False
        and tests["summary"]["criterion_defects_fixed"] == ["AT-01", "AT-07"]
    )
    record(
        "C05",
        "16 acceptance tests; AT-01 says 45 conditions, AT-07 says 46 dash bullets + 6 table rows, AT-15 is unpassed and no author pass is claimed",
        ok_c05,
        f"tests={len(test_list)} at_01_mentions_45={'45' in at01_text} "
        f"at_07_mentions_46_6={'46' in at07_text and '6 corpus-table' in at07_text} "
        f"at_15={at15.get('status')}",
    )

    # ------------------------------------------------------------------ C06
    proto_lines = PROTOCOL.read_text(encoding="utf-8").splitlines()
    dash_bullets = [ln[2:] for ln in proto_lines if ln.startswith("- ")]
    dash_ids = [f"BP-B{i:02d}" for i in range(1, len(dash_bullets) + 1)]
    table_rows = [
        ln
        for ln in proto_lines
        if ln.startswith("|")
        and not ln.startswith("|---")
        and "Corpus slice" not in ln
        and ln.strip() != "|"
    ]
    table_texts = [
        " | ".join(cell.strip() for cell in ln.strip().strip("|").split("|"))
        for ln in table_rows
    ]
    table_ids = [f"BP-T{i:02d}" for i in range(1, len(table_texts) + 1)]
    expected_ids = dash_ids + table_ids
    rows = preservation["rows"]
    matrix_ids = [r["source_unit_id"] for r in rows]
    quote_fail = []
    for r in rows:
        if r["quotation_type"] != "EXACT_QUOTE":
            quote_fail.append(r["source_unit_id"])
            continue
        if sha256_bytes(r["source_text"].encode("utf-8")) != r["source_text_sha256"]:
            quote_fail.append(r["source_unit_id"])
    expected_text = dict(zip(expected_ids, dash_bullets + table_texts))
    text_mismatch = [
        r["source_unit_id"]
        for r in rows
        if r["source_unit_id"] in expected_text
        and r["source_text"] != expected_text[r["source_unit_id"]]
    ]
    dest_empty = [r["source_unit_id"] for r in rows if not r.get("destination")]
    table_cell_bad = [
        r["source_unit_id"]
        for r in rows
        if r["source_unit_id"].startswith("BP-T")
        and len(r.get("table_cells", [])) != 4
    ]
    ok_c06 = (
        len(dash_bullets) == 46
        and len(table_texts) == 6
        and len(expected_ids) == 52
        and len(rows) == 52
        and len(set(matrix_ids)) == 52
        and set(matrix_ids) == set(expected_ids)
        and not quote_fail
        and not text_mismatch
        and not dest_empty
        and not table_cell_bad
        and preservation["coverage_summary"]["missing_units"] == 0
        and preservation["coverage_summary"]["duplicate_units"] == 0
        and preservation["coverage_summary"]["phantom_units"] == 0
        and preservation["coverage_summary"]["multi_mapped_units"] == 0
        and preservation["coverage_summary"]["coverage_pct"] == 100.0
    )
    record(
        "C06",
        "Preservation matrix is an exact 46+6=52 unit map: IDs, verbatim quotes, SHA-256, destinations and table cells all match the protocol",
        ok_c06,
        f"dash={len(dash_bullets)} table={len(table_texts)} rows={len(rows)} "
        f"quote_fail={len(quote_fail)} text_mismatch={len(text_mismatch)} dest_empty={len(dest_empty)}",
    )

    # ------------------------------------------------------------------ C07
    trace_rows = trace["finding_traceability"]
    trace_ids = [f["finding_id"] for f in trace_rows]
    review_verdict = json.loads(
        (
            REPO
            / "NRTF_GOOSE_MODEL_RESEARCH_001"
            / "evidence"
            / "phase10"
            / "workstream_c_protocol_amendment"
            / "c_r2_1_remediation"
            / "independent_review"
            / "FINDING_BY_FINDING_VERDICT.json"
        ).read_text(encoding="utf-8")
    )
    severity_expected = {
        f["finding_id"]: f["original_severity"] for f in review_verdict["findings"]
    }
    severity_mismatch = [
        f["finding_id"]
        for f in trace_rows
        if f["original_severity"] != severity_expected.get(f["finding_id"])
    ]
    missing_locations = [
        f["finding_id"]
        for f in trace_rows
        if not f.get("exact_locations") or not f.get("acceptance_test_id")
    ]
    ok_c07 = (
        trace_ids == [f"F-{i:02d}" for i in range(1, 17)]
        and len(trace_rows) == 16
        and len(set(trace_ids)) == 16
        and not severity_mismatch
        and not missing_locations
        and trace["summary"]["required_encoded_in_c_r2_2"] == 13
        and trace["summary"]["required_not_encoded"] == 0
        and trace["summary"]["renamed_findings"] == 0
        and trace["summary"]["merged_findings"] == 0
        and trace["summary"]["dropped_findings"] == 0
    )
    record(
        "C07",
        "All 16 finding IDs are traced once with their original severities, locations and acceptance tests; none renamed, merged or dropped",
        ok_c07,
        f"traced={len(trace_rows)} severity_mismatch={severity_mismatch} missing_locations={missing_locations}",
    )

    # ------------------------------------------------------------------ C08
    chain = gate["gate_chain"]
    entries = [e["gate_id"] for e in chain["entries"]]
    prov = gate["statistical_summary_schema"]["required_analysis_provenance"]
    ok_c08 = (
        chain["count"] == 4
        and entries == ["pre_launch", "post_run", "pre_analysis", "post_analysis"]
        and chain["order"] == entries
        and "analysis_provenance.executed_source_sha256" in prov
        and "analysis_provenance.analysis_manifest_sha256" in prov
        and "analysis_provenance.summary_payload_sha256" in prov
        and gate["boundary"]["execution_authorized"] is False
    )
    record(
        "C08",
        "Gate chain has exactly four entries in order and the summary hash fields are named",
        ok_c08,
        f"entries={entries}",
    )

    # ------------------------------------------------------------------ C09
    od = {x["id"]: x for x in blockers["open_decisions"]}
    blk = {x["id"]: x for x in blockers["blockers"]}
    lock_fields = set(od["OD-05"].get("required_plan_lock_fields") or []) | set(
        od["OD-08"].get("required_plan_lock_fields") or []
    )
    rs = blockers["readiness_split"]
    ok_c09 = (
        od["OD-05"]["blocking"] is True
        and od["OD-05"]["blocking_scope"] == "PRE_LAUNCH_LOCK"
        and od["OD-08"]["blocking"] is True
        and od["OD-08"]["blocking_scope"] == "PRE_LAUNCH_LOCK"
        and {
            "amendment_conditions_file_sha256",
            "amendment_conditions_binding_sha256",
        }.issubset(lock_fields)
        and all(blk[b]["status"] == "OPEN" for b in ("BLK-01", "BLK-02", "BLK-03", "BLK-05"))
        and blk["BLK-06"]["status"] != "CLOSED"
        and rs["review_readiness"]["status"] == "READY"
        and rs["lock_readiness"]["status"] == "BLOCKED"
        and rs["execution_readiness"]["status"] == "BLOCKED"
        and blockers["execution_authorized"] is False
    )
    record(
        "C09",
        "OD-05/OD-08 remain PRE_LAUNCH_LOCK blockers with the conditions hash, execution blockers stay open, and readiness is READY/BLOCKED/BLOCKED",
        ok_c09,
        f"OD05={od['OD-05']['blocking_scope']} OD08={od['OD-08']['blocking_scope']} "
        f"BLK06={blk['BLK-06']['status']}",
    )

    # ------------------------------------------------------------------ C10
    sv = summary["static_validation"]
    ok_c10 = (
        summary["verdict"]
        in {
            "C_R2_2_READY_FOR_INDEPENDENT_REVIEW",
            "C_R2_2_REMEDIATION_PARTIAL",
            "C_R2_2_REMEDIATION_BLOCKED",
        }
        and summary["verdict"] == "C_R2_2_READY_FOR_INDEPENDENT_REVIEW"
        and summary["acceptance_declared"] is False
        and summary["self_acceptance_declared"] is False
        and summary["winner_status_preserved"] == "NOT_DECLARED"
        and summary["original_workstream_c_verdict_preserved"] == "WORKSTREAM_C_INCONCLUSIVE"
        and summary["execution_authorized"] is False
        and sv["status"] in {"PENDING", "PASS"}
        and (sv["status"] != "PASS" or sv.get("failed_checks", 0) == 0)
        and summary["conditions_summary"]["total_conditions"] == 45
        and summary["acceptance_tests_summary"]["at_15_passed"] is False
    )
    record(
        "C10",
        "Summary states one allowed review-readiness verdict, no acceptance, preserved run_001/winner, and consistent 45-condition/16-test counts",
        ok_c10,
        f"verdict={summary['verdict']} static_validation={sv['status']} "
        f"acceptance={summary['acceptance_declared']}",
    )

    # ------------------------------------------------------------------ C11
    registered = {c["file"] for c in register["changed_files"]}
    actual = {p.name for p in PKG.iterdir() if p.is_file()}
    # The register lists the package artifacts but not itself; SHA256SUMS.txt is
    # generated last and is listed before it exists.
    expected_registered = set(ALL_REGISTERED) - {"CHANGED_FILE_REGISTER.json"}
    unregistered = sorted(actual - registered - {"CHANGED_FILE_REGISTER.json"})
    ok_c11 = registered == expected_registered and not unregistered
    record(
        "C11",
        "Changed-file register enumerates the package file set and no present file is unregistered",
        ok_c11,
        f"registered={len(registered)} present={len(actual)} unregistered={unregistered}",
    )

    # ------------------------------------------------------------------ C12
    manifest_entries = inventory["historical_manifest_preservation"]["manifests"]
    manifest_fail = []
    for m in manifest_entries:
        p = REPO / m["path"]
        actual_sha = sha256_file(p) if p.is_file() else "MISSING"
        if not (
            m["match"] is True
            and m["expected_sha256"] == m["actual_sha256"]
            and actual_sha == m["expected_sha256"]
        ):
            manifest_fail.append(m["name"])
    source_fail = []
    for s in inventory["sources"]:
        p = REPO / s["path"]
        if not p.is_file() or sha256_file(p) != s["sha256"]:
            source_fail.append(s["source_id"])
    ok_c12 = (
        len(manifest_entries) == 10
        and not manifest_fail
        and len(inventory["sources"]) == 37
        and not source_fail
        and inventory["historical_manifest_preservation"]["all_match"] is True
    )
    record(
        "C12",
        "All 10 historical manifests and all 37 source artifacts still match their recorded raw-byte SHA-256",
        ok_c12,
        f"manifests={len(manifest_entries)} manifest_fail={manifest_fail} "
        f"sources={len(inventory['sources'])} source_fail={source_fail}",
    )

    # ------------------------------------------------------------------ C13
    def all_false(obj) -> bool:
        return all(v is False for v in obj.values() if isinstance(v, bool))

    forbidden = list(PKG.rglob("PILOT_VARIANCE_AND_BUDGET.json")) + [
        p for p in PKG.rglob("*") if p.is_dir() and "run_002" in p.name.lower()
    ]
    ok_c13 = (
        all_false(summary["boundary"])
        and all_false(blockers["boundary"])
        and all_false(gate["boundary"])
        and all_false(binding["boundary"])
        and summary["execution_authorization"] == "NONE"
        and blockers["execution_authorization"] == "NONE"
        and gate["execution_authorization"] == "NONE"
        and binding["execution_authorization"] == "NONE"
        and not forbidden
    )
    record(
        "C13",
        "All boundary flags are false, execution authorization is NONE, and no pilot/run_002 artifact exists",
        ok_c13,
        f"forbidden_artifacts={[str(p.relative_to(PKG)) for p in forbidden]}",
    )

    # ------------------------------------------------------------------ C14
    report_text = (PKG / "C_R2_2_REMEDIATION_REPORT.md").read_text(encoding="utf-8")
    required_snippets = [
        "C_R2_2_READY_FOR_INDEPENDENT_REVIEW",
        "46 dash bullets",
        "6 corpus-table",
        "45",
        "AT-15",
        "NOT_DECLARED",
        "NONE",
        "F-03",
        "F-04",
        "F-07",
        "F-09",
    ]
    absent = [s for s in required_snippets if s not in report_text]
    ok_c14 = not absent
    record(
        "C14",
        "Remediation report states the verdict, the four substantive corrections, the corrected counts and the boundary",
        ok_c14,
        f"absent_snippets={absent}",
    )

    # ------------------------------------------------------------------ summary
    total = len(checks)
    passed = sum(1 for c in checks if c["status"] == "PASS")
    failed = [c["check_id"] for c in checks if c["status"] == "FAIL"]
    overall = "PASS" if not failed else "FAIL"
    report = {
        "schema": "phase10.workstream_c_protocol_amendment.c_r2_2.static_validation_report.v1",
        "remediation_id": "C-R2.2",
        "generated": summary["generated"],
        "validator": "validate_c_r2_2.py",
        "validation_type": "STATIC_DOCUMENTARY_ONLY",
        "runtime_or_benchmark_evidence_claimed": False,
        "overall_status": overall,
        "checks_total": total,
        "checks_passed": passed,
        "checks_failed": len(failed),
        "failed_check_ids": failed,
        "check_results": checks,
        "manifest_note": "C_R2_2_MANIFEST.sha256 is generated last, excludes itself, and is verified by a separate after-manifest step. The validator does not rewrite the manifest.",
        "boundary": {
            "benchmark_executed": False,
            "pilot_executed": False,
            "run_002_executed": False,
            "corpus_downloaded": False,
            "environment_changed": False,
            "historical_evidence_modified": False,
            "execution_authorized": False,
        },
        "execution_authorization": "NONE",
    }
    out = PKG / "STATIC_VALIDATION_REPORT.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"overall: {overall} ({passed}/{total} checks passed)")
    for c in checks:
        print(f"  {c['check_id']}: {c['status']}")
        if c["status"] == "FAIL":
            print(f"      {c['detail']}")
    return 0 if overall == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
