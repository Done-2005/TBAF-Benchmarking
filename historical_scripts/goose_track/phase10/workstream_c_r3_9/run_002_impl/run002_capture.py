"""Capture entry point / scheduler integration for Workstream C (bounded).

DEFAULT DENY: live capture is refused unless an explicit live-capture authorization
record is provided and validates. Protocol approval alone is NOT live-measurement
authorization. This task does not authorize live capture.

No live scheduler/monitoring daemon is started during validation.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence
import argparse
import json
import os
import time

from run002_monitoring import (
    APPROVED_MAX_TICK_DELTA_S,
    collect_sample,
    make_process_snapshot,
    sha256_bytes,
    sha256_file,
    summarize_samples,
    classify_quiet_window,
    utc_now_iso,
    write_json,
    write_jsonl,
    write_manifest,
)

class CaptureAuthorizationError(ValueError):
    pass

class CaptureError(RuntimeError):
    pass

REQUIRED_LIVE_SCOPE = "WORKSTREAM_C_LIVE_CAPTURE_AUTHORIZED"


def load_and_validate_live_capture_authorization(
    auth_path: Path,
    *,
    expected_approval_record_sha256: str,
    expected_approval_record_path: str,
    required_scope: str = REQUIRED_LIVE_SCOPE,
) -> Dict[str, Any]:
    if not auth_path.exists():
        raise CaptureAuthorizationError('authorization_record_missing')
    data = json.loads(auth_path.read_text(encoding='utf-8'))
    if data.get('artifact_class') != 'live_capture_authorization_record':
        raise CaptureAuthorizationError('invalid_artifact_class')
    if data.get('status') != 'ACTIVE':
        raise CaptureAuthorizationError('authorization_not_active')
    if data.get('live_capture_authorized') is not True:
        raise CaptureAuthorizationError('live_capture_not_authorized')
    scopes = data.get('authorized_scopes') or []
    if required_scope not in scopes:
        raise CaptureAuthorizationError('required_scope_missing')
    # Must reference delegated approval record; approval alone is not enough, but reference must match.
    ref = data.get('approval_record_reference') or {}
    if ref.get('path') != expected_approval_record_path:
        raise CaptureAuthorizationError('approval_record_path_mismatch')
    if ref.get('sha256') != expected_approval_record_sha256:
        raise CaptureAuthorizationError('approval_record_sha256_mismatch')
    # prevent treating protocol approval as live-measurement authorization
    if data.get('protocol_approval_is_live_measurement_authorization') is True:
        raise CaptureAuthorizationError('invalid_authorization_claims_protocol_approval_is_live_authorization')
    return data


def plan_schedule(*, start_monotonic_s: float, interval_s: float = 1.0, count: int) -> List[float]:
    if interval_s <= 0:
        raise CaptureError('interval_s must be > 0')
    if count < 0:
        raise CaptureError('count must be >= 0')
    return [float(start_monotonic_s + i * interval_s) for i in range(count)]


def run_scheduled_capture(
    *,
    scheduled_times_s: Sequence[float],
    collector_map: Dict[str, Any],
    monotonic_now: Callable[[], float],
    sleep_fn: Callable[[float], None],
    perf_now: Callable[[], float] = time.perf_counter,
    utc_now: Callable[[], str] = utc_now_iso,
    max_tick_delta_s: float = APPROVED_MAX_TICK_DELTA_S,
    process_snapshot_every_n_samples: Optional[int] = 30,
    process_snapshot_fn: Optional[Callable[[], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Deterministic scheduler loop using injected clock/sleep/collectors.

    Does not skip failed samples. Missing timestamps/collector failures are preserved by collectors.
    """
    records: List[Dict[str, Any]] = []
    process_snapshots: List[Dict[str, Any]] = []
    for i, sched in enumerate(scheduled_times_s):
        # sleep until scheduled time
        now = float(monotonic_now())
        delay = float(sched) - now
        if delay > 0:
            sleep_fn(delay)
        # collect; actual_t_s is captured inside collect_sample from monotonic_now
        rec = collect_sample(
            sequence_index=i,
            scheduled_t_s=float(sched),
            collector_map=collector_map,
            monotonic_now=monotonic_now,
            perf_now=perf_now,
            utc_now=utc_now,
            missing=False,
        )
        # classify reset using approved binding
        rec['abs_tick_delta_s'] = abs(float(rec['actual_t_s']) - float(rec['scheduled_t_s']))
        rec['tick_delta_s'] = float(rec['actual_t_s']) - float(rec['scheduled_t_s'])
        rec['evaluator_reset_event'] = bool(rec.get('missing') or rec['abs_tick_delta_s'] > max_tick_delta_s or rec['metrics']['cpu_total_pct']['status'] != 'OK')
        rec['evaluator_eligible_sample'] = (not rec['evaluator_reset_event'])
        records.append(rec)
        if process_snapshot_every_n_samples and process_snapshot_fn and ((i + 1) % process_snapshot_every_n_samples == 0):
            snap = process_snapshot_fn()
            # ensure required limitation
            if 'limitation' not in snap:
                snap['limitation'] = '30s process snapshots cannot prove absence of short-lived activity between snapshots'
            process_snapshots.append(snap)
    return {
        'records': records,
        'process_snapshots': process_snapshots,
        'summary': summarize_samples(records, max_tick_delta_s=max_tick_delta_s),
    }


def build_capture_metadata(*, capture_kind: str, authorization: Optional[Dict[str, Any]], schedule: Dict[str, Any], started_utc: str, ended_utc: str, started_monotonic_s: float, ended_monotonic_s: float, status: str, notes: Optional[List[str]] = None) -> Dict[str, Any]:
    return {
        'artifact_class': 'workstream_c_capture_metadata',
        'capture_kind': capture_kind,
        'status': status,
        'authorization_present': authorization is not None,
        'authorization_record_id': (authorization or {}).get('record_id'),
        'schedule': schedule,
        'started_utc': started_utc,
        'ended_utc': ended_utc,
        'started_monotonic_s': started_monotonic_s,
        'ended_monotonic_s': ended_monotonic_s,
        'approved_max_tick_delta_s': APPROVED_MAX_TICK_DELTA_S,
        'notes': notes or [],
    }


def write_capture_evidence_package(
    *,
    out_dir: Path,
    records: Sequence[Dict[str, Any]],
    process_snapshots: Sequence[Dict[str, Any]],
    metadata: Dict[str, Any],
    collector_environment: Dict[str, Any],
    summary: Dict[str, Any],
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    # never report incomplete/failed capture as successful
    if metadata.get('status') == 'CAPTURE_COMPLETED' and any(r.get('missing') for r in records):
        raise CaptureError('capture cannot be marked CAPTURE_COMPLETED when missing samples exist without explicit incomplete status handling')
    raw_path = out_dir / 'monitoring_raw.jsonl'
    snap_path = out_dir / 'process_snapshots.jsonl'
    meta_path = out_dir / 'capture_metadata.json'
    env_path = out_dir / 'collector_environment.json'
    summary_path = out_dir / 'monitoring_summary.json'
    write_jsonl(records, raw_path)
    write_jsonl(process_snapshots, snap_path)
    write_json(metadata, meta_path)
    write_json(collector_environment, env_path)
    write_json(summary, summary_path)
    manifest_path = out_dir / 'CAPTURE_EVIDENCE_MANIFEST.sha256'
    manifest_sha = write_manifest(manifest_path, [raw_path, snap_path, meta_path, env_path, summary_path])
    return {
        'raw_path': str(raw_path),
        'process_snapshots_path': str(snap_path),
        'metadata_path': str(meta_path),
        'collector_environment_path': str(env_path),
        'summary_path': str(summary_path),
        'manifest_path': str(manifest_path),
        'manifest_sha256': manifest_sha,
    }


def default_dry_run_validation() -> Dict[str, Any]:
    # static validation only; no live capture, no real collectors invoked
    plan = plan_schedule(start_monotonic_s=1000.0, interval_s=1.0, count=3)
    return {
        'status': 'DRY_RUN_VALIDATION_ONLY',
        'live_capture_performed': False,
        'scheduler_plan_count': len(plan),
        'first_three_scheduled_t_s': plan,
        'approved_max_tick_delta_s': APPROVED_MAX_TICK_DELTA_S,
        'default_deny': True,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description='Workstream C capture entry point (default deny)')
    ap.add_argument('--dry-run-validate', action='store_true')
    ap.add_argument('--execute-live-capture', action='store_true')
    ap.add_argument('--authorization-record', default=None)
    ap.add_argument('--expected-approval-record-sha256', default='')
    ap.add_argument('--expected-approval-record-path', default='')
    args = ap.parse_args(argv)

    if args.execute_live_capture:
        if not args.authorization_record:
            print('LIVE_CAPTURE_REFUSED: authorization record required')
            return 3
        try:
            load_and_validate_live_capture_authorization(
                Path(args.authorization_record),
                expected_approval_record_sha256=args.expected_approval_record_sha256,
                expected_approval_record_path=args.expected_approval_record_path,
            )
        except Exception as e:
            print(f'LIVE_CAPTURE_REFUSED: {e}')
            return 3
        # Even with valid record, this task does not authorize live capture.
        print('LIVE_CAPTURE_REFUSED: live capture not enabled in this task/context; implementation-only mode')
        return 3

    if args.dry_run_validate or (not args.execute_live_capture):
        print(json.dumps(default_dry_run_validation(), indent=2))
        return 0

    print('LIVE_CAPTURE_REFUSED: default deny')
    return 3


if __name__ == '__main__':
    raise SystemExit(main())
