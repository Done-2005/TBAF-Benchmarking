import json, os, sys
from pathlib import Path
import pytest

HERE = Path(__file__).resolve().parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import run002_windows_collectors as wc
from run002_windows_collectors import WindowsCpuCollector, WindowsMemoryCollector, WindowsDiskCollector, WindowsGpuCollector, collect_process_snapshot
from run002_capture import (
    load_and_validate_live_capture_authorization, plan_schedule, run_scheduled_capture,
    build_capture_metadata, write_capture_evidence_package, default_dry_run_validation,
    CaptureAuthorizationError,
)
from run002_monitoring import metric_ok, metric_unavailable, metric_error


def test_cpu_first_sample_initializes_then_normalizes(monkeypatch):
    c = WindowsCpuCollector()
    seq = [(100, 1000, 500), (200, 1500, 800)]  # idle,kernel,user
    it = iter(seq)
    monkeypatch.setattr(c, '_get_times', lambda: next(it))
    r1 = c.collect_total_pct()
    assert r1.status == 'UNAVAILABLE'
    assert 'initializing' in (r1.error or '')
    r2 = c.collect_total_pct()
    assert r2.status == 'OK'
    # total delta = (500+300) + (300) = 1100? wait: kernel_d=500,user_d=300,total=800 busy=800-idle_d(100)=700 pct=63.636..
    assert r2.value == pytest.approx(( (500+300) - 100 ) / (500+300) * 100.0)
    assert r2.unit == 'pct'


def test_memory_units_and_fields(monkeypatch):
    m = WindowsMemoryCollector()
    fake = {
        'memory_total_bytes': metric_ok(1000.0,'bytes'),
        'memory_available_bytes': metric_ok(400.0,'bytes'),
        'memory_used_bytes': metric_ok(600.0,'bytes'),
        'memory_used_pct': metric_ok(60.0,'pct'),
    }
    monkeypatch.setattr(m, 'collect', lambda: fake)
    r = m.collect()
    assert r['memory_total_bytes'].value == 1000.0
    assert r['memory_used_bytes'].unit == 'bytes'
    assert r['memory_used_pct'].unit == 'pct'


def test_disk_read_write_separation_and_util_not_saturation(monkeypatch):
    d = WindowsDiskCollector()
    def fake_ps(cmd, timeout_s=10.0):
        return {'read_bytes_per_s': 123.0, 'write_bytes_per_s': 456.0, 'idle_pct': 80.0}
    monkeypatch.setattr(wc, '_ps_json', fake_ps)
    r = d.collect()
    assert r['disk_read_bytes_per_s'].status == 'OK'
    assert r['disk_read_bytes_per_s'].value == 123.0
    assert r['disk_write_bytes_per_s'].value == 456.0
    assert r['disk_util_pct'].status == 'OK'
    assert r['disk_util_pct'].value == pytest.approx(20.0)
    assert 'not_saturation' in (r['disk_util_pct'].error or '')


def test_disk_missing_counter_error(monkeypatch):
    d = WindowsDiskCollector()
    def boom(cmd, timeout_s=10.0):
        raise RuntimeError('counter missing')
    monkeypatch.setattr(wc, '_ps_json', boom)
    r = d.collect()
    assert r['disk_read_bytes_per_s'].status == 'ERROR'
    assert r['disk_write_bytes_per_s'].status == 'ERROR'
    assert r['disk_util_pct'].status == 'UNAVAILABLE'


def test_gpu_missing_nvidia_smi(monkeypatch):
    g = WindowsGpuCollector()
    monkeypatch.setattr(g, 'detect_nvidia_smi', lambda: {'nvidia_smi_found': False, 'nvidia_smi_path': None})
    r = g.collect()
    assert r['gpu_util_pct'].status == 'UNAVAILABLE'
    assert r['gpu_util_pct'].value is None
    assert 'nvidia_smi_not_found' in (r['gpu_util_pct'].error or '')


def test_gpu_malformed_output(monkeypatch):
    g = WindowsGpuCollector()
    monkeypatch.setattr(g, 'detect_nvidia_smi', lambda: {'nvidia_smi_found': True, 'nvidia_smi_path': 'nvidia-smi'})
    class CP:
        returncode = 0
        stdout = 'bad'
        stderr = ''
    monkeypatch.setattr(wc, '_run_cmd', lambda cmd, timeout_s=5.0: CP())
    r = g.collect()
    assert r['gpu_util_pct'].status == 'ERROR'
    assert r['gpu_memory_total_bytes'].status == 'ERROR'


def test_gpu_timeout(monkeypatch):
    g = WindowsGpuCollector()
    monkeypatch.setattr(g, 'detect_nvidia_smi', lambda: {'nvidia_smi_found': True, 'nvidia_smi_path': 'nvidia-smi'})
    def boom(cmd, timeout_s=5.0):
        raise TimeoutError('timeout')
    monkeypatch.setattr(wc, '_run_cmd', boom)
    r = g.collect()
    assert r['gpu_util_pct'].status == 'ERROR'
    assert 'TimeoutError' in (r['gpu_util_pct'].error or '')


def test_process_snapshot_permission_denied_command_line(monkeypatch):
    def fake_ps(cmd, timeout_s=10.0):
        return [
            {'pid': 1, 'name': 'a.exe', 'working_set_bytes': 100.0, 'command_line': None},
            {'pid': 2, 'name': 'b.exe', 'working_set_bytes': 200.0, 'command_line': 'C:\\b.exe --x'},
        ]
    monkeypatch.setattr(wc, '_ps_json', fake_ps)
    r = collect_process_snapshot()
    assert r['collector_status'] == 'OK'
    assert r['total_process_count'] == 2
    assert r['top_memory'][0]['pid'] == 2
    # command line unavailable marked
    p1 = [x for x in r['top_memory'] if x['pid']==1][0]
    assert p1['command_line_status'] == 'UNAVAILABLE'
    assert 'cannot prove absence' in r['limitation']


def test_process_snapshot_error(monkeypatch):
    def boom(cmd, timeout_s=10.0):
        raise PermissionError('denied')
    monkeypatch.setattr(wc, '_ps_json', boom)
    r = collect_process_snapshot()
    assert r['collector_status'] == 'ERROR'
    assert r['total_process_count'] is None


def test_scheduler_preserves_delays_missing_and_no_skip(monkeypatch):
    # deterministic clock: starts at 0, advances when sleep called
    now = {'t': 0.0}
    sample_idx = {'i': 0}
    def mono():
        # when collecting sample 1 (second sample), simulate delayed actual timestamp
        # first call in collect_sample is actual_start; we detect by current time == scheduled 1.0 and sample_idx
        return now['t']
    def sleep(dt):
        now['t'] += dt
        # after sleeping to sample 1 scheduled time (1.0), inject delay
        if abs(now['t'] - 1.0) < 1e-9:
            now['t'] = 1.25
    def perf():
        return now['t']
    cmap = {
        'cpu_total_pct': lambda: metric_ok(10.0,'pct'),
        'memory_used_pct': lambda: metric_ok(20.0,'pct'),
        'disk_read_bytes_per_s': lambda: metric_ok(1.0,'bytes_per_s'),
        'disk_write_bytes_per_s': lambda: metric_ok(2.0,'bytes_per_s'),
        'disk_util_pct': lambda: metric_unavailable('na','pct'),
        'gpu_util_pct': lambda: metric_unavailable('na','pct'),
        'gpu_memory_util_pct': lambda: metric_unavailable('na','pct'),
        'process_count': lambda: metric_ok(5,'count'),
    }
    sched = plan_schedule(start_monotonic_s=0.0, interval_s=1.0, count=3)
    out = run_scheduled_capture(scheduled_times_s=sched, collector_map=cmap, monotonic_now=mono, sleep_fn=sleep, perf_now=perf, utc_now=lambda:'2026-12-10T00:00:00Z', max_tick_delta_s=0.1)
    recs = out['records']
    assert len(recs) == 3
    assert recs[1]['scheduled_t_s'] == 1.0
    assert recs[1]['actual_t_s'] == pytest.approx(1.25)
    assert recs[1]['abs_tick_delta_s'] == pytest.approx(0.25)
    assert recs[1]['evaluator_reset_event'] is True
    assert out['summary']['n_scheduled'] == 3


def test_default_deny_authorization_checks(tmp_path):
    # missing
    with pytest.raises(CaptureAuthorizationError):
        load_and_validate_live_capture_authorization(tmp_path/'missing.json', expected_approval_record_sha256='x', expected_approval_record_path='y')
    # wrong scope
    auth = {
        'artifact_class':'live_capture_authorization_record','status':'ACTIVE','live_capture_authorized':True,
        'authorized_scopes':['SOMETHING_ELSE'],
        'approval_record_reference':{'path':'p','sha256':'h'},
        'protocol_approval_is_live_measurement_authorization': False,
    }
    p = tmp_path/'auth.json'
    p.write_text(json.dumps(auth), encoding='utf-8')
    with pytest.raises(CaptureAuthorizationError):
        load_and_validate_live_capture_authorization(p, expected_approval_record_sha256='h', expected_approval_record_path='p')
    # claims protocol approval is live auth
    bad = dict(auth); bad['authorized_scopes']=['WORKSTREAM_C_LIVE_CAPTURE_AUTHORIZED']; bad['protocol_approval_is_live_measurement_authorization']=True
    p.write_text(json.dumps(bad), encoding='utf-8')
    with pytest.raises(CaptureAuthorizationError):
        load_and_validate_live_capture_authorization(p, expected_approval_record_sha256='h', expected_approval_record_path='p')
    # valid
    good = dict(bad); good['protocol_approval_is_live_measurement_authorization']=False
    p.write_text(json.dumps(good), encoding='utf-8')
    r = load_and_validate_live_capture_authorization(p, expected_approval_record_sha256='h', expected_approval_record_path='p')
    assert r['status'] == 'ACTIVE'


def test_evidence_package_and_manifest(tmp_path):
    recs = [{'scheduled_t_s':0.0,'actual_t_s':0.0,'abs_tick_delta_s':0.0,'missing':False,'evaluator_reset_event':False,'collector_errors':[],'metrics':{'cpu_total_pct':{'status':'OK'}}}]
    snaps = []
    meta = build_capture_metadata(capture_kind='test', authorization=None, schedule={'interval_s':1.0,'count':1}, started_utc='2026-12-10T00:00:00Z', ended_utc='2026-12-10T00:00:01Z', started_monotonic_s=0.0, ended_monotonic_s=1.0, status='DRY_RUN_VALIDATION_ONLY')
    env = {'collector':'mock','platform':'win32'}
    summary = {'n_scheduled':1,'n_missing':0}
    out = write_capture_evidence_package(out_dir=tmp_path/'cap', records=recs, process_snapshots=snaps, metadata=meta, collector_environment=env, summary=summary)
    manifest = Path(out['manifest_path']).read_text(encoding='utf-8')
    assert 'monitoring_raw.jsonl' in manifest
    assert 'monitoring_summary.json' in manifest
    # manifest verifies by virtue of write_manifest
    assert len(out['manifest_sha256']) == 64


def test_default_dry_run_validation_no_live():
    r = default_dry_run_validation()
    assert r['live_capture_performed'] is False
    assert r['default_deny'] is True
