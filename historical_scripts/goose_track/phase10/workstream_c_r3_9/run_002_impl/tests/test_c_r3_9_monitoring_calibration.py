import copy, json, math, sys
from pathlib import Path
import pytest

HERE = Path(__file__).resolve().parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from run002_monitoring import (
    APPROVED_MAX_TICK_DELTA_S, MetricReading, assert_no_live_execution, collect_sample,
    metric_ok, metric_unavailable, metric_error, sample_to_drift_input, summarize_samples,
    write_jsonl, write_manifest, sha256_file,
)
from run002_calibration import cross_check_pass, validate_run_records, validate_calibration_runs
from run002_drift import sustained_above_threshold


def fixed_clock(values):
    it = iter(values)
    last = {'v': values[-1]}
    def f():
        try:
            last['v'] = next(it)
        except StopIteration:
            pass
        return last['v']
    return f


def ok_collectors(cpu=5.0, mem=40.0, dr=1000.0, dw=2000.0, du=None, gpu=None, gpum=None, proc=100):
    return {
        'cpu_total_pct': lambda: metric_ok(cpu, 'pct'),
        'memory_used_pct': lambda: metric_ok(mem, 'pct'),
        'disk_read_bytes_per_s': lambda: metric_ok(dr, 'bytes_per_s'),
        'disk_write_bytes_per_s': lambda: metric_ok(dw, 'bytes_per_s'),
        'disk_util_pct': (lambda: metric_unavailable('not_supported')) if du is None else (lambda: metric_ok(du,'pct')),
        'gpu_util_pct': (lambda: metric_unavailable('no_nvidia_gpu')) if gpu is None else (lambda: metric_ok(gpu,'pct')),
        'gpu_memory_util_pct': (lambda: metric_unavailable('no_nvidia_gpu')) if gpum is None else (lambda: metric_ok(gpum,'pct')),
        'process_count': lambda: metric_ok(proc, 'count'),
    }


def test_collect_sample_normal_and_drift_compat():
    mono = fixed_clock([100.0, 100.01, 100.02, 100.03])  # start, end, (extra)
    perf = fixed_clock([50.0, 50.005])
    rec = collect_sample(sequence_index=0, scheduled_t_s=100.0, collector_map=ok_collectors(), monotonic_now=mono, perf_now=perf, utc_now=lambda: '2026-12-10T00:00:00Z')
    assert rec['missing'] is False
    assert rec['actual_t_s'] == 100.0
    assert rec['tick_delta_s'] == 0.0
    assert rec['abs_tick_delta_s'] == 0.0
    assert rec['overhead_s'] == pytest.approx(0.01)
    assert rec['metrics']['gpu_util_pct']['status'] == 'UNAVAILABLE'
    assert rec['metrics']['gpu_util_pct']['value'] is None  # not coerced to zero
    assert rec['normalized_cpu_pct'] == 5.0
    assert rec['evaluator_reset_event'] is False
    drift_in = sample_to_drift_input(rec)
    assert drift_in == {'scheduled_t_s':100.0,'actual_t_s':100.0,'normalized_cpu_pct':5.0,'missing':False}


def test_delayed_sample_is_reset_event_and_evaluator_resets():
    # scheduled 1.0, actual 1.2 => abs delta 0.2 > 0.1
    mono = fixed_clock([1.2, 1.21])
    perf = fixed_clock([1.0, 1.0])
    rec = collect_sample(sequence_index=1, scheduled_t_s=1.0, collector_map=ok_collectors(cpu=90.0), monotonic_now=mono, perf_now=perf, utc_now=lambda:'2026-12-10T00:00:01Z')
    assert rec['abs_tick_delta_s'] == pytest.approx(0.2)
    assert rec['evaluator_reset_event'] is True
    # evaluator semantics: delayed sample resets counter
    samples = [
        {'scheduled_t_s':0.0,'actual_t_s':0.0,'normalized_cpu_pct':90.0,'missing':False},
        {'scheduled_t_s':1.0,'actual_t_s':1.2,'normalized_cpu_pct':90.0,'missing':False}, # delayed
        {'scheduled_t_s':2.0,'actual_t_s':2.0,'normalized_cpu_pct':90.0,'missing':False},
        {'scheduled_t_s':3.0,'actual_t_s':3.0,'normalized_cpu_pct':90.0,'missing':False},
    ]
    out = sustained_above_threshold(samples, threshold=80.0, required_consecutive=2, max_tick_delta_s=APPROVED_MAX_TICK_DELTA_S)
    assert out['sustained_breach'] is True
    assert out['first_breach_index'] == 2  # reset at index 1


def test_missing_sample_resets_counter():
    samples = [
        {'scheduled_t_s':0.0,'actual_t_s':0.0,'normalized_cpu_pct':90.0,'missing':False},
        {'scheduled_t_s':1.0,'actual_t_s':1.0,'normalized_cpu_pct':90.0,'missing':True},
        {'scheduled_t_s':2.0,'actual_t_s':2.0,'normalized_cpu_pct':90.0,'missing':False},
        {'scheduled_t_s':3.0,'actual_t_s':3.0,'normalized_cpu_pct':90.0,'missing':False},
    ]
    out = sustained_above_threshold(samples, threshold=80.0, required_consecutive=2, max_tick_delta_s=0.1)
    assert out['sustained_breach'] is True
    assert out['first_breach_index'] == 2


def test_unavailable_metric_not_coerced_to_zero():
    mono = fixed_clock([10.0, 10.01])
    perf = fixed_clock([1.0, 1.0])
    rec = collect_sample(sequence_index=0, scheduled_t_s=10.0, collector_map=ok_collectors(gpu=None, du=None), monotonic_now=mono, perf_now=perf, utc_now=lambda:'2026-12-10T00:00:00Z')
    assert rec['metrics']['gpu_util_pct']['status'] == 'UNAVAILABLE'
    assert rec['metrics']['gpu_util_pct']['value'] is None
    assert rec['metrics']['disk_util_pct']['status'] == 'UNAVAILABLE'
    assert rec['metrics']['disk_util_pct']['value'] is None


def test_collector_error_preserved():
    mono = fixed_clock([10.0, 10.01])
    perf = fixed_clock([1.0, 1.0])
    cm = ok_collectors()
    cm['cpu_total_pct'] = lambda: (_ for _ in ()).throw(RuntimeError('boom'))  # generator trick not used
    def bad(): raise RuntimeError('boom')
    cm['cpu_total_pct'] = bad
    rec = collect_sample(sequence_index=0, scheduled_t_s=10.0, collector_map=cm, monotonic_now=mono, perf_now=perf, utc_now=lambda:'2026-12-10T00:00:00Z')
    assert rec['metrics']['cpu_total_pct']['status'] == 'ERROR'
    assert rec['metrics']['cpu_total_pct']['value'] is None
    assert 'cpu_total_pct' in rec['collector_errors']
    assert rec['cpu_metric_usable'] is False
    assert rec['evaluator_reset_event'] is True


def test_threshold_breach_classification_via_evaluator():
    # 5 consecutive above threshold, no resets
    samples = [{'scheduled_t_s':float(i),'actual_t_s':float(i),'normalized_cpu_pct':95.0,'missing':False} for i in range(5)]
    out = sustained_above_threshold(samples, threshold=80.0, required_consecutive=5, max_tick_delta_s=0.1)
    assert out['sustained_breach'] is True
    assert out['first_breach_index'] == 0
    # below threshold
    samples2 = [{'scheduled_t_s':float(i),'actual_t_s':float(i),'normalized_cpu_pct':50.0,'missing':False} for i in range(5)]
    out2 = sustained_above_threshold(samples2, threshold=80.0, required_consecutive=5, max_tick_delta_s=0.1)
    assert out2['sustained_breach'] is False


def test_calibration_pass_and_fail():
    def mk_run(max_delta=0.02, p95_delta=0.01, overhead=0.01, missing=False):
        recs=[]
        for i in range(120):
            d = max_delta if i == 119 else p95_delta
            recs.append({
                'sequence_index':i,'scheduled_t_s':float(i),'actual_t_s':float(i)+d,'actual_start_t_s':float(i)+d,
                'actual_end_t_s':float(i)+d+overhead,'actual_perf_start_s':float(i),'actual_perf_end_s':float(i)+0.001,
                'timestamp_utc':'2026-12-10T00:00:00Z','tick_delta_s':d,'abs_tick_delta_s':abs(d),'overhead_s':overhead,
                'missing':missing,'missing_reason':None,'collector_errors':[],
                'metrics':{},'normalized_cpu_pct':10.0,'cpu_metric_usable':True,'evaluator_reset_event':abs(d)>0.1 or missing,'evaluator_eligible_sample':abs(d)<=0.1 and not missing
            })
        return recs
    ok = validate_run_records(mk_run(max_delta=0.08, p95_delta=0.02, overhead=0.05))
    assert ok['status'] == 'PASS'
    bad = validate_run_records(mk_run(max_delta=0.2, p95_delta=0.02, overhead=0.05))
    assert bad['status'] == 'FAIL'
    assert bad['checks']['max_abs_tick_delta_s_le_binding'] is False
    bad2 = validate_run_records(mk_run(max_delta=0.08, p95_delta=0.06, overhead=0.05))
    assert bad2['status'] == 'FAIL'
    assert bad2['checks']['p95_abs_tick_delta_s_le_0_050s'] is False
    agg = validate_calibration_runs([ok, ok, ok])
    assert agg['status'] == 'PASS'
    agg2 = validate_calibration_runs([ok, bad, ok])
    assert agg2['status'] == 'FAIL'
    agg3 = validate_calibration_runs([ok, ok])
    assert agg3['status'] == 'INCONCLUSIVE'


def test_cross_check_formula():
    r = cross_check_pass(60.0, 60.1, 60.0)
    assert r['limit_s'] == pytest.approx(0.300)
    assert r['pass'] is True
    r2 = cross_check_pass(60.0, 60.4, 60.0)
    assert r2['pass'] is False


def test_default_deny_live_capture():
    with pytest.raises(Exception):
        assert_no_live_execution(execute_live_capture=False, authorization_token=None)
    with pytest.raises(Exception):
        assert_no_live_execution(execute_live_capture=True, authorization_token='nope')


def test_manifest_and_jsonl_written(tmp_path):
    recs = [{'a':1},{'a':2}]
    p = tmp_path / 'evidence.jsonl'
    n = write_jsonl(recs, p)
    assert n == 2
    lines = p.read_text(encoding='utf-8').strip().splitlines()
    assert len(lines) == 2
    mpath = tmp_path / 'MANIFEST.sha256'
    h = write_manifest(mpath, [p])
    assert len(h) == 64
    content = mpath.read_text(encoding='utf-8')
    assert 'evidence.jsonl' in content


def test_evaluator_compat_integration_zero_reset_events():
    # all good samples should not reset counter
    samples = []
    for i in range(6):
        mono = fixed_clock([float(i), float(i)+0.01])
        perf = fixed_clock([float(i), float(i)])
        rec = collect_sample(sequence_index=i, scheduled_t_s=float(i), collector_map=ok_collectors(cpu=90.0), monotonic_now=mono, perf_now=perf, utc_now=lambda:'2026-12-10T00:00:00Z')
        samples.append(sample_to_drift_input(rec))
    out = sustained_above_threshold(samples, threshold=80.0, required_consecutive=5, max_tick_delta_s=0.1)
    assert out['sustained_breach'] is True


def test_quiet_window_classification_invalidation_and_reset():
    from run002_monitoring import classify_quiet_window, make_process_snapshot
    good = []
    for i in range(5):
        good.append({'scheduled_t_s':float(i),'actual_t_s':float(i),'abs_tick_delta_s':0.0,'overhead_s':0.01,'missing':False,'evaluator_reset_event':False,'collector_errors':[],'normalized_cpu_pct':10.0})
    r = classify_quiet_window(good, max_tick_delta_s=0.1, calibration_pass=True)
    assert r['status'] == 'PASS_EVALUATOR_ELIGIBLE'
    assert r['evaluator_eligible'] is True
    bad = list(good)
    bad[2] = dict(bad[2]); bad[2]['missing']=True; bad[2]['evaluator_reset_event']=True
    r2 = classify_quiet_window(bad, max_tick_delta_s=0.1, calibration_pass=True)
    assert r2['status'] == 'INCONCLUSIVE_FOR_SUSTAINED_EVALUATION'
    gap = list(good)
    gap[1] = dict(gap[1]); gap[1]['abs_tick_delta_s']=6.0; gap[1]['evaluator_reset_event']=True
    r3 = classify_quiet_window(gap, max_tick_delta_s=0.1, calibration_pass=True)
    assert r3['status'] == 'INVALIDATED'
    r4 = classify_quiet_window(good, max_tick_delta_s=0.1, calibration_pass=False)
    assert r4['status'] == 'INCONCLUSIVE_FOR_SUSTAINED_EVALUATION'
    snap = make_process_snapshot(timestamp_utc='2026-12-10T00:00:00Z', monotonic_s=1.0, total_process_count=123, top_cpu=[], top_memory=[], collector_status='OK')
    assert snap['limitation'].startswith('30s process snapshots cannot prove')
