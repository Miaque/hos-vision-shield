import copy
import json
from pathlib import Path
import runpy

import pytest


def evaluate(rows):
    module = runpy.run_path(str(Path(__file__).resolve().parents[2] / 'scripts/evaluate-stream-metrics.py'))
    return module['summarize'](rows)


def observation(count=200, end=10, attempt='one', start=100):
    outputs = [dict(sequence=i + 1, source_pts=str(i / 20), received_monotonic=start + i / 20,
                    encoded_monotonic=start + i / 20 + .01, latency_seconds=.01) for i in range(count)]
    return dict(task=dict(id='task', state='running', stats=dict(processed_frames=count, dropped_frames=0,
        stream=dict(attempt_id=attempt, started_monotonic=start, sampled_monotonic=start + end,
                    input_frames=count, encoded_frames=count, encoded_packets=count, unmatched_packets=0,
                    missing_receive_frames=0, pending_encoder_frames=0, queue_frames=0,
                    audio_queue_bytes=0, failed_frames=0, protected_frames=0, recent_outputs=outputs))))


def test_polling_overlap_does_not_inflate_output_and_empty_windows_remain():
    row = observation(end=20)
    result = evaluate([row, copy.deepcopy(row)])['attempts'][0]
    assert result['sample_count'] == 200 and result['evidence_errors'] == []
    assert result['fps_per_second'] == [20] * 10 + [0] * 10
    assert [w['fps'] for w in result['ten_second_windows']] == [20, 0]
    assert not result['all_complete_10s_windows_at_least_20_fps']
    assert result['latency_seconds']['p99'] == .01


def test_missing_samples_and_reconnects_are_not_a_continuous_run():
    row = observation()
    del row['task']['stats']['stream']['recent_outputs'][1]
    result = evaluate([row, observation(attempt='two', start=130)])
    assert len(result['attempts']) == 2
    assert 'missing_output_sequences' in result['attempts'][0]['evidence_errors']
    assert result['attempts'][0]['latency_thresholds_met'] is None
    assert all(a['observed_duration_seconds'] == 10 for a in result['attempts'])


def test_unknown_receive_time_cannot_pass_latency_gate():
    row = observation()
    stream = row['task']['stats']['stream']
    stream['recent_outputs'][0].update(received_monotonic=None, latency_seconds=None)
    stream['missing_receive_frames'] = 1
    result = evaluate([row])['attempts'][0]
    assert 'missing_receive_time' in result['evidence_errors']
    assert result['latency_thresholds_met'] is None


def test_no_rounding_up_a_below_20_fps_window():
    result = evaluate([observation(count=199)])['attempts'][0]
    assert result['ten_second_windows'][0]['fps'] == 19.9
    assert result['all_complete_10s_windows_at_least_20_fps'] is False


@pytest.mark.parametrize('count,expected', [(149, False), (150, True)])
def test_g3_15_fps_gate_keeps_exact_boundary_startup_and_evidence_gaps(count, expected):
    row = observation(count=count)
    for i, sample in enumerate(row['task']['stats']['stream']['recent_outputs']):
        sample.update(source_pts=str(i / 15), received_monotonic=100 + i / 15,
                      encoded_monotonic=100 + i / 15 + .01)
    result = evaluate([row])['attempts'][0]
    assert result['ten_second_windows'][0]['fps'] == count / 10
    assert result['all_complete_10s_windows_at_least_15_fps'] is expected
    row['task']['stats']['stream']['sampled_monotonic'] = 120
    for sample in row['task']['stats']['stream']['recent_outputs']:
        sample['received_monotonic'] += 10
        sample['encoded_monotonic'] += 10
    result = evaluate([row])['attempts'][0]
    assert [w['fps'] for w in result['ten_second_windows']] == [0, count / 10]
    assert result['all_complete_10s_windows_at_least_15_fps'] is False
    del row['task']['stats']['stream']['recent_outputs'][1]
    assert evaluate([row])['attempts'][0]['all_complete_10s_windows_at_least_15_fps'] is None
    row = observation(count=0, end=9)
    assert evaluate([row])['attempts'][0]['all_complete_10s_windows_at_least_15_fps'] is None


@pytest.mark.parametrize('count,expected', [(249, False), (250, True)])
def test_rfm_25_fps_gate_keeps_exact_boundary_and_empty_startup(count, expected):
    row = observation(count=count)
    for i, sample in enumerate(row['task']['stats']['stream']['recent_outputs']):
        sample.update(source_pts=str(i / 25), received_monotonic=100 + i / 25,
                      encoded_monotonic=100 + i / 25 + .01)
    result = evaluate([row])['attempts'][0]
    assert result['all_complete_10s_windows_at_least_25_fps'] is expected
    row['task']['stats']['stream']['sampled_monotonic'] = 120
    result = evaluate([row])['attempts'][0]
    assert result['all_complete_10s_windows_at_least_25_fps'] is False


@pytest.mark.parametrize('change', ['conflict', 'source_clock', 'negative_latency'])
def test_invalid_sample_evidence_is_rejected(change):
    row = observation()
    modified = copy.deepcopy(row)
    samples = modified['task']['stats']['stream']['recent_outputs']
    if change == 'conflict':
        samples[0]['encoded_monotonic'] += .001
    elif change == 'source_clock':
        samples[1]['source_pts'] = samples[0]['source_pts']
    else:
        samples[0]['latency_seconds'] = -1
    rows = [row, modified] if change == 'conflict' else [modified]
    assert evaluate(rows)['attempts'][0]['evidence_errors']


@pytest.mark.parametrize("tail, passes", [(5., True), (5.0001, False)])
def test_latency_gate_checks_p99_independently_when_p95_is_at_limit(tail, passes):
    row = observation(count=100)
    for index, sample in enumerate(row['task']['stats']['stream']['recent_outputs']):
        delay = 2. if index < 97 else tail
        sample['latency_seconds'] = delay
        sample['encoded_monotonic'] = sample['received_monotonic'] + delay
    result = evaluate([row])['attempts'][0]
    assert result['evidence_errors'] == []
    assert result['latency_seconds']['p95'] == 2.
    assert result['latency_seconds']['p99'] == tail
    assert result['latency_thresholds_met'] is passes


def test_latency_above_threshold_is_not_rounded_down():
    row = observation(count=100)
    for sample in row['task']['stats']['stream']['recent_outputs']:
        sample['latency_seconds'] = 2.0001
        sample['encoded_monotonic'] = sample['received_monotonic'] + 2.0001
    result = evaluate([row])['attempts'][0]
    assert result['evidence_errors'] == []
    assert result['latency_seconds']['p95'] == 2.0001
    assert result['latency_thresholds_met'] is False


def test_packet_to_output_latency_is_split_without_treating_decode_wait_as_processing():
    row = observation(count=1)
    sample = row['task']['stats']['stream']['recent_outputs'][0]
    sample.update(decoded_monotonic=106.0, processing_monotonic=106.125,
                  encoded_monotonic=106.75, latency_seconds=6.75)
    result = evaluate([row])['attempts'][0]
    assert result['evidence_errors'] == []
    assert result['latency_phase_sample_count'] == 1
    assert {k:v['p95'] for k,v in result['latency_phase_seconds'].items()} == {
        'receive_to_decode': 6.0, 'decode_to_processing': .125, 'processing_to_output': .625}
    old = evaluate([observation(count=1)])['attempts'][0]
    assert old['latency_phase_sample_count'] == 0
    assert all(v['p95'] is None for v in old['latency_phase_seconds'].values())


@pytest.mark.parametrize('decoded,processing', [(99, 100), (101, 100), (100, 101), (float('nan'), 100), (100, None)])
def test_invalid_phase_order_or_incomplete_clocks_do_not_pass(decoded, processing):
    row = observation(count=1)
    row['task']['stats']['stream']['recent_outputs'][0].update(decoded_monotonic=decoded, processing_monotonic=processing)
    result = evaluate([row])['attempts'][0]
    assert 'invalid_phase_clock' in result['evidence_errors']
    assert result['latency_phase_sample_count'] == 0
    assert result['latency_thresholds_met'] is None


def test_repaired_timeline_retains_raw_anomalies_without_inflating_frames():
    row = observation()
    stream = row['task']['stats']['stream']
    for index, sample in enumerate(stream['recent_outputs']):
        sample['timeline_pts'] = sample['source_pts']
        sample['timestamp_repaired'] = index == 2
        if index >= 2:
            sample['source_pts'] = str((index - 1) / 20)
    stream['timestamp_repairs'] = 1
    result = evaluate([row])['attempts'][0]
    assert result['evidence_errors'] == []
    assert result['raw_nonincreasing_timestamps'] == 1
    assert result['counters']['timestamp_repairs'] == 1
    assert result['sample_count'] == 200
    assert result['all_complete_10s_windows_at_least_20_fps'] is True
    stream['timestamp_repairs'] = 0
    assert 'timestamp_repair_counter_mismatch' in evaluate([row])['attempts'][0]['evidence_errors']
    stream['timestamp_repairs'] = 1
    stream['recent_outputs'][2]['timestamp_repaired'] = False
    assert 'unreported_clock_offset_change' in evaluate([row])['attempts'][0]['evidence_errors']


def test_unreported_timeline_change_is_rejected():
    row = observation()
    for index, sample in enumerate(row['task']['stats']['stream']['recent_outputs']):
        sample['timeline_pts'] = str(index / 20 + (0.05 if index >= 2 else 0))
    assert 'unreported_clock_offset_change' in evaluate([row])['attempts'][0]['evidence_errors']
    row['task']['stats']['stream']['recent_outputs'][2]['timestamp_repaired'] = True
    assert 'invalid_timestamp_repair' in evaluate([row])['attempts'][0]['evidence_errors']


def test_cli_saves_report_and_missing_metrics_are_explicit(tmp_path, monkeypatch):
    row = observation()
    del row['task']['stats']['stream']
    source, target = tmp_path / 'observations.jsonl', tmp_path / 'report.json'
    source.write_text(json.dumps(row) + '\n', encoding='utf-8')
    script = Path(__file__).resolve().parents[2] / 'scripts/evaluate-stream-metrics.py'
    monkeypatch.setattr('sys.argv', [str(script), str(source), str(target)])
    runpy.run_path(str(script), run_name='__main__')
    report = json.loads(target.read_text('utf-8'))
    assert not report['attempts'] and report['evidence_errors'] == ['no_stream_metrics']
