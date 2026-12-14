"""scripts/default-backend-regression.py: mask-box recording, dump wiring and the box-for-box diff (no models, no GPU)."""
import json
from pathlib import Path
import runpy

import numpy as np
import pytest

from vision_shield.redaction import FrameRedactor

SCRIPT = Path(__file__).resolve().parents[2] / 'scripts/default-backend-regression.py'


@pytest.fixture
def script():
    return runpy.run_path(str(SCRIPT))


class Target:
    def __init__(self, box=(20, 30, 44, 60)):
        self.box = box

    def detect(self, pixels):
        return [self.box]


def rows(*frames, size=(180, 100)):
    return [dict(frame=index, size=list(size), boxes=[list(box) for box in boxes]) for index, boxes in enumerate(frames)]


def test_identical_and_subpixel_frames_are_told_apart(script):
    first = rows([(20.0, 30.0, 44.0, 60.0)], [(1.0, 2.0, 9.0, 8.0), (20.0, 30.0, 44.0, 60.0)])
    assert script['compare_frames'](first, rows(first[0]['boxes'], reversed(first[1]['boxes'])))['verdict'] == 'identical'
    # Same masked pixels, different floats: reported, but not as a mask difference.
    moved = rows([(20.2, 30.4, 43.7, 59.9)], first[1]['boxes'])
    report = script['compare_frames'](first, moved)
    assert (report['verdict'], report['identical_frames'], report['subpixel_frames']) == ('subpixel', 1, 1)
    assert report['different_frames'] == 0 and report['changed_pixels'] == 0


def test_added_moved_and_missing_boxes_are_counted_per_box(script):
    first = rows([(20, 30, 44, 60)], [(20, 30, 44, 60)], [])
    second = rows([(22, 30, 46, 60)], [(20, 30, 44, 60), (100, 10, 110, 20)], [(5, 5, 10, 10)])
    report = script['compare_frames'](first, second)
    assert (report['verdict'], report['different_frames'], report['identical_frames']) == ('different', 3, 0)
    assert (report['boxes'], report['only_first'], report['only_second']) == ([2, 4], 0, 2)
    assert report['max_matched_delta'] == 2
    # Frame 0 shifts a 24x30 box by 2 px (2 columns leave, 2 enter); frames 1 and 2 add 10x10 and 5x5.
    assert report['changed_pixels'] == 2 * 2 * 30 + 100 + 25
    assert [example['frame'] for example in report['examples']] == [0, 1, 2]


def test_frame_count_mismatch_is_a_difference(script):
    first = rows([(20, 30, 44, 60)], [(20, 30, 44, 60)])
    report = script['compare_frames'](first, first[:1])
    assert (report['frames'], report['different_frames'], report['verdict']) == ([2, 1], 1, 'different')


def test_memory_baseline_reads_one_card_or_the_selected_one(script, monkeypatch):
    import subprocess

    calls = []

    def run(command, **options):
        calls.append(command[3:])
        rows = dict(single='812\n', all='10\n812\n30\n')[layout] if not command[3:] else '812\n'
        return subprocess.CompletedProcess(command, 0 if command[3:] in ([], ['-i', '1']) else 6, rows, '')

    monkeypatch.setattr(subprocess, 'run', run)
    monkeypatch.delenv('GPU_DEVICE_ID', raising=False)
    layout = 'single'
    assert script['device_used_mib']() == 812
    layout = 'all'
    assert script['device_used_mib']() is None  # several cards and no selection: not attributable
    monkeypatch.setenv('GPU_DEVICE_ID', '1')
    assert script['device_used_mib']() == 812 and calls[-1] == ['-i', '1']
    monkeypatch.setattr(subprocess, 'run', lambda *a, **k: (_ for _ in ()).throw(FileNotFoundError()))
    assert script['device_used_mib']() is None


def test_recording_keeps_pixels_and_restores_the_mask_function(script):
    from vision_shield import redaction

    original = redaction.redact
    pixels = np.full((100, 180, 3), 180, np.uint8)
    expected = FrameRedactor(Target()).apply(pixels, 0)
    recorded = []
    with script['recording'](recorded, cuda=False):
        redactor = FrameRedactor(Target())
        outputs = [redactor.apply(pixels, index / 25) for index in range(2)]
    assert redaction.redact is original
    assert np.array_equal(outputs[0], expected)
    assert recorded == [dict(frame=index, size=[180, 100], boxes=[[20.0, 30.0, 44.0, 60.0]]) for index in range(2)]


def test_dump_forces_the_default_backend_and_diff_exits_by_verdict(script, tmp_path, monkeypatch, capsys):
    from vision_shield import detection
    from vision_shield.detection import preflight
    from vision_shield.media import video

    seen = {}

    def load(config):
        seen.update(backend=config['detection_backend'], device=config['inference_device'], debug=config['debug'])
        return Target(seen['box'])

    def process(source, target, detector, config, stop, emit):
        seen.update(interval=config['detection_interval'], tracking=config['tracking'])
        redactor = FrameRedactor(detector)
        for index in range(3):
            redactor.apply(np.full((100, 180, 3), 180, np.uint8), index / 25)
            emit({'stats': dict(processed_frames=index + 1, dropped_frames=0, elapsed_seconds=(index + 1) / 10)})
        Path(target).write_bytes(b'video')

    # The container environment may select another backend; the tool must not inherit it.
    monkeypatch.setenv('DETECTION_BACKEND', 'lite')
    monkeypatch.setenv('INFERENCE_DEVICE', 'cuda')
    monkeypatch.setenv('DEBUG', 'true')
    monkeypatch.setattr(detection, 'load_detector', load)
    monkeypatch.setattr(preflight, 'verify_models', lambda config: [])
    monkeypatch.setattr(preflight, 'run_inference', lambda config, detector: {})
    monkeypatch.setattr(video, 'process_video', process)
    clip = tmp_path / 'clip.mp4'
    clip.write_bytes(b'source')
    for label, box in (('a', (20, 30, 44, 60)), ('b', (20, 30, 44, 60)), ('c', (60, 30, 84, 60))):
        seen['box'] = box
        monkeypatch.setattr('sys.argv', ['x', 'dump', str(clip), '--output', str(tmp_path / label), '--label', label,
                                         '--device', 'cpu', '--detection-interval', '3'])
        script['main']()
    assert seen == dict(box=(60, 30, 84, 60), backend='quality', device='cpu', debug=False, interval=3, tracking='flow')
    summary = json.loads((tmp_path / 'a/summary.json').read_text('utf-8'))
    assert summary['videos'][0]['frames'] == summary['videos'][0]['processed_frames'] == 3
    assert summary['videos'][0]['fps'] == pytest.approx(10)
    assert set(summary['startup']) == {'verify_seconds', 'model_load_seconds', 'warmup_seconds', 'total_seconds'}
    assert not (tmp_path / 'a/clip.mp4').exists() and len(summary['package_sha256']) == 64
    with pytest.raises(FileExistsError):  # a rerun never overwrites earlier evidence
        script['main']()
    capsys.readouterr()
    for other, code, verdict in (('b', 0, 'identical'), ('c', 1, 'different'), ('missing', 1, 'missing')):
        monkeypatch.setattr('sys.argv', ['x', 'diff', str(tmp_path / 'a'), str(tmp_path / other)])
        with pytest.raises(SystemExit) as exit_info:
            script['main']()
        assert exit_info.value.code == code
        assert json.loads(capsys.readouterr().out)['verdict'] == verdict
