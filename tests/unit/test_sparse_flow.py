import cv2
import numpy as np
import pytest
from unittest.mock import AsyncMock
import httpx

from vision_shield.redaction import FrameRedactor
from tests.unit.test_detection_cadence import MovingTarget
from vision_shield.config import Settings
from vision_shield.main import create_app
from vision_shield.detection import Detection


def texture():
    return cv2.GaussianBlur(np.random.default_rng(91).integers(20, 220, (160, 220), np.uint8), (3, 3), 0)


def test_sparse_flow_follows_translation_and_scale_with_stationary_background():
    previous = np.full((160, 220), 180, np.uint8)
    previous[50:100, 60:120] = texture()[50:100, 60:120]
    matrix = cv2.getRotationMatrix2D((90, 75), 0, 1.12)
    matrix[:, 2] += (8, 4)
    current = cv2.warpAffine(previous, matrix, (220, 160), borderValue=180)
    redactor = FrameRedactor(MovingTarget(), detection_interval=3, tracking='flow', debug=True)
    redactor.gray = previous
    box = redactor._flow(current, (60, 50, 120, 100))
    expected = [64.4, 51, 131.6, 107]
    np.testing.assert_allclose(box, expected, atol=1.2, rtol=0)


@pytest.mark.parametrize('current', ['blank', 'unrelated'])
def test_flow_rejects_occlusion_or_inconsistent_points(current):
    redactor = FrameRedactor(MovingTarget(), detection_interval=3, tracking='flow', debug=True)
    redactor.gray = texture()
    gray = np.full((160, 220), 180, np.uint8) if current == 'blank' else np.random.default_rng(92).integers(0, 255, (160, 220), np.uint8)
    assert redactor._flow(gray, (60, 50, 120, 100)) is None


def test_failed_flow_forces_full_detection_on_the_skipped_frame():
    detector = MovingTarget()
    redactor = FrameRedactor(detector, detection_interval=3, tracking='flow', debug=True)
    pixels = np.full((100, 180, 3), 180, np.uint8)
    redactor.apply(pixels, 0)
    detector.box = (70, 30, 94, 60)
    output = redactor.apply(pixels, 0.04)
    assert (output[30:60, 70:94] == 64).all()
    assert redactor.detection_stats['full_frames'] == 2
    assert redactor.detection_stats['full_rechecks'] == 1
    assert redactor.detection_stats['flow_failures'] == 1


def test_local_flow_failure_recheck_keeps_the_target_masked_without_a_full_detection():
    detector = MovingTarget()
    redactor = FrameRedactor(detector, detection_interval=3, tracking='flow', debug=True, flow_failure_recheck='local')
    pixels = np.full((100, 180, 3), 180, np.uint8)
    redactor.apply(pixels, 0)
    output = redactor.apply(pixels, 0.04)
    # flow fails on the flat picture; the old box is re-checked locally or held (at most 0.2 s), never dropped
    assert (output[30:60, 20:44] == 64).all()
    assert redactor.detection_stats['full_frames'] == 1
    assert redactor.detection_stats['full_rechecks'] == 0
    assert redactor.detection_stats['flow_failures'] == 1 and redactor.detection_stats['flow_local_rechecks'] == 1


def test_unknown_flow_failure_recheck_is_rejected():
    with pytest.raises(ValueError):
        FrameRedactor(MovingTarget(), detection_interval=3, tracking='flow', flow_failure_recheck='none')


def test_scene_reset_forces_detection_instead_of_publishing_an_unmasked_skip():
    redactor = FrameRedactor(MovingTarget(), detection_interval=3, tracking='flow', debug=True)
    redactor.apply(np.full((100, 180, 3), 80, np.uint8), 0)
    output = redactor.apply(np.full((100, 180, 3), 180, np.uint8), 0.04)
    assert (output[30:60, 20:44] == 64).all()
    assert redactor.detection_stats['full_frames'] == 2 and redactor.detection_stats['full_rechecks'] == 1


@pytest.mark.parametrize('age,template_valid', [(.08, False), (.28, True), (.28, False)])
def test_stale_plate_flow_rechecks_when_original_template_rejects_background(monkeypatch, age, template_valid):
    class Plates:
        visible = True

        def detect_regions(self, pixels):
            return [Detection('plate', (60, 50, 120, 80), .9)] if self.visible else []

        def detect_faces(self, pixels):
            return []

    detector = Plates()
    redactor = FrameRedactor(detector, detection_interval=3, tracking='flow', debug=True)
    monkeypatch.setattr(redactor, '_flow', lambda gray, box, reference=None: box)
    monkeypatch.setattr(redactor, '_follow', lambda gray, box, reference=None: box if template_valid else None)
    monkeypatch.setattr(redactor, '_recheck', lambda *a: None)
    pixels = np.full((160, 220, 3), 180, np.uint8)
    redactor.apply(pixels, 0)
    detector.visible = False
    redactor.apply(pixels, age / 2)
    actual = redactor.apply(pixels, age)
    expired = age > .2 and not template_valid
    assert redactor.detection_stats['full_rechecks'] == int(expired)
    assert bool((actual[50:80, 60:120] == 64).all()) is not expired


def test_good_flow_skips_inference_but_does_not_renew_detection_lifetime():
    detector = MovingTarget()
    detector.box = (60, 50, 120, 100)
    redactor = FrameRedactor(detector, detection_interval=3, tracking='flow', debug=True)
    pixels = np.repeat(texture()[:, :, None], 3, axis=2)
    redactor.apply(pixels, 0)
    output = redactor.apply(pixels, 0.04)
    assert (output[51:99, 61:119] == 64).all()
    assert len(detector.calls) == 1
    assert redactor.history[0].seen == 0
    assert redactor.detection_stats['flow_updates'] == 1
    assert redactor.detection_stats['skipped_frames'] == 1


@pytest.mark.parametrize('matched', [False, True])
def test_lookahead_local_plate_renewal_keeps_the_existing_smoothing_margin(monkeypatch, matched):
    class Plates:
        visible = True

        def detect_regions(self, pixels):
            return [Detection('plate', (60, 50, 100, 70), .9)] if self.visible else []

    detector = Plates()
    redactor = FrameRedactor(detector, detection_interval=3, tracking='flow')
    redactor._plate_template_fallback = True
    monkeypatch.setattr(redactor, '_flow', lambda gray, box, reference=None: box)
    monkeypatch.setattr(redactor, '_follow', lambda gray, box, reference=None: box)
    pixels = np.full((160, 220, 3), 180, np.uint8)
    redactor.apply(pixels, 0)
    detector.visible = False
    for index in range(1, 6):
        redactor.apply(pixels, index * .04)
    monkeypatch.setattr(redactor, '_follow', lambda gray, box, reference=None: box if matched else None)
    monkeypatch.setattr(redactor, '_recheck', lambda *args: (66, 50, 104, 70))
    output = redactor.apply(pixels, .24)
    assert (output[50:70, 62:104] == 64).all()


@pytest.mark.parametrize('unconfirmed', [False, True])
def test_unconfirmed_plate_keeps_original_failed_flow_detection(monkeypatch, unconfirmed):
    class Plates:
        has_unconfirmed_plates = unconfirmed

        def detect_regions(self, pixels):
            return [Detection('plate', (60, 50, 100, 70), .9)]

    redactor = FrameRedactor(Plates(), detection_interval=3, tracking='flow', debug=True)
    redactor._plate_template_fallback = True
    monkeypatch.setattr(redactor, '_flow', lambda *args: None)
    monkeypatch.setattr(redactor, '_follow', lambda gray, box, reference=None: box)
    pixels = np.full((160, 220, 3), 180, np.uint8)
    redactor.apply(pixels, 0)
    redactor.apply(pixels, .04)
    assert redactor.detection_stats['full_rechecks'] == int(unconfirmed)
    assert redactor.detection_stats['template_fallbacks'] == int(not unconfirmed)


@pytest.mark.parametrize('case', ['associated', 'new', 'nearby', 'uncovered', 'stale_track',
                                  'stale_snapshot', 'unknown_snapshot', 'template_rejected'])
@pytest.mark.parametrize('reverse', [False, True])
def test_pending_plate_recovery_requires_another_fresh_raw_flow_track(monkeypatch, case, reverse):
    first = (60, 50, 100, 70)
    other = (180, 50, 210, 70) if case == 'nearby' else (420, 50, 460, 70)
    candidate = (520, 50, 560, 70) if case == 'new' else other

    class Plates:
        pending = ()
        visible = [Detection('plate', first, .9), Detection('plate', other, .9)]

        def detect_regions(self, pixels, *, kind=None):
            if kind is not None:
                return []
            self.unconfirmed_plate_boxes = self.pending
            self.has_unconfirmed_plates = bool(self.pending)
            return self.visible

    detector = Plates()
    redactor = FrameRedactor(detector, detection_interval=3, tracking='flow', debug=True)
    redactor._plate_template_fallback = True
    failed = False

    def flow(gray, box, reference=None):
        if failed and box == first:
            return None
        return (430, 50, 470, 70) if failed and box == other and case == 'uncovered' else box

    monkeypatch.setattr(redactor, '_flow', flow)
    monkeypatch.setattr(redactor, '_follow', lambda gray, box, reference=None:
                        None if failed and box == first and case == 'template_rejected' else box)
    pixels = np.full((160, 640, 3), 180, np.uint8)
    step = .06 if case == 'stale_track' else .04
    for index in range(3):
        redactor.apply(pixels, step * index)
    # The second track survives even when the next full pass cannot confirm it again.
    detector.visible, detector.pending = [Detection('plate', first, .9)], (candidate,)
    redactor.apply(pixels, step * 3)
    assert len(redactor.history) == 2 and detector.unconfirmed_plate_boxes == (candidate,)
    if reverse:
        redactor.history.reverse()
    if case in ('stale_snapshot', 'unknown_snapshot'):
        redactor._last_joint_detection = -.3 if case == 'stale_snapshot' else None
    failed = True
    detector.visible = [Detection('plate', first, .9), Detection('plate', other, .9)]
    if case == 'new':
        detector.visible.append(Detection('plate', candidate, .9))
    detector.pending = ()
    output = redactor.apply(pixels, step * 4)
    blocked = case not in ('associated', 'template_rejected')
    rechecked = blocked or case == 'template_rejected'
    assert redactor.detection_stats['full_rechecks'] == int(rechecked)
    assert redactor.detection_stats['full_frames'] == 2 + int(rechecked)
    assert redactor.detection_stats['template_fallbacks'] == int(case == 'associated')
    assert redactor.detection_stats['template_eligible'] == 1
    assert redactor.detection_stats['template_blocked'] == int(blocked)
    assert redactor.detection_stats['template_attempts'] == int(not blocked)
    assert redactor.detection_stats['template_rejections'] == int(case == 'template_rejected')
    assert (output[50:70, 60:100] == 64).all()
    x, y, a, b = candidate
    assert (output[y:b, x:a] == 64).all()


def test_real_bidirectional_template_and_periodic_detection_remain_unchanged(monkeypatch):
    class Plates:
        has_unconfirmed_plates = False
        unconfirmed_plate_boxes = ()
        box = (60, 50, 100, 70)

        def detect_regions(self, pixels):
            return [Detection('plate', self.box, .9)]

    detector = Plates()
    redactor = FrameRedactor(detector, detection_interval=3, tracking='flow', debug=True)
    redactor._plate_template_fallback = True
    monkeypatch.setattr(redactor, '_flow', lambda *args: None)
    pixels = np.full((160, 640, 3), 180, np.uint8)
    patch = np.random.default_rng(71).integers(20, 220, (20, 40, 1), np.uint8)
    pixels[50:70, 60:100] = patch
    redactor.apply(pixels, 0)
    current = np.full_like(pixels, 180)
    current[53:73, 66:106] = patch
    output = redactor.apply(current, .04)
    np.testing.assert_allclose(redactor.history[0].box, (66, 53, 106, 73), atol=0, rtol=0)
    assert (output[53:73, 66:106] == 64).all()
    assert redactor.detection_stats['template_fallbacks'] == 1
    assert redactor.detection_stats['full_rechecks'] == 0
    detector.box = (66, 53, 106, 73)
    redactor.apply(current, .08)
    redactor.apply(current, .12)
    assert redactor.detection_stats['full_frames'] == 2
    assert redactor.detection_stats['template_fallbacks'] == 2


def test_pending_plate_recovery_keeps_full_detection_failure_visible(monkeypatch):
    class Plates:
        has_unconfirmed_plates = True
        unconfirmed_plate_boxes = ((420, 50, 460, 70),)
        failed = False

        def detect_regions(self, pixels):
            if self.failed:
                raise RuntimeError('plate model unavailable')
            return [Detection('plate', (60, 50, 100, 70), .9)]

    detector = Plates()
    redactor = FrameRedactor(detector, detection_interval=3, tracking='flow', debug=True)
    redactor._plate_template_fallback = True
    monkeypatch.setattr(redactor, '_flow', lambda *args: None)
    monkeypatch.setattr(redactor, '_follow', lambda *args: None)
    redactor.apply(np.full((160, 640, 3), 180, np.uint8), 0)
    detector.failed = True
    with pytest.raises(RuntimeError, match='plate model unavailable'):
        redactor.apply(np.full((160, 640, 3), 180, np.uint8), .04)


def test_forward_backward_inconsistency_cannot_be_accepted_as_motion(monkeypatch):
    redactor = FrameRedactor(MovingTarget(), detection_interval=3, tracking='flow', debug=True)
    redactor.gray = texture()
    calls = 0

    def bad_reverse(previous, current, points, following, **kwargs):
        nonlocal calls
        calls += 1
        return points + (0 if calls == 1 else 10), np.ones((len(points), 1), np.uint8), None

    monkeypatch.setattr(cv2, 'calcOpticalFlowPyrLK', bad_reverse)
    assert redactor._flow(redactor.gray, (60, 50, 120, 100)) is None


@pytest.mark.parametrize('first,current', [(None, (60, 50, 120, 100)),
                                          ((60, 0, 120, 28), (50, 0, 125, 60))])
def test_face_recheck_covers_new_or_partially_entering_target(monkeypatch, first, current):
    class Proposals:
        box = first

        def detect_regions(self, pixels, **kwargs):
            return [Detection('face', self.box, .8)] if self.box else []

        detect_faces = detect_regions

    detector = Proposals()
    redactor = FrameRedactor(detector, detection_interval=3, tracking='flow', debug=True)
    monkeypatch.setattr(redactor, '_flow', lambda gray, box, reference=None: box)
    pixels = np.full((160, 220, 3), 180, np.uint8)
    redactor.apply(pixels, 0)
    detector.box = current
    actual = redactor.apply(pixels, .04)
    x,y,a,b = current
    assert (actual[y:b, x:a] == 64).all()
    assert redactor.detection_stats['face_rechecks'] == 1


def test_full_frame_face_detection_renews_lifetime_on_each_frame(monkeypatch):
    class Proposals:
        def detect_regions(self, pixels, **kwargs):
            return [Detection('face', (60, 50, 120, 100), .8)]

        detect_faces = detect_regions

    redactor = FrameRedactor(Proposals(), detection_interval=3, tracking='flow', debug=True)
    monkeypatch.setattr(redactor, '_flow', lambda gray, box, reference=None: box)
    pixels = np.full((160, 220, 3), 180, np.uint8)
    redactor.apply(pixels, 0)
    redactor.apply(pixels, .04)
    assert redactor.history[0].seen == .04
    redactor.apply(pixels, .08)
    assert redactor.history[0].seen == .08
    assert redactor.detection_stats['face_rechecks'] == 2


def test_unconfirmed_proposal_never_creates_a_mask():
    class Proposals:
        def detect_regions(self, pixels, **kwargs):
            return []

        def plate_proposals(self, pixels):
            return [Detection('plate', (60, 50, 120, 100), .4)]

    redactor = FrameRedactor(Proposals(), detection_interval=3, tracking='flow', debug=True)
    pixels = np.full((160, 220, 3), 180, np.uint8)
    redactor.apply(pixels, 0)
    np.testing.assert_array_equal(redactor.apply(pixels, .04), pixels)
    assert redactor.detection_stats['proposal_rechecks'] == 1


def test_proposal_inference_is_included_in_the_existing_inference_time(monkeypatch):
    from vision_shield import redaction

    clock = [0.0]
    monkeypatch.setattr(redaction.time, 'monotonic', lambda: clock[0])

    class Proposals:
        def detect_regions(self, pixels):
            return []

        def plate_proposals(self, pixels):
            clock[0] += .01
            return []

    redactor = FrameRedactor(Proposals(), detection_interval=3, tracking='flow', debug=True)
    pixels = np.full((160, 220, 3), 180, np.uint8)
    redactor.apply(pixels, 0)
    redactor.apply(pixels, .04)
    assert redactor.inference_seconds == pytest.approx(.01)


@pytest.mark.parametrize('uncovered_plate', [False, True])
def test_face_proposal_rechecks_only_faces_unless_a_plate_also_needs_confirmation(monkeypatch, uncovered_plate):
    class Proposals:
        global_calls = face_calls = 0
        face = False

        def detect_regions(self, pixels):
            self.global_calls += 1
            return self.proposals(pixels)

        def detect_faces(self, pixels):
            self.face_calls += 1
            return [c for c in self.proposals(pixels) if c.kind == 'face']

        def proposals(self, pixels):
            return ([Detection('face', (60, 50, 120, 100), .8)] if self.face else []) + (
                [Detection('plate', (140, 50, 200, 75), .8)] if self.face and uncovered_plate else [])

        def plate_proposals(self, pixels):
            return [c for c in self.proposals(pixels) if c.kind == 'plate']

    detector = Proposals()
    redactor = FrameRedactor(detector, detection_interval=3, tracking='flow', debug=True)
    pixels = np.full((160, 220, 3), 180, np.uint8)
    redactor.apply(pixels, 0)
    detector.face = True
    output = redactor.apply(pixels, .04)
    assert (output[50:100, 60:120] == 64).all()
    assert detector.global_calls == (2 if uncovered_plate else 1)
    assert detector.face_calls == (0 if uncovered_plate else 1)
    assert redactor.detection_stats['face_rechecks'] == (0 if uncovered_plate else 1)
    assert redactor.detection_stats['full_frames'] == (2 if uncovered_plate else 1)
    assert redactor.detection_stats['full_rechecks'] == int(uncovered_plate)
    if uncovered_plate:
        assert (output[50:75, 140:200] == 64).all()


def test_auxiliary_only_face_extent_is_checked_on_every_non_joint_frame(monkeypatch):
    class PartialPrimary:
        def detect_regions(self, pixels):
            return [Detection('face', (60, 70, 100, 105), .8)]

        proposals = detect_regions

        def plate_proposals(self, pixels):
            return []

        def detect_faces(self, pixels):
            return [Detection('face', (60, 50, 100, 105), .8)]

    redactor = FrameRedactor(PartialPrimary(), detection_interval=3, tracking='flow', debug=True)
    monkeypatch.setattr(redactor, '_flow', lambda gray, box, reference=None: box)
    pixels = np.full((160, 220, 3), 180, np.uint8)
    redactor.apply(pixels, 0)
    assert (redactor.apply(pixels, .04)[50:105, 60:100] == 64).all()
    assert redactor.detection_stats['face_rechecks'] == 1


@pytest.mark.parametrize('tracking,interval', [('bad', 3), ('flow', 1)])
def test_flow_option_rejects_invalid_combinations(tracking, interval):
    with pytest.raises(ValueError, match='tracking'):
        FrameRedactor(MovingTarget(), detection_interval=interval, tracking=tracking)


@pytest.mark.parametrize('kind,interval,tracking,status', [('video', '3', 'flow', 202),
    ('video', '3', 'template', 202), ('video', '1', 'flow', 422), ('video', None, 'flow', 422),
    ('image', '3', 'flow', 422), ('video', '3', 'invalid', 422)])
async def test_flow_request_is_explicit_and_restricted_to_third_frame_video(tmp_path, monkeypatch, kind, interval, tracking, status):
    from vision_shield.api import routes

    app = create_app(Settings(_env_file=None, media_root=tmp_path))
    monkeypatch.setattr(routes, 'require_worker', AsyncMock())
    record = dict(id='00000000-0000-0000-0000-000000000001', kind=kind, state='queued', desired_state='run',
                  ready=False, created_at='2026-10-22T00:00:00Z', updated_at='2026-10-22T00:00:00Z', error=None,
                  stats=dict(processed_frames=0, dropped_frames=0, elapsed_seconds=0))
    async with app.router.lifespan_context(app), httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url='http://test'
    ) as client:
        app.state.store.create = AsyncMock(return_value=record)
        headers = {'X-Tracking-Mode': tracking}
        if interval is not None:
            headers['X-Detection-Interval'] = interval
        response = await client.post('/v1/file-tasks/uploads', headers=headers,
                                     data={'kind': kind}, files={'file': ('input.mp4', b'video', 'video/mp4')})
        assert response.status_code == status
        if status == 202:
            assert app.state.store.create.call_args.kwargs['tracking'] == tracking
        else:
            app.state.store.create.assert_not_called()


async def test_store_rejects_flow_outside_video_or_stream_interval_three():
    from vision_shield.jobs.store import TaskStore

    store = TaskStore(AsyncMock())
    store._change = AsyncMock(side_effect=lambda task_id, operation, record, limit: record)
    assert 'tracking' not in await store.create('video', 'upload', 'local')
    assert (await store.create('video', 'upload', 'local', detection_interval=3, tracking='flow'))['tracking'] == 'flow'
    assert (await store.create('stream', 'rtsp', 'rtsp://camera', detection_interval=3, tracking='flow'))['tracking'] == 'flow'
    for kind, interval in [('video', 1), ('image', 3), ('stream', 1)]:
        with pytest.raises(ValueError):
            await store.create(kind, 'upload', 'local', detection_interval=interval, tracking='flow')


def test_partial_character_shapes_still_require_local_confirmation_when_recovery_gate_is_false():
    from types import SimpleNamespace
    from vision_shield.detection.plate_readability import needs_plate_work

    gray = np.full((160, 220), 180, np.uint8)
    plate = np.full((16, 42), 60, np.uint8)
    cv2.putText(plate, 'A12', (3, 12), cv2.FONT_HERSHEY_SIMPLEX, .4, 230, 1, cv2.LINE_AA)
    gray[50:66, 60:102] = cv2.GaussianBlur(plate, (0, 0), .8)
    box = (60, 50, 102, 66)
    assert not needs_plate_work(gray, box)
    calls = []
    detector = SimpleNamespace(plate_needs_work=needs_plate_work,
        detect_regions=lambda *args, **kwargs: calls.append(kwargs) or [])
    redactor = FrameRedactor(detector, detection_interval=3, tracking='flow')
    redactor._plate_template_fallback = True
    redactor._recheck(np.repeat(gray[:, :, None], 3, axis=2), box, 'plate', gray)
    assert len(calls) == 1, 'A recovery gate is not proof that all character information is absent'
