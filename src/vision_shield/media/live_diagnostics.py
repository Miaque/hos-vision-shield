"""DEBUG-only, bounded host observations; never changes media or GPU synchronization."""
from collections import deque
from contextlib import contextmanager
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
from threading import Lock, get_ident
import time
import traceback

from vision_shield.detection.timing import snapshot


class LiveDiagnostics:
    def __init__(self, detector, config, attempt_id, *, runtime=None):
        self.detector, self.attempt_id = detector, attempt_id
        self.operations, self.slow_scopes = deque(maxlen=128), deque(maxlen=64)
        self.operation_count = self.slow_count = 0
        self.frame_sequence = 0
        self.lock = Lock()
        # Stage timers are process-wide; only the thread that runs detection may attribute their deltas.
        self.owner = get_ident()
        self.timing = getattr(detector, 'stage_times', None)
        self.previous_observer = getattr(self.timing, 'observer', None)
        self.previous_span_observer = getattr(self.timing, 'span_observer', None)
        self.previous_primary_observer = getattr(self.timing, 'primary_observer', None)
        self.e0 = None
        if config.get('stream_e0_diagnostics', True):
            from vision_shield.media.stream_e0 import StreamE0
            self.e0 = StreamE0()
        if runtime is None:
            runtime = getattr(detector, '_live_runtime', None)
            if runtime is None:
                try:
                    from vision_shield.detection.host_profile import runtime_metadata
                    from vision_shield.media.rtsp_observer import clock_identity
                    import av
                    runtime = runtime_metadata(detector, config)
                    runtime['av_version'] = av.__version__
                    runtime['av_library_versions'] = {name:list(version) for name,version in av.library_versions.items()}
                    with Path(av.container.output.__file__).open('rb') as handle:
                        runtime['binary_sha256'] = {'av.container.output': hashlib.file_digest(handle, 'sha256').hexdigest()}
                    runtime['clock_identity'] = clock_identity()
                    for name in ('media.cuda_frames', 'media.stream_pacing', 'detection.timing', 'media.live_diagnostics',
                                 'media.rtsp_observer', 'media.stream_e0', 'detection.plate_graph', 'jobs.tasks', 'config'):
                        path = Path(__file__).parents[1].joinpath(*name.split('.')).with_suffix('.py')
                        with path.open('rb') as handle:
                            runtime['source_sha256'][name] = hashlib.file_digest(handle, 'sha256').hexdigest()
                    detector._live_runtime = runtime
                except Exception as error:
                    # Diagnostic failure is explicit and must not terminate an otherwise safe publisher.
                    runtime = {'unavailable_reason': type(error).__name__}
        self.runtime = dict(runtime, effective_config={key: config.get(key) for key in (
            'debug', 'stream_diagnostics', 'stream_e0_diagnostics', 'detection_interval', 'tracking', 'redaction_mode',
            'frame_buffer_size', 'audio_buffer_seconds', 'audio_buffer_bytes', 'stream_output_pacing', 'gpu_output_thread', 'flow_failure_recheck',
            'rtsp_connect_timeout', 'rtsp_read_timeout', 'max_bitrate', 'audio_enabled')})
        self.runtime['effective_config']['audio_enabled'] = config.get('audio_enabled', True)
        self.runtime['effective_config']['stream_e0_diagnostics'] = self.e0 is not None
        if self.timing is not None:
            self.timing.observer = self.observe
            if self.e0:
                self.timing.span_observer = self.e0.span
                self.timing.primary_observer = self.e0

    def observe(self, name, elapsed):
        if elapsed < .1:
            return
        # End is sampled after the existing scope finishes. Start is derived from its host duration.
        ended = time.monotonic()
        sample = dict(stage=name, seconds=elapsed, ended_monotonic=ended,
                      started_monotonic_estimate=ended - elapsed, thread_id=get_ident())
        if elapsed >= .5:
            sample['callers'] = [f'{Path(row.filename).name}:{row.lineno}:{row.name}'
                                 for row in traceback.extract_stack(limit=10)[:-1]]
        with self.lock:
            self.slow_scopes.append(sample)
            self.slow_count += 1

    @contextmanager
    def operation(self, kind, source_pts, *, frame_sequence=None):
        own = get_ident() == self.owner
        stages, started = snapshot(self.detector) if own else {}, time.monotonic()
        if kind == 'process':
            self.frame_sequence += 1
        previous_call = None
        if self.e0:
            previous_call = getattr(self.e0.context, 'call', None)
            self.e0.context.call = dict(operation=kind, frame_sequence=self.frame_sequence,
                                       source_pts=None if source_pts is None else str(source_pts))
        try:
            with self.e0.span('op:' + kind) if self.e0 else nullcontext():
                yield
        finally:
            if self.e0:
                self.e0.context.call = previous_call
            ended, after = time.monotonic(), snapshot(self.detector) if own else {}
            sample = dict(kind=kind,
                          source_pts=None if source_pts is None else str(source_pts),
                          started_monotonic=started, ended_monotonic=ended, seconds=ended - started,
                          stages={key: value - stages.get(key, 0) for key, value in after.items()
                                  if value > stages.get(key, 0) and not key.startswith('source-')})
            if kind == 'process':
                sample['frame_sequence'] = self.frame_sequence
            elif frame_sequence is not None:
                sample['frame_sequence'] = frame_sequence
            elif kind.startswith('lookahead'):
                sample['trigger_source_pts'] = sample.pop('source_pts')
            if kind in ('process', 'render') or ended - started >= .1:
                with self.lock:  # the output thread records encode/mux/pacing operations concurrently
                    sample['sequence'] = self.operation_count + 1
                    self.operations.append(sample)
                    self.operation_count += 1

    def snapshot(self):
        with self.lock:
            scopes = list(self.slow_scopes)
            slow_count = self.slow_count
            operations, operation_count = list(self.operations), self.operation_count
        result = dict(mode='live', attempt_id=self.attempt_id, runtime=self.runtime,
                      clock='server_process_monotonic_seconds',
                      operations=operations, slow_scopes=scopes,
                      operations_discarded=operation_count - len(operations),
                      slow_scopes_discarded=slow_count - len(scopes))
        if self.e0:
            result['e0'] = self.e0.snapshot()
        # A separate event stays below the resident process's 256 KiB JSON-line limit.
        while len(json.dumps(result).encode()) > 192 * 1024:
            key = 'slow_scopes' if len(result['slow_scopes']) > len(result['operations']) else 'operations'
            removed = max(1, len(result[key]) // 4)
            result[key] = result[key][removed:]
            result[key + '_discarded'] += removed
        return result

    def close(self):
        if self.timing is not None:
            self.timing.observer = self.previous_observer
            self.timing.span_observer = self.previous_span_observer
            self.timing.primary_observer = self.previous_primary_observer
