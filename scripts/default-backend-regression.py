"""Default-backend regression evidence: per-frame mask boxes, startup, VRAM and file-pipeline FPS.

`dump` runs the real file path (decode -> detect -> track -> mask -> encode) in one fresh process and records every
box handed to the mask step; `diff` compares two dumps frame by frame. Only interfaces that main also has are used,
so one copy of this file runs unchanged against either checkout or image. No service connection, no task mutation."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
from threading import Event, Thread
import time

MIB = 1024 * 1024


def rectangle(box, width, height):
    """The pixel rectangle a box masks (same rounding as redact / masked_planes), or None when it is empty."""
    left, top = max(0, math.floor(box[0])), max(0, math.floor(box[1]))
    right, bottom = min(width, math.ceil(box[2])), min(height, math.ceil(box[3]))
    return (left, top, right, bottom) if right > left and bottom > top else None


def covered(boxes, width, height):
    import numpy as np

    mask = np.zeros((height, width), dtype=bool)
    for box in boxes:
        area = rectangle(box, width, height)
        if area:
            mask[area[1]:area[3], area[0]:area[2]] = True
    return mask


def overlap(a, b):
    width, height = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    intersection = max(0, width) * max(0, height)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection / union if union > 0 else 0


def compare_frames(first, second, *, examples=20):
    """Box-for-box comparison of two dumps of one video; rows are dicts(frame, size, boxes)."""
    report = dict(frames=[len(first), len(second)], boxes=[0, 0], identical_frames=0, subpixel_frames=0,
                  different_frames=0, only_first=0, only_second=0, max_matched_delta=0.0, changed_pixels=0,
                  masked_pixels_in_different_frames=[0, 0], examples=[])
    for a, b in zip(first, second):
        report['boxes'][0] += len(a['boxes'])
        report['boxes'][1] += len(b['boxes'])
        if a['size'] == b['size'] and sorted(a['boxes']) == sorted(b['boxes']):
            report['identical_frames'] += 1
            continue
        width, height = a['size']
        rects = [sorted(filter(None, (rectangle(box, *row['size']) for box in row['boxes']))) for row in (a, b)]
        if a['size'] == b['size'] and rects[0] == rects[1]:
            report['subpixel_frames'] += 1
            continue
        report['different_frames'] += 1
        remaining, lone = list(b['boxes']), 0
        for box in a['boxes']:
            best = max(remaining, key=lambda other: overlap(box, other), default=None)
            if best is None or overlap(box, best) < .5:
                lone += 1
                continue
            remaining.remove(best)
            report['max_matched_delta'] = max(report['max_matched_delta'], *(abs(x - y) for x, y in zip(box, best)))
        changed = None
        if a['size'] == b['size']:
            masks = [covered(row['boxes'], width, height) for row in (a, b)]
            changed = int((masks[0] ^ masks[1]).sum())
            report['changed_pixels'] += changed
            for index, mask in enumerate(masks):
                report['masked_pixels_in_different_frames'][index] += int(mask.sum())
        report['only_first'] += lone
        report['only_second'] += len(remaining)
        if len(report['examples']) < examples:
            report['examples'].append(dict(frame=a['frame'], first=a['boxes'], second=b['boxes'], changed_pixels=changed))
    # Frames one side lacks are differences, never silently truncated.
    report['different_frames'] += abs(len(first) - len(second))
    report['verdict'] = ('different' if report['different_frames'] else
                         'subpixel' if report['subpixel_frames'] else 'identical')
    return report


@contextmanager
def recording(rows, *, cuda):
    """Record the boxes of every masked output frame, in output order, without changing them."""
    from vision_shield import redaction

    originals = [(redaction, 'redact', redaction.redact)]

    def software(pixels, boxes, **options):
        boxes = list(boxes)
        rows.append(dict(frame=len(rows), size=[pixels.shape[1], pixels.shape[0]],
                         boxes=[[float(value) for value in box] for box in boxes]))
        return originals[0][2](pixels, boxes, **options)

    redaction.redact = software
    if cuda:
        from vision_shield.media import cuda_frames

        originals.append((cuda_frames, 'masked_planes', cuda_frames.masked_planes))

        def device(y, uv, pixels, boxes, *arguments):
            # Lookahead extras are already merged here, so this is the final mask of the output frame.
            rows.append(dict(frame=len(rows), size=[y.shape[1], y.shape[0]],
                             boxes=[[float(value) for value in box] for box in boxes]))
            return originals[1][2](y, uv, pixels, boxes, *arguments)

        cuda_frames.masked_planes = device
    try:
        yield rows
    finally:
        for owner, name, original in originals:
            setattr(owner, name, original)


def device_used_mib():
    """Whole-card memory in use, from nvidia-smi; needs no CUDA context, so it also gives the baseline."""
    command = ['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits']
    # A container that maps one card lists just that card; one that sees every card keeps the host numbering.
    for selection in ([], ['-i', os.environ.get('GPU_DEVICE_ID', '')]):
        if selection and not selection[1]:
            break
        try:
            result = subprocess.run(command + selection, capture_output=True, text=True, timeout=10)
            values = [int(line) for line in result.stdout.split()]
        except (OSError, ValueError, subprocess.TimeoutExpired):
            continue
        if result.returncode == 0 and len(values) == 1:
            return values[0]
    return None


class MemoryPeak:
    """Whole-card peak sampled in-process (cudaMemGetInfo also counts ORT, NVDEC/NVENC and other processes)."""

    def __init__(self, interval=.2):
        import torch

        self.torch, self.interval, self.peak, self.stopped = torch, interval, 0, Event()
        self.thread = Thread(target=self.run, daemon=True)
        self.sample()
        self.thread.start()

    def sample(self):
        free, total = self.torch.cuda.mem_get_info()
        self.peak = max(self.peak, (total - free) // MIB)
        return (total - free) // MIB

    def run(self):
        while not self.stopped.wait(self.interval):
            self.sample()

    def close(self):
        self.stopped.set()
        self.thread.join()
        self.sample()
        return self.peak


def package_digest():
    import vision_shield

    root, digest = Path(vision_shield.__file__).parent, hashlib.sha256()
    for path in sorted(root.rglob('*.py')):
        digest.update(path.relative_to(root).as_posix().encode() + b'\0' + path.read_bytes())
    return digest.hexdigest()


def dump(args):
    from vision_shield.config import Settings

    cuda = args.device == 'cuda'
    backend = args.backend or ('quality_yolo' if cuda else 'quality')
    baseline = device_used_mib() if cuda else None
    paths = {} if args.models is None else dict(
        face_model_path=args.models / 'yunet_face.onnx', plate_model_path=args.models / 'hyperlpr_plate.onnx',
        egoblur_face_model_path=args.models / 'face.jit', egoblur_plate_model_path=args.models / 'license_plate.jit')
    # Explicit values win over the container environment: the backend under test is never inherited by accident.
    settings = Settings(_env_file=None, detection_backend=backend, inference_device=args.device, debug=args.debug, **paths)
    config = settings.model_dump(mode='json')
    tracking = args.tracking or ('flow' if args.detection_interval == 3 else 'template')
    config.update(detection_interval=args.detection_interval, tracking=tracking, redaction_mode='solid')
    args.output.mkdir(parents=True, exist_ok=False)

    from vision_shield.detection import load_detector
    from vision_shield.detection.preflight import run_inference, validate_device, verify_models
    from vision_shield.media.video import process_video

    # Same order as the resident media child: verify weights, load, then one warm-up inference.
    startup, started = {}, time.monotonic()
    verify_models(config)
    validate_device(args.device)
    startup['verify_seconds'] = time.monotonic() - started
    # Sampling starts before the load so graph capture and session creation count towards the peak.
    memory = MemoryPeak() if cuda else None
    started = time.monotonic()
    detector = load_detector(config)
    startup['model_load_seconds'] = time.monotonic() - started
    started = time.monotonic()
    run_inference(config, detector)
    startup['warmup_seconds'] = time.monotonic() - started
    startup['total_seconds'] = sum(startup.values())
    report = dict(label=args.label, package_sha256=package_digest(), backend=backend, device=args.device,
                  detection_interval=args.detection_interval, tracking=tracking, debug=args.debug,
                  startup=startup, videos=[])
    if cuda:
        import torch

        graphed = getattr(getattr(detector, 'primary', None), 'models', [None, None])[1]
        graphed = getattr(graphed, '_graphed', None)
        report.update(gpu=torch.cuda.get_device_name(), torch_threads=torch.get_num_threads(),
                      plate_graphs=None if graphed is None else dict(after_startup=len(graphed.cache)),
                      vram_mib=dict(baseline=baseline, after_startup=memory.sample(),
                                    torch_allocated_after_startup=torch.cuda.memory_allocated() // MIB))
    import cv2

    report['opencv_threads'] = cv2.getNumThreads()
    for video in args.videos:
        with video.open('rb') as source:
            digest = hashlib.file_digest(source, 'sha256').hexdigest()
        last, rows, result = {}, [], args.output / (video.stem + '.mp4')
        with recording(rows, cuda=cuda):
            process_video(str(video), str(result), detector, config, Event(), last.update)
        if not args.keep_video:
            result.unlink()
        with (args.output / (video.stem + '.boxes.jsonl')).open('w', encoding='utf-8') as target:
            for row in rows:
                target.write(json.dumps(row, separators=(',', ':')) + '\n')
        stats = last['stats']
        report['videos'].append(dict(
            name=video.name, sha256=digest, frames=len(rows), boxes=sum(len(row['boxes']) for row in rows),
            processed_frames=stats['processed_frames'], elapsed_seconds=stats['elapsed_seconds'],
            fps=stats['processed_frames'] / stats['elapsed_seconds'],
            video_decoder=last.get('video_decoder'), video_encoder=last.get('video_encoder'),
            **{key: last[key] for key in ('detection_stats', 'timings') if key in last}))
        print(json.dumps(report['videos'][-1], ensure_ascii=False), flush=True)
    if cuda:
        peak = memory.close()
        if graphed is not None:
            # main caps the cache at two shapes; the branch keeps 19 local shapes plus two others and counts replays.
            report['plate_graphs'].update(at_end=len(graphed.cache), stats=getattr(graphed, 'stats', None))
        report['vram_mib'].update(
            peak=peak, peak_above_baseline=None if baseline is None else peak - baseline,
            torch_peak_allocated=torch.cuda.max_memory_allocated() // MIB,
            torch_peak_reserved=torch.cuda.max_memory_reserved() // MIB)
    (args.output / 'summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({key: report.get(key) for key in ('label', 'package_sha256', 'startup', 'vram_mib', 'plate_graphs')},
                     ensure_ascii=False), flush=True)


def load_rows(path):
    with path.open(encoding='utf-8') as source:
        return [json.loads(line) for line in source if line.strip()]


def diff(args):
    names = sorted({path.name for folder in (args.first, args.second) for path in folder.glob('*.boxes.jsonl')})
    report = dict(first=str(args.first), second=str(args.second), videos={})
    for name in names:
        if not ((args.first / name).is_file() and (args.second / name).is_file()):
            report['videos'][name] = dict(verdict='missing')
            continue
        report['videos'][name] = compare_frames(load_rows(args.first / name), load_rows(args.second / name))
    verdicts = {video['verdict'] for video in report['videos'].values()} or {'missing'}
    report['verdict'] = next(value for value in ('missing', 'different', 'subpixel', 'identical') if value in verdicts)
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.write_text(text, encoding='utf-8')
    print(text, flush=True)
    raise SystemExit(0 if report['verdict'] == 'identical' else 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    dumping = commands.add_parser('dump', help='process videos and record mask boxes, startup, VRAM and FPS')
    dumping.add_argument('videos', type=Path, nargs='+')
    dumping.add_argument('--output', type=Path, required=True, help='new directory for this run')
    dumping.add_argument('--label', required=True, help='free text, e.g. main-run1')
    dumping.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    dumping.add_argument('--backend', help='default: quality_yolo on cuda, quality on cpu')
    dumping.add_argument('--models', type=Path, help='model directory; default: the *_MODEL_PATH environment')
    dumping.add_argument('--detection-interval', type=int, choices=(1, 3), default=1)
    dumping.add_argument('--tracking', choices=('template', 'flow'), help='default: flow at interval 3, else template')
    dumping.add_argument('--debug', action='store_true', help='also collect stage timings (adds overhead)')
    dumping.add_argument('--keep-video', action='store_true')
    dumping.set_defaults(run=dump)
    diffing = commands.add_parser('diff', help='compare two dump directories; exit 0 only when identical')
    diffing.add_argument('first', type=Path)
    diffing.add_argument('second', type=Path)
    diffing.add_argument('--output', type=Path)
    diffing.set_defaults(run=diff)
    args = parser.parse_args()
    args.run(args)


if __name__ == '__main__':
    main()
