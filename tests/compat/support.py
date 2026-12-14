"""黑盒辅助：素材 HTTP 服务、可控 RTSP TCP 代理、AMQP 通知收集、Docker Engine 控制、媒体探测、素材生成。

不导入 vision_shield；只用 pyproject 已有依赖（httpx、aio-pika、av、Pillow、numpy、redis）。
"""
import asyncio
import hashlib
import io
import json
import math
import shutil
import time
from pathlib import Path
from urllib.parse import urlsplit

import httpx

QUEUE_PREFIX = 'hos.vision-shield.task-events.v1.'
QUEUE_ARGUMENTS = {'x-queue-type': 'quorum', 'x-max-length': 10000, 'x-overflow': 'reject-publish',
                   'x-delivery-limit': -1}


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


class MediaServer:
    """最小 HTTP/1.0 素材服务：/m/<名> 原样、/slow/<名> 每 0.5 秒 1KB、/missing 404、/redirect-bad 302 到回环地址。"""

    def __init__(self, root, port):
        self.root, self.port, self.server = Path(root), port, None

    async def start(self):
        self.server = await asyncio.start_server(self.handle, '0.0.0.0', self.port)
        self.port = self.server.sockets[0].getsockname()[1]

    async def close(self):
        if self.server:
            self.server.close()

    async def handle(self, reader, writer):
        try:
            line = (await asyncio.wait_for(reader.readline(), 10)).decode('latin-1').split()
            while (await asyncio.wait_for(reader.readline(), 10)) not in (b'\r\n', b'\n', b''):
                pass
            path = line[1] if len(line) > 1 else '/'
            kind, _, name = path.lstrip('/').partition('/')
            target = self.root / name
            if kind == 'redirect-bad':
                writer.write(b'HTTP/1.0 302 Found\r\nLocation: http://127.0.0.1:9/x.jpg\r\nContent-Length: 0\r\n\r\n')
            elif kind in ('m', 'slow') and name and '/' not in name and target.is_file():
                data = target.read_bytes()
                writer.write(b'HTTP/1.0 200 OK\r\nContent-Type: application/octet-stream\r\n'
                             b'Content-Length: %d\r\n\r\n' % len(data))
                if kind == 'm':
                    writer.write(data)
                else:
                    for offset in range(0, len(data), 1024):
                        writer.write(data[offset:offset + 1024])
                        await writer.drain()
                        await asyncio.sleep(0.5)
            else:
                writer.write(b'HTTP/1.0 404 Not Found\r\nContent-Length: 0\r\n\r\n')
            await writer.drain()
        except (OSError, asyncio.TimeoutError, IndexError):
            pass
        finally:
            writer.close()


class TcpProxy:
    """RTSP(TCP 交织) 透明代理：pass 转发、drop 断开并拒绝、stall 保持连接但停发。"""

    def __init__(self, upstream_host, upstream_port, port):
        self.upstream = (upstream_host, upstream_port)
        self.port, self.mode, self.server = port, 'pass', None
        self.links, self.resume = set(), asyncio.Event()
        self.resume.set()

    async def start(self):
        self.server = await asyncio.start_server(self.handle, '0.0.0.0', self.port)
        self.port = self.server.sockets[0].getsockname()[1]

    async def close(self):
        self.set('drop')
        if self.server:
            self.server.close()

    def set(self, mode):
        self.mode = mode
        if mode == 'stall':
            self.resume.clear()
        else:
            self.resume.set()
        if mode == 'drop':
            for writer in list(self.links):
                writer.close()
            self.links.clear()

    async def handle(self, reader, writer):
        if self.mode == 'drop':
            writer.close()
            return
        try:
            up_reader, up_writer = await asyncio.wait_for(asyncio.open_connection(*self.upstream), 5)
        except (OSError, asyncio.TimeoutError):
            writer.close()
            return
        self.links.update((writer, up_writer))

        async def pump(src, dst):
            try:
                while block := await src.read(65536):
                    await self.resume.wait()
                    if self.mode == 'drop':
                        break
                    dst.write(block)
                    await dst.drain()
            except (OSError, ConnectionError):
                pass
            finally:
                dst.close()
        await asyncio.gather(pump(reader, up_writer), pump(up_reader, writer))
        self.links.discard(writer)
        self.links.discard(up_writer)


class Notifications:
    """消费本轮专用通知目标的队列，记录到达时刻、属性和正文；全部确认。"""

    def __init__(self, url, target, clock):
        self.url, self.target, self.clock = url, target, clock
        self.items, self.connection = [], None

    async def start(self):
        import aio_pika
        self.connection = await aio_pika.connect_robust(self.url, timeout=10)
        channel = await self.connection.channel()
        queue = await channel.declare_queue(QUEUE_PREFIX + self.target, durable=True, arguments=QUEUE_ARGUMENTS)
        await queue.consume(self.receive)

    async def receive(self, message):
        async with message.process():
            try:
                body = json.loads(message.body)
            except ValueError:
                body = {'unparsed': message.body[:200].decode('utf-8', 'replace')}
            self.items.append(dict(t=round(self.clock(), 3), body=body, message_id=message.message_id,
                                   content_type=message.content_type, delivery_mode=int(message.delivery_mode or 0),
                                   headers={k: str(v) for k, v in (message.headers or {}).items()},
                                   redelivered=bool(message.redelivered)))

    def for_task(self, task_id):
        return [item for item in self.items if item['body'].get('task_id') == task_id]

    async def close(self):
        if self.connection:
            await self.connection.close()


class Docker:
    """经 Docker Engine Unix 套接字按 compose 标签控制服务容器，不依赖 docker 命令。"""

    def __init__(self, socket_path, project):
        # The harness kills and restarts services: never point it at anything but a test compose project.
        if 'test' not in project.split('-'):
            raise ValueError(f'compose 项目名必须是测试环境（含 -test），拒绝控制 {project!r}')
        self.project = project
        self.client = httpx.AsyncClient(transport=httpx.AsyncHTTPTransport(uds=socket_path),
                                        base_url='http://docker', timeout=180)

    async def containers(self, service):
        labels = [f'com.docker.compose.project={self.project}', f'com.docker.compose.service={service}',
                  'com.docker.compose.oneoff=False']
        response = await self.client.get('/containers/json', params={'all': '1', 'filters': json.dumps({'label': labels})})
        response.raise_for_status()
        return sorted(item['Id'] for item in response.json())

    async def act(self, service, verb, **params):
        """verb: kill（SIGKILL）、stop/restart（SIGTERM 后最多 t 秒）、start。返回容器数。"""
        ids = await self.containers(service)
        await asyncio.gather(*(self.client.post(f'/containers/{cid}/{verb}', params=params) for cid in ids))
        return len(ids)

    async def inspect(self, cid):
        response = await self.client.get(f'/containers/{cid}/json')
        response.raise_for_status()
        return response.json()

    async def exec(self, cid, cmd, timeout=300):
        created = await self.client.post(f'/containers/{cid}/exec', json=dict(AttachStdout=True, AttachStderr=True, Cmd=cmd))
        created.raise_for_status()
        exec_id = created.json()['Id']
        raw = (await self.client.post(f'/exec/{exec_id}/start', json=dict(Detach=False, Tty=False),
                                      timeout=timeout)).content
        out, err, pos = bytearray(), bytearray(), 0
        while pos + 8 <= len(raw):
            size = int.from_bytes(raw[pos + 4:pos + 8], 'big')
            (out if raw[pos] == 1 else err).extend(raw[pos + 8:pos + 8 + size])
            pos += 8 + size
        code = (await self.client.get(f'/exec/{exec_id}/json')).json().get('ExitCode')
        return code, out.decode('utf-8', 'replace'), err.decode('utf-8', 'replace')

    async def close(self):
        await self.client.aclose()


def probe_image(data):
    from PIL import Image
    with Image.open(io.BytesIO(data)) as image:
        image.load()
        return dict(format=image.format, size=list(image.size), mode=image.mode, exif=len(image.getexif()) > 0,
                    pixels_sha256=hashlib.sha256(image.convert('RGB').tobytes()).hexdigest())


def probe_media(path):
    """容器、每条流的编码/尺寸/像素格式/帧率/包数，以及视频逐包 PTS（秒，毫秒精度）。"""
    import av
    with av.open(str(path)) as container:
        streams, pts = [], {}
        for stream in container.streams:
            context = stream.codec_context
            streams.append(dict(index=stream.index, type=stream.type, codec=context.name,
                                profile=getattr(context, 'profile', None),
                                width=getattr(context, 'width', None), height=getattr(context, 'height', None),
                                pix_fmt=getattr(context, 'pix_fmt', None),
                                sample_rate=getattr(context, 'sample_rate', None),
                                channels=getattr(getattr(context, 'layout', None), 'nb_channels', None),
                                rate=round(float(stream.average_rate), 3)
                                if stream.type == 'video' and stream.average_rate else None))
            pts[stream.index] = []
        for packet in container.demux():
            if packet.size and packet.pts is not None:
                pts[packet.stream.index].append(round(float(packet.pts * packet.time_base), 3))
        for item in streams:
            item['packets'] = len(pts[item['index']])
        first = next((item['index'] for item in streams if item['type'] == 'video'), None)
        video = sorted(pts[first]) if first is not None else []
        return dict(format=container.format.name, duration=round(container.duration / 1e6, 2) if container.duration else None,
                    streams=streams, video_pts_sha256=hashlib.sha256(json.dumps(video).encode()).hexdigest())


def probe_rtsp(url, seconds):
    """拉流若干秒，记录编码、分辨率、音轨和收到的包数；失败只记异常类型。"""
    import av
    try:
        with av.open(url, options={'rtsp_transport': 'tcp', 'timeout': '5000000'}, timeout=10) as container:
            video = container.streams.video[0]
            result = dict(ok=True, video_codec=video.codec_context.name, width=video.codec_context.width,
                          height=video.codec_context.height,
                          audio_codecs=[stream.codec_context.name for stream in container.streams.audio],
                          video_packets=0, keyframes=0)
            deadline = time.monotonic() + seconds
            for packet in container.demux():
                if packet.stream.type == 'video' and packet.size:
                    result['video_packets'] += 1
                    result['keyframes'] += int(packet.is_keyframe)
                if time.monotonic() > deadline:
                    break
            return result
    except Exception as error:  # 拉流失败本身就是被比较的结果
        return dict(ok=False, error=type(error).__name__)


# ---------------------------------------------------------------- 素材生成

def _remux(source, target, fmt, packets=None, warp=None, loops=1, copies=1):
    import av
    with av.open(str(source)) as probe:
        stream = probe.streams.video[0]
        span = 0
        for packet in probe.demux(stream):
            if packet.pts is not None and packet.duration is not None:
                span = max(span, packet.pts + packet.duration)
    with av.open(str(target), 'w', format=fmt) as output:
        outs = None
        for loop in range(loops):
            with av.open(str(source)) as source_container:
                stream = source_container.streams.video[0]
                if outs is None:
                    outs = [output.add_stream_from_template(stream) for _ in range(copies)]
                for copy, out in enumerate(outs):
                    if copy:
                        source_container.seek(0)
                    for count, packet in enumerate(source_container.demux(stream)):
                        if packet.dts is None or (packets and count >= packets):
                            continue
                        packet.pts += loop * span
                        packet.dts += loop * span
                        if warp:
                            packet.pts, packet.dts = warp(packet.pts), warp(packet.dts)
                        packet.stream = out
                        output.mux(packet)


def _with_audio(source, target, codec, seconds, packets=None):
    import av
    import numpy as np
    from fractions import Fraction
    with av.open(str(source)) as source_container, av.open(str(target), 'w', format='mp4') as output:
        video = source_container.streams.video[0]
        out_video = output.add_stream_from_template(video)
        rate = 48000 if codec == 'aac' else 44100
        audio = output.add_stream(codec, rate=rate, layout='stereo')
        for count, packet in enumerate(source_container.demux(video)):
            if packet.dts is None or (packets and count >= packets):
                continue
            packet.stream = out_video
            output.mux(packet)
        fmt = 'fltp' if codec == 'aac' else 's16'
        step, sent = 1024 if codec == 'aac' else 1152, 0
        while sent < seconds * rate:
            t = (np.arange(step) + sent) / rate
            wave = (0.2 * np.sin(2 * math.pi * 440 * t)).astype(np.float32)
            data = np.stack([wave, wave]) if fmt == 'fltp' else (np.stack([wave, wave]).T.reshape(1, -1) * 32767).astype(np.int16)
            frame = av.AudioFrame.from_ndarray(data, format=fmt, layout='stereo')
            frame.sample_rate, frame.pts, frame.time_base = rate, sent, Fraction(1, rate)
            for packet in audio.encode(frame):
                output.mux(packet)
            sent += step
        for packet in audio.encode(None):
            output.mux(packet)


def _encode(source, target, width, height, pix_fmt, frames, timestamps=None):
    import av
    from fractions import Fraction
    with av.open(str(source)) as source_container, av.open(str(target), 'w', format='mp4') as output:
        stream = output.add_stream('libx264', rate=15)
        stream.width, stream.height, stream.pix_fmt = width, height, pix_fmt
        base = stream.time_base = Fraction(1, 15)
        stream.options = {'bf': '0', 'preset': 'veryfast'}
        for count, frame in enumerate(source_container.decode(video=0)):
            if count >= frames:
                break
            image = frame.reformat(width=width, height=height, format=pix_fmt)
            image.pts = timestamps[count] if timestamps else count
            image.time_base = base  # 写头后 stream.time_base 会被容器改写
            for packet in stream.encode(image):
                output.mux(packet)
        for packet in stream.encode(None):
            output.mux(packet)


def make_materials(samples, out):
    """从 samples/ 的三份原件生成全部素材；单项失败只记入清单，用例运行时登记为未执行。"""
    from PIL import Image
    samples, out = Path(samples), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    face, plate, video = samples / 'official-demo.jpg', samples / 'opencv-licenseplate.jpg', samples / 'real-stream-20s.mp4'

    def image_save(name, build, **options):
        def run():
            with Image.open(plate) as base:
                build(base.copy()).save(out / name, **options)
        return run

    def exif6():
        with Image.open(plate) as base:
            exif = Image.Exif()
            exif[0x0112] = 6
            base.save(out / 'exif6.jpg', exif=exif)

    def big():
        (out / 'big.jpg').write_bytes(b'\xff\xd8\xff\xe0' + bytes(20 * 1024 * 1024))

    def truncated():
        data = video.read_bytes()
        (out / 'truncated.mp4').write_bytes(data[:len(data) * 2 // 5])

    def vfr():
        _remux(video, out / 'vfr.mp4', 'mp4', warp=lambda t: t + (t // 9000) * 4500)

    def long_duration():
        _encode(video, out / 'long-duration.mp4', 64, 64, 'yuv420p', 2, timestamps=[0, 3601 * 15])

    jobs = {
        'face.jpg': lambda: shutil.copyfile(face, out / 'face.jpg'),
        'plate.jpg': lambda: shutil.copyfile(plate, out / 'plate.jpg'),
        'video.mp4': lambda: shutil.copyfile(video, out / 'video.mp4'),
        'plain.png': lambda: Image.new('RGB', (320, 240), (110, 160, 210)).save(out / 'plain.png'),
        'small-1.png': lambda: Image.new('RGB', (64, 48), (90, 120, 150)).save(out / 'small-1.png'),
        'exif6.jpg': exif6,
        'cmyk.jpg': image_save('cmyk.jpg', lambda im: im.convert('CMYK')),
        'progressive.jpg': image_save('progressive.jpg', lambda im: im, progressive=True),
        'gray.png': image_save('gray.png', lambda im: im.convert('L')),
        'rgba.png': image_save('rgba.png', lambda im: im.convert('RGBA')),
        'palette.png': image_save('palette.png', lambda im: im.convert('P')),
        'image.gif': image_save('image.gif', lambda im: im),
        'image.bmp': image_save('image.bmp', lambda im: im),
        'image.webp': image_save('image.webp', lambda im: im),
        'tiny.png': lambda: Image.new('RGB', (1, 1), (10, 20, 30)).save(out / 'tiny.png'),
        'narrow.png': lambda: Image.new('RGB', (16, 4000), (10, 20, 30)).save(out / 'narrow.png'),
        'px40m.png': lambda: Image.new('RGB', (8000, 5000), (110, 160, 210)).save(out / 'px40m.png'),
        'px40m-over.png': lambda: Image.new('RGB', (8001, 5000), (110, 160, 210)).save(out / 'px40m-over.png'),
        'big.jpg': big,
        'corrupt.jpg': lambda: (out / 'corrupt.jpg').write_bytes(b'damaged image'),
        'long.mp4': lambda: _remux(video, out / 'long.mp4', 'mp4', loops=6),
        'audio.mp4': lambda: _with_audio(video, out / 'audio.mp4', 'aac', 20),
        'vfr.mp4': vfr,
        'truncated.mp4': truncated,
        'garbage.mp4': lambda: (out / 'garbage.mp4').write_bytes(hashlib.sha256(b'x').digest() * 4096),
        'clip.mkv': lambda: _remux(video, out / 'clip.mkv', 'matroska', packets=30),
        'clip.mov': lambda: _remux(video, out / 'clip.mov', 'mov', packets=30),
        'two-video.mp4': lambda: _remux(video, out / 'two-video.mp4', 'mp4', packets=30, copies=2),
        'mp2-audio.mp4': lambda: _with_audio(video, out / 'mp2-audio.mp4', 'mp2', 2, packets=30),
        'res640.mp4': lambda: _encode(video, out / 'res640.mp4', 640, 360, 'yuv420p', 60),
        'res1280.mp4': lambda: _encode(video, out / 'res1280.mp4', 1280, 720, 'yuv420p', 60),
        'yuv444.mp4': lambda: _encode(video, out / 'yuv444.mp4', 1920, 540, 'yuv444p', 60),
        'wide.mp4': lambda: _encode(video, out / 'wide.mp4', 3856, 64, 'yuv420p', 10),
        'long-duration.mp4': long_duration,
    }
    manifest = {}
    for name, job in jobs.items():
        try:
            job()
            manifest[name] = dict(status='ok', sha256=sha256_file(out / name), bytes=(out / name).stat().st_size)
        except Exception as error:  # 记录缺项，不中断其余素材
            (out / name).unlink(missing_ok=True)
            manifest[name] = dict(status='missing', reason=f'{type(error).__name__}: {error}'[:300])
    (out / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding='utf-8')
    return manifest


def host_port(url, default):
    parts = urlsplit(url)
    return parts.hostname, parts.port or default
