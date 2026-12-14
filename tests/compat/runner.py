"""对一个已部署实例按目录顺序执行黑盒用例，保存脱敏后的原始证据和可比较观测。

观测键约定（比较器按键名段处理）：mask=遮挡相关、只列不比；info=性能/分布、只列不比；
time=业务时序、按容差比较；其余字段在 id/时间戳归一后严格比较。
"""
import asyncio
import hashlib
import json
import secrets
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

import httpx

from tests.compat import support
from tests.compat.catalogue import CASES
from tests.compat.normalize import redact, redact_env

TERMINAL = {'succeeded', 'failed', 'cancelled', 'stopped'}
FILE_RANK = {'queued': 0, 'processing': 1, 'succeeded': 2, 'failed': 2, 'cancelled': 2}
SERVICES = ('api', 'reconciler', 'notifier', 'file-worker', 'stream-worker', 'mediamtx', 'cuda-mps')
NIL = '00000000-0000-4000-8000-000000000000'
KILL_CHILD = ("import os,signal\nn=0\nfor p in os.listdir('/proc'):\n if p.isdigit():\n  try:\n"
              "   c=open('/proc/'+p+'/cmdline','rb').read()\n  except OSError:\n   continue\n"
              "  if b'vision_shield.media.child' in c:\n   os.kill(int(p),signal.SIGKILL);n+=1\nprint(n)")


class Skip(Exception):
    pass


class Recorder:
    def __init__(self, case):
        self.case, self.obs, self.summary, self.evidence = case, {}, [], []
        self.inputs, self.preconditions, self.uncovered, self.created = {}, [], [], []
        self.used_docker, self.counter = False, 0

    def dump(self):
        return dict(id=self.case['id'], summary=self.summary, obs=self.obs, inputs=self.inputs,
                    preconditions=self.preconditions, uncovered=self.uncovered, evidence=self.evidence)


def api_view(r):
    body = r.get('body')
    error = body.get('error') if isinstance(body, dict) and isinstance(body.get('error'), dict) else None
    headers = r.get('headers') or {}
    return dict(status=r.get('status'), transport_error=r.get('error'), error=error,
                content_type=headers.get('content-type'), location=headers.get('location'),
                retry_after=headers.get('retry-after'),
                body_fields=sorted(body) if isinstance(body, dict) else None,
                task=task_view(body) if isinstance(body, dict) and 'state' in body else None)


def task_view(body):
    stats = body.get('stats') or {}
    view = {key: body.get(key) for key in ('id', 'kind', 'state', 'desired_state', 'ready', 'redaction_mode', 'sequence',
                                           'error', 'result_url', 'playback_url', 'created_at', 'updated_at')}
    view.update(fields=sorted(body), stats_fields=sorted(stats),
                timestamps_ordered=str(body.get('created_at')) <= str(body.get('updated_at')))
    info = {'elapsed_seconds': stats.get('elapsed_seconds')}
    if body.get('kind') == 'stream':
        health = body.get('health')
        view['health'] = None if health is None else dict(
            fields=sorted(health), lease_valid=health.get('lease_valid'), generation=health.get('generation'))
        info.update(processed_frames=stats.get('processed_frames'), dropped_frames=stats.get('dropped_frames'))
    elif body.get('state') == 'succeeded':
        view.update(processed_frames=stats.get('processed_frames'), dropped_frames=stats.get('dropped_frames'))
    else:
        info.update(processed_frames=stats.get('processed_frames'), dropped_frames=stats.get('dropped_frames'))
    view['info'] = info
    return view


def trace_view(trace, kind, t_create):
    """文件看状态是否只前进、序号是否单调、进度是否不回退；流看到达过的状态和错误码集合。"""
    states = [snap[1] for snap in trace]
    sequences = [snap[4] for snap in trace]
    view = dict(final_sequence=sequences[-1] if sequences else None,
                seq_monotonic=all(a <= b for a, b in zip(sequences, sequences[1:])),
                states_visited=sorted(set(states)), errors_visited=sorted({snap[5] for snap in trace if snap[5]}),
                info={'trace': trace})
    if kind != 'stream':
        ranks = [FILE_RANK.get(state, 9) for state in states]
        frames = [snap[6] for snap in trace if snap[1] == 'processing']
        view.update(path_valid=all(a <= b for a, b in zip(ranks, ranks[1:])),
                    progress_monotonic=all(a <= b for a, b in zip(frames, frames[1:])))
        view.pop('states_visited')
        left = next((snap[0] for snap in trace if snap[1] != 'queued'), None)
        view['time'] = {'dispatch_s': round(left - t_create, 2) if left is not None and t_create is not None else None}
    return view


class Run:
    def __init__(self, args):
        self.args, self.t0 = args, time.monotonic()
        self.http = httpx.AsyncClient(base_url=args.base_url, timeout=60, trust_env=False)
        self.nonce = secrets.token_hex(4)
        self.materials = Path(args.materials)
        self.manifest = json.loads((self.materials / 'manifest.json').read_text(encoding='utf-8'))
        self.notes = self.docker = self.redis = self.media = self.proxy = None
        self.traces, self.last, self.probes, self.all_ids, self.deployment = {}, {}, {}, [], {}
        self.tmp = tempfile.TemporaryDirectory(prefix='vs-compat-')
        host, port = support.host_port(args.rtsp_source[0], 554) if args.rtsp_source else (None, None)
        self.upstream = (host, port)

    def clock(self):
        return time.monotonic() - self.t0

    def literals(self):
        values = {self.args.base_url.rstrip('/'): '<API>', self.args.advertise_host: '<HARNESS_HOST>'}
        for index, url in enumerate(self.args.rtsp_source or []):
            values[url] = f'<RTSP_SOURCE_{index}>'
        for name in ('amqp_url', 'redis_url'):
            if getattr(self.args, name):
                values[getattr(self.args, name)] = f'<{name.upper()}>'
        return values

    async def start(self):
        self.media = support.MediaServer(self.materials, self.args.media_port)
        await self.media.start()
        if self.upstream[0]:
            self.proxy = support.TcpProxy(*self.upstream, self.args.proxy_port)
            await self.proxy.start()
        if self.args.amqp_url and self.args.amqp_target:
            self.notes = support.Notifications(self.args.amqp_url, self.args.amqp_target, self.clock)
            await self.notes.start()
        if self.args.docker_socket and self.args.compose_project:
            self.docker = support.Docker(self.args.docker_socket, self.args.compose_project)
        if self.args.redis_url:
            from redis.asyncio import Redis
            self.redis = Redis.from_url(self.args.redis_url, socket_timeout=5)

    async def close(self):
        for item in (self.media, self.proxy, self.notes, self.docker):
            if item:
                await item.close()
        if self.redis:
            await self.redis.aclose()
        await self.http.aclose()
        self.tmp.cleanup()

    def has(self, need):
        return {'docker': self.docker, 'amqp': self.notes, 'rtsp': self.proxy}.get(need) is not None

    # ------------------------------------------------------------ 基础动作
    def material(self, rec, name):
        entry = self.manifest.get(name) or {}
        if entry.get('status') != 'ok':
            raise Skip(f'素材 {name} 缺失：{entry.get("reason", "未生成")}')
        rec.inputs[name] = entry['sha256']
        return self.materials / name

    def media_url(self, kind, name=''):
        return f'http://{self.args.advertise_host}:{self.media.port}/{kind}/{name}'

    def proxy_url(self, index=0):
        path = urlsplit(self.args.rtsp_source[index]).path
        return f'rtsp://{self.args.advertise_host}:{self.proxy.port}{path}'

    def source(self, index=0):
        return self.args.rtsp_source[index % len(self.args.rtsp_source)]

    def key(self, rec, tag=None):
        rec.counter += 1
        return f'compat-{self.args.label}-{self.nonce}-{rec.case["id"]}-{tag or rec.counter}'

    async def call(self, rec, method, path, *, json_body=None, data=None, files=None, headers=None, timeout=60):
        t = self.clock()
        event = dict(t=round(t, 3), method=method, path=path, request_headers=dict(headers or {}))
        if json_body is not None:
            text = json.dumps(json_body, ensure_ascii=False)
            event['request_json'] = json_body if len(text) < 2000 else f'<{len(text)} bytes>'
        if data is not None:
            event['form'] = data
        if files:
            event['files'] = [[k, v[0], len(v[1])] for k, v in (files.items() if isinstance(files, dict) else files)]
        try:
            response = await self.http.request(method, path, json=json_body, data=data, files=files,
                                               headers=headers, timeout=timeout)
        except httpx.HTTPError as error:
            event['error'] = type(error).__name__
            rec.evidence.append(event)
            return dict(status=None, error=type(error).__name__, t=t)
        body = None
        if 'json' in response.headers.get('content-type', ''):
            try:
                body = response.json()
            except ValueError:
                body = None
        keep = {k: response.headers[k] for k in ('location', 'content-type', 'content-disposition', 'retry-after')
                if k in response.headers}
        event.update(status=response.status_code, headers=keep, body=body, bytes=len(response.content),
                     sha256=hashlib.sha256(response.content).hexdigest())
        rec.evidence.append(event)
        if isinstance(body, dict) and response.status_code in (200, 202) and body.get('id') and 'state' in body:
            if body['id'] not in self.all_ids:
                self.all_ids.append(body['id'])
            if body['id'] not in rec.created:
                rec.created.append(body['id'])
        return dict(status=response.status_code, headers=keep, body=body, content=response.content, t=t)

    def notify_headers(self, rec, notify, key):
        headers = {}
        if key:
            headers['Idempotency-Key'] = key
        if notify and self.notes:
            headers.setdefault('Idempotency-Key', self.key(rec))
            headers['X-Notification-Target'] = self.args.amqp_target
        return headers

    async def create_file(self, rec, kind, material=None, url=None, url_material=None, mode=None, headers=None,
                          notify=True, key=None, **_):
        all_headers = {**self.notify_headers(rec, notify, key), **(headers or {})}
        if material is not None:
            path = self.material(rec, material)
            data = {'kind': kind, **({'redaction_mode': mode} if mode else {})}
            return await self.call(rec, 'POST', '/v1/file-tasks/uploads', data=data,
                                   files={'file': (path.name, path.read_bytes())}, headers=all_headers, timeout=600)
        if url_material:
            self.material(rec, url_material)
        body = {'kind': kind, 'url': url, **({'redaction_mode': mode} if mode else {})}
        return await self.call(rec, 'POST', '/v1/file-tasks', json_body=body, headers=all_headers)

    async def create_stream(self, rec, body, headers=None, notify=True, key=None):
        all_headers = {**self.notify_headers(rec, notify, key), **(headers or {})}
        return await self.call(rec, 'POST', '/v1/stream-tasks', json_body=body, headers=all_headers)

    async def trace(self, ids, until=None, timeout=600, interval=0.25):
        """批量轮询，记录每个任务的状态变化（相对开始时刻）；until 默认终态。"""
        until = until or (lambda body: body['state'] in TERMINAL)
        pending, deadline = set(ids), time.monotonic() + timeout
        while pending and time.monotonic() < deadline:
            try:
                response = await self.http.post('/v1/tasks/query', json={'task_ids': sorted(pending)[:100]})
                items = response.json().get('items', []) if response.status_code == 200 else []
            except (httpx.HTTPError, ValueError):
                items = []
            for body in items:
                snap = [round(self.clock(), 2), body['state'], body['desired_state'], body['ready'], body['sequence'],
                        (body.get('error') or {}).get('code')]
                if body['kind'] != 'stream':
                    snap.append(body['stats']['processed_frames'])
                trace = self.traces.setdefault(body['id'], [])
                if not trace or trace[-1][1:] != snap[1:]:
                    trace.append(snap)
                self.last[body['id']] = body
                if until(body):
                    pending.discard(body['id'])
            if pending:
                await asyncio.sleep(interval)
        return not pending

    def reached(self, task_id, states, after=0.0):
        return next((snap[0] for snap in self.traces.get(task_id, []) if snap[1] in states and snap[0] >= after), None)

    async def hold(self, task_id, seconds):
        await self.trace([task_id], until=lambda body: False, timeout=seconds)

    async def patch(self, rec, task_id, state):
        return await self.call(rec, 'PATCH', f'/v1/tasks/{task_id}', json_body={'desired_state': state})

    async def wait_ready(self, rec, timeout=300):
        start = time.monotonic()
        while time.monotonic() - start < timeout:
            try:
                if (await self.http.get('/health/ready', timeout=5)).status_code == 200:
                    seconds = round(time.monotonic() - start, 1)
                    rec.evidence.append(dict(t=round(self.clock(), 3), ready_after_s=seconds))
                    return seconds
            except httpx.HTTPError:
                pass
            await asyncio.sleep(1)
        rec.evidence.append(dict(t=round(self.clock(), 3), ready_after_s=None))
        return None

    async def docker_act(self, rec, service, verb, **params):
        rec.used_docker = True
        count = await self.docker.act(service, verb, **params)
        rec.evidence.append(dict(t=round(self.clock(), 3), docker=verb, service=service, params=params, containers=count))
        return count

    # ------------------------------------------------------------ 证据视图
    async def input_probe(self, name):
        if name not in self.probes:
            path = self.materials / name
            self.probes[name] = (await asyncio.to_thread(support.probe_media, path) if path.suffix in ('.mp4', '.mkv', '.mov')
                                 else await asyncio.to_thread(support.probe_image, path.read_bytes()))
        return self.probes[name]

    async def result_view(self, rec, task_id, body, material):
        first = await self.call(rec, 'GET', body['result_url'], timeout=600)
        second = await self.call(rec, 'GET', body['result_url'], timeout=600)
        content = first.get('content') or b''
        disposition = (first.get('headers') or {}).get('content-disposition', '')
        view = dict(status=first['status'], content_type=(first.get('headers') or {}).get('content-type'),
                    filename=disposition.split('filename=')[-1].strip('"') if 'filename=' in disposition else None,
                    redownload_identical=hashlib.sha256(content).digest() == hashlib.sha256(second.get('content') or b'').digest(),
                    mask={'bytes': len(content), 'sha256': hashlib.sha256(content).hexdigest()})
        if first['status'] != 200:
            return view
        if body['kind'] == 'image':
            probe = await asyncio.to_thread(support.probe_image, content)
            view['mask']['pixels_sha256'] = probe.pop('pixels_sha256')
            view['probe'] = probe
            if material:
                source = await self.input_probe(material)
                view['mask']['pixels_equal_input'] = view['mask']['pixels_sha256'] == source['pixels_sha256']
        else:
            path = Path(self.tmp.name) / f'{task_id}.mp4'
            path.write_bytes(content)
            probe = await asyncio.to_thread(support.probe_media, path)
            path.unlink()
            view['probe'] = probe
            if material:
                source = await self.input_probe(material)
                video = [s for s in probe['streams'] if s['type'] == 'video']
                source_video = [s for s in source['streams'] if s['type'] == 'video']
                view['pts_equal_input'] = probe['video_pts_sha256'] == source['video_pts_sha256']
                view['frames_equal_input'] = [s['packets'] for s in video] == [s['packets'] for s in source_video]
                view['audio_equal_input'] = ([{k: s[k] for k in ('codec', 'sample_rate', 'channels', 'packets')}
                                              for s in probe['streams'] if s['type'] == 'audio'] ==
                                             [{k: s[k] for k in ('codec', 'sample_rate', 'channels', 'packets')}
                                              for s in source['streams'] if s['type'] == 'audio'])
        return view

    async def notes_view(self, rec, task_id, final, stream=False):
        if not self.notes:
            rec.uncovered.append('通知：未配置 AMQP 消费（--amqp-target 与 VS_COMPAT_AMQP_URL）')
            return 'not_configured'
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline and not any(
                m['body'].get('sequence') == final['sequence'] for m in self.notes.for_task(task_id)):
            await asyncio.sleep(0.25)
        await asyncio.sleep(2)
        messages = self.notes.for_task(task_id)
        rec.evidence.append(dict(notifications=task_id, messages=messages))
        bodies = [m['body'] for m in messages]
        event_ids = [b.get('event_id') for b in bodies]
        last = bodies[-1] if bodies else {}
        t_final = self.reached(task_id, {final['state']})
        arrival = next((m['t'] for m in messages if m['body'].get('sequence') == final['sequence']), None)
        view = dict(event_ids_unique=len(event_ids) == len(set(event_ids)),
                    props_ok=all(m['content_type'] == 'application/json' and m['delivery_mode'] == 2 and
                                 m['message_id'] == m['body'].get('event_id') and
                                 m['headers'].get('X-Vision-Shield-Target') == self.args.amqp_target for m in messages),
                    last_is_final=last.get('state') == final['state'] and last.get('sequence') == final['sequence'],
                    occurred_at_is_updated_at=last.get('occurred_at') == final.get('updated_at'),
                    field_sets=sorted({tuple(sorted(b)) for b in bodies}),
                    time={'final_latency_s': round(arrival - t_final, 2) if arrival is not None and t_final is not None else None})
        if stream:
            sequences = [b.get('sequence') for b in bodies]
            view.update(sequences_increasing=all(a < b for a, b in zip(sequences, sequences[1:])),
                        final_body=last, info={'count': len(bodies), 'states': [b.get('state') for b in bodies]})
        else:
            view.update(count=len(bodies), bodies=bodies)
        return view

    async def record_view(self, task_id):
        if not self.redis:
            return None
        raw = await self.redis.hget(f'vs:task:{task_id}', 'payload')
        if raw is None:
            return 'missing'
        payload = json.loads(raw)
        pool = 'streams' if payload.get('kind') == 'stream' else 'files'
        return dict(fields=sorted(payload), state=payload.get('state'), generation=payload.get('generation'),
                    owner_null=payload.get('owner_id') is None, lease_zero=payload.get('lease_until') == 0,
                    publish_allowed=payload.get('publish_allowed'), dispatch_pending=payload.get('dispatch_pending'),
                    result_ref=payload.get('result_ref'), error=payload.get('error'), source_kind=payload.get('source_kind'),
                    in_active=bool(await self.redis.sismember(f'vs:active:{pool}', task_id)),
                    notification_pending=bool(await self.redis.exists(f'vs:notification:{task_id}')),
                    in_outstanding=bool(await self.redis.sismember('vs:notifications:outstanding', task_id)))

    def storage_view(self, task_id):
        if not self.args.media_dir:
            return None
        root = Path(self.args.media_dir) / task_id
        return sorted(p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file()) if root.exists() else 'missing'

    async def flows(self, rec, items, timeout=900):
        """items: [(观测名, create_file 参数)]；先全部创建，再一起轮询到终态，最后逐个取证。"""
        created = []
        for name, kwargs in items:
            created.append((name, kwargs, await self.create_file(rec, **kwargs)))
        ids = [r['body']['id'] for _, _, r in created if r.get('status') == 202]
        await self.trace(ids, timeout=timeout)
        views = await asyncio.gather(*(self.finish_file(rec, *item) for item in created))
        return dict(zip([name for name, _, _ in created], views))

    async def finish_file(self, rec, name, kwargs, created):
        view = {'create': api_view(created)}
        if created.get('status') != 202:
            rec.obs[name] = view
            rec.summary.append(f'{name}：创建 {created.get("status")} {(view["create"]["error"] or {}).get("code", "")}')
            return view
        task_id = created['body']['id']
        body = self.last.get(task_id, created['body'])
        view['final'] = task_view(body)
        view['trace'] = trace_view(self.traces.get(task_id, []), body['kind'], created['t'])
        if body['state'] == 'succeeded' and kwargs.get('download', True):
            view['result'] = await self.result_view(rec, task_id, body, kwargs.get('material') or kwargs.get('url_material'))
        elif body['state'] != 'succeeded':
            view['result'] = api_view(await self.call(rec, 'GET', f'/v1/tasks/{task_id}/result'))
        if body['state'] in TERMINAL and kwargs.get('notify', True) and self.notes:
            view['notify'] = await self.notes_view(rec, task_id, body)
        view['record'] = await self.record_view(task_id)
        view['storage'] = self.storage_view(task_id)
        error = (body.get('error') or {}).get('code')
        probe = (view.get('result') or {}).get('probe') or {}
        video = next((s for s in probe.get('streams', []) if s.get('type') == 'video'), {})
        size = probe.get('size') or [video.get('width'), video.get('height')]
        notes = view.get('notify')
        rec.summary.append(f'{name}：202→{body["state"]}{"/" + error if error else ""} seq={body["sequence"]}'
                           + (f'，结果 {probe.get("format")} {size}' if probe else '')
                           + (f'，通知 {notes["count"]} 条' if isinstance(notes, dict) and 'count' in notes else ''))
        rec.obs[name] = view
        return view

    async def stream_until(self, task_id, predicate, timeout):
        await self.trace([task_id], until=lambda body: predicate(body) or body['state'] in TERMINAL, timeout=timeout)
        return self.last.get(task_id)

    async def stream_finish(self, rec, name, task_id, t_create, stop=True):
        """停止并取证：PATCH 状态码、停止时延、终态、通知、记录。"""
        view = {}
        if stop and self.last.get(task_id, {}).get('state') not in TERMINAL:
            t_patch = self.clock()
            view['stop'] = api_view(await self.patch(rec, task_id, 'stopped'))
            await self.trace([task_id], timeout=120)
            t_end = self.reached(task_id, TERMINAL, after=t_patch)
            view['time'] = {'stop_latency_s': round(t_end - t_patch, 2) if t_end is not None else None}
        body = self.last.get(task_id)
        view['final'] = task_view(body) if body else None
        view['trace'] = trace_view(self.traces.get(task_id, []), 'stream', t_create)
        if body and body['state'] in TERMINAL:
            view['notify'] = await self.notes_view(rec, task_id, body, stream=True)
        view['record'] = await self.record_view(task_id)
        rec.obs[name] = view
        rec.summary.append(f'{name}：{"→".join(dict.fromkeys(s[1] for s in self.traces.get(task_id, [])))} '
                           f'seq={body and body["sequence"]}')
        return view

    # ------------------------------------------------------------ 部署事实
    async def facts(self):
        facts = dict(label=self.args.label, expect_backend=self.args.expect_backend,
                     deployed_commit=self.args.deployed_commit, deployed_ref=self.args.deployed_ref,
                     harness_commit=self.args.harness_commit, base_url=self.args.base_url,
                     started_at=datetime.now(timezone.utc).isoformat(timespec='seconds'),
                     materials_manifest_sha256=hashlib.sha256(
                         (self.materials / 'manifest.json').read_bytes()).hexdigest(),
                     options=dict(amqp=self.notes is not None, docker=self.docker is not None, redis=self.redis is not None,
                                  media_dir=bool(self.args.media_dir), rtsp_sources=len(self.args.rtsp_source or []),
                                  file_slots=self.args.file_slots, stream_slots=self.args.stream_slots))
        health = {}
        for path in ('/health/live', '/health/ready'):
            try:
                response = await self.http.get(path, timeout=10)
                health[path] = dict(status=response.status_code, body=response.json())
            except (httpx.HTTPError, ValueError) as error:
                health[path] = dict(error=type(error).__name__)
        facts['health'] = health
        if self.docker:
            facts['services'], facts['preflight'] = await self.service_facts(), {}
            if self.args.preflight_exec:
                for service in ('file-worker', 'stream-worker'):
                    ids = await self.docker.containers(service)
                    if not ids:
                        facts['preflight'][service] = dict(error='no container')
                        continue
                    code, out, err = await self.docker.exec(ids[0], ['python', '-m', 'vision_shield.detection.preflight'])
                    report = None
                    for line in reversed(out.strip().splitlines()):
                        try:
                            report = json.loads(line)
                            break
                        except ValueError:
                            continue
                    facts['preflight'][service] = dict(exit=code, report=report, stderr_tail=err[-400:])
        return facts

    async def service_facts(self):
        services = {}
        for service in SERVICES:
            infos = [await self.docker.inspect(cid) for cid in await self.docker.containers(service)]
            if not infos:
                continue
            services[service] = dict(containers=len(infos), image=infos[0]['Image'][:19], image_name=infos[0]['Config']['Image'],
                                     env=redact_env(infos[0]['Config']['Env'], self.literals()),
                                     running=[i['State']['Running'] for i in infos],
                                     restart_counts=[i['RestartCount'] for i in infos])
        return services


# ---------------------------------------------------------------- 用例实现

async def dep_01(run, rec):
    facts = run.deployment
    services = facts.get('services', {})
    workers = {s: services.get(s, {}).get('env', {}) for s in ('file-worker', 'stream-worker')}
    rec.obs['health'] = {path: value.get('status') for path, value in facts['health'].items()}
    rec.obs['replicas'] = {s: v['containers'] for s, v in services.items()}
    rec.obs['worker_env'] = {s: {k: env.get(k) for k in ('INFERENCE_DEVICE', 'DEBUG', 'GPU_OUTPUT_THREAD', 'STREAM_OUTPUT_PACING')}
                             for s, env in workers.items()}
    rec.obs['control_env'] = {s: {k: services.get(s, {}).get('env', {}).get(k) for k in ('DETECTION_BACKEND', 'DEBUG')}
                              for s in ('api', 'reconciler', 'notifier')}
    rec.obs['info'] = {'worker_backend': {s: env.get('DETECTION_BACKEND') for s, env in workers.items()},
                       'preflight': {s: (v.get('report') or {}).get('backend') for s, v in facts.get('preflight', {}).items()}}
    rec.obs['preflight_ok'] = {s: v.get('exit') == 0 for s, v in facts.get('preflight', {}).items()}
    rec.summary.append(f'ready={rec.obs["health"].get("/health/ready")}，worker 后端 {rec.obs["info"]["worker_backend"]}，'
                       f'预检 {rec.obs["info"]["preflight"]}')


async def api_01(run, rec):
    face = run.material(rec, 'face.jpg').read_bytes()
    host = f'http://{run.args.advertise_host}:{run.media.port}'
    good = {'kind': 'image', 'url': f'{host}/m/face.jpg'}
    stream = {'url': run.source(0) if run.args.rtsp_source else 'rtsp://compat-nonexistent.invalid/x'}
    big = run.material(rec, 'big.jpg')
    requests = {
        'file.missing_kind': ('POST', '/v1/file-tasks', dict(json_body={'url': good['url']})),
        'file.bad_kind': ('POST', '/v1/file-tasks', dict(json_body={**good, 'kind': 'audio'})),
        'file.extra_field': ('POST', '/v1/file-tasks', dict(json_body={**good, 'extra': 1})),
        'file.bad_mode': ('POST', '/v1/file-tasks', dict(json_body={**good, 'redaction_mode': 'blur'})),
        'file.empty_url': ('POST', '/v1/file-tasks', dict(json_body={**good, 'url': ''})),
        'file.long_url': ('POST', '/v1/file-tasks', dict(json_body={**good, 'url': good['url'] + 'x' * 4096})),
        'file.ftp': ('POST', '/v1/file-tasks', dict(json_body={**good, 'url': f'ftp://{run.args.advertise_host}/a.jpg'})),
        'file.userinfo': ('POST', '/v1/file-tasks', dict(json_body={**good, 'url': f'http://u:p@{run.args.advertise_host}:{run.media.port}/m/face.jpg'})),
        'file.unresolvable': ('POST', '/v1/file-tasks', dict(json_body={**good, 'url': 'http://compat-nonexistent.invalid/a.jpg'})),
        'file.loopback': ('POST', '/v1/file-tasks', dict(json_body={**good, 'url': 'http://127.0.0.1:9/a.jpg'})),
        'file.fragment': ('POST', '/v1/file-tasks', dict(json_body={**good, 'url': good['url'] + '#x'})),
        'file.body_over_64k': ('POST', '/v1/file-tasks', dict(json_body={**good, 'pad': 'x' * 70000})),
        'upload.missing_file': ('POST', '/v1/file-tasks/uploads', dict(data={'kind': 'image'})),
        'upload.missing_kind': ('POST', '/v1/file-tasks/uploads', dict(files={'file': ('a.jpg', face)})),
        'upload.two_files': ('POST', '/v1/file-tasks/uploads', dict(data={'kind': 'image'}, files=[('file', ('a.jpg', face)), ('file', ('b.jpg', face))])),
        'upload.extra_field': ('POST', '/v1/file-tasks/uploads', dict(data={'kind': 'image', 'foo': 'x'}, files={'file': ('a.jpg', face)})),
        'upload.duplicate_kind': ('POST', '/v1/file-tasks/uploads', dict(data={'kind': ['image', 'image']}, files={'file': ('a.jpg', face)})),
        'upload.bad_mode': ('POST', '/v1/file-tasks/uploads', dict(data={'kind': 'image', 'redaction_mode': 'blur'}, files={'file': ('a.jpg', face)})),
        'upload.image_tracking_header': ('POST', '/v1/file-tasks/uploads', dict(data={'kind': 'image'}, files={'file': ('a.jpg', face)}, headers={'X-Tracking-Mode': 'template'})),
        'upload.image_interval_header': ('POST', '/v1/file-tasks/uploads', dict(data={'kind': 'image'}, files={'file': ('a.jpg', face)}, headers={'X-Detection-Interval': '3'})),
        'upload.video_flow_interval1': ('POST', '/v1/file-tasks/uploads', dict(data={'kind': 'video'}, files={'file': ('a.mp4', face)}, headers={'X-Tracking-Mode': 'flow', 'X-Detection-Interval': '1'})),
        'upload.video_bad_interval': ('POST', '/v1/file-tasks/uploads', dict(data={'kind': 'video'}, files={'file': ('a.mp4', face)}, headers={'X-Detection-Interval': '2'})),
        'upload.profile_header_debug_off': ('POST', '/v1/file-tasks/uploads', dict(data={'kind': 'video'}, files={'file': ('a.mp4', face)}, headers={'X-Detection-Profile': '1'})),
        'upload.image_over_20mib': ('POST', '/v1/file-tasks/uploads', dict(data={'kind': 'image'}, files={'file': ('big.jpg', big.read_bytes())})),
        'header.blank_key': ('POST', '/v1/file-tasks', dict(json_body=good, headers={'Idempotency-Key': '   '})),
        'header.long_key': ('POST', '/v1/file-tasks', dict(json_body=good, headers={'Idempotency-Key': 'k' * 129})),
        'header.target_without_key': ('POST', '/v1/file-tasks', dict(json_body=good, headers={'X-Notification-Target': run.args.amqp_target or 'compat'})),
        'header.unknown_target': ('POST', '/v1/file-tasks', dict(json_body=good, headers={'Idempotency-Key': 'compat-x', 'X-Notification-Target': 'compat-unknown-target'})),
        'task.bad_uuid': ('GET', '/v1/tasks/not-a-uuid', {}),
        'task.unknown': ('GET', f'/v1/tasks/{NIL}', {}),
        'task.patch_unknown': ('PATCH', f'/v1/tasks/{NIL}', dict(json_body={'desired_state': 'cancelled'})),
        'task.patch_bad_state': ('PATCH', f'/v1/tasks/{NIL}', dict(json_body={'desired_state': 'paused'})),
        'task.patch_bad_uuid': ('PATCH', '/v1/tasks/not-a-uuid', dict(json_body={'desired_state': 'stopped'})),
        'task.result_unknown': ('GET', f'/v1/tasks/{NIL}/result', {}),
        'task.diagnostics_debug_off': ('GET', f'/v1/tasks/{NIL}/diagnostics', {}),
        'resources.debug_off': ('GET', '/v1/diagnostics/resources', {}),
        'query.empty': ('POST', '/v1/tasks/query', dict(json_body={'task_ids': []})),
        'query.over_100': ('POST', '/v1/tasks/query', dict(json_body={'task_ids': [NIL] * 101})),
        'query.bad_uuid': ('POST', '/v1/tasks/query', dict(json_body={'task_ids': ['x']})),
        'query.unknown': ('POST', '/v1/tasks/query', dict(json_body={'task_ids': [NIL, NIL]})),
        'stream.missing_url': ('POST', '/v1/stream-tasks', dict(json_body={})),
        'stream.http_scheme': ('POST', '/v1/stream-tasks', dict(json_body={'url': good['url']})),
        'stream.bad_interval': ('POST', '/v1/stream-tasks', dict(json_body=stream, headers={'X-Detection-Interval': '2'})),
        'stream.flow_interval1': ('POST', '/v1/stream-tasks', dict(json_body=stream, headers={'X-Detection-Interval': '1', 'X-Tracking-Mode': 'flow'})),
        'stream.audio_not_bool': ('POST', '/v1/stream-tasks', dict(json_body={**stream, 'audio_enabled': 'false'})),
        'stream.zero_bitrate': ('POST', '/v1/stream-tasks', dict(json_body={**stream, 'max_bitrate': 0})),
        'stream.bad_playback': ('POST', '/v1/stream-tasks', dict(json_body={**stream, 'playback_url': 'ftp://x/y'})),
        'stream.extra_field': ('POST', '/v1/stream-tasks', dict(json_body={**stream, 'extra': 1})),
        'stream.http_publish': ('POST', '/v1/stream-tasks', dict(json_body={**stream, 'publish_url': good['url']})),
        'stream.unresolvable': ('POST', '/v1/stream-tasks', dict(json_body={'url': 'rtsp://compat-nonexistent.invalid/x'})),
    }
    views = {}
    for name, (method, path, kwargs) in requests.items():
        views[name] = api_view(await run.call(rec, method, path, **kwargs))
    openapi = await run.call(rec, 'GET', '/openapi.json')
    rec.evidence[-1].pop('body', None)
    views['openapi'] = dict(status=openapi['status'],
                            sha256=hashlib.sha256(json.dumps(openapi['body'], sort_keys=True).encode()).hexdigest(),
                            paths=sorted((openapi['body'] or {}).get('paths', {})))
    rec.obs.update(views)
    accepted = [name for name, view in views.items() if view.get('status') in (200, 202) and name != 'openapi']
    rec.summary.append(f'{len(requests)} 条请求；状态码分布 '
                       + json.dumps(dict(sorted(_count(v.get('status') for v in views.values()).items())))
                       + (f'；意外接受 {accepted}' if accepted else ''))


def _count(values):
    result = {}
    for value in values:
        result[str(value)] = result.get(str(value), 0) + 1
    return result


async def _raw(run, payload, wait):
    parts = urlsplit(run.args.base_url)
    reader, writer = await asyncio.open_connection(parts.hostname, parts.port or 80)
    writer.write(payload)
    await writer.drain()
    if wait is None:
        writer.close()
        return None
    try:
        data = await asyncio.wait_for(reader.read(4096), wait)
    except asyncio.TimeoutError:
        data = b''
    writer.close()
    head, _, body = data.partition(b'\r\n\r\n')
    status = head.split(b' ')[1].decode() if head.count(b' ') else None
    try:
        code = json.loads(body)['error']['code']
    except (ValueError, KeyError, TypeError):
        code = None
    return dict(status=int(status) if status and status.isdigit() else None, error=code)


async def api_02(run, rec):
    host = urlsplit(run.args.base_url).netloc.encode()
    before = len(list(Path(run.args.media_dir).iterdir())) if run.args.media_dir else None
    tasks_before = (await run.http.get('/v1/tasks')).json()
    boundary = b'compatboundary'
    head = (b'POST /v1/file-tasks/uploads HTTP/1.1\r\nHost: ' + host + b'\r\nContent-Type: multipart/form-data; boundary='
            + boundary + b'\r\nContent-Length: 200000\r\n\r\n--' + boundary
            + b'\r\nContent-Disposition: form-data; name="kind"\r\n\r\nimage\r\n--' + boundary
            + b'\r\nContent-Disposition: form-data; name="file"; filename="a.jpg"\r\n\r\n' + b'\xff' * 4000)
    await _raw(run, head, None)
    await asyncio.sleep(3)
    tasks_after = (await run.http.get('/v1/tasks')).json()
    rec.obs['abort.no_new_task'] = len(tasks_after['current']) + len(tasks_after['queued']) == \
        len(tasks_before['current']) + len(tasks_before['queued'])
    rec.obs['abort.ready_status'] = (await run.http.get('/health/ready')).status_code
    if before is not None:
        rec.obs['abort.media_dirs_delta'] = len(list(Path(run.args.media_dir).iterdir())) - before
    slow = (b'POST /v1/file-tasks HTTP/1.1\r\nHost: ' + host + b'\r\nContent-Type: application/json\r\n'
            b'Content-Length: 50\r\n\r\n')
    t = run.clock()
    rec.obs['slow_body'] = await _raw(run, slow, 45)
    rec.obs['slow_body']['time'] = {'response_after_s': round(run.clock() - t, 1)}
    rec.evidence.append(dict(raw_socket=rec.obs))
    rec.summary.append(f'中途断开后无新任务={rec.obs["abort.no_new_task"]}，就绪 {rec.obs["abort.ready_status"]}；'
                       f'静默请求 {rec.obs["slow_body"]["status"]} {rec.obs["slow_body"]["error"]}')


async def img_01(run, rec):
    key = run.key(rec, 'face')
    first = (await run.flows(rec, [('first', dict(kind='image', material='face.jpg', key=key))]))['first']
    task_id = rec.created[0]
    replay = await run.create_file(rec, kind='image', material='face.jpg', key=key)
    rec.obs['replay_after_terminal'] = dict(view=api_view(replay), same_id=(replay.get('body') or {}).get('id') == task_id)
    repeat = (await run.flows(rec, [('repeat', dict(kind='image', material='face.jpg', notify=False))]))['repeat']
    rec.obs['repeat_output_identical'] = ((first.get('result') or {}).get('mask', {}).get('pixels_sha256') ==
                                          (repeat.get('result') or {}).get('mask', {}).get('pixels_sha256'))
    rec.obs['cancel_after_success'] = api_view(await run.patch(rec, task_id, 'cancelled'))
    rec.obs['stop_on_file'] = api_view(await run.patch(rec, task_id, 'stopped'))
    if run.notes:
        await asyncio.sleep(3)
        rec.obs['notify_count_after_replay'] = len(run.notes.for_task(task_id))
    rec.summary.append(f'终态后重放同 id={rec.obs["replay_after_terminal"]["same_id"]}；同图重复输出一致='
                       f'{rec.obs["repeat_output_identical"]}；成功后取消 {rec.obs["cancel_after_success"]["status"]}')


async def img_02(run, rec):
    await run.flows(rec, [('plain', dict(kind='image', material='plain.png', notify=False))])


async def img_03(run, rec):
    await run.flows(rec, [
        ('url_plate_mosaic', dict(kind='image', url=run.media_url('m', 'plate.jpg'), url_material='plate.jpg', mode='mosaic')),
        ('url_plain_png', dict(kind='image', url=run.media_url('m', 'plain.png'), url_material='plain.png'))])


async def _materials_flows(run, rec, kind, names, **extra):
    items = []
    for name in names:
        try:
            run.material(rec, name)
            items.append((name, dict(kind=kind, material=name, notify=False, **extra)))
        except Skip as reason:
            rec.obs[name] = {'skipped': str(reason)}
            rec.uncovered.append(str(reason))
    return await run.flows(rec, items)


async def img_04(run, rec):
    await _materials_flows(run, rec, 'image', ['exif6.jpg', 'cmyk.jpg', 'progressive.jpg', 'gray.png', 'rgba.png',
                                               'palette.png', 'tiny.png', 'narrow.png'])


async def img_05(run, rec):
    await _materials_flows(run, rec, 'image', ['px40m.png', 'px40m-over.png'])


async def img_06(run, rec):
    key = run.key(rec, 'image')
    first = await run.create_file(rec, kind='image', material='face.jpg', key=key)
    task_id = first['body']['id']
    inflight = await run.create_file(rec, kind='image', material='face.jpg', key=key)
    rec.obs['replay_inflight'] = dict(view=api_view(inflight), same_id=(inflight.get('body') or {}).get('id') == task_id)
    await run.trace([task_id])
    await run.finish_file(rec, 'original', dict(kind='image', material='face.jpg', key=key), first)
    after = await run.create_file(rec, kind='image', material='face.jpg', key=key)
    rec.obs['replay_terminal'] = dict(view=api_view(after), same_id=(after.get('body') or {}).get('id') == task_id)
    rec.obs['conflict_other_file'] = api_view(await run.create_file(rec, kind='image', material='plate.jpg', key=key))
    rec.obs['conflict_other_mode'] = api_view(await run.create_file(rec, kind='image', material='face.jpg', key=key, mode='mosaic'))
    if run.notes:
        other = await run.create_file(rec, kind='image', material='face.jpg', key=key, notify=False)
        rec.obs['same_key_without_target'] = dict(view=api_view(other), same_id=(other.get('body') or {}).get('id') == task_id)
        await asyncio.sleep(3)
        rec.obs['original_notify_count'] = len(run.notes.for_task(task_id))
    video_key = run.key(rec, 'video')
    video = await run.create_file(rec, kind='video', material='video.mp4', key=video_key)
    again = await run.create_file(rec, kind='video', material='video.mp4', key=video_key)
    rec.obs['video_replay'] = dict(view=api_view(again), same_id=(again.get('body') or {}).get('id') == video['body']['id'])
    rec.summary.append(f'处理中重放同 id={rec.obs["replay_inflight"]["same_id"]}，终态后同 id={rec.obs["replay_terminal"]["same_id"]}，'
                       f'换文件 {rec.obs["conflict_other_file"]["status"]}，换模式 {rec.obs["conflict_other_mode"]["status"]}')


async def img_07(run, rec):
    items = [(f'img{i:02d}', dict(kind='image', material='small-1.png')) for i in range(20)]
    created = [await run.create_file(rec, **kwargs) for _, kwargs in items]
    ids = [c['body']['id'] for c in created if c.get('status') == 202]
    max_processing, max_queued, ours_listed = 0, 0, []
    deadline = time.monotonic() + 600
    while time.monotonic() < deadline:
        listing = (await run.http.get('/v1/tasks')).json()
        current = [t for t in listing['current'] if t['id'] in ids]
        queued = [t for t in listing['queued'] if t['id'] in ids]
        max_processing = max(max_processing, sum(t['state'] == 'processing' for t in current))
        max_queued = max(max_queued, len(queued))
        ours_listed.append(len(current) + len(queued))
        if not current and not queued:
            break
        await asyncio.sleep(0.25)
    await run.trace(ids)
    views = await asyncio.gather(*(run.finish_file(rec, name, kwargs, c) for (name, kwargs), c in zip(items, created)))
    for name, _ in items:
        rec.obs.pop(name)
    rec.summary.clear()
    rec.obs['created_202'] = sum(c.get('status') == 202 for c in created)
    rec.obs['final_states'] = _count(v['final']['state'] for v in views if 'final' in v)
    rec.obs['final_sequences'] = _count(v['final']['sequence'] for v in views if 'final' in v)
    rec.obs['notify_counts'] = _count(v.get('notify', {}).get('count') for v in views if isinstance(v.get('notify'), dict))
    rec.obs['processing_within_slots'] = max_processing <= run.args.file_slots
    rec.obs['terminal_left_list'] = ours_listed[-1] == 0 if ours_listed else None
    rec.obs['info'] = dict(max_processing=max_processing, max_queued=max_queued)
    query = await run.call(rec, 'POST', '/v1/tasks/query', json_body={'task_ids': ids + [NIL]})
    body = query.get('body') or {}
    rec.obs['query'] = dict(status=query['status'], items=len(body.get('items', [])),
                            order_kept=[t['id'] for t in body.get('items', [])] == ids, missing=body.get('missing_ids'))
    rec.summary.append(f'终态 {rec.obs["final_states"]}，sequence {rec.obs["final_sequences"]}，同时处理≤槽位='
                       f'{rec.obs["processing_within_slots"]}，query items={rec.obs["query"]["items"]}')


async def img_08(run, rec):
    await run.flows(rec, [(f'corrupt{i}', dict(kind='image', material='corrupt.jpg')) for i in (1, 2)])
    await run.flows(rec, [(f'good_after{i}', dict(kind='image', material='face.jpg', notify=False)) for i in (1, 2)])


async def img_09(run, rec):
    await _materials_flows(run, rec, 'image', ['image.gif', 'image.bmp', 'image.webp', 'video.mp4'])


async def file_10(run, rec):
    run.material(rec, 'big.jpg')
    await run.flows(rec, [
        ('image_404', dict(kind='image', url=run.media_url('missing', 'a.jpg'))),
        ('video_404', dict(kind='video', url=run.media_url('missing', 'a.mp4'))),
        ('redirect_loopback', dict(kind='image', url=run.media_url('redirect-bad', 'a.jpg'))),
        ('image_over_limit', dict(kind='image', url=run.media_url('m', 'big.jpg')))])


async def _occupy(run, rec, count):
    created = [await run.create_file(rec, kind='video', material='long.mp4') for _ in range(count)]
    ids = [c['body']['id'] for c in created if c.get('status') == 202]
    await run.trace(ids, until=lambda b: (b['state'] == 'processing' and b['stats']['processed_frames'] > 0)
                    or b['state'] in TERMINAL, timeout=300)
    busy = all(run.last[i]['state'] == 'processing' for i in ids) and len(ids) == count
    return created, ids, busy


async def file_11(run, rec):
    long_created, long_ids, busy = await _occupy(run, rec, run.args.file_slots)
    if not busy:
        rec.preconditions.append('长视频未能同时占满全部 file-worker')
    queued = [(name, kwargs, await run.create_file(rec, **kwargs)) for name, kwargs in (
        ('queued_image', dict(kind='image', material='small-1.png')), ('queued_video', dict(kind='video', material='video.mp4')))]
    await asyncio.sleep(1)
    for name, kwargs, created in queued:
        task_id = created['body']['id']
        state_before = (await run.http.get(f'/v1/tasks/{task_id}')).json()['state']
        if state_before != 'queued':
            rec.preconditions.append(f'{name} 取消前已不是 queued')
        rec.obs[f'{name}.cancel'] = api_view(await run.patch(rec, task_id, 'cancelled'))
        rec.obs[f'{name}.cancel_again'] = api_view(await run.patch(rec, task_id, 'cancelled'))
    await run.trace([c['body']['id'] for _, _, c in queued])
    for item in queued:
        await run.finish_file(rec, *item)
    for index, (task_id, created) in enumerate(zip(long_ids, long_created)):
        t_patch = run.clock()
        rec.obs[f'long{index}.cancel'] = api_view(await run.patch(rec, task_id, 'cancelled'))
        await run.trace([task_id], timeout=120)
        t_end = run.reached(task_id, TERMINAL, after=t_patch)
        await run.finish_file(rec, f'long{index}', dict(kind='video', material='long.mp4'), created)
        rec.obs[f'long{index}']['time'] = {'cancel_latency_s': round(t_end - t_patch, 2) if t_end else None}


async def file_12(run, rec):
    created = await run.create_file(rec, kind='image', url=run.media_url('slow', 'face.jpg'), url_material='face.jpg')
    task_id = created['body']['id']
    await run.trace([task_id], until=lambda b: b['state'] != 'queued', timeout=60)
    if run.last[task_id]['state'] != 'processing':
        rec.preconditions.append('慢速下载任务未进入 processing')
    await asyncio.sleep(2)
    t_patch = run.clock()
    rec.obs['cancel'] = api_view(await run.patch(rec, task_id, 'cancelled'))
    await run.trace([task_id], timeout=120)
    t_end = run.reached(task_id, TERMINAL, after=t_patch)
    await run.finish_file(rec, 'slow_download', dict(kind='image'), created)
    rec.obs['slow_download']['time'] = {'cancel_latency_s': round(t_end - t_patch, 2) if t_end else None}


async def file_13(run, rec):
    delays = [0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5]

    async def one(delay):
        created = await run.create_file(rec, kind='image', material='face.jpg', notify=False)
        await asyncio.sleep(delay)
        patch = await run.patch(rec, created['body']['id'], 'cancelled')
        return created['body']['id'], patch
    results = await asyncio.gather(*(one(d) for d in delays))
    await run.trace([task_id for task_id, _ in results])
    outcomes, valid = [], True
    for task_id, patch in results:
        state = run.last[task_id]['state']
        code = ((patch.get('body') or {}).get('error') or {}).get('code')
        ok = (patch['status'] in (200, 202) and state == 'cancelled') or (patch['status'] == 409 and code == 'invalid_transition'
                                                                          and state == 'succeeded')
        valid &= ok
        outcomes.append(f'{patch["status"]}->{state}')
    rec.obs['invariants_hold'] = valid
    rec.obs['info'] = {'outcomes': outcomes}
    rec.summary.append(f'不变量成立={valid}；分布 {_count(outcomes)}')


async def file_14(run, rec):
    created, ids, busy = await _occupy(run, rec, 1)
    if not busy:
        rec.preconditions.append('长视频未进入 processing')
    t_kill = run.clock()
    await run.docker_act(rec, 'file-worker', 'kill')
    await run.docker_act(rec, 'file-worker', 'stop', t=0)  # 阻止重启策略在观察窗口内拉起
    await run.trace(ids, timeout=180)
    t_end = run.reached(ids[0], TERMINAL, after=t_kill)
    await run.finish_file(rec, 'killed', dict(kind='video', material='long.mp4'), created[0])
    rec.obs['killed']['time'] = {'loss_detected_s': round(t_end - t_kill, 1) if t_end else None}
    await asyncio.sleep(max(0, 25 - (run.clock() - t_kill)))
    rec.obs['create_without_worker'] = api_view(await run.create_file(rec, kind='image', material='small-1.png', notify=False))
    rec.obs['ready_without_worker'] = api_view(await run.call(rec, 'GET', '/health/ready'))
    await run.docker_act(rec, 'file-worker', 'start')
    rec.obs['info'] = {'ready_after_start_s': await run.wait_ready(rec)}
    await run.flows(rec, [('after_restart', dict(kind='image', material='face.jpg', notify=False))])
    rec.summary.append(f'无 worker 创建 {rec.obs["create_without_worker"]["status"]} '
                       f'{(rec.obs["create_without_worker"]["error"] or {}).get("code")}，就绪恢复 {rec.obs["info"]["ready_after_start_s"]}s')


async def file_15(run, rec):
    created, ids, busy = await _occupy(run, rec, 1)
    slow = await run.create_file(rec, kind='image', url=run.media_url('slow', 'face.jpg'), url_material='face.jpg')
    await run.trace([slow['body']['id']], until=lambda b: b['state'] != 'queued', timeout=60)
    if not busy or run.last[slow['body']['id']]['state'] != 'processing':
        rec.preconditions.append('在途任务未全部进入 processing')
    await run.docker_act(rec, 'file-worker', 'restart', t=60)
    await run.trace(ids + [slow['body']['id']], timeout=300)
    await run.finish_file(rec, 'video_inflight', dict(kind='video', material='long.mp4'), created[0])
    await run.finish_file(rec, 'download_inflight', dict(kind='image'), slow)
    rec.obs['info'] = {'ready_after_restart_s': await run.wait_ready(rec)}
    await run.flows(rec, [('after_restart', dict(kind='image', material='small-1.png', notify=False))])


async def vid_01(run, rec):
    flow = (await run.flows(rec, [('video', dict(kind='video', material='video.mp4'))]))['video']
    task_id = rec.created[0]
    rec.obs['stop_on_file'] = api_view(await run.patch(rec, task_id, 'stopped'))
    rec.obs['cancel_after_success'] = api_view(await run.patch(rec, task_id, 'cancelled'))
    rec.summary.append(f'帧数一致={flow.get("result", {}).get("frames_equal_input")}，PTS 一致={flow.get("result", {}).get("pts_equal_input")}')


async def vid_02(run, rec):
    await run.flows(rec, [('audio', dict(kind='video', material='audio.mp4', notify=False))])


async def vid_03(run, rec):
    await run.flows(rec, [('vfr', dict(kind='video', material='vfr.mp4', notify=False))])


async def vid_04(run, rec):
    await run.flows(rec, [
        ('url_mosaic', dict(kind='video', url=run.media_url('m', 'video.mp4'), url_material='video.mp4', mode='mosaic', notify=False)),
        ('interval3_flow', dict(kind='video', material='video.mp4', notify=False,
                                headers={'X-Detection-Interval': '3', 'X-Tracking-Mode': 'flow'})),
        ('interval3_template', dict(kind='video', material='video.mp4', notify=False,
                                    headers={'X-Detection-Interval': '3', 'X-Tracking-Mode': 'template'}))])


async def vid_05(run, rec):
    for name in ('res640.mp4', 'res1280.mp4', 'yuv444.mp4', 'video.mp4'):
        await _materials_flows(run, rec, 'video', [name])


async def vid_06(run, rec):
    created = [await run.create_file(rec, kind='video', material='video.mp4', notify=False) for _ in range(3)]
    ids = [c['body']['id'] for c in created]
    max_processing = 0

    async def watch():
        nonlocal max_processing
        while True:
            listing = (await run.http.get('/v1/tasks')).json()
            max_processing = max(max_processing, sum(t['id'] in ids and t['state'] == 'processing' for t in listing['current']))
            await asyncio.sleep(0.25)
    watcher = asyncio.create_task(watch())
    await run.trace(ids)
    watcher.cancel()
    for index, c in enumerate(created):
        await run.finish_file(rec, f'video{index}', dict(kind='video', material='video.mp4', notify=False), c)
    starts = sorted(run.reached(i, {'processing'}) or 0 for i in ids)
    ends = sorted(run.reached(i, TERMINAL) or 0 for i in ids)
    rec.obs['processing_within_slots'] = max_processing <= run.args.file_slots
    rec.obs['third_waited'] = starts[-1] >= ends[0] - 0.5 if run.args.file_slots == 2 else None
    rec.obs['info'] = {'max_processing': max_processing}
    rec.summary.append(f'同时处理≤槽位={rec.obs["processing_within_slots"]}，第三个等待={rec.obs["third_waited"]}')


async def vid_07(run, rec):
    await run.flows(rec, [('truncated', dict(kind='video', material='truncated.mp4')),
                          ('garbage', dict(kind='video', material='garbage.mp4'))])
    await run.flows(rec, [('good_after_corrupt', dict(kind='video', material='video.mp4', notify=False))])
    if not run.docker:
        rec.uncovered.append('处理中杀媒体子进程：未提供 Docker 套接字')
        return
    created, ids, busy = await _occupy(run, rec, 1)
    if not busy:
        rec.preconditions.append('长视频未进入 processing')
    killed = 0
    for cid in await run.docker.containers('file-worker'):
        code, out, _ = await run.docker.exec(cid, ['python', '-c', KILL_CHILD])
        killed += int(out.strip() or 0) if code == 0 and out.strip().isdigit() else 0
    rec.used_docker = True
    rec.obs['child_killed'] = killed >= 1
    await run.trace(ids, timeout=300)
    await run.finish_file(rec, 'child_killed_task', dict(kind='video', material='long.mp4'), created[0])
    rec.obs['ready_after_kill'] = (await run.http.get('/health/ready')).status_code
    await run.flows(rec, [('good_after_kill', dict(kind='video', material='video.mp4', notify=False))])


async def vid_08(run, rec):
    await _materials_flows(run, rec, 'video', ['clip.mkv', 'clip.mov', 'two-video.mp4', 'mp2-audio.mp4', 'wide.mp4',
                                               'long-duration.mp4', 'garbage.mp4'])


async def vid_09(run, rec):
    created, ids, busy = await _occupy(run, rec, 1)
    if not busy:
        rec.preconditions.append('长视频未进入 processing')
    t_patch = run.clock()
    rec.obs['cancel'] = api_view(await run.patch(rec, ids[0], 'cancelled'))
    await run.trace(ids, timeout=120)
    t_end = run.reached(ids[0], TERMINAL, after=t_patch)
    await run.finish_file(rec, 'cancelled', dict(kind='video', material='long.mp4'), created[0])
    rec.obs['cancelled']['time'] = {'cancel_latency_s': round(t_end - t_patch, 2) if t_end else None}
    await run.flows(rec, [(f'after{i}', dict(kind='video', material='video.mp4', notify=False)) for i in (1, 2)])


def _running(body):
    return bool(body) and body['state'] == 'running' and bool(body['ready'])


async def _probe(run, url, seconds):
    return await asyncio.to_thread(support.probe_rtsp, url, seconds)


def _probe_view(probe, source):
    view = {k: probe.get(k) for k in ('ok', 'error', 'video_codec', 'audio_codecs')}
    if probe.get('ok') and source.get('ok'):
        view['size_equals_source'] = (probe['width'], probe['height']) == (source['width'], source['height'])
    view['info'] = {'video_packets': probe.get('video_packets'), 'keyframes': probe.get('keyframes'),
                    'size': [probe.get('width'), probe.get('height')]}
    return view


async def str_01(run, rec):
    source_probe = await _probe(run, run.source(0), 4)
    rec.obs['source'] = {k: source_probe.get(k) for k in ('ok', 'video_codec', 'audio_codecs')}
    key = run.key(rec, 'stream')
    body = {'url': run.source(0)}
    created = await run.create_stream(rec, body, key=key)
    rec.obs['create'] = api_view(created)
    task_id = created['body']['id']
    replay = await run.create_stream(rec, body, key=key)
    rec.obs['replay'] = dict(view=api_view(replay), same_id=(replay.get('body') or {}).get('id') == task_id)
    rec.obs['conflict'] = api_view(await run.create_stream(rec, {**body, 'redaction_mode': 'mosaic'}, key=key))
    running = await run.stream_until(task_id, _running, 180)
    running = running or created['body']
    rec.obs['running'] = task_view(running)
    listing = (await run.http.get('/v1/tasks')).json()
    rec.obs['listed_as'] = 'current' if any(t['id'] == task_id for t in listing['current']) else (
        'queued' if any(t['id'] == task_id for t in listing['queued']) else None)
    rec.obs['playback_first'] = _probe_view(await _probe(run, running['playback_url'], 6), source_probe)
    rec.obs['playback_reconnect'] = _probe_view(await _probe(run, running['playback_url'], 4), source_probe)
    rec.obs['cancel_on_stream'] = api_view(await run.patch(rec, task_id, 'cancelled'))
    rec.obs['result_on_stream'] = api_view(await run.call(rec, 'GET', f'/v1/tasks/{task_id}/result'))
    await run.stream_finish(rec, 'lifecycle', task_id, created['t'])
    rec.obs['stop_again'] = api_view(await run.patch(rec, task_id, 'stopped'))
    rec.obs['playback_after_stop'] = _probe_view(await _probe(run, running['playback_url'], 3), source_probe)
    listing = (await run.http.get('/v1/tasks')).json()
    rec.obs['listed_after_stop'] = any(t['id'] == task_id for t in listing['current'] + listing['queued'])
    rec.summary.append(f'重放同 id={rec.obs["replay"]["same_id"]}，冲突 {rec.obs["conflict"]["status"]}；拉流 '
                       f'{rec.obs["playback_first"].get("video_codec")}，停止后可拉={rec.obs["playback_after_stop"]["ok"]}')


STREAM_VARIANTS = [
    ('interval1', {}, {'X-Detection-Interval': '1'}),
    ('interval3_template', {}, {'X-Detection-Interval': '3', 'X-Tracking-Mode': 'template'}),
    ('mosaic_bitrate', {'redaction_mode': 'mosaic', 'max_bitrate': 2000000}, {}),
    ('audio_off', {'audio_enabled': False}, {}),
]


async def str_02(run, rec):
    slots = run.args.stream_slots
    for start in range(0, len(STREAM_VARIANTS), slots):
        batch = STREAM_VARIANTS[start:start + slots]
        started = []
        for index, (name, extra, headers) in enumerate(batch):
            created = await run.create_stream(rec, {'url': run.source(start + index), **extra}, headers=headers, notify=False)
            rec.obs[f'{name}.create'] = api_view(created)
            started.append((name, created))
        for name, created in started:
            body = await run.stream_until(created['body']['id'], _running, 180)
            rec.obs[f'{name}.running'] = _running(body)
            rec.obs[f'{name}.playback'] = _probe_view(await _probe(run, created['body']['playback_url'], 4), {})
        for name, created in started:
            await run.stream_finish(rec, f'{name}.lifecycle', created['body']['id'], created['t'])
    created = [await run.create_stream(rec, {'url': run.source(i)}, notify=False) for i in range(slots + 2)]
    ids = [c['body']['id'] for c in created]
    await run.trace(ids, until=lambda b: _running(b) or b['state'] in TERMINAL, timeout=180)
    await asyncio.sleep(2)
    listing = (await run.http.get('/v1/tasks')).json()
    current = [t['id'] for t in listing['current'] if t['id'] in ids]
    queued = [t['id'] for t in listing['queued'] if t['id'] in ids]
    rec.obs['slots'] = dict(current=len(current), queued=len(queued))
    if queued:
        rec.obs['stop_queued'] = api_view(await run.patch(rec, queued[0], 'stopped'))
    if current:
        await run.patch(rec, current[0], 'stopped')
    rest = [i for i in queued[1:]]
    if rest:
        await run.trace(rest, until=lambda b: _running(b) or b['state'] in TERMINAL, timeout=180)
        rec.obs['taken_over'] = all(_running(run.last[i]) for i in rest)
    for c in created:
        if run.last.get(c['body']['id'], {}).get('state') not in TERMINAL:
            await run.patch(rec, c['body']['id'], 'stopped')
    await run.trace(ids, timeout=120)
    rec.obs['all_stopped'] = all(run.last[i]['state'] == 'stopped' for i in ids)
    rec.summary.append(f'槽位 {rec.obs["slots"]}，排队中停止 {rec.obs.get("stop_queued", {}).get("status")}，'
                       f'接管={rec.obs.get("taken_over")}，audio_off 音轨 {rec.obs.get("audio_off.playback", {}).get("audio_codecs")}')


def _retry_intervals(trace):
    """recovering 到下一次 connecting 的间隔（秒），只取前 4 个。"""
    out, since = [], None
    for snap in trace:
        if snap[1] == 'recovering' and since is None:
            since = snap[0]
        elif snap[1] == 'connecting' and since is not None:
            out.append(round(snap[0] - since, 1))
            since = None
    return out[:4]


async def str_03(run, rec):
    run.proxy.set('drop')
    created = await run.create_stream(rec, {'url': run.proxy_url(0)})
    task_id = created['body']['id']
    await run.hold(task_id, 45)
    rec.obs['time'] = {'retry_intervals_s': _retry_intervals(run.traces.get(task_id, []))}
    await run.stream_finish(rec, 'unreachable', task_id, created['t'])


async def str_04(run, rec):
    run.proxy.set('pass')
    created = await run.create_stream(rec, {'url': run.proxy_url(0)})
    task_id = created['body']['id']
    body = await run.stream_until(task_id, _running, 180)
    generation = (body.get('health') or {}).get('generation')
    await run.hold(task_id, 10)
    for phase, mode, outage in (('drop', 'drop', 15), ('stall', 'stall', 20)):
        seq_before = run.last[task_id]['sequence']
        t_cut = run.clock()
        run.proxy.set(mode)
        await run.stream_until(task_id, lambda b: b['state'] == 'recovering', 60)
        t_rec = run.reached(task_id, {'recovering'}, after=t_cut)
        await asyncio.sleep(max(0, outage - (run.clock() - t_cut)))
        run.proxy.set('pass')
        t_restore = run.clock()
        back = await run.stream_until(task_id, _running, 120)
        t_back = run.reached(task_id, {'running'}, after=t_restore)
        back = back or {}
        rec.obs[phase] = dict(recovered=_running(back), error_codes=sorted({s[5] for s in run.traces[task_id] if s[0] >= t_cut and s[5]}),
                              sequence_delta=back.get('sequence', seq_before) - seq_before,
                              generation_same=(back.get('health') or {}).get('generation') == generation,
                              time={'detect_s': round(t_rec - t_cut, 1) if t_rec else None},
                              info={'running_after_restore_s': round(t_back - t_restore, 1) if t_back else None})
        await run.hold(task_id, 8)
    await run.stream_finish(rec, 'lifecycle', task_id, created['t'])


async def str_05(run, rec):
    run.proxy.set('drop')
    publish = f'rtsp://{run.args.advertise_host}:{run.proxy.port}/compat-out'
    created = await run.create_stream(rec, {'url': run.source(0), 'publish_url': publish})
    rec.obs['create'] = api_view(created)
    task_id = created['body']['id']
    rec.obs['playback_is_publish'] = created['body'].get('playback_url') == publish
    await run.hold(task_id, 40)
    await run.stream_finish(rec, 'unreachable_publish', task_id, created['t'])


async def str_06(run, rec):
    created = await run.create_stream(rec, {'url': run.source(0)}, notify=False)
    task_id = created['body']['id']
    rec.obs['immediate.patch_status_allowed'] = (await run.patch(rec, task_id, 'stopped'))['status'] in (200, 202)
    await run.trace([task_id], timeout=120)
    rec.obs['immediate.final'] = run.last[task_id]['state']
    created = await run.create_stream(rec, {'url': run.source(0)}, notify=False)
    task_id = created['body']['id']
    await run.stream_until(task_id, lambda b: b['state'] != 'queued', 60)
    rec.obs['connecting.state_at_patch'] = run.last[task_id]['state']
    rec.obs['connecting.patch_status_allowed'] = (await run.patch(rec, task_id, 'stopped'))['status'] in (200, 202)
    await run.trace([task_id], timeout=120)
    await run.hold(task_id, 8)
    rec.obs['connecting.final'] = run.last[task_id]['state']
    rec.obs['info'] = {'traces': [run.traces.get(c, []) for c in rec.created]}
    rec.summary.append(f'立即停止→{rec.obs["immediate.final"]}；连接中停止→{rec.obs["connecting.final"]}')


async def str_07(run, rec):
    created = await run.create_stream(rec, {'url': run.source(0)})
    task_id = created['body']['id']
    body = await run.stream_until(task_id, _running, 180)
    rec.obs['generation_before'] = ((body or {}).get('health') or {}).get('generation')
    await run.hold(task_id, 6)
    t_restart = run.clock()
    await run.docker_act(rec, 'stream-worker', 'restart', t=60)
    back = await run.stream_until(task_id, lambda b: _running(b) and run.clock() > t_restart + 1, 400)
    rec.obs['after_restart'] = dict(running=_running(back), generation=((back or {}).get('health') or {}).get('generation'),
                                    states=sorted({s[1] for s in run.traces[task_id] if s[0] >= t_restart}),
                                    errors=sorted({s[5] for s in run.traces[task_id] if s[0] >= t_restart and s[5]}))
    rec.obs['info'] = {'ready_after_restart_s': await run.wait_ready(rec)}
    t_kill = run.clock()
    await run.docker_act(rec, 'stream-worker', 'kill')
    await run.docker_act(rec, 'stream-worker', 'stop', t=0)  # 阻止重启策略在观察窗口内拉起
    await run.stream_until(task_id, lambda b: b['state'] == 'recovering', 60)
    await asyncio.sleep(max(0, 25 - (run.clock() - t_kill)))
    rec.obs['create_without_worker'] = api_view(await run.create_stream(rec, {'url': run.source(0)}, notify=False))
    rec.obs['ready_without_worker'] = api_view(await run.call(rec, 'GET', '/health/ready'))
    rec.obs['stop_without_worker'] = api_view(await run.patch(rec, task_id, 'stopped'))
    await run.trace([task_id], timeout=120)
    rec.obs['stopped_without_worker'] = run.last[task_id]['state']
    await run.docker_act(rec, 'stream-worker', 'start')
    rec.obs['info']['ready_after_start_s'] = await run.wait_ready(rec)
    await run.hold(task_id, 10)
    rec.obs['not_revived'] = run.last[task_id]['state'] == 'stopped'
    await run.stream_finish(rec, 'killed_task', task_id, created['t'], stop=False)
    fresh = await run.create_stream(rec, {'url': run.source(0)}, notify=False)
    rec.obs['fresh_running'] = _running(await run.stream_until(fresh['body']['id'], _running, 300))
    await run.stream_finish(rec, 'fresh', fresh['body']['id'], fresh['t'])


async def str_08(run, rec):
    created = await run.create_stream(rec, {'url': run.source(0)}, notify=False)
    task_id = created['body']['id']
    await run.stream_until(task_id, _running, 180)
    await run.hold(task_id, 6)
    t_restart = run.clock()
    await run.docker_act(rec, 'mediamtx', 'restart', t=10)
    await run.hold(task_id, 20)
    body = await run.stream_until(task_id, _running, 120)
    rec.obs['after_restart'] = dict(running=_running(body),
                                    states=sorted({s[1] for s in run.traces[task_id] if s[0] >= t_restart}))
    rec.obs['playback'] = _probe_view(await _probe(run, (body or created['body'])['playback_url'], 4), {})
    await run.wait_ready(rec)
    await run.stream_finish(rec, 'lifecycle', task_id, created['t'])


async def str_09(run, rec):
    if run.args.long_seconds <= 0:
        raise Skip('未设置 --long-seconds')
    created = await run.create_stream(rec, {'url': run.source(0)}, notify=False)
    task_id = created['body']['id']
    await run.stream_until(task_id, _running, 180)
    await run.trace([task_id], until=lambda b: b['state'] in TERMINAL, timeout=run.args.long_seconds, interval=1)
    trace = run.traces[task_id]
    rec.obs['terminal_during_run'] = run.last[task_id]['state'] in TERMINAL
    rec.obs['info'] = {'recovering_count': sum(1 for s in trace if s[1] == 'recovering'), 'changes': len(trace)}
    await run.stream_finish(rec, 'long', task_id, created['t'])


async def ctl_01(run, rec):
    await run.docker_act(rec, 'reconciler', 'stop', t=10)
    await run.docker_act(rec, 'notifier', 'stop', t=10)
    created = await run.create_file(rec, kind='image', material='small-1.png')
    task_id = created['body']['id']
    await run.hold(task_id, 12)
    rec.obs['queued_without_reconciler'] = run.last[task_id]['state'] == 'queued'
    await run.docker_act(rec, 'reconciler', 'start')
    await run.trace([task_id], timeout=300)
    final = run.last[task_id]
    if run.notes:
        await asyncio.sleep(5)
        rec.obs['notify_while_notifier_stopped'] = len(run.notes.for_task(task_id))
    await run.docker_act(rec, 'notifier', 'start')
    await run.finish_file(rec, 'dispatch_after_reconciler', dict(kind='image', material='small-1.png'), created)
    await run.trace([task_id], timeout=5)
    rec.obs['no_rerun'] = (run.last[task_id]['sequence'], run.last[task_id]['stats']) == (final['sequence'], final['stats'])
    video = await run.create_file(rec, kind='video', material='video.mp4')
    await run.trace([video['body']['id']], until=lambda b: b['state'] != 'queued', timeout=60)
    await run.docker_act(rec, 'api', 'restart', t=10)
    rec.obs['info'] = {'api_ready_after_restart_s': await run.wait_ready(rec)}
    await run.trace([video['body']['id']], timeout=600)
    await run.finish_file(rec, 'video_across_api_restart', dict(kind='video', material='video.mp4'), video)
    rec.summary.append(f'无 reconciler 保持排队={rec.obs["queued_without_reconciler"]}，notifier 停止期间通知 '
                       f'{rec.obs.get("notify_while_notifier_stopped")} 条，未重跑={rec.obs["no_rerun"]}')


async def res_01(run, rec):
    listing = (await run.http.get('/v1/tasks')).json()
    ours = [t['id'] for t in listing['current'] + listing['queued'] if t['id'] in run.all_ids]
    rec.obs['our_tasks_still_active'] = len(ours)
    rec.obs['foreign_active'] = len(listing['current']) + len(listing['queued']) - len(ours)
    if run.redis:
        await asyncio.sleep(10)
        active = 0
        outstanding = 0
        for task_id in run.all_ids:
            active += await run.redis.sismember('vs:active:files', task_id) + await run.redis.sismember('vs:active:streams', task_id)
            outstanding += await run.redis.sismember('vs:notifications:outstanding', task_id)
        rec.obs['redis'] = dict(active=active, outstanding=outstanding)
    else:
        rec.uncovered.append('Redis 活跃集合/通知未清集合：未提供 VS_COMPAT_REDIS_URL')
    if run.docker:
        start = run.deployment.get('services', {})
        end = await run.service_facts()
        rec.obs['unexpected_restarts'] = {s: sum(end[s]['restart_counts']) - sum(start[s]['restart_counts'])
                                          for s in end if s in start}
        rec.obs['all_running'] = {s: all(v['running']) for s, v in end.items()}
        ids = await run.docker.containers('file-worker')
        if ids:
            code, out, _ = await run.docker.exec(ids[0], ['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader'])
            rec.obs['info'] = {'gpu_memory_used': out.strip() if code == 0 else None}
    rec.summary.append(f'本轮仍活跃 {rec.obs["our_tasks_still_active"]}，Redis {rec.obs.get("redis")}，'
                       f'意外重启 {rec.obs.get("unexpected_restarts")}')


RUNNERS = {'DEP-01': dep_01, 'API-01': api_01, 'API-02': api_02, 'IMG-01': img_01, 'IMG-02': img_02, 'IMG-03': img_03,
           'IMG-04': img_04, 'IMG-05': img_05, 'IMG-06': img_06, 'IMG-07': img_07, 'IMG-08': img_08, 'IMG-09': img_09,
           'FILE-10': file_10, 'FILE-11': file_11, 'FILE-12': file_12, 'FILE-13': file_13, 'FILE-14': file_14,
           'FILE-15': file_15, 'VID-01': vid_01, 'VID-02': vid_02, 'VID-03': vid_03, 'VID-04': vid_04, 'VID-05': vid_05,
           'VID-06': vid_06, 'VID-07': vid_07, 'VID-08': vid_08, 'VID-09': vid_09, 'STR-01': str_01, 'STR-02': str_02,
           'STR-03': str_03, 'STR-04': str_04, 'STR-05': str_05, 'STR-06': str_06, 'STR-07': str_07, 'STR-08': str_08,
           'STR-09': str_09, 'CTL-01': ctl_01, 'RES-01': res_01}


async def cleanup(run, rec):
    """用例隔离：停掉本用例遗留的活跃任务；动过容器则全部拉起并等就绪。"""
    if run.proxy:
        run.proxy.set('pass')
    if rec.used_docker:
        for service in SERVICES:
            await run.docker.act(service, 'start')
        await run.wait_ready(rec)
    for task_id in rec.created:
        try:
            body = (await run.http.get(f'/v1/tasks/{task_id}')).json()
            if body.get('state') not in TERMINAL:
                await run.http.patch(f'/v1/tasks/{task_id}',
                                     json={'desired_state': 'stopped' if body['kind'] == 'stream' else 'cancelled'})
        except (httpx.HTTPError, ValueError, KeyError):
            continue
    await run.trace(rec.created, timeout=120)


async def execute(args):
    run = Run(args)
    await run.start()
    results = dict(schema=1, cases={})
    try:
        run.deployment = await run.facts()
        results['deployment'] = run.deployment
        selected = [c for c in CASES if not args.case or c['id'] in args.case]
        for case in selected:
            rec = Recorder(case)
            missing = [need for need in case['needs'] if not run.has(need)]
            started = run.clock()
            print(f'[{run.clock():7.1f}s] {case["id"]} {case["title"]}', flush=True)
            if missing:
                results['cases'][case['id']] = dict(rec.dump(), status='skipped', reason=f'缺少运行条件：{missing}')
                continue
            try:
                listing = (await run.http.get('/v1/tasks')).json()
                if listing['current'] or listing['queued']:
                    rec.preconditions.append(f'用例开始时存在 {len(listing["current"]) + len(listing["queued"])} 个活跃任务')
            except (httpx.HTTPError, ValueError, KeyError) as error:
                rec.preconditions.append(f'用例开始时列表不可读：{type(error).__name__}')
            status, reason = 'ran', None
            try:
                await asyncio.wait_for(RUNNERS[case['id']](run, rec), args.case_timeout)
            except Skip as skip:
                status, reason = 'skipped', str(skip)
            except Exception as error:  # 记录后继续下一个用例
                status, reason = 'error', f'{type(error).__name__}: {error}'[:500]
            finally:
                await cleanup(run, rec)
            results['cases'][case['id']] = dict(rec.dump(), status=status, reason=reason,
                                                duration_s=round(run.clock() - started, 1))
        results['ended_at'] = datetime.now(timezone.utc).isoformat(timespec='seconds')
        if run.notes:
            mine = set(run.all_ids)
            results['notifications_foreign'] = sum(1 for m in run.notes.items if m['body'].get('task_id') not in mine)
    finally:
        literals = run.literals()
        await run.close()
    output = redact(results, literals)
    Path(args.out).write_text(json.dumps(output, ensure_ascii=False, indent=1), encoding='utf-8')
    return output
