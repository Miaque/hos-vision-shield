import asyncio

import httpx

from tests.compat import compare as cmp
from tests.compat.normalize import normalize, redact, redact_env
from tests.compat.runner import api_view, task_view, trace_view
from tests.compat.support import MediaServer, TcpProxy

ID_A = '3f1c2b9e-0d4a-4c1e-9b7a-1a2b3c4d5e6f'
ID_B = 'a0000000-0000-4000-8000-00000000000b'


def test_normalize_numbers_ids_by_first_appearance_and_hides_dynamic_values():
    left = normalize({'id': ID_A, 'location': f'/v1/tasks/{ID_A}', 'other': ID_B, 'created_at': '2026-12-14 10:00:01',
                      'key': 'compat-main-0a1b2c3d-IMG-01-face'})
    right = normalize({'id': ID_B, 'location': f'/v1/tasks/{ID_B}', 'other': ID_A, 'created_at': '2026-12-15 23:59:59',
                       'key': 'compat-lite-ffffffff-IMG-01-face'})
    assert left == right
    assert left['id'] == '<id1>' and left['created_at'] == '<ts>' and left['key'] == 'compat-<run>-IMG-01-face'


def test_normalize_keeps_malformed_timestamp_visible():
    assert normalize({'t': '2026/12/14 10:00'})['t'] == '2026/12/14 10:00'


def test_redact_removes_credentials_ips_and_given_literals():
    data = {'url': 'amqp://user:secret@mq.example:5672/', 'ip': 'rtsp://10.1.2.3:8554/redacted/x',
            'base': 'http://api.internal:8101/v1', 'version': '2.14.1', 'list': ['redis://:pw@h:6379/6']}
    out = redact(data, {'http://api.internal:8101': '<API>'})
    assert out == {'url': 'amqp://<cred>@mq.example:5672/', 'ip': 'rtsp://<ip>:8554/redacted/x', 'base': '<API>/v1',
                   'version': '2.14.1', 'list': ['redis://<cred>@h:6379/6']}
    assert 'secret' not in str(out) and 'pw@' not in str(out)


def test_redact_env_hashes_secret_values_but_keeps_difference_detectable():
    a = redact_env(['HLS_CDN_SECRET=abc', 'REDIS_URL=redis://:pw@10.0.0.1:6379/6', 'DEBUG=false'])
    b = redact_env(['HLS_CDN_SECRET=abd', 'REDIS_URL=redis://:other@10.0.0.1:6379/6', 'DEBUG=false'])
    assert a['HLS_CDN_SECRET'].startswith('redacted:') and a['HLS_CDN_SECRET'] != b['HLS_CDN_SECRET']
    assert a['REDIS_URL'] == b['REDIS_URL'] == 'redis://<cred>@<ip>:6379/6'


def test_rules_by_key_segment_and_time_tolerance():
    assert cmp.rule('first.result.mask.bytes') == 'mask'
    assert cmp.rule('first.final.info.elapsed_seconds') == 'info'
    assert cmp.rule('first.trace.time.dispatch_s') == 'time'
    assert cmp.rule('first.final.state') == 'exact'
    assert cmp.within(4.0, 1.0) and cmp.within(30.0, 20.0) and not cmp.within(30.0, 10.0)
    assert cmp.within([1, 2, 4], [1.2, 2.5, 3.9]) and not cmp.within([1, 2], [1, 2, 4])
    assert not cmp.within(None, 3.0) and not cmp.within(True, 1)


def _side(obs, **extra):
    return dict(status='ran', summary=['x'], obs=obs, inputs={'face.jpg': 'aa'}, preconditions=[], uncovered=[], **extra)


CASE = dict(id='IMG-01', title='t', area='image', scenario='normal', requires=['api'])


def test_compare_case_excludes_mask_lists_info_and_reports_exact_diffs():
    a = _side({'first': {'final': {'id': ID_A, 'state': 'succeeded', 'sequence': 3, 'info': {'elapsed_seconds': 1.0}},
                         'result': {'mask': {'bytes': 100}}, 'trace': {'time': {'dispatch_s': 1.0}}}})
    b = _side({'first': {'final': {'id': ID_B, 'state': 'failed', 'sequence': 3, 'info': {'elapsed_seconds': 0.2}},
                         'result': {'mask': {'bytes': 90}}, 'trace': {'time': {'dispatch_s': 4.5}}}})
    result = cmp.compare_case(CASE, a, b)
    assert result['verdict'] == '不一致'
    assert result['diffs'] == [('first.final.state', 'succeeded', 'failed')]
    assert result['masked'] == [('first.result.mask.bytes', 100, 90)]
    assert result['infos'] == [('first.final.info.elapsed_seconds', 1.0, 0.2)]
    assert result['compared'] == 4


def test_compare_case_missing_field_skip_error_inputs_and_preconditions():
    same = _side({'a': 1})
    assert cmp.compare_case(CASE, same, _side({'a': 1, 'b': 2}))['diffs'] == [('b', '<缺失>', 2)]
    assert cmp.compare_case(CASE, same, dict(status='skipped', reason='缺少运行条件'))['verdict'] == '未执行'
    assert cmp.compare_case(CASE, same, None)['verdict'] == '未执行'
    assert cmp.compare_case(CASE, same, dict(status='error', reason='Boom'))['verdict'] == '执行异常'
    other = _side({'a': 1})
    other['inputs'] = {'face.jpg': 'bb'}
    assert cmp.compare_case(CASE, same, other)['verdict'] == '输入不同'
    warned = _side({'a': 1})
    warned['preconditions'] = ['长视频未进入 processing']
    assert cmp.compare_case(CASE, same, warned)['verdict'] == '前提不满足'
    assert cmp.compare_case(CASE, same, _side({'a': 1}))['verdict'] == '一致'


def test_control_run_separates_main_variation_from_real_differences():
    main = _side({'s': {'stats_fields': ['a'], 'state': 'stopped'}, 'trace': {'time': {'retry_s': 1.0}}})
    lite = _side({'s': {'stats_fields': ['a', 'b'], 'state': 'failed'}, 'trace': {'time': {'retry_s': 20.0}}})
    control = _side({'s': {'stats_fields': ['a', 'b'], 'state': 'stopped'}, 'trace': {'time': {'retry_s': 18.0}}})
    result = cmp.compare_case(CASE, main, lite, control)
    assert result['diffs'] == [('s.state', 'stopped', 'failed')]
    assert result['unstable'] == [('s.stats_fields', ['a'], ['a', 'b'], ['a', 'b']),
                                  ('trace.time.retry_s', 1.0, 20.0, 18.0)]
    assert result['verdict'] == '不一致'
    lite['obs']['s']['state'] = 'stopped'
    assert cmp.compare_case(CASE, main, lite, control)['verdict'] == '一致（差异属 main 自身波动）'
    # 对照轮与 main 相同的字段、对照轮不可用时，差异照常计入
    assert cmp.compare_case(CASE, main, lite, main)['verdict'] == '不一致'
    assert cmp.compare_case(CASE, main, lite, dict(control, preconditions=['x']))['verdict'] == '不一致'
    assert cmp.compare_case(CASE, main, lite, dict(control, status='error'))['verdict'] == '不一致'
    report = cmp.compare(dict(cases={'IMG-01': main}), dict(cases={'IMG-01': lite}),
                         dict(cases={'IMG-01': control}, deployment={'deployed_commit': 'abc'}))
    text = cmp.render(report, control_name='main2.json')
    assert 'main 对照轮：`main2.json`' in text and 'main 自身波动（不计入不一致）' in text


def _deployment(backend, providers):
    env = {'DETECTION_BACKEND': backend, 'INFERENCE_DEVICE': 'cuda', 'DEBUG': 'false'}
    report = dict(backend=backend, **({'lite_providers': providers, 'lite_precision': 'fp16'} if backend == 'lite'
                                       else {'primary_face_providers': providers}))
    return dict(expect_backend=backend, deployed_commit='abc',
                services={'file-worker': dict(containers=2, image_name='i', env=env),
                          'stream-worker': dict(containers=3, image_name='i', env=env)},
                preflight={'file-worker': dict(exit=0, report=report)})


def test_backend_proof_requires_env_and_preflight_agreement():
    assert cmp.backend_proof(_deployment('lite', ['CUDAExecutionProvider'] * 2))[1]
    assert not cmp.backend_proof(_deployment('lite', ['CPUExecutionProvider', 'CUDAExecutionProvider']))[1]
    assert cmp.backend_proof(_deployment('quality_yolo', ['CUDAExecutionProvider']))[1]
    wrong = _deployment('quality_yolo', ['CUDAExecutionProvider'])
    wrong['expect_backend'] = 'lite'
    assert not cmp.backend_proof(wrong)[1]
    assert not cmp.backend_proof({'expect_backend': 'lite'})[1]


def test_config_diff_and_report_render_contains_required_sections():
    main = dict(deployment=_deployment('quality_yolo', ['CUDAExecutionProvider']),
                cases={'IMG-01': _side({'a': 1})})
    lite = dict(deployment=_deployment('lite', ['CUDAExecutionProvider'] * 2), cases={'IMG-01': _side({'a': 2})})
    report = cmp.compare(main, lite)
    assert ('file-worker', 'DETECTION_BACKEND', 'quality_yolo', 'lite') in report['config']
    text = cmp.render(report)
    assert '| 用例 | main 实际结果 | 启用 lite 后实际结果 | 是否一致 | 证据 |' in text
    assert '运行时后端证明' in text and '生效配置差异' in text and '未覆盖项' in text and '评审要求追溯' in text
    assert 'IMG-01' in text and '不一致' in text and 'NC-CAP' in text
    row = next(line for line in text.splitlines() if line.startswith('| API-01'))
    assert '未执行' in row


def test_task_and_trace_views_separate_semantics_from_timing():
    body = dict(id=ID_A, kind='video', state='succeeded', desired_state='run', ready=True, redaction_mode='solid', sequence=3,
                error=None, result_url=f'/v1/tasks/{ID_A}/result', playback_url=None, created_at='2026-12-14 10:00:00',
                updated_at='2026-12-14 10:00:05', health=None,
                stats=dict(processed_frames=297, dropped_frames=0, elapsed_seconds=4.2))
    view = task_view(body)
    assert view['processed_frames'] == 297 and view['info'] == {'elapsed_seconds': 4.2} and view['timestamps_ordered']
    cancelled = task_view(body | {'state': 'cancelled'})
    assert 'processed_frames' not in cancelled and cancelled['info']['processed_frames'] == 297
    trace = [[0.3, 'queued', 'run', False, 1, None, 0], [2.0, 'processing', 'run', False, 2, None, 10],
             [3.0, 'processing', 'run', False, 2, None, 40], [4.0, 'succeeded', 'run', True, 3, None, 297]]
    tv = trace_view(trace, 'video', 0.1)
    assert tv['path_valid'] and tv['progress_monotonic'] and tv['seq_monotonic'] and tv['final_sequence'] == 3
    assert tv['time'] == {'dispatch_s': 1.9}
    assert not trace_view([trace[3], trace[0]], 'video', 0)['path_valid']
    stream = trace_view([[1, 'connecting', 'run', False, 2, None], [3, 'recovering', 'run', False, 3, 'source_unreachable'],
                         [5, 'running', 'run', True, 5, None]], 'stream', 0)
    assert stream['states_visited'] == ['connecting', 'recovering', 'running']
    assert stream['errors_visited'] == ['source_unreachable']


def test_api_view_extracts_error_contract():
    view = api_view(dict(status=429, headers={'retry-after': '5', 'content-type': 'application/json'},
                         body={'error': {'code': 'capacity_exceeded', 'message': 'capacity exceeded'}}))
    assert view['error'] == {'code': 'capacity_exceeded', 'message': 'capacity exceeded'}
    assert view['retry_after'] == '5' and view['body_fields'] == ['error'] and view['task'] is None


async def test_media_server_serves_missing_and_redirect(tmp_path):
    (tmp_path / 'a.bin').write_bytes(b'abc' * 1000)
    server = MediaServer(tmp_path, 0)
    await server.start()
    try:
        async with httpx.AsyncClient(base_url=f'http://127.0.0.1:{server.port}', trust_env=False) as client:
            assert (await client.get('/m/a.bin')).content == b'abc' * 1000
            assert (await client.get('/missing/a.bin')).status_code == 404
            assert (await client.get('/m/../a.bin')).status_code == 404
            redirect = await client.get('/redirect-bad/x')
            assert redirect.status_code == 302 and redirect.headers['location'].startswith('http://127.0.0.1:9/')
    finally:
        await server.close()


async def test_tcp_proxy_pass_stall_and_drop():
    async def echo(reader, writer):
        while data := await reader.read(1024):
            writer.write(data)
            await writer.drain()
        writer.close()
    upstream = await asyncio.start_server(echo, '127.0.0.1', 0)
    proxy = TcpProxy('127.0.0.1', upstream.sockets[0].getsockname()[1], 0)
    await proxy.start()
    try:
        reader, writer = await asyncio.open_connection('127.0.0.1', proxy.port)
        writer.write(b'ping')
        assert await asyncio.wait_for(reader.read(4), 2) == b'ping'
        proxy.set('stall')
        writer.write(b'held')
        try:
            await asyncio.wait_for(reader.read(4), 0.3)
            raise AssertionError('stall should hold data')
        except asyncio.TimeoutError:
            pass
        proxy.set('pass')
        assert await asyncio.wait_for(reader.read(4), 2) == b'held'
        proxy.set('drop')
        assert await asyncio.wait_for(reader.read(4), 2) == b''
        reader2, _ = await asyncio.open_connection('127.0.0.1', proxy.port)
        assert await asyncio.wait_for(reader2.read(4), 2) == b''
    finally:
        await proxy.close()
        upstream.close()


def test_docker_control_refuses_non_test_projects():
    import pytest
    from tests.compat import support
    with pytest.raises(ValueError):
        support.Docker('/var/run/docker.sock', 'vision-shield')
    with pytest.raises(ValueError):
        support.Docker('/var/run/docker.sock', 'vision-shield-prod')
    assert support.Docker('/var/run/docker.sock', 'vision-shield-test').project == 'vision-shield-test'
