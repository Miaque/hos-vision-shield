"""比较两份运行结果并生成中文对照报告（纯函数）。

字段规则（按观测键的路径段判定，见 runner 模块说明）：
- mask：遮挡相关（结果字节数、文件摘要、像素摘要、是否与输入像素相同），明确排除并在报告中逐项列出两边取值；
- info：性能与分布（耗时、帧计数、轨迹、显存），只列出不判定；
- time：业务时序（派发、取消/停止生效、失联判定、通知到达、重试间隔），|差| ≤ max(5 秒, 50%) 视为一致；
- 其余：任务 id 按出现顺序编号、时间戳只留格式、本轮幂等键前缀统一后严格相等。
- 可选的 main 对照轮（同一 main 部署再跑一轮）：某字段 main 两轮取值不同，且 lite 的取值等于对照轮取值（time 字段按上面的容差），
  记为“main 自身波动”，单独列出、不计入不一致。对照轮该用例未正常执行、输入不同或前提未满足时不使用。
"""
from tests.compat.catalogue import CASES, NOT_COVERED, REQUIREMENTS
from tests.compat.normalize import normalize

TIME_ABS, TIME_REL = 5.0, 0.5
SEGMENTS = {'mask': 'mask', 'info': 'info', 'time': 'time'}
MISSING = '<缺失>'


def flatten(obj, prefix=''):
    if isinstance(obj, dict) and obj:
        out = {}
        for key, value in obj.items():
            out.update(flatten(value, f'{prefix}.{key}' if prefix else str(key)))
        return out
    return {prefix: obj}


def rule(key):
    for segment in key.split('.'):
        if segment in SEGMENTS:
            return SEGMENTS[segment]
    return 'exact'


def within(a, b):
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(within(x, y) for x, y in zip(a, b))
    numbers = (int, float)
    if isinstance(a, numbers) and isinstance(b, numbers) and not isinstance(a, bool) and not isinstance(b, bool):
        return abs(a - b) <= max(TIME_ABS, TIME_REL * max(abs(a), abs(b)))
    return type(a) is type(b) and a == b


def same(kind, a, b):
    return within(a, b) if kind == 'time' else a == b


def compare_case(case, a, b, control=None):
    result = dict(id=case['id'], title=case['title'], area=case['area'], scenario=case['scenario'],
                  requires=case['requires'], main=normalize((a or {}).get('summary', [])),
                  lite=normalize((b or {}).get('summary', [])), diffs=[], unstable=[], masked=[], infos=[], compared=0,
                  notes=[])
    for label, side in (('main', a), ('lite', b)):
        if side is None:
            result['notes'].append(f'{label} 无该用例结果')
        elif side.get('status') == 'skipped':
            result['notes'].append(f'{label} 未执行：{side.get("reason")}')
        elif side.get('status') == 'error':
            result['notes'].append(f'{label} 执行异常：{side.get("reason")}')
    if result['notes']:
        statuses = {(side or {}).get('status') for side in (a, b)}
        result['verdict'] = '执行异常' if 'error' in statuses else '未执行'
        return result
    if a.get('inputs') != b.get('inputs'):
        result['notes'].append('两边输入素材摘要不同')
        result['verdict'] = '输入不同'
        return result
    left, right = flatten(normalize(a.get('obs', {}))), flatten(normalize(b.get('obs', {})))
    usable = (control is not None and control.get('status') not in ('skipped', 'error')
              and control.get('inputs') == a.get('inputs') and not control.get('preconditions'))
    third = flatten(normalize(control.get('obs', {}))) if usable else None
    for key in sorted(set(left) | set(right)):
        va, vb = left.get(key, MISSING), right.get(key, MISSING)
        kind = rule(key)
        if kind == 'mask':
            result['masked'].append((key, va, vb))
        elif kind == 'info':
            result['infos'].append((key, va, vb))
        else:
            result['compared'] += 1
            if not same(kind, va, vb):
                vc = third.get(key, MISSING) if third is not None else None
                if third is not None and not same(kind, va, vc) and same(kind, vb, vc):
                    result['unstable'].append((key, va, vb, vc))
                else:
                    result['diffs'].append((key, va, vb))
    for label, side in (('main', a), ('lite', b)):
        result['notes'] += [f'{label} 前提未满足：{text}' for text in side.get('preconditions', [])]
    if any('前提' in n for n in result['notes']):
        result['verdict'] = '前提不满足'
    elif result['diffs']:
        result['verdict'] = '不一致'
    else:
        result['verdict'] = '一致（差异属 main 自身波动）' if result['unstable'] else '一致'
    return result


def backend_proof(deployment):
    """worker 容器环境与容器内预检都指向期望后端才算证明成立。"""
    expected = deployment.get('expect_backend')
    services = deployment.get('services') or {}
    checks = []
    for service in ('file-worker', 'stream-worker'):
        env = (services.get(service) or {}).get('env', {})
        checks.append((f'{service} 环境 DETECTION_BACKEND', env.get('DETECTION_BACKEND'), env.get('DETECTION_BACKEND') == expected))
        checks.append((f'{service} 环境 INFERENCE_DEVICE', env.get('INFERENCE_DEVICE'), env.get('INFERENCE_DEVICE') == 'cuda'))
        checks.append((f'{service} 环境 DEBUG', env.get('DEBUG'), str(env.get('DEBUG')).lower() == 'false'))
    preflight = deployment.get('preflight') or {}
    for service, value in sorted(preflight.items()):
        report = value.get('report') or {}
        checks.append((f'{service} 容器内预检 backend', report.get('backend'),
                       value.get('exit') == 0 and report.get('backend') == expected))
        if expected == 'lite':
            providers = report.get('lite_providers')
            checks.append((f'{service} 预检 lite_providers / lite_precision', f'{providers} / {report.get("lite_precision")}',
                           providers == ['CUDAExecutionProvider'] * 2))
        else:
            checks.append((f'{service} 预检 primary_face_providers', report.get('primary_face_providers'),
                           report.get('primary_face_providers') == ['CUDAExecutionProvider']))
    passed = bool(services) and bool(preflight) and all(ok for _, _, ok in checks)
    return checks, passed


def config_diff(a, b):
    sa, sb = a.get('services') or {}, b.get('services') or {}
    rows = []
    for service in sorted(set(sa) | set(sb)):
        ea, eb = (sa.get(service) or {}), (sb.get(service) or {})
        for field in ('containers', 'image_name'):
            if ea.get(field) != eb.get(field):
                rows.append((service, f'[{field}]', ea.get(field, MISSING), eb.get(field, MISSING)))
        env_a, env_b = ea.get('env', {}), eb.get('env', {})
        for key in sorted(set(env_a) | set(env_b)):
            if env_a.get(key) != env_b.get(key):
                rows.append((service, key, env_a.get(key, MISSING), env_b.get(key, MISSING)))
    return rows


def consistent(verdict):
    return verdict.startswith('一致')


def compare(main, lite, control=None):
    cases = [compare_case(case, main.get('cases', {}).get(case['id']), lite.get('cases', {}).get(case['id']),
                          control.get('cases', {}).get(case['id']) if control else None) for case in CASES]
    return dict(main=main.get('deployment', {}), lite=lite.get('deployment', {}), cases=cases,
                control=dict(deployed_commit=control.get('deployment', {}).get('deployed_commit'),
                             started_at=control.get('deployment', {}).get('started_at')) if control else None,
                config=config_diff(main.get('deployment', {}), lite.get('deployment', {})),
                main_meta=dict(ended_at=main.get('ended_at'), foreign=main.get('notifications_foreign')),
                lite_meta=dict(ended_at=lite.get('ended_at'), foreign=lite.get('notifications_foreign')),
                uncovered_runtime=sorted({f'{case["id"]}：{text}' for label in ('main', 'lite')
                                          for case_id, case in (main if label == 'main' else lite).get('cases', {}).items()
                                          for text in case.get('uncovered', [])}))


def cell(value, limit=300):
    text = value if isinstance(value, str) else repr(value)
    text = text if len(text) <= limit else text[:limit] + '…'
    return text.replace('|', '\\|').replace('\n', '<br>')


def render(report, main_name='main.json', lite_name='lite.json', control_name=None):
    main, lite = report['main'], report['lite']
    verdicts = {}
    for case in report['cases']:
        verdicts[case['verdict']] = verdicts.get(case['verdict'], 0) + 1
    lines = ['# main 与 DETECTION_BACKEND=lite 业务兼容回归报告', '',
             f'用例 {len(report["cases"])} 个，结论分布：' + '，'.join(f'{k} {v}' for k, v in sorted(verdicts.items())) + '。',
             '遮挡框/像素/字节允许不同，不参与判定，见第 4 节；动态值按含义比较，规则见第 4 节开头。',
             (f'main 对照轮：`{control_name}`（提交 {report["control"]["deployed_commit"]}，开始 {report["control"]["started_at"]}），'
              '用来识别 main 自己两次运行就不同的字段。' if report.get('control') else '未提供 main 对照轮。'), '',
             '## 1. 部署事实', '', '| 项 | main | lite |', '|---|---|---|']
    for title, key in (('部署提交 SHA', 'deployed_commit'), ('部署分支/引用', 'deployed_ref'), ('回归工具提交 SHA', 'harness_commit'),
                       ('期望后端', 'expect_backend'), ('API 地址（脱敏）', 'base_url'), ('开始时间(UTC)', 'started_at'),
                       ('素材清单 sha256', 'materials_manifest_sha256'), ('可选证据通道', 'options')):
        lines.append(f'| {title} | {cell(main.get(key))} | {cell(lite.get(key))} |')
    lines.append(f'| 结束时间(UTC) | {cell(report["main_meta"]["ended_at"])} | {cell(report["lite_meta"]["ended_at"])} |')
    lines.append(f'| 队列中非本轮通知条数 | {cell(report["main_meta"]["foreign"])} | {cell(report["lite_meta"]["foreign"])} |')
    lines.append(f'| 健康接口 | {cell(main.get("health"))} | {cell(lite.get("health"))} |')
    if main.get('materials_manifest_sha256') != lite.get('materials_manifest_sha256'):
        lines += ['', '**警告：两轮素材清单不同，输入材料不一致。**']
    lines += ['', '### 1.1 运行时后端证明', '']
    for label, deployment in (('main', main), ('lite', lite)):
        checks, passed = backend_proof(deployment)
        lines += [f'**{label}：{"成立" if passed else "不成立或证据不足"}**（期望 {deployment.get("expect_backend")}）', '',
                  '| 检查项 | 实际值 | 通过 |', '|---|---|---|']
        lines += [f'| {cell(name)} | {cell(value)} | {"是" if ok else "否"} |' for name, value, ok in checks] or ['| 无 Docker 证据 | - | 否 |']
        lines.append('')
    lines += ['### 1.2 生效配置差异（容器环境变量，口令类只比摘要）', '']
    if report['config']:
        lines += ['| 服务 | 变量 | main | lite |', '|---|---|---|---|']
        lines += [f'| {s} | {cell(k)} | {cell(a)} | {cell(b)} |' for s, k, a, b in report['config']]
    else:
        lines.append('无差异或未采集（缺 Docker 证据时为空）。')
    lines += ['', '## 2. 用例对照表', '', '| 用例 | main 实际结果 | 启用 lite 后实际结果 | 是否一致 | 证据 |', '|---|---|---|---|---|']
    for case in report['cases']:
        evidence = (f'`{main_name}` / `{lite_name}` → cases["{case["id"]}"]；比较 {case["compared"]} 项，差异 {len(case["diffs"])} 项，'
                    + (f'main 自身波动 {len(case["unstable"])} 项，' if case['unstable'] else '') +
                    f'遮挡相关排除 {len(case["masked"])} 项' + (f'；{"；".join(case["notes"])}' if case['notes'] else ''))
        lines.append(f'| {case["id"]} {cell(case["title"])}（{case["area"]}/{case["scenario"]}） | '
                     f'{cell("；".join(case["main"]) or "-", 600)} | {cell("；".join(case["lite"]) or "-", 600)} | '
                     f'{case["verdict"]} | {cell(evidence, 600)} |')
    lines += ['', '## 3. 差异与执行问题明细', '']
    problems = [case for case in report['cases'] if case['diffs'] or case['unstable'] or case['verdict'] != '一致']
    if not problems:
        lines.append('无。')
    for case in problems:
        lines += [f'### {case["id"]} {case["title"]}：{case["verdict"]}', '']
        lines += [f'- {cell(note)}' for note in case['notes']]
        if case['diffs']:
            lines += ['', '| 字段 | main | lite |', '|---|---|---|']
            lines += [f'| {cell(k)} | {cell(a)} | {cell(b)} |' for k, a, b in case['diffs']]
        if case['unstable']:
            lines += ['', 'main 自身波动（不计入不一致）：', '', '| 字段 | main | lite | main 对照轮 |', '|---|---|---|---|']
            lines += [f'| {cell(k)} | {cell(a)} | {cell(b)} | {cell(c)} |' for k, a, b, c in case['unstable']]
        lines.append('')
    lines += ['## 4. 按含义比较与排除的字段', '',
              '- 任务 id：按在观测中出现的顺序编号为 `<idN>` 后比较；时间戳 `YYYY-MM-DD HH:MM:SS` 只校验格式（替换为 `<ts>`），'
              '另以 timestamps_ordered 校验 created_at ≤ updated_at；幂等键本轮前缀统一为 `compat-<run>`。',
              f'- time.* 业务时序：|main−lite| ≤ max({TIME_ABS:g} 秒, {int(TIME_REL * 100)}%) 视为一致，列表逐项比较且长度须相同。',
              '- info.*：耗时、实时流帧计数、状态轨迹、显存、竞态结果分布，只列出两边实测值，不判定。',
              '- mask.*（遮挡相关，明确排除）：结果文件字节数与 sha256、解码像素摘要、无目标图输出是否等于输入；两边取值逐项列出如下。', '']
    for case in report['cases']:
        if case['masked']:
            lines += [f'**{case["id"]}**', '', '| 字段 | main | lite |', '|---|---|---|']
            lines += [f'| {cell(k)} | {cell(a, 80)} | {cell(b, 80)} |' for k, a, b in case['masked']]
            lines.append('')
    lines += ['### 4.1 信息字段（不判定）', '']
    for case in report['cases']:
        if case['infos']:
            lines += [f'<details><summary>{case["id"]}（{len(case["infos"])} 项）</summary>', '', '| 字段 | main | lite |', '|---|---|---|']
            lines += [f'| {cell(k)} | {cell(a, 200)} | {cell(b, 200)} |' for k, a, b in case['infos']]
            lines += ['', '</details>', '']
    lines += ['## 5. 评审要求追溯', '', '| 要求 | 用例 | 结论 |', '|---|---|---|']
    for tag, text in REQUIREMENTS.items():
        related = [case for case in report['cases'] if tag in case['requires']]
        ran = [case for case in related if case['verdict'] not in ('未执行', '执行异常')]
        if not ran:
            status = '未覆盖（相关用例均未执行）'
        elif all(consistent(case['verdict']) for case in ran):
            status = '已执行且一致' + ('（部分用例未执行）' if len(ran) < len(related) else '')
        else:
            status = '存在不一致或前提问题：' + '、'.join(case['id'] for case in ran if not consistent(case['verdict']))
        lines.append(f'| {text} | {"、".join(case["id"] for case in related)} | {status} |')
    lines += ['', '## 6. 未覆盖项', '', '### 6.1 设计上不覆盖（原因）', '', '| 编号 | 内容 | 原因 | 合并的候选用例 |', '|---|---|---|---|']
    lines += [f'| {item["id"]} | {cell(item["title"])} | {cell(item["reason"])} | {"、".join(item["merged_from"])} |' for item in NOT_COVERED]
    lines += ['', '### 6.2 本轮运行时未执行或部分未覆盖', '']
    skipped = [f'- {case["id"]}：{"；".join(case["notes"])}' for case in report['cases'] if case['verdict'] in ('未执行', '执行异常')]
    lines += skipped + [f'- {cell(text)}' for text in report['uncovered_runtime']] or ['无。']
    return '\n'.join(lines) + '\n'
