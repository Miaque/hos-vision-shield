"""命令行：materials 生成素材，run 对一个部署执行用例，compare 生成对照报告，list 列出目录。

地址与凭据只从参数或环境变量读取：VS_COMPAT_BASE_URL、VS_COMPAT_ADVERTISE_HOST、VS_COMPAT_RTSP_SOURCES（逗号分隔）、
VS_COMPAT_AMQP_URL、VS_COMPAT_AMQP_TARGET、VS_COMPAT_REDIS_URL、VS_COMPAT_MEDIA_DIR；保存的证据会脱敏。
"""
import argparse
import asyncio
import json
import os
import re
import sys
from pathlib import Path


def env_list(name):
    return [item for item in os.environ.get(name, '').split(',') if item]


def parser():
    root = argparse.ArgumentParser(prog='python -m tests.compat')
    commands = root.add_subparsers(dest='command', required=True)
    materials = commands.add_parser('materials', help='从 samples/ 生成两轮共用的输入素材')
    materials.add_argument('--samples', default='samples')
    materials.add_argument('--out', required=True)
    run = commands.add_parser('run', help='对一个已部署实例执行用例')
    run.add_argument('--base-url', default=os.environ.get('VS_COMPAT_BASE_URL'))
    run.add_argument('--label', required=True, help='轮次标签，如 main 或 lite（字母数字下划线）')
    run.add_argument('--out', required=True)
    run.add_argument('--case', action='append', help='只跑指定用例，可重复')
    run.add_argument('--materials', required=True)
    run.add_argument('--advertise-host', default=os.environ.get('VS_COMPAT_ADVERTISE_HOST'),
                     help='worker 访问本工具素材服务/RTSP 代理用的主机名或 IP（须在 SOURCE_ALLOWLIST 内）')
    run.add_argument('--media-port', type=int, default=18080)
    run.add_argument('--proxy-port', type=int, default=18554)
    run.add_argument('--rtsp-source', action='append', default=env_list('VS_COMPAT_RTSP_SOURCES') or None)
    run.add_argument('--amqp-target', default=os.environ.get('VS_COMPAT_AMQP_TARGET'))
    run.add_argument('--docker-socket', default=None, help='Docker Engine 套接字路径，如 /var/run/docker.sock')
    run.add_argument('--compose-project', default=None, help='compose 项目名，如 vision-shield-test')
    run.add_argument('--media-dir', default=os.environ.get('VS_COMPAT_MEDIA_DIR'), help='可选：只读挂载的 MEDIA_DIR')
    run.add_argument('--deployed-commit', default='unknown')
    run.add_argument('--deployed-ref', default='unknown')
    run.add_argument('--harness-commit', default='unknown')
    run.add_argument('--expect-backend', default=None, help='默认 label=lite 时为 lite，否则 quality_yolo')
    run.add_argument('--file-slots', type=int, default=2)
    run.add_argument('--stream-slots', type=int, default=3)
    run.add_argument('--long-seconds', type=int, default=0)
    run.add_argument('--case-timeout', type=int, default=1500)
    run.add_argument('--no-preflight-exec', dest='preflight_exec', action='store_false')
    compare = commands.add_parser('compare', help='比较两份结果并输出中文报告')
    compare.add_argument('main')
    compare.add_argument('lite')
    compare.add_argument('--out', required=True)
    compare.add_argument('--control', help='同一 main 部署的另一轮结果，用来识别 main 自身波动的字段')
    commands.add_parser('list', help='列出用例目录与未覆盖项')
    return root


def main(argv=None):
    args = parser().parse_args(argv)
    if args.command == 'materials':
        from tests.compat.support import make_materials
        manifest = make_materials(args.samples, args.out)
        missing = {k: v['reason'] for k, v in manifest.items() if v['status'] != 'ok'}
        print(json.dumps(dict(generated=len(manifest) - len(missing), missing=missing), ensure_ascii=False, indent=1))
        return 0
    if args.command == 'list':
        from tests.compat.catalogue import CASES, NOT_COVERED
        for case in CASES:
            print(f'{case["id"]:8} {case["area"]:6} {case["scenario"]:9} {case["title"]}  needs={case["needs"]}')
        for item in NOT_COVERED:
            print(f'{item["id"]:12} 未覆盖  {item["title"]}')
        return 0
    if args.command == 'compare':
        from tests.compat.compare import compare, render
        main_result = json.loads(Path(args.main).read_text(encoding='utf-8'))
        lite_result = json.loads(Path(args.lite).read_text(encoding='utf-8'))
        control = json.loads(Path(args.control).read_text(encoding='utf-8')) if args.control else None
        Path(args.out).write_text(render(compare(main_result, lite_result, control), Path(args.main).name, Path(args.lite).name,
                                         Path(args.control).name if args.control else None), encoding='utf-8')
        print(args.out)
        return 0
    if not args.base_url or not args.advertise_host:
        print('需要 --base-url 与 --advertise-host（或对应环境变量）', file=sys.stderr)
        return 2
    if not re.fullmatch(r'[A-Za-z0-9_]+', args.label):
        print('--label 只能含字母、数字、下划线', file=sys.stderr)
        return 2
    args.base_url = args.base_url.rstrip('/')
    args.expect_backend = args.expect_backend or ('lite' if args.label == 'lite' else 'quality_yolo')
    args.amqp_url = os.environ.get('VS_COMPAT_AMQP_URL')
    args.redis_url = os.environ.get('VS_COMPAT_REDIS_URL')
    from tests.compat.runner import execute
    result = asyncio.run(execute(args))
    counts = {}
    for case in result['cases'].values():
        counts[case['status']] = counts.get(case['status'], 0) + 1
    print(json.dumps(dict(out=args.out, cases=counts), ensure_ascii=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
