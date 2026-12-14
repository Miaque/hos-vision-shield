"""证据脱敏与动态值归一（纯函数，供运行器保存前和比较器比较前使用）。"""
import hashlib
import json
import re

UUID_RE = re.compile(r'[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}')
TS_RE = re.compile(r'\b\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\b')
NONCE_RE = re.compile(r'compat-[A-Za-z0-9_]+-[0-9a-f]{8}')
IPV4_RE = re.compile(r'(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])')
CRED_RE = re.compile(r'([A-Za-z][A-Za-z0-9+.-]*://)[^/@\s]+@')
SECRET_KEY_RE = re.compile(r'SECRET|PASSWORD|PASSWD|TOKEN|_PASS$|CREDENTIAL', re.I)


def _walk(obj, fn):
    if isinstance(obj, dict):
        return {fn(k) if isinstance(k, str) else k: _walk(v, fn) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_walk(v, fn) for v in obj]
    return fn(obj) if isinstance(obj, str) else obj


def redact(obj, literals=None):
    """去掉 URL 凭据、IPv4 和调用方给出的地址字面量（如 base URL、AMQP/Redis 地址）。"""
    pairs = sorted(((k, v) for k, v in (literals or {}).items() if k), key=lambda item: -len(item[0]))

    def scrub(text):
        for literal, tag in pairs:
            text = text.replace(literal, tag)
        return IPV4_RE.sub('<ip>', CRED_RE.sub(r'\1<cred>@', text))
    return _walk(obj, scrub)


def redact_env(items, literals=None):
    """容器环境 K=V 列表转字典；口令类只留短摘要，便于比较两边是否相同。"""
    env = {}
    for item in items or []:
        key, _, value = item.partition('=')
        if SECRET_KEY_RE.search(key) and value:
            value = 'redacted:' + hashlib.sha256(value.encode()).hexdigest()[:8]
        env[key] = value
    return redact(env, literals)


def normalize(obj):
    """按含义归一：任务 id 按出现顺序编号，时间戳只留格式，本轮幂等键前缀统一。"""
    text = json.dumps(obj, sort_keys=True, ensure_ascii=False)
    ids = {}

    def number(match):
        value = match.group(0).lower()
        ids.setdefault(value, f'<id{len(ids) + 1}>')
        return ids[value]
    text = UUID_RE.sub(number, text)
    text = TS_RE.sub('<ts>', text)
    text = NONCE_RE.sub('compat-<run>', text)
    return json.loads(text)
