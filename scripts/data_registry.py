#!/usr/bin/env python3
"""Data Registry のファイルの対応 (docs/reference/data-registry.yaml) を扱う。

使い方:
  python3 scripts/data_registry.py check [--id ID ...] [--reg YAML]  # 全行 (か指定の行) の在処と hash を照合。食い違えば exit 1
  python3 scripts/data_registry.py add ID PATH --kind K --section §N --made-by '...' --prop PROP-NNN [--glob PAT] [--mode sha256|exists] [--frozen]
  python3 scripts/data_registry.py refresh ID --prop PROP-NNN --why '...'   # 意図して作り直した後に hash を取り直す (履歴に 1 行)
  python3 scripts/data_registry.py where PATH                  # その path を含む行を出す

照合の型 (mode):
  sha256  … ファイルなら sha256、ディレクトリなら中の全ファイル (glob があればそれだけ) の (相対 path, sha256) を並べた sha256
  exists  … 在るかだけ (外部 DB など大きすぎて hash を取らないもの)
hash は (path, size, mtime) で data/processed/.registry_cache.json に覚え、変わったファイルだけ計算し直す。
"""
import argparse
import datetime
import fnmatch
import hashlib
import json
import os
import sys

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REG = os.path.join(ROOT, 'docs/reference/data-registry.yaml')
CACHE = os.path.join(ROOT, 'data/processed/.registry_cache.json')
KINDS = ('source', 'derived', 'split', 'eval', 'weights', 'bundle', 'external')


def _load(path=None):
    with open(path or REG) as f:
        return yaml.safe_load(f)


def _save(reg):
    with open(REG, 'w') as f:
        f.write('# Data Registry のファイルの対応 (機械用)。説明は data-registry.md、更新は scripts/data_registry.py add / refresh で (手で hash を書かない)\n')
        yaml.safe_dump(reg, f, allow_unicode=True, sort_keys=False, width=200)


def _cache():
    try:
        with open(CACHE) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def _file_sha(p, cache):
    st = os.stat(p)
    k = f'{os.path.realpath(p)}|{st.st_size}|{int(st.st_mtime)}'
    if k not in cache:
        h = hashlib.sha256()
        with open(p, 'rb') as f:
            for b in iter(lambda: f.read(1 << 22), b''):
                h.update(b)
        cache[k] = h.hexdigest()
    return cache[k]


def digest(path, glob=None, cache=None):
    """path の hash と、中のファイルの数。在らなければ (None, 0)。"""
    cache = {} if cache is None else cache
    full = os.path.join(ROOT, path)
    if os.path.isfile(full):
        return _file_sha(full, cache), 1
    if not os.path.isdir(full):
        return None, 0
    items = []
    for d, _, fs in os.walk(full, followlinks=True):
        for fn in fs:
            rel = os.path.relpath(os.path.join(d, fn), full)
            if glob and not fnmatch.fnmatch(rel, glob):
                continue
            items.append((rel, _file_sha(os.path.join(d, fn), cache)))
    items.sort()
    if not items:
        return None, 0
    return hashlib.sha256('\n'.join(f'{r} {s}' for r, s in items).encode()).hexdigest(), len(items)


def check(ids=None, reg_path=None):
    reg, cache, bad = _load(reg_path), _cache(), []
    for e in reg['files']:
        if ids and e['id'] not in ids:
            continue
        mode = e.get('mode', 'sha256')
        full = os.path.join(ROOT, e['path'])
        if mode == 'exists':
            ok = os.path.exists(full)
            st = 'ok' if ok else '無い'
        else:
            h, n = digest(e['path'], e.get('glob'), cache)
            ok = h == e.get('sha256')
            st = 'ok' if ok else ('無い' if h is None else f'hash が違う ({n} files、登録 {str(e.get("sha256"))[:12]} / 今 {h[:12]})')
        print(f'{"  " if ok else "✗ "}{e["id"]:<22} {st:<10} {e["path"]}')
        if not ok:
            bad.append(e['id'])
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    with open(CACHE, 'w') as f:
        json.dump(cache, f)
    if bad:
        print(f'\n食い違い {len(bad)} 行: {", ".join(bad)}\n'
              '意図した作り直しなら `scripts/data_registry.py refresh <id> --prop PROP-NNN --why ...`、'
              '意図しない上書きなら元に戻す (凍結の版は作り直さず新しい版の行を add)', file=sys.stderr)
        return 1
    return 0


def add(a):
    reg = _load()
    if any(e['id'] == a.id for e in reg['files']):
        sys.exit(f'id {a.id} は登録済み (作り直しなら refresh)')
    if a.kind not in KINDS:
        sys.exit(f'kind は {KINDS} のどれか')
    e = dict(id=a.id, path=a.path, kind=a.kind, section=a.section, made_by=a.made_by, prop=a.prop)
    if a.glob:
        e['glob'] = a.glob
    if a.frozen:
        e['frozen'] = True
    if a.mode == 'exists':
        e['mode'] = 'exists'
        assert os.path.exists(os.path.join(ROOT, a.path)), f'{a.path} が無い'
    else:
        h, n = digest(a.path, a.glob)
        assert h, f'{a.path} が無いか空'
        e['sha256'], e['n_files'] = h, n
    e['history'] = [f'{datetime.date.today()} {a.prop} 登録']
    reg['files'].append(e)
    _save(reg)
    print(f'登録: {a.id} ({e.get("n_files", "-")} files)')


def refresh(a):
    reg = _load()
    e = next((e for e in reg['files'] if e['id'] == a.id), None)
    if e is None:
        sys.exit(f'id {a.id} が無い')
    if e.get('frozen'):
        sys.exit(f'{a.id} は凍結 (frozen)。作り直さず新しい版を別の id で add する')
    h, n = digest(e['path'], e.get('glob'))
    assert h, f'{e["path"]} が無いか空'
    e['sha256'], e['n_files'] = h, n
    e.setdefault('history', []).append(f'{datetime.date.today()} {a.prop} 取り直し: {a.why}')
    _save(reg)
    print(f'取り直し: {a.id}')


def where(p):
    p = os.path.normpath(p)
    for e in _load()['files']:
        if p.startswith(os.path.normpath(e['path'])) or os.path.normpath(e['path']).startswith(p):
            print(f'{e["id"]:<22} {e["kind"]:<8} {e["section"]:<4} {e["path"]}  ({e["made_by"]})')


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    c = sp.add_parser('check')
    c.add_argument('--id', nargs='*')
    c.add_argument('--reg', help='照合に使う yaml (既定 docs/reference/data-registry.yaml、wt_merge は branch の版を渡す)')
    d = sp.add_parser('add')
    d.add_argument('id')
    d.add_argument('path')
    d.add_argument('--kind', required=True)
    d.add_argument('--section', required=True)
    d.add_argument('--made-by', required=True)
    d.add_argument('--prop', required=True)
    d.add_argument('--glob')
    d.add_argument('--mode', default='sha256', choices=('sha256', 'exists'))
    d.add_argument('--frozen', action='store_true', help='作り直さない版 (refresh を拒む)')
    r = sp.add_parser('refresh')
    r.add_argument('id')
    r.add_argument('--prop', required=True)
    r.add_argument('--why', required=True)
    w = sp.add_parser('where')
    w.add_argument('path')
    a = ap.parse_args()
    if a.cmd == 'check':
        sys.exit(check(a.id, a.reg))
    {'add': add, 'refresh': refresh, 'where': lambda a: where(a.path)}[a.cmd](a)


if __name__ == '__main__':
    main()
