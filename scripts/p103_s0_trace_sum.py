"""PROP-103 段 0 (棚卸し): scripts/p103_s0_trace.sh の strace から、/kaggle/input の下で開いたファイルを Dataset・資産ごとに列挙する。
出力: experiments/evidence/p103-s0/trace_files.json (パス・サイズ・visible / hidden のどちらで開いたか。データの中身は書かない)
"""
import json, os, re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MR = Path(os.path.realpath(ROOT / 'data')).parent
W = MR / 'data/processed/p103/s0_trace'
OUT = ROOT / 'experiments/evidence/p103-s0'
OUT.mkdir(parents=True, exist_ok=True)
RX = re.compile(r'open(?:at)?\((?:AT_FDCWD, )?"([^"]+)", ([A-Z_|]+)[^)]*\)\s*=\s*(-?\d+)')

files = defaultdict(lambda: dict(modes=set(), ok=False))
stat = {}
for mode in ('visible', 'hidden'):
    st = W / f'{mode}.st'
    if not st.exists():
        stat[mode] = 'missing'
        continue
    n = 0
    for line in open(st, errors='replace'):
        m = RX.search(line)
        if not m:
            continue
        p, flags, rc = m.group(1), m.group(2), int(m.group(3))
        if '/kaggle/input/' not in p or 'O_DIRECTORY' in flags:
            continue
        rel = p.split('/kaggle/input/', 1)[1]
        if '__pycache__' in rel or rel.endswith(('.pyc', '.nbi', '.nbc')):
            continue
        f = files[rel]
        f['modes'].add(mode)
        f['ok'] = f['ok'] or rc >= 0
        n += 1
    log = W / f'{mode}.log'
    tail = open(log, errors='replace').read()[-600:] if log.exists() else ''
    stat[mode] = dict(n_open=n, log_tail=tail)

rows = []
for rel, f in sorted(files.items()):
    if not f['ok']:
        continue
    real = None
    for mode in ('visible', 'hidden'):
        q = W / mode / 'kroot/kaggle/input' / rel
        if q.exists():
            real = q.resolve()
            break
    is_dir = bool(real and real.is_dir())
    if is_dir:
        continue
    parts = rel.split('/')
    rows.append(dict(path=rel, dataset=parts[0], asset=parts[1] if len(parts) > 2 else '', modes=sorted(f['modes']),
                     bytes=(real.stat().st_size if real else None),
                     kind=('code' if rel.endswith(('.py', '.so', '.txt', '.json', '.md')) and 'res/' not in rel else
                           'wheel' if '.whl' in rel else 'weight' if rel.endswith(('.pt', '.ckpt')) or 'ranker' in parts[-1] and rel.endswith('.pkl') else 'data')))
json.dump(dict(stat=stat, n=len(rows), rows=rows), open(OUT / 'trace_files.json', 'w'), indent=1, ensure_ascii=False)
by = defaultdict(list)
for r in rows:
    by[(r['dataset'], r['asset'], r['kind'])].append(r['path'].split('/')[-1])
for k, v in sorted(by.items()):
    print(k, len(v), v[:12])
print('stat', {k: (v if isinstance(v, str) else v['n_open']) for k, v in stat.items()})
