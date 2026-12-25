"""PROP-135 I7 (書き込み先): 段 1 の前後で 133 の file が変わらないことを確かめる。

  sha: data/processed/p133/fit/ の全 file (symlink の先・arms・judge を含む) と experiments/evidence/p133-*/ の全 file
       (p133-rule/ を名指しで数え、forecast_p3.json を含む)
  (size, mtime_ns): data/processed/p133/ の fit 以外 (119 GB あり sha は重い。133 の smoke が並行で書くので差は記述だけ)

usage: .venv/bin/python scripts/p135/snap.py take <out.json>
       .venv/bin/python scripts/p135/snap.py cmp <before.json> <after.json> <report.json>
"""
import hashlib, json, os, sys
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
P133 = Path(os.path.join(ROOT, 'data/processed/p133')).resolve()
EVD = Path(os.path.join(ROOT, 'experiments/evidence'))


def sha_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def take(out):
    r = dict(sha={}, stat={})
    for p in sorted((P133 / 'fit').rglob('*')):
        if p.is_file():
            r['sha'][str(p)] = sha_file(p)
    for d in sorted(EVD.glob('p133-*')):
        for p in sorted(d.rglob('*')):
            if p.is_file():
                r['sha'][str(p)] = sha_file(p)
    assert any('/p133-rule/' in k for k in r['sha']), 'p133-rule が数えられていない'
    for p in sorted(P133.rglob('*')):
        if p.is_file() and not str(p).startswith(str(P133 / 'fit') + '/'):
            st = p.stat(); r['stat'][str(p)] = [st.st_size, st.st_mtime_ns]
    json.dump(r, open(out, 'w'))
    print('sha', len(r['sha']), 'stat', len(r['stat']))


def cmp(a, b, rep):
    A, B = json.load(open(a)), json.load(open(b))
    ch = sorted(k for k in set(A['sha']) | set(B['sha']) if A['sha'].get(k) != B['sha'].get(k))
    cs = sorted(k for k in set(A['stat']) | set(B['stat']) if A['stat'].get(k) != B['stat'].get(k))
    r = dict(n_sha=len(A['sha']), n_sha_p133_rule=sum('/p133-rule/' in k for k in A['sha']),
             forecast_p3_counted=any(k.endswith('p133-rule/forecast_p3.json') for k in A['sha']),
             sha_changed=ch, n_stat=len(A['stat']), stat_changed_outside_fit=cs[:50], n_stat_changed=len(cs), ok=not ch)
    json.dump(r, open(rep, 'w'), indent=1, ensure_ascii=False)
    print('I7', 'ok' if not ch else 'NG', len(ch), 'stat の差 (fit の外、記述)', len(cs))
    assert not ch, ch[:10]


if __name__ == '__main__':
    if sys.argv[1] == 'take':
        take(sys.argv[2])
    else:
        cmp(*sys.argv[2:5])
