"""PROP-104 T0: 再生の base の段ごとの出力を T0 の run の capture (cell 15 の sub・cell 26 の _fs62) と照合する診断 (記録しない)。
usage: scripts/run_limited.sh --cores 2 .venv_fwd/bin/python scripts/p104_t0_cmp.py <panel> <再生の出力 dir>"""
import sys, pickle, pandas as pd
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p104_replay as P
panel, od = sys.argv[1], sys.argv[2]
V = pd.read_parquet(od + '/variants.parquet'); V = V[V.arm == 'base']
S = {st: dict(zip(g.molecule_id, g.smiles)) for st, g in V.groupby('variant')}
c15 = P.cap(panel, 15); c20 = P.cap(panel, 20); c26 = P.cap(panel, 26)
def show(name, st, ref):
    if isinstance(ref, pd.DataFrame): ref = dict(zip(ref.molecule_id.astype(str), ref.smiles.astype(str)))
    print(name, st, type(ref).__name__, sum(S[st][m] != ref.get(m) for m in S[st]), len(S[st]))
for k in ('sub', 'final'):
    v = c15.get(k); print('c15', k, type(v).__name__, (v.shape if hasattr(v, 'shape') else len(v) if v is not None else None))
show('c15 sub', 'v4', c15['sub']) if isinstance(c15.get('sub'), pd.DataFrame) else None
for k in ('out', 'fs'):
    v = c20.get(k); print('c20', k, type(v).__name__, str(v)[:150] if not isinstance(v, (list, pd.DataFrame)) else (len(v)))
show('c26 _fs62', 'xf', c26['_fs62'])
ref = dict(zip(c15['sub'].molecule_id.astype(str), c15['sub'].smiles.astype(str)))
d = [m for m in S['v4'] if S['v4'][m] != ref[m]]
fd = lambda a, b: next((i for i in range(min(len(a), len(b))) if a[i] != b[i]), -1)
for m in d[:3]:
    a, b = S['v4'][m].split(';'), ref[m].split(';')
    print(m, len(a), len(b), 'first diff at', fd(a, b), a[:3], b[:3])
import collections
print(collections.Counter(fd(S['v4'][m].split(';'), ref[m].split(';')) for m in d).most_common(8))
