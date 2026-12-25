"""PROP-103 段 1 O1O2 の jnp_c1: PROP-102 の測る NB (casmi26-p102q、δ の own3d_fix_q の c1 と同じ) の枠の入力だけを自前に替えた NB を作る。

cell 1 の find('pc_smiles.npy')・find('pc_lsid.npy') (/kaggle/input の下で最短のパス) を、自前の pctier・知名度の Dataset 名つきに替える
(各 1 か所を assert)。他のセルは変えない。p096_nbrun.py に --input casmi26-p103-o12-pctier=... --input casmi26-p103-o12-pop=... で渡す。
出力: data/processed/p103/nb/casmi26-p103o12/casmi26-p103o12.ipynb (git 外)
usage: scripts/run_limited.sh --cores 1 python3 scripts/p103_s1_c1nb.py
"""
import json, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
SRC = os.path.join(MAIN, 'processed/p102/nb/casmi26-p102q/casmi26-p102q.ipynb')
DST = os.path.join(MAIN, 'processed/p103/nb/casmi26-p103o12/casmi26-p103o12.ipynb')
REPL = [("PC_DIR = os.path.dirname(find('pc_smiles.npy'))", "PC_DIR = os.path.dirname(find('casmi26-p103-o12-pctier/pc_smiles.npy'))  # [p103 O1O2]"),
        ("os.path.dirname(find('pc_lsid.npy'))", "os.path.dirname(find('casmi26-p103-o12-pop/pc_lsid.npy'))")]
nb = json.load(open(SRC))
n = {o: 0 for o, _ in REPL}
for c in nb['cells']:
    if c['cell_type'] != 'code':
        continue
    s = ''.join(c['source']) if isinstance(c['source'], list) else c['source']
    for o, nw in REPL:
        n[o] += s.count(o)
        s = s.replace(o, nw)
    c['source'] = s
assert all(v == 1 for v in n.values()), n
os.makedirs(os.path.dirname(DST), exist_ok=True)
json.dump(nb, open(DST, 'w'), indent=1, ensure_ascii=False)
print('[p103 c1nb]', DST, n)
