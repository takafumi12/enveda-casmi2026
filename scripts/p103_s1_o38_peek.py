"""PROP-103 段 1 O3O8: c1 の前に再生だけの層を見る (記述、判定には使わない)。usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p103_s1_o38_peek.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p103_s1_o38_score as S  # noqa: E402

R, meta = S.replay_rows()
e, mb = R.panel == 'e180_400', R.panel == 'mb116'
for nm, mk in {'E180_400': e, 'E180_MH': e & (R.has_mh == True), 'MB116_nonpep': mb & (R.pep == False), 'MB116': mb}.items():  # noqa: E712
    for a in ('o38', 'o38_g2none'):
        st, _, _ = S.O.stat(R[mk], a, 'base_ag')
        print(nm, a, st)
print({p: m['eng'] for p, m in meta.items()})
