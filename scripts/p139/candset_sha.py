"""PROP-139 論点 3 の確かめ (.venv、CPU 数秒): δ_R (PROP-136 の data/processed/p136/feat_r) と O (p134/feat) で
C の候補の集合 (molecule_id, mkey) の sha256 と、行の並び・GLACIER の 4 列 + raw の gl が同じかを lane ごとに比べる。
出力: experiments/evidence/p139-gate-u/candset_sha.json (分子ごとの表は書かない)
"""
import hashlib, json, os, sys
import pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PR = os.path.realpath(os.path.join(ROOT, 'data/processed'))
GL = ['gl', 'gl_z', 'gl_rank', 'gl_mrank', 'gl_mgap']


def sha_set(F):
    k = F.molecule_id.astype(str) + '\t' + F.mkey.fillna('#' + F.key.astype(str)).astype(str)
    return hashlib.sha256('\n'.join(sorted(set(k))).encode()).hexdigest(), int(k.nunique())


def main():
    rep = {}
    for p in sorted(os.listdir(os.path.join(PR, 'p136/feat_r'))):
        l = p[:-8]
        cols = ['molecule_id', 'key', 'mkey'] + GL
        O = pd.read_parquet(os.path.join(PR, 'p134/feat', p), columns=[c for c in cols if c != 'gl' or l != 'h'])
        Rr = pd.read_parquet(os.path.join(PR, 'p136/feat_r', p), columns=list(O.columns))
        so, no = sha_set(O); sr, nr = sha_set(Rr)
        same_order = len(O) == len(Rr) and (O.molecule_id.astype(str).values == Rr.molecule_id.astype(str).values).all() and (O.key.values == Rr.key.values).all()
        gl_same = {c: bool(O[c].equals(Rr[c])) for c in GL if c in O.columns} if same_order else None
        rep[l] = dict(rows_O=int(len(O)), rows_R=int(len(Rr)), pairs_O=no, pairs_R=nr, sha_O=so[:16], sha_R=sr[:16], sha_same=so == sr,
                      row_order_same=bool(same_order), gl_cols_same=gl_same)
        print(l, rep[l], flush=True)
    os.makedirs(os.path.join(ROOT, 'experiments/evidence/p139-gate-u'), exist_ok=True)
    json.dump(rep, open(os.path.join(ROOT, 'experiments/evidence/p139-gate-u/candset_sha.json'), 'w'), indent=1, ensure_ascii=False)


if __name__ == '__main__':
    sys.exit(main())
