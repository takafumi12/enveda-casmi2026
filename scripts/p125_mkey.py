"""PROP-125 段 1 の残り (司令 11-03 要判断 2): NB の rdkit (2025.03.6、.venv_fwd) で metric key を作ったときの版の差を数える (CPU)。
NB の key = cell 32 の canonicalize_smiles_to_ik14 (公式 metric と同じ手順、NB の source から関数を抜き出して exec する)。
照合先 = 判定の mkey (casmi.metric.metric_key、rdkit 2026.03.3) の cache (p123/mkey.pkl ⊇ p120・p122)。
数える: (1) cache の全 SMILES で 2 版の key が違う本数 (2) 6 lane (NB の smoke の lane) の A の集合 (A′ の smiles) の行で違う行数・分子数・正解の行数。
出力: experiments/evidence/p125-c0/mkey/mkey_ver.json、data/processed/p125/c0/mkey_ver.pkl (違う SMILES → (2026, 2025) の key、git 外)
--miss (.venv_fwd): 判定の cache に無い A′ の smiles の NB の key を足す。--rows (.venv): 6 lane の集合の行ごとに NB の key (A′ の smiles、2025) と判定の mkey (p120/feat の mkey 列 = p120/smi の smiles、2026) を比べる
  (A′ の smiles が判定の cache に無い 7,011 本も含めて行で数える) → mkey_ver.json の rows_vs_feat
usage: CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv_fwd/bin/python scripts/p125_mkey.py
"""
import json, os, pickle, sys
from pathlib import Path

WT = Path(__file__).resolve().parent.parent
PR = (WT / 'data').resolve() / 'processed'
NB = PR / 'kaggle_push/casmi26-p121-src/casmi26-p121.ipynb'
EV = WT / 'experiments/evidence/p125-c0/mkey'
LANES6 = ['mb32', 'jnp_c1', 'e180_400', 'rest_0', 'rest_1', 'rest_2']
_NS = {}


def _init():
    src = ''.join(json.load(open(NB))['cells'][32]['source'])
    i = src.find('from rdkit import Chem, RDLogger'); j = src.find('\ndef ', src.find('def canonicalize_smiles_to_ik14') + 10)
    code = 'from functools import lru_cache\n' + src[i:j]
    exec(code, _NS)
    assert 'canonicalize_smiles_to_ik14' in _NS


def _k(s):
    if not _NS:
        _init()
    return s, _NS['canonicalize_smiles_to_ik14'](s)


def main():
    import multiprocessing as mp
    import rdkit
    import pandas as pd
    EV.mkdir(parents=True, exist_ok=True)
    MK = pickle.load(open(PR / 'p123/mkey.pkl', 'rb'))
    for f in ('p120/mkey.pkl', 'p122/mkey.pkl'):
        for s, k in pickle.load(open(PR / f, 'rb')).items():
            MK.setdefault(s, k)
    # 6 lane の集合の A′ smiles (cache に無ければ足す必要がある → 数える)
    sets = {}
    for l in LANES6:
        a = pd.read_parquet(PR / f'p121/a0/A/{l}.parquet', columns=['molecule_id', 'key', 'A_a_inB', 'smiles'])
        sets[l] = a[a.A_a_inB].reset_index(drop=True)
    need = sorted(set(MK) | {s for a in sets.values() for s in a.smiles if isinstance(s, str) and s})
    nw = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
    K25 = {}
    with mp.get_context('fork').Pool(nw) as P:
        for s, k in P.imap_unordered(_k, need, chunksize=512):
            K25[s] = k
    miss26 = [s for s in need if s not in MK]
    if miss26:
        from_metric = None
    diff = {s: (MK[s], K25[s]) for s in need if s in MK and MK[s] != K25[s]}
    res = dict(prop='PROP-125', stage='p125-c0 mkey (司令 11-03 要判断 2)', rdkit_nb=rdkit.__version__, rdkit_judge='2026.03.3',
               nb_key_fn='NB cell 32 canonicalize_smiles_to_ik14 (exec)', cache_smiles=len(MK), compared=len(need) - len(miss26),
               not_in_judge_cache=len(miss26), diff_smiles=len(diff),
               diff_kinds=dict(judge_none_nb_key=sum(1 for a, b in diff.values() if a is None), judge_key_nb_none=sum(1 for a, b in diff.values() if b is None),
                               both_key_differ=sum(1 for a, b in diff.values() if a is not None and b is not None)), lanes={})
    for l, a in sets.items():
        d = a.smiles.map(lambda s: s in diff)
        nk = a.smiles.map(lambda s: K25.get(s) if isinstance(s, str) else None)
        dup = int(pd.DataFrame(dict(m=a.molecule_id.astype(str), k=nk)).dropna().duplicated().sum())
        res['lanes'][l] = dict(rows=int(len(a)), diff_rows=int(d.sum()), diff_mols=int(a.molecule_id[d].nunique()),
                               nb_key_none=int(nk.isna().sum()), nb_key_dup_rows=dup,
                               judge_not_cached=int(a.smiles.map(lambda s: isinstance(s, str) and s not in MK).sum()))
    pickle.dump(dict(diff=diff, not_in_judge=miss26, nb_key_not_in_judge={s: K25[s] for s in miss26}), open(PR / 'p125/c0/mkey_ver.pkl', 'wb'))
    json.dump(res, open(EV / 'mkey_ver.json', 'w'), indent=1, ensure_ascii=False)
    print('[p125 mkey]', json.dumps(res, ensure_ascii=False), flush=True)


def miss():
    """(.venv_fwd) 判定の cache に無い A′ の smiles (main の not_in_judge) の NB の key を足す (main を回し直さずに)"""
    import multiprocessing as mp
    f = PR / 'p125/c0/mkey_ver.pkl'
    V = pickle.load(open(f, 'rb'))
    with mp.get_context('fork').Pool(int(os.environ.get('CASMI_MAX_WORKERS', '8'))) as P:
        V['nb_key_not_in_judge'] = dict(P.imap_unordered(_k, V['not_in_judge'], chunksize=64))
    pickle.dump(V, open(f, 'wb'))
    print('[p125 mkey miss]', len(V['nb_key_not_in_judge']), flush=True)


def rows():
    import pandas as pd
    V = pickle.load(open(PR / 'p125/c0/mkey_ver.pkl', 'rb'))
    MK = pickle.load(open(PR / 'p123/mkey.pkl', 'rb'))
    for f in ('p120/mkey.pkl', 'p122/mkey.pkl'):
        for s, k in pickle.load(open(PR / f, 'rb')).items():
            MK.setdefault(s, k)
    def nbk(s):
        if s in V['diff']:
            return V['diff'][s][1]
        if s in V['nb_key_not_in_judge']:
            return V['nb_key_not_in_judge'][s]
        return MK[s]
    res = json.load(open(EV / 'mkey_ver.json'))
    out = {}
    for l in LANES6:
        a = pd.read_parquet(PR / f'p121/a0/A/{l}.parquet', columns=['molecule_id', 'key', 'A_a_inB', 'smiles'])
        a = a[a.A_a_inB]; a['molecule_id'] = a.molecule_id.astype(str)
        F = pd.read_parquet(PR / f'p120/feat/{l}.parquet', columns=['molecule_id', 'key', 'mkey']); F['molecule_id'] = F.molecule_id.astype(str)
        M = F.merge(a[['molecule_id', 'key', 'smiles']], on=['molecule_id', 'key'], how='left')
        nk = M.smiles.map(lambda s: nbk(s) if isinstance(s, str) else None)
        d = nk.values != M.mkey.values
        out[l] = dict(rows=int(len(M)), a_smiles_missing=int(M.smiles.isna().sum()), diff_rows=int(d.sum()), diff_mols=int(M.molecule_id[d].nunique()))
    res['rows_vs_feat'] = out
    res['rows_vs_feat_note'] = 'S1 の許容: この diff_rows の (分子, key) は key の版の差として突き合わせの対象から外して数える (smoke の値を見る前に固定)'
    json.dump(res, open(EV / 'mkey_ver.json', 'w'), indent=1, ensure_ascii=False)
    print('[p125 mkey rows]', json.dumps(out, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    rows() if '--rows' in sys.argv else (miss() if '--miss' in sys.argv else main())
