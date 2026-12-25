# PROP-147 起案の数えの入力 pcreach2_{m,s}.parquet の作り方 (b-probe-counts-2026-11-14 で scratchpad から回した物の写し、設計レビュー 3 巡目の再現性の指摘)。出力の写しは data/processed/p147/b_cnt/
"""B の偵察 (11-14): 模擬の問いの正解の構造が δ の PubChem 経路の母集団 (pubchem_idx = casmi26-p103-pctier、91,200,487 行) に居るか。
判定は scripts/p134/roles.py の inpc と同じ (process_smiles → 中性質量 ±1 ppm の窓 → hform → casmi.metric の key)。
速くするため、標準化 SMILES の文字列一致を先に見る (一致 ⇒ 同じ key)。一致しなければ inpc と同じ key の照合。
併記: 問いの target (±10 ppm、δ の窓) の窓の行数 (PC_N1 = 5000 以下なら 1 段目の上位を必ず通る)。"""
import json, os, sys, time
import numpy as np, pandas as pd
from multiprocessing import get_context

R = '/path/to/enveda'
OUT = '/tmp/claude-1000/-home-ubuntu-kaneko-work-space-enveda/42532971-cc77-4a42-9049-c4594c5d680c/scratchpad/bprobe'
sys.path.insert(0, R + '/src')
from casmi import pubchem as PC, metric  # noqa: E402

_IX = PC.PubChemIndex()
assert len(_IX) == 91200487


def inpc(smi):
    rs, ss, m, q, hf = PC.process_smiles(smi)
    if rs != PC.OK:
        return (-1, 'not_ok:' + rs)
    w = _IX.window(np.array([m]), ppm=1.0)
    if not len(w):
        return (0, 'empty')
    w = w[_IX.hform[w] == hf]
    sm = _IX.smiles(w)
    if ss in sm:
        return (1, 'str')
    sk0 = PC.skeleton(ss)
    sm = [s for s in sm if PC.skeleton(s) == sk0]   # 骨格の一致 = key 一致の必要条件 (casmi.pubchem.skeleton の注記)
    if not sm:
        return (0, 'noskel')
    k0 = metric.metric_key(smi)
    for s in sm:
        try:
            if metric.metric_key(s) == k0:
                return (1, 'key')
        except Exception:
            pass
    return (0, 'nokey')


def main():
    assert metric.rdkit_version_ok()
    st = pd.read_parquet(R + '/data/processed/p136/work_m/train_structs.parquet', columns=['sid', 'smiles', 'key'])
    Ms = {}
    for nm in ('m', 's'):
        M = pd.concat([pd.read_parquet(f'{R}/data/processed/p136/tab_{nm}/work/analysis/v1fe/sim1x/rows_{i}_meta.parquet',
                                       columns=['sid', 'regime', 'has_truth', 'truth_gen', 'fold', 'target', 'qlib'])
                       for i in range(6)], ignore_index=True)
        Ms[nm] = M
    sids = sorted(set(Ms['m'].sid) | set(Ms['s'].sid))
    if os.environ.get('LIMIT'):
        sids = sids[:int(os.environ['LIMIT'])]
    smi = st.set_index('sid').smiles.reindex(sids).astype(str).tolist()
    t0 = time.time()
    with get_context('fork').Pool(2) as P:
        res = []
        for i, r in enumerate(P.imap(inpc, smi, chunksize=10)):
            res.append(r)
            if i % 1000 == 0:
                print('progress', i, f'{time.time() - t0:.0f}s', flush=True)
    print('inpc', len(sids), f'{time.time() - t0:.0f}s', flush=True)
    D = pd.DataFrame(dict(sid=sids, inpc=[r[0] for r in res], how=[r[1] for r in res]))
    D['key'] = st.set_index('sid').key.reindex(sids).values
    # roles の in_pubchem (同じ判定、coco でない構造だけ) との一致 = identity
    from casmi import roles
    rs = pd.read_parquet(roles.RV / 'structs.parquet', columns=['key', 'in_pubchem', 'in_pool', 'in_coco'])
    rs = rs.drop_duplicates('key').set_index('key')
    D['roles_inpc'] = D.key.map(rs.in_pubchem)
    D['in_pool_roles'] = D.key.map(rs.in_pool)
    D['in_coco_roles'] = D.key.map(rs.in_coco)
    # 窓の行数 (δ の窓 = target ±10 ppm)
    out = {}
    for nm, M in Ms.items():
        lo = np.searchsorted(_IX.mass, M.target.values * (1 - 10e-6), 'left')
        hi = np.searchsorted(_IX.mass, M.target.values * (1 + 10e-6), 'right')
        M['n_win'] = hi - lo
        M = M.merge(D[['sid', 'inpc', 'how', 'roles_inpc', 'in_pool_roles', 'in_coco_roles']], on='sid', how='left')
        M.to_parquet(f'{OUT}/pcreach2_{nm}.parquet', index=False)
    D.to_parquet(f'{OUT}/pcreach2_structs.parquet', index=False)
    print(D.inpc.value_counts().to_dict(), D.how.value_counts().to_dict())


if __name__ == '__main__':
    main()
