"""PROP-134 考察の前の安い確かめ (1)(2) (記述、.venv、CPU、読むだけ)。
(1) EV1 の C1 の守りの得 (δ+守り − δ) が np-examples に集まる理由: 9c′ の学習内か (roles_v1 の e1_learned・e1_sib)、
    engine 1 の 1 位の正解率・参照のある library の数 (nlib)・問いの本数 (n_q) で分ける
(2) H の層 (C2a / C2b) を casmi.metric の key で付け直すと変わる分子 (pool に同じ式の行の metric key で探す)、
    δ の表の正解の行 (y、IK14 の key で付く) と正解の SMILES の metric key の食い違い (h・ev1)
usage: scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p134/close_checks.py → experiments/evidence/p134-close/close_checks.json"""
import json, os
from multiprocessing import Pool
import numpy as np
import pandas as pd
from casmi import metric

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
R = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed') + '/'
POOL = R + 'p112/runs/9c/e180_400/kroot/kaggle/input/casmi26-p103-assets/casmi26-v2-pool/pool_meta.parquet'
OUTJ = os.path.join(ROOT, 'experiments/evidence/p134-close/close_checks.json')


def check1():
    p = pd.read_parquet(R + 'p134/fit/pred/ev1_guard_per_mol.parquet')
    m = pd.read_parquet(R + 'p134/panels/ev1/meta.parquet')
    s = pd.read_parquet(R + 'splits/roles_v1/structs.parquet', columns=['key', 'e1_learned', 'e1_sib', 'used_sets', 'nlib', 'in_msg'])
    w = pd.read_parquet(R + 'p134/e1_up1/ev1_w.parquet')
    c1 = p[p.layer == 'C1'].merge(m[['molecule_id', 'key', 'n_q']], on='molecule_id').merge(s, on='key', how='left')
    assert len(c1) == 491 and c1.nlib.notna().all()
    e1top = w[w.e1_rank == 1].groupby('molecule_id').key.first()
    c1['e1top_ok'] = (c1.molecule_id.map(e1top) == c1.key)
    c1['gain'] = c1.g8 - c1.d8
    out = dict(by_source={}, by_source_nlib={})
    for src, g in c1.groupby('source'):
        out['by_source'][src] = dict(n=int(len(g)), e1_learned=int(g.e1_learned.fillna(False).astype(bool).sum()),
                                     e1_sib=int(g.e1_sib.fillna(False).astype(bool).sum()), nlib_median=float(g.nlib.median()),
                                     n_q_median=float(g.n_q.median()), d8=float(g.d8.mean()), g8=float(g.g8.mean()), gain=float(g.gain.mean()),
                                     e1top_ok=float(g.e1top_ok.mean()), d8_is1=float((g.d8 > 0.999).mean()),
                                     rescue=int((g.gain > 1e-9).sum()), overwrite=int((g.gain < -1e-9).sum()))
    c1['nlib_b'] = pd.cut(c1.nlib, [0, 3, 6, 100], labels=['<=3', '4-6', '>=7']).astype(str)
    for (src, b), g in c1.groupby(['source', 'nlib_b']):
        out['by_source_nlib'][f'{src}|{b}'] = dict(n=int(len(g)), gain=float(g.gain.mean()), e1top_ok=float(g.e1top_ok.mean()), d8=float(g.d8.mean()))
    X = np.c_[np.ones(len(c1)), (c1.source == 'np_examples').astype(float), np.log(c1.nlib.clip(1)), np.log(c1.n_q)]
    out['ols'] = dict(cols=['1', 'np_examples', 'log nlib', 'log n_q'],
                      gain=np.linalg.lstsq(X, c1.gain.values, rcond=None)[0].round(4).tolist(),
                      e1top_ok=np.linalg.lstsq(X, c1.e1top_ok.astype(float).values, rcond=None)[0].round(4).tolist())
    return out


def check2():
    rows = [json.loads(l) for l in open(R + 'p134/feat117/h.jsonl')]
    Q = pd.DataFrame([dict(molecule_id=str(r['molecule_id']), tf=r.get('truth_flags')) for r in rows])
    Q = Q[Q.tf.notna()].copy()
    Q['layer'] = np.where(Q.tf.map(lambda d: d.get('f_pool')), 'C2a', 'C2b')
    tr = pd.read_parquet(R + 'p096/panels/h/truth.parquet'); tr['molecule_id'] = tr.molecule_id.astype(str)
    Q = Q.merge(tr[['molecule_id', 'smiles', 'key']], on='molecule_id')
    Q['mkey'] = [metric.metric_key(x) for x in Q.smiles]
    assert Q.mkey.notna().all()
    EK = set(pd.read_parquet(R + 'splits/roles_v1/excl_keys.parquet').key)
    pm = pd.read_parquet(POOL, columns=['key', 'smiles', 'formula', 'src'])
    from rdkit.Chem import rdMolDescriptors, MolFromSmiles
    Q['formula'] = [rdMolDescriptors.CalcMolFormula(MolFromSmiles(x)) for x in Q.smiles]
    inpool = pm.src.isin([2, 3, 4]) | ((pm.src == 1) & ~pm.key.isin(EK))
    sub = pm[inpool & pm.formula.isin(set(Q.formula))].copy()
    with Pool(8) as P:
        sub['mkey'] = P.map(metric.metric_key, sub.smiles.tolist(), chunksize=200)
    mk_pool = set(sub.mkey.dropna()) | set(pm.key[inpool])      # 式の文字列が違う書き方 (両性イオン等) は IK14 の一致で拾う
    Q['layer_mk'] = np.where(Q.mkey.isin(mk_pool), 'C2a', 'C2b')
    ct = pd.crosstab(Q.layer, Q.layer_mk)
    out = dict(n=int(len(Q)), pool_rows_same_formula=int(len(sub)), crosstab={a: {b: int(ct.loc[a, b]) for b in ct.columns} for a in ct.index},
               flips=Q[Q.layer != Q.layer_mk][['molecule_id', 'layer', 'layer_mk', 'key', 'mkey']].to_dict('records'))
    # δ の表の y と metric key
    tmk = {'h': dict(zip(tr.molecule_id, [metric.metric_key(x) for x in tr.smiles]))}
    m = pd.read_parquet(R + 'p134/panels/ev1/meta.parquet'); tmk['ev1'] = dict(zip(m.molecule_id.astype(str), m.key))
    out['y_vs_mkey'] = {}
    for lane in ('h', 'ev1'):
        x = pd.read_parquet(R + f'p134/feat/{lane}.parquet', columns=['molecule_id', 'key', 'mkey', 'y']); x['molecule_id'] = x.molecule_id.astype(str)
        t = x.molecule_id.map(tmk[lane]); assert t.notna().all()
        my = set(x.molecule_id[x.y]); mm = set(x.molecule_id[x.mkey == t])
        out['y_vs_mkey'][lane] = dict(mols=int(x.molecule_id.nunique()), mols_y=len(my), mols_mkey=len(mm),
                                      only_y=sorted(my - mm), only_mkey=sorted(mm - my))
    return out


if __name__ == '__main__':
    os.makedirs(os.path.dirname(OUTJ), exist_ok=True)
    res = dict(prop='PROP-134', what='考察の前の確かめ (1)(2)、記述', check1_ev1_c1_guard_gain=check1(), check2_h_layer_metric_key=check2())
    json.dump(res, open(OUTJ, 'w'), ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False)[:3000])
