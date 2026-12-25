"""PROP-147 設計レビュー 3 巡目の安い数え (読むだけ、.venv、CPU 数分)。ledger p147-b-cnt2。

(1) R_m の模擬の問いの構造 (5,350) のうち、主 B1 の学習の問いの集合 (H の正解 ∪ hx の天然物の C2 の使える問い ∪ np-examples) に
    無い構造の数 (M1)。あわせて 3,576 = 3,085 (hx の panel) + 491 (H の正解) の 2 つに重なりが無いことを assert する
(2) R_m の c1 の群 (正解を含む) の正解の行の nref に当たる値 = min(10, c1_readd) (戻す自分の参照の本数、δ の h_c1 と同じ型。
    PROP-133 の c1_truth_rows で nref = min(10, n_readd) が例外 0)。hx の C1 (表の正解の行の nref) と並べる (S3)
(3) E180 の守りの組 1,572 分子の兄弟の数え (M2): 兄弟の印は p048 の sib (train の folds 0-4 に対する Morgan r2 2048 の Tc 最大 ≥ 0.7、
    p135-e180sib と同じ) で固定の層。加えて C の学習の構造の集合 (A / B1 / B1e / B1all) に対する Tc 最大 ≥ 0.7 で数え、
    「enveda-180 を足すと E180 兄弟なしのうち何分子が学習の集合の兄弟になるか・何分子残るか」を出す
入力の pcreach2_m.parquet は b-probe-counts の中間物 (作り方は scripts/p147/b_pcreach2.py、data/processed/p147/b_cnt/ に写した)。
出力: experiments/evidence/p147-b-cnt2/cnt4.json
"""
import json, os, sys
from multiprocessing import get_context
import numpy as np, pandas as pd

ROOT = '/path/to/enveda'
sys.path.insert(0, ROOT + '/src')
P = ROOT + '/data/processed/'
HERE = os.path.dirname(os.path.abspath(__file__))
EV = os.path.join(os.path.dirname(os.path.dirname(HERE)), 'experiments/evidence/p147-b-cnt2')
os.makedirs(EV, exist_ok=True)
NP_SRC = ('holdx_np1', 'holdx_np1_c2a_sup', 'holdx_np2', 'holdx_np1_ht_coco')


def qs(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return dict(n=int(len(x)), mean=round(float(x.mean()), 3), q=[round(float(v), 2) for v in np.quantile(x, [0.1, 0.25, 0.5, 0.75, 0.9])],
                eq10=round(float((x >= 10).mean()), 3)) if len(x) else {}


def main():
    res = {}
    # ---- (1) R_m の構造と B1 の集合
    q = pd.read_parquet(P + 'p136/tab_m/sim_m/queries.parquet')
    assert len(q) == 5350 and q.key.notna().all() and q.key.is_unique
    qk = set(q.key)
    hxm = pd.read_parquet(P + 'p133/hx/panel/meta.parquet', columns=['molecule_id', 'key', 'layer', 'source', 'side'])
    hxt = pd.read_parquet(P + 'p133/feat/hx.parquet', columns=['molecule_id', 'y'])
    use = hxt.groupby('molecule_id').y.max()
    hxm['usable'] = hxm.molecule_id.map(use).fillna(0).astype(int) == 1
    assert int(hxm.usable.sum()) == 9276, int(hxm.usable.sum())
    hxk = set(hxm.key)
    hk = set()
    for lane in ('h', 'h_c1'):
        f = pd.read_parquet(P + f'p136/feat_r/{lane}.parquet', columns=['molecule_id', 'mkey', 'y'])
        hk |= set(f[f.y == 1].mkey)
    a, b = qk & hxk, qk & hk
    res['overlap_check'] = dict(rm_in_hx_panel=len(a), rm_in_H_truth=len(b), both=len(a & b), union=len(a | b))
    assert len(a) == 3085 and len(b) == 491, (len(a), len(b))
    assert len(a & b) == 0, ('3,085 と 491 に重なり', len(a & b))
    assert len(a | b) == 3576
    # B1 の hx の側 = 天然物の C2 の使える問い
    isnp = hxm.source.isin(NP_SRC)
    b1 = hxm[hxm.usable & isnp & hxm.layer.isin(['C2a', 'C2b'])]
    res['B1_hx_queries'] = b1.layer.value_counts().to_dict()
    assert res['B1_hx_queries'] == {'C2a': 2885, 'C2b': 1190}, res['B1_hx_queries']
    hx_all_use = hxm[hxm.usable]
    res['hx_usable_queries_by_layer_source'] = pd.crosstab(hx_all_use.layer, np.where(hx_all_use.source.isin(NP_SRC), 'np', 'e180')).to_dict()
    tm = pd.read_parquet(P + 'p048/tasks_meta.parquet')
    from casmi import metric
    assert metric.rdkit_version_ok()
    jnp = tm[tm.panel == 'J-np']
    npk = set(metric.metric_key(s) for s in jnp.tsmi)
    res['np_in_rm'] = len(npk & qk)
    assert len(npk & qk) == 0, 'np-examples が R_m の模擬の問いに居る'
    B1k = hk | set(b1.key) | npk
    res['rm_vs_B1'] = dict(rm_struct=len(qk), in_B1_set=len(qk & B1k), not_in_B1_set=len(qk - B1k),
                           in_H=len(qk & hk), in_B1_hx=len(qk & set(b1.key)), in_hx_not_B1=len((qk & hxk) - set(b1.key) - hk))
    # 未使用の構造を H の器の層で
    R = pd.read_parquet(P + 'p147/b_cnt/pcreach2_m.parquet')
    st = pd.read_parquet(P + 'p136/work_s/train_structs.parquet', columns=['sid', 'key'])
    R['key'] = R.sid.map(dict(zip(st.sid, st.key)))
    assert R.key.notna().all()
    rs = pd.read_parquet(P + 'splits/roles_v2/structs.parquet', columns=['key', 'in_coco', 'smiles_orig']).drop_duplicates('key').set_index('key')
    pc = R.groupby('key').inpc.max()
    Q = q.set_index('key')
    coco = rs.in_coco.reindex(Q.index).fillna(False).astype(bool)
    Q['ht'] = np.where(coco, 'C2a', np.where(pc.reindex(Q.index) == 1, 'C2b', 'C3'))
    nb = sorted(qk - B1k)
    res['rm_not_in_B1_by_hbox_type'] = Q.loc[nb].ht.value_counts().to_dict()
    res['rm_not_in_B1_by_source'] = pd.crosstab(Q.loc[nb].source, Q.loc[nb].ht).to_dict()
    # 群の単位 (正解を含む群): B1 の集合に構造が無い群の数
    R['ht'] = np.where(R.regime == 'c1', 'C1', R.key.map(Q.ht))
    T = R[R.has_truth == 1]
    res['rm_truth_groups_not_in_B1_struct'] = T[~T.key.isin(B1k)].ht.value_counts().to_dict()
    res['rm_truth_groups_all'] = T.ht.value_counts().to_dict()
    # ---- (2) R_m の c1 の群の nref の水準
    M = pd.concat([pd.read_parquet(P + f'p136/tab_m/work/analysis/v1fe/sim1x/rows_{i}_meta.parquet',
                                   columns=['sid', 'regime', 'has_truth', 'qlib', 'c1_readd', 'c1_copy']) for i in range(6)], ignore_index=True)
    assert len(M) == 17907
    c1 = M[(M.regime == 'c1') & (M.has_truth == 1)]
    assert len(c1) == 4525 and (c1.c1_readd >= 0).all(), (len(c1), int((c1.c1_readd < 0).sum()))
    nref_rm = np.minimum(10, c1.c1_readd.values)
    res['rm_c1_nref'] = dict(all=qs(nref_rm), raw_readd=qs(c1.c1_readd.values), readd0=int((c1.c1_readd == 0).sum()),
                             tims=qs(nref_rm[c1.qlib.isin([0, 9]).values]), non_tims=qs(nref_rm[~c1.qlib.isin([0, 9]).values]))
    # hx の C1 の表の正解の行の nref (p133 c1_truth_rows の中央 2 と照らす)
    hf = pd.read_parquet(P + 'p133/feat/hx.parquet', columns=['molecule_id', 'y', 'nref'])
    tn = hf[hf.y == 1].groupby('molecule_id').nref.max()
    c1m = hxm[hxm.layer == 'C1']
    res['hx_C1_truth_nref'] = dict(all=qs(tn.reindex(c1m.molecule_id).values),
                                   np=qs(tn.reindex(c1m[c1m.source.isin(NP_SRC)].molecule_id).values),
                                   e180=qs(tn.reindex(c1m[~c1m.source.isin(NP_SRC)].molecule_id).values))
    h1 = pd.read_parquet(P + 'p136/feat_r/h_c1.parquet', columns=['molecule_id', 'y', 'nref'])
    res['H_C1_truth_nref'] = qs(h1[h1.y == 1].groupby('molecule_id').nref.max().values)
    res['ref_cited'] = 'p133-s2 c1_truth_rows.json: HOLDX の C1 中央 2・H の C1 7・EV1.C1 10 (np-examples の 96% が 10)'
    # ---- (3) E180 の兄弟の数え
    sib = pd.read_parquet(P + 'p048/sib.parquet')
    e = tm[tm.panel == 'E180'].merge(sib, on='k')
    assert len(e) == 1572 and e.molecule_id.nunique() == 1572
    e['sib_p048'] = e.tc_max >= 0.7
    sets = {}
    sm_h = pd.concat([pd.read_parquet(P + f'p136/feat_r/{l}.parquet', columns=['y', 'mkey', 'smiles']) for l in ('h', 'h_c1')])
    sm_h = sm_h[sm_h.y == 1].drop_duplicates('mkey')
    smi = {k: s for k, s in zip(sm_h.mkey, sm_h.smiles)}
    smi.update({metric.metric_key(s): s for s in jnp.tsmi})
    for k in hxk:
        if k not in smi:
            smi[k] = rs.smiles_orig.get(k)
    assert all(isinstance(smi.get(k), str) for k in hxk | hk), 'smiles の無い構造'
    e180c2b = hxm[hxm.usable & ~isnp & (hxm.layer == 'C2b')]
    sets['A'] = hk | npk
    sets['B1'] = sets['A'] | set(b1.key)
    sets['B1e'] = sets['B1'] | set(e180c2b.key)
    sets['B1all'] = sets['A'] | set(hx_all_use.key)
    res['e180c2b_queries_B1e'] = int(len(e180c2b))
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    allk = sorted(set().union(*sets.values()))
    fps, okk = [], []
    for k in allk:
        m = Chem.MolFromSmiles(smi[k])
        if m is not None:
            fps.append(gen.GetFingerprint(m)); okk.append(k)
    res['fp_fail'] = len(allk) - len(okk)
    assert len(okk) > 0.99 * len(allk)
    kix = {k: i for i, k in enumerate(okk)}
    ekeys = [metric.metric_key(s) for s in e.tsmi]
    e['key'] = ekeys
    res['e180_key_in_sets'] = {n: int(e.key.isin(s).sum()) for n, s in sets.items()}
    sims = np.zeros((len(e), len(okk)), np.float32)
    for i, s in enumerate(e.tsmi):
        sims[i] = DataStructs.BulkTanimotoSimilarity(gen.GetFingerprint(Chem.MolFromSmiles(s)), fps)
    out = {}
    for n, s in sets.items():
        cols = np.array([kix[k] for k in s if k in kix])
        mx = sims[:, cols].max(1)
        sb = mx >= 0.7
        out[n] = dict(n_learn_struct=int(len(cols)), sib_to_set=int(sb.sum()), nosib_to_set=int((~sb).sum()),
                      p048_nosib_and_sib_to_set=int((~e.sib_p048.values & sb).sum()),
                      p048_nosib_and_nosib_to_set=int((~e.sib_p048.values & ~sb).sum()))
    res['e180_sib'] = dict(n=1572, p048_sib=int(e.sib_p048.sum()), p048_nosib=int((~e.sib_p048).sum()), by_set=out,
                           rule='兄弟 = Morgan r2 2048 の Tc 最大 ≥ 0.7 (p048 の sib・p135-e180sib と同じ)。p048_* は train の folds 0-4 に対する固定の層、*_to_set は C の学習の構造に対する')
    json.dump(res, open(os.path.join(EV, 'cnt4.json'), 'w'), ensure_ascii=False, indent=1, default=int)
    print(json.dumps(res, ensure_ascii=False, indent=1, default=int))


if __name__ == '__main__':
    main()
