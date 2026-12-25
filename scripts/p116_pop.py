"""PROP-116 段 0a (`p116-pop`): 母集団 P = pool_v1 ∪ PC の索引 ∪ e2 の DB の大きさ・重複・PC の索引の外の割合・J の正解の所属 (.venv、rdkit 2026.3.3)。

e2 の DB は v5 の run が読む bank そのもの (casmi_engine.build_pool と同じ足し方): COCONUT bank (coco_meta 436,387) + ChEBI/LMSD (bio_meta)
+ PubChemLite (pubchemlite_meta) + train 構造 (label_keys)。key は保存の key 列を使わず casmi.metric.metric_key で計算する (キャッシュ
data/processed/p116/e2db_keys.parquet)。pool_v1 の key 列は metric_key (pool.py)。
J の除き (B2、rules.json の J_exclusion): j_exclude() が唯一の定義。J の key (split_v2 の J-e180・J-alt・J-np・J-c1 の metric_key) を
train 由来の部分 (pool_v1 の src 1 = train だけの行・e2 の DB の train 構造・library) から除き、構造 DB 由来の部分 (src 2/3 = COCONUT・
COCONUT bank・ChEBI/LMSD・PCL・PC の索引) には残す。
PC の索引の外の割合 (P1): 各部分から無作為に N_SAMPLE 構造を取り、p114_proxy.one (±10 ppm → 重原子の組成 → 骨格 → metric_key) で PC の索引に居るか。
J-e180・J-np の正解の所属: p114_proxy.one + J の除き後の pool (src 2/3 の行だけ) と e2 の DB (train 構造を除く)。
出力: experiments/evidence/p116-pop/pop.json (数だけ)、data/processed/p116/{e2db_keys,pop_member,pop_sample}.parquet (git 外)
usage: CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p116_pop.py
"""
import json, os, pickle, sys, time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'src')); sys.path.insert(0, HERE)
MAIN = os.path.realpath(os.path.join(ROOT, 'data')); PR = os.path.join(MAIN, 'processed')
OUT = os.path.join(PR, 'p116'); os.makedirs(OUT, exist_ok=True)
EV = os.path.join(ROOT, 'experiments/evidence/p116-pop'); os.makedirs(EV, exist_ok=True)
A = os.path.join(PR, 'kaggle_assets')
E2 = dict(coco=os.path.join(A, 'casmi26-p103-assets/coconut-casmi26-candidates/coco_meta.pkl'),
          bio=os.path.join(A, 'casmi26-p103-assets/casmi-chebi-lmsd-structures/bio_meta.pkl'),
          pcl=os.path.join(A, 'casmi26-p103-pcl/pubchemlite_meta.pkl'))
N_SAMPLE = 1000
SEED = 20261101
J_PANELS = ('J-e180', 'J-alt', 'J-np', 'J-c1')


def j_keys():
    """split_v2 の J 系 panel の正解の metric_key の集合 (J の除きの対象)"""
    pn = pd.read_parquet(os.path.join(PR, 'splits/split_v2/panels.parquet'), columns=['panel', 'group_id'])
    g = pd.read_parquet(os.path.join(PR, 'splits/split_v2/groups.parquet'), columns=['group_id', 'metric_key'])
    gid = set(pn[pn.panel.isin(J_PANELS)].group_id.unique())
    ks = set(g[g.group_id.isin(gid)].metric_key.dropna().astype(str))   # group の全行の key (1 group に複数の表記がありうる)
    assert len(ks) > 3000, len(ks)
    return ks


def j_exclude(keys, train_only, J):
    """J の除きの唯一の定義: 残す行の mask。train 由来だけの行 (train_only) で key が J のものを落とす"""
    keys = np.asarray(keys, dtype=object); train_only = np.asarray(train_only, bool)
    return ~(train_only & np.isin(keys, list(J)))


def _mk(s):
    from casmi.metric import metric_key
    try:
        return metric_key(s)
    except Exception:
        return None


def e2db(workers):
    """e2 の DB の 3 部分の (part, smiles, key)。key は metric_key (キャッシュ)"""
    cache = os.path.join(OUT, 'e2db_keys.parquet')
    if os.path.exists(cache):
        return pd.read_parquet(cache)
    rows = []
    for part, f in E2.items():
        m = pickle.load(open(f, 'rb'))
        rows.append(pd.DataFrame(dict(part=part, smiles=np.asarray(m['smiles'], object), bank_key=np.asarray(m['keys'], object))))
    D = pd.concat(rows, ignore_index=True)
    from multiprocessing import get_context
    with get_context('fork').Pool(workers) as P:
        D['key'] = P.map(_mk, list(D.smiles), chunksize=500)
    D.to_parquet(cache, index=False)
    return D


def main():
    t0 = time.time()
    workers = int(os.environ.get('CASMI_MAX_WORKERS', '16'))
    from casmi.metric import rdkit_version_ok
    assert rdkit_version_ok()
    J = j_keys()
    pool = pd.read_parquet(os.path.join(PR, 'candidate_db/pool_v1/pool.parquet'), columns=['key', 'smiles', 'mass'])
    pm = pd.read_parquet(os.path.join(A, 'casmi26-p103-assets/casmi26-v2-pool/pool_meta.parquet'), columns=['key', 'src', 'train_sid'])
    assert len(pool) == len(pm) == 712916 and set(pool.key) == set(pm.key), 'pool_v1 と v5 の pool_meta の key の集合が食い違う'
    pool['src'] = pm.set_index('key').src.reindex(pool.key).values   # 行の並びは v2 の規則で違う → key で結ぶ
    trk = set(pd.read_parquet(os.path.join(PR, 'label_keys.parquet'), columns=['metric_key']).metric_key.dropna().astype(str))
    D = e2db(workers)
    n_none = int(D.key.isna().sum())
    assert n_none < 0.01 * len(D), f'e2 の DB の key の失敗 {n_none}'
    D = D.dropna(subset=['key'])
    S = dict(n_J_keys=len(J), n_train_keys=len(trk))
    # ---- 大きさと重複 (metric key)
    pk = set(pool.key)
    S['pool_v1'] = dict(n=len(pool), n_key=len(pk), src=pool.src.value_counts().to_dict(),
                        src_defn='1 = train だけ・2 = COCONUT だけ・3 = 両方・4 = その他 (pool_meta)')
    parts = {p: set(g.key) for p, g in D.groupby('part')}
    e2k = set().union(*parts.values()) | trk
    S['e2db'] = {p: dict(n=int((D.part == p).sum()), n_key=len(parts[p]), in_pool=round(len(parts[p] & pk) / len(parts[p]), 4),
                         in_train=round(len(parts[p] & trk) / len(parts[p]), 4)) for p in parts}
    S['e2db']['train'] = dict(n_key=len(trk), in_pool=round(len(trk & pk) / len(trk), 4))
    S['e2db_union'] = dict(n_key=len(e2k), in_pool=round(len(e2k & pk) / len(e2k), 4), not_in_pool=len(e2k - pk))
    S['pool_or_e2'] = dict(n_key=len(pk | e2k))
    S['bank_key_vs_metric_key_mismatch'] = round(float((D.bank_key != D.key).mean()), 4)
    # ---- J の除きの健全性
    keep_pool = j_exclude(pool.key, pool.src == 1, J)
    S['J_exclusion'] = dict(pool_dropped=int((~keep_pool).sum()), pool_J_left_train_only=int(((pool.src == 1) & pool.key.isin(J) & keep_pool).sum()),
                            pool_J_left_struct_db=int((pool.src.isin([2, 3, 4]) & pool.key.isin(J)).sum()),
                            train_J=len(trk & J), e2_struct_db_J={p: len(parts[p] & J) for p in parts})
    assert S['J_exclusion']['pool_J_left_train_only'] == 0
    # ---- PC の索引の外の割合 (標本)
    import p114_proxy as px
    px._init()
    rng = np.random.default_rng(SEED)
    smp = []
    for nm, sub in (('pool_src1', pool[pool.src == 1]), ('pool_src2', pool[pool.src == 2]), ('pool_src3', pool[pool.src == 3])):
        s = sub.iloc[rng.choice(len(sub), N_SAMPLE, replace=False)]
        smp.append(pd.DataFrame(dict(part=nm, smiles=s.smiles.values, key=s.key.values)))
    for p in parts:
        sub = D[D.part == p].drop_duplicates('key')
        s = sub.iloc[rng.choice(len(sub), N_SAMPLE, replace=False)]
        smp.append(pd.DataFrame(dict(part=p, smiles=s.smiles.values, key=s.key.values)))
    smp = pd.concat(smp, ignore_index=True)
    from multiprocessing import get_context
    t1 = time.time()
    with get_context('fork').Pool(workers) as P:
        res = P.map(px.one, list(zip(smp.smiles, smp.key)), chunksize=4)
    R = pd.DataFrame(res)
    smp['ok'] = R.ok.values; smp['pc'] = R.get('pc').values; smp['n_pc_win'] = R.get('n_pc_win').values
    smp.to_parquet(os.path.join(OUT, 'pop_sample.parquet'), index=False)
    S['pc_outside'] = {p: dict(n=int(g.ok.sum()), out=round(float(1 - g[g.ok].pc.fillna(False).mean()), 4),
                               n_pc_win_median=float(g[g.ok].n_pc_win.median())) for p, g in smp.groupby('part')}
    S['pc_outside_secs'] = round(time.time() - t1)
    # ---- J-e180・J-np の正解の所属 (J の除き後)
    pn = pd.read_parquet(os.path.join(PR, 'splits/split_v2/panels.parquet'))
    T = pn[pn.panel.isin(['J-e180', 'J-np'])][['panel', 'molecule_id', 'group_id', 'truth_smiles']].copy()
    T['tk'] = [_mk(x.split(',')[0]) for x in T.truth_smiles]
    assert all(k in J for k in T.tk), 'J の正解の key が J の集合に無い'
    assert T.tk.notna().all() and T.groupby('panel').size().to_dict() == {'J-e180': 1500, 'J-np': 250}
    with get_context('fork').Pool(workers) as P:
        res = P.map(px.one, list(zip(T.truth_smiles, T.tk)), chunksize=4)
    R = pd.DataFrame(res, index=T.index)
    T = T.join(R[['ok', 'pc', 'n_pc', 'n_pc_win', 'coco', 'chebi', 'pcl', 'ctype']])
    pool_struct = set(pool.key[pool.src.isin([2, 3, 4])])
    T['train'] = T.tk.isin(trk)
    T['pool_after_J'] = T.tk.isin(pool_struct)          # J の除き後の pool (train だけの行は J を落とした)
    T['e2bank'] = T.tk.isin(set().union(*parts.values()))  # e2 の DB の構造 DB の部分 (train 構造は J で除く)
    T['in_P'] = T.pool_after_J | T.e2bank | T.pc.fillna(False)
    T.to_parquet(os.path.join(OUT, 'pop_member.parquet'), index=False)
    S['J_truth'] = {p: dict(n=len(t), ok=int(t.ok.sum()), train=int(t.train.sum()), pool_after_J=int(t.pool_after_J.sum()),
                            e2bank=int(t.e2bank.sum()), coco=int(t.coco.fillna(False).sum()), chebi=int(t.chebi.fillna(False).sum()),
                            pcl=int(t.pcl.fillna(False).sum()), pc=int(t.pc.fillna(False).sum()), in_P=int(t.in_P.sum()),
                            not_in_P=int((~t.in_P).sum()), only_e2bank=int((t.e2bank & ~t.pc.fillna(False) & ~t.pool_after_J).sum()),
                            n_pc_win_median=float(t.n_pc_win.median())) for p, t in T.groupby('panel')}
    S['secs'] = round(time.time() - t0)
    S['versions'] = dict(e2db={k: os.path.relpath(v, MAIN) for k, v in E2.items()}, pool='candidate_db/pool_v1/pool.parquet (712,916)',
                         pc_index='pubchem_idx (p114_proxy と同じ、hform で絞る)', rdkit='2026.3.3')
    json.dump(S, open(os.path.join(EV, 'pop.json'), 'w'), indent=1, ensure_ascii=False, default=str)
    print(json.dumps(S, ensure_ascii=False, default=str)[:4000], flush=True)


if __name__ == '__main__':
    main()
