"""PROP-147 段 3: lane rm の panel 11,101 問い → 表 10,989 問いの欠けを段ごとに数え、層 (kind・layer・side・library・source) の偏りを見る。

段: panel → qz (skip_zero_z) → feat117 (候補 0 件) → a_out → smi → feat120 → cands → jobs → feat_r (lib0 の落とし)。
偏りの読み: 欠けの割合を層ごとに出し、全体の欠けの率との差を二項の z で並べる (記述)。y の正解の行が表に在るかも数える (自然被覆)。
出力: experiments/evidence/p147-s3/rm_drop.json
"""
import json, os, pickle, sys
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
R = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed', 'p147', 'rm')
EV = os.path.join(ROOT, 'experiments', 'evidence', 'p147-s3', 'rm_drop.json')


def mols(path, col='molecule_id'):
    return set(pd.read_parquet(path, columns=[col])[col].unique())


def main():
    M = pd.read_parquet(os.path.join(R, 'panel', 'meta.parquet'))
    assert len(M) == 11101 and M.molecule_id.is_unique, len(M)
    meta117 = json.load(open(os.path.join(R, 'feat117', 'meta.json'))) if os.path.exists(os.path.join(R, 'feat117', 'meta.json')) else {}
    stages = [('panel', set(M.molecule_id))]
    stages.append(('feat117', mols(os.path.join(R, 'feat117', 'rm.parquet'))))
    stages.append(('a_out', mols(os.path.join(R, 'a_out', 'rm.parquet'))))
    stages.append(('smi', mols(os.path.join(R, 'smi', 'rm.parquet'))))
    stages.append(('feat120', mols(os.path.join(R, 'feat120', 'rm.parquet'))))
    stages.append(('cands', mols(os.path.join(R, 'cands', 'rm.parquet'))))
    J = pickle.load(open(os.path.join(R, 'hfeat_m', 'jobs', 'rm.pkl'), 'rb'))
    if isinstance(J, dict) and 'jobs' in J:
        J = J['jobs']
    jm = set()
    for j in (J if isinstance(J, list) else J.values() if isinstance(J, dict) else []):
        if isinstance(j, dict) and 'q' in j:
            jm.add(j['q'])
        elif isinstance(j, (tuple, list)) and j and isinstance(j[0], str):
            jm.add(j[0])
    if isinstance(J, dict) and not jm:
        jm = set(k for k in J.keys() if isinstance(k, str) and k.startswith('Rm_'))
    if jm:
        stages.append(('jobs', jm))
    F = pd.read_parquet(os.path.join(R, 'feat_r', 'rm.parquet'), columns=['molecule_id', 'y'])
    stages.append(('feat_r', set(F.molecule_id.unique())))

    skip_zero = set(meta117.get('lanes', {}).get('rm', {}).get('skip_zero_z', []))
    out = dict(n_panel=len(M), stages=[], by=dict())
    prev = stages[0][1]
    lost_at = {}
    for nm, s in stages:
        assert s <= stages[0][1], (nm, 'panel に無い問い', len(s - stages[0][1]))
        lost = prev - s
        assert not (s - prev), (nm, '前の段に無い問いが増えた', len(s - prev))
        for m in lost:
            lost_at[m] = nm
        out['stages'].append(dict(stage=nm, n=len(s), lost=len(lost)))
        prev = s
    final = stages[-1][1]
    M['lost_at'] = M.molecule_id.map(lost_at).fillna('kept')
    # 100 件超の段 (feat117) の内訳: qz の skip_zero_z と候補 0 件
    M.loc[M.molecule_id.isin(skip_zero), 'lost_at'] = 'feat117_skip_zero_z'
    M.loc[M.lost_at == 'feat117', 'lost_at'] = 'feat117_zero_cand'
    out['lost_at'] = M.lost_at.value_counts().to_dict()
    p_all = (M.lost_at != 'kept').mean()
    out['frac_lost'] = float(p_all)
    for col in ['kind', 'layer', 'side', 'library', 'source', 'regime', 'hide']:
        g = M.groupby(col).agg(n=('molecule_id', 'size'), lost=('lost_at', lambda x: int((x != 'kept').sum())))
        g['frac'] = g.lost / g.n
        g['z'] = (g.frac - p_all) / np.sqrt(p_all * (1 - p_all) / g.n)
        out['by'][col] = {str(k): dict(n=int(r.n), lost=int(r.lost), frac=round(float(r.frac), 5), z=round(float(r.z), 2))
                          for k, r in g.sort_values('n', ascending=False).iterrows()}
    # 落ちた問いの構造: 同じ構造の他の問いは残っているか
    lostM = M[M.lost_at != 'kept']
    kept_keys = set(M[M.lost_at == 'kept'].key)
    out['lost_struct'] = dict(n_keys=int(lostM.key.nunique()), keys_with_no_kept_query=int(len(set(lostM.key) - kept_keys)),
                              n_struct_panel=int(M.key.nunique()), n_struct_kept=int(len(kept_keys)))
    out['lost_kind_x_stage'] = {f'{a}|{b}': int(v) for (a, b), v in lostM.groupby(['kind', 'lost_at']).size().items()}
    # 自然被覆: 表に正解の行 (y) が在る問い
    yy = F.groupby('molecule_id').y.max()
    Mk = M[M.lost_at == 'kept'].copy()
    Mk['has_y'] = Mk.molecule_id.map(yy).fillna(0).astype(int)
    out['kept_has_y_by_layer'] = {str(k): dict(n=int(len(g)), has_y=int(g.has_y.sum()), frac=round(float(g.has_y.mean()), 4))
                                  for k, g in Mk.groupby('layer')}
    out['lost_ids'] = {k: sorted(lostM[lostM.lost_at == k].molecule_id.tolist()) for k in lostM.lost_at.unique()}
    os.makedirs(os.path.dirname(EV), exist_ok=True)
    json.dump(out, open(EV, 'w'), ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k not in ('lost_ids',)}, ensure_ascii=False, indent=1)[:6000])


if __name__ == '__main__':
    sys.exit(main())
