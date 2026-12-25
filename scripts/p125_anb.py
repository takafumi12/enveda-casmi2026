"""PROP-125 段 2 (司令 11-03「A の列の許容」(ii)、rules_add3 aprime_effect): NB の run の A′ と判定の A′ の差がまとめた C に効く量 (.venv、CPU)。
6 lane: 「NB の run の A′ で作った特徴」= p125_identity.dry_feat (p121 の smoke の A.parquet + 判定の足し・frag・e1、器の dry と同じ表) と
        「判定の A′ の特徴」= data/processed/p125/c0/formula/feat_<lane>.parquet のそれぞれで、重み 16 本の 8 seed の点の平均 → p120_fit.ranks。
        判定の側の順位が per_mol.parquet の *_new と一致することを先に確かめる (器の自己検査)。
D3: 9 lane の per_mol で 6 lane だけ NB の A′ 側の RR に替えた腕 − 判定の腕 (他の lane は差 0)。J-c1np・J-c1x は NB の run が無いので差は定義で 0。
線 (rules_add3): 2 腕とも |D3 差| ≤ 0.002 かつ J の |差| ≤ 0.005。
出力: experiments/evidence/p125-smoke/aprime_effect.json
usage: CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p125_anb.py
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import p120_fit as FT  # noqa: E402
import p119_score as PS  # noqa: E402
import p125_identity as ID  # noqa: E402
from c125 import feat as CF  # noqa: E402


def attach_y(F, ref):
    """F に判定の y を (分子, key) で付ける。判定に無い行 (mb32 の A′ だけの行) は mkey が分子の正解の mkey と同じかで"""
    F = F.copy(); F['molecule_id'] = F.molecule_id.astype(str)
    R = ref[['molecule_id', 'key', 'y']].copy(); R['molecule_id'] = R.molecule_id.astype(str)
    M = F[['molecule_id', 'key']].merge(R.drop_duplicates(['molecule_id', 'key']), on=['molecule_id', 'key'], how='left', validate='many_to_one')
    assert len(M) == len(F)
    tk = ref[ref.y.astype(bool)].assign(molecule_id=lambda d: d.molecule_id.astype(str)).groupby('molecule_id').mkey.apply(set).to_dict()
    y = M.y.values.astype(object)
    miss = pd.isna(M.y).values
    for i in np.where(miss)[0]:
        y[i] = F.mkey.values[i] in tk.get(F.molecule_id.values[i], set())
    F['y'] = y.astype(bool)
    return F, int(miss.sum()), int(F.y.values[miss].sum())


def aprime_rows(F, ref):
    """NB の A′ − 判定の A′ の差を行・分子の数で (rules_add3 aprime_diff_descriptive)"""
    J = F.merge(ref, on=['molecule_id', 'key'], how='inner', suffixes=('_nb', ''))
    out = {}
    for c in ('lib', 'lib_rank', 'A_a', 'A_a_rank'):
        x, y = J[c + '_nb'].astype(float).values, J[c].astype(float).values
        d = ~((np.isnan(x) & np.isnan(y)) | (x == y))
        out[c] = dict(rows=int(d.sum()), mols=int(J.molecule_id[d].nunique()), max_abs=float(np.nanmax(np.abs(x - y))) if len(x) else 0.0)
    return out


def main():
    import lightgbm as lgb
    ID.mk_load()
    B = {arm: [lgb.Booster(model_file=os.path.join(ID.MODELS, f'{arm}_s{sd}.txt')) for sd in CF.SEEDS] for arm in CF.ARMS}
    CF.check_boosters(B)
    pm = pd.read_parquet(os.path.join(ID.REF, 'per_mol.parquet')); pm['molecule_id'] = pm.molecule_id.astype(str)
    S1 = pd.read_parquet(os.path.join(FT.PR, 'p119/s1_per_mol_final.parquet'), columns=['lane', 'molecule_id', 'cl'])
    S1['molecule_id'] = S1.molecule_id.astype(str)
    n0 = len(pm); pm = pm.merge(S1, on=['lane', 'molecule_id'], how='left', validate='one_to_one')
    assert len(pm) == n0 and pm.cl.notna().all(), 'per_mol に cl (bootstrap の群) が付かない'
    res = dict(prop='PROP-125', stage='p125 段 2 (ii) NB の A′ の効き (rules_add3 aprime_effect)', lanes={}, D3={}, J={})
    for arm in CF.ARMS:
        pm[arm + '_nbA'] = pm[arm + '_new'].values
    for lane in ID.LANES6:
        F, _ = ID.dry_feat(lane)
        ref = pd.read_parquet(os.path.join(ID.REF, f'feat_{lane}.parquet')); ref['molecule_id'] = ref.molecule_id.astype(str)
        F, n_add, n_add_y = attach_y(F, ref)
        sel = (pm.lane == lane).values
        mids = pm.molecule_id.values[sel]
        L = dict(rows_nb=int(len(F)), rows_ref=int(len(ref)), rows_nb_only=n_add, rows_nb_only_truth=n_add_y, aprime_rows=aprime_rows(F, ref))
        for arm, feats in CF.ARMS.items():
            pr = CF.predict_agg(B[arm], ref, feats); pn = CF.predict_agg(B[arm], F, feats)
            rr_ = FT.rr(pd.Series(FT.ranks(ref, pr)).reindex(mids).fillna(0).values)
            rn = FT.rr(pd.Series(FT.ranks(F, pn)).reindex(mids).fillna(0).values)
            self_ok = bool(np.allclose(rr_, pm[arm + '_new'].values[sel], atol=1e-12))
            assert self_ok, (lane, arm, '判定の側の再生が per_mol の *_new と合わない (器の自己検査)')
            pm.loc[sel, arm + '_nbA'] = rn
            mv = np.abs(rn - rr_) > 1e-12
            L[arm] = dict(n_mol=int(sel.sum()), rr_moved_mols=int(mv.sum()), rr_moved_truth_gain=int((rn > rr_ + 1e-12).sum()),
                          rr_moved_truth_loss=int((rn < rr_ - 1e-12).sum()), mean_rr_diff=float((rn - rr_).mean()), self_check=self_ok,
                          ex=[(m, float(a), float(b)) for m, a, b in zip(mids[mv][:5], rr_[mv][:5], rn[mv][:5])])
        res['lanes'][lane] = L
        print('[p125 anb]', lane, json.dumps({k: v for k, v in L.items() if k != 'aprime_rows'}, ensure_ascii=False, default=str)[:900], flush=True)
    for arm in CF.ARMS:
        c = PS.contrast(pm, arm + '_nbA', arm + '_new')
        res['D3'][arm] = dict(nbA_minus_ref=c['D3']['d'], lo=c['D3']['lo'], hi=c['D3']['hi'],
                              cells={k: c[k]['d'] for k in c if isinstance(c[k], dict) and 'd' in c[k] and k != 'D3'},
                              rr_moved_mols=int((np.abs(pm[arm + '_nbA'] - pm[arm + '_new']) > 1e-12).sum()))
        res['J'][arm] = dict(j_c1np=0.0, j_c1x=0.0, note='NB の run が無く A′ の差を当てられない → 定義で 0')
    dmax = max(abs(v['nbA_minus_ref']) for v in res['D3'].values())
    res['line'] = dict(D3_abs_max=dmax, J_abs_max=0.0, D3_line=0.002, J_line=0.005, pass_=bool(dmax <= 0.002),
                       decision='帯の中心は判定の基準のまま (NB の A′ の効きは S3 に入るものとして記述)' if dmax <= 0.002 else '線を超えた → 帯の中心を NB の A′ 側で登録し直すかを司令へ')
    os.makedirs(ID.EV, exist_ok=True)
    json.dump(res, open(os.path.join(ID.EV, 'aprime_effect.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    print('[p125 anb]', json.dumps(dict(D3={a: {k: v for k, v in d.items() if k != 'cells'} for a, d in res['D3'].items()}, line=res['line']), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
