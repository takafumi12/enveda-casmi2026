"""PROP-143 段 2 skew の分子ごとの内訳 (記述、司令の問い (3)): 1 lane (既定 mb32) で C+守りの RR を m・up1・qfull の 3 表で分子ごとに並べる。
skew.py の fz_tables と同じ表 (identity は skew.py で済み) を使い、動いた分子だけを出す。evidence は p143-skew/skew_mol_<lane>.json (分子の id と RR だけ、SMILES は書かない)
usage: P136XR_VAR=R-fz P136XR_REG=1 P143_TAG=final PYTHONHASHSEED=0 PYTHONPATH=<wt>/src scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p143/skew_mol.py [lane]
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import skew as SK  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import lightgbm as lgb  # noqa: E402

XR, FX = SK.XR, SK.FX


def main(l):
    feats, _ = FX.FA.feats_mono()
    ft = json.load(open(os.path.join(SK.ROOT, 'experiments/evidence/p143-s1/final_theta.json')))
    th = float(ft['theta_Rm']['theta_rule_value'])
    pr_m = FX.load_pred('NP_full'); seeds = pr_m['seeds']; assert len(seeds) == 16
    AD = os.path.join(XR.OUTD, 'arms', 'NP_full')
    B = {sd: lgb.Booster(model_file=os.path.join(AD, 'models', f'NP_full_finaltrain_s{sd}.txt')) for sd in seeds}
    SK.S2.set_partner(XR.E1W_R)
    Ts = pd.read_parquet(os.path.join(SK.SKEW, 'feat', f'{l}.parquet'))
    Tm = pd.read_parquet(os.path.join(XR.FEAT_V, f'{l}.parquet'))
    TT, _ = SK.fz_tables(l, Ts)
    ps = {v: dict(seeds=seeds, n_trees=pr_m['n_trees'], pred={l: {sd: (B[sd].predict(T_[feats]), B[sd].predict(T_[feats], raw_score=True)) for sd in seeds}})
          for v, T_ in TT.items()}
    ke = sorted(set(FX.fe_lane(l).molecule_id))
    ag = {'m': FX.agg_arm('NP_full', th, ke, n=16, lane=l, pr=pr_m)}
    for v in TT:
        ag[v] = FX.agg_arm('NP_full', th, ke, n=16, lane=l, pr=ps[v])
    rows = []
    for i, k in enumerate(ke):
        r = dict(mol=str(k))
        for v in ('m', 'up1', 'qfull'):
            r[f'on_{v}'] = float(ag[v]['on'][i]); r[f'off_{v}'] = float(ag[v]['off'][i]); r[f'fire_{v}'] = bool(ag[v]['fire'][i])
        rows.append(r)
    D = pd.DataFrame(rows)
    D['d_qm'] = D.on_qfull - D.on_m; D['d_qu'] = D.on_qfull - D.on_up1; D['d_um'] = D.on_up1 - D.on_m
    mv = D[(D.d_qm.abs() > 1e-9) | (D.d_qu.abs() > 1e-9) | (D.d_um.abs() > 1e-9)].sort_values('d_qm')
    n = len(D)
    out = dict(lane=l, n_mol=n, d_qfull_minus_m=float(D.d_qm.mean()), d_qfull_minus_up1=float(D.d_qu.mean()), d_up1_minus_m=float(D.d_um.mean()),
               moved=mv.round(4).to_dict('records'),
               contrib_top1_qm=float(mv.d_qm.min() / n) if len(mv) else 0.0,
               d_qm_without_worst1=float(D.d_qm.drop(D.d_qm.idxmin()).sum() / n),
               d_qm_without_worst2=float(D.d_qm.drop(D.d_qm.nsmallest(2).index).sum() / n))
    os.makedirs(SK.EVP, exist_ok=True)
    json.dump(out, open(os.path.join(SK.EVP, f'skew_mol_{l}.json'), 'w'), indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in out.items() if k != 'moved'}), flush=True)
    print(mv.round(4).to_string(index=False), flush=True)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'mb32')
