"""PROP-145 段 ③ (提出 NB): 提出用の C (NP_full@R-fz、PROP-143 の final、NB の 8 本と同じ OOF) に off (raw + w·pop0) を足した H の OOF から、
PROP-143 が θ 2.1472 を選んだのと同じ手順 (scripts/p136/fit_xr.py stage_final_theta = fit_x.theta_of、守りの相手 R_m) で θ を選び直す。
  identity: 足す前の OOF で theta_of を回し、PROP-143 の final_theta.json の値 (q50 = 2.1472138640841756) と一致を assert (外れたら値を読まずに止める)
  off: seed ごとに raw' = raw + w·pop0、prob' = sigmoid(raw')。pop0 = feat_r の pop (H の lane h・h_c1、(molecule_id, key) で引く、欠けは 0) = p145-s1 と同じ
出力: experiments/evidence/p145-smoke/nb_theta.json、data/processed/p145/nb/oof_off.pkl (git 外)
usage: PYTHONHASHSEED=0 PYTHONPATH=src CASMI_MAX_WORKERS=4 scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p145/nb_theta.py
"""
import json, os, pickle, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
os.environ['P136XR_VAR'] = 'R-fz'
sys.path.insert(0, os.path.join(ROOT, 'scripts/p136'))
import fit_xr as XR  # noqa: E402
assert XR.VAR == 'R-fz'
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import g0 as G0  # noqa: E402

FX, S2 = XR.FX, XR.S2
MAIN = XR.MAIN
OOF = os.path.join(MAIN, 'processed/p143/fit_xr/R-fz_final/arms/NP_full/oof.pkl')
TH143 = 2.1472138640841756
W = 0.15
OUT = os.path.join(MAIN, 'processed/p145/nb'); os.makedirs(OUT, exist_ok=True)
EV = os.path.join(ROOT, 'experiments/evidence/p145-smoke'); os.makedirs(EV, exist_ok=True)
T0 = time.time()


def log(*a):
    print(f'[p145 nb_theta {time.time()-T0:.0f}s]', *a, flush=True)


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def main():
    o = pickle.load(open(OOF, 'rb'))
    seeds = sorted(o['oof'])
    assert seeds == [7, 17, 27, 37, 47, 57, 67, 77], seeds   # NB の 8 本と同じ seed
    TT = pd.read_parquet(os.path.join(FX.P133, 'train.parquet'), columns=['qid', 'key', 'kind', 'lane', 'molecule_id'])
    ix = pd.Series(np.arange(len(TT)), index=pd.MultiIndex.from_arrays([TT.qid.values, TT.key.values]))
    assert ix.index.is_unique
    j = ix.reindex(pd.MultiIndex.from_arrays([np.asarray(o['qid']), np.asarray(o['key'])])).values
    assert not np.isnan(j).any(), 'OOF の行が train.parquet に無い'
    T = TT.iloc[j.astype(int)].reset_index(drop=True)
    assert (T.molecule_id.astype(str).values == np.asarray(o['molecule_id']).astype(str)).all()
    assert set(T.kind) == {'H'}, set(T.kind)
    pop = G0.attach_pop(T)
    p0 = np.nan_to_num(pop, nan=0.0)
    assert np.isfinite(pop).mean() > 0.5 and np.nanstd(pop) > 0
    for s in seeds:
        p_, r_ = o['oof'][s]
        assert float(np.max(np.abs(sig(r_) - p_))) < 1e-6, ('OOF の確率が sigmoid(raw) でない', s)
    S2.set_partner(XR.E1W_R)
    th0 = FX.theta_of(OOF)
    log('identity', th0['theta_sel'], th0['theta_value'])
    assert th0['theta_sel'] == 'q50' and th0['theta_value'] == TH143 and not th0['theta_fallback'], ('identity: PROP-143 の θ と違う', th0)
    oo = dict(o, oof={s: (sig(r + W * p0), r + W * p0) for s, (_, r) in o['oof'].items()})
    op = os.path.join(OUT, 'oof_off.pkl')
    pickle.dump(oo, open(op, 'wb'))
    S2.set_partner(XR.E1W_R)
    th1 = FX.theta_of(op)
    log('off', th1['theta_sel'], th1['theta_value'], 'fb', th1['theta_fallback'])
    res = dict(prop='PROP-145', id='p145-smoke', stage='提出 NB の θ (off の点で選び直し)', w=W, oof=os.path.relpath(OOF, MAIN), seeds=seeds,
               procedure='scripts/p136/fit_xr.py stage_final_theta と同じ: fit_x.theta_of (H の OOF の gap の格子 0・q25・q50・q75・q90・inf、半分で選び半分で読む、守りの相手 R_m)',
               pop=dict(rows=int(len(pop)), na=float(np.isnan(pop).mean()), src='feat_r の pop (lane h・h_c1、g0.attach_pop)、欠けは 0'),
               identity=dict(theta_sel=th0['theta_sel'], theta_value=th0['theta_value'], expect=TH143, pass_=True),
               theta_off=th1, theta_base=th0,
               choice=dict(theta=th1['theta_value'], sel=th1['theta_sel'], fallback=th1['theta_fallback'], delta_vs_143=th1['theta_value'] - TH143))
    json.dump(res, open(os.path.join(EV, 'nb_theta.json'), 'w'), indent=1, ensure_ascii=False, default=FX.FA._j)
    log('書いた', res['choice'])


if __name__ == '__main__':
    main()
