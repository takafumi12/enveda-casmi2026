"""PROP-130 smoke の「手元の δ_J の表 と 本番の ctab」のずれの量と帯の登録し直し (.venv、CPU、memory smoke-mismatch-must-update-forecast)。
scripts/p128_shift.py の型 (ranked・rr・summ を import、THETA は δ_J の θ q50 1.8899601718792158 に束縛し直す)。
  量: 正解のある smoke の lane (e180_400・rest_0〜2・jnp_c1・mb32) で、δ_J の 8 本 (Dataset の木、sha を照合) と同じ並べ方
      (c127.ranked_table → guard(θ) → cut 25) を NB の ctab の s̄・r̄ と、手元の表 p128/feat/<lane> に predict した s̄・r̄ に掛け、正解の key の RR を比べる
      (off = θ 0 = δ_J、on = θ 1.890 = δ_J+守り)。正解 = 手元の表の y の行の mkey。塊 (per_mol9 の cl) の paired bootstrap 2,000 回
  検査: 手元の側の RR = p130-s1b の per_mol9 の dJE (off)・dJEg (on) と全分子一致。違えば帯を作らない
  止める線 (STATE の handoff): lane の MRR の差 (on・off) の CI の下端 < −0.02 なら帯を書かずに止めて司令へ
  帯: submission-p130-rule (p130_band.py) と同じ式・同じ定数で、分子ごとの差 d = dJEg − dEg の δ_J 側を本番の値に差し替える
      (smoke の lane の分子は d + (nb_on − lo_on)、mm2a_0〜2 (C1 の A 型) は smoke していないので jnp_c1 のずれの平均を足す)。
      δ+守りの側の本番のずれは p128-smoke/shift.json で全 lane 0 (足さない)。元の band.json は上書きしない
出力: experiments/evidence/p130-smoke/shift.json (集計)・experiments/evidence/p130-rule/band_smoke.json (登録し直した帯)、
      分子ごとの表 data/processed/p130/smoke_shift/per_mol.parquet (git 外)
usage: scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p130_shift.py
"""
import argparse, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(ROOT, 'src')]
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import p130_identity as P  # noqa: E402  (p128_identity の大域を p130 に束縛し直す)
import p128_shift as S  # noqa: E402
import p128_band as BD  # noqa: E402

I = P.I
S.THETA = P.THETA_ON
LANES = S.LANES
STOP_LO = -0.02
PRM = '/path/to/enveda/data/processed'
OUT = os.path.join(P.EV, 'shift.json')
OUT_BAND = os.path.join(ROOT, 'experiments/evidence/p130-rule/band_smoke.json')
PM = os.path.join(I.PR, 'p130/smoke_shift/per_mol.parquet')
C2B = ['e180_400', 'rest_0', 'rest_1', 'rest_2']


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--force', action='store_true')
    ap.add_argument('--override-stop', default='', help='戻す線が発火しても帯を書く理由 (司令の判断のときだけ、shift.json に記録)'); a = ap.parse_args()
    assert a.force or not os.path.exists(OUT), ('上書きしない', OUT)
    assert S.THETA == 1.8899601718792158
    B, FJ, lgbv = P.boosters()
    feats = FJ['feats']
    P9 = pd.read_parquet(os.path.join(PRM, 'p130/s1b/per_mol9.parquet'))
    P9['molecule_id'] = P9.molecule_id.astype(str)
    rows = []
    for lane in LANES:
        T = pd.read_parquet(os.path.join(I.wk(lane), 'p128/ctab.parquet')); L = pd.read_parquet(os.path.join(PRM, f'p128/feat/{lane}.parquet'))
        for X in (T, L):
            X['molecule_id'] = X.molecule_id.astype(str)
        X = L[feats]
        sL = np.vstack([b.predict(X) for b in B]).mean(0); rL = np.vstack([b.predict(X, raw_score=True) for b in B]).mean(0)
        RN, RL = S.ranked(T, T.s.values, T.r.values), S.ranked(L, sL, rL)
        Ly = L[L.y.astype(int) == 1]
        tk = dict(zip(Ly.molecule_id, Ly.mkey.fillna('#' + Ly.key.astype(str))))
        smT = T.groupby('molecule_id').smiles.agg(lambda x: frozenset(x.fillna(''))); smL = L.groupby('molecule_id').smiles.agg(lambda x: frozenset(x.fillna('')))
        p9 = P9[P9.lane == lane].set_index('molecule_id')
        mols = sorted(set(T.molecule_id) & set(L.molecule_id) & set(p9.index))
        assert len(mols) > 0, lane
        for m in mols:
            t = tk.get(m)
            r = dict(lane=lane, molecule_id=m, layer=p9.at[m, 'layer'], cl=f'{lane}:{p9.at[m, "cl"]}', truth_in=t is not None, smd=bool(smT[m] != smL[m]))
            for nm in ('off', 'on'):
                ln, ll = RN[nm].get(m), RL[nm].get(m)
                r[f'nb_{nm}'] = S.rr(ln, t); r[f'lo_{nm}'] = S.rr(ll, t)
                r[f'top1_{nm}'] = bool(ln and ll and ln[0] == ll[0])
            r['s1b_dJE'] = float(p9.at[m, 'dJE']); r['s1b_dJEg'] = float(p9.at[m, 'dJEg'])
            rows.append(r)
        print('[p130 shift]', lane, 'mols', len(mols), 'T のみ', len(set(T.molecule_id) - set(L.molecule_id)), 'L のみ', len(set(L.molecule_id) - set(T.molecule_id)),
              'p9 に居ない', len(set(T.molecule_id) & set(L.molecule_id) - set(p9.index)), flush=True)
    D = pd.DataFrame(rows)
    for nm in ('off', 'on'):
        D[f'd_{nm}'] = D[f'nb_{nm}'] - D[f'lo_{nm}']
    os.makedirs(os.path.dirname(PM), exist_ok=True); D.to_parquet(PM, index=False)
    chk = dict(off_maxabs=float((D.lo_off - D.s1b_dJE).abs().max()), on_maxabs=float((D.lo_on - D.s1b_dJEg).abs().max()),
               off_ne=int(((D.lo_off - D.s1b_dJE).abs() > 1e-12).sum()), on_ne=int(((D.lo_on - D.s1b_dJEg).abs() > 1e-12).sum()))
    chk['pass_'] = bool(chk['off_ne'] == 0 and chk['on_ne'] == 0)
    print('[p130 shift] 手元の側 = s1b の dJE・dJEg', chk, flush=True)
    lanes = {}
    for i, lane in enumerate(LANES):
        X = D[D.lane == lane]
        o = dict(n=int(len(X)), n_smd=int(X.smd.sum()), n_truth_in=int(X.truth_in.sum()))
        for nm in ('off', 'on'):
            o[nm] = dict(mrr_nb=float(X[f'nb_{nm}'].mean()), mrr_local=float(X[f'lo_{nm}'].mean()), top1_agree=float(X[f'top1_{nm}'].mean()),
                         diff=S.summ(X, f'd_{nm}', S.BSEED + i), diff_smd=S.summ(X[X.smd], f'd_{nm}', S.BSEED + 100 + i),
                         diff_same=S.summ(X[~X.smd], f'd_{nm}', S.BSEED + 200 + i))
        lanes[lane] = o
        print('[p130 shift]', lane, {nm: (round(o[nm]['diff']['d'], 5), round(o[nm]['diff']['lo'], 5), round(o[nm]['diff']['hi'], 5), o[nm]['diff']['touched'],
                                          round(o[nm]['top1_agree'], 3)) for nm in ('off', 'on')}, 'smd', o['n_smd'], flush=True)
    stop = [(l, nm, lanes[l][nm]['diff']['lo']) for l in LANES for nm in ('off', 'on') if lanes[l][nm]['diff']['lo'] < STOP_LO]
    rep = dict(prop='PROP-130', stage='smoke-shift', lightgbm=lgbv, theta=S.THETA, stop_line=STOP_LO, check=chk, lanes=lanes, stop=stop)
    if stop and a.override_stop:
        rep['stop_override'] = dict(fired=stop, reason=a.override_stop)
    if (stop and not a.override_stop) or not chk['pass_']:
        rep['band'] = '作らない (' + ('止める線' if stop else '手元の側が s1b と違う') + ')'
    else:
        rep['band'] = os.path.relpath(OUT_BAND, ROOT)
        band(D)
    json.dump(rep, open(OUT, 'w'), indent=1, ensure_ascii=False, default=str)
    print('[p130 shift] stop', stop, 'band', rep['band'], flush=True)


def band(D):
    """p130_band.main と同じ式。d = dJEg − dEg の δ_J 側に本番のずれ (nb_on − lo_on) を足す"""
    assert not os.path.exists(OUT_BAND), f'{OUT_BAND} は書き済み (上書きしない)'
    Sx = pd.read_parquet(os.path.join(PRM, 'p130/s1b/per_mol9.parquet'))
    Sx['molecule_id'] = Sx.molecule_id.astype(str)
    sh = D.set_index(['lane', 'molecule_id']).d_on
    Sx['shift'] = [sh.get((l, m), np.nan) for l, m in zip(Sx.lane, Sx.molecule_id)]
    proxy = float(D.d_on[D.lane == 'jnp_c1'].mean())
    mm = Sx.lane.str.startswith('mm2a')
    assert Sx['shift'][~mm].notna().all(), 'smoke の lane の分子にずれが無い'
    Sx.loc[mm, 'shift'] = proxy
    Sx['d0'] = Sx.dJEg - Sx.dEg
    Sx['d'] = Sx.d0 + Sx['shift']
    c2a, c2b = Sx.d[Sx.lane == 'mb32'].values, Sx.d[Sx.lane.isin(C2B)].values
    assert len(c2a) == 32 and len(c2b) == 1572
    C1 = dict(A_mm2a=Sx.d[mm].values, B_jnp_c1=Sx.d[Sx.lane == 'jnp_c1'].values)
    old = json.load(open(os.path.join(ROOT, 'experiments/evidence/p130-rule/band.json')))
    res = dict(prop='PROP-130', stage='submission-p130-rule (smoke で登録し直し)', pair=old['pair'], lb_opp=old['lb_opp'], fixed=old['fixed'],
               shift=dict(mean_by_lane={l: float(D.d_on[D.lane == l].mean()) for l in LANES}, mm2a_proxy_jnp_c1=proxy,
                          note='δ_J+守りの本番 (NB の ctab) − 手元の RR。δ+守りの側は p128-smoke/shift.json で 0'), by={})
    # identity control: ずれ 0 で作り直すと元の band.json と一致する (同じ式の検査)
    z = dict(A_mm2a=Sx.d0[mm].values, B_jnp_c1=Sx.d0[Sx.lane == 'jnp_c1'].values)
    z2a, z2b = Sx.d0[Sx.lane == 'mb32'].values, Sx.d0[Sx.lane.isin(C2B)].values
    for k, c1 in z.items():
        b0 = BD.band(dict(C1=c1, C2a=z2a, C2b=z2b), dict(C1=float(c1.mean()), C2a=float(z2a.mean()), C2b=float(z2b.mean())),
                     0.2 * c1.mean() + 0.3 * z2a.mean() + 0.3 * z2b.mean(), 2 * BD.SIG ** 2, 'main')
        assert abs(b0['center'] - old['by'][k]['center']) < 1e-12 and all(abs(x - y) < 1e-12 for x, y in zip(b0['delta'], old['by'][k]['delta'])), (k, 'ずれ 0 で元の帯に戻らない')
    res['identity_zero_shift'] = True
    for k, c1 in C1.items():
        lay = dict(C1=c1, C2a=c2a, C2b=c2b)
        d3 = 0.2 * c1.mean() + 0.3 * c2a.mean() + 0.3 * c2b.mean()
        b = BD.band(lay, dict(C1=float(c1.mean()), C2a=float(c2a.mean()), C2b=float(c2b.mean())), d3, 2 * BD.SIG ** 2, 'main')
        b['lb'] = [old['lb_opp'] + b['delta'][0], old['lb_opp'] + b['delta'][1]]
        b['n'] = dict(C1=len(c1), C2a=len(c2a), C2b=len(c2b))
        b['old'] = dict(center=old['by'][k]['center'], delta=old['by'][k]['delta'])
        res['by'][k] = b
    A, Bj = res['by']['A_mm2a'], res['by']['B_jnp_c1']
    lo, hi = min(A['delta'][0], Bj['delta'][0]), max(A['delta'][1], Bj['delta'][1])
    res['main'] = dict(center_range=sorted([Bj['center'], A['center']]), band_delta=[lo, hi], band_lb=[old['lb_opp'] + lo, old['lb_opp'] + hi],
                       old=dict(band_delta=old['main']['band_delta'], band_lb=old['main']['band_lb']), reading=old['main']['reading'])
    json.dump(res, open(OUT_BAND, 'w'), indent=1, ensure_ascii=False, default=float)
    print('[p130 shift] band', json.dumps(res['main'], ensure_ascii=False, default=float), flush=True)


if __name__ == '__main__':
    main()
