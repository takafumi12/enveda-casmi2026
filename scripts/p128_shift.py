"""PROP-128 smoke の「手元の δ の表 と 本番の ctab」のずれの量 (司令 11-04、H5b 不通過の後・LB の前、.venv、CPU)。

memory smoke-mismatch-must-update-forecast: H5b (NB の ctab の e1__ と手元の δ の表) が線で落ちた (stereo 付き SMILES の候補が分子の中の z を動かす、
h5b_diag.txt)。H5a (NB = 同じ集合の器) は全 run で通過 = 配線でなく学習・評価の表と本番のずれ → 量を測り、LB の前に帯を登録し直す。
  量: 正解のある smoke の lane (e180_400・rest_0〜2・jnp_c1・mb32) で、同じ 8 本の重み (Dataset の木、sha を照合) と同じ並べ方
      (c127.ranked_table → guard(θ) → cut 25) を NB の ctab の s̄・r̄ と、手元の δ の表に predict した s̄・r̄ に掛け、正解の key の RR を比べる
      (off = θ 0 = δ、on = θ 1.954 = δ+守り)。分子 = 両方の表に居る分子。正解 = 手元の表の y の行の mkey (NB の表の k と同じ key で引く)。
      1 位の一致率 (NB の 1 位の k = 手元の 1 位の k)、MRR の差 NB − 手元 を lane ごと・層ごとに、塊 (per_mol9 の cl) の paired bootstrap 2,000 回。
      分解: stereo の違う分子 (分子の SMILES の集合が違う) と同じ分子の 量 × 1 分子あたりの差。
  検査: 手元の側の RR = p128-s1b の dA (off)・dAg (on) と全分子一致 (同じ作り)。違えば帯を作らない。
  止める線 (司令 11-04): lane の MRR の差 (on・off) の CI の下端 < −0.02 なら帯を書かずに止める。
  帯: s1b の compare の各対の cells に、δ 側の腕 (dA = off・dAg = on) のずれを層ごとに足す: C2b = e180_400・rest_0〜2 の C2b の分子、C2a = mb32、
      jnp_c1 = jnp_c1、C1 (MM2-A)・j_c1np・j_c1x は smoke していない → jnp_c1 のずれを代理に (stereo の違う分子 0 の lane)。
      D3・D3_tt・D3_x2a = s1b と同じ式、CI = s1b の CI の半幅と ずれの SE を二乗和 (正規近似)。δ 側が引く側の対 (dAg-dA の dA 等) は符号を逆に。
出力: experiments/evidence/p128-smoke/shift.json (集計だけ、上書きしない、--force で)、分子ごとの表 data/processed/p128/smoke_shift/per_mol.parquet (git 外)
usage: scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p128_shift.py
"""
import argparse, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(ROOT, 'src')]
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import p128_identity as I  # noqa: E402
import c127  # noqa: E402

LANES = ['e180_400', 'rest_0', 'rest_1', 'rest_2', 'jnp_c1', 'mb32']
THETA = I.THETA_ON
STOP_LO = -0.02
NB_ = 2000; BSEED = 128
OUT = os.path.join(I.EV, 'shift.json')
PM = os.path.join(I.PR, 'p128/smoke_shift/per_mol.parquet')


def ranked(T, s, r):
    D = pd.DataFrame(dict(m=T.molecule_id.astype(str).values, s=s, r=r, a=T.A_a_rank.values, k=T.mkey.fillna('#' + T.key.astype(str)).values,
                          e1top=(T.e1_rank == 1).values, smiles=T.smiles.values, _row=np.arange(len(T))))
    R = c127.ranked_table(D)
    out = {}
    for nm, th in (('off', 0.0), ('on', THETA)):
        G, _ = c127.guard(R, th)
        out[nm] = {str(m): list(g.sort_values('pos').k.values) for m, g in c127.cut(G).groupby('m', sort=False)}
    return out


def rr(lst, t):
    if t is None or lst is None:
        return 0.0
    return 1.0 / (lst.index(t) + 1) if t in lst else 0.0


def boot(df, col, seed):
    """塊 (cl) の paired bootstrap の平均"""
    g = df.groupby('cl')[col].agg(['sum', 'count'])
    s, c = g['sum'].values, g['count'].values
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(g), size=(NB_, len(g)))
    return s[idx].sum(1) / c[idx].sum(1)


def summ(df, col, seed):
    if len(df) == 0:
        return dict(n=0)
    bb = boot(df, col, seed)
    return dict(n=int(len(df)), d=float(df[col].mean()), lo=float(np.percentile(bb, 2.5)), hi=float(np.percentile(bb, 97.5)), se=float(bb.std()),
                touched=int((df[col] != 0).sum()))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--force', action='store_true')
    ap.add_argument('--override-stop', default='', help='戻す線が発火しても帯を書く理由 (司令の判断のときだけ、shift.json に記録)'); a = ap.parse_args()
    assert a.force or not os.path.exists(OUT), ('上書きしない', OUT)
    B, FJ, lgbv = I.boosters()
    feats = FJ['feats']
    P9 = pd.read_parquet(os.path.join(I.PR, 'p128/s1b/per_mol9.parquet'))
    P9['molecule_id'] = P9.molecule_id.astype(str)
    rows = []
    for lane in LANES:
        T = pd.read_parquet(os.path.join(I.wk(lane), 'p128/ctab.parquet')); L = pd.read_parquet(os.path.join(I.PR, f'p128/feat/{lane}.parquet'))
        for X in (T, L):
            X['molecule_id'] = X.molecule_id.astype(str)
        X = L[feats]
        sL = np.vstack([b.predict(X) for b in B]).mean(0); rL = np.vstack([b.predict(X, raw_score=True) for b in B]).mean(0)
        RN, RL = ranked(T, T.s.values, T.r.values), ranked(L, sL, rL)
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
                r[f'nb_{nm}'] = rr(ln, t); r[f'lo_{nm}'] = rr(ll, t)
                r[f'top1_{nm}'] = bool(ln and ll and ln[0] == ll[0])
            r['s1b_dA'] = float(p9.at[m, 'dA']); r['s1b_dAg'] = float(p9.at[m, 'dAg'])
            rows.append(r)
        print('[p128 shift]', lane, 'mols', len(mols), 'T のみ', len(set(T.molecule_id) - set(L.molecule_id)), 'L のみ', len(set(L.molecule_id) - set(T.molecule_id)),
              'p9 に居ない', len(set(T.molecule_id) & set(L.molecule_id) - set(p9.index)), flush=True)
    D = pd.DataFrame(rows)
    for nm in ('off', 'on'):
        D[f'd_{nm}'] = D[f'nb_{nm}'] - D[f'lo_{nm}']
    os.makedirs(os.path.dirname(PM), exist_ok=True); D.to_parquet(PM, index=False)
    # 検査: 手元の側 = s1b の dA・dAg
    chk = dict(off_maxabs=float((D.lo_off - D.s1b_dA).abs().max()), on_maxabs=float((D.lo_on - D.s1b_dAg).abs().max()),
               off_ne=int(((D.lo_off - D.s1b_dA).abs() > 1e-12).sum()), on_ne=int(((D.lo_on - D.s1b_dAg).abs() > 1e-12).sum()))
    chk['pass_'] = bool(chk['off_ne'] == 0 and chk['on_ne'] == 0)
    print('[p128 shift] 手元の側 = s1b の dA・dAg', chk, flush=True)
    lanes = {}
    for i, lane in enumerate(LANES):
        X = D[D.lane == lane]
        o = dict(n=int(len(X)), n_smd=int(X.smd.sum()), n_truth_in=int(X.truth_in.sum()))
        for nm in ('off', 'on'):
            o[nm] = dict(mrr_nb=float(X[f'nb_{nm}'].mean()), mrr_local=float(X[f'lo_{nm}'].mean()), top1_agree=float(X[f'top1_{nm}'].mean()),
                         diff=summ(X, f'd_{nm}', BSEED + i), diff_smd=summ(X[X.smd], f'd_{nm}', BSEED + 100 + i), diff_same=summ(X[~X.smd], f'd_{nm}', BSEED + 200 + i))
            ds, dn = o[nm]['diff_smd'], o[nm]['diff_same']
            o[nm]['decomp'] = dict(smd=(ds['n'] / len(X)) * ds.get('d', 0.0), same=(dn['n'] / len(X)) * dn.get('d', 0.0),
                                   note='量 (割合) × 1 分子あたりの差、足すと diff')
        lanes[lane] = o
        print('[p128 shift]', lane, {nm: (round(o[nm]['diff']['d'], 4), round(o[nm]['diff']['lo'], 4), round(o[nm]['diff']['hi'], 4), round(o[nm]['top1_agree'], 3))
                                     for nm in ('off', 'on')}, 'smd', o['n_smd'], flush=True)
    stop = [(l, nm, lanes[l][nm]['diff']['lo']) for l in LANES for nm in ('off', 'on') if lanes[l][nm]['diff']['lo'] < STOP_LO]
    rep = dict(prop='PROP-128', stage='smoke-shift', lightgbm=lgbv, theta=THETA, stop_line=STOP_LO, check=chk, lanes=lanes, stop=stop)
    # 層ごとのずれ (δ 側の腕)
    lay = {}
    for nm in ('off', 'on'):
        c2b = D[D.lane.isin(['e180_400', 'rest_0', 'rest_1', 'rest_2']) & (D.layer == 'C2b')]
        lay[nm] = dict(C2b=summ(c2b, f'd_{nm}', 11), C2a=summ(D[D.lane == 'mb32'], f'd_{nm}', 12), jnp_c1=summ(D[D.lane == 'jnp_c1'], f'd_{nm}', 13))
        for c in ('C1', 'j_c1np', 'j_c1x'):
            lay[nm][c] = dict(lay[nm]['jnp_c1'], proxy='jnp_c1')
    rep['layer_shift'] = lay
    if stop and a.override_stop:
        rep['stop_override'] = dict(fired=stop, reason=a.override_stop)
    if (stop and not a.override_stop) or not chk['pass_']:
        rep['band'] = '作らない (' + ('止める線' if stop else '手元の側が s1b と違う') + ')'
    else:
        S = json.load(open(os.path.join(ROOT, 'experiments/evidence/p128-s1b/s1b.json')))['compare']
        arm = {'dA': 'off', 'dAg': 'on'}
        PAIRS = {'dAg-bAg': ('dAg', 'bAg'), 'dA-bA': ('dA', 'bA'), 'dAg-v5': ('dAg', 'v5'), 'dA-v5': ('dA', 'v5'), 'dAg-dA': ('dAg', 'dA')}
        F = {'D3': lambda r: 0.2 * r['C1'] + 0.3 * r['C2a'] + 0.3 * r['C2b'],
             'D3_tt': lambda r: 0.2 * (r['j_c1np'] + r['j_c1x']) / 2 + 0.3 * r['C2a'] + 0.3 * r['C2b'],
             'D3_x2a': lambda r: 0.2 * r['C1'] + 0.3 * r['C2b']}
        band = {}
        for k, (x, y) in PAIRS.items():
            cells = S[k]['all']['cells']
            sh = {c: 0.0 for c in cells}; se = {c: 0.0 for c in cells}
            for sgn, side in ((1, x), (-1, y)):
                if side in arm:
                    for c in cells:
                        sh[c] += sgn * lay[arm[side]][c]['d']; se[c] = float(np.hypot(se[c], lay[arm[side]][c]['se']))
            o = dict(cells={c: dict(s1b=cells[c]['d'], shift=sh[c], new=cells[c]['d'] + sh[c]) for c in cells})
            for nm, f in F.items():
                old = S[k]['all'][nm]
                pt = f(sh)
                # 代理の層 (C1・j_*) は jnp_c1 と同じ量 = 完全相関として源ごとに重みを足してから二乗和
                src = {}
                for c, w in W[nm].items():
                    sc = 'C2b' if c == 'C2b' else 'C2a' if c == 'C2a' else 'jnp_c1'
                    src[sc] = src.get(sc, 0.0) + w * se[c]
                sesh = float(np.sqrt(sum(v ** 2 for v in src.values())))
                se_old = (old['hi'] - old['lo']) / 2 / 1.96
                s_new = float(np.hypot(se_old, sesh)); c_new = old['d'] + pt
                o[nm] = dict(s1b=old, shift=float(pt), shift_se=sesh, new=dict(d=c_new, lo=c_new - 1.96 * s_new, hi=c_new + 1.96 * s_new))
            band[k] = o
        rep['band'] = band
        rep['band_note'] = ('s1b の手元の対に、δ 側の腕の「本番の ctab − 手元の表」のずれを層ごとに足した帯 (LB の前に登録)。C1 (MM2-A)・J は smoke していないので jnp_c1 のずれを代理。'
                            'β″_abs+守り・v5 の側の本番のずれは入れていない (PROP-127 の smoke の帯の側)。τ・σ_T4 は s1b と同じく入れていない')
    json.dump(rep, open(OUT, 'w'), indent=1, ensure_ascii=False, default=str)
    print('[p128 shift] stop', stop, 'band', 'yes' if isinstance(rep['band'], dict) else rep['band'], flush=True)
    if isinstance(rep['band'], dict):
        for k, v in rep['band'].items():
            print('[p128 shift] band', k, {nm: (round(v[nm]['s1b']['d'], 4), '→', round(v[nm]['new']['d'], 4), [round(v[nm]['new']['lo'], 4), round(v[nm]['new']['hi'], 4)]) for nm in F}, flush=True)


W = {'D3': {'C1': 0.2, 'C2a': 0.3, 'C2b': 0.3}, 'D3_tt': {'j_c1np': 0.1, 'j_c1x': 0.1, 'C2a': 0.3, 'C2b': 0.3}, 'D3_x2a': {'C1': 0.2, 'C2b': 0.3}}

if __name__ == '__main__':
    main()
