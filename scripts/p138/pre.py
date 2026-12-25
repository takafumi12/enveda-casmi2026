"""PROP-138 承認の前の棚卸し 0a〜0c の集計 (遠い帯の差は計算しない)。

入力: tc.py の data/processed/p138/tc_*.parquet、K1 の保存物 (p125/smoke/per_mol_*・p128/smoke_shift/per_mol)、登録した帯 (band.json)
  0a  セルごとの遠い帯の n (線 0.70、参照 up)・2 つの参照 (up / old) で帯が入れ替わる割合・5 帯と 0.55 の n (記述)
  0b  K1 の対の棚卸し: 登録した中心をセル (C2a・C2b) と全体 (D3_tt = 0.2·C1 登録値 + 0.3·C2a + 0.3·C2b) で保存物から再計算、
      全体 0.0005・セル 0.001 以内で合う対だけ残す。対ごとの x^A・s^A・z^A と群の x̄^A・s̄^A・z^A (塊の bootstrap 2,000、対の間で添字を共有)
      K2 (EV1 の 4 腕) の保存物の列と A′ の一致
  0c  無作為の帯: 層ごとに遠い帯の n に合わせて塊を無作為に足した偽の遠い帯 2,000 本で T = sign(ȳ)·(z^F − z^A) の分布
      (初めに 100 本で時間を測る)。test の C2 の代理の近さの分布 (COCONUT 2,000・EV1 の源ごと・np-examples)
  ※ 実際の遠い帯の分子の差 (D_far、x^F) は計算しない。実際の遠い帯の印は n を数えるのにだけ使う
出力: experiments/evidence/p138-pre/{pre.json, rand_T.json}、data/processed/p138/k1_permol.parquet (git 外)
usage: scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p138/pre.py
"""
import json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'src'))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from casmi import roles as RO  # noqa: E402

PR = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed')
P138 = os.path.join(PR, 'p138')
EVD = os.path.join(ROOT, 'experiments/evidence')
EV = os.path.join(EVD, 'p138-pre')
CUT, CUT2 = 0.70, 0.55
BINS = [-1, 0.40, 0.55, 0.70, 0.85, 1.01]; BLAB = ['<0.40', '0.40-0.55', '0.55-0.70', '0.70-0.85', '>=0.85']
N_MIN = 10                     # 遠い帯の n がこれ未満のセルは A・F の両方から外す (R5)
SWAP_MAX = 0.15                # 2 つの参照で帯が入れ替わる割合の線 (論点 6)
W = {'C2a': 0.3, 'C2b': 0.3}
NB, NR, SEED_B, SEED_R = 2000, 2000, 1380, 1381
TOL_CELL, TOL_ALL = 0.001, 0.0005
LANES_C2 = ['mb32', 'e180_400', 'rest_0', 'rest_1', 'rest_2']

# LB の対 (submission-*-lb の metric.lb、相手は α_d 0.393 submission-p121-lb)
K1_ALL = [
    dict(pair='bp_allow', name='β′ − α_d', lb_id='submission-p125b-lb', y=-0.027, band='p125-smoke/band.json', path=('arms', 'bp_allow')),
    dict(pair='c_rel', name='C_rel − α_d', lb_id='submission-p125d-lb', y=-0.018, band='p125-smoke/band.json', path=('arms', 'c_rel')),
    dict(pair='delta', name='δ − α_d', lb_id='submission-p128d-lb', y=-0.032, band='p128-smoke/band.json', path=('band_vs_alpha_d', 'd')),
]
K1_OUT = [
    dict(name='β″_abs+守り − α_d', lb_id='submission-p127-lb', y=-0.031,
         why='登録した中心 (p127-smoke band_vs_alpha_d) が「C − α_d の全分子 + 守り − C の読む半分」の合成 (p127 型) で 1 列の差で書けない (§2.1)'),
    dict(name='δ+守り − α_d', lb_id='submission-p128g-lb', y=-0.021,
         why='登録した中心 (p128-smoke band_vs_alpha_d.g) が δ − α_d の全分子 + 守り − δ の読む半分の合成 (p127 型)。層ごとの全分子の差 layer_all_arm_minus_ref は登録されているが中心ではない'),
    dict(name='δ_J+守り − α_d', lb_id='submission-p130-lb', y=-0.024, why='登録した中心の相手が δ+守り (submission-p130-rule)。α_d 相手の中心は台帳に無い'),
    dict(name='束+守り − α_d', lb_id='submission-p129-lb', y=-0.030, why='登録した中心の相手が δ+守り (submission-p129-rule)。α_d 相手の中心は台帳に無い'),
    dict(name='D+守り − α_d', lb_id='submission-p129d-lb', y=-0.031, why='登録した中心の相手が δ_J+守り / δ+守り (submission-p129d-rule)。α_d 相手の中心は台帳に無い'),
]


def dig(d, path):
    for p in path:
        d = d[p]
    return d


def load_k1():
    a = pd.concat([pd.read_parquet(os.path.join(PR, f'p125/smoke/per_mol_{l}.parquet')) for l in LANES_C2])
    d = pd.read_parquet(os.path.join(PR, 'p128/smoke_shift/per_mol.parquet'), columns=['lane', 'molecule_id', 'layer', 'nb_off'])
    m = a.merge(d, on=['lane', 'molecule_id'], how='left', suffixes=('', '_128'))
    assert m.nb_off.notna().all() and (m.layer == m.layer_128).all(), 'p125 と p128 の smoke の分子・層が合わない'
    m['d_bp_allow'] = m.nb_bp_allow - m.nb_alpha_d
    m['d_c_rel'] = m.nb_c_rel - m.nb_alpha_d
    m['d_delta'] = m.nb_off - m.nb_alpha_d         # δ (守り off、p128d) − α_d (p125 の submission_alpha_d、p128 の smoke も同じ csv)
    tc = pd.read_parquet(os.path.join(P138, 'tc_d3.parquet'), columns=['lane', 'molecule_id', 'cl', 'tc_up', 'tc_old'])
    m = m.merge(tc, on=['lane', 'molecule_id'], how='left')
    assert m.tc_up.notna().all() and m.cl.notna().all()
    for c in ('nb_alpha_d', 'nb_bp_allow', 'nb_c_rel', 'nb_off'):
        assert m[c].notna().all() and m[c].between(0, 1).all(), c
    return m[m.layer.isin(['C2a', 'C2b'])].reset_index(drop=True)


def boot_counts(cl, rng):
    """層の塊 cl (配列) → (塊の一覧, 分子→塊の添字, B×C の重複回数)"""
    u, inv = np.unique(cl, return_inverse=True)
    W_ = rng.multinomial(len(u), np.full(len(u), 1 / len(u)), size=NB).astype(np.float64)
    return u, inv, W_


def main():
    t0 = time.time()
    out = dict(prop='PROP-138', id='p138-pre', stage='承認の前の棚卸し 0a〜0c (遠い帯の差は見ない)', cut=CUT, ref_main='up', n_min=N_MIN)
    # ---------------- 0a ----------------
    ev = pd.read_parquet(os.path.join(P138, 'tc_ev1.parquet'))
    st = pd.read_parquet(RO.RV / 'structs.parquet', columns=['group_id', 'key', 'role'])
    ev = ev.merge(st[st.role == 'dev'][['group_id', 'key']], on='key', how='left', validate='one_to_one'); lay = pd.read_parquet(os.path.join(PR, 'p135/lb/c0/ev1_agg.parquet'), columns=['molecule_id', 'layer', 'source'])
    gi = ev.group_id.astype(int)
    e_id = 'E_' + gi.astype(str); j_id = 'J_' + gi.map(lambda g: f'{g:06d}')     # J-alt 由来は J_<6 桁>
    ev['molecule_id'] = np.where(e_id.isin(set(lay.molecule_id)), e_id, j_id)
    ev = ev.merge(lay.rename(columns={'layer': 'layer_eval', 'source': 'source_eval'}), on='molecule_id', how='left')
    assert ev.layer_eval.notna().all() and len(ev) == 1571
    a0 = dict(ev1_layer_eq_layer0=bool((ev.layer_eval == ev.layer0).all()), ev1_source_eq=bool((ev.source_eval == ev.source).all()))

    def cells(df, laycol):
        r = {}
        for l, g in df.groupby(laycol):
            far_up = g.tc_up < CUT; far_old = g.tc_old < CUT
            r[l] = dict(n=int(len(g)), n_far=int(far_up.sum()), n_far055=int((g.tc_up < CUT2).sum()),
                        n_far_old=int(far_old.sum()), swap=round(float((far_up != far_old).mean()), 4),
                        tc_up_med=round(float(g.tc_up.median()), 3), tc_old_med=round(float(g.tc_old.median()), 3),
                        bands5=pd.cut(g.tc_up, BINS, labels=BLAB).value_counts().reindex(BLAB).astype(int).to_dict())
        return r
    a0['ev1'] = cells(ev, 'layer_eval')
    k1 = load_k1()
    k1['cell'] = np.where(k1.lane == 'mb32', 'C2a', 'C2b')
    assert (k1.cell == k1.layer).all()
    a0['d3_k1_cells'] = cells(k1, 'cell')
    d3 = pd.read_parquet(os.path.join(P138, 'tc_d3.parquet'))
    a0['d3_lanes'] = cells(d3.assign(ll=d3.lane.str.replace(r'_\d$', '', regex=True) + '|' + d3.layer), 'll')
    jj = pd.read_parquet(os.path.join(P138, 'tc_j.parquet'))
    a0['j_c1'] = cells(jj, 'lane')
    swap_k1 = float(((k1.tc_up < CUT) != (k1.tc_old < CUT)).mean())
    a0['swap_k1_c2_all'] = round(swap_k1, 4)
    a0['swap_line'] = SWAP_MAX
    excl_cells = [c for c, v in a0['d3_k1_cells'].items() if v['n_far'] < N_MIN]
    a0['k1_cells_excluded'] = excl_cells
    a0['ev1_cells_excluded'] = [c for c in ('C2a', 'C2b') if a0['ev1'][c]['n_far'] < N_MIN]
    out['0a'] = a0
    print('0a', json.dumps({k: a0[k] for k in ('swap_k1_c2_all', 'k1_cells_excluded', 'ev1_cells_excluded')}, ensure_ascii=False), flush=True)

    # ---------------- 0b ----------------
    inv = []
    keep = []
    for p in K1_ALL:
        b = dig(json.load(open(os.path.join(EVD, p['band']))), p['path'])
        if 'parts' in b:
            reg = b['parts']['delta_minus_ref_all']; reg_c = dict(C1=reg['C1_np'], C2a=reg['C2a'], C2b=reg['C2b'], D3_tt=reg['D3_tt'])
        else:
            reg_c = dict(C1=b['C1_np'], C2a=b['G_C2a'], C2b=b['G_C2b'], D3_tt=b['D3_tt'])
        col = 'd_' + p['pair']
        rec = {l: float(k1.loc[k1.cell == l, col].mean()) for l in ('C2a', 'C2b')}
        tot = 0.2 * reg_c['C1'] + 0.3 * rec['C2a'] + 0.3 * rec['C2b']
        ok = all(abs(rec[l] - reg_c[l]) <= TOL_CELL for l in ('C2a', 'C2b')) and abs(tot - reg_c['D3_tt']) <= TOL_ALL
        inv.append(dict(name=p['name'], lb_id=p['lb_id'], y=p['y'], band=p['band'], registered=reg_c,
                        recomputed=dict(C2a=rec['C2a'], C2b=rec['C2b'], D3_tt=tot, C1='登録値 (J の再生、A・F に入れない)'),
                        maxabs_cell=max(abs(rec[l] - reg_c[l]) for l in ('C2a', 'C2b')), abs_total=abs(tot - reg_c['D3_tt']), kept=bool(ok)))
        if ok:
            keep.append(p)
    out['0b'] = dict(k1=inv, k1_excluded=K1_OUT, n_k1=len(keep))
    print('0b K1 残り', [p['name'] for p in keep], flush=True)
    assert len(keep) >= 1

    # x^A・s^A・z^A (塊の bootstrap、層ごとに独立に引いて足す、対の間で添字を共有)
    use = [c for c in ('C2a', 'C2b') if c not in excl_cells]
    rng = np.random.default_rng(SEED_B)
    B = {}
    for c in use:
        g = k1[k1.cell == c]
        u, ix, Wc = boot_counts(g.cl.values, rng)
        B[c] = dict(g=g, u=u, ix=ix, W=Wc, n_c=np.bincount(ix, minlength=len(u)).astype(float))
    pair_cols = ['d_' + p['pair'] for p in keep]

    def stat(col_vals_by_cell, mask_by_cell=None):
        """点 (B 無し) と bootstrap の B 本。mask_by_cell: cell → (R × C) の塊の 0/1 (無ければ全部)"""
        pt, bs = 0.0, 0.0
        for c in use:
            S = np.bincount(B[c]['ix'], weights=col_vals_by_cell[c], minlength=len(B[c]['u']))
            n = B[c]['n_c']
            if mask_by_cell is None:
                pt = pt + W[c] * S.sum() / n.sum()
                bs = bs + W[c] * (B[c]['W'] @ S) / (B[c]['W'] @ n)
            else:
                M = mask_by_cell[c]
                pt = pt + W[c] * (M @ S) / (M @ n)
                den = B[c]['W'] @ (M * n).T
                assert (den > 0).all(), f'{c}: bootstrap で偽の帯が空'
                bs = bs + W[c] * (B[c]['W'] @ (M * S).T) / den
        return pt, bs

    per = []
    for p, col in zip(keep, pair_cols):
        pt, bs = stat({c: B[c]['g'][col].values for c in use})
        per.append(dict(name=p['name'], y=p['y'], xA=float(pt), sA=float(bs.std(ddof=1)), zA=float(pt / bs.std(ddof=1))))
    dbar = {c: B[c]['g'][pair_cols].mean(axis=1).values for c in use}
    ptA, bsA = stat(dbar)
    sA = float(bsA.std(ddof=1)); zA = float(ptA / sA)
    ybar = float(np.mean([p['y'] for p in keep])); sgn = float(np.sign(ybar))
    out['0b'].update(cells_used=use, per_pair=per, group=dict(ybar=ybar, xA=float(ptA), sA=sA, zA=zA, sign_y=sgn),
                     a_def='0.3·C2a + 0.3·C2b (使うセルだけ、C1 は入れない)', boot=dict(n=NB, seed=SEED_B, unit='D3 の塊 cl (per_mol9)、層ごとに独立'))

    # K2 の保存物 (記述): 列と A′ の一致
    a = pd.read_parquet(os.path.join(PR, 'p135/lb/c0/ev1_agg.parquet')); b = pd.read_parquet(os.path.join(PR, 'p137/lb/ev1_mix.parquet'))
    mm = a.merge(b, on='molecule_id', suffixes=('', '_137'))
    out['0b']['k2'] = dict(files=['p135/lb/c0/ev1_agg.parquet', 'p137/lb/ev1_mix.parquet'], n=int(len(mm)),
                           aprime_g_maxabs=float((mm['A_prime+g'] - mm['A_prime+g_137']).abs().max()),
                           aprime_g_n_diff=int(((mm['A_prime+g'] - mm['A_prime+g_137']).abs() > 1e-12).sum()),
                           cols=dict(p135=[c for c in a.columns if c not in ('molecule_id', 'layer', 'source')], p137=['NP+g', 'A_prime+g']),
                           note='K2 は記述 (論点 7)。腕の水準の再現は段 0 で')

    # ---------------- 0c 無作為の帯 ----------------
    nfar = {c: a0['d3_k1_cells'][c]['n_far'] for c in use}
    rr = np.random.default_rng(SEED_R)

    def fake(R_):
        M, real_n = {}, {}
        for c in use:
            u = B[c]['u']; n = B[c]['n_c']; M_ = np.zeros((R_, len(u)))
            rn = []
            for r in range(R_):
                o = rr.permutation(len(u)); cs = np.cumsum(n[o]); k = int(np.searchsorted(cs, nfar[c])) + 1
                M_[r, o[:k]] = 1.0; rn.append(cs[k - 1])
            M[c] = M_; real_n[c] = rn
        return M, real_n
    t1 = time.time(); M, _ = fake(100); stat(dbar, M); t100 = time.time() - t1
    print(f'0c 100 本 {t100:.1f}s', flush=True)
    M, rn = fake(NR)
    ptF, bsF = stat(dbar, M)
    sF = bsF.std(axis=0, ddof=1); zF = ptF / sF
    T = sgn * (zF - zA)
    q = np.quantile(T, [0.025, 0.05, 0.10, 0.25, 0.5, 0.75, 0.90, 0.95, 0.975])
    out['0c'] = dict(n_rand=NR, seed=SEED_R, sec_100=round(t100, 2), n_far_target=nfar,
                     n_fake_mean={c: float(np.mean(rn[c])) for c in use}, n_fake_max={c: float(np.max(rn[c])) for c in use},
                     T_quantiles=dict(zip(['q025', 'q05', 'q10', 'q25', 'q50', 'q75', 'q90', 'q95', 'q975'], [float(x) for x in q])),
                     T_mean=float(T.mean()), T_sd=float(T.std(ddof=1)),
                     zF_rand_quantiles=[float(x) for x in np.quantile(zF, [0.05, 0.5, 0.95])],
                     reading='段 0 の本読み: 実際の T を T_rand と比べ、F < A = T < 0 かつ P(T_rand ≤ T) ≤ 0.05、F > A = T > 0 かつ P(T_rand ≥ T) ≤ 0.10')
    json.dump(dict(prop='PROP-138', id='p138-pre', T_rand=[round(float(x), 6) for x in T], zA=zA, sign_y=sgn),
              open(os.path.join(EV, 'rand_T.json'), 'w'))

    # 0c test の C2 の代理の近さの分布
    co = pd.read_parquet(os.path.join(P138, 'tc_coco.parquet'))

    def dist(x):
        x = np.asarray(x)
        return dict(n=int(len(x)), far070=round(float((x < CUT).mean()), 3), far055=round(float((x < CUT2).mean()), 3),
                    med=round(float(np.median(x)), 3), q25=round(float(np.quantile(x, 0.25)), 3), q75=round(float(np.quantile(x, 0.75)), 3))
    px = {'COCONUT 2,000 (train に居ない)': dist(co.tc_up)}
    for (l, s), g in ev.groupby(['layer_eval', 'source']):
        px[f'EV1 {l} {s}'] = dist(g.tc_up)
    for l in ('C2a', 'C2b'):
        px[f'EV1 {l} 全体'] = dist(ev[ev.layer_eval == l].tc_up)
    px['K1 C2a (mb32)'] = dist(k1[k1.cell == 'C2a'].tc_up); px['K1 C2b (e180・rest)'] = dist(k1[k1.cell == 'C2b'].tc_up)
    px['COCONUT (参照 old)'] = dist(co.tc_old)
    out['0c']['proxy_tc_up'] = px
    k1[['lane', 'molecule_id', 'cell', 'cl', 'tc_up', 'tc_old'] + pair_cols].to_parquet(os.path.join(P138, 'k1_permol.parquet'), index=False)
    out['sec'] = round(time.time() - t0)
    json.dump(out, open(os.path.join(EV, 'pre.json'), 'w'), ensure_ascii=False, indent=1)
    print(json.dumps({k: out[k] for k in ('0b', '0c')}, ensure_ascii=False)[:4000])


if __name__ == '__main__':
    main()
