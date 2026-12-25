"""PROP-115 段 1 の採点 (`p115-id`・`p115-funnel`、.venv = rdkit 2026.3.3、casmi.metric の key)。

入力: data/processed/p115/s1/<lane>.jsonl (scripts/p115_funnel.py、v5 の設定の再計算) + data/processed/p115/s0_per_mol.parquet (段 0′ の分子ごとの表:
      層・塊・R の量・v5 の 25 本・post) + p114/member.parquet (正解の key)。規則は experiments/evidence/p115-rule/rules.json (動かさない)。
出力: experiments/evidence/p115-id/identity.json・experiments/evidence/p115-funnel/funnel.json (集計だけ)、
      分子ごとの表 data/processed/p115/s1_per_mol.parquet (git 外)
順位の使い方: K ≤ 1,000 は key の順位 (_k)、_k が None (= 1,000 個を数えて打ち切り) なら max(entry の順位, 1,001) を順位にする (K > 1,000 の格子は
              entry の順位 = 下界側、recall は下界)。
usage: scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p115_score.py
"""
import json, os, sys, time
from collections import Counter

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import p115_s0 as S0  # noqa: E402  (規則・bootstrap・格子の関数を共用)
from casmi import metric  # noqa: E402

PR = S0.PR; RULES = S0.RULES; LAYS = S0.LAYS; WNP = S0.WNP; WNP_RAW = S0.WNP_RAW; GRID = S0.GRID; NMIN = S0.NMIN
LANES = ('e180_400', 'rest_0', 'rest_1', 'rest_2')
EVI = os.path.join(ROOT, 'experiments/evidence/p115-id'); EVF = os.path.join(ROOT, 'experiments/evidence/p115-funnel')
T0 = time.time()


def log(*a):
    print(f'[p115 score {time.time()-T0:.0f}s]', *a, flush=True)


def rk(k, e):
    """key の順位 (≤ 1000) / 打ち切りなら max(entry, 1001) / どちらも無ければ NaN"""
    if k is not None and np.isfinite(k):
        return float(k)
    if e is not None and np.isfinite(e):
        return float(max(e, 1001))
    return np.nan


def _mk(job):
    tk, rows = job
    return [(metric.metric_key(s) == tk) for s in rows]


def main():
    os.makedirs(EVI, exist_ok=True); os.makedirs(EVF, exist_ok=True)
    rows = []
    for l in LANES:
        fn = os.path.join(PR, 'p115/s1', f'{l}.jsonl')
        if os.environ.get('P115_SCORE_PARTIAL') and not os.path.exists(fn):
            fn = fn + '.tmp'
            if not os.path.exists(fn):
                continue
        for ln in open(fn):
            try:
                r = json.loads(ln)
            except json.JSONDecodeError:
                assert os.environ.get('P115_SCORE_PARTIAL'), (fn, ln[:80])
                continue
            r['lane'] = l; rows.append(r)
    D = pd.DataFrame(rows)
    D['molecule_id'] = D.molecule_id.astype(str)
    S = pd.read_parquet(os.path.join(PR, 'p115/s0_per_mol.parquet'))
    S['molecule_id'] = S.molecule_id.astype(str)
    M = pd.read_parquet(os.path.join(PR, 'p114/member.parquet'))[['lane', 'molecule_id', 'tk', 'smiles']]
    M['molecule_id'] = M.molecule_id.astype(str)
    X = S.merge(M, on=['lane', 'molecule_id'], how='left').merge(D, on=['lane', 'molecule_id'], how='left', suffixes=('', '_s1'))
    if os.environ.get('P115_SCORE_PARTIAL'):   # 実装の試し (走行中の部分の行だけ)。本番では使わない
        X = X[X.n_window.notna()].reset_index(drop=True)
    else:
        assert X.n_window.notna().all(), f'段 1 の行が欠ける {int(X.n_window.isna().sum())}'
        assert len(X) == len(S) == 1572
    idn = dict(n=int(len(X)))

    # ---------------------------------------------------------- identity (§3.4 段 1)
    pcl = {}
    for l in LANES:
        pcl.update({(l, m): v for m, v in json.load(open(os.path.join(PR, 'p112/runs/9c', l, 'kroot/kaggle/working/pc_lists.json'))).items()})
    mis, mis_truth, fz_bad, pos_bad = [], [], [], []
    for r in X.itertuples():
        sv = pcl[(r.lane, r.molecule_id)]
        a, b = list(sv.get('pc_keys') or []), list(r.pc_keys) if isinstance(r.pc_keys, list) else []
        if a != b:
            mis.append(dict(lane=r.lane, molecule_id=r.molecule_id, n_saved=len(a), n_new=len(b), same_set=set(a) == set(b)))
            if (r.tk in a) != (r.tk in b):
                mis_truth.append(r.molecule_id)
        f0, f1 = sv.get('fz_top'), r.fz_top
        if (f0 is None) != (f1 is None or (isinstance(f1, float) and np.isnan(f1))) or (f0 is not None and abs(f0 - f1) > 1e-6):
            fz_bad.append(r.molecule_id)
        if r.in25:   # 保存の 25 本に正解 (member.tk) → 再計算の pass 2 の S の key の順位と位置が一致
            if not (r.p2_S_k == r.pos25):
                pos_bad.append(dict(molecule_id=r.molecule_id, pos25=int(r.pos25), p2_S_k=r.p2_S_k))
    idn['1_pc_keys_match_frac'] = 1 - len(mis) / len(X)
    idn['1_mismatch'] = mis; idn['1_mismatch_with_truth'] = mis_truth
    idn['2_pos25_vs_p2_S_k_bad'] = pos_bad
    idn['3_fz_top_bad'] = fz_bad
    # (4) z: 段 1 は run の p096_qz.npz (pc_runner の z そのもの) を使う → (1) が z の確認を兼ねる。R の z (p096/qz の 2 seed の平均) との差を記述
    d = np.load(os.path.join(PR, 'p112/runs/9c/e180_400/kroot/kaggle/working/p096_qz.npz'))
    zr = dict(zip(d['molecule_id'].astype(str), d['z']))
    q7 = np.load(os.path.join(PR, 'p096/qz/e180_400_q_s7.npz')); q17 = np.load(os.path.join(PR, 'p096/qz/e180_400_q_s17.npz'))
    z7 = dict(zip(q7['molecule_id'].astype(str), q7['z'])); z17 = dict(zip(q17['molecule_id'].astype(str), q17['z']))
    dz = [float(np.abs(zr[m] - 0.5 * (z7[m] + z17[m])).max()) for m in zr if m in z7 and m in z17]
    idn['4_run_qz_vs_R_qz_e180_400'] = dict(n=len(dz), maxabs_median=float(np.median(dz)), maxabs_max=float(np.max(dz)))
    # (5) 負の対照 (pilot 20)
    nc = {}
    for t in ('pilot', 'pilot_shuf'):
        rr_ = [json.loads(x) for x in open(os.path.join(PR, 'p115/s1', f'e180_400_{t}.jsonl'))]
        nc[t] = dict(n=len(rr_), in25=int(sum(bool(x.get('truth_in25')) for x in rr_)),
                     r_full_e_median=float(np.median([x.get('r_full_e') or 10 ** 6 for x in rr_])))
    idn['5_negative_control'] = nc
    # (6) 正解の entry の照合: fwd (2025.03.6 の score_key) vs 2026.3.3 の metric key
    from multiprocessing import Pool
    jobs = [(r.tk, [s for _, s, _ in (r.skel_rows if isinstance(r.skel_rows, list) else [])]) for r in X.itertuples()]
    with Pool(int(os.environ.get('CASMI_MAX_WORKERS', '8'))) as P:
        mk = P.map(_mk, jobs, chunksize=8)
    n_row_mis, mol_mis, n_te26 = 0, [], []
    for r, m26 in zip(X.itertuples(), mk):
        fw = [bool(f) for _, _, f in (r.skel_rows if isinstance(r.skel_rows, list) else [])]
        b = sum(int(x != y) for x, y in zip(fw, m26))
        n_row_mis += b; n_te26.append(int(sum(m26)))
        if b:
            mol_mis.append(r.molecule_id)
    X['n_truth_entries_26'] = n_te26
    idn['6_truth_entry_fwd_vs_2026'] = dict(rows_mismatch=n_row_mis, mols_mismatch=len(mol_mis), examples=mol_mis[:10])
    ok = (idn['1_pc_keys_match_frac'] >= 0.99 and not mis_truth and not pos_bad and not fz_bad
          and nc['pilot_shuf']['in25'] < nc['pilot']['in25'] / 2)
    idn['pass'] = bool(ok)
    json.dump(idn, open(os.path.join(EVI, 'identity.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    log('identity', {k: (v if not isinstance(v, list) else len(v)) for k, v in idn.items() if k != '5_negative_control'}, nc)
    assert ok, 'identity 不通過 → invalid'

    # ---------------------------------------------------------- 分子ごとの v5 の量
    X['reach5'] = (X.n_truth_entries.fillna(0) > 0) & X.truth_hasfp.fillna(False).astype(bool) & ~X.truth_in_pool.fillna(False).astype(bool)
    X['inp2_5'] = X.reach5 & X.in_pass2.fillna(False).astype(bool)
    for c in ('p2_fz', 'p2_S', 'r_full', 'win_Snb', 'win_Swin', 'iso'):
        X[f'{c}_r'] = [rk(k, e) for k, e in zip(X[f'{c}_k'], X[f'{c}_e'])]
    X.drop(columns=['skel_rows', 'pc_keys']).to_parquet(os.path.join(PR, 'p115/s1_per_mol.parquet'))
    res = dict(rules='experiments/evidence/p115-rule/rules.json', identity='experiments/evidence/p115-id/identity.json', notes=[])
    C = X[X.layer == 'C2b'].reset_index(drop=True)
    lay = C.lay.values
    WB = S0.WBoot(C.cl.values)
    wE = {a: float((lay == a).mean()) for a in LAYS}
    reach = C.reach5.values; inp2 = C.inp2_5.values
    res['n'] = dict(C2b=int(len(C)), reach_v5=int(reach.sum()), reach_R=int(C.reach.sum()),
                    reach_by_layer={a: int((reach & (lay == a)).sum()) for a in LAYS}, inp2_by_layer={a: int((inp2 & (lay == a)).sum()) for a in LAYS})
    # 版の差 (索引 91.2M vs R 105.9M)
    both = C.reach.values & reach
    a_ = C.R_fz_rank.values.astype(float); b_ = C.p2_fz_e.values.astype(float)
    mm = both & np.isfinite(a_) & np.isfinite(b_)
    from scipy.stats import spearmanr
    res['version'] = dict(
        reach_agree=float((C.reach.values == reach).mean()), reach_R_not_v5=int((C.reach.values & ~reach).sum()), reach_v5_not_R=int((~C.reach.values & reach).sum()),
        in_pass2_agree_on_both=float((C.R_in_pass2.fillna(False).astype(bool).values[both] == inp2[both]).mean()),
        fz_rank_ratio_v5_over_R=dict(n=int(mm.sum()), median=float(np.median(b_[mm] / a_[mm])), q25=float(np.percentile(b_[mm] / a_[mm], 25)),
                                     q75=float(np.percentile(b_[mm] / a_[mm], 75)), spearman=float(spearmanr(a_[mm], b_[mm])[0])),
        n_window_ratio_median=float(np.median(C.n_window.values / np.maximum(C.R_n_window.values, 1))),
        key_over_entry_p2fz_median=float(np.nanmedian((C.p2_fz_k / C.p2_fz_e)[inp2 & C.p2_fz_k.notna().values])),
        nb25_truth_win_Snb_gt25=int((C.in25 & (C.win_Snb_k.fillna(10 ** 6) > 25)).sum()),
        nb25_truth_n=int(C.in25.sum()))
    log('版の差', res['version'])

    def spec_report(lm, w):
        pt, bt = S0.weighted(lm, w)
        lo, hi = S0.ci(bt)
        return dict(point=pt.tolist(), lo=lo.tolist(), hi=hi.tolist(),
                    by_layer={a: dict(n=lm[a][2], point=lm[a][0].tolist(), nshort=lm[a][2] < NMIN) for a in lm}), bt

    # ---------------------------------------------------------- (b)
    iso_r = C.iso_r.values; full_r = C.r_full_r.values
    d1 = (~inp2).astype(float)
    rb_iso = ((~inp2) & np.isfinite(C.iso_e.values.astype(float)) & (C.iso_e.values.astype(float) <= 1000)).astype(float)   # 規則の量の v5 版 (entry)
    rb_full = ((~inp2) & np.isfinite(full_r) & (full_r <= 1000)).astype(float)   # 全 bit の窓の key の順位 ≤ 1000 (確かめの量)
    lm_b = WB.layer_means(np.stack([d1, rb_iso, rb_full], 1), lay, reach)
    b = {}
    for wn, w in (('w_np', WNP), ('w_E180', wE), ('w_np_raw', WNP_RAW)):
        r_, _ = spec_report(lm_b, w)
        b[wn] = {nm: dict(point=r_['point'][i], lo=r_['lo'][i], hi=r_['hi'][i]) for i, nm in enumerate(('d1', 'r_b_iso', 'r_b_full'))}
        b[wn]['by_layer'] = {a: dict(n=v['n'], d1=v['point'][0], r_b_iso=v['point'][1], r_b_full=v['point'][2], nshort=v['nshort'])
                             for a, v in r_['by_layer'].items()}
    tb = RULES['specs']['b']['thr']; bb = RULES['specs']['b']['border']
    d1w = b['w_np']['d1']['point']; rbw = b['w_np']['r_b_iso']['point']; rbf = b['w_np']['r_b_full']['point']
    b['output_rule'] = 'keep' if d1w < tb['d1'] else ('switch' if rbw >= tb['r_b'] else 'keep_z_weak')
    b['output_full_check'] = 'keep' if d1w < tb['d1'] else ('switch' if rbf >= tb['r_b'] else 'keep_z_weak')
    b['border'] = bool(abs(d1w - tb['d1']) <= bb['d1'] or (d1w >= tb['d1'] and (abs(rbw - tb['r_b']) <= bb['r_b'] or abs(rbf - tb['r_b']) <= bb['r_b'])))
    dropped = reach & ~inp2
    b['dropped'] = dict(n=int(dropped.sum()), by_layer={a: int((dropped & (lay == a)).sum()) for a in LAYS},
                        w_share_MH=float(WNP['MH'] * lm_b['MH'][0][0] / max(d1w, 1e-12)),
                        full_le1000_by_layer={a: int((dropped & (lay == a) & (full_r <= 1000)).sum()) for a in LAYS},
                        r_full_quantiles={a: (np.nanpercentile(full_r[dropped & (lay == a)], [10, 25, 50, 75, 90]).tolist()
                                              if (dropped & (lay == a)).sum() else None) for a in LAYS})
    res['spec_b'] = b
    log('(b)', b['output_rule'], b['output_full_check'], 'd1_w', round(d1w, 4), 'r_b_iso', round(rbw, 4), 'r_b_full', round(rbf, 4), 'border', b['border'])

    # ---------------------------------------------------------- (a) 条件付きの recall (key の順位)
    def curve(rank):
        rank = np.asarray(rank, float)
        return np.stack([(np.isfinite(rank) & (rank <= K)).astype(float) for K in GRID], 1)

    def a_block(rank, mask, w, lab):
        lm = WB.layer_means(curve(rank), lay, mask)
        r_, bt = spec_report(lm, w)
        pt = np.array(r_['point'])
        ck80_b = np.array([x if x is not None else 10 ** 6 for x in (S0.k_at(bt[i], 0.80) for i in range(len(bt)))])
        return dict(cr=r_, CK80=S0.k_at(pt, 0.80), CK50=S0.k_at(pt, 0.50), CK80_ci=np.percentile(ck80_b, [2.5, 97.5]).tolist(),
                    knee=S0.knee(pt, 0.02), CK80_by_layer={a: S0.k_at(lm[a][0], 0.80) for a in lm}), lm
    A = {}
    a_main, lm_a = a_block(C.p2_fz_r.values, inp2, WNP, 'p2_fz')
    A['w_np'] = a_main
    A['w_E180'], _ = a_block(C.p2_fz_r.values, inp2, wE, 'p2_fz')
    A['w_np_raw'], _ = a_block(C.p2_fz_r.values, inp2, WNP_RAW, 'p2_fz')
    # 併記: S の順 (A が S で切るとき)・全 bit の窓 (前選別を替えたとき、分母 = 窓に届く分子)・窓に延ばした S
    A['S_order_w_np'], _ = a_block(C.p2_S_r.values, inp2, WNP, 'p2_S')
    A['full_window_w_np_denom_reach'], _ = a_block(C.r_full_r.values, reach, WNP, 'r_full')
    A['Snb_window_w_np_denom_reach'], _ = a_block(C.win_Snb_r.values, reach, WNP, 'win_Snb')
    A['entry_rank_p2fz_w_np'], _ = a_block(C.p2_fz_e.values.astype(float), inp2, WNP, 'p2_fz_e')
    # R の段 0′ の値 (同じ分子の集合でなく R の分母) との並び
    lm_abs = WB.layer_means(curve(C.p2_fz_r.values) * inp2[:, None], lay, reach)
    pt_abs, _ = S0.weighted(lm_abs, WNP)
    A['abs_recall_w_np'] = dict(point=pt_abs.tolist(), by_layer={a: lm_abs[a][0].tolist() for a in lm_abs})
    crw = np.array(a_main['cr']['point'])
    assert np.all(np.diff(crw) >= -1e-12) and np.all(np.diff(pt_abs) >= -1e-12), '単調でない'
    assert pt_abs[-1] <= 1 - d1w + 1e-9
    if crw[0] >= 0.80:
        K_out, a_rule = 25, 'K=25'
    elif crw[-1] >= 0.80:
        K_out, a_rule = a_main['CK80'], 'K=CK80_w'
    else:
        K_out, a_rule = a_main['knee'], 'knee (80% に届かない)'
    gi = GRID.index(K_out); ci80 = a_main['CK80_ci']
    span = (GRID.index(int(ci80[1])) - GRID.index(int(ci80[0]))) if (ci80[0] in GRID and ci80[1] in GRID) else 99
    # 規則の K の境は CK80_w の点で読む (K=25 も CK80_w=25 の点、考察レビュー B1 で直した。旧版は K=CK80_w の枝だけで判定)
    border_a = a_rule in ('K=25', 'K=CK80_w') and (crw[gi] < 0.85 or (gi > 0 and crw[gi - 1] >= 0.75) or span >= 2)
    A.update(output_K=K_out, rule=a_rule, border=bool(border_a), ci_span_steps=span)
    A['v5_recall25_cond_by_layer'] = {a: float(C.in25[inp2 & (lay == a)].mean()) for a in LAYS if (inp2 & (lay == a)).any()}
    res['spec_a'] = A
    log('(a)', a_rule, K_out, 'cr_w', np.round(crw, 3).tolist(), 'border', border_a, 'CK80_by_layer', a_main['CK80_by_layer'])

    # ---------------------------------------------------------- (c) 式の神託の天井 (key の順位)
    lm_i = WB.layer_means(curve(iso_r), lay, inp2)
    pti, bti = S0.weighted(lm_i, WNP); ptf, btf = S0.weighted(lm_a, WNP)
    dlt = pti - ptf; dlo, dhi = S0.ci(bti - btf)
    c = dict(delta_form={str(K): dict(point=float(dlt[GRID.index(K)]), lo=float(dlo[GRID.index(K)]), hi=float(dhi[GRID.index(K)])) for K in GRID},
             delta_by_layer={a: (lm_i[a][0] - lm_a[a][0]).round(4).tolist() for a in lm_i},
             n_negative=int((inp2 & np.isfinite(iso_r) & (iso_r > C.p2_fz_r.values)).sum()))
    dK = dlt[gi]; tc_ = RULES['specs']['c']['thr']
    c['output'] = 'not_needed' if dK < tc_['delta_form'] else 'candidate'
    c['border'] = bool(abs(dK - tc_['delta_form']) <= RULES['specs']['c']['border'])
    rf = C.r_form_S.values.astype(float)
    c['r_form_S'] = {a: dict(n=int((reach & (lay == a)).sum()), le1=float(np.mean(rf[reach & (lay == a)] <= 1)), le3=float(np.mean(rf[reach & (lay == a)] <= 3)),
                             median=float(np.nanmedian(rf[reach & (lay == a)]))) for a in LAYS if (reach & (lay == a)).any()}
    res['spec_c'] = c
    log('(c)', c['output'], 'Δ_form@K', round(float(dK), 4), '@25', round(float(dlt[0]), 4))

    # ---------------------------------------------------------- 知名度 (v5 の prior、規則の 0 区分の確かめ)
    tp = C.truth_pop.values.astype(float)
    res['pop_v5'] = dict(n=int(np.isfinite(tp).sum()), n_zero=int((tp[np.isfinite(tp)] <= 0).sum()),
                         quantiles=np.nanpercentile(tp, [0, 10, 50, 90, 100]).tolist())
    res['secs_s1'] = dict(median=float(C.secs.median()), sum=float(X.secs.sum()))
    json.dump(res, open(os.path.join(EVF, 'funnel.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    log('done')


if __name__ == '__main__':
    main()
