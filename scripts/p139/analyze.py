"""PROP-139 考察の段 (.venv・CPU、学習なし、記述): 段 2 (`p139-s2`) の tie の中身を分子と候補の単位でほどく。

(A) proxy の強さ (モデルなし): N1p の正解が同じ式の群の中で proxy の GL の 1 位になる率を、実の MH の GL (MH の分子)・
    模擬 90 分子の実の GL と proxy・無作為 (1 / 群の大きさ) と並べ、「理想の点 (U) の何割か」= (率 − 無作為) / (1 − 無作為) を出す
(B) 分子ごとの機序 (NPX の 10 本 × 8 seed 平均、腕 I と base): 採点した (割り, 半分) ごとに 守りなしの正解の位置・守りつきの位置・
    発火・engine 1 の 1 位が正解か・C の 1 位の候補 を取り、分子で平均。RR が動いた分子を「守りなしで動いた / 守りだけで動いた」に分け、
    C1 の下がった分子は (i) C の 1 位が正解だった → proxy が別の候補を上げた (ii) 守りの発火が変わった に分ける。
    上げた候補の proxy の GL の群の中の順位と正解の順位を並べる
(C) 守りの E180 の 2 lane の N1p を NH4 だけ / WL を含む に分けた差 (攻めの土台の E180 の N1 の得は WL だけから、`p097-g0`)
出力: experiments/evidence/p139-analyze/analyze.json、分子ごとの表は data/processed/p139/analyze/ (git 外)
usage: CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p139/analyze.py [--stage main|review1]
      (review1 = 考察レビュー 1 巡目の反映、保存した表から、review1.json)
"""
import json
import os
import pickle
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'scripts/p137')); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, 'scripts'))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import fit_x as FX  # noqa: E402
import gate0_count as G0  # noqa: E402
import gate_u as GU  # noqa: E402
import judge as JG  # noqa: E402
import lightgbm as lgb  # noqa: E402
from c127.guard import ranked_table, guard  # noqa: E402

F4, FA = FX.F4, FX.FA
PR = JG.PR
EV = os.path.join(ROOT, 'experiments/evidence/p139-analyze')
OUTP = os.path.join(PR, 'p139/analyze')
GL4, SPL, LAY = GU.GL4, FX.SPL, JG.LAY
T0 = time.time()


def log(*a):
    print(f'[p139 analyze {time.time() - T0:.0f}s]', *a, flush=True)


def truth_rank(df, col):
    """分子ごとに 正解の行の群 (同じ式) の中の col の順位 (1 = 最大)・群の大きさ。正解が無い / 点が無い分子は落とす"""
    out = []
    for m, g in df.groupby('m', sort=False):
        t = g[g.y]
        if not len(t):
            continue
        t = t.iloc[0]
        gg = g[(g.formula == t.formula) & np.isfinite(g[col])]
        if len(gg) < 2 or not np.isfinite(t[col]):
            continue
        k = gg.drop_duplicates('k')
        rk = int((k[col] > t[col]).sum()) + 1   # 同点は正解に有利 (上の数 + 1)
        out.append(dict(m=m, rank=rk, n=len(k)))
    return pd.DataFrame(out)


def strength(tr):
    """群の中の 1 位の率と 無作為の期待、理想の何割か"""
    if not len(tr):
        return None
    p1 = float((tr['rank'] == 1).mean()); pr = float((1 / tr.n).mean())
    return dict(n=len(tr), top1=round(p1, 3), rand=round(pr, 3), frac_of_ideal=round((p1 - pr) / (1 - pr), 3),
                med_rank=float(tr['rank'].median()), med_n=float(tr.n.median()))


def mol_table(R, X, th):
    """ranked_table の R と guard の後の X → 分子ごとの 守りなしの正解位置・守りつきの位置・発火・e1 の 1 位が正解・C の 1 位の k"""
    t_off = R[R.y].groupby('m').pos.min()
    t_on = X[X.y].groupby('m').pos.min()
    top = R[R.pos == 1].set_index('m')
    e1 = R[R.e1top.astype(bool)].groupby('m').head(1).set_index('m')
    return pd.DataFrame(dict(off=t_off, on=t_on, top_k=top.k, top_y=top.y, e1_y=e1.y.reindex(top.index)))


def main():
    os.makedirs(EV, exist_ok=True); os.makedirs(OUTP, exist_ok=True)
    pj = os.path.join(EV, 'analyze.json')
    feats, _ = FA.feats_mono()
    E, ke, mk = FX.frame(); lay = dict(zip(ke, E.layer.values))
    X = pickle.load(open(os.path.join(PR, 'p137/fit/s1/res.pkl'), 'rb')); TH, US = X['TH'], X['USE']
    Fe = FX.fe_lane('ev1')
    A = pd.read_parquet(os.path.join(F4.FEAT, 'ev1.parquet'), columns=sorted(set(feats) | {'molecule_id', 'formula', 'gl'}))
    A['molecule_id'] = A.molecule_id.astype(str)
    assert (A.molecule_id.values == Fe.molecule_id.values).all()
    T = pd.read_parquet(os.path.join(PR, 'p134/panels/ev1/test.parquet'), columns=['molecule_id', 'adduct', 'ionization_mode'])
    T['molecule_id'] = T.molecule_id.astype(str)
    mt = G0.mol_type(T); n1p = set(mt.index[mt == 'N1p']); mh = set(mt.index[mt == 'MH'])
    pos = T.ionization_mode.astype(str).str.lower().str.startswith('pos')
    sim = sorted(mh & set(T.molecule_id[pos & T.adduct.isin(G0.PROXY)]))
    assert len(n1p) == 176 and len(sim) == 90
    Tp = T[T.molecule_id.isin(n1p) & T.adduct.isin(G0.PROXY)]
    kinds = Tp.groupby('molecule_id').adduct.agg(lambda a: 'NH4_only' if set(a) == {'[M+NH4]+'} else 'WL')
    rows = np.where(A.molecule_id.isin(n1p).values)[0]
    raw_I = JG.px_raw('ev1', A.molecule_id.values[rows], Fe.smiles.values[rows])
    rows_s = np.where(A.molecule_id.isin(sim).values)[0]
    raw_S = JG.px_raw('ev1_sim', A.molecule_id.values[rows_s], Fe.smiles.values[rows_s], prefix='sim:')
    k_all = Fe.mkey.fillna('#' + Fe.key).values
    # ---- (A) proxy の強さ
    base_df = pd.DataFrame(dict(m=A.molecule_id.values, formula=A.formula.values, y=Fe.y.values.astype(bool), k=k_all, gl=A.gl.values))
    dN = base_df.iloc[rows].assign(px=raw_I); dS = base_df.iloc[rows_s].assign(px=raw_S)
    dM = base_df[base_df.m.isin(mh)]
    trN = truth_rank(dN, 'px'); trM = truth_rank(dM, 'gl'); trSr = truth_rank(dS, 'gl'); trSp = truth_rank(dS, 'px')
    trN['kind'] = trN.m.map(kinds); trN['layer'] = trN.m.map(lay)
    A_ = dict(n1p_px=strength(trN), mh_real=strength(trM), sim_real=strength(trSr), sim_px=strength(trSp),
              n1p_px_nh4only=strength(trN[trN.kind == 'NH4_only']), n1p_px_wl=strength(trN[trN.kind == 'WL']))
    for c in LAY:
        A_[f'n1p_px_{c}'] = strength(trN[trN.layer == c])
        A_[f'mh_real_{c}'] = strength(trM[trM.m.map(lay) == c])
    log('(A)', json.dumps(A_, ensure_ascii=False))
    # ---- (B) 分子ごとの機序
    f4 = GU.fill_gl(A, A.index[rows], raw_I)
    XI = A.iloc[rows][feats].copy(); XI[GL4] = f4.values
    kearr = np.array(ke); rec = []
    for r in SPL:
        for h in (0, 1):
            nm = f'NPX_{r}_h{h}'
            pr = FX.load_pred(nm); sd = pr['seeds'][:8]
            P_ = np.vstack([pr['pred']['ev1'][x][0] for x in sd]); R_ = np.vstack([pr['pred']['ev1'][x][1] for x in sd])
            md = os.path.join(FX.OUT, 'arms', nm, 'models')
            Pk, Rk = P_.copy(), R_.copy()
            for i, x in enumerate(sd):
                b = lgb.Booster(model_file=os.path.join(md, f'{nm}_crossonly_s{x}.txt'))
                Pk[i][rows] = b.predict(XI); Rk[i][rows] = b.predict(XI, raw_score=True)
            th = TH[nm]['theta_value']
            use = set(kearr[US[r][h]]) & n1p
            for arm, (s, rr) in dict(base=(P_.mean(0), R_.mean(0)), I=(Pk.mean(0), Rk.mean(0))).items():
                Dd = pd.DataFrame(dict(m=Fe.molecule_id.values, s=s, r=rr, a=Fe.A_a_rank.values, k=k_all, e1top=(Fe.e1_rank == 1).values,
                                       y=Fe.y.values.astype(bool), smiles=Fe.smiles.values))
                Dd = Dd[Dd.m.isin(use)]
                Rt = ranked_table(Dd); Xg, info = guard(Rt, th)
                mt_ = mol_table(Rt, Xg, th)
                mt_['fire'] = info.fire.reindex(mt_.index).astype(bool); mt_['gap'] = info.gap.reindex(mt_.index)
                mt_ = mt_.reindex(sorted(use))
                mt_['arm'] = arm; mt_['model'] = nm
                rec.append(mt_.reset_index().rename(columns={'index': 'm'}))
            log(nm, '済み')
    D = pd.concat(rec, ignore_index=True)
    D['rr_off'] = np.where((D.off >= 1) & (D.off <= 25), 1 / D.off, 0.0); D['rr_on'] = np.where((D.on >= 1) & (D.on <= 25), 1 / D.on, 0.0)
    W = D.pivot_table(index=['m', 'model'], columns='arm', values=['rr_off', 'rr_on', 'fire', 'top_y', 'e1_y', 'off', 'on'], aggfunc='first')
    W.columns = [f'{a}_{b}' for a, b in W.columns]; W = W.reset_index()
    tk = D.pivot_table(index=['m', 'model'], columns='arm', values='top_k', aggfunc='first').reset_index()
    W = W.merge(tk.rename(columns={'base': 'topk_base', 'I': 'topk_I'}), on=['m', 'model'])
    W['d_off'] = W.rr_off_I - W.rr_off_base; W['d_on'] = W.rr_on_I - W.rr_on_base
    W['top_changed'] = W.topk_base != W.topk_I
    W['fire_changed'] = W.fire_base.astype(bool) != W.fire_I.astype(bool)
    # 型 (分子 × 本): 守りつきで動いた (d_on ≠ 0) ものを 守りなしの差の有無と発火の変化で分ける
    def cls(x):
        if abs(x.d_on) < 1e-12:
            return 'still'
        if abs(x.d_off) >= 1e-12 and not x.fire_changed:
            return 'C_only'          # C の並びが変わり、守りの発火は同じ
        if abs(x.d_off) < 1e-12 and x.fire_changed:
            return 'guard_only'      # C の正解の位置は同じ、守りの発火だけが変わった
        return 'both'
    W['cls'] = W.apply(cls, axis=1)
    W['layer'] = W.m.map(lay); W['kind'] = W.m.map(kinds)
    # 上げた候補の proxy の順位: I の C の 1 位 (変わったとき) の proxy の群の中の順位と、正解の順位
    pxrank = dN.assign(r_in=dN.groupby(['m', 'formula']).px.rank(ascending=False, method='min'))
    pxk = dict(zip(zip(pxrank.m, pxrank.k), pxrank.r_in))
    W['topI_pxrank'] = [pxk.get((m, k), np.nan) for m, k in zip(W.m, W.topk_I)]
    tr_map = dict(zip(trN.m, trN['rank']))
    W['truth_pxrank'] = W.m.map(tr_map)
    W.to_parquet(os.path.join(OUTP, 'ev1_n1p_by_model.parquet'), index=False)
    B = {}
    for c in ('all',) + LAY:
        w = W if c == 'all' else W[W.layer == c]
        n_mm = len(w)
        o = dict(n_mol_model=n_mm, d_on_mean=round(float(w.d_on.mean()), 4), d_off_mean=round(float(w.d_off.mean()), 4))
        for k in ('C_only', 'guard_only', 'both'):
            ww = w[w.cls == k]
            o[k] = dict(n=len(ww), up=int((ww.d_on > 0).sum()), down=int((ww.d_on < 0).sum()), sum_d_on=round(float(ww.d_on.sum()), 3))
        dn = w[w.d_on < -1e-12]
        o['down_detail'] = dict(n=len(dn), base_top_is_truth=int(dn.top_y_base.astype(bool).sum()),
                                base_off1=int((dn.off_base == 1).sum()), base_on1=int((dn.on_base == 1).sum()),
                                e1_truth=int(dn.e1_y_base.fillna(False).astype(bool).sum()),
                                fire_base_to_I=dict(pd.Series(list(zip(dn.fire_base.astype(int), dn.fire_I.astype(int)))).astype(str).value_counts()),
                                truth_pxrank_1=int((dn.truth_pxrank == 1).sum()), truth_pxrank_med=float(dn.truth_pxrank.median()) if dn.truth_pxrank.notna().any() else None,
                                topI_pxrank_1=int((dn.topI_pxrank == 1).sum()), topI_pxrank_med=float(dn.topI_pxrank.median()) if dn.topI_pxrank.notna().any() else None)
        up = w[w.d_on > 1e-12]
        o['up_detail'] = dict(n=len(up), truth_pxrank_1=int((up.truth_pxrank == 1).sum()),
                              truth_pxrank_med=float(up.truth_pxrank.median()) if up.truth_pxrank.notna().any() else None,
                              fire_base_to_I=dict(pd.Series(list(zip(up.fire_base.astype(int), up.fire_I.astype(int)))).astype(str).value_counts()))
        # 守りの上書き (C の 1 位が正解 ∧ 発火)
        o['overwrite'] = dict(base=int((w.top_y_base.astype(bool) & w.fire_base.astype(bool)).sum()),
                              I=int((w.top_y_I.astype(bool) & w.fire_I.astype(bool)).sum()),
                              c_top_truth_base=int(w.top_y_base.astype(bool).sum()), c_top_truth_I=int(w.top_y_I.astype(bool).sum()))
        B[c] = o
    # 正解が proxy の群の 1 位か否かで分けた d (分子 × 本)
    W['tr1'] = W.truth_pxrank == 1
    B['by_truth_px_top1'] = {str(k): dict(n=len(g), d_on=round(float(g.d_on.mean()), 4), d_off=round(float(g.d_off.mean()), 4))
                             for k, g in W[W.truth_pxrank.notna()].groupby('tr1')}
    B['by_truth_px_top1_C1'] = {str(k): dict(n=len(g), d_on=round(float(g.d_on.mean()), 4), d_off=round(float(g.d_off.mean()), 4))
                                for k, g in W[W.truth_pxrank.notna() & (W.layer == 'C1')].groupby('tr1')}
    log('(B)', json.dumps(B, ensure_ascii=False, default=str)[:3000])
    # ---- (C) E180 を NH4 だけ / WL を含む に分ける
    import n1gl as NG
    G = F4.guard_frame(); Cc = {}
    for l in ('e180_400', 'e180_rest1172'):
        kl = list(G.molecule_id[G.new_lane == l])
        Fl = pd.read_parquet(os.path.join(F4.FEAT, f'{l}.parquet'), columns=sorted(set(feats) | {'molecule_id', 'formula', 'gl'}))
        Fl['molecule_id'] = Fl.molecule_id.astype(str); Fel = FX.fe_lane(l)
        assert (Fl.molecule_id.values == Fel.molecule_id.values).all()
        te = pd.read_parquet(os.path.join(PR, NG.TE[l])); te['molecule_id'] = te.molecule_id.astype(str)
        te = te[te.molecule_id.isin(set(Fl.molecule_id))]
        mtl = NG.mol_type(te); tg = set(mtl.index[mtl == 'N1p'])
        kd = te[te.molecule_id.isin(tg) & te.adduct.isin(G0.PROXY)].groupby('molecule_id').adduct.agg(
            lambda a: 'NH4_only' if set(a) == {'[M+NH4]+'} else 'WL')
        rw = np.where(Fl.molecule_id.isin(tg).values)[0]
        raw = JG.px_raw(l, Fl.molecule_id.values[rw], Fel.smiles.values[rw])
        Xk = Fl.iloc[rw][feats].copy(); Xk[GL4] = GU.fill_gl(Fl, Fl.index[rw], raw).values
        dl = pd.DataFrame(dict(m=Fl.molecule_id.values, formula=Fl.formula.values, y=Fel.y.values.astype(bool),
                               k=Fel.mkey.fillna('#' + Fel.key).values, gl=Fl.gl.values))
        trl = truth_rank(dl.iloc[rw].assign(px=raw), 'px'); trl['kind'] = trl.m.map(kd)
        b_on, i_on = [], []
        for r in SPL:
            for h in (0, 1):
                nm = f'NPX_{r}_h{h}'
                pr = FX.load_pred(nm); sd = pr['seeds'][:8]
                P_ = np.vstack([pr['pred'][l][x][0] for x in sd]); R_ = np.vstack([pr['pred'][l][x][1] for x in sd])
                md = os.path.join(FX.OUT, 'arms', nm, 'models'); Pk, Rk = P_.copy(), R_.copy()
                for i, x in enumerate(sd):
                    b = lgb.Booster(model_file=os.path.join(md, f'{nm}_crossonly_s{x}.txt'))
                    Pk[i][rw] = b.predict(Xk); Rk[i][rw] = b.predict(Xk, raw_score=True)
                th = TH[nm]['theta_value']
                b_on.append(FX.rr_agg(P_.mean(0), R_.mean(0), th, kl, l)[0]); i_on.append(FX.rr_agg(Pk.mean(0), Rk.mean(0), th, kl, l)[0])
        d = np.mean(i_on, 0) - np.mean(b_on, 0); km = pd.Series([kd.get(m, '') for m in kl])
        o = dict(px_strength=strength(trl))
        for k in ('NH4_only', 'WL'):
            mm = (km == k).values
            o[k] = dict(n=int(mm.sum()), d=round(float(d[mm].mean()), 4), ci95=JG.boot_mean(d[mm]), up=int((d[mm] > 1e-9).sum()), down=int((d[mm] < -1e-9).sum()),
                        rr_base=round(float(np.mean(b_on, 0)[mm].mean()), 4), px_strength=strength(trl[trl.kind == k]))
        Cc[l] = o
        log('(C)', l, json.dumps(o, ensure_ascii=False))
    json.dump(dict(prop='PROP-139', id='p139-analyze', A=A_, B=B, C=Cc, secs=round(time.time() - T0, 1)), open(pj, 'w'), indent=1, ensure_ascii=False, default=str)
    log('書いた', pj)


def review1():
    """考察レビュー 1 巡目の反映 (B2・B3・m1・m2): 保存した分子の表 2 本 (ev1_per_mol・ev1_n1p_by_model) と feat から。学習・予測なし"""
    pj = os.path.join(EV, 'review1.json'); rng = np.random.default_rng(1391)
    P = pd.read_parquet(os.path.join(PR, 'p139/s2/ev1_per_mol.parquet')); P = P[P.n1p].copy()
    P['d_on'] = P.I_on - P.base_on; P['d_off'] = P.I_off - P.base_off
    W = pd.read_parquet(os.path.join(OUTP, 'ev1_n1p_by_model.parquet'))
    assert len(P) == 176 and W.m.nunique() == 176
    out = {}
    # (B2) もとの RR (守りつき、分子) の帯ごとの差
    bins = pd.cut(P.base_on, [-0.01, 0.0, 0.5, 0.9999, 1.0], labels=['0', '(0,0.5]', '(0.5,1)', '1'])
    out['by_base_rr'] = {str(k): dict(n=len(g), d_on=round(float(g.d_on.mean()), 4), d_off=round(float(g.d_off.mean()), 4),
                                      by_layer={c: dict(n=int((g.layer == c).sum()), d_on=round(float(g.d_on[g.layer == c].mean()), 4)) if (g.layer == c).any() else None for c in LAY})
                         for k, g in P.groupby(bins, observed=True)}
    # C1 で動いた分子 (守りつき) と寄与
    c1 = P[P.layer == 'C1'].sort_values('d_on'); mv = c1[c1.d_on.abs() > 1e-9]
    out['C1_moved'] = dict(n=len(mv), up=int((mv.d_on > 0).sum()), down=int((mv.d_on < 0).sum()), n_base_on_eq1=int((mv.base_on >= 1 - 1e-9).sum()),
                           sum_d_on=round(float(c1.d_on.sum()), 4), top3=[dict(m=r.molecule_id, d_on=round(r.d_on, 4), base_on=round(r.base_on, 3), d_off=round(r.d_off, 4))
                                                                         for r in c1.head(3).itertuples()],
                           top3_share=round(float(c1.d_on.head(3).sum() / c1.d_on.sum()), 3),
                           rows=[dict(m=r.molecule_id, d_on=round(r.d_on, 4), base_on=round(r.base_on, 3)) for r in mv.itertuples()])
    # C1 − C1 以外の N1p (分子の bootstrap)、上位 3 分子を除いた C1
    a, b = P.d_on[P.layer == 'C1'].values, P.d_on[P.layer != 'C1'].values
    bs = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(4000)]
    out['C1_minus_other'] = dict(pt=round(float(a.mean() - b.mean()), 4), ci95=[round(float(np.quantile(bs, q)), 4) for q in (.025, .975)])
    a3 = c1.d_on.values[3:]
    bs3 = [rng.choice(a3, len(a3)).mean() for _ in range(4000)]
    out['C1_excl_top3'] = dict(n=len(a3), pt=round(float(a3.mean()), 4), ci95=[round(float(np.quantile(bs3, q)), 4) for q in (.025, .975)])
    # 分子 × 本: C1 の損を もとの RR (守りつき) < 1 / = 1 の行に分け、守りの発火率
    w1 = W[W.layer == 'C1']; lt = w1.rr_on_base < 1 - 1e-9
    out['C1_rows_by_base_on'] = {k: dict(n=int(m.sum()), share_rows=round(float(m.mean()), 3), sum_d_on=round(float(w1.d_on[m].sum()), 3),
                                         fire_rate_base=round(float(w1.fire_base[m].astype(float).mean()), 3))
                                 for k, m in (('lt1', lt), ('eq1', ~lt))}
    out['C1_rows_by_base_on']['loss_share_lt1'] = round(float(w1.d_on[lt].sum() / w1.d_on.sum()), 3)
    # (B3) 守りの上書き (C の 1 位が正解 ∧ 発火) の内訳
    ob = W.top_y_base.astype(bool) & W.fire_base.astype(bool); oi = W.top_y_I.astype(bool) & W.fire_I.astype(bool)
    ow = W[ob]
    parts = dict(still=ow[oi[ob]], lost_top=ow[~ow.top_y_I.astype(bool)], unfired=ow[ow.top_y_I.astype(bool) & ~ow.fire_I.astype(bool)])
    out['overwrite_decomp'] = dict(base=int(ob.sum()), I=int(oi.sum()), new=dict(n=int((oi & ~ob).sum()), by_layer=W[oi & ~ob].layer.value_counts().to_dict(),
                                                                                    sum_d_on=round(float(W.d_on[oi & ~ob].sum()), 3)),
                                   **{k: dict(n=len(v), by_layer=v.layer.value_counts().to_dict(), sum_d_on=round(float(v.d_on.sum()), 3)) for k, v in parts.items()})
    # (m2) 正解の proxy の群の順位が無い行
    out['truth_pxrank_missing_rows'] = dict(n=int(W.truth_pxrank.isna().sum()), mol=int(W[W.truth_pxrank.isna()].m.nunique()), of=len(W))
    # (m1) 点の付かない候補: MH の側の同じ種類 (有機金属・SMILES が nan) の GL も空か
    Fe = FX.fe_lane('ev1'); A = pd.read_parquet(os.path.join(F4.FEAT, 'ev1.parquet'), columns=['molecule_id', 'gl'])
    A['molecule_id'] = A.molecule_id.astype(str)
    T = pd.read_parquet(os.path.join(PR, 'p134/panels/ev1/test.parquet'), columns=['molecule_id', 'adduct', 'ionization_mode'])
    T['molecule_id'] = T.molecule_id.astype(str); mt = G0.mol_type(T); mh = set(mt.index[mt == 'MH'])
    sm = pd.Series(Fe.smiles.values); metal = (sm.fillna('').str.contains(r'Hg|Pb|Sn|Ga', regex=True) | sm.isna()).values
    ismh = A.molecule_id.isin(mh).values; gnan = A.gl.isna().values
    out['m1_mh_metal_or_nan'] = dict(rows=int((ismh & metal).sum()), gl_nan=int((ismh & metal & gnan).sum()), mh_gl_nan_total=int((ismh & gnan).sum()))
    json.dump(dict(prop='PROP-139', id='p139-analyze', part='考察レビュー 1 巡目の反映 (記述)', **out), open(pj, 'w'), indent=1, ensure_ascii=False, default=str)
    log('review1', json.dumps(out, ensure_ascii=False, default=str)[:4000])


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument('--stage', default='main', choices=['main', 'review1'])
    sys.exit(main() if ap.parse_args().stage == 'main' else review1())
