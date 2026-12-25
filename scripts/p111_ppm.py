"""PROP-111 §7 の記述 (判定は変えない、事後の読み替えはしない)。.venv (CPU)。A は段 4 で 1 回読んだ後の記述として使う。
--stage ppm : mass_ppm の gain 10 倍 (gain.json) = B 行で MM2 (ZenoTOF) の質量精度の型を覚え、同じ源の A で得を水増しした疑いの検査
   (0) 正解の候補の mass_ppm (符号つき) の分布を 今の行・B 行 (draw 0)・A・tims300・測る版の jnp_c1 (np-examples、timsTOF) で比べる
   (i-a) 推論で揃える: A の各問いで、正解の ppm を「今の行の分布」へ分位点で写し、その差 δ を窓の全候補の mass_ppm に足す
         (= 前駆体の質量の誤差だけを今の行の型にする)。mass_ppm_rank は |ppm'| の順で割り直す (同じ |ppm| の中は元の rank の順)
   (i-b) 学び直しで揃える: B 行の mass_ppm を同じ写し方 (B の分布 → 今の行の分布) で置き換え、p111_judge --stage train と同じ設定
         (w 0.15・draw 0・seed 0-3・今の行は不変) で学び直す (pkl は git 外に置くだけ、提出には使わない)
   (i-c) 式の分け方 (m3): e1 で上がった分子を「δ′ の 1 位が正解と同じ formula (ppm が同じ = ppm では選べない)」と「別の formula」に分ける
   (ii) A を正解の |ppm| の帯で層別した Δe1 (伸びしろ 1 − 基準 で割った比も)
   Δpost の見込み = 分子ごとに e1 の得が残る割合 (0〜1) を post の差に掛けた和 [推] (A の post を回し直さない)
--stage mech : B1・R4 の 2×2 = 分子を「窓の fz の 1 位が正解」×「窓の lib_max の 1 位が正解」に分けた欄ごとの Δe1・上下の数・伸びしろの比
   (A と測る版の jnp_c1)。B と害の層 (MB32・E180 400・rest1172・jnp_c1・A) の正解の構造の重なり (casmi.metric の key)
出力: experiments/evidence/p111-judge/{ppm,mech}.json、data/processed/p111/judge/ppm_per_molecule.parquet (git 外)
usage: CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p111_ppm.py --stage ppm|mech
"""
import argparse, json, os, pickle, sys, time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, 'src'))
import p111_score as SC  # noqa: E402
import p111_train as TR  # noqa: E402
import p111_judge as J  # noqa: E402

NTH = int(os.environ.get('CASMI_MAX_WORKERS', '16'))
OUTRK = os.path.join(J.JD, 'ppm_aligned_ranker.pkl')


def jnp_eval():
    import p103_s2_p2rk as P2K
    E, ecols = P2K.F._eval(os.path.join(P2K.rows_dir('p2s11'), 'eval/jnp_c1'))
    tj = pd.read_parquet(os.path.join(SC.MAIN, 'processed/p093/diag/jnp_c1/comp/truth.parquet'))
    return E, list(P2K.F._cols_own(ecols)), tj


def true_ppm_rows(Ms, ys, j):
    """問いごとに正解の候補の mass_ppm (正解が複数行なら最初の 1 つ)"""
    out = []
    for M, y in zip(Ms, ys):
        k = np.flatnonzero(y > 0)
        out.append(float(M[k[0], j]) if len(k) else np.nan)
    return np.array(out)


def qmap(x, src, dst):
    """x を src の経験分布の分位点 → dst の同じ分位点へ (符号つき)"""
    s = np.sort(src[np.isfinite(src)]); d = np.sort(dst[np.isfinite(dst)])
    q = np.searchsorted(s, x, side='right') / len(s)
    q = np.clip(q - 0.5 / len(s), 0, 1)
    return np.quantile(d, q)


def shift_window(M, jp, jr, delta):
    """窓の全候補の mass_ppm に delta を足し、mass_ppm_rank を |ppm'| の順で割り直す (同じ |ppm'| の中は元の rank の順)"""
    M = M.copy()
    M[:, jp] = M[:, jp] + delta
    n = len(M)
    if n > 1:
        a = np.round(np.abs(M[:, jp].astype(np.float64)), 4)
        o = np.lexsort((M[:, jr], a))
        rk = np.empty(n, np.float32); rk[o] = np.arange(n) / (n - 1)
        M[:, jr] = rk
    return M


def desc(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    qs = np.quantile(x, [0.05, 0.25, 0.5, 0.75, 0.95])
    a = np.abs(x)
    return dict(n=len(x), mean=round(float(x.mean()), 3), q05_25_50_75_95=[round(float(v), 2) for v in qs],
                abs_median=round(float(np.median(a)), 2), abs_q90=round(float(np.quantile(a, 0.9)), 2),
                frac_abs_lt1=round(float((a < 1).mean()), 3), frac_abs_lt3=round(float((a < 3).mean()), 3), frac_abs_ge5=round(float((a >= 5).mean()), 3))


def stage_ppm():
    t0 = time.time()
    mk = SC.mk_factory(); pop = SC.pop_v1()
    feats, params, rounds = TR.rk_meta()
    jp_f, jr_f = feats.index('mass_ppm'), feats.index('mass_ppm_rank')
    rk0 = SC.ranker(); rk1 = SC.ranker(os.path.join(J.OWN1, J.RKN))
    # (0) 分布: 今の行
    X, y, g, keys = TR.cur_rows(feats)
    gs = TR.gsizes(g); st = np.r_[0, np.cumsum(gs)]
    cur = np.array([float(X[st[i] + np.flatnonzero(y[st[i]:st[i + 1]] > 0)[0], jp_f]) if y[st[i]:st[i + 1]].any() else np.nan for i in range(len(gs))])
    cls = np.array([k[1] for k in keys])
    # B 行 (draw 0)
    rec = pickle.load(open(os.path.join(TR.ROWS, 'mm2b_k0.pkl'), 'rb'))
    assert rec['feats'] == feats
    Bi = [(m, r) for m, r in sorted(rec['rec'].items()) if r['M'] is not None]
    bppm = true_ppm_rows([r['M'] for _, r in Bi], [r['y'] for _, r in Bi], jp_f)
    # A・tims300 (capture の行列、正解は truth.key)
    caps, aux = {}, {}
    for panel in ('mm2a', 'mm2a_tims300'):
        d = SC.feats111(panel)
        tr = pd.read_parquet(os.path.join(SC.P110, f'panels/{panel}/truth.parquet'))
        tk = dict(zip(tr.molecule_id.astype(str), tr.key))
        pos = {c: i for i, c in enumerate(d['cols'])}
        ys = {m: np.array([k == tk[m] for k in r['key']], np.float32) for m, r in d['mol'].items()}
        # r['key'] が metric key と同じかを標本で確かめる
        smp = list(d['mol'].items())[:40]
        bad = sum(mk(s) != k for _, r in smp for s, k in zip(r['smiles'][:10], r['key'][:10]))
        assert bad == 0, ('capture の key が metric key と違う', bad)
        caps[panel] = (d, pos, ys, tk)
        aux[panel] = {m: float(r['M'][np.flatnonzero(ys[m])[0], pos['mass_ppm']]) if ys[m].any() else np.nan for m, r in d['mol'].items()}
    E, jcols, tj = jnp_eval()
    tjk = dict(zip(tj.molecule_id.astype(str), tj.key)); jpos = {c: i for i, c in enumerate(jcols)}
    jppm = []
    for m, r in E.items():
        yy = np.array([k == tjk.get(str(m)) for k in r['key']])
        jppm.append(float(r['M'][np.flatnonzero(yy)[0], jpos['mass_ppm']]) if yy.any() else np.nan)
    res = dict(note='記述 (判定は変えない)。mass_ppm = (候補の質量 − 前駆体から出した質量) / 前駆体 × 1e6 (符号つき)、正解の候補の値')
    res['dist_true_ppm'] = dict(cur_all=desc(cur), **{f'cur_{c}': desc(cur[cls == c]) for c in ('c1', 'c2', 'c3')}, B_draw0=desc(bppm),
                                A=desc(list(aux['mm2a'].values())), tims300=desc(list(aux['mm2a_tims300'].values())), jnp_c1_measured=desc(jppm))
    print('[p111 ppm] 分布', json.dumps(res['dist_true_ppm'], ensure_ascii=False), flush=True)
    # (i-b) B 行の mass_ppm を今の行の分布へ写して学び直す
    bmap = qmap(bppm, bppm, cur)
    MB = [shift_window(r['M'], jp_f, jr_f, np.float32(bmap[i] - bppm[i])) for i, (_, r) in enumerate(Bi)]
    idt = float(np.mean([np.array_equal(shift_window(r['M'], jp_f, jr_f, np.float32(0))[:, jr_f], r['M'][:, jr_f]) for _, r in Bi]))
    assert idt > 0.98, ('mass_ppm_rank の割り直しが δ=0 で元と合わない', idt)
    c = J.W * len(gs) / len(Bi)
    Xt = np.ascontiguousarray(np.concatenate([X] + MB), dtype=np.float32)
    yt = np.concatenate([y.astype(np.float32)] + [r['y'].astype(np.float32) for _, r in Bi])
    gt = np.concatenate([gs, np.array([len(r['y']) for _, r in Bi])])
    wt = np.concatenate([np.ones(len(y), np.float32), np.full(len(yt) - len(y), c, np.float32)])
    _, bs = TR.fit(Xt, yt, gt, feats, dict(params, num_threads=NTH), rounds, J.SEEDS, w=wt)
    pickle.dump(dict(features=feats, boosters=[b.model_to_string() for b in bs], note='PROP-111 p111-ppm (i-b)、記述用、提出に使わない'),
                open(OUTRK, 'wb'), protocol=4)
    rk2 = (feats, bs)
    gi = np.sum([b.feature_importance('gain') for b in bs], 0); gi = gi / gi.sum()
    res['retrain_gain_mass_ppm'] = round(float(gi[jp_f]), 4)
    res['retrain_ident_rank_delta0'] = idt
    del X, Xt
    # (i-a)・(i-b) を A・tims300 で
    curfin = cur[np.isfinite(cur)]
    per = []
    for panel, (d, pos, ys, tk) in caps.items():
        jp, jr = pos['mass_ppm'], pos['mass_ppm_rank']
        ap = np.array([aux[panel][m] for m in d['mol']])
        amap = dict(zip(d['mol'], qmap(ap, ap, curfin)))
        L = {k: {} for k in ('dprime', 'new', 'dprime_al', 'new_al', 'newB', 'newB_al')}
        same_form = {}
        for m, r in d['mol'].items():
            M0 = r['M']
            dl = (amap[m] - aux[panel][m]) if np.isfinite(aux[panel][m]) else 0.0
            M1 = shift_window(M0, jp, jr, np.float32(dl))
            for arm, rk, M in (('dprime', rk0, M0), ('new', rk1, M0), ('dprime_al', rk0, M1), ('new_al', rk1, M1), ('newB', rk2, M0), ('newB_al', rk2, M1)):
                idx, _, _ = SC.order_list(SC.predict(M, d['cols'], rk), r, pop)
                L[arm][m] = dict(smis=[r['smiles'][i] for i in idx])
                if arm == 'dprime':
                    t = np.flatnonzero(ys[m])
                    # δ′ の 1 位が正解と同じ formula (= 同じ質量、ppm は選べない) か
                    same_form[m] = (r['formula'][idx[0]] == r['formula'][t[0]]) if len(t) else None
        tr = pd.read_parquet(os.path.join(SC.P110, f'panels/{panel}/truth.parquet'))
        df = SC.score_lists(L, tr, mk)
        df['panel'] = panel
        df['true_ppm'] = df.molecule_id.map(aux[panel]); df['ppm_mapped'] = df.molecule_id.map(amap)
        df['top1_same_formula'] = df.molecule_id.map(same_form)
        per.append(df)
    P = pd.concat(per, ignore_index=True)
    E1 = pd.read_parquet(os.path.join(J.JD, 'e1_per_molecule.parquet'))
    P = P.merge(E1[['molecule_id', 'panel', 'cluster', 'elem', 'rr60_dprime', 'rr60_new']].rename(columns={'rr60_dprime': 'chk_d', 'rr60_new': 'chk_n'}),
                on=['molecule_id', 'panel'], how='left')
    assert P.cluster.notna().all()
    assert np.allclose(P.rr60_dprime, P.chk_d) and np.allclose(P.rr60_new, P.chk_n), '既存の e1 を再現しない (配線)'
    A = P[P.panel == 'mm2a'].reset_index(drop=True); T = P[P.panel == 'mm2a_tims300'].reset_index(drop=True)

    def dd(X, a, b, n=60):
        d = (X[f'rr{n}_{b}'] - X[f'rr{n}_{a}']).values
        return dict(n=len(d), mean=round(float(d.mean()), 4), ci_cluster=SC.boot(d, X.cluster.values), up=int((d > 1e-12).sum()), down=int((d < -1e-12).sum()))
    res['A'] = {k: dd(A, a, b) for k, (a, b) in dict(new_vs_dprime=('dprime', 'new'), aligned_new_vs_dprime=('dprime_al', 'new_al'),
                                                         retrainB_vs_dprime=('dprime', 'newB'), retrainB_aligned=('dprime_al', 'newB_al'),
                                                         dprime_align_effect=('dprime', 'dprime_al'), new_align_effect=('new', 'new_al')).items()}
    res['A_CHNO'] = {k: dd(A[A.elem == 'CHNO'], a, b) for k, (a, b) in dict(new_vs_dprime=('dprime', 'new'), aligned_new_vs_dprime=('dprime_al', 'new_al'),
                                                                            retrainB_vs_dprime=('dprime', 'newB')).items()}
    res['tims300'] = {k: dd(T, a, b) for k, (a, b) in dict(new_vs_dprime=('dprime', 'new'), aligned_new_vs_dprime=('dprime_al', 'new_al'),
                                                           retrainB_vs_dprime=('dprime', 'newB')).items()}
    # (i-c) 式の分け方
    up = A[A.rr60_new - A.rr60_dprime > 1e-12]
    res['formula_split_e1_up'] = {str(k): dict(n=int(len(g)), gain_share=round(float((g.rr60_new - g.rr60_dprime).sum() / (up.rr60_new - up.rr60_dprime).sum()), 3))
                                  for k, g in up.groupby('top1_same_formula')}
    # (ii) |ppm| の帯
    A['abs_ppm'] = A.true_ppm.abs()
    bands = pd.cut(A.abs_ppm, [-0.01, 1, 2, 3, 5, 1e9], labels=['<1', '1-2', '2-3', '3-5', '>=5'])
    lays = {}
    for b, g in A.groupby(bands, observed=True):
        d = g.rr60_new - g.rr60_dprime
        lays[str(b)] = dict(n=len(g), base=round(float(g.rr60_dprime.mean()), 4), d=round(float(d.mean()), 4),
                            ci=SC.boot(d.values, g.cluster.values) if len(g) >= 20 else None,
                            d_over_headroom=round(float(d.mean() / max(1e-9, 1 - g.rr60_dprime.mean())), 3),
                            d_retrainB=round(float((g.rr60_newB - g.rr60_dprime).mean()), 4))
    res['A_by_abs_ppm'] = lays
    # Δpost の見込み [推]: 分子ごとに e1 の得が残る割合を post の差に掛ける (A の post は回し直さない)
    ab = pd.read_parquet(os.path.join(J.JD, 'absorb_per_molecule.parquet')) if os.path.exists(os.path.join(J.JD, 'absorb_per_molecule.parquet')) else None
    if ab is not None:
        X2 = A.merge(ab[['molecule_id', 'dpost']], on='molecule_id')
        assert len(X2) == 1180
        de1 = X2.rr25_new - X2.rr25_dprime   # post と同じ RR@25 の尺度
        out = {}
        for k, (a, b) in dict(aligned=('dprime_al', 'new_al'), retrainB=('dprime', 'newB')).items():
            dv = X2[f'rr25_{b}'] - X2[f'rr25_{a}']
            keep = np.where(de1 > 1e-12, np.clip(dv / de1.where(de1 > 1e-12, 1), 0, 1), 1.0)
            out[k] = dict(e1_ratio=round(float(dv.mean() / de1.mean()), 3), dpost_est=round(float((X2.dpost * keep).mean()), 4),
                          dpost_obs=round(float(X2.dpost.mean()), 4))
        res['dpost_est'] = out
    res['secs'] = round(time.time() - t0)
    P.drop(columns=['chk_d', 'chk_n']).to_parquet(os.path.join(J.JD, 'ppm_per_molecule.parquet'), index=False)
    J._ev('ppm.json', res)
    print('[p111 ppm]', json.dumps({k: v for k, v in res.items() if k != 'dist_true_ppm'}, ensure_ascii=False, default=float), flush=True)


def stage_mech():
    mk = SC.mk_factory(); pop = SC.pop_v1()
    rk0 = SC.ranker(); rk1 = SC.ranker(os.path.join(J.OWN1, J.RKN))
    res = dict(note='記述 (B1・R4)。fz_ok = 窓の fz 最大の候補が正解 / lib_ok = 窓の lib_max 最大 (> 0) の候補群に正解 (同点は lib_tie に数える)')

    def cells(rows):
        D = pd.DataFrame(rows)
        D['d'] = D.rr60_new - D.rr60_dprime
        out = {}
        for (f, l), g in D.groupby(['fz_ok', 'lib_ok']):
            out[f'fz{int(f)}_lib{int(l)}'] = dict(n=len(g), base=round(float(g.rr60_dprime.mean()), 4), d=round(float(g.d.mean()), 4),
                                                 d_over_headroom=round(float(g.d.mean() / max(1e-9, 1 - g.rr60_dprime.mean())), 3),
                                                 up=int((g.d > 1e-12).sum()), down=int((g.d < -1e-12).sum()), lib_tie=int(g.lib_tie.sum()),
                                                 share_of_gain=round(float(g.d.sum() / D.d.sum()), 3) if abs(D.d.sum()) > 1e-9 else None)
        return out, D

    # A (capture の行列) — e1 は e1_per_molecule の rr60 (段 4 で読んだ値) を使い、ここでは欄の印だけを作る
    d = SC.feats111('mm2a'); pos = {c: i for i, c in enumerate(d['cols'])}
    tr = pd.read_parquet(os.path.join(SC.P110, 'panels/mm2a/truth.parquet')); tk = dict(zip(tr.molecule_id.astype(str), tr.key))
    E1 = pd.read_parquet(os.path.join(J.JD, 'e1_per_molecule.parquet')); E1 = E1[E1.panel == 'mm2a'].set_index('molecule_id')

    def marks(M, keys, t, jf, jl):
        y = np.array([k == t for k in keys])
        fz = M[:, jf]; lb = M[:, jl]
        fz_ok = bool(y[int(np.argmax(fz))]) if len(y) else False
        mx = lb.max() if len(lb) else 0
        top = lb >= mx - 1e-9
        lib_ok = bool(mx > 0 and y[top].any())
        return fz_ok, lib_ok, bool(mx > 0 and top.sum() > 1), bool(y.any())
    rows = []
    for m, r in d['mol'].items():
        f, l, tie, hit = marks(r['M'], r['key'], tk[m], pos['fz'], pos['lib_max'])
        rows.append(dict(molecule_id=m, fz_ok=f, lib_ok=l, lib_tie=tie, hit=hit, rr60_dprime=E1.at[m, 'rr60_dprime'], rr60_new=E1.at[m, 'rr60_new']))
    res['A'], DA = cells(rows)
    res['A_hit_only'], _ = cells([r for r in rows if r['hit']])
    # 測る版の jnp_c1 (Q・D は構造ごと学習外)
    E, jcols, tj = jnp_eval(); tjk = dict(zip(tj.molecule_id.astype(str), tj.key)); jpos = {c: i for i, c in enumerate(jcols)}
    L = {'dprime': {}, 'new': {}}
    for m, r in E.items():
        M = np.asarray(r['M'])
        for arm, rk in (('dprime', rk0), ('new', rk1)):
            idx, _, _ = SC.order_list(SC.predict(M, jcols, rk), r, pop)
            L[arm][str(m)] = dict(smis=[r['smiles'][i] for i in idx])
    S = SC.score_lists(L, tj, mk).set_index('molecule_id')
    rows = []
    for m, r in E.items():
        f, l, tie, hit = marks(np.asarray(r['M']), r['key'], tjk[str(m)], jpos['fz'], jpos['lib_max'])
        rows.append(dict(molecule_id=str(m), fz_ok=f, lib_ok=l, lib_tie=tie, hit=hit, rr60_dprime=S.at[str(m), 'rr60_dprime'], rr60_new=S.at[str(m), 'rr60_new']))
    res['jnp_c1_measured'], DJ = cells(rows)
    res['jnp_c1_measured_total'] = dict(dprime=round(float(DJ.rr60_dprime.mean()), 4), new=round(float(DJ.rr60_new.mean()), 4))
    assert abs(res['jnp_c1_measured_total']['new'] - res['jnp_c1_measured_total']['dprime'] - 0.090) < 0.003, res['jnp_c1_measured_total']
    res['rate'] = dict(A=dict(fz_ok=round(float(DA.fz_ok.mean()), 3), lib_ok=round(float(DA.lib_ok.mean()), 3)),
                       jnp_c1_measured=dict(fz_ok=round(float(DJ.fz_ok.mean()), 3), lib_ok=round(float(DJ.lib_ok.mean()), 3)))
    # 正解の構造の重なり (casmi.metric の key)
    T = J.truth_all()
    sets = {}
    for lay, lanes in J.LAYERS.items():
        ids = set()
        for arm in ('base', 'new'):
            for ln in lanes:
                w = J.run_dir(arm, ln)
                if os.path.exists(os.path.join(w, 'kroot/kaggle/working/submission.csv')):
                    ids |= set(J.read_sub(w))
        sets[lay] = {T[m][0] for m in ids if m in T}
    bt = pd.read_parquet(os.path.join(SC.P111, 'panels/mm2b_k0/truth.parquet'))
    sets['B_draw0'] = set(bt.key)
    assert all(len(v) > 0 for v in sets.values()), {k: len(v) for k, v in sets.items()}
    res['truth_overlap'] = {f'{a}&{b}': len(sets[a] & sets[b]) for a in ('B_draw0', 'A') for b in sets if b != a}
    res['truth_n'] = {k: len(v) for k, v in sets.items()}
    J._ev('mech.json', res)
    print('[p111 mech]', json.dumps(res, ensure_ascii=False, default=float), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--stage', required=True)
    a = ap.parse_args()
    dict(ppm=stage_ppm, mech=stage_mech)[a.stage]()
