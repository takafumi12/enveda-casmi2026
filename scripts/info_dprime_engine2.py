"""info-dprime-engine2: δ′4 (casmi26-p103s-src v4、LB 0.403) の engine 2 が融合 (cell 20 fuse2 の RRF) で engine 1 の異性体の側に票を
入れる分子を列挙し、engine 2 のどの群 (O5 = ranker (a) の学習行 rank_train / O6 = ranker (b) の megayak の模擬の学習行 / O3・O7・O8 = pool)
が票を決めたかを、保存物で 1 つずつ替えた engine 2 の list で数える (記述、線にしない。c1023-D の材料)。

engine 2 の構成 (casmi_engine.main): 点 = 0.88 × rank(ranker (a) "pv": rank_train.npz で学ぶ HGB 8 本、31 列 base block、FPNet の z あり)
                                     + 0.12 × rank(ranker (b) "ours": sim_rank_rows_nofp.npz で学ぶ HGB 4 本、51 列、FP なし)。
腕 (engine 2 の list、全て窓だけの採点):
  P    = 本線 p097 の engine 2 (p097/inputs の ENG)          Dp   = δ′4 の提出物 (o5s0 + o6s0 + 自前の pool、kroot の eng_lists.json)
  pub  = 公開の中間ファイル全部 (PROP-103 e2o5/rep = base_ag の構成、δ4 と同じ)
  o5s0 = pub の (a) の学習行だけ自前 (e2o5/o5s0)   o6s0 = pub の (b) の学習行だけ自前 (e2o6/o6s0)   o38 = pub の pool だけ自前 (e2pool/o38)
  own2 = (a)・(b) の学習行を両方自前、pool は公開 (この script で o5_dump の X から学び直す、CPU)
  seed 1 の腕 (o5s1・o6s1) は記述。
段: D′ の v4 (枠の merge の後) と各腕の engine 2 の list で RRF (c19 の fuse2 と同じ式、α 0.6・k 3) を取り直し、正解の順位を比べる
  (c19 の GL/ICE・xf・r2 は再生しない、info-dprime-downstream と同じ近似)。
特徴の寄与: 票が分かれた分子で、正解 t と競合の異性体 c の (a)・(b) の点と、c の特徴 j を t の値に替えたときの p(t) − p(c) の変化 (1 つずつの置換)
  を自前の ranker と公開の ranker で比べる。
入力 (保存物だけ、engine は回さない、GPU 不要): info_dprime_gap.load_Dp / load_P、data/processed/p103/e2o5/rep/e2k25/<panel>/o5_dump.pkl
  (pool = 公開、X の 2 種)、学習行 4 本 (公開 rank_train・o5s0・公開 megayak・o6s0)。
出力: experiments/evidence/info-dprime-engine2/engine2.json (集計だけ) / 分子ごとの表は data/processed/info_dprime_engine2/ (git 外)
usage: CASMI_MAX_WORKERS=16 CUDA_VISIBLE_DEVICES= scripts/run_limited.sh --cores 16 .venv/bin/python scripts/info_dprime_engine2.py
"""
import json, os, pickle, sys, time
from collections import Counter

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import p085_score as S85  # noqa: E402
import info_dprime_gap as G  # noqa: E402
from info_dprime_downstream import keyed, ALPHA, KRR  # noqa: E402

PR = G.PR
P103 = os.path.join(PR, 'p103')
OUT_EV = os.path.join(ROOT, 'experiments/evidence/info-dprime-engine2')
OUT_PM = os.path.join(PR, 'info_dprime_engine2')
PANELS = ('mb116', 'e180_400')
NPZ_A = {'pub': os.path.join(PR, 'kaggle_assets/casmi26-p071-assets/casmi26-ranker-features/rank_train.npz'),
         'o5s0': os.path.join(P103, 'o5/rows/seed0/rank_train.npz')}
NPZ_B = {'pub': os.path.join(PR, 'kaggle_assets/casmi26-p071-assets/casmi26-simulated-ranker-rows/sim_rank_rows_nofp.npz'),
         'o6s0': os.path.join(P103, 'o6/rows/seed0/sim_rank_rows_nofp.npz')}
SAVED = {'pub': 'e2o5/rep', 'o5s0': 'e2o5/o5s0', 'o5s1': 'e2o5/o5s1', 'o6s0': 'e2o6/o6s0', 'o6s1': 'e2o6/o6s1', 'o38': 'e2pool/o38'}
FA = ['lv', 'lv_rank', 'lv_max', 'lv_gap', 'lv_pos', 'ap', 'ap_rank', 'ap_max', 'ap_gap', 'a1', 'best_tan', 'top_tan', 'mean_tan',
      'top_sim', 'log_nc', 'fp_z', 'fp_rank', 'fp_gap', 'fpn_z', 'fpn_rank', 'fp_ismax', 'fr', 'fr_rank', 'fr_gap', 'fr_z',
      'x_lv_fp', 'x_ap_fp', 'agree', 'agree_a', 'agree_lvmax', 'corr_lv_fp']
FB = FA + ['libmean', 'libmean_rank', 'libmean_gap', 'libsh', 'libsh_rank', 'libsh_gap', 'libcnt', 'libcnt_gap',
           'anapol', 'anapol_rank', 'anapol_gap', 'anapol6', 'anapol_top', 'fragad', 'fragad_rank', 'fragad_gap',
           'fragmean', 'fragmean_rank', 'fragmean_gap', 'fragpol']
assert len(FA) == 31 and len(FB) == 51


def rank_norm(x):   # pv._rank_norm と同じ
    o = np.argsort(-x); r = np.empty(len(x)); r[o] = np.arange(len(x)); return r / max(1, len(x) - 1)


def blend(a, b, wa=0.88):   # casmi_engine.blend_scores と同じ
    return wa * (1.0 - rank_norm(a)) + (1.0 - wa) * (1.0 - rank_norm(b)) + 1e-6 * a


FPC = list(range(15, 21)) + list(range(25, 31))   # FPNet の z に依る 12 列 (mfeat 6 + xfeat 6)


def fit(path, kind, gbm, W_A, SEEDS, nofp=False):
    from sklearn.ensemble import HistGradientBoostingClassifier
    cp = os.path.join(OUT_PM, f'models_{kind}{'_nofp' if nofp else ''}_{os.path.basename(os.path.dirname(os.path.dirname(path)))}_{os.path.basename(os.path.dirname(path))}.pkl')
    if os.path.exists(cp):
        return pickle.load(open(cp, 'rb'))
    z = np.load(path, allow_pickle=True)
    X, Y = z['X'].copy(), z['Y']
    if nofp:
        X[:, FPC] = 0.0
    assert Y.sum() > 0 and len(Y) > 1000, path
    if kind == 'a':   # fit_pv_rankers: priors (0.30, 0.60) × seeds (0..3)、M == 0 に w1
        ws = [(np.where(z['M'] == 0, w1, 1.0 - w1), sd) for w1 in (0.30, 0.60) for sd in (0, 1, 2, 3)]
    else:             # fit_rankers: W_A × SEEDS、S == 0 に wA
        ws = [(np.where(z['S'] == 0, wA, 1.0 - wA), sd) for wA in W_A for sd in SEEDS]
    t0 = time.time()
    ms = []
    for w, sd in ws:
        m = HistGradientBoostingClassifier(random_state=sd, **gbm); m.fit(X, Y, sample_weight=w); ms.append(m)
    print(f'fit {kind} {path} rows {len(Y):,} {time.time() - t0:.0f}s', flush=True)
    pickle.dump(ms, open(cp, 'wb'))
    return ms


def prob(ms, X):
    return np.mean([m.predict_proba(X)[:, 1] for m in ms], axis=0)


def rrf(Rk, v4, eng):
    sc, smi = {}, {}
    for lst, w in ((v4, 1.0), (eng, ALPHA)):
        seen = set()
        for s in lst:
            k = Rk.K.get(s, '~' + s) if s in Rk.K else '~' + s
            if k is None or k in seen:
                continue
            seen.add(k)
            sc[k] = sc.get(k, 0.0) + w / (KRR + len(seen)); smi.setdefault(k, s)
    order = sorted(sc, key=lambda k: -sc[k])[:80]
    return [smi[k] for k in order]


def rrv(x):
    return 0.0 if x is None or (isinstance(x, float) and np.isnan(x)) else 1.0 / x


def main():
    from casmi.metric import rdkit_version_ok
    assert rdkit_version_ok()
    import p105_score as SC
    T = SC.truth(); pep = SC.pepfree()
    os.makedirs(OUT_EV, exist_ok=True); os.makedirs(OUT_PM, exist_ok=True)
    dumps = {p: pickle.load(open(os.path.join(P103, 'e2o5/rep/e2k25', p, 'o5_dump.pkl'), 'rb')) for p in PANELS}
    d0 = dumps['mb116']
    RA = {k: fit(v, 'a', d0['pv_GBM'], None, None) for k, v in NPZ_A.items()}
    RAN = {f'{k}nofp': fit(v, 'a', d0['pv_GBM'], None, None, nofp=True) for k, v in NPZ_A.items()}   # 反実仮想: FP の 12 列を学習・推論で 0
    RB = {k: fit(v, 'b', d0['GBM'], d0['W_A'], d0['SEEDS']) for k, v in NPZ_B.items()}
    res = dict(check={}, rows={})
    for k, v in list(NPZ_A.items()) + list(NPZ_B.items()):
        z = np.load(v, allow_pickle=True)
        res['rows'][os.path.relpath(v, PR)] = dict(n=int(len(z['Y'])), pos=int(z['Y'].sum()), groups=int(len(np.unique(z['G']))) if 'G' in z.files else None)
    # 腕ごとの採点 (pool = 公開の dump の候補)
    SCO, LST = {}, {}
    for p in PANELS:
        dev = 0.0
        for mid, d in dumps[p]['mol'].items():
            n = d['n_orig']; Xa, Xb = d['Xpo'], d['Xo']
            assert Xa.shape == (n, 31) and Xb.shape == (n, 51)
            Xa0 = Xa.copy(); Xa0[:, FPC] = 0.0
            sa = {k: prob(m, Xa) for k, m in RA.items()}; sa.update({k: prob(m, Xa0) for k, m in RAN.items()}); sb = {k: prob(m, Xb) for k, m in RB.items()}
            dev = max(dev, float(np.abs(sa['pub'] - d['s_pv_o']).max()), float(np.abs(sb['pub'] - d['s_ours_o']).max()))
            SCO[(p, str(mid))] = dict(sa=sa, sb=sb)
            sm = d['smiles'][:n]
            for ka in sa:
                for kb in RB:
                    bl = blend(sa[ka], sb[kb])
                    LST.setdefault(f'fit_{ka}_{kb}', {})[str(mid)] = [sm[i] for i in np.argsort(-bl, kind='mergesort')[:80]]
        res['check'][f'{p}_max_abs_dev_pub_scores'] = dev
        assert dev < 1e-6, ('identity: 公開の ranker の点が dump と違う', p, dev)
    out_rows, pair_rows, feat_rows = [], [], []
    for p in PANELS:
        st, engD, pc = G.load_Dp(p)
        stP, engP, _ = G.load_P(p)
        mids = sorted(set(st['post']) & set(stP['post']) & set(T))
        if p == 'mb116':
            mids = [m for m in mids if m in pep]; assert len(mids) == 32
        arms = {'Dp': engD, 'P': engP}
        for a, d in SAVED.items():
            L = json.load(open(os.path.join(P103, d, 'e2k25', p, 'eng_lists.json')))
            arms[a] = {str(m): list(v['smiles']) for m, v in L.items()}
        for a in [x for x in LST if x.startswith('fit_')]:
            arms[a] = LST[a]
        arms['own2'] = arms.pop('fit_o5s0_o6s0')
        dl = dumps[p]['mol']
        lists = []
        for m in mids:
            lists += [(m, st['e1'].get(m, [])), (m, st['v4'].get(m, [])), (m, stP['v4'].get(m, []))]
            lists += [(m, arms[a].get(m, [])) for a in arms]
            if m in dl:
                lists.append((m, list(dl[m]['smiles'][:dl[m]['n_orig']])))
        Rk = S85.Ranker(lists, T)
        # identity: 学び直した pub/pub・o5s0/pub・pub/o6s0 の list が保存物と key の順で一致 (上位 25)
        for fa, sa_ in (('fit_pub_pub', 'pub'), ('fit_o5s0_pub', 'o5s0'), ('fit_pub_o6s0', 'o6s0')):
            same = sum([k for k, _ in keyed(Rk, arms[fa].get(m, []), 25)] == [k for k, _ in keyed(Rk, arms[sa_].get(m, []), 25)] for m in mids)
            res['check'][f'{p}_{fa}_vs_{sa_}_top25_same'] = f'{same}/{len(mids)}'
        # E180 型の副作用 (記述): e180_400 の全 400 分子の RRF の段の RR の和 (D′ の v4)
        if p == 'e180_400':
            res['e180_400_all_rrf_rr'] = {a: round(float(sum(rrv(Rk.rank(m, rrf(Rk, st['v4'].get(m, []), L.get(m, [])), 25)[0]) for m in mids)), 3)
                                          for a, L in arms.items()}
        for m in mids:
            tk, ts = T[m]; tc = Rk.C[ts]
            e1 = keyed(Rk, st['e1'].get(m, []), 60); e1k = [k for k, _ in e1]
            if tk not in e1k:
                continue   # MB 型 = D′ の e1 の上位 60 に正解
            comp = {k: Rk.C.get(s) for k, s in e1}
            iso = [k for k in e1k[:5] if k != tk and comp.get(k) == tc]   # e1 の上位 5 の正解の異性体 (最上位を競合に)
            row = dict(panel=p, molecule_id=m, r_e1=e1k.index(tk) + 1, comp_iso=iso[0] if iso else None,
                       r_e1_iso=(e1k.index(iso[0]) + 1) if iso else None)
            for a, L in arms.items():
                ek = [k for k, _ in keyed(Rk, L.get(m, []), 40)]
                row[f'eng_t_{a}'] = ek.index(tk) + 1 if tk in ek else None
                row[f'eng_c_{a}'] = (ek.index(iso[0]) + 1 if iso[0] in ek else None) if iso else None
                rl = keyed(Rk, rrf(Rk, st['v4'].get(m, []), L.get(m, [])), 25)
                rk = [k for k, _ in rl]
                row[f'rrf_{a}'] = rk.index(tk) + 1 if tk in rk else None
                row[f'rrf_top_iso_{a}'] = bool(rk and rk[0] != tk and comp.get(rk[0], Rk.C.get(rl[0][1])) == tc)
                row[f'rrf_top_{a}'] = rk[0] if rk else None
                rlP = [k for k, _ in keyed(Rk, rrf(Rk, stP['v4'].get(m, []), L.get(m, [])), 25)]
                row[f'rrfPv4_{a}'] = rlP.index(tk) + 1 if tk in rlP else None
            out_rows.append(row)
            # 特徴の寄与: 正解と競合 (D′ の RRF の 1 位が正解でなければそれ、でなければ e1 の上位の異性体) の (a)・(b) の点
            cmp_k = row['rrf_top_Dp'] if row['rrf_top_Dp'] != tk else (iso[0] if iso else None)
            if m not in dl or cmp_k is None:
                continue
            d = dl[m]; sm = list(d['smiles'][:d['n_orig']])
            kk = [Rk.K.get(s, '~' + s) if s in Rk.K else '~' + s for s in sm]
            it = next((i for i, k in enumerate(kk) if k == tk), None); ic = next((i for i, k in enumerate(kk) if k == cmp_k), None)
            if it is None or ic is None:
                pair_rows.append(dict(panel=p, molecule_id=m, cmp=cmp_k, in_pool_t=it is not None, in_pool_c=ic is not None))
                continue
            S = SCO[(p, m)]
            pr = dict(panel=p, molecule_id=m, cmp=cmp_k, cmp_iso=comp.get(cmp_k) == tc, in_pool_t=True, in_pool_c=True,
                      n_cand=len(sm), rrf_Dp=row['rrf_Dp'], rrf_P=row['rrf_P'], rrf_pub=row['rrf_pub'])
            for ka, s_ in ((k_, v_) for k_, v_ in S['sa'].items() if k_ in RA):
                pr[f'a_{ka}_t'], pr[f'a_{ka}_c'] = float(s_[it]), float(s_[ic])
                rn = 1 - rank_norm(s_); pr[f'a_{ka}_rn_t'], pr[f'a_{ka}_rn_c'] = float(rn[it]), float(rn[ic])
            for kb, s_ in S['sb'].items():
                pr[f'b_{kb}_t'], pr[f'b_{kb}_c'] = float(s_[it]), float(s_[ic])
                rn = 1 - rank_norm(s_); pr[f'b_{kb}_rn_t'], pr[f'b_{kb}_rn_c'] = float(rn[it]), float(rn[ic])
            pair_rows.append(pr)
            for blk, X, F, RR_ in (('a', d['Xpo'], FA, RA), ('b', d['Xo'], FB, RB)):
                xt, xc = X[it], X[ic]
                for kr, ms in RR_.items():
                    base = prob(ms, np.vstack([xt, xc])); mg = float(base[0] - base[1])
                    Xs = np.repeat(xc[None, :], len(F), 0)
                    for j in range(len(F)):
                        Xs[j, j] = xt[j]
                    pc_ = prob(ms, Xs)
                    for j, f in enumerate(F):
                        feat_rows.append(dict(panel=p, molecule_id=m, blk=blk, ranker=kr, feat=f, xt=float(xt[j]), xc=float(xc[j]),
                                              margin=mg, contrib=float(pc_[j] - base[1])))   # c の j を t の値にしたときの p(c) の変化の符号反転 = t 側への寄与
    R = pd.DataFrame(out_rows); PRS = pd.DataFrame(pair_rows); F = pd.DataFrame(feat_rows)
    R.to_parquet(os.path.join(OUT_PM, 'per_molecule.parquet')); PRS.to_parquet(os.path.join(OUT_PM, 'pairs.parquet'))
    F.to_parquet(os.path.join(OUT_PM, 'feat_swap.parquet'))
    arms = [c[4:] for c in R.columns if c.startswith('rrf_') and not c.startswith('rrf_top')]
    summ = {}
    for a in arms:
        o = dict(rr_rrf=round(float(sum(rrv(x) for x in R[f'rrf_{a}'])), 3), top1_rrf=int((R[f'rrf_{a}'] == 1).sum()),
                 rr_rrf_Pv4=round(float(sum(rrv(x) for x in R[f'rrfPv4_{a}'])), 3),
                 lost_iso=int(R[f'rrf_top_iso_{a}'].sum()),
                 vote_truth_over_iso=int(sum(1 for t, c in zip(R[f'eng_t_{a}'], R[f'eng_c_{a}']) if pd.notna(t) and (pd.isna(c) or t < c))),
                 vote_iso_over_truth=int(sum(1 for t, c in zip(R[f'eng_t_{a}'], R[f'eng_c_{a}']) if pd.notna(c) and (pd.isna(t) or c < t))),
                 n_with_iso=int(R.comp_iso.notna().sum()))
        summ[a] = o
    res['n_mbtype'] = {p: int((R.panel == p).sum()) for p in PANELS}
    res['arms_rrf'] = summ
    # 票が分かれた分子 (D′ の v4 で: D′ の engine 2 だと RRF の 1 位が正解でない かつ P の engine 2 だと 1 位)
    fl = R[(R.rrf_Dp != 1) & (R.rrf_P == 1)]
    res['flip_Dp_vs_P'] = [dict(m=r.molecule_id[:16], panel=r.panel, r_e1=int(r.r_e1), iso=bool(r.rrf_top_iso_Dp),
                                **{f'rrf_{a}': (None if pd.isna(r[f'rrf_{a}']) else int(r[f'rrf_{a}'])) for a in arms},
                                eng_t={a: (None if pd.isna(r[f'eng_t_{a}']) else int(r[f'eng_t_{a}'])) for a in ('Dp', 'P', 'pub', 'o5s0', 'o6s0', 'o38', 'own2')})
                           for _, r in fl.iterrows()]
    fl2 = R[(R.rrf_Dp != 1) & (R.rrf_pub == 1)]
    res['flip_Dp_vs_pub_n'] = len(fl2); res['flip_Dp_vs_P_n'] = len(fl)
    res['flip_rev_P_vs_Dp_n'] = int(((R.rrf_Dp == 1) & (R.rrf_P != 1)).sum())
    # 群ごとの反実仮想 (RRF の段の RR の和、MB 型): pub に 1 つずつ自前を足す / Dp から 1 つずつ公開に戻す (pool は近似)
    s = {a: summ[a]['rr_rrf'] for a in arms}
    res['cf_nofp'] = {a: dict(rr_rrf=summ[a]['rr_rrf'], rr_rrf_Pv4=summ[a]['rr_rrf_Pv4'], top1=summ[a]['top1_rrf']) for a in arms if 'nofp' in a or a in ('pub', 'Dp', 'own2', 'fit_o5s0_pub')}
    res['cf_group'] = dict(add_to_pub={'O5': round(s['o5s0'] - s['pub'], 3), 'O6': round(s['o6s0'] - s['pub'], 3),
                                       'O3O8_pool': round(s['o38'] - s['pub'], 3), 'O5+O6': round(s['own2'] - s['pub'], 3)},
                           revert_from_Dp={'pool (Dp → own2)': round(s['own2'] - s['Dp'], 3),
                                           'O5 (own2 → o6s0, 公開 pool で近似)': round(s['o6s0'] - s['own2'], 3),
                                           'O6 (own2 → o5s0, 公開 pool で近似)': round(s['o5s0'] - s['own2'], 3)},
                           seed1={'O5 s1': round(s['o5s1'] - s['pub'], 3), 'O6 s1': round(s['o6s1'] - s['pub'], 3)})
    # 特徴の寄与 (票が分かれた分子 × 競合): 自前 − 公開 の t 側への寄与の差 (負 = 自前の ranker がその特徴で競合に票を入れる)
    if len(F):
        fm = set(fl.molecule_id) | set(fl2.molecule_id)
        Fz = F[F.molecule_id.isin(fm)]
        fo = {}
        for blk, own in (('a', 'o5s0'), ('b', 'o6s0')):
            X = Fz[Fz.blk == blk].pivot_table(index=['molecule_id', 'feat'], columns='ranker', values='contrib').reset_index()
            X['d'] = X[own] - X['pub']
            g = X.groupby('feat').d.agg(['mean', 'sum', lambda v: int((v < -0.005).sum())]).rename(columns={'<lambda_0>': 'n_neg'})
            fo[blk] = {f: dict(mean=round(float(r['mean']), 4), n_neg=int(r['n_neg'])) for f, r in g.sort_values('mean').head(8).iterrows()}
            Xv = Fz[(Fz.blk == blk) & (Fz.ranker == 'pub')]
            fo[f'{blk}_val_t_minus_c'] = {f: round(float((Xv[Xv.feat == f].xt - Xv[Xv.feat == f].xc).mean()), 4) for f in list(fo[blk])}
        res['feat_swap_own_minus_pub'] = fo
        res['n_feat_mols'] = len(set(Fz.molecule_id))
    if len(PRS) and 'a_pub_t' in PRS:
        Z = PRS[PRS.molecule_id.isin(set(fl.molecule_id) | set(fl2.molecule_id)) & PRS.in_pool_t & PRS.in_pool_c]
        res['pair_scores_flip'] = {c: round(float((Z[f'{c}_t'] - Z[f'{c}_c']).mean()), 4) for c in
                                   ('a_pub', 'a_o5s0', 'b_pub', 'b_o6s0', 'a_pub_rn', 'a_o5s0_rn', 'b_pub_rn', 'b_o6s0_rn')} if len(Z) else {}
        res['pair_scores_flip']['n'] = len(Z)
        Za = PRS[PRS.in_pool_t & PRS.in_pool_c & PRS.cmp_iso.astype(bool)]
        res['pair_scores_all_iso'] = {c: dict(t_over_c=int(((Za[f'{c}_t'] - Za[f'{c}_c']) > 0).sum()), n=len(Za))
                                      for c in ('a_pub', 'a_o5s0', 'b_pub', 'b_o6s0')}
    # 特徴の寄与を全ての異性体の対 (MB 型で正解と競合の異性体が公開の pool の窓に居る分子) に広げる (票が分かれた 2 分子だけでは n が小さい)
    if len(F) and len(PRS):
        im = set(PRS[PRS.in_pool_t & PRS.in_pool_c & PRS.cmp_iso.astype(bool)].molecule_id)
        Fz = F[F.molecule_id.isin(im) & (F.blk == 'a')]
        X = Fz.pivot_table(index=['molecule_id', 'feat'], columns='ranker', values='contrib').reset_index()
        X['d'] = X['o5s0'] - X['pub']
        g = X.groupby('feat').d.agg(['mean', lambda v: int((v < -0.005).sum()), lambda v: int((v > 0.005).sum())])
        g.columns = ['mean', 'n_neg', 'n_pos']
        res['feat_swap_a_all_iso'] = dict(n_mol=len(im), top_neg={f: dict(mean=round(float(r['mean']), 4), n_neg=int(r.n_neg), n_pos=int(r.n_pos))
                                                                  for f, r in g.sort_values('mean').head(8).iterrows()})
        fpc = ['fp_z', 'fp_rank', 'fp_gap', 'fpn_z', 'fpn_rank', 'fp_ismax']
        Y = X[X.feat.isin(fpc)].groupby('molecule_id')[['pub', 'o5s0']].sum()
        res['feat_swap_a_all_iso']['fp6_sum_contrib'] = dict(pub=round(float(Y.pub.mean()), 4), o5s0=round(float(Y.o5s0.mean()), 4),
                                                             n_own_more_neg=int((Y.o5s0 < Y.pub - 0.005).sum()), n=len(Y))
    # 学習行の中の列ごとの判別力: group の中の正例の順位 (列の値の降順、同点は平均) の MRR。自前の行で FP の列が強ければ ranker がそれを信じる
    def col_mrr(z, cols, sub=None):
        G_, Y_ = z['G'], z['Y']
        msk = np.ones(len(Y_), bool) if sub is None else sub
        out = {}
        df = pd.DataFrame({'G': G_[msk], 'Y': Y_[msk]})
        for j in cols:
            df['v'] = z['X'][msk, j]
            rk = df.groupby('G').v.rank(ascending=False, method='average')
            out[FA[j]] = round(float((1.0 / rk[df.Y.values == 1]).mean()), 4)
        return out
    cols = [0, 1, 5, 6, 10, 15, 16, 18, 19, 21, 22]
    zA = {k: np.load(v, allow_pickle=True) for k, v in NPZ_A.items()}
    res['train_rows_col_mrr_a'] = {k: col_mrr(z, cols) for k, z in zA.items()}
    zo = zA['o5s0']
    res['train_rows_col_mrr_a']['o5s0_by_Q'] = {int(q): col_mrr(zo, cols, zo['Q'] == q) for q in np.unique(zo['Q'])}
    res['train_rows_col_mrr_a']['by_M'] = {k: {int(mm): col_mrr(z, [16, 19, 0, 5], z['M'] == mm) for mm in (0, 1)} for k, z in zA.items()}
    # ranker (a) の点の中での FP の列の重み: 異性体の対で、FP の 6 列を競合の値に揃えたときの p(t) − p(c) の変化 (上の fp6_sum_contrib と同じ向き)
    json.dump(res, open(os.path.join(OUT_EV, 'engine2.json'), 'w'), ensure_ascii=False, indent=1, default=str)
    print(json.dumps({k: res[k] for k in ('check', 'n_mbtype', 'arms_rrf', 'cf_group', 'flip_Dp_vs_P_n', 'flip_Dp_vs_pub_n', 'flip_rev_P_vs_Dp_n')},
                     ensure_ascii=False, default=str))


if __name__ == '__main__':
    main()
