"""PROP-143 段 2 skew (M3、記述・線なし): 提出用の C NP_full@R-fz (16 seed、final_train) が学んだ水準と NB の水準の特徴のずれ (p136 の skew_s.py の型)。

同じ候補 (δ の C の候補、p134/cands) の 3 つの表に C を当てる (守りの相手は 3 つとも R_m の窓 = 列のずれだけを切り出す):
  m    = C が学んだ水準 (data/processed/p136/feat_rx/fz/<lane>: e1 = R_m の注入 + 族 22 列は O (Q_up1)、up1 の隠し)
  s_u  = skew_s の R_s の表 (隠しなし) の族 22 列を Q_up1 の z で作り直した物 (R_m → R_s のずれだけ)
  s_q  = 同じく Q の qfull (NB の版、scripts/p143/fzq_src.py = NB の上書きの式)。= NB の水準
族の値は scripts/p136/hinj_m.py --fzq (tag fzq) の rec[q]['FZ'] から、表の行は e1_attach と同じ揃え (分子の行の順 × ok)。
identity: (1) s_u の族 22 列が O の表 (p134/feat) と全桁一致 (同じ候補・同じ Q_up1、lib_max・ap・fr_int は隠しで違う行を除く)
          (2) m の表に 16 本を当て直した予測が NP_full@R-fz の pred.pkl と全桁一致 (3) fzq の self-test (R_s の z で族を作り直し X と一致)
読む量: d = G_s − G_m (C+守りの RR、守りあり・なし)、C の 1 位が替わった分子の割合、族 22 列と他の e1 104 列のずれ (行の割合・SMD)
→ experiments/evidence/p143-skew/skew.json
usage: P136XR_VAR=R-fz P136XR_REG=1 P143_TAG=final PYTHONHASHSEED=0 PYTHONPATH=<wt>/src scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p143/skew.py
"""
import hashlib, json, os, pickle, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
assert os.environ.get('P136XR_VAR') == 'R-fz' and os.environ.get('P143_TAG') == 'final'
sys.path.insert(0, os.path.join(ROOT, 'scripts/p136'))
import fit_xr as XR  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

FX, S2 = XR.FX, XR.S2
LANES = os.environ.get('P143_SKEW_LANES', 'mm2a_0 mm2a_1 mm2a_2 mb32').split()   # 試しは mb32 だけ (evidence は書かない)
SKEW = os.path.join(XR.MAIN, 'processed/p136/skew_s')
EVP = os.path.join(ROOT, 'experiments/evidence/p143-skew')
FZC = list(XR.FAMS['fz'])
NB, BSEED = 2000, 20261113


def boot(v, rng):
    v = np.asarray(v, float)
    b = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(NB)]
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def fz_tables(l, Ts):
    """skew_s の表 Ts の族 22 列を fzq の up1・qfull で置き換えた 2 つの表と、self-test の記録"""
    d = pickle.load(open(os.path.join(SKEW, 'hfeat', f'{l}_inj_s_fzq', 'c0of1.pkl'), 'rb'))
    meta = d['meta']
    assert meta['fzq']['cols'] == FZC, 'fzq の列の並び'
    mc = meta['cols']
    out = {v: Ts.copy() for v in ('up1', 'qfull')}
    # pandas 3 の copy-on-write で .values は読み取り専用 → 族の列は numpy の写しに書き、最後に df へ戻す
    arr = {v: {c: Ts[f'e1__{c}'].to_numpy(copy=True) for c in FZC} for v in out}
    mid = Ts.molecule_id.astype(str).values
    gi = pd.Series(np.arange(len(Ts))).groupby(mid, sort=False).indices
    n_al, al_max = 0, 0.0
    for q, r in d['rec'].items():
        ii = gi[str(q)]
        ok = np.asarray(r['ok'], bool)
        assert len(ok) == len(ii) and int(ok.sum()) == r['M'].shape[0], (l, q)
        jj = ii[ok]
        a = r['M'][:, mc.index('fz')].astype(float); b = Ts['e1__fz'].values[jj].astype(float)
        al_max = max(al_max, float(np.nanmax(np.abs(a - b))) if len(a) else 0.0); n_al += 1
        for v in out:
            for k, c in enumerate(FZC):
                arr[v][c][jj] = r['FZ'][v][:, k]
    for v in out:
        for c in FZC:
            out[v][f'e1__{c}'] = arr[v][c]
    assert al_max == 0.0, (l, 'fzq の R_s の列と skew_s の表が揃わない', al_max)
    missing = sorted(set(gi) - set(map(str, d['rec'])))
    return out, dict(mols_fzq=n_al, mols_table=len(gi), mols_missing=missing[:10], n_missing=len(missing), stats=meta['fzq']['stats'],
                     src_sha=meta['fzq']['src_sha'], torch=meta['torch'], python=meta['python'])


def col_shift(A, B, cols, okm):
    cs = {}
    for c in cols:
        a_, b_ = A.loc[okm, c].values.astype(float), B.loc[okm, c].values.astype(float)
        fin = np.isfinite(a_) & np.isfinite(b_)
        dd = b_[fin] - a_[fin]
        sd_ = float(np.nanstd(a_[fin])) if fin.any() else 0.0
        cs[c] = dict(frac_changed=float((np.abs(dd) > 1e-6 * np.maximum(1, np.abs(a_[fin]))).mean()) if fin.any() else 0.0,
                     smd=float(dd.mean() / sd_) if sd_ > 0 else 0.0,
                     sd_ratio=float(np.nanstd(b_[fin]) / sd_) if sd_ > 0 else None,
                     corr=float(np.corrcoef(a_[fin], b_[fin])[0, 1]) if fin.sum() > 2 and sd_ > 0 and np.nanstd(b_[fin]) > 0 else None)
    return cs


def main():
    import lightgbm as lgb
    feats, _ = FX.FA.feats_mono()
    assert len(feats) == 155
    AD = os.path.join(XR.OUTD, 'arms', 'NP_full')
    ft = json.load(open(os.path.join(ROOT, 'experiments/evidence/p143-s1/final_theta.json')))
    th = float(ft['theta_Rm']['theta_rule_value'])
    assert abs(th - 2.1472138640841756) < 1e-12, th
    pr_m = FX.load_pred('NP_full')
    seeds = pr_m['seeds']; assert len(seeds) == 16 and list(seeds) == ft['seeds']
    B = {}
    for sd in seeds:
        p_ = os.path.join(AD, 'models', f'NP_full_finaltrain_s{sd}.txt')
        assert hashlib.sha256(open(p_, 'rb').read()).hexdigest() == ft['models'][os.path.basename(p_)], (p_, 'C の重みの sha256')
        assert FX.R.weight_kind(p_)[0] == 'final_train'
        B[sd] = lgb.Booster(model_file=p_)
    S2.set_partner(XR.E1W_R)
    e1c = [c for c in feats if c.startswith('e1__')]
    fzc = ['e1__' + c for c in FZC]
    oth_e1 = [c for c in e1c if c not in fzc]
    rng = np.random.default_rng(BSEED)
    out = dict(prop='PROP-143', id='p143-skew', stage='段 2 skew (M3): 測る版 (R_m + 族 O の Q_up1) と NB の版 (R_s + 族 O の qfull) の特徴のずれ',
               arm='NP_full@R-fz (16 seed、final_train、木 178)', theta=th, partner='R_m の窓 (3 つの表とも、列のずれだけ)', lanes={})
    allv = {}
    for l in LANES:
        Tm = pd.read_parquet(os.path.join(XR.FEAT_V, f'{l}.parquet'))
        Ts = pd.read_parquet(os.path.join(SKEW, 'feat', f'{l}.parquet'))
        To = pd.read_parquet(os.path.join(XR.FEAT_O, f'{l}.parquet'))
        for T_ in (Ts, To):
            assert len(Tm) == len(T_) and (Tm.molecule_id.astype(str).values == T_.molecule_id.astype(str).values).all() \
                and (Tm.key.values == T_.key.values).all(), (l, '行が違う')
        oth = [c for c in feats if c not in e1c]
        assert all(XR._eq(Tm[c].values, Ts[c].values) for c in oth), (l, 'e1 以外の列が違う')
        TT, rec = fz_tables(l, Ts)
        # identity (1): s_u の族 = O の表 (隠しで lib_max・ap・fr_int が違う行は掛け合わせ 5 列だけ除く)
        okm = Tm.e1_ok.values.astype(bool) & Ts.e1_ok.values.astype(bool)
        same_in = np.ones(len(Ts), bool)
        for c in ('e1__lib_max', 'e1__ap', 'e1__fr_int'):
            same_in &= (To[c].values == Ts[c].values) | (np.isnan(To[c].values) & np.isnan(Ts[c].values))
        # agree_lib・agree_ap は分子の中の lib_max・ap の argmax の候補で決まる (fzq_src.py) → 分子の全行で入力が同じ分子だけで比べる
        mol_same = pd.Series(same_in).groupby(Tm.molecule_id.astype(str).values, sort=False).transform('all').values.astype(bool)
        idt = {}
        for c in fzc:
            sel = okm & ((mol_same if c[4:] in ('agree_lib', 'agree_ap') else same_in) if c[4:] in XR._FZX else True)
            a_, b_ = TT['up1'].loc[sel, c].values.astype(float), To.loc[sel, c].values.astype(float)
            idt[c] = float(np.nanmax(np.abs(a_ - b_) / np.maximum(1, np.abs(b_)))) if sel.any() else None
        rec['identity_up1_vs_O'] = dict(max_rel=max(v for v in idt.values() if v is not None), rows=int(okm.sum()),
                                        rows_inputs_same=int((okm & same_in).sum()), rows_mol_inputs_same=int((okm & mol_same).sum()), per_col=idt, worst=max(idt, key=lambda k: idt[k] or 0))
        assert rec['identity_up1_vs_O']['max_rel'] < 1e-6, (l, 'Q_up1 の族が O の表と一致しない', rec['identity_up1_vs_O'])
        # identity (3): self-test
        for v, st in rec['stats'].items():
            assert st['self_bad_rows'] == 0 and st['self_max'] < 1e-4, (l, v, 'fzq の self-test', st)
        # identity (2): m の表の予測 = pred.pkl
        idn = True
        ps = {v: dict(seeds=seeds, n_trees=pr_m['n_trees'], pred={l: {}}) for v in TT}
        for sd in seeds:
            pm = B[sd].predict(Tm[feats]); idn &= bool(np.array_equal(pm, pr_m['pred'][l][sd][0]))
            for v, T_ in TT.items():
                ps[v]['pred'][l][sd] = (B[sd].predict(T_[feats]), B[sd].predict(T_[feats], raw_score=True))
        assert idn, (l, 'identity: m の表に当て直した予測が pred.pkl と違う')
        rec['identity_m_pred_eq'] = idn
        ke = sorted(set(FX.fe_lane(l).molecule_id))
        ag = {'m': FX.agg_arm('NP_full', th, ke, n=16, lane=l, pr=pr_m)}
        for v in TT:
            ag[v] = FX.agg_arm('NP_full', th, ke, n=16, lane=l, pr=ps[v])
        rec['n_mol'] = len(ke)
        mid = Tm.molecule_id.astype(str).values
        t1 = {k: pd.DataFrame(dict(m=mid, k=Tm.key.values, s=a['s_bar'])).sort_values(['m', 's'], ascending=[True, False]).groupby('m').k.first()
              for k, a in ag.items()}
        for nm, (x, y) in dict(qfull_minus_m=('qfull', 'm'), up1_minus_m=('up1', 'm'), qfull_minus_up1=('qfull', 'up1')).items():
            r_ = {}
            for g in ('on', 'off'):
                d = np.asarray(ag[x][g]) - np.asarray(ag[y][g])
                allv.setdefault((nm, g), []).append(d)
                r_[g] = dict(G_y=float(np.mean(ag[y][g])), G_x=float(np.mean(ag[x][g])), d=float(d.mean()), ci95=boot(d, rng),
                             n_up=int((d > 0).sum()), n_down=int((d < 0).sum()))
            r_['top1_changed_frac'] = float((t1[y] != t1[x].reindex(t1[y].index)).mean())
            r_['fire'] = dict(y=float(np.mean(ag[y]['fire'])), x=float(np.mean(ag[x]['fire'])))
            rec[nm] = r_
        cs_q = col_shift(Tm, TT['qfull'], fzc, okm)
        cs_u = col_shift(Tm, TT['up1'], fzc, okm)
        cs_o = col_shift(Tm, Ts, oth_e1, okm)
        rec['fz_cols_qfull_vs_m'] = cs_q
        rec['fz_summary'] = dict(qfull_vs_m=dict(frac_changed_mean=float(np.mean([x['frac_changed'] for x in cs_q.values()])),
                                                 abs_smd_median=float(np.median([abs(x['smd']) for x in cs_q.values()])),
                                                 abs_smd_max=float(max(abs(x['smd']) for x in cs_q.values())),
                                                 corr_median=float(np.nanmedian([x['corr'] for x in cs_q.values() if x['corr'] is not None]))),
                                 up1_vs_m=dict(frac_changed_mean=float(np.mean([x['frac_changed'] for x in cs_u.values()])),
                                               abs_smd_max=float(max(abs(x['smd']) for x in cs_u.values()))),
                                 other_e1_Rs_vs_Rm=dict(n_cols=len(cs_o), frac_changed_mean=float(np.mean([x['frac_changed'] for x in cs_o.values()])),
                                                        abs_smd_median=float(np.median([abs(x['smd']) for x in cs_o.values()])),
                                                        abs_smd_max=float(max(abs(x['smd']) for x in cs_o.values()))))
        out['lanes'][l] = rec
        print('[p143 skew]', l, json.dumps({k: v for k, v in rec.items() if k not in ('fz_cols_qfull_vs_m', 'stats')}, default=str), flush=True)
    for (nm, g), v in allv.items():
        d = np.concatenate([x for x, l_ in zip(v, LANES) if l_.startswith('mm2a')] or v)
        out.setdefault('mm2a', {}).setdefault(nm, {})[g] = dict(n_mol=int(len(d)), d=float(d.mean()), ci95=boot(d, rng))
    out['note'] = ('d > 0 = 前の表より後の表のほうが C+守りの RR が高い。qfull_minus_m = NB の水準 − 学んだ水準 (主の読み)、up1_minus_m = R_m → R_s と隠しの分、'
                   'qfull_minus_up1 = Q_up1 → qfull の分。守りの相手は 3 つとも R_m (NB の相手 R_s の発火の差は smoke で別に読む)。bootstrap は分子の単位、記述')
    if len(LANES) < 4:
        print('[p143 skew] 試し (lane が足りない) なので evidence は書かない', flush=True); return
    os.makedirs(EVP, exist_ok=True)
    json.dump(out, open(os.path.join(EVP, 'skew.json'), 'w'), indent=1, ensure_ascii=False, default=FX.FA._j)
    print('[p143 skew] mm2a', json.dumps(out['mm2a']), flush=True)


if __name__ == '__main__':
    main()
