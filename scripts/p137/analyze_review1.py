"""PROP-137 考察レビュー 1 巡目 (11-11) の反映の材料 (記述、判定に使わない)。mece.json (p137-mece) は替えず、別の file に書く。

  B1: np の得 +0.061 を「兄弟の帯 (採点した C が学んだ側の np との Tc の最大、割り 5 通りの平均) × 参照の本数の帯 (c1_ref)」の交差表で。
      帯ごとに N・点 (X_on − A_on)・A_on (水準)・伸びしろ (1 − A_on)・取り返し率 (点 / 伸びしろ)・塊の bootstrap の 95%。
      兄弟の上積み = 近い帯 (Tc 0.4〜0.85) の点 − 遠い帯 (< 0.4) の点 (素の差) と、参照の本数の帯で揃えた差
      (遠い帯の参照の帯ごとの点 / 取り返し率を近い帯の参照の構成で重み付け)。上積み × 近い帯の分子 / 241 = np の得のうち兄弟の上積みの分。
      6 倍の分解: 実測 / 期待 = (C だけの差 / 期待の C だけ +0.020) × (守りの残りの割合 / 見込み 1/2)
  M2: 未使用の test 型 73・それ以外 177 を「241 との Tc の最大の帯 × 参照の本数の帯」で (段 1 の交差 s1・段 2 の NP_full s2)
  B2: θ の反実仮想。NP_full に A′ の θ 2.0115、A′ に NP_full の θ 1.9713 を当て、C2b・未使用・C2a の守りつきの差と上書き・harm・戻しを
      4 通り (θ の組) で並べる。あわせて C2b の gap (C の 1 位 w と engine 1 の 1 位 e の raw の差、e の位置 ≥ 2) の分布を
      A′ と NP_full で (全体・C の 1 位が正解の分子)
  M1 (ev1_m1.parquet が在れば): E180C1・NPXN の np の得を同じ兄弟の帯 × 参照の帯で
出力: experiments/evidence/p137-analysis/review1.json (分子 id は書かない)
usage: CASMI_MAX_WORKERS=4 scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p137/analyze_review1.py
"""
import json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import fit_x as FX  # noqa: E402

PR = FX.PR
OUT = os.path.join(FX.ROOT, 'experiments/evidence/p137-analysis')
SIB = [(-1.0, 0.4, '<0.4'), (0.4, 0.6, '0.4-0.6'), (0.6, 0.85, '0.6-0.85')]
REF = ['ref>100', 'ref11-100', 'ref<=10']
NB = 2000
RNG = np.random.default_rng(13711)


def sib_arrays(E, mk):
    """np: 採点した C が学んだ側の np との Tc の最大 (割り 5 通りの平均)。C1 全体: np の 241 との Tc の最大 (np 自身は自分を除く)"""
    from rdkit import DataStructs
    from casmi import roles as RO
    import k_split as KS
    np_ = KS.load()
    sp = pd.read_parquet(os.path.join(PR, 'p137/k_split.parquet')).set_index('key').reindex(np_.key)
    salts = [c for c in sp.columns if c.startswith('p137-npx-')]
    assert len(salts) == 5 and sp[salts].notna().all().all()
    fnp = RO._fps(np_.smiles_orig.tolist())
    sim = np.array([DataStructs.BulkTanimotoSimilarity(f, fnp) for f in fnp])
    sib = np.zeros(len(np_))
    for s in salts:
        h = sp[s].values.astype(int)
        for i in range(len(np_)):
            sib[i] += sim[i, h != h[i]].max() / len(salts)
    k2s = dict(zip(np_.key, sib))
    sx = np.full(len(E), np.nan)
    sx[mk['np']] = [k2s[k] for k in E.key.values[mk['np']]]
    S = pd.read_parquet(RO.RV / 'structs.parquet', columns=['key', 'smiles_orig']).drop_duplicates('key').set_index('key')
    sa = np.full(len(E), np.nan)
    m = mk['unused']
    ks = E.key.values[m]
    assert pd.Index(ks).isin(S.index).all()
    fu = RO._fps(S.loc[ks, 'smiles_orig'].tolist())
    sa[m] = [max(DataStructs.BulkTanimotoSimilarity(f, fnp)) for f in fu]
    assert np.isfinite(sx[mk['np']]).all() and np.isfinite(sa[m]).all()
    return sx, sa


def band(v):
    out = np.full(len(v), None, dtype=object)
    for lo, hi, nm in SIB:
        out[(v >= lo) & (v < hi)] = nm
    return out


def boot_idx(cl, m):
    """塊の bootstrap の添字 (m の中の分子を塊ごとに引き直す)。NB 回"""
    ix = np.where(m)[0]
    c = cl[ix]
    u, inv = np.unique(c, return_inverse=True)
    members = [ix[inv == j] for j in range(len(u))]
    for _ in range(NB):
        pick = RNG.integers(0, len(u), len(u))
        yield np.concatenate([members[j] for j in pick])


def cell(d, a_on, x_on, cl, m):
    n = int(m.sum())
    if n == 0:
        return dict(n=0)
    pt = float(d[m].mean()); lev = float(a_on[m].mean())
    bs = [d[b].mean() for b in boot_idx(cl, m)] if n >= 3 else [np.nan]
    return dict(n=n, pt=round(pt, 4), lo=round(float(np.nanquantile(bs, 0.025)), 4), hi=round(float(np.nanquantile(bs, 0.975)), 4),
                A_on=round(lev, 4), X_on=round(float(x_on[m].mean()), 4), headroom=round(1 - lev, 4),
                recapture=(round(pt / (1 - lev), 3) if 1 - lev > 1e-9 else None))


def uplift(d, a_on, sb, rb, m_all, cl):
    """近い帯 (0.4〜0.85) − 遠い帯 (< 0.4): 素の差、参照の帯で揃えた差 (点の重み付け・取り返し率の重み付け)。塊の bootstrap の 95%"""
    near = np.isin(sb, ['0.4-0.6', '0.6-0.85'])
    far = sb == '<0.4'

    def stat(ix):
        cnt = np.zeros(len(d))
        np.add.at(cnt, ix, 1)
        w = cnt
        nr = m_all & near; fr = m_all & far
        if w[nr].sum() == 0 or w[fr].sum() == 0:
            return np.nan, np.nan, np.nan
        raw = np.average(d[nr], weights=w[nr]) - np.average(d[fr], weights=w[fr])
        exp_pt, exp_rc, wsum = 0.0, 0.0, 0.0
        for r in REF:
            fn = fr & (rb == r); nn = nr & (rb == r)
            wn = w[nn].sum()
            if wn == 0:
                continue
            if w[fn].sum() == 0:
                return raw, np.nan, np.nan
            gf = np.average(d[fn], weights=w[fn])
            hf = 1 - np.average(a_on[fn], weights=w[fn])
            hn = 1 - np.average(a_on[nn], weights=w[nn])
            exp_pt += wn * gf
            exp_rc += wn * (gf / hf if hf > 1e-9 else 0.0) * hn
            wsum += wn
        obs = np.average(d[nr], weights=w[nr])
        return raw, obs - exp_pt / wsum, obs - exp_rc / wsum
    full = stat(np.where(m_all)[0])
    bs = np.array([stat(b) for b in boot_idx(cl, m_all)])
    n_near = int((m_all & near).sum()); N = int(m_all.sum())
    o = {}
    for i, nm in enumerate(('raw', 'ref_adj_pt', 'ref_adj_recapture')):
        o[nm] = dict(uplift=round(float(full[i]), 4), lo=round(float(np.nanquantile(bs[:, i], 0.025)), 4),
                     hi=round(float(np.nanquantile(bs[:, i], 0.975)), 4),
                     share_of_cell=round(float(full[i]) * n_near / N, 4), n_near=n_near, N=N)
    return o


def cross_table(d, a_on, x_on, sb, rb, m, cl):
    t = {}
    for _, _, s in SIB:
        t[s] = {r: cell(d, a_on, x_on, cl, m & (sb == s) & (rb == r)) for r in REF}
        t[s]['all'] = cell(d, a_on, x_on, cl, m & (sb == s))
    t['all'] = {r: cell(d, a_on, x_on, cl, m & (rb == r)) for r in REF}
    t['all']['all'] = cell(d, a_on, x_on, cl, m)
    return t


def guard_detail(nm, th, ke, E, lay, sc):
    from c127.guard import ranked_table, guard, _info
    a = FX.agg_arm(nm, th, ke)
    Fe = FX.fe_lane('ev1')
    Dd = pd.DataFrame(dict(m=Fe.molecule_id.values, s=a['s_bar'], r=a['r_bar'], a=Fe.A_a_rank.values, k=Fe.mkey.fillna('#' + Fe.key).values,
                           e1top=(Fe.e1_rank == 1).values, y=Fe.y.values, smiles=Fe.smiles.values))
    info = _info(ranked_table(Dd)).reindex(ke)
    return a, info


def theta_swap(E, ke, mk, sc):
    TA = FX.THETA_A
    S2 = json.load(open(os.path.join(FX.ROOT, 'experiments/evidence/p137-s2/s2.json')))
    TN = S2['theta']['NP_full']['theta_value']
    lay = E.layer.values
    res = {}
    arms = {}
    for nm, th_own, th_other in (('NP_full', TN, TA), ('A_prime', TA, TN)):
        for lab, th in (('own', th_own), ('other', th_other)):
            a, info = guard_detail(nm, th, ke, E, lay, sc)
            arms[(nm, lab)] = (a, info, th)
    cells = dict(C2b=(lay == 'C2b') & sc, C2a=(lay == 'C2a') & sc, unused=mk['unused'] & sc)
    combos = {'規則どおり (N θ_N, A θ_A)': (('NP_full', 'own'), ('A_prime', 'own')),
              'NP_full に θ_A (θ を揃える A 側)': (('NP_full', 'other'), ('A_prime', 'own')),
              'A′ に θ_N (θ を揃える N 側)': (('NP_full', 'own'), ('A_prime', 'other')),
              '両方入れ替え': (('NP_full', 'other'), ('A_prime', 'other'))}
    for lab, (kn, ka) in combos.items():
        an, ina, tn = arms[kn]; aa, inaa, ta = arms[ka]
        o = dict(theta_NP_full=tn, theta_A_prime=ta)
        for c, m in cells.items():
            d = an['on'] - aa['on']; d0 = an['off'] - aa['off']
            o[c] = dict(n=int(m.sum()), total=round(float(d[m].mean()), 5), c_only=round(float(d0[m].mean()), 5),
                        guard_part=round(float((d - d0)[m].mean()), 5),
                        overwrite_N=int(((an['p0'] == 1) & an['fire'] & m).sum()), overwrite_A=int(((aa['p0'] == 1) & aa['fire'] & m).sum()),
                        fire_N=int((an['fire'] & m).sum()), fire_A=int((aa['fire'] & m).sum()),
                        harm_N=int(((an['on'] < an['off'] - 1e-12) & m).sum()), harm_A=int(((aa['on'] < aa['off'] - 1e-12) & m).sum()),
                        restore_N=int(((an['on'] > an['off'] + 1e-12) & m).sum()), restore_A=int(((aa['on'] > aa['off'] + 1e-12) & m).sum()))
        res[lab] = o
    # gap の分布 (C2b・未使用、e の位置 ≥ 2)
    gd = {}
    for c, m in cells.items():
        gd[c] = {}
        for nm in ('NP_full', 'A_prime'):
            a, info, _ = arms[(nm, 'own')]
            ep = info.e_pos.fillna(0).values; g = info.gap.values
            sel = m & (ep >= 2) & np.isfinite(g)
            selw = sel & (a['p0'] == 1)
            q = lambda x: {f'q{int(p * 100)}': round(float(np.quantile(x, p)), 3) for p in (0.1, 0.25, 0.5, 0.75, 0.9)} if len(x) else {}
            gd[c][nm] = dict(n_epos2=int(sel.sum()), quant=q(g[sel]), n_epos2_top1truth=int(selw.sum()), quant_top1truth=q(g[selw]),
                             below_thetaA=int((sel & (g < TA)).sum()), below_thetaN=int((sel & (g < TN)).sum()),
                             top1truth_below_thetaA=int((selw & (g < TA)).sum()), top1truth_below_thetaN=int((selw & (g < TN)).sum()))
    return dict(theta_A=TA, theta_N=TN, combos=res, gap=gd)


def main():
    E, ke, mk = FX.frame()
    ids = pd.Index(ke)
    cl = E.cl.astype(str).values
    rb = E.c1_ref.astype(str).values
    mk['unused_test'] = mk['unused'] & mk['test']; mk['unused_nontest'] = mk['unused'] & mk['nontest']
    s1 = pd.read_parquet(os.path.join(PR, 'p137/fit/s1/ev1_s1.parquet')).set_index('molecule_id').reindex(ids)
    s2 = pd.read_parquet(os.path.join(PR, 'p137/fit/s2/ev1_s2.parquet')).set_index('molecule_id').reindex(ids)
    sc = s2.scored.fillna(False).values.astype(bool)
    sx, sa = sib_arrays(E, mk)
    rep = {}
    X_on, A_on, X_off, A_off = (s1[c].values.astype(float) for c in ('X_on', 'A_on', 'X_off', 'A_off'))
    d1 = X_on - A_on
    sbx = band(sx)
    m = mk['np']
    # ---- B1
    rep['B1_np_sib_x_ref'] = cross_table(d1, A_on, X_on, sbx, rb, m, cl)
    rep['B1_np_sib_x_ref_off'] = cross_table(X_off - A_off, A_off, X_off, sbx, rb, m, cl)
    rep['B1_uplift_on'] = uplift(d1, A_on, sbx, rb, m, cl)
    rep['B1_uplift_off'] = uplift(X_off - A_off, A_off, sbx, rb, m, cl)
    np_on = float(d1[m].mean()); np_off = float((X_off - A_off)[m].mean())
    exp_on, exp_off = 0.010, 0.020
    rep['B1_6x'] = dict(np_on=round(np_on, 4), np_off=round(np_off, 4), ratio_on=round(np_on / exp_on, 2), c_only_ratio=round(np_off / exp_off, 2),
                        guard_keep=round(np_on / np_off, 3), guard_keep_expected=0.5, guard_keep_ratio=round((np_on / np_off) / 0.5, 3),
                        note='実測 / 期待 = (C だけ / 期待の C だけ) × (守りの残りの割合 / 見込み 1/2)')
    # ---- M2
    sba = band(sa)
    for nm in ('unused_test', 'unused_nontest'):
        mm = mk[nm]
        rep[f'M2_{nm}_s1'] = cross_table(d1, A_on, X_on, sba, rb, mm, cl)
        N_on = s2.NP_on.values.astype(float); A2 = s2.A_on.values.astype(float)
        rep[f'M2_{nm}_s2'] = cross_table(np.where(sc, N_on - A2, np.nan), A2, N_on, sba, rb, mm & sc, cl)
    rep['M2_ref_counts'] = {nm: {r: int((mk[nm] & (rb == r)).sum()) for r in REF} for nm in ('np', 'unused_test', 'unused_nontest')}
    # ---- B2
    rep['B2_theta_swap'] = theta_swap(E, ke, mk, sc)
    # ---- M1 (在れば)
    pm = os.path.join(PR, 'p137/fit/s1/ev1_m1.parquet')
    if os.path.exists(pm):
        M1 = pd.read_parquet(pm).set_index('molecule_id').reindex(ids)
        for c, lab in (('E', 'E180C1'), ('N', 'NPXN')):
            xo = M1[f'{c}_on'].values.astype(float)
            rep[f'M1_{lab}_np_sib_x_ref'] = cross_table(xo - A_on, A_on, xo, sbx, rb, m, cl)
            rep[f'M1_{lab}_uplift_on'] = uplift(xo - A_on, A_on, sbx, rb, m, cl)
            rep[f'M1_{lab}_unused_by_test'] = {nm: cell(xo - A_on, A_on, xo, cl, mk[nm]) for nm in ('unused', 'unused_test', 'unused_nontest')}
            rep[f'M1_{lab}_unused_nontest_sib_all'] = cross_table(xo - A_on, A_on, xo, sba, rb, mk['unused_nontest'], cl)
            rep[f'M1_{lab}_unused_test_sib_all'] = cross_table(xo - A_on, A_on, xo, sba, rb, mk['unused_test'], cl)
        rep['M1_present'] = True
    else:
        rep['M1_present'] = False
    rep['note'] = ('記述。帯の 95% は塊 (E.cl) の bootstrap 2,000 回で、割りの揺れ・seed の τ は入れていない。'
                   'uplift の ref_adj_pt = 近い帯の点 − 遠い帯の参照の帯ごとの点を近い帯の参照の構成で重み付けした値、'
                   'ref_adj_recapture = 同じく遠い帯の取り返し率 × 近い帯の伸びしろ')
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, 'review1.json'), 'w') as f:
        json.dump(rep, f, ensure_ascii=False, indent=1, default=float)
    print(json.dumps({k: rep[k] for k in ('B1_uplift_on', 'B1_6x')}, ensure_ascii=False))
    for s in ('<0.4', '0.4-0.6', '0.6-0.85', 'all'):
        print('np', s, {r: (v.get('n'), v.get('pt'), v.get('A_on'), v.get('recapture')) for r, v in rep['B1_np_sib_x_ref'][s].items()})
    for k, v in rep['B2_theta_swap']['combos'].items():
        print(k, {c: (v[c]['total'], v[c]['c_only'], v[c]['guard_part'], v[c]['overwrite_N'], v[c]['overwrite_A']) for c in ('C2b', 'unused')})
    print(json.dumps(rep['B2_theta_swap']['gap'], ensure_ascii=False))


if __name__ == '__main__':
    main()
