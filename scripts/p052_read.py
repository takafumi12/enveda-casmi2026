"""PROP-052 の読み (§3 の線、p052-prereg で固定)。p052_mf.py・p052_sim.py の出力 → experiments/evidence/p052/{read.json, table.csv}。

usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p052_read.py
"""
import json, os, pickle

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTD = os.path.join(ROOT, 'data/processed/p052')
EV = os.path.join(ROOT, 'experiments/evidence/p052')
RR = os.path.join(ROOT, 'experiments/evidence/p051/rerank/p048_per_molecule.parquet')
B, SEED = 2000, 52


def wilson(k, n, z=1.96):
    if n == 0:
        return [np.nan, np.nan]
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 3), round(c + h, 3)]


def boot(x, stat=np.mean):
    x = np.asarray(x, float); rng = np.random.default_rng(SEED)
    bs = [stat(x[rng.integers(0, len(x), len(x))]) for _ in range(B)]
    return [round(float(np.quantile(bs, .025)), 4), round(float(np.quantile(bs, .975)), 4)]


def rate(s):
    s = np.asarray(s, float)
    return dict(n=len(s), rate=round(float(s.mean()), 3) if len(s) else np.nan, wilson=wilson(int(s.sum()), len(s)))


def layer_non(adds):
    s = set(adds.split(';'))
    for g, a in (('NH4', '[M+NH4]+'), ('H2O', '[M-H2O+H]+'), ('H2O', '[M-2H2O+H]+'), ('Na', '[M+Na]+'), ('K', '[M+K]+')):
        if a in s:
            return g
    return 'neg'


def main():
    tasks = {t['molecule_id']: t for t in pickle.load(open(os.path.join(OUTD, 'tasks.pkl'), 'rb'))}
    mf = pd.read_parquet(os.path.join(EV, 'mf_per_molecule.parquet'))
    rr = pd.read_parquet(RR); rr = rr[rr.panel == 'J-np'].set_index('molecule_id')
    out, tab = {}, []
    # ---------------- R0 identity
    col = {'all': 'f100_all_ll_rank', 'mh': 'f100_mh_ll_rank', 'non': 'f100_non_ll_rank'}
    m = mf[mf.n_window > 0].copy()
    m['rr_rank'] = [rr.at[i, col[v]] for i, v in zip(m.molecule_id, m['var'])]
    m['rr_nw'] = [rr.at[i, 'n_window'] for i in m.molecule_id]
    r0_rank = float((m.f100_rank51 == m.rr_rank).mean()); r0_nw = bool((m.n_window == m.rr_nw).all())
    out['R0'] = dict(rank_match=round(r0_rank, 4), n=len(m), n_window_all_match=r0_nw, passed=bool(r0_rank >= 0.95 and r0_nw),
                     empty_window=int((mf.drop_duplicates('molecule_id').n_window == 0).sum()))
    # ---------------- 案 1 主 (MH 無し 40、var all)
    a = mf[(mf.role == 'main') & (mf.n_window > 0) & (mf.n_valid_spec > 0)].copy()
    a['layer'] = [tasks[i]['group'] for i in a.molecule_id]
    a['has_neg'] = a.adducts.str.contains(r'\]-', regex=True)
    for s in ('f100', 'mfa', 'mf0', 'comb'):
        a[f'{s}_t25'] = (a[f'{s}_pess'] <= 25).astype(float)
        a[f'{s}_rr'] = np.where(a[f'{s}_pess'] <= 25, 1 / a[f'{s}_pess'], 0.0)
        a[f'{s}_t25e'] = (a[f'{s}_exp'] <= 25).astype(float)
    dtop = a.mfa_t25 - a.f100_t25
    dL = np.log10(a.f100_pess) - np.log10(a.mfa_pess)
    D = dict(n=len(a), dtop=round(float(dtop.mean()), 4), dtop_ci=boot(dtop), dL=round(float(dL.mean()), 4), dL_ci=boot(dL),
             up=int(((a.mfa_t25 == 1) & (a.f100_t25 == 0)).sum()), down=int(((a.mfa_t25 == 0) & (a.f100_t25 == 1)).sum()))
    if D['dtop'] >= 0.10 and D['dtop_ci'][0] > 0:
        v = 'R1+ MetFrag 単独が FPNet より上'
    elif D['dtop_ci'][1] < 0.10 and D['dL_ci'][1] < 0.15:
        v = 'R1- 上回らない'
    elif D['dL_ci'][0] > 0.15:
        v = 'R1? -> 順位で兆し'
    elif D['dL_ci'][1] < 0.15:
        v = 'R1? -> 上回らない寄り'
    else:
        v = 'R1? -> 測定不能'
    D['verdict'] = v
    for s in ('f100', 'mfa', 'mf0', 'comb'):
        D[s] = dict(top25=rate(a[f'{s}_t25']), top25_exp=round(float(a[f'{s}_t25e'].mean()), 3), rr25=round(float(a[f'{s}_rr'].mean()), 4),
                    rank_med=float(a[f'{s}_pess'].median()))
    for s in ('comb', 'mf0'):
        d = a[f'{s}_t25'] - a.f100_t25
        D[f'{s}_minus_f100'] = dict(dtop=round(float(d.mean()), 4), dtop_ci=boot(d),
                                    dL=round(float((np.log10(a.f100_pess) - np.log10(a[f'{s}_pess'])).mean()), 4))
    D['mfa_minus_mf0_dL'] = round(float((np.log10(a.mf0_pess) - np.log10(a.mfa_pess)).mean()), 4)
    D['ties'] = dict(mfa_tie_med=float(a.mfa_n_tie.median()), mfa_keyed=int(a.mfa_keyed.sum()), t_mfa_q_med=round(float(a.t_mfa_q.median()), 3),
                     t_mfa_med=round(float(a.t_mfa.median()), 3), w_mfa_med=round(float(a.w_mfa_med.median()), 3))
    out['case1_main'] = D
    for (lay, hn), s in a.groupby(['layer', 'has_neg']):
        tab.append(dict(case='1main', layer=lay, has_neg=hn, n=len(s), f100_t25=s.f100_t25.mean(), mfa_t25=s.mfa_t25.mean(),
                        mf0_t25=s.mf0_t25.mean(), comb_t25=s.comb_t25.mean(), f100_rank_med=s.f100_pess.median(),
                        mfa_rank_med=s.mfa_pess.median(), comb_rank_med=s.comb_pess.median(), peaks_med=s.n_peaks_med.median()))
    # ---------------- 案 1 1b (paired 76)
    p = mf[(mf.role == 'paired') & (mf.n_window > 0) & (mf.n_valid_spec > 0)]
    P = p.pivot(index='molecule_id', columns='var')
    P = P[P[('mfa_pess', 'mh')].notna() & P[('mfa_pess', 'non')].notna()]
    lay = pd.Series([layer_non(x) for x in P[('adducts', 'non')]], index=P.index)
    t25 = {(s, v): (P[(f'{s}_pess', v)] <= 25).astype(float) for s in ('f100', 'mfa', 'comb') for v in ('mh', 'non')}
    E1 = dict(n=len(P))
    for s in ('f100', 'mfa', 'comb'):
        d = t25[(s, 'mh')] - t25[(s, 'non')]
        E1[s] = dict(mh=round(float(t25[(s, 'mh')].mean()), 3), non=round(float(t25[(s, 'non')].mean()), 3), d=round(float(d.mean()), 4), d_ci=boot(d))
    for L in ('Na', 'NH4', 'H2O'):
        k = lay == L
        d = t25[('mfa', 'non')][k] - t25[('f100', 'non')][k]
        E1[f'layer_{L}'] = dict(n=int(k.sum()), **{f'{s}_{v}': round(float(t25[(s, v)][k].mean()), 3) for s in ('f100', 'mfa', 'comb') for v in ('mh', 'non')},
                                mfa_minus_f100_non=round(float(d.mean()), 4), ci=boot(d) if k.sum() > 1 else None,
                                mfa_non_rank_med=float(P[('mfa_pess', 'non')][k].median()), f100_non_rank_med=float(P[('f100_pess', 'non')][k].median()))
        tab.append(dict(case='1b', layer=L, n=int(k.sum()), **{f'{s}_{v}_t25': t25[(s, v)][k].mean() for s in ('f100', 'mfa', 'comb') for v in ('mh', 'non')}))
    out['case1_paired'] = E1
    # ---------------- 案 2
    sm = pd.read_parquet(os.path.join(EV, 'sim_per_molecule.parquet'))
    q = sm[sm.qv.isin(['non', 'pos'])].copy()
    q['layer'] = [layer_non(';'.join(tasks[i]['groups']['non' if r == 'paired' else 'pos'].adduct)) for i, r in zip(q.molecule_id, q.role)]
    ok = q.own_mod_nsib_auc.notna() & q.f100_nsib_auc.notna()
    qq = q[ok]
    diff = qq.own_mod_nsib_auc - qq.f100_nsib_auc
    C = dict(n=len(qq), excluded=int((~ok).sum()), no_own=int((q.n_own == 0).sum()), no_nsib=int((q.n_iso - q.n_sib == 0).sum()),
             auc_non=round(float(qq.own_mod_nsib_auc.mean()), 4), auc_non_ci=boot(qq.own_mod_nsib_auc),
             auc_f100=round(float(qq.f100_nsib_auc.mean()), 4), diff=round(float(diff.mean()), 4), diff_ci=boot(diff),
             top1_mod=round(float(qq.own_mod_nsib_top1.mean()), 3), top1_f100=round(float(qq.f100_nsib_top1.mean()), 3),
             auc_cos=round(float(qq.own_cos_nsib_auc.mean()), 4), auc_g2=round(float(qq.own_g2_nsib_auc.mean()), 4),
             n_iso_med=float(qq.n_iso.median()), n_sib_med=float(qq.n_sib.median()))
    lo, hi = C['auc_non_ci']
    if lo > 0.70:
        v = 'R2s 分かれる、FPNet と同等以上' if C['diff'] >= 0 else 'R2f 分かれるが FPNet 未満'
    elif hi < 0.60:
        v = 'R2n 分かれない'
    else:
        v = 'R2? 測定不能'
    C['verdict'] = v
    for (L, role), s in qq.groupby(['layer', 'role']):
        tab.append(dict(case='2', layer=L, role=role, n=len(s), auc_mod=s.own_mod_nsib_auc.mean(), auc_cos=s.own_cos_nsib_auc.mean(),
                        auc_g2=s.own_g2_nsib_auc.mean(), auc_f100=s.f100_nsib_auc.mean(), top1_mod=s.own_mod_nsib_top1.mean(),
                        top1_f100=s.f100_nsib_top1.mean(), own_sim_med=s.own_mod_sim.median(), iso_sim_med=s.iso_mod_sim_med.median(),
                        q_peaks_med=s.q_peaks_med.median()))
    for L in ('Na', 'NH4', 'H2O'):
        s = qq[qq.layer == L]
        C[f'layer_{L}'] = dict(n=len(s), auc_mod=round(float(s.own_mod_nsib_auc.mean()), 4) if len(s) else None,
                               ci=boot(s.own_mod_nsib_auc) if len(s) > 1 else None, auc_f100=round(float(s.f100_nsib_auc.mean()), 4) if len(s) else None)
    s = qq[qq.role == 'main']
    C['noMH_posnon'] = dict(n=len(s), auc_mod=round(float(s.own_mod_nsib_auc.mean()), 4) if len(s) else None,
                            ci=boot(s.own_mod_nsib_auc) if len(s) > 1 else None, auc_f100=round(float(s.f100_nsib_auc.mean()), 4) if len(s) else None)
    # 天井 (MH → MH)・campaign・兄弟
    ce = sm[(sm.qv == 'mh') & sm.own_mod_nsib_auc.notna()]
    C['ceiling_mh'] = dict(n=len(ce), auc_mod=round(float(ce.own_mod_nsib_auc.mean()), 4), ci=boot(ce.own_mod_nsib_auc),
                           auc_f100=round(float(ce.f100_nsib_auc.mean()), 4), top1_mod=round(float(ce.own_mod_nsib_top1.mean()), 3))
    cp = q[q.own_np_mod_nsib_auc.notna()] if 'own_np_mod_nsib_auc' in q else q.iloc[:0]
    C['campaign_own_np'] = dict(n=len(cp), auc_mod=round(float(cp.own_np_mod_nsib_auc.mean()), 4) if len(cp) else None,
                                own_np_sim_med=round(float(cp.own_np_mod_sim.median()), 3) if len(cp) else None,
                                own_sim_med=round(float(cp.own_mod_sim.median()), 3) if len(cp) else None)
    sb = q[q.own_mod_sib_auc.notna()]
    C['siblings'] = dict(n=len(sb), auc_own_vs_sib=round(float(sb.own_mod_sib_auc.mean()), 4) if len(sb) else None,
                         sib_sim_med=round(float(sb.sib_mod_sim_med.median()), 3) if len(sb) else None,
                         nsib_sim_med=round(float(sb.iso_mod_sim_med.median()), 3) if len(sb) else None)
    own_inst = pd.Series(';'.join(q.own_inst).split(';')).value_counts(normalize=True).round(3).head(5).to_dict()
    iso_inst = pd.Series(';'.join(q.iso_inst).split(';')).value_counts(normalize=True).round(3).head(5).to_dict()
    C['instrument'] = dict(own=own_inst, iso=iso_inst)
    out['case2'] = C
    json.dump(out, open(os.path.join(EV, 'read.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    pd.DataFrame(tab).round(4).to_csv(os.path.join(EV, 'table.csv'), index=False)
    print(json.dumps(out, indent=1, ensure_ascii=False, default=float))
    print(pd.DataFrame(tab).round(3).to_string())


if __name__ == '__main__':
    main()
