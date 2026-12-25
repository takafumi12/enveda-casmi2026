"""PROP-104 段 0 T2 (p104-rule の T2_rule・reach_breakdown_user_promise・p104-rule-amend): 腕の再生の採点と ALPHA の機序の数え・LOO・届く分子の内訳。

入力 (.venv、rdkit 2026.3.3、採点は casmi.metric の key):
  腕の再生: data/processed/p104/replay/{mb116_pepfree,e180_400}/variants.parquet と fsc_<arm>.pkl (scripts/p104_replay.py)
  本線の post: data/processed/p102/replay_s4i/replay/<panel>/p102_variants.parquet の none (engine 2 の構成が違う = 交絡として記録)
  engine 1 の list: δ′4 = lists_sub103 (μ 0.15 の後、知名度の前は scs − 0.15·pop で戻す)、本線 = p100/lists/base (v2-pool の pop)
  engine 2 の list: T0 の kroot/kaggle/working/eng_lists.json
出力: experiments/evidence/p104-s0-t2/t2.json (分子ごとの表はコンペデータ由来なので data/processed/p104/t2/ に置き commit しない)
usage: CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p104_t2.py [--k <arm>]
"""
import argparse, json, os, pickle, sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import p085_score as S85  # noqa: E402
import p104_t1_mu as M  # noqa: E402

MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
RP = os.path.join(MAIN, 'processed/p104/replay')
PANELS = {'mb116': 'mb116_pepfree', 'e180_400': 'e180_400'}
W = {'mb116': 0.515, 'e180_400': 0.385}
STAGES = ('v4', 'c19', 'xf', 'r2', 'post')
CHAIN = ('e1_pre', 'e1') + STAGES
GRID = {0.4: 'alpha0.4', 0.6: 'base', 0.8: 'alpha0.8', 1.0: 'alpha1.0'}
MU_P, TAU_P = 'mu0.175', 'tau142.3911_621.4675'
SINGLE = [MU_P, TAU_P, 'alpha0.4', 'alpha0.8', 'alpha1.0']


def prepop(L, tag):
    """engine 1 の list (cell 10 の後) を知名度の前の順に戻す (z_ = scs − 0.15·pop、生成の候補は pop 0)"""
    k2p, POP = M.pool(tag)
    out = {}
    for m, v in L.items():
        smis, keys, scs, forms = v['smis'], v['keys'], v.get('scs') or [], v.get('forms') or [''] * len(v['smis'])
        if len(smis) < 2 or len(scs) != len(smis):
            out[m] = list(smis); continue
        gen = np.array([str(f).endswith('|gen') for f in forms])
        pop = np.array([0.0 if g else float(POP[k2p[k]]) if k in k2p else 0.0 for k, g in zip(keys, gen)])
        z = np.array(scs, float) - M.MU0 * pop
        out[m] = [smis[i] for i in np.argsort(-z, kind='stable')]
    return out


def boot_ci(d, B=2000, seed=0):
    d = np.asarray(d, float)
    if len(d) == 0 or not d.any():
        return [0.0, 0.0]
    rng = np.random.default_rng(seed)
    bs = d[rng.integers(0, len(d), (B, len(d)))].mean(1)
    return [round(float(np.quantile(bs, 0.025)), 4), round(float(np.quantile(bs, 0.975)), 4)]


def main():
    from casmi.metric import rdkit_version_ok
    from rdkit import Chem
    assert rdkit_version_ok()
    ap = argparse.ArgumentParser()
    ap.add_argument('--k', default='', help='主の腕 K の名前 (a* ≠ 0.6 で別に再生したとき)。無ければ a* から決めて K = R か R+alpha')
    a = ap.parse_args()
    T = S85.truth_tables()
    I6 = pd.read_parquet(os.path.join(MAIN, 'processed/p103/s3/i6_per_molecule.parquet'))
    pep = {str(m): bool(p) for m, p, pn in zip(I6.molecule_id, I6.pep, I6.panel) if pn == 'mb116'}
    tab, V, FSC, arms_of, mids_of = {}, {}, {}, {}, {}
    for panel, d in PANELS.items():
        X = pd.read_parquet(os.path.join(RP, d, 'variants.parquet'))
        X['molecule_id'] = X.molecule_id.astype(str)
        V[panel] = X
        arms_of[panel] = list(dict.fromkeys(X.arm))
        mids = sorted(set(X[(X.arm == 'base') & (X.variant == 'post')].molecule_id))
        if panel == 'mb116':
            assert len(mids) == 32 and not any(pep[m] for m in mids), len(mids)
        else:
            assert len(mids) == 400, len(mids)
        mids_of[panel] = mids
        for arm, st, m, s in zip(X.arm, X.variant, X.molecule_id, X.smiles):
            if st in STAGES:
                tab[('d4p', arm, st, panel, m)] = S85.toks(s)
        for arm in arms_of[panel]:
            p = os.path.join(RP, d, f'fsc_{arm}.pkl')
            FSC[(panel, arm)] = pickle.load(open(p, 'rb')) if os.path.exists(p) else None
        Mn = pd.read_parquet(os.path.join(MAIN, 'processed/p102/replay_s4i/replay', panel, 'p102_variants.parquet'))
        Mn = Mn[(Mn.arm == 'none') & Mn.variant.isin(STAGES)]
        for st, m, s in zip(Mn.variant, Mn.molecule_id.astype(str), Mn.smiles):
            if m in mids:
                tab[('main', 'none', st, panel, m)] = S85.toks(s)
        for src, (tag, dd) in (('d4p', ('v1', 'processed/p103/s3/lists_sub103')), ('main', ('v2', 'processed/p100/lists/base'))):
            L = {str(k): v for k, v in json.load(open(os.path.join(MAIN, dd, f'{panel}.json'))).items()}
            arm = 'base' if src == 'd4p' else 'none'
            pre = prepop(L, tag)
            for m in mids:
                if m in L:
                    tab[(src, arm, 'e1', panel, m)] = list(L[m]['smis'])
                    tab[(src, arm, 'e1_pre', panel, m)] = pre[m]
        E = json.load(open(os.path.join(MAIN, 'processed/p104/t0', panel, 'kroot/kaggle/working/eng_lists.json')))
        for m in mids:
            e = E.get(m) or {}
            tab[('eng', 'eng', 'eng', panel, m)] = list(e.get('smiles') or [])
    Rk = S85.Ranker([(k[4], l) for k, l in tab.items()], T)
    R, OUTL = {}, {}
    for k, l in tab.items():
        r, out = Rk.rank(k[4], l, n=60 if k[2] in ('e1', 'e1_pre', 'eng') else 25)
        R[k] = r; OUTL[k] = (out, l)
    rr = S85.rr

    def rrp(src, arm, st, panel, m):
        return rr(R.get((src, arm, st, panel, m)))

    # 同点 (悲観): post で正解より下にいて、c19 の融合の点が正解と等しい候補の数だけ正解を下げる
    nost = {}

    def ns(s):
        if s not in nost:
            mo = Chem.MolFromSmiles(s)
            if mo is None:
                nost[s] = s
            else:
                Chem.RemoveStereochemistry(mo); nost[s] = Chem.MolToSmiles(mo)
        return nost[s]
    tie_stat = dict(n_eval=0, n_truth_fsc_found=0, n_with_ties=0)

    def pess_rank(panel, arm, m):
        k = ('d4p', arm, 'post', panel, m)
        r = R.get(k)
        if r is None:
            return None
        F = (FSC.get((panel, arm)) or {}).get(m)
        tie_stat['n_eval'] += 1
        if not F:
            return r
        out, l = OUTL[k]
        tk = T[m][0]
        # post の文字列 → key の位置 (Ranker と同じ重複除去)
        seen, pos_str = set(), []
        for s in l:
            kk = Rk.K.get(s, '~' + s) if s in Rk.K else '~' + s
            if kk is None or kk in seen:
                continue
            seen.add(kk); pos_str.append((kk, s))
            if len(pos_str) == 25:
                break
        Fn = {}
        for s, v in F.items():
            Fn.setdefault(s, v); Fn.setdefault(ns(s), v)

        def fv(s):
            return F[s] if s in F else Fn.get(ns(s))
        ts = [s for kk, s in pos_str if kk == tk]
        vt = fv(ts[0]) if ts else None
        if vt is None:
            return r
        tie_stat['n_truth_fsc_found'] += 1
        ties = sum(1 for kk, s in pos_str[r:] if fv(s) is not None and abs(fv(s) - vt) < 1e-12)
        tie_stat['n_with_ties'] += int(ties > 0)
        return r + ties

    res = dict(rule='p104-rule T2_rule + p104-rule-amend', panels={}, arms={})
    # 1) 腕ごとの採点 (post、paired 差)
    per = {}
    for panel in PANELS:
        mids = mids_of[panel]
        b = np.array([rrp('d4p', 'base', 'post', panel, m) for m in mids])
        mn = np.array([rrp('main', 'none', 'post', panel, m) for m in mids])
        res['panels'][panel] = dict(n_mol=len(mids), mrr25_base=round(float(b.mean()), 4), mrr25_main_none=round(float(mn.mean()), 4),
                                    recall_c_base=round(float(np.mean([R.get(('d4p', 'base', 'post', panel, m)) is not None for m in mids])), 4),
                                    stage_mrr_base={st: round(float(np.mean([rrp('d4p', 'base', st, panel, m) for m in mids])), 4) for st in CHAIN},
                                    stage_mrr_main={st: round(float(np.mean([rrp('main', 'none', st, panel, m) for m in mids])), 4) for st in CHAIN})
        for arm in arms_of[panel]:
            x = np.array([rrp('d4p', arm, 'post', panel, m) for m in mids])
            d = x - b
            touched = sum(tab[('d4p', arm, 'post', panel, m)] != tab[('d4p', 'base', 'post', panel, m)] for m in mids)
            per[(panel, arm)] = d
            res['arms'].setdefault(arm, {})[panel] = dict(
                mrr25=round(float(x.mean()), 4), delta=round(float(d.mean()), 5), ci95=boot_ci(d), n_touched=int(touched),
                n_up=int((d > 0).sum()), n_down=int((d < 0).sum()),
                top1_in=int(sum(R.get(('d4p', arm, 'post', panel, m)) == 1 and R.get(('d4p', 'base', 'post', panel, m)) != 1 for m in mids)),
                top1_out=int(sum(R.get(('d4p', arm, 'post', panel, m)) != 1 and R.get(('d4p', 'base', 'post', panel, m)) == 1 for m in mids)),
                stage_delta={st: round(float(np.mean([rrp('d4p', arm, st, panel, m) - rrp('d4p', 'base', st, panel, m) for m in mids])), 5)
                             for st in STAGES})
    for arm in res['arms']:
        o = res['arms'][arm]
        if 'mb116' in o and 'e180_400' in o:
            o['pc_prime'] = round(W['mb116'] * o['mb116']['delta'] + W['e180_400'] * o['e180_400']['delta'], 5)
            o['pc_mb_term'] = round(W['mb116'] * o['mb116']['delta'], 5)
            o['pc_e180_term'] = round(W['e180_400'] * o['e180_400']['delta'], 5)
    # 2) T2: 対象・格子の数え・a*・出口の段
    mb = mids_of['mb116']
    assert all(GRID[g] in arms_of['mb116'] for g in GRID), arms_of['mb116']
    tg_a = [m for m in mb if rrp('d4p', 'base', 'post', 'mb116', m) != rrp('main', 'none', 'post', 'mb116', m)]
    tg_b = [m for m in mb if R.get(('d4p', 'base', 'e1', 'mb116', m)) == 1 and R.get(('d4p', 'base', 'post', 'mb116', m)) != 1]
    targets = sorted(set(tg_a) | set(tg_b))
    PR = {(g, m): pess_rank('mb116', GRID[g], m) for g in GRID for m in mb}

    def count(tg):
        c = {}
        for g in GRID:
            up = sum(rr(PR[(g, m)]) > rr(PR[(0.6, m)]) for m in tg)
            dn = sum(rr(PR[(g, m)]) < rr(PR[(0.6, m)]) for m in tg)
            c[g] = (up, dn)
        return c

    def astar(c):
        best = max(u - d for u, d in c.values())
        if c[0.6][0] - c[0.6][1] == best:
            return 0.6
        cand = [g for g in GRID if c[g][0] - c[g][1] == best]
        return sorted(cand, key=lambda g: (abs(g - 0.6), g))[0]
    C = count(targets)
    a_star = astar(C)

    def exit_stage(m, kind):
        tr = {st: R.get(('d4p', 'base', st, 'mb116', m)) for st in CHAIN}
        mr = {st: R.get(('main', 'none', st, 'mb116', m)) for st in CHAIN}
        if kind == 'b':
            return next((st for st in CHAIN[1:] if tr[st] != 1), None), tr, mr   # (b) は engine 1 の list (知名度の後) で 1 位から
        sign = np.sign(rr(tr['post']) - rr(mr['post']))
        return next((st for st in CHAIN if np.sign(rr(tr[st]) - rr(mr[st])) == sign), None), tr, mr
    tg_rows = []
    for m in targets:
        kind = 'b' if m in tg_b else 'a'
        ex, tr, mr = exit_stage(m, kind)
        tg_rows.append(dict(kind=('a+b' if (m in tg_a and m in tg_b) else kind), side=('loss' if rr(tr['post']) < rr(mr['post']) or kind == 'b' else 'gain'),
                            exit=ex, d4p=tr, main=mr, eng=R.get(('eng', 'eng', 'eng', 'mb116', m)),
                            post_pess={str(g): PR[(g, m)] for g in GRID}))
    res['T2'] = dict(n_targets=len(targets), n_a=len(tg_a), n_b=len(tg_b), count={str(g): dict(up=u, down=d, net=u - d) for g, (u, d) in C.items()},
                     a_star=a_star, gate0_alpha_none_positive=all(u - d <= 0 for g, (u, d) in C.items() if g != 0.6),
                     exit_counts=pd.Series([r['exit'] for r in tg_rows]).value_counts().to_dict(), ties=tie_stat,
                     targets_anon=[{k: v for k, v in r.items()} for r in tg_rows])
    # 3) LOO (MB の項)
    loo, astars = [], []
    for i in mb:
        ai = astar(count([m for m in targets if m != i]))
        astars.append(ai)
        loo.append(rrp('d4p', GRID[ai], 'post', 'mb116', i) - rrp('d4p', 'base', 'post', 'mb116', i))
    res['T2']['loo'] = dict(mean_delta=round(float(np.mean(loo)), 5), mb_term=round(W['mb116'] * float(np.mean(loo)), 5),
                            a_star_minus_i=pd.Series(astars).value_counts().to_dict())
    # 4) 届く分子の内訳 (損の側)
    reach = {}
    for panel in PANELS:
        mids = mids_of[panel]
        loss = [m for m in mids if rrp('d4p', 'base', 'post', panel, m) < rrp('main', 'none', 'post', panel, m)]
        if panel == 'mb116':
            loss = sorted(set(loss) | set(tg_b))
        rows = []
        for m in loss:
            got = [arm for arm in SINGLE if arm in arms_of[panel] and rrp('d4p', arm, 'post', panel, m) > rrp('d4p', 'base', 'post', panel, m)]
            tr = {st: R.get(('d4p', 'base', st, panel, m)) for st in CHAIN}
            mr = {st: R.get(('main', 'none', st, panel, m)) for st in CHAIN}
            b1 = tr['e1'] == 1 and tr['post'] != 1
            ex = next((st for st in (CHAIN[1:] if b1 else CHAIN) if (tr[st] != 1 if b1 else rr(tr[st]) < rr(mr[st]))), None)
            if ex == 'e1_pre':
                cause = 'engine 1 の中の入れ替わり'
            elif ex == 'e1':
                cause = 'engine 1 の知名度の並べ替え'
            elif ex == 'v4':
                cause = '枠の差し込み位置'
            elif ex == 'c19':
                cause = 'c19 の λ (GL/ICE の並べ替え)' if R.get(('eng', 'eng', 'eng', panel, m)) == 1 else 'engine 2 の弱さ'
            else:
                cause = 'その他 (XF・rank2)'
            rows.append(dict(reached=bool(got), by=got, exit=ex, cause=cause,
                             rr_gap=round(rr(mr['post']) - rr(tr['post']), 4)))
        df = pd.DataFrame(rows) if rows else pd.DataFrame(columns=['reached', 'by', 'exit', 'cause', 'rr_gap'])
        reach[panel] = dict(n_loss=len(loss), n_reached=int(df.reached.sum()) if len(df) else 0,
                            rr_gap_sum=round(float(df.rr_gap.sum()), 4) if len(df) else 0.0,
                            rr_gap_reached=round(float(df[df.reached].rr_gap.sum()), 4) if len(df) else 0.0,
                            by_arm={arm: int(sum(arm in b for b in df.by)) for arm in SINGLE} if len(df) else {},
                            cause_unreached=df[~df.reached].cause.value_counts().to_dict() if len(df) else {},
                            rr_gap_by_cause_unreached={k: round(float(v), 4) for k, v in df[~df.reached].groupby('cause').rr_gap.sum().items()} if len(df) else {})
    res['reach'] = reach
    # 5) K の腕と期待 Δ (LB と同じ対 = 腕 − base、同じ engine 2・seed)
    R_arm = f'{MU_P}+{TAU_P}'
    K = a.k or (R_arm if a_star == 0.6 else f'{R_arm}+alpha{a_star}')
    res['K'] = K
    if K in res['arms'] and 'pc_prime' in res['arms'][K]:
        o = res['arms'][K]
        dm, de = per[('mb116', K)], per[('e180_400', K)]
        # K の MB の項の LOO: a* を i を除いて決めた腕の i の差 (K に a* の ALPHA が入るときだけ)。a* = 0.6 なら K = R は正解を見ないので in-sample = LOO
        if a_star == 0.6:
            mb_loo = o['pc_mb_term']
        else:
            alt = {0.6: R_arm}
            alt.update({g: f'{R_arm}+alpha{g}' for g in GRID if g != 0.6})
            have = all(alt[g] in arms_of['mb116'] for g in set(astars))
            mb_loo = (round(W['mb116'] * float(np.mean([rrp('d4p', alt[ai], 'post', 'mb116', i) - rrp('d4p', 'base', 'post', 'mb116', i)
                                                        for i, ai in zip(mb, astars)])), 5) if have else None)
        wmix = np.array([W['mb116'], W['e180_400']]) / (W['mb116'] + W['e180_400'])
        var_mix = wmix[0] * dm.var() + wmix[1] * de.var() + wmix[0] * wmix[1] * (dm.mean() - de.mean()) ** 2
        sd = float(np.sqrt(var_mix))
        tau = 0.005
        center_main = None if mb_loo is None else round(mb_loo + o['pc_e180_term'], 5)
        res['expected'] = dict(K=K, pc_prime_insample=o['pc_prime'], mb_term_insample=o['pc_mb_term'], mb_term_loo=mb_loo, e180_term=o['pc_e180_term'],
                               center_main=center_main, sd_per_mol_mix=round(sd, 4),
                               se_lb={'n100': round(sd / 10, 4), 'n400': round(sd / 20, 4)},
                               band_n400=None if center_main is None else [round(center_main - 1.96 * np.hypot(sd / 20, tau), 4),
                                                                          round(center_main + 1.96 * np.hypot(sd / 20, tau), 4)],
                               main_read_stage0=dict(mb_loo_ge_0p002=None if mb_loo is None else bool(mb_loo >= 0.002),
                                                     e180_ge_m0p001=bool(o['pc_e180_term'] >= -0.001)),
                               d_f={str(f): round(f * float(dm.mean()) + (1 - f) * float(de.mean()), 5) for f in (0.3, 0.5, 0.7)})
    od = os.path.join(ROOT, 'experiments/evidence/p104-s0-t2')
    os.makedirs(od, exist_ok=True)
    # 分子 id は evidence に出さない (targets_anon は分子 id なし)
    json.dump(res, open(os.path.join(od, 't2.json'), 'w'), ensure_ascii=False, indent=1, default=lambda x: x if not isinstance(x, np.generic) else x.item())
    print(json.dumps({k: res[k] for k in ('T2', 'K') if k in res}, ensure_ascii=False, default=str)[:3000])
    print(json.dumps(res.get('expected'), ensure_ascii=False))
    print(json.dumps(res['reach'], ensure_ascii=False))


if __name__ == '__main__':
    main()
