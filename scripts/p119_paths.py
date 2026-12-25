"""PROP-119 §7 の考察用の経路の分解 (.venv、CPU、記述だけ。行は変えない)。p119_alpha の rows (final) を腕 × 分子でつなぎ、
腕 − base の post の RR の差を次に分ける:
  (1) 層 × 腕 × 「正解の順位が最初に替わった段」(v4 = c15 の後 / c19 / XF / post = r2)
  (2) C2b の α_d・α_f: 25 本の出入り (new_in / out / up / down) × 最初の段 × 正解の PC の中の順位の替わり (pc_up / pc_down / pc_new ...)
      昇格の差し替え (v4 で 1 位を得る・失う)、base の 25 本に居た分子の固定集合の in-25 の MRR、新しく入る正解の RR
  (3) v4 で PC の中の順位が下がった / 上がった正解の知名度の分位 (H′ は知名度を使わない、§1.2 (3))
  (4) c15 の後の list が 25 本未満の分子の層と差
  (5) MB32 の 2 分子の GLACIER の batch の揺れへの感度 (p119_alpha の 'arm@seed' = 点に雑音、tag jit_*)
出力: experiments/evidence/p119-s1/paths.json (集計だけ)、data/processed/p119/paths_rows.parquet (分子ごと、git 外)
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p119_paths.py
"""
import json, os, pickle, sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import p114_spec as SP  # noqa: E402
import p114_map as MP  # noqa: E402
import p119_lists as PL  # noqa: E402

OUT = os.path.join(SP.PR, 'p119')
EV = os.path.join(ROOT, 'experiments/evidence/p119-s1')
STAGES = ('v4', 'c19', 'xf', 'post')
ARMS = ('alpha_d', 'alpha_f', 'alpha_e1', 'alpha_e2', 'alpha_keep')
COLS = ['r_v4', 'r_c19', 'r_xf', 'r_post', 'r_in_e1', 'r_in_e2', 'r_in_pc', 'n_v4', 'n_post', 'pc_top_changed', 'n_pc']


def rr(r):
    r = np.asarray(r, float)
    return np.where(r > 0, 1.0 / np.maximum(r, 1), 0.0)


def load_rows(tag='final'):
    M = MP.load_mol()
    fr = []
    for s in SP.SPECS:
        R = pd.read_parquet(os.path.join(OUT, 'replay', s, tag, 'rows.parquet')); R['lane'] = s
        L = pd.read_parquet(os.path.join(OUT, 'replay', s, tag, 'lists.parquet'))
        R = R.merge(L, on=['molecule_id', 'arm'], how='left')
        assert R.post_str.notna().all(), s
        R['n_post'] = R.post_str.str.split(';').map(len)
        fr.append(R.drop(columns=['post_str']))
    R = pd.concat(fr, ignore_index=True).merge(M.drop(columns=['smiles']), on=['lane', 'molecule_id'], how='left')
    assert R.layer.notna().all()
    return R


def wide(R):
    P = R.pivot_table(index=['lane', 'molecule_id', 'panel', 'layer', 'cl', 'tk'], columns='arm', values=COLS, aggfunc='first')
    P.columns = [f'{a}_{b}' for a, b in P.columns]
    P = P.reset_index()
    assert len(P) == 3034, len(P)
    return P


def first_stage(P, a):
    out = np.array(['none'] * len(P), dtype=object); done = np.zeros(len(P), bool)
    for st in STAGES:
        ch = (P[f'r_{st}_base'].values != P[f'r_{st}_{a}'].values) & ~done
        out[ch] = st; done |= ch
    return out


def cells(P):
    return {'C1': P.panel == 'mm2a', 'C2a': P.panel == 'mb32', 'C2b': P.panel.isin(['e180_400', 'rest1172']) & (P.layer == 'C2b'),
            'C3': P.panel.isin(['e180_400', 'rest1172']) & (P.layer == 'C3'), 'jnp_c1': P.panel == 'jnp_c1'}


def pc_class(df, a):
    pb, pa = df.r_in_pc_base.values, df[f'r_in_pc_{a}'].values
    return np.select([(pb > 0) & (pa > 0) & (pb == pa), (pb > 0) & (pa > 0) & (pa < pb), (pb > 0) & (pa > 0) & (pa > pb), (pb == 0) & (pa > 0), (pb > 0) & (pa == 0)],
                     ['pc_same', 'pc_up', 'pc_down', 'pc_new', 'pc_lost'], 'non_pc')


def by_stage(P):
    res = {}
    for cn, mk in cells(P).items():
        df = P[mk]; n = len(df); res[cn] = {'n': int(n)}
        for a in ARMS:
            d = rr(df[f'r_post_{a}']) - rr(df.r_post_base); f = first_stage(df, a)
            res[cn][a] = dict(total=round(float(d.sum() / n), 5),
                              **{st: dict(d=round(float(d[f == st].sum() / n), 5), n_move=int(((f == st) & (d != 0)).sum()),
                                          n_pos=int(((f == st) & (d > 0)).sum()), n_neg=int(((f == st) & (d < 0)).sum())) for st in STAGES})
    return res


def tele(df, a):
    """段ごとの増分 (telescoping): 段 st の寄与 = (腕 − base の RR の差 @st) − (同 @前の段)。和 = post の差 (考察レビュー CB1)"""
    out, prev = {}, np.zeros(len(df))
    for st in STAGES:
        cur = rr(df[f'r_{st}_{a}']) - rr(df[f'r_{st}_base'])
        out[st] = cur - prev; prev = cur
    return out


def by_stage_tele(P):
    res = {}
    for cn, mk in cells(P).items():
        df = P[mk]; n = len(df); res[cn] = {'n': int(n)}
        for a in ARMS + ('alpha_U',):
            t = tele(df, a)
            res[cn][a] = dict(total=round(float(sum(v.sum() for v in t.values()) / n), 5), **{st: round(float(t[st].sum() / n), 5) for st in STAGES})
            if cn == 'C2b' and a in ('alpha_d', 'alpha_f'):
                pc = pc_class(df, a)
                res[cn][a + '_by_pc'] = {k: dict(n=int((pc == k).sum()), **{st: round(float(t[st][pc == k].sum() / n), 5) for st in STAGES})
                                         for k in ('pc_up', 'pc_new', 'pc_down', 'pc_same', 'pc_lost')}
    return res


def top1_by_stage(P):
    return {cn: {arm: {st: int((P.loc[mk, f'r_{st}_{arm}'] == 1).sum()) for st in STAGES} for arm in ('base', 'alpha_d', 'alpha_f', 'alpha_e1')}
            for cn, mk in cells(P).items()}


def c19_drops(P):
    """base で c15 の段 (v4) の 1 位の正解を c19 が落とした分子と、その分子での腕の post (CR1: INA の型が他にあるか)"""
    res = {}
    for cn, mk in cells(P).items():
        df = P[mk]
        dr = (df.r_v4_base == 1) & (df.r_c19_base != 1)
        r = dict(n_v4_1_base=int((df.r_v4_base == 1).sum()), n_dropped_by_c19=int(dr.sum()))
        for a in ('alpha_d', 'alpha_f'):
            d = rr(df.loc[dr, f'r_post_{a}']) - rr(df.loc[dr, 'r_post_base'])
            r[a] = dict(better=int((d > 0).sum()), worse=int((d < 0).sum()), d=round(float(d.sum() / len(df)), 5))
        res[cn] = r
    return res


def alpha_u_changes(P):
    return {st: int((P[f'r_{st}_alpha_U'] != P[f'r_{st}_base']).sum()) for st in STAGES}


def c2b_detail(P):
    df = P[cells(P)['C2b']].copy(); n = len(df); res = {}
    for a in ('alpha_d', 'alpha_f'):
        b, x = df.r_post_base.values, df[f'r_post_{a}'].values
        d = rr(x) - rr(b)
        cat = np.select([(b == 0) & (x > 0), (b > 0) & (x == 0), (b > 0) & (x > 0) & (x < b), (b > 0) & (x > 0) & (x > b)], ['new_in', 'out', 'up', 'down'], 'same')
        f = first_stage(df, a); pc = pc_class(df, a)
        T = pd.DataFrame(dict(cat=cat, f=f, pc=pc, d=d))
        T = T[T.d != 0]
        r = {}
        r['by_cat'] = {k: dict(n=int(len(g)), d=round(float(g.d.sum() / n), 5)) for k, g in T.groupby('cat')}
        r['by_cat_stage'] = {f'{k[0]}|{k[1]}': dict(n=int(len(g)), d=round(float(g.d.sum() / n), 5)) for k, g in T.groupby(['cat', 'f'])}
        r['by_stage_pc'] = {f'{k[0]}|{k[1]}': dict(n=int(len(g)), d=round(float(g.d.sum() / n), 5), n_pos=int((g.d > 0).sum()), n_neg=int((g.d < 0).sum()))
                            for k, g in T.groupby(['f', 'pc'])}
        inb = b > 0; ina = x > 0
        r['fixed_in25'] = dict(n=int(inb.sum()), mrr_base=round(float(rr(b[inb]).mean()), 4), mrr_arm=round(float(rr(x[inb]).mean()), 4),
                               d_mrr_contrib=round(float(d[inb].sum() / n), 5))
        r['new_in'] = dict(n=int((ina & ~inb).sum()), mean_rr=round(float(rr(x[ina & ~inb]).mean()), 3), d=round(float(d[ina & ~inb].sum() / n), 5),
                           r_post=sorted(int(v) for v in x[ina & ~inb]))
        v1b, v1a = df.r_v4_base.values == 1, df[f'r_v4_{a}'].values == 1
        g, l = v1a & ~v1b, ~v1a & v1b
        r['promo_swap'] = dict(
            gain_v4_1=dict(n=int(g.sum()), d=round(float(d[g].sum() / n), 5), post_arm=pd.Series(x[g]).value_counts().sort_index().to_dict(),
                           post_base=pd.Series(b[g]).value_counts().sort_index().to_dict()),
            lose_v4_1=dict(n=int(l.sum()), d=round(float(d[l].sum() / n), 5), post_arm=pd.Series(x[l]).value_counts().sort_index().to_dict(),
                           post_base=pd.Series(b[l]).value_counts().sort_index().to_dict()),
            v4_1_to_post_1={arm: dict(v4_1=int((df[f'r_v4_{arm}'] == 1).sum()), post_1_of_them=int(((df[f'r_v4_{arm}'] == 1) & (df[f'r_post_{arm}'] == 1)).sum()),
                                      post_1_all=int((df[f'r_post_{arm}'] == 1).sum())) for arm in ('base', a)},
            top1_truth=dict(gain=int(((x == 1) & (b != 1)).sum()), lose=int(((x != 1) & (b == 1)).sum())))
        c19 = (f == 'c19')
        tb = pd.crosstab(np.minimum(df.r_c19_base.values[c19], 6), np.minimum(df[f'r_c19_{a}'].values[c19], 6))
        r['c19_transitions_cap6'] = {int(i): {int(j): int(tb.loc[i, j]) for j in tb.columns if tb.loc[i, j]} for i in tb.index}
        res[a] = r
    return res


def popularity(P):
    """v4 で最初に替わった C2b の分子の、正解の知名度の分位 (その分子の深い PC の候補の中、0 = 最下位) を pc_down と pc_up で"""
    df = P[cells(P)['C2b']].copy()
    df['f'] = first_stage(df, 'alpha_d'); df['pc'] = pc_class(df, 'alpha_d')
    out = []
    for s in sorted(df.lane.unique()):
        D = PL.load_lane(s)
        for _, r in df[(df.lane == s) & (df.f == 'v4') & df.pc.isin(['pc_up', 'pc_down'])].iterrows():
            dd = (D['deep'].get(r.molecule_id) or {}).get('deep') or {}
            if r.tk not in dd:
                continue
            pops = np.array([v[2] for v in dd.values()], float)
            out.append(dict(pc=r.pc, pct=float((pops < dd[r.tk][2]).mean()), zero=bool(dd[r.tk][2] <= 0)))
    T = pd.DataFrame(out)
    assert len(T) > 0, '知名度を引けた分子が 0 (配線)'
    return {k: dict(n=int(len(g)), median_pct=round(float(g.pct.median()), 3), mean_pct=round(float(g.pct.mean()), 3), frac_pct_ge_0_5=round(float((g.pct >= 0.5).mean()), 3),
                    frac_pop_zero=round(float(g.zero.mean()), 3)) for k, g in T.groupby('pc')}


def absorb(P):
    """v4 (c15 の後) で正解が上がった分子のうち、post で base より良いまま残る数 (c19 以降が同じ手がかりで既に直していた分 = 吸収)"""
    res = {}
    for a in ('alpha_d', 'alpha_e1'):
        res[a] = {}
        for cn, mk in cells(P).items():
            df = P[mk]
            up = (df[f'r_v4_{a}'] > 0) & ((df.r_v4_base == 0) | (df[f'r_v4_{a}'] < df.r_v4_base))
            keep = up & (df[f'r_post_{a}'] > 0) & ((df.r_post_base == 0) | (df[f'r_post_{a}'] < df.r_post_base))
            already1 = up & (df.r_post_base == 1)
            res[a][cn] = dict(n_v4_up=int(up.sum()), n_post_still_better=int(keep.sum()), n_base_post_already_1=int(already1.sum()))
    return res


def short_lists(P):
    res = {}
    for a in ('alpha_d', 'alpha_f'):
        sh = P[f'n_v4_{a}'] < 25
        d = rr(P[f'r_post_{a}']) - rr(P.r_post_base)
        res[a] = {cn: dict(n_short=int((sh & mk).sum()), n_short_base=int(((P.n_v4_base < 25) & mk).sum()), n_short_moved=int((sh & mk & (d != 0)).sum()),
                           d_short=round(float(d[sh & mk].sum() / max(int(mk.sum()), 1)), 5), n_post_lt25=int(((P[f'n_post_{a}'] < 25) & mk).sum()))
                  for cn, mk in cells(P).items()}
    return res


def jitter():
    res = {}
    for t in ('jit_f02', 'jit_f05', 'jit_all0025'):
        f = os.path.join(OUT, 'replay', 'mb32', t, 'rows.parquet')
        if not os.path.exists(f):
            continue
        R = pd.read_parquet(f)
        B = R[R.arm == 'base'].set_index('molecule_id')
        R['grp'] = R.arm.str.split('@').str[0]
        r = {}
        for g, G in R[R.arm != 'base'].groupby('grp'):
            v, ina, mpg = [], [], []
            for a, A in G.groupby('arm'):
                A = A.set_index('molecule_id').reindex(B.index)
                v.append(float((rr(A.r_post) - rr(B.r_post)).mean()))
                ina.append(int(A.loc['mb_INABAPMPVSMLAQ', 'r_post'])); mpg.append(int(A.loc['mb_MPGIDXBHXRMMSY', 'r_post']))
            v = np.array(v)
            r[g] = dict(n_seed=len(v), G_C2a_mean=round(float(v.mean()), 4), G_C2a_sd=round(float(v.std()), 4), G_C2a_min=round(float(v.min()), 4),
                        G_C2a_max=round(float(v.max()), 4), INA_r_post=pd.Series(ina).value_counts().sort_index().to_dict(),
                        MPG_r_post=pd.Series(mpg).value_counts().sort_index().to_dict())
        res[t] = dict(model={'jit_f02': '確率 0.02 で U(-0.1, 0.1)', 'jit_f05': '確率 0.05 で U(-0.1, 0.1)', 'jit_all0025': '全部の点を U(-0.0025, 0.0025)'}[t],
                      base=dict(INA=int(B.loc['mb_INABAPMPVSMLAQ', 'r_post']), MPG=int(B.loc['mb_MPGIDXBHXRMMSY', 'r_post'])), arms=r)
    return res


def null_e180(P):
    """CR2: e180_400 の C2b で α_id に雑音 (確率 2% で ±0.1、tag jit_f02) を足した帰無。c19 の段の積み上げ・1 位の数・c19 で 1→下 / 下→1 の数を α_d と比べる"""
    f = os.path.join(OUT, 'replay', 'e180_400', 'jit_f02', 'rows.parquet')
    if not os.path.exists(f):
        return None
    M = MP.load_mol()
    ly = M[M.lane == 'e180_400'].set_index('molecule_id').layer
    R = pd.read_parquet(f)
    B = R[R.arm == 'base'].set_index('molecule_id')
    c2b = [m for m in B.index if ly.get(m) == 'C2b']
    assert len(c2b) > 0
    n = len(c2b)

    def summ(A):
        A = A.reindex(c2b); Bb = B.reindex(c2b)
        out, prev = {}, np.zeros(n)
        for st in ('v4', 'c19', 'xf', 'post'):
            col = 'r_post' if st == 'post' else f'r_{st}'
            cur = rr(A[col]) - rr(Bb[col]); out[st] = round(float((cur - prev).sum() / n), 5); prev = cur
        ch = (A.r_c19 != Bb.r_c19) & (A.r_v4 == Bb.r_v4)
        return dict(tele=out, total=round(float(prev.sum() / n), 5), top1_c19=int((A.r_c19 == 1).sum()), top1_post=int((A.r_post == 1).sum()),
                    c19_1_to_down=int((ch & (Bb.r_c19 == 1)).sum()), c19_down_to_1=int((ch & (A.r_c19 == 1)).sum()), n_c19_move=int(ch.sum()))
    arms = {a: summ(G.set_index('molecule_id')) for a, G in R[R.arm != 'base'].groupby('arm')}
    D = P[(P.lane == 'e180_400') & (P.layer == 'C2b')].set_index('molecule_id')
    fin = {}
    for a in ('alpha_d', 'alpha_f'):
        A = pd.DataFrame({'r_v4': D[f'r_v4_{a}'], 'r_c19': D[f'r_c19_{a}'], 'r_xf': D[f'r_xf_{a}'], 'r_post': D[f'r_post_{a}']})
        fin[a] = summ(A)
    tot = np.array([v['total'] for v in arms.values()]); c19 = np.array([v['tele']['c19'] for v in arms.values()])
    return dict(n_c2b=n, base=dict(top1_c19=int((B.reindex(c2b).r_c19 == 1).sum()), top1_post=int((B.reindex(c2b).r_post == 1).sum())),
                null_alpha_id=arms, null_summary=dict(n_seed=len(tot), total_mean=round(float(tot.mean()), 5), total_sd=round(float(tot.std()), 5),
                                                     c19_mean=round(float(c19.mean()), 5), c19_sd=round(float(c19.std()), 5)), final=fin)


def mb32_two(R):
    x = R[R.molecule_id.isin(['mb_INABAPMPVSMLAQ', 'mb_MPGIDXBHXRMMSY'])]
    return {m: {a: {c: int(g[c].iloc[0]) for c in ('r_in_e1', 'r_in_e2', 'r_in_pc', 'n_pc', 'n_e1', 'n_e2', 'r_v4', 'r_c19', 'r_xf', 'r_post')}
                for a, g in G.groupby('arm')} for m, G in x.groupby('molecule_id')}


def main():
    R = load_rows()
    R.to_parquet(os.path.join(OUT, 'paths_rows.parquet'), index=False)
    P = wide(R)
    res = dict(note='記述だけ (行は変えない)。d = (腕 − base の post の RR の和) / 層の分子数 = その層の G への寄与。'
                    '段の寄与の正は by_stage_tele (段ごとの増分の積み上げ)。by_stage・c2b.by_* は「最初に替わった段」に post の差の全額を載せる数え (考察レビュー CB1 で補助に)',
               by_stage_tele=by_stage_tele(P), top1_by_stage=top1_by_stage(P), c19_drops=c19_drops(P), alpha_u_changes=alpha_u_changes(P),
               by_stage=by_stage(P), c2b=c2b_detail(P), popularity_v4_c2b_alpha_d=popularity(P), short_lists=short_lists(P), absorb=absorb(P),
               mb32_two=mb32_two(R), jitter_mb32=jitter(), null_e180_c2b=null_e180(P))
    json.dump(res, open(os.path.join(EV, 'paths.json'), 'w'), indent=1, ensure_ascii=False, default=str)
    print('tele', json.dumps(res['by_stage_tele'], ensure_ascii=False))
    print('top1', json.dumps(res['top1_by_stage']))
    print('c19_drops', json.dumps(res['c19_drops']))
    print('alpha_U', res['alpha_u_changes'])
    print('null_e180', json.dumps(res['null_e180_c2b'], ensure_ascii=False))
    for cn, v in res['by_stage'].items():
        print(cn, v['n'], {a: (v[a]['total'], {st: v[a][st]['d'] for st in STAGES}) for a in ('alpha_d', 'alpha_f', 'alpha_e1')})
    print('popularity', res['popularity_v4_c2b_alpha_d'])
    print('short', json.dumps(res['short_lists']['alpha_d']))
    print('absorb', json.dumps(res['absorb']))


if __name__ == '__main__':
    main()
