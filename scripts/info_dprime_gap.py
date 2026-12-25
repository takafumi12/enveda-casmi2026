"""info-dprime-gap: δ′4 (casmi26-p103s-src v2、LB 0.403) と本線 p097 (casmi26-p097-src v2、LB 0.463) の差を分子ごとに分解する (記述、線にしない)。

3 者 = P (本線 p097)・D4 (δ4、PROP-102 の提出版の再生 s4i_revF_q)・D′ (δ′4、PROP-103 の提出版の全段の再生)。
段 = e1 (engine 1 の list、上位 60) → v4 (枠の merge の後) → c19 (融合) → xf → r2 → post。採点は casmi.metric の key (p085_score.Ranker)。
入力 (保存物だけ、engine は回さない):
  P : data/processed/p105/replay_p/<panel>_r1 (腕 base、identity 済み = PROP-105 線 P) / e1・ENG・PC = p097/inputs/<panel>.pkl
  D4: data/processed/p102/replay_s4i/replay/<panel>/p102_variants.parquet (腕 s4i_revF_q) / e1 = p102/lists/s4i_revF / ENG = P と同じ (p084 pcl)
  D′: data/processed/p105/replay_d/<lane>_r1 (腕 base、提出 NB の submission.csv と identity 済み) / e1 = p105/mech_e1.json / ENG・PC = 各 lane の kroot
対ごとに post の RR が動いた分子を「最初に正解の順位が違った段」と型に振り分け、段ごとの RR の差の寄与 (恒等式: 和 = post の差) も出す。
出力: experiments/evidence/info-dprime-gap/gap.json (集計だけ) / 分子ごとの表は data/processed/info_dprime_gap/per_molecule.parquet (git 外)
usage: CASMI_MAX_WORKERS=8 CUDA_VISIBLE_DEVICES= scripts/run_limited.sh --cores 8 .venv/bin/python scripts/info_dprime_gap.py
"""
import json, os, pickle, sys
from collections import defaultdict

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import p085_score as S85  # noqa: E402

MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
PR = os.path.join(MAIN, 'processed')
STAGES = ('e1', 'v4', 'c19', 'xf', 'r2', 'post')
DOWN = ('v4', 'c19', 'xf', 'r2', 'post')
OUT_EV = os.path.join(ROOT, 'experiments/evidence/info-dprime-gap')
OUT_PM = os.path.join(PR, 'info_dprime_gap')
# Pc の重み (final-selection-policy / PROP-104・105 と同じ: class 1 0.10・MB 型 0.515・E180 型 0.385)
W = dict(c1=0.10, mb=0.515, e180=0.385)


def toks(s):
    return S85.toks(s)


def load_variants(path, arm):
    V = pd.read_parquet(path)
    V = V[V.arm == arm]
    assert len(V) > 0, (path, arm)
    o = {}
    for st in DOWN:
        x = V[V.variant == st]
        assert len(x) > 0, (path, arm, st)
        o[st] = {str(m): toks(s) for m, s in zip(x.molecule_id, x.smiles)}
    return o


def load_P(panel):
    pdir = {'e180_400': 'e180_400_r1', 'mb116': 'mb116_r1', 'rest1172': 'rest1172_r1'}[panel]
    st = load_variants(os.path.join(PR, 'p105/replay_p', pdir, 'variants.parquet'), 'base')
    ip = {'rest1172': 'e180_rest1172'}.get(panel, panel)
    I = pickle.load(open(os.path.join(PR, 'p097/inputs', f'{ip}.pkl'), 'rb'))
    st['e1'] = {str(m): list(v[0]) for m, v in I['BASE'].items()}
    eng = {str(m): list(v['smiles']) for m, v in I['ENG'].items()}
    pc = {str(m): list(v.get('pc') or []) for m, v in I['PC'].items()}
    assert st['e1'] and eng and pc, panel
    return st, eng, pc


def load_D4(panel):
    st = load_variants(os.path.join(PR, 'p102/replay_s4i/replay', panel, 'p102_variants.parquet'), 's4i_revF_q')
    L = json.load(open(os.path.join(PR, 'p102/lists/s4i_revF', f'{panel}.json')))
    st['e1'] = {str(m): list(v['smis']) for m, v in L.items()}
    return st


def load_Dp(panel):
    E1 = json.load(open(os.path.join(PR, 'p105/mech_e1.json')))
    if panel == 'rest1172':
        lanes = [(f's1_rest_{i}_r1', f'rest_{i}', os.path.join(PR, f'p105/s1/nb/rest_{i}/kroot/kaggle/working')) for i in range(3)]
    else:
        ln = {'e180_400': 'e180_400', 'mb116': 'mb32', 'jnp_c1': 'jnp_c1'}[panel]
        rd = {'e180_400': 'e180_400_r1', 'mb116': 'mb32_r1', 'jnp_c1': 's1_jnp_c1_r1'}[panel]
        kw = {'e180_400': os.path.join(PR, 'p104/t0/e180_400/kroot/kaggle/working'),
              'mb116': os.path.join(PR, 'p104/t0/mb116/kroot/kaggle/working'),
              'jnp_c1': os.path.join(PR, 'p105/s1/nb/jnp_c1/kroot/kaggle/working')}[panel]
        lanes = [(rd, ln, kw)]
    st, eng, pc = defaultdict(dict), {}, {}
    for rd, ln, kw in lanes:
        s = load_variants(os.path.join(PR, 'p105/replay_d', rd, 'variants.parquet'), 'base')
        for k, v in s.items():
            st[k].update(v)
        st['e1'].update({str(m): list(v[0]) for m, v in E1[ln].items()})
        E = json.load(open(os.path.join(kw, 'eng_lists.json')))
        P = json.load(open(os.path.join(kw, 'pc_lists.json')))
        eng.update({str(m): list(v['smiles']) for m, v in E.items()})
        pc.update({str(m): list(v.get('pc') or []) for m, v in P.items()})
    assert st['e1'] and eng and pc, panel
    return dict(st), eng, pc


def first_smiles(Rk, l):
    for s in l:
        k = Rk.K.get(s, '~' + s) if s in Rk.K else '~' + s
        if k is not None:
            return s
    return None


def build(panel, arms, T):
    """arms: {name: (stages, eng, pc)} → 分子ごとの順位の表"""
    mids = None
    for a, (st, _, _) in arms.items():
        ms = set(st['post'])
        mids = ms if mids is None else mids & ms
    mids = sorted(m for m in mids if m in T)
    assert mids, panel
    lists = []
    for a, (st, eng, pc) in arms.items():
        for s in STAGES:
            lists += [(m, st[s].get(m, [])) for m in mids]
        if eng is not None:
            lists += [(m, eng.get(m, [])) for m in mids]
        if pc is not None:
            lists += [(m, pc.get(m, [])) for m in mids]
    Rk = S85.Ranker(lists, T)
    rows = []
    for m in mids:
        tc = Rk.C[T[m][1]]
        r = dict(panel=panel, molecule_id=m)
        for a, (st, eng, pc) in arms.items():
            for s in STAGES:
                l = st[s].get(m, [])
                r[f'{a}_{s}'] = Rk.rank(m, l, n=60 if s == 'e1' else 25)[0]
            r[f'{a}_eng'] = Rk.rank(m, eng.get(m, []), n=60)[0] if eng is not None else -1
            r[f'{a}_pc'] = Rk.rank(m, pc.get(m, []), n=60)[0] if pc is not None else -1
            # 1 位の競合が正解と同じ組成 (同じ質量の異性体) か: post と e1 の 1 位
            for s in ('e1', 'post'):
                f = first_smiles(Rk, st[s].get(m, []))
                r[f'{a}_{s}_top1_iso'] = bool(f is not None and r[f'{a}_{s}'] != 1 and Rk.C.get(f) == tc and tc is not None)
            # post の 1 位の出どころ (e1 の list / 枠 PC / engine 2 / ほか、key で)
            f = first_smiles(Rk, st['post'].get(m, []))
            src = 'none'
            if f is not None:
                fk = Rk.rank(m, [f], n=1)[1]
                fk = fk[0] if fk else None
                def has(l):
                    return fk is not None and fk in Rk.rank(m, l, n=60)[1]
                src = 'e1' if has(st['e1'].get(m, [])) else 'pc' if (pc is not None and has(pc.get(m, []))) else \
                      'eng' if (eng is not None and has(eng.get(m, []))) else 'other'
            r[f'{a}_post_top1_src'] = src
            r[f'{a}_e1_keys'] = list(Rk.rank(m, st['e1'].get(m, []), n=60)[1])
        rows.append(r)
    return pd.DataFrame(rows)


def rrv(x):
    return 0.0 if x is None or (isinstance(x, float) and np.isnan(x)) or x == -1 else 1.0 / x


def classify(r, A, B):
    """A → B の post の RR の差を、最初に正解の順位が違った段と型に振る"""
    def rk(a, s):
        v = r[f'{a}_{s}']
        return None if v is None or (isinstance(v, float) and np.isnan(v)) else int(v)
    first = next((s for s in STAGES if rk(A, s) != rk(B, s)), 'none')
    if first == 'e1':
        ea, eb = rk(A, 'e1'), rk(B, 'e1')
        if ea is None or eb is None:
            typ = 'e1_cover'           # 片方の engine 1 の上位 60 に正解が居ない
        else:
            worse = A if ea > eb else B
            typ = 'e1_swap_iso' if r[f'{worse}_e1_top1_iso'] else 'e1_swap_other'
            # 負けた側の e1 の 1 位 (異性体) が、勝った側の e1 の list にも居るか (居る = 両 pool に共通で engine 1 の点の順の差)
            other = B if worse == A else A
            kw = list(r[f'{worse}_e1_keys']); ko = list(r[f'{other}_e1_keys'])
            if typ == 'e1_swap_iso' and kw:
                typ += '_shared' if kw[0] in ko else '_poolonly'
    elif first == 'v4':
        pa, pb = r[f'{A}_pc'], r[f'{B}_pc']
        if pa == -1 or pb == -1:
            typ = 'merge_pc_unknown'
        else:
            typ = 'merge_pc_content' if (pa if pa == pa else None) != (pb if pb == pb else None) else 'merge_position'
    elif first == 'c19':
        typ = 'fusion_eng_diff' if r[f'{A}_eng'] != r[f'{B}_eng'] and not (pd.isna(r[f'{A}_eng']) and pd.isna(r[f'{B}_eng'])) else 'fusion_same_eng'
    elif first in ('xf', 'r2'):
        typ = 'rerank_' + first
    else:
        typ = 'post_only'
    return first, typ


def pair_table(D, A, B, mids):
    X = D[D.molecule_id.isin(mids)].copy()
    out = dict(n_mol=len(X))
    for s in STAGES:
        out[f'rr_{A}_{s}'] = round(float(np.mean([rrv(v) for v in X[f'{A}_{s}']])), 4)
        out[f'rr_{B}_{s}'] = round(float(np.mean([rrv(v) for v in X[f'{B}_{s}']])), 4)
    d = np.array([rrv(b) - rrv(a) for a, b in zip(X[f'{A}_post'], X[f'{B}_post'])])
    out['d_post_mean'] = round(float(d.mean()), 4)
    rng = np.random.default_rng(0)
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
    out['d_post_ci95'] = [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]
    # 段ごとの寄与 (恒等式: Σ = post の差)。e1 の寄与 = e1 の RR の差、以降は段の差の増分
    prev = np.zeros(len(X)); contrib = {}
    for s in STAGES:
        ds = np.array([rrv(b) - rrv(a) for a, b in zip(X[f'{A}_{s}'], X[f'{B}_{s}'])])
        contrib[s] = round(float((ds - prev).sum()), 3); prev = ds
    out['stage_contrib_sum'] = contrib
    # 動いた分子の型 (量 × 1 分子あたり)
    typ = defaultdict(lambda: dict(n_gain=0, n_loss=0, rr_gain=0.0, rr_loss=0.0, n_top1_lost=0, n_top1_won=0, n_iso_loser=0))
    for (_, r), dd in zip(X.iterrows(), d):
        if abs(dd) < 1e-9:
            continue
        first, t = classify(r, A, B)
        g = typ[t]
        if dd > 0:
            g['n_gain'] += 1; g['rr_gain'] += dd
        else:
            g['n_loss'] += 1; g['rr_loss'] += dd
        a1, b1 = r[f'{A}_post'] == 1, r[f'{B}_post'] == 1
        g['n_top1_lost'] += int(a1 and not b1); g['n_top1_won'] += int(b1 and not a1)
        loser = B if dd < 0 else A
        # 差が主に生じた段 (段ごとの増分で、最終の差と同じ符号で最大の段)
        inc, prev = {}, 0.0
        for s in STAGES:
            ds = rrv(r[f'{B}_{s}']) - rrv(r[f'{A}_{s}']); inc[s] = ds - prev; prev = ds
        ms = max(inc, key=lambda s: inc[s] * np.sign(dd))
        g['main_stage_' + ms] = g.get('main_stage_' + ms, 0) + 1
        g['n_iso_loser'] += int(bool(r[f'{loser}_post_top1_iso']))
    out['types'] = {k: {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in v.items()} for k, v in sorted(typ.items())}
    out['n_moved'] = int((np.abs(d) > 1e-9).sum())
    # 損の側の post の 1 位の出どころ
    src = defaultdict(int)
    for (_, r), dd in zip(X.iterrows(), d):
        if dd < -1e-9:
            src[r[f'{B}_post_top1_src']] += 1
    out['loss_B_top1_src'] = dict(src)
    return out


def main():
    from casmi.metric import rdkit_version_ok
    assert rdkit_version_ok()
    import p105_score as SC
    T = SC.truth()
    pep = SC.pepfree()
    os.makedirs(OUT_EV, exist_ok=True); os.makedirs(OUT_PM, exist_ok=True)
    res, frames = {}, []
    # 同じ P の再生の照合: p105 replay_p (base) と p102 replay_s4i (none) の post が同じか (D4 の対の engine 2 の構成の確認)
    chk = {}
    for panel in ('e180_400', 'mb116'):
        a = load_variants(os.path.join(PR, 'p105/replay_p', f'{panel}_r1', 'variants.parquet'), 'base')['post']
        b = load_variants(os.path.join(PR, 'p102/replay_s4i/replay', panel, 'p102_variants.parquet'), 'none')['post']
        ms = sorted(set(a) & set(b))
        chk[panel] = dict(n=len(ms), post_list_identical=sum(a[m] == b[m] for m in ms))
    res['check_P_replay_p_vs_p102_none'] = chk
    print('check', chk, flush=True)
    for panel in ('e180_400', 'mb116', 'rest1172'):
        P = load_P(panel)
        arms = {'P': P}
        if panel in ('e180_400', 'mb116'):
            arms['D4'] = (load_D4(panel), P[1], None)   # D4 の engine 2 は P と同じ (p084 pcl)、PC (v2-pool の q) は保存なし
        arms['Dp'] = load_Dp(panel)
        if panel == 'mb116':   # D′ の再生は非ペプチド 32 だけ。P → D4 は 116 全部で別に作る
            DD = build(panel, {'P': P, 'D4': arms['D4']}, T)
            frames.append(DD.assign(table='P_D4_mb116all'))
            res['mb116_all116'] = {'P_D4': pair_table(DD, 'P', 'D4', set(DD.molecule_id)),
                                  'P_D4_pep84': pair_table(DD, 'P', 'D4', set(DD.molecule_id) - pep)}
        D = build(panel, arms, T)
        if panel == 'mb116':
            D = D[D.molecule_id.isin(pep)]
            assert len(D) == 32, len(D)
        frames.append(D.assign(table=panel))
        mids = set(D.molecule_id)
        o = {}
        if 'D4' in arms:
            o['P_D4'] = pair_table(D, 'P', 'D4', mids)
            o['D4_Dp'] = pair_table(D, 'D4', 'Dp', mids)
        o['P_Dp'] = pair_table(D, 'P', 'Dp', mids)
        if panel != 'mb116':
            # MB 型 = どちらかの engine 1 の上位 60 に正解が居る分子
            mbt = set(D[D['P_e1'].notna() | D['Dp_e1'].notna()].molecule_id)
            o['P_Dp_mbtype'] = pair_table(D, 'P', 'Dp', mbt)
            o['P_Dp_e180type'] = pair_table(D, 'P', 'Dp', mids - mbt)
        res['mb116_nonpep32' if panel == 'mb116' else panel] = o
        print(panel, json.dumps({k: (v['n_mol'], v['d_post_mean'], v['d_post_ci95']) for k, v in o.items()}), flush=True)
    # jnp_c1 (class 1 型): D′ だけ全段がある (P の再生なし)。段ごとの RR を記述で
    Dj = build('jnp_c1', {'Dp': load_Dp('jnp_c1')}, T)
    frames.append(Dj.assign(table='jnp_c1'))
    res['jnp_c1_Dp_only'] = {s: round(float(np.mean([rrv(v) for v in Dj[f'Dp_{s}']])), 4) for s in STAGES + ('eng', 'pc')}
    res['jnp_c1_Dp_only']['n_mol'] = len(Dj)
    # Pc 型の和 (LB に合わせる量ではない、記述)
    pc = {}
    for k, mb, e in (('P_Dp', res['mb116_nonpep32']['P_Dp'], res['rest1172']['P_Dp']),
                     ('P_D4', res['mb116_nonpep32']['P_D4'], res['e180_400']['P_D4']),
                     ('D4_Dp', res['mb116_nonpep32']['D4_Dp'], res['e180_400']['D4_Dp'])):
        pc[k] = round(W['mb'] * mb['d_post_mean'] + W['e180'] * e['d_post_mean'], 4)
    res['pc_no_c1'] = pc
    res['note'] = ('記述 (線にしない)。P = 本線 p097 v2、D4 = δ4 (s4i_revF_q、engine 2 は P と同じ)、Dp = δ′4 (提出の 5 群)。'
                   '型は「最初に正解の順位が違った段」で排他に振る (e1_cover / e1_swap_iso / e1_swap_other / merge_* / fusion_* / rerank_* / post_only)。'
                   'stage_contrib_sum は段ごとの RR の差の増分の和 (恒等式で post の差の和に一致)。e1 の RR は上位 60 の中の順位。')
    json.dump(res, open(os.path.join(OUT_EV, 'gap.json'), 'w'), ensure_ascii=False, indent=1, default=str)
    pd.concat(frames, ignore_index=True).to_parquet(os.path.join(OUT_PM, 'per_molecule.parquet'))
    print('done', flush=True)


if __name__ == '__main__':
    main()
