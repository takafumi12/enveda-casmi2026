"""info-dprime-downstream: δ′4 (casmi26-p103s-src、LB 0.403) と本線 p097 (LB 0.463) で、engine 1 の list (e1) に正解がいる分子 (MB 型) の
正解の順位を段ごとに追い、どの段が e1 の上位の正解を落とすかを数える (記述、線にしない。c1028-B)。

段 = e1 (engine 1 の list、上位 60) → v4 (枠の merge、PubChem の差し込み / promote) → rrf (融合の RRF だけ、この script で再計算) →
     c19 (RRF の後の GL/ICE/fraggap の並べ替えまで) → xf (GL2) → r2 (engine 2 の 1 位を 2 位に) → post。
入力 (保存物だけ、engine は回さない): info_dprime_gap.load_P / load_Dp と同じ (P = p105/replay_p base、D′ = p105/replay_d base、identity 済み)。
  枠の PC の付帯 (fz_top・best_pool_fz・S・top_pop) は P = p097/inputs/<panel>.pkl、D′ = 各 lane の kroot の pc_lists.json。
数え方: 段 s−1 → s で正解の上に新しく来た候補 (追い越し) と、正解が抜いた候補 (追い抜き) を key (casmi.metric) で数え、追い越した候補の出どころ
  (pc = 枠の PubChem の list にだけ居る / e1 = engine 1 の list / eng = engine 2 の list にだけ / other) と異性体 (正解と同じ組成) かを付ける。
  正解が list にいれば 順位 = 1 + 上の数 なので、段ごとの (追い越し − 追い抜き) の和は順位の変化に一致する (恒等式を assert)。
  1 位の喪失は post の 1 位の候補が「最後に正解の上に来た段」と出どころで 1 つの型に振る (MECE)。
出力: experiments/evidence/info-dprime-downstream/downstream.json (集計だけ) / 分子ごとの表は data/processed/info_dprime_downstream/ (git 外)
usage: CASMI_MAX_WORKERS=8 CUDA_VISIBLE_DEVICES= scripts/run_limited.sh --cores 8 .venv/bin/python scripts/info_dprime_downstream.py
"""
import json, os, pickle, sys
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import p085_score as S85  # noqa: E402
import info_dprime_gap as G  # noqa: E402

PR = G.PR
ST = ('e1', 'v4', 'rrf', 'c19', 'xf', 'r2', 'post')
OUT_EV = os.path.join(ROOT, 'experiments/evidence/info-dprime-downstream')
OUT_PM = os.path.join(PR, 'info_dprime_downstream')
ALPHA, KRR = 0.6, 3.0           # 両 NB の c19 (同じ値を grep で確認)
REL_PROMOTE = {'P': 150.0, 'Dp': 143.1243}   # 各 NB の cell 15 の promote の rel の閾値
S_TAU, POP_TAU = 6.0, 5.0
W_MB, W_E = 0.515, 0.385   # Pc の重み (info-dprime-gap と同じ、class 1 の項なし)
KB = {1: '1', 2: '2-5', 6: '6-60'}


def kbin(r):
    return '1' if r == 1 else '2-5' if r <= 5 else '6-60'


def rbin(r):
    return 'out' if r is None else '1' if r == 1 else '2' if r == 2 else '3-5' if r <= 5 else '6-25'


def pc_meta(panel, arm):
    if arm == 'P':
        ip = {'rest1172': 'e180_rest1172'}.get(panel, panel)
        I = pickle.load(open(os.path.join(PR, 'p097/inputs', f'{ip}.pkl'), 'rb'))
        return {str(m): v for m, v in I['PC'].items()}
    kws = ([os.path.join(PR, f'p105/s1/nb/rest_{i}/kroot/kaggle/working') for i in range(3)] if panel == 'rest1172' else
           [os.path.join(PR, {'e180_400': 'p104/t0/e180_400', 'mb116': 'p104/t0/mb116'}[panel], 'kroot/kaggle/working')])
    o = {}
    for kw in kws:
        o.update({str(m): v for m, v in json.load(open(os.path.join(kw, 'pc_lists.json'))).items()})
    return o


def keyed(Rk, l, n):
    """[(key, smiles)] (key の重複除去、上位 n)"""
    seen, out = set(), []
    for s in l:
        k = Rk.K.get(s, '~' + s) if s in Rk.K else '~' + s
        if k is None or k in seen:
            continue
        seen.add(k); out.append((k, s))
        if len(out) == n:
            break
    return out


def rrf(Rk, v4, eng):
    """c19 の fuse2 と同じ式 (key は casmi.metric、n=80)"""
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
    return [smi[k] for k in order], sc


def analyse(panel, arm, st, eng, pc, pm, T, mids):
    lists = []
    for m in mids:
        for s in G.STAGES:
            lists.append((m, st[s].get(m, [])))
        lists += [(m, eng.get(m, [])), (m, pc.get(m, [])), (m, st['v4'].get(m, []) + eng.get(m, []))]
    Rk = S85.Ranker(lists, T)
    rows, events = [], []
    for m in mids:
        tk = T[m][0]; tc = Rk.C[T[m][1]]
        L = {s: st[s].get(m, []) for s in G.STAGES}
        L['rrf'], sc = rrf(Rk, L['v4'], eng.get(m, []))
        K = {s: keyed(Rk, L[s], 60 if s == 'e1' else 25) for s in ST}
        e1k = {k for k, _ in K['e1']}
        pck = {k for k, _ in keyed(Rk, pc.get(m, []), 200)}
        engl = keyed(Rk, eng.get(m, []), 200); engk = {k: i + 1 for i, (k, _) in enumerate(engl)}
        comp = {k: Rk.C.get(s) for s_ in ST for k, s in K[s_]}
        r = {s: next((i + 1 for i, (k, _) in enumerate(K[s]) if k == tk), None) for s in ST}
        if r['e1'] is None:
            continue
        def src(k):
            return 'e1' if k in e1k else 'pc' if k in pck else 'eng' if k in engk else 'other'
        def above(s):
            ks = [k for k, _ in K[s]]
            return set(ks[:ks.index(tk)]) if tk in ks else set(ks)   # 正解が居なければ list 全部が上 (25 で切れる分は 'out' で別に数える)
        A = {s: above(s) for s in ST}
        for a, b in zip(ST[:-1], ST[1:]):
            new, gone = A[b] - A[a], A[a] - A[b]
            if r[a] is not None and r[b] is not None:
                assert r[b] - r[a] == len(new) - len(gone), (m, a, b)
            for k in new:
                events.append(dict(panel=panel, arm=arm, molecule_id=m, k=kbin(r['e1']), stage=b, kind='overtake', src=src(k),
                                   iso=bool(comp.get(k) == tc and tc is not None), eng_rank=engk.get(k)))
            for k in gone:
                events.append(dict(panel=panel, arm=arm, molecule_id=m, k=kbin(r['e1']), stage=b, kind='passed', src=src(k),
                                   iso=bool(comp.get(k) == tc and tc is not None), eng_rank=engk.get(k)))
        # v4 の事象: promote (v4 の 1 位が e1 の list に居ない枠の候補) か、どの規則で
        v41 = K['v4'][0][0] if K['v4'] else None
        promoted = bool(v41 is not None and v41 not in e1k and v41 in pck)
        p = pm.get(m) or {}
        rel = None
        if p.get('pc'):
            ft = p['fz_top'] if p.get('fz_top') is not None else p['pc_fz'][0]
            rel = float(ft - p['best_pool_fz']) if np.isfinite(p.get('best_pool_fz', np.nan)) else 1e9
        S = p.get('S'); pop = float(p.get('top_pop') or 0.0)
        rule = ('none' if not promoted else 'S_pop' if (S is not None and float(S) > S_TAU and pop >= POP_TAU) else
                'rel' if (rel is not None and rel > REL_PROMOTE[arm]) else 'ag86_or_other')
        # post の 1 位 (正解でないとき) が最後に正解の上に来た段
        top = K['post'][0][0] if K['post'] else None
        lost_stage = None
        if r['post'] != 1 and top is not None:
            for a, b in zip(ST[:-1], ST[1:]):
                if top in A[b] and top not in A[a]:
                    lost_stage = b
        # 正解の RRF の点と、1 位の候補の RRF の点
        rf = sc.get(tk, 0.0)
        top_rrf = K['rrf'][0][0] if K['rrf'] else None
        rows.append(dict(panel=panel, arm=arm, molecule_id=m, k=kbin(r['e1']), **{f'r_{s}': r[s] for s in ST},
                         truth_eng=engk.get(tk), truth_pc=next((i + 1 for i, (k, _) in enumerate(keyed(Rk, pc.get(m, []), 200)) if k == tk), None),
                         promoted=promoted, promote_rule=rule, rel=rel, S=S, top_pop=pop,
                         post_top_src=(src(top) if top is not None and r['post'] != 1 else None),
                         post_top_iso=bool(top is not None and r['post'] != 1 and comp.get(top) == tc and tc is not None),
                         post_top_eng=(engk.get(top) if r['post'] != 1 else None), lost_stage=lost_stage,
                         truth_rrf=rf, top_rrf_gap=(sc.get(top_rrf, 0.0) - rf) if top_rrf != tk else 0.0,
                         rrf_top_src=(src(top_rrf) if top_rrf is not None and top_rrf != tk else None)))
    return pd.DataFrame(rows), pd.DataFrame(events)


def cf_promote(panel, arm, st, eng, pc, T, mids):
    """反実仮想 (RRF の段まで): v4 の promote (1 位 = e1 の list に居ない枠の候補) を 2 位に下げた v4' で RRF を取り直し、正解の順位を比べる。
    腕 'cf2' = 全 promote を 2 位に / 'cf2_eng' = e1 の 1 位が engine 2 の上位 8 に居る分子だけ 2 位に (engine 2 の裏づけがある e1 の 1 位を守る)。
    c19 の GL/ICE・xf・r2 は再生しない (RRF の段の差を post の差の近似として読む、記述)"""
    lists = []
    for m in mids:
        lists += [(m, st['e1'].get(m, [])), (m, st['v4'].get(m, [])), (m, eng.get(m, [])), (m, pc.get(m, [])),
                  (m, st['v4'].get(m, []) + eng.get(m, [])), (m, st['post'].get(m, []))]
    Rk = S85.Ranker(lists, T)
    rows = []
    for m in mids:
        tk = T[m][0]
        v4 = st['v4'].get(m, []); K4 = keyed(Rk, v4, 25)
        e1k = [k for k, _ in keyed(Rk, st['e1'].get(m, []), 60)]
        pck = {k for k, _ in keyed(Rk, pc.get(m, []), 200)}
        engk = {k: i + 1 for i, (k, _) in enumerate(keyed(Rk, eng.get(m, []), 200))}
        if not K4 or K4[0][0] in set(e1k) or K4[0][0] not in pck or len(K4) < 2:
            continue
        def rk(l, n=25):
            return next((i + 1 for i, (k, _) in enumerate(keyed(Rk, l, n)) if k == tk), None)
        base = rk(rrf(Rk, v4, eng.get(m, []))[0])
        v4b = [K4[1][1], K4[0][1]] + [x for x in v4 if x not in (K4[0][1], K4[1][1])]
        cf = rk(rrf(Rk, v4b, eng.get(m, []))[0])
        e1top_eng = engk.get(e1k[0]) if e1k else None
        rows.append(dict(panel=panel, arm=arm, molecule_id=m, r_e1=rk(st['e1'].get(m, []), 60), r_v4=rk(v4), r_post=rk(st['post'].get(m, [])),
                         r_rrf=base, r_rrf_cf2=cf, pc_top_is_truth=K4[0][0] == tk, e1top_eng=e1top_eng,
                         r_rrf_cf2_eng=(cf if (e1top_eng is not None and e1top_eng <= 8) else base)))
    return pd.DataFrame(rows)


def rrv(x):
    return 0.0 if x is None or (isinstance(x, float) and np.isnan(x)) else 1.0 / x


def summarize(R, E):
    out = {}
    for arm in ('P', 'Dp'):
        X = R[R.arm == arm]; Y = E[E.arm == arm]
        o = dict(n=len(X), n_by_panel=X.panel.value_counts().to_dict(), n_by_k=X.k.value_counts().to_dict())
        # 段ごとの順位の分布 (k ごと)
        tr = {}
        for k in ('1', '2-5', '6-60'):
            Z = X[X.k == k]
            tr[k] = {s: dict(Counter(rbin(None if pd.isna(v) else int(v)) for v in Z[f'r_{s}'])) for s in ST}
            tr[k]['n'] = len(Z)
            tr[k]['rr'] = {s: round(float(np.mean([rrv(v) for v in Z[f'r_{s}']])), 4) if len(Z) else None for s in ST}
        o['transition'] = tr
        # 段ごとの RR の増分の和 (MB 型の全体)
        prev = np.zeros(len(X)); inc = {}
        for s in ST:
            v = np.array([rrv(x) for x in X[f'r_{s}']]); inc[s] = round(float((v - prev).sum()), 3); prev = v
        o['rr_increment_sum'] = inc
        # 追い越し / 追い抜きの事象 (段 × 出どころ)
        ev = {}
        for (s, kind, src), g in Y.groupby(['stage', 'kind', 'src']):
            ev[f'{s}|{kind}|{src}'] = dict(n=len(g), n_iso=int(g.iso.sum()), n_mol=g.molecule_id.nunique())
        o['events'] = ev
        # e1 で 1 位の分子の 1 位の喪失の型
        Z = X[X.k == '1']
        lost = Z[Z.r_post != 1]
        o['top1'] = dict(n=len(Z), kept=int((Z.r_post == 1).sum()),
                         lost_by=dict(Counter(f'{a}|{b}|{"iso" if c else "noniso"}' for a, b, c in zip(lost.lost_stage, lost.post_top_src, lost.post_top_iso))),
                         lost_rr=round(float(sum(1 - rrv(v) for v in lost.r_post)), 3))
        o['promote'] = dict(Counter(X.promote_rule))
        o['promote_k1'] = dict(Counter(Z.promote_rule))
        # 正解の engine 2 の順位 (k=1)
        o['truth_eng_k1'] = dict(Counter('none' if pd.isna(v) else '1' if v == 1 else '2-3' if v <= 3 else '4-8' if v <= 8 else '9+' for v in Z.truth_eng))
        out[arm] = o
    return out


def main():
    from casmi.metric import rdkit_version_ok
    assert rdkit_version_ok()
    import p105_score as SC
    T = SC.truth(); pep = SC.pepfree()
    os.makedirs(OUT_EV, exist_ok=True); os.makedirs(OUT_PM, exist_ok=True)
    Rs, Es, Cs, chk = [], [], [], {}
    for panel in ('mb116', 'e180_400', 'rest1172'):
        P = G.load_P(panel); D = G.load_Dp(panel)
        mids = sorted(set(P[0]['post']) & set(D[0]['post']) & set(T))
        if panel == 'mb116':
            mids = [m for m in mids if m in pep]; assert len(mids) == 32
        for arm, (st, eng, pc) in (('P', P), ('Dp', D)):
            R, E = analyse(panel, arm, st, eng, pc, pc_meta(panel, arm), T, mids)
            Rs.append(R); Es.append(E)
            mids_all = mids
            Cs.append(cf_promote(panel, arm, st, eng, pc, T, mids_all))
            print(panel, arm, 'MB 型', len(R), flush=True)
        # D′ の RRF の再計算の照合: replay の fsc_base.pkl (fuse2 の点、rdkit 2025.3.6 の key) の順の正解の順位 = この script の rrf の正解の順位
        if panel == 'mb116':
            fsc = pickle.load(open(os.path.join(PR, 'p105/replay_d/mb32_r1/fsc_base.pkl'), 'rb'))
            ordl = [(m, [s for s, _ in sorted(fsc[m].items(), key=lambda x: -x[1])]) for m in fsc]
            Rk = S85.Ranker(ordl, T)
            Rd = Rs[-1].set_index('molecule_id')
            cmp_ = [(Rk.rank(m, l, 25)[0], Rd.r_rrf.get(m)) for m, l in ordl if m in Rd.index]
            chk['dp_mb32_rrf_vs_fsc'] = dict(n=len(cmp_), same=sum((a == b) or (a is None and pd.isna(b)) for a, b in cmp_),
                                             diff=[(a, b) for a, b in cmp_ if not ((a == b) or (a is None and pd.isna(b)))])
            print('check', chk, flush=True)
    R = pd.concat(Rs, ignore_index=True); E = pd.concat(Es, ignore_index=True)
    res = dict(check=chk)
    res['summary'] = summarize(R, E)
    C = pd.concat(Cs, ignore_index=True)
    C.to_parquet(os.path.join(OUT_PM, 'cf_promote.parquet'))
    cfo = {}
    for (panel, arm), g in C.groupby(['panel', 'arm']):
        nall = {'mb116': 32, 'e180_400': 400, 'rest1172': 1172}[panel]
        o = dict(n_promoted=len(g), n_all=nall, n_pc_top_truth=int(g.pc_top_is_truth.sum()),
                 n_mbtype=int(g.r_e1.notna().sum()))
        for c in ('r_rrf_cf2', 'r_rrf_cf2_eng'):
            d = np.array([rrv(b) - rrv(a) for a, b in zip(g.r_rrf, g[c])])
            o[c] = dict(gain_n=int((d > 1e-9).sum()), loss_n=int((d < -1e-9).sum()), rr_gain=round(float(d[d > 0].sum()), 3),
                        rr_loss=round(float(d[d < 0].sum()), 3), d_per_mol_all=round(float(d.sum() / nall), 4),
                        loss_pc_truth=round(float(d[g.pc_top_is_truth.values].sum()), 3))
        cfo[f'{panel}|{arm}'] = o
    res['cf_promote_rrf'] = cfo
    # 門の幅 (e1 の 1 位の engine 2 の順位 ≤ th の分子だけ 2 位に) ごとの RRF の段の差 (/全分子)。th は選ばない (記述、MB32 は in-sample)
    C['d'] = [rrv(b) - rrv(a) for a, b in zip(C.r_rrf, C.r_rrf_cf2)]
    curve = {}
    for th in (1, 2, 3, 5, 8, 999):
        for arm in ('P', 'Dp'):
            g = C[C.arm == arm]; msk = g.e1top_eng.fillna(1e9) <= th
            x = {pn: float(g[msk & (g.panel == pn)].d.sum()) / nn for pn, nn in (('mb116', 32), ('e180_400', 400), ('rest1172', 1172))}
            x['pc'] = W_MB * x['mb116'] + W_E * x['rest1172']
            curve[f'{arm}|th{th}'] = {k: round(v, 4) for k, v in x.items()}
    res['cf_promote_gate_curve'] = curve
    for arm in ('P', 'Dp'):
        res['cf_promote_rrf'][f'pc_{arm}'] = {c: round(W_MB * cfo[f'mb116|{arm}'][c]['d_per_mol_all'] + W_E * cfo[f'rest1172|{arm}'][c]['d_per_mol_all'], 4)
                                              for c in ('r_rrf_cf2', 'r_rrf_cf2_eng')}
    # 対: 両方で MB 型の分子 (同じ分子で P と D′ の段)
    W = R.pivot_table(index=['panel', 'molecule_id'], columns='arm', values=[f'r_{s}' for s in ST] + ['truth_eng', 'promoted'], aggfunc='first')
    res['n_paired'] = int(W.dropna(subset=[('r_e1', 'P'), ('r_e1', 'Dp')]).shape[0])
    R.to_parquet(os.path.join(OUT_PM, 'per_molecule.parquet')); E.to_parquet(os.path.join(OUT_PM, 'events.parquet'))
    json.dump(res, open(os.path.join(OUT_EV, 'downstream.json'), 'w'), ensure_ascii=False, indent=1, default=str)
    print(json.dumps(res['cf_promote_rrf'], ensure_ascii=False, default=str))


if __name__ == '__main__':
    main()
