"""PROP-107 段 0 の採点と読み (.venv = 公式 rdkit 2026.3.3、casmi.metric の key = p085_score.Ranker、同点は重複除去の順 = 悲観)。
規則 experiments/evidence/p107-rule/rules.json (ledger p107-rule の rules_sha256 と一致を assert してから正解を読む)。
入力: data/processed/p107/replay_d/{mb32, pep84, e180_400, rest_0, rest_1, rest_2, jnp_c1}/ (scripts/p107_replay_d.py の出力)
出力: experiments/evidence/p107-s0-judge/judge.json (集計だけ、分子ごとの表は data/processed/p107/score/ — git 外)
usage: CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p107_score.py
"""
import hashlib, json, math, os, pickle, sys
from collections import Counter

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
sys.path.insert(0, HERE)
import p085_score as S85  # noqa: E402
import p105_score as S105  # noqa: E402

RP = os.path.join(MAIN, 'processed/p107/replay_d')
EV = os.path.join(ROOT, 'experiments/evidence')
RULES = os.path.join(EV, 'p107-rule/rules.json')
OUT_EV = os.path.join(EV, 'p107-s0-judge')
OUT_PM = os.path.join(MAIN, 'processed/p107/score')
RUNS = {'mb32': ['mb32_r1'], 'pep84': ['pep84_r1'], 'e180_400': ['e180_400'], 'rest1172': ['rest_0_r1', 'rest_1_r1', 'rest_2_r1'], 'jnp_c1': ['jnp_c1']}   # rules の read_runs
ARMS = ['base', 'gate0', 'gate3', 'gate5', 'gate8', 'gate999']
STAGES = ('v4', 'rrf', 'c19', 'xf', 'r2', 'post')
W_C1, W_MB, W_E = 0.10, 0.515, 0.385
NB = 2000


def boot_ci(x, n=NB, seed=0):
    rng = np.random.default_rng(seed)
    b = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return [round(float(np.percentile(b, 2.5)), 5), round(float(np.percentile(b, 97.5)), 5)]


def ledger_rule_sha():
    rows = [json.loads(l) for l in open(os.path.join(ROOT, 'experiments/ledger.jsonl')) if '"p107-rule"' in l]
    rows = [r for r in rows if r.get('id') == 'p107-rule']
    assert rows, 'ledger に p107-rule が無い (登録の前に正解を読まない)'
    return rows[-1]['metric']['rules_sha256']


def keyed(Rk, l, n):
    seen, out = set(), []
    for s in l:
        k = Rk.K.get(s, '~' + s) if s in Rk.K else '~' + s
        if k is None or k in seen:
            continue
        seen.add(k); out.append((k, s))
        if len(out) == n:
            break
    return out


def load_panel(pn):
    """{(arm, stage): {mid: [smiles]}}、meta (run ごと)、eng {mid: [smiles]}、e1 {mid: [smiles]}"""
    L, metas, eng, mids = {}, {}, {}, []
    for r in RUNS[pn]:
        d = os.path.join(RP, r)
        mt = json.load(open(os.path.join(d, 'meta.json')))
        metas[r] = mt
        X = pd.read_parquet(os.path.join(d, 'variants.parquet'))
        X['molecule_id'] = X.molecule_id.astype(str)
        m_r = sorted(set(X[(X.arm == 'base') & (X.variant == 'post')].molecule_id))
        assert not set(m_r) & set(mids), f'{r}: 分割の分子が重なる'
        mids += m_r
        for (arm, st), g in X.groupby(['arm', 'variant']):
            L.setdefault((arm, st), {}).update({m: S85.toks(s) for m, s in zip(g.molecule_id, g.smiles)})
        for arm in ARMS:
            fsc = pickle.load(open(os.path.join(d, f'fsc_{arm}.pkl'), 'rb'))
            L.setdefault((arm, 'rrf'), {}).update({str(m): [s for s, _ in sorted(v.items(), key=lambda x: -x[1])] for m, v in fsc.items()})
        kw = os.path.join(mt['root'], mt['panel'], 'kroot/kaggle/working')
        E = json.load(open(os.path.join(kw, 'eng_lists.json')))
        eng.update({str(m): list(v.get('smiles') or []) for m, v in E.items() if str(m) in set(m_r)})
    return L, metas, eng, sorted(mids)


def layer(d):
    t = int((d != 0).sum())
    ci = boot_ci(d)
    return dict(n=len(d), touched=t, mean=round(float(d.mean()), 5), ci=ci, up=int((d > 0).sum()), down=int((d < 0).sum()),
                fires=bool(t >= 10 and ci[1] < 0))


def main():
    from casmi.metric import rdkit_version_ok
    assert rdkit_version_ok()
    sha = hashlib.sha256(open(RULES, 'rb').read()).hexdigest()
    assert sha == ledger_rule_sha(), 'rules.json が p107-rule の登録時と違う'
    T = S105.truth()
    os.makedirs(OUT_EV, exist_ok=True); os.makedirs(OUT_PM, exist_ok=True)
    res = dict(rules_sha256=sha, panels={}, checks={})
    RR, per = {}, []
    G = {}
    for pn in RUNS:
        L, metas, eng, mids = load_panel(pn)
        lists = [(m, L[(a, s)].get(m, [])) for a in ARMS for s in STAGES for m in mids] + [(m, eng.get(m, [])) for m in mids]
        Rk = S85.Ranker(lists, T)
        R = {}
        for a in ARMS:
            for s in STAGES:
                R[(a, s)] = np.array([S85.rr(Rk.rank(m, L[(a, s)].get(m, []))[0]) for m in mids])
        RR[pn] = (R, mids)
        # 門の数 (run の和)
        g = {a: Counter() for a in ARMS if a.startswith('gate')}
        gm = {a: set() for a in g}
        for r, mt in metas.items():
            for a in g:
                g[a].update(mt['arms'][a]['g107']); gm[a] |= set(mt['arms'][a]['g107_mids'])
        G[pn] = gm
        chk = {r: mt['check'] for r, mt in metas.items()}
        need = {r: {a: mt['arms'][a]['gl2_need_mol'] for a in ARMS} for r, mt in metas.items()}
        base = R[('base', 'post')]
        o = dict(n_mol=len(mids), check=chk, gl2_need_mol=need, gate_counts={a: dict(v) for a, v in g.items()},
                 base=dict(mrr25=round(float(base.mean()), 5), recall_c=round(float((base > 0).mean()), 5),
                           mrr_given_c=round(float(base[base > 0].mean()), 5) if (base > 0).any() else None))
        o['arms'] = {}
        for a in ARMS[1:]:
            d = R[(a, 'post')] - base
            x = R[(a, 'post')]
            o['arms'][a] = dict(**layer(d), mrr25=round(float(x.mean()), 5), recall_c=round(float((x > 0).mean()), 5),
                                mrr_given_c_basecov=round(float(x[base > 0].mean()), 5) if (base > 0).any() else None,
                                stages={s: round(float((R[(a, s)] - R[('base', s)]).mean()), 5) for s in STAGES})
        # 門を通った分子の型 (gate8)
        ty = []
        for i, m in enumerate(mids):
            if m not in gm['gate8']:
                continue
            tk = T[m][0]
            v4b = keyed(Rk, L[('base', 'v4')][m], 25)
            pc0k, pc0s = v4b[0]; e1k, e1s = v4b[1]
            e1 = [k for k, _ in keyed(Rk, L[('base', 'v4')][m], 25)]
            engk = {k: j + 1 for j, (k, _) in enumerate(keyed(Rk, eng.get(m, []), 200))}
            tr_v4 = e1.index(tk) + 1 if tk in e1 else None
            typ = 'truth_pc0' if pc0k == tk else 'truth_e1top' if e1k == tk else 'truth_lower' if tr_v4 is not None else 'truth_out'
            # base の RRF の 1 位 (正解が e1 の 1 位のとき、何に抜かれていたか)
            rb = keyed(Rk, L[('base', 'rrf')].get(m, []), 25)
            rtop = rb[0][0] if rb else None
            tc = Rk.C.get(T[m][1])
            rtop_s = rb[0][1] if rb else None
            d8 = float(R[('gate8', 'post')][i] - base[i])
            ty.append(dict(panel=pn, molecule_id=m, type=typ, d_post=d8, d_rrf=float(R[('gate8', 'rrf')][i] - R[('base', 'rrf')][i]),
                           pc0_eng=engk.get(pc0k), e1top_eng=engk.get(e1k), truth_eng=engk.get(tk), truth_v4=tr_v4,
                           base_rrf_top_is_truth=rtop == tk, base_rrf_top_src=('pc0' if rtop == pc0k else 'e1' if rtop in set(e1) else 'eng' if rtop in engk else 'other'),
                           base_rrf_top_iso=bool(rtop_s is not None and rtop != tk and Rk.C.get(rtop_s) == tc and tc is not None)))
        TY = pd.DataFrame(ty)
        per.append(TY)
        o['gate8_types'] = {}
        for typ_, gg in TY.groupby('type') if len(TY) else []:
            o['gate8_types'][typ_] = dict(n=len(gg), up=int((gg.d_post > 0).sum()), down=int((gg.d_post < 0).sum()),
                                         sum_d_post=round(float(gg.d_post.sum()), 4), sum_d_rrf=round(float(gg.d_rrf.sum()), 4),
                                         down_pc0_in_eng=int(((gg.d_post < 0) & gg.pc0_eng.notna()).sum()))
        res['panels'][pn] = o
        print(f'[p107 score] {pn}', json.dumps({k: v for k, v in o.items() if k in ('n_mol', 'base', 'gate_counts')}, default=str), flush=True)
    P = res['panels']
    # ---- identity (止める) ----
    idok = all(c['identity'] and c['gate0_identity'] and all(c['miss_same'].values()) for o in P.values() for c in o['check'].values())
    g0 = all(o['arms']['gate0']['touched'] == 0 and o['arms']['gate0']['stages'] == {s: 0.0 for s in STAGES} for o in P.values())
    # MB32 の gate8 の RRF の正解の順位 = info の反実仮想 (cf_promote の r_rrf_cf2_eng、promote でない分子は base の RRF)
    C = pd.read_parquet(os.path.join(MAIN, 'processed/info_dprime_downstream/cf_promote.parquet'))
    C = C[C.arm == 'Dp']
    R32, m32 = RR['mb32']
    cf32 = C[C.panel == 'mb116'].set_index('molecule_id')
    same = 0
    for i, m in enumerate(m32):
        exp = cf32.r_rrf_cf2_eng.get(m) if m in cf32.index else None
        exp_rr = S85.rr(exp) if m in cf32.index else float(R32[('base', 'rrf')][i])
        same += int(abs(exp_rr - float(R32[('gate8', 'rrf')][i])) < 1e-12)
    cfset = {}
    for pn, cpn in (('mb32', 'mb116'), ('e180_400', 'e180_400'), ('rest1172', 'rest1172')):
        g = C[C.panel == cpn]
        for th in (3, 5, 8, 999):
            a = set(g[g.e1top_eng.fillna(1e9) <= th].molecule_id.astype(str)); b = G[pn][f'gate{th}']
            cfset[f'{pn}|th{th}'] = dict(both=len(a & b), replay_only=len(b - a), cf_only=len(a - b))
    res['checks'] = dict(replay_identity=idok, gate0_all_zero=g0, mb32_rrf_vs_cf=dict(n=len(m32), same=same), gated_set_vs_cf=cfset)
    res['identity_pass'] = bool(idok and g0 and same == 32)
    # ---- 主の読み (gate8) ----
    d = {pn: RR[pn][0][('gate8', 'post')] - RR[pn][0][('base', 'post')] for pn in RUNS}
    mu = {pn: float(v.mean()) for pn, v in d.items()}
    pc_read = W_C1 * mu['jnp_c1'] + W_MB * mu['mb32'] + W_E * mu['rest1172']
    d03 = 0.3 * mu['mb32'] + 0.7 * mu['rest1172']
    exp = {str(w): round(W_C1 * mu['jnp_c1'] + W_MB * w * mu['mb32'] + W_E * mu['rest1172'], 5) for w in (0.0, 0.2, 0.5)}
    lay = dict(mb32=layer(d['mb32']), jnp_c1=layer(d['jnp_c1']))
    rd = dict(a=dict(v=round(mu['mb32'], 5), line=0.020, **{'pass': mu['mb32'] >= 0.020}),
              b=dict(v=round(mu['rest1172'], 5), line=-0.015, **{'pass': mu['rest1172'] >= -0.015}),
              c=dict(pc_read=round(pc_read, 5), d03=round(d03, 5), **{'pass': pc_read >= 0 and d03 >= 0}),
              d=dict(layers=lay, **{'pass': not any(v['fires'] for v in lay.values())}),
              e=dict(expected_w02=exp['0.2'], **{'pass': exp['0.2'] > 0}))
    rd['passes'] = bool(res['identity_pass'] and all(rd[k]['pass'] for k in 'abcde'))
    res['read'] = rd
    # ---- 記述 ----
    se_mb = float(d['mb32'].std(ddof=1) / math.sqrt(len(d['mb32'])))
    res['expected_test'] = dict(by_transfer=exp, mb_term_se_w02=round(W_MB * 0.2 * se_mb, 5), mb32_se=round(se_mb, 5))
    fs = [0.15, 0.2, 0.3, 0.38, 0.4, 0.5, 0.515, 0.6, 0.7]
    res['D_f'] = dict(raw={str(f): round(f * mu['mb32'] + (1 - f) * mu['rest1172'], 5) for f in fs},
                      scaled_w02={str(f): round(f * 0.2 * mu['mb32'] + (1 - f) * mu['rest1172'], 5) for f in fs})
    def fstar(mb, e):
        return None if mb == e else round(-e / (mb - e), 4)
    res['f_star'] = dict(raw=fstar(mu['mb32'], mu['rest1172']), scaled_w02=fstar(0.2 * mu['mb32'], mu['rest1172']))
    res['curve'] = {a: {pn: P[pn]['arms'][a]['mean'] for pn in RUNS} for a in ('gate3', 'gate5', 'gate8', 'gate999')}
    for a in res['curve']:
        c = res['curve'][a]
        c['pc_read'] = round(W_C1 * c['jnp_c1'] + W_MB * c['mb32'] + W_E * c['rest1172'], 5)
    # E180 兄弟なし ∩ rest1172 (757)
    ph = pd.read_parquet(os.path.join(EV, 'p076-funnel/per_molecule.parquet'))
    r_ = ph[ph.panel == 'e180_rest1172']
    nosib = set(r_[~r_.sib.astype(bool)].molecule_id.astype(str))
    mr = RR['rest1172'][1]
    ns = np.array([m in nosib for m in mr])
    res['e180_nosib_rest'] = layer(d['rest1172'][ns])
    # ペプチド 84 の予言 (論点 2 ①): 門で動いた分子の Δ の和 ≥ 0、得は正解 = e1 の 1 位に集まる
    dp = d['pep84']
    TYp = per[list(RUNS).index('pep84')]
    moved = int((dp != 0).sum())
    res['pep84_prediction'] = dict(moved=moved, sum_d=round(float(dp.sum()), 4), gated=len(G['pep84']['gate8']),
                                   gains_truth_e1top=int(((TYp.d_post > 0) & (TYp.type == 'truth_e1top')).sum()) if len(TYp) else 0,
                                   gains=int((TYp.d_post > 0).sum()) if len(TYp) else 0,
                                   negative_fires=bool(moved >= 5 and dp.sum() < 0))
    # ---- LB の帯の材料 (段 1 の前に登録し直す) ----
    # SE_LB: 3 panel の分子ごとの差を Pc の重みで混ぜた分布の分散 / 124 (MB の差は割らない = 保守)
    comps = [(W_C1, d['jnp_c1']), (W_MB, d['mb32']), (W_E, d['rest1172'])]
    m_mix = sum(w * x.mean() for w, x in comps)
    v_mix = sum(w * (x ** 2).mean() for w, x in comps) - m_mix ** 2
    se_lb = math.sqrt(v_mix / 124)
    # SE_churn: engine 1 が live の手元の run の対 (jnp_c1)・版違いの代理 (p103 s3 の replay_sub と replay_nodv、上限)
    ch = {}
    subs = {'jnp_c1': {'t0': 'p104/t0/jnp_c1/kroot/kaggle/working/submission.csv', 'psmoke': 'p103/s3/psmoke/jnp_c1/kroot/kaggle/working/submission.csv',
                       's1': 'p105/s1/nb/jnp_c1/kroot/kaggle/working/submission.csv', 's2c': 'p104/s2c/jnp_c1/kroot/kaggle/working/submission.csv'},
            'e180_400': {'sub103': 'p103/s3/replay_sub/replay/e180_400/submission.csv', 'nodv': 'p103/s3/replay_nodv/replay/e180_400/submission.csv'},
            'mb116': {'sub103': 'p103/s3/replay_sub/replay/mb116/submission.csv', 'nodv': 'p103/s3/replay_nodv/replay/mb116/submission.csv'}}
    rrs = {}
    for pn, D in subs.items():
        for k, p in D.items():
            fp = os.path.join(MAIN, 'processed', p)
            if not os.path.exists(fp):
                continue
            s = pd.read_csv(fp)
            Rk = S85.Ranker([(str(m), S85.toks(x)) for m, x in zip(s.molecule_id, s.smiles)], T)
            rrs[(pn, k)] = {str(m): S85.rr(Rk.rank(str(m), S85.toks(x))[0]) for m, x in zip(s.molecule_id, s.smiles)}
    for (pa, a), (pb, b) in [(('jnp_c1', 't0'), ('jnp_c1', 'psmoke')), (('jnp_c1', 's1'), ('jnp_c1', 't0')), (('jnp_c1', 's2c'), ('jnp_c1', 't0')),
                             (('e180_400', 'sub103'), ('e180_400', 'nodv')), (('mb116', 'sub103'), ('mb116', 'nodv'))]:
        if (pa, a) not in rrs or (pb, b) not in rrs:
            continue
        ms = sorted(set(rrs[(pa, a)]) & set(rrs[(pb, b)]))
        x = np.array([rrs[(pa, a)][m] - rrs[(pb, b)][m] for m in ms])
        ch[f'{pa}|{a}-{b}'] = dict(n=len(ms), mean=round(float(x.mean()), 5), touched=int((x != 0).sum()), sd=round(float(x.std(ddof=1)), 5),
                                   se124=round(float(x.std(ddof=1)) / math.sqrt(124), 5))
    loc = [v['se124'] for k, v in ch.items() if k.startswith('jnp_c1')]
    prox = [v for k, v in ch.items() if not k.startswith('jnp_c1')]
    if prox:
        nn = sum(v['n'] for v in prox)
        sd_p = math.sqrt(sum((v['n'] - 1) * v['sd'] ** 2 for v in prox) / (nn - len(prox)))
    else:
        sd_p = None
    se_ch_local = max(loc) if loc else None
    se_ch = se_ch_local if se_ch_local else (sd_p / math.sqrt(124) if sd_p is not None else None)
    tau = 0.005
    cen = exp['0.2']
    sig = math.sqrt(se_lb ** 2 + (se_ch or 0) ** 2 + tau ** 2)
    sig_nt = math.sqrt(se_lb ** 2 + (se_ch or 0) ** 2)
    def Phi(z):
        return 0.5 * (1 + math.erf(z / math.sqrt(2)))
    res['lb'] = dict(center=cen, center_by_transfer=exp, se_lb124=round(se_lb, 5), churn=ch, se_churn_local=se_ch_local,
                     se_churn_proxy_upper=round(sd_p / math.sqrt(124), 5) if sd_p is not None else None, se_churn_used=round(se_ch, 5) if se_ch else None,
                     se_churn_rule='手元の live の対が 0 なら版違いの代理 (上限) を使う', tau=tau,
                     band=[round(cen - 1.96 * sig, 5), round(cen + 1.96 * sig, 5)], sigma=round(sig, 5),
                     line=-0.008,
                     p_reject_true_center=round(Phi((-0.008 - cen) / sig_nt), 4), p_reject_true0=round(Phi((-0.008 - 0.0) / sig_nt), 4),
                     p_reject_true_center_with_tau=round(Phi((-0.008 - cen) / sig), 4), p_reject_true0_with_tau=round(Phi(-0.008 / sig), 4))
    TYa = pd.concat(per, ignore_index=True)
    TYa.to_parquet(os.path.join(OUT_PM, 'gate8_types.parquet'))
    json.dump(res, open(os.path.join(OUT_EV, 'judge.json'), 'w'), indent=1, ensure_ascii=False, default=str)
    print('[p107 score] identity', res['identity_pass'], json.dumps(res['checks'], default=str), flush=True)
    print('[p107 score] read', json.dumps(rd, default=str), flush=True)
    print('[p107 score] DONE', hashlib.sha256(open(os.path.join(OUT_EV, 'judge.json'), 'rb').read()).hexdigest(), flush=True)


if __name__ == '__main__':
    main()
