"""PROP-105 の採点と読み (.venv = 公式 rdkit 2026.3.3、casmi.metric の key = p085_score.Ranker)。規則 experiments/evidence/p105-rule/rules.json。
stage select: 選ぶ側 (E180 400 + MB 非ペプ 32) の add の後の再生 (replay_{d,p}/<panel>_r1) から、線ごとに格子の Δ・Pc′_sel・a*
              (0.0005 以内は 0.6 寄り)・MB の LOO の項 (b)・a* の bootstrap の分布・段ごとの Δ・[M+H]+ / 非 MH を出す
              → experiments/evidence/p105-s0-select/select.json (+ sha256 を select.sha256 に)。分子ごとの表は出さない
stage judge : (段 1) p105-s0-select の存在と sha を assert してから、読む側 (rest1172・jnp_c1) を採点して (a)〜(d) を読む
              → experiments/evidence/p105-s1-judge/judge.json (分子ごとの表は出さない)
usage: CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p105_score.py --stage select
"""
import argparse, hashlib, json, os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
sys.path.insert(0, HERE)
import p085_score as S85  # noqa: E402

RP = os.path.join(MAIN, 'processed/p105')
EV = os.path.join(ROOT, 'experiments/evidence')
RULES = os.path.join(EV, 'p105-rule/rules.json')
RULES_SHA = 'e59ca6d7c1671211410a4d47431ab39117999b3e971ddb8cad95760d44227873'
GRID = [0.2, 0.3, 0.4, 0.5]
W_MB, W_E = 0.515, 0.385
TOL = 0.0005
SEL = {'D': {'E': 'replay_d/e180_400_r1', 'M': 'replay_d/mb32_r1'}, 'P': {'E': 'replay_p/e180_400_r1', 'M': 'replay_p/mb116_r1'}}
STAGES = ('c19', 'xf', 'r2', 'post')


def pepfree():
    I6 = pd.read_parquet(os.path.join(MAIN, 'processed/p103/s3/i6_per_molecule.parquet'))
    k = set(I6[(I6.panel == 'mb116') & ~I6.pep.astype(bool)].molecule_id.astype(str))
    assert len(k) == 32
    return k


def truth():
    T = S85.truth_tables()
    t = pd.read_parquet(os.path.join(MAIN, 'processed/p093/diag/jnp_c1/comp/truth.parquet'))
    T.update({str(m): (k, s) for m, k, s in zip(t.molecule_id, t.key, t.smiles)})
    return T


def rr_table(d, keep=None, stages=('post',)):
    """{stage: {arm: np.array(RR)}}、mids (sorted)"""
    X = pd.read_parquet(os.path.join(RP, d, 'variants.parquet'))
    X['molecule_id'] = X.molecule_id.astype(str)
    X = X[X.variant.isin(stages)]
    if keep is not None:
        X = X[X.molecule_id.isin(keep)]
    assert len(X), d
    T = truth()
    R = S85.Ranker([(m, S85.toks(s)) for m, s in zip(X.molecule_id, X.smiles)], T)
    mids = sorted(set(X[(X.arm == 'base') & (X.variant == 'post')].molecule_id))
    out = {}
    for (st, arm), g in X.groupby(['variant', 'arm']):
        r = {m: S85.rr(R.rank(m, S85.toks(s))[0]) for m, s in zip(g.molecule_id, g.smiles)}
        assert set(r) == set(mids), (d, st, arm)
        out.setdefault(st, {})[arm] = np.array([r[m] for m in mids])
    return out, mids


def boot_ci(x, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    b = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return [round(float(np.percentile(b, 2.5)), 5), round(float(np.percentile(b, 97.5)), 5)]


def pick(score):
    """score: {a: Pc′}、0.6 = 0。最大から TOL 以内で 0.6 に近い方"""
    s = dict(score); s[0.6] = 0.0
    mx = max(s.values())
    return min((a for a, v in s.items() if v >= mx - TOL), key=lambda a: abs(a - 0.6))


def arm(a):
    return 'base' if a == 0.6 else f'alpha{a}'


def stage_select():
    assert hashlib.sha256(open(RULES, 'rb').read()).hexdigest() == RULES_SHA, 'rules.json が登録時と違う'
    pf = pepfree()
    ph = pd.read_parquet(os.path.join(EV, 'p076-funnel/per_molecule.parquet'))
    mh = set(ph[(ph.panel == 'e180_400') & ph.has_mh.astype(bool)].molecule_id.astype(str))
    res = {}
    for line, P in SEL.items():
        E, me = rr_table(P['E'], stages=STAGES)
        M, mm = rr_table(P['M'], keep=pf, stages=STAGES)
        assert len(me) == 400 and len(mm) == 32, (len(me), len(mm))
        dE = {a: E['post'][arm(a)] - E['post']['base'] for a in GRID}
        dM = {a: M['post'][arm(a)] - M['post']['base'] for a in GRID}
        pc = {a: W_MB * dM[a].mean() + W_E * dE[a].mean() for a in GRID}
        a_star = pick(pc)
        # (b) LOO: 分子 i を除いた MB 31 + E180 400 で選び直す
        loo = []
        for i in range(32):
            msk = np.arange(32) != i
            ai = pick({a: W_MB * dM[a][msk].mean() + W_E * dE[a].mean() for a in GRID})
            loo.append((ai, 0.0 if ai == 0.6 else float(dM[ai][i])))
        lt = np.array([x for _, x in loo])
        # a* の bootstrap (選ぶ側の分子を復元抽出して選び直す、記述)
        rng = np.random.default_rng(1); cnt = {}
        for _ in range(2000):
            ie, im = rng.integers(0, 400, 400), rng.integers(0, 32, 32)
            ab = pick({a: W_MB * dM[a][im].mean() + W_E * dE[a][ie].mean() for a in GRID})
            cnt[ab] = cnt.get(ab, 0) + 1
        mhm = np.array([m in mh for m in me])
        res[line] = dict(
            grid={str(a): dict(dE180=round(float(dE[a].mean()), 5), dE180_ci=boot_ci(dE[a]), dMB=round(float(dM[a].mean()), 5), dMB_ci=boot_ci(dM[a]),
                               pc_sel=round(float(pc[a]), 5), e_up=int((dE[a] > 0).sum()), e_down=int((dE[a] < 0).sum()),
                               m_up=int((dM[a] > 0).sum()), m_down=int((dM[a] < 0).sum())) for a in GRID},
            base_mrr=dict(e180_400=round(float(E['post']['base'].mean()), 5), mb32=round(float(M['post']['base'].mean()), 5)),
            a_star=a_star, passes_to_read=a_star != 0.6,
            loo_b=dict(mean=round(float(lt.mean()), 5), ci=boot_ci(lt), a_choices={str(k): sum(1 for a, _ in loo if a == k) for k in sorted({a for a, _ in loo})}),
            a_star_boot={str(k): round(v / 2000, 4) for k, v in sorted(cnt.items())},
            stages_at_a_star=None if a_star == 0.6 else {st: dict(dE180=round(float((E[st][arm(a_star)] - E[st]['base']).mean()), 5),
                                                                   dMB=round(float((M[st][arm(a_star)] - M[st]['base']).mean()), 5)) for st in STAGES},
            mh_split=None if a_star == 0.6 else dict(n_mh=int(mhm.sum()), dE180_mh=round(float(dE[a_star][mhm].mean()), 5),
                                                     dE180_nomh=round(float(dE[a_star][~mhm].mean()), 5)),
            lb_center_s0=None if a_star == 0.6 else dict(mb_term=round(W_MB * 0.5 * float(lt.mean()), 5),
                                                         note='E180 の項・c1 の項は段 1 の実測で足す (rest1172・jnp_c1)'))
        print(f'[p105 select] {line}', json.dumps(res[line], default=str), flush=True)
    os.makedirs(os.path.join(EV, 'p105-s0-select'), exist_ok=True)
    meta = {}
    for line, P in SEL.items():
        meta[line] = {k: json.load(open(os.path.join(RP, d, 'meta.json')))['check'] for k, d in P.items()}
    out = dict(rules_sha256=RULES_SHA, lines=res, replay_check=meta)
    p = os.path.join(EV, 'p105-s0-select/select.json')
    json.dump(out, open(p, 'w'), indent=1, ensure_ascii=False, default=str)
    sha = hashlib.sha256(open(p, 'rb').read()).hexdigest()
    open(p.replace('.json', '.sha256'), 'w').write(sha + '\n')
    print('[p105 select] DONE', sha, {l: r['a_star'] for l, r in res.items()}, flush=True)


READ = {'D': {'rest': [f'replay_d/s1_rest_{k}_r1' for k in range(3)], 'c1': 'replay_d/s1_jnp_c1_r1'},
        'P': {'rest': ['replay_p/rest1172_r1'], 'c1': None}}
SEL_JSON = os.path.join(EV, 'p105-s0-select/select.json')
AMEND = os.path.join(EV, 'p105-rule-amend/amend.json')


def ledger_sel_sha():
    """ledger の p105-s0-select の行の sha (metric の select_sha256) — 登録の後に採点していることを確かめる"""
    rows = [json.loads(l) for l in open(os.path.join(ROOT, 'experiments/ledger.jsonl')) if '"p105-s0-select"' in l]
    rows = [r for r in rows if r.get('id') == 'p105-s0-select']
    assert rows, 'ledger に p105-s0-select が無い (a* の登録の前に読む側を採点しない)'
    sha = (rows[-1].get('metric') or {}).get('select_sha256')
    assert sha, 'p105-s0-select の metric に select_sha256 が無い'
    return sha


def rr_concat(dirs, stages):
    out, mids = {}, []
    for d in dirs:
        o, m = rr_table(d, stages=stages)
        assert not set(m) & set(mids), f'{d}: 分割の分子が重なる'
        mids += m
        for st, A in o.items():
            for a_, v in A.items():
                out.setdefault(st, {}).setdefault(a_, []).append(v)
    return {st: {a_: np.concatenate(v) for a_, v in A.items()} for st, A in out.items()}, mids


def layer(d):
    t = int((d != 0).sum())
    ci = boot_ci(d)
    return dict(n=len(d), touched=t, mean=round(float(d.mean()), 5), ci=ci, up=int((d > 0).sum()), down=int((d < 0).sum()),
                fires=bool(t >= 10 and ci[1] < 0))


def stage_judge():
    assert hashlib.sha256(open(RULES, 'rb').read()).hexdigest() == RULES_SHA, 'rules.json が登録時と違う'
    sha = hashlib.sha256(open(SEL_JSON, 'rb').read()).hexdigest()
    assert sha == open(SEL_JSON.replace('.json', '.sha256')).read().strip() == ledger_sel_sha(), 'select.json の sha が登録と違う'
    SJ = json.load(open(SEL_JSON))
    am = [json.loads(l) for l in open(os.path.join(ROOT, 'experiments/ledger.jsonl')) if '"p105-rule-amend"' in l]
    assert am and hashlib.sha256(open(AMEND, 'rb').read()).hexdigest() == am[-1]['metric']['amend_sha256'], 'amend.json が登録と違う'
    pf = pepfree()
    ph = pd.read_parquet(os.path.join(EV, 'p076-funnel/per_molecule.parquet'))
    r_ = ph[ph.panel == 'e180_rest1172']
    nosib = set(r_[~r_.sib.astype(bool)].molecule_id.astype(str))
    assert len(nosib) == 757, len(nosib)
    mh = set(r_[r_.has_mh.astype(bool)].molecule_id.astype(str))
    s4 = pd.read_parquet(os.path.join(MAIN, 'processed/p050/e180_siblings.parquet'))
    sib400 = set(s4[s4.sib400.astype(bool)].molecule_id.astype(str))
    assert len(sib400) == 56, len(sib400)
    res = {}
    for line, P in READ.items():
        L = SJ['lines'][line]
        a_star = L['a_star']
        Rr, mr = rr_concat(P['rest'], STAGES)
        assert len(mr) == 1172 and len(set(mr)) == 1172, len(mr)
        mr = np.array(mr)
        grid = {}
        for a in GRID:
            d = Rr['post'][arm(a)] - Rr['post']['base']
            grid[str(a)] = dict(mean=round(float(d.mean()), 5), ci=boot_ci(d), up=int((d > 0).sum()), down=int((d < 0).sum()))
        out = dict(a_star=a_star, base_mrr_rest=round(float(Rr['post']['base'].mean()), 5), grid_rest=grid)
        if a_star == 0.6:
            out.update(passes=False, note='a* = 0.6 (選ぶ側で通らない、読む側は記述だけ)')
            res[line] = out
            print(f'[p105 judge] {line}', json.dumps(out, default=str), flush=True)
            continue
        dR = Rr['post'][arm(a_star)] - Rr['post']['base']
        sdR = float(dR.std(ddof=1))
        a_ = dict(mean=round(float(dR.mean()), 5), ci=boot_ci(dR), up=int((dR > 0).sum()), down=int((dR < 0).sum()))
        a_['pass'] = a_['ci'][0] > 0
        loo = L['loo_b']
        b_ = dict(mean=loo['mean'], ci=loo['ci'], **{'pass': loo['ci'][1] >= 0})
        # (d) 拒否の層
        M, mm = rr_table(SEL[line]['M'], keep=pf, stages=('post',))
        dM = M['post'][arm(a_star)] - M['post']['base']
        ns = np.array([m in nosib for m in mr])
        layers = dict(mb32_insample=layer(dM), e180_nosib_rest=layer(dR[ns]))
        dC = None
        if P['c1']:
            C, mc = rr_table(P['c1'], stages=STAGES)
            assert len(mc) == 250, len(mc)
            dC = C['post'][arm(a_star)] - C['post']['base']
            layers['jnp_c1'] = layer(dC)
            out['c1'] = dict(base_mrr=round(float(C['post']['base'].mean()), 5), **layer(dC),
                             stages={st: round(float((C[st][arm(a_star)] - C[st]['base']).mean()), 5) for st in STAGES})
        assert layers['e180_nosib_rest']['n'] == 757
        d_ = dict(layers=layers, **{'pass': not any(v['fires'] for v in layers.values())})
        if dC is not None:
            pc = 0.10 * float(dC.mean()) + W_MB * loo['mean'] + W_E * float(dR.mean())
        else:
            pc = (W_MB * loo['mean'] + W_E * float(dR.mean())) / 0.9
        c_ = dict(pc_read=round(pc, 5), c1_measured=dC is not None, **{'pass': pc >= 0})
        out.update(a=a_, b=b_, c=c_, d=d_, passes=bool(a_['pass'] and b_['pass'] and c_['pass'] and d_['pass']))
        # 記述
        mhm = np.array([m in mh for m in mr]); s4m = np.array([m in sib400 for m in mr])
        out['describe'] = dict(
            a_star_is_rest_max=max(grid, key=lambda k: grid[k]['mean']) == str(a_star) and grid[str(a_star)]['mean'] > 0,
            d03=grid['0.3'], d07='未測 (格子は 0.2〜0.5、rules の grid)',
            stages_rest={st: round(float((Rr[st][arm(a_star)] - Rr[st]['base']).mean()), 5) for st in STAGES},
            mh=dict(n=int(mhm.sum()), mean=round(float(dR[mhm].mean()), 5), ci=boot_ci(dR[mhm])),
            nomh=dict(n=int((~mhm).sum()), mean=round(float(dR[~mhm].mean()), 5), ci=boot_ci(dR[~mhm])),
            a_wo_sib400=dict(n=int((~s4m).sum()), mean=round(float(dR[~s4m].mean()), 5), ci=boot_ci(dR[~s4m])))
        # p105-rule-amend: rest_1 (add の identity control で許容を足した lane) を除いた 781 分子の (a) (記述のみ)
        t1 = pd.read_parquet(os.path.join(RP, 's1/comp/rest_1/test.parquet'), columns=['molecule_id'])
        r1m = np.array([m in set(t1.molecule_id.astype(str)) for m in mr])
        assert r1m.sum() == 391, int(r1m.sum())
        out['describe']['a_wo_rest1'] = dict(n=int((~r1m).sum()), mean=round(float(dR[~r1m].mean()), 5), ci=boot_ci(dR[~r1m]),
                                             note='記述のみ (p105-rule-amend)、線にしない')
        # LB の中心 (段 1 の後に登録し直す) と帯
        c1t = 0.10 * float(dC.mean()) if dC is not None else 0.0
        mbt = W_MB * 0.5 * loo['mean']
        cen = {str(w): round(c1t + mbt + W_E * w * float(dR.mean()), 5) for w in (0.0, 0.25, 0.5)}
        out['lb'] = dict(center=cen['0.25'], center_by_e180_w=cen, c1_term=round(c1t, 5), mb_term=round(mbt, 5),
                         e180_term_unscaled=round(W_E * float(dR.mean()), 5), se_lb=round(sdR / np.sqrt(400), 5))
        res[line] = out
        print(f'[p105 judge] {line}', json.dumps(out, default=str), flush=True)
    # SE_churn: engine 1 が live の jnp_c1 の 2 run (PROP-104 T0・PROP-103 smoke) の分子ごとの差 → n 400
    ch = {}
    subs = {'t0': os.path.join(MAIN, 'processed/p104/t0/jnp_c1/kroot/kaggle/working/submission.csv'),
            'psmoke': os.path.join(MAIN, 'processed/p103/s3/psmoke/jnp_c1/kroot/kaggle/working/submission.csv'),
            's1': os.path.join(MAIN, 'processed/p105/s1/nb/jnp_c1/kroot/kaggle/working/submission.csv')}
    T = truth()
    rrs = {}
    for k, p in subs.items():
        s = pd.read_csv(p)
        R = S85.Ranker([(str(m), S85.toks(x)) for m, x in zip(s.molecule_id, s.smiles)], T)
        rrs[k] = {str(m): S85.rr(R.rank(str(m), S85.toks(x))[0]) for m, x in zip(s.molecule_id, s.smiles)}
    for a_, b_ in (('t0', 'psmoke'), ('s1', 't0'), ('s1', 'psmoke')):
        ms = sorted(set(rrs[a_]) & set(rrs[b_]))
        d = np.array([rrs[a_][m] - rrs[b_][m] for m in ms])
        ch[f'{a_}-{b_}'] = dict(n=len(ms), mean=round(float(d.mean()), 5), touched=int((d != 0).sum()), se400=round(float(d.std(ddof=1)) / np.sqrt(400), 5))
    se_ch = ch['t0-psmoke']['se400']
    for line in res:
        if 'lb' in res[line]:
            Lb = res[line]['lb']
            w = 1.96 * np.sqrt(Lb['se_lb'] ** 2 + se_ch ** 2 + 0.005 ** 2)
            Lb.update(se_churn=se_ch, tau=0.005, band=[round(Lb['center'] - w, 5), round(Lb['center'] + w, 5)])
    os.makedirs(os.path.join(EV, 'p105-s1-judge'), exist_ok=True)
    adds = {n: {k: v for k, v in json.load(open(os.path.join(RP, 'add', n, 'control.json'))).items() if k not in ('control', 'pkg')}
            for n in sorted(os.listdir(os.path.join(RP, 'add'))) if os.path.exists(os.path.join(RP, 'add', n, 'control.json'))}
    out = dict(rules_sha256=RULES_SHA, select_sha256=sha, amend_sha256=am[-1]['metric']['amend_sha256'], add_control=adds, lines=res, churn=ch,
               replay_check={line: {d: json.load(open(os.path.join(RP, d, 'meta.json')))['check'] for d in P['rest'] + ([P['c1']] if P['c1'] else [])}
                             for line, P in READ.items()})
    json.dump(out, open(os.path.join(EV, 'p105-s1-judge/judge.json'), 'w'), indent=1, ensure_ascii=False, default=str)
    print('[p105 judge] DONE', {l: r.get('passes') for l, r in res.items()}, flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['select', 'judge'], required=True)
    a = ap.parse_args()
    dict(select=stage_select, judge=stage_judge)[a.stage]()
