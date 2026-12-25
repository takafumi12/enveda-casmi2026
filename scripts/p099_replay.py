"""PROP-099 縮めた判定 (i): w の選択 → w* の枠で全段の再生 → 読む (規則 ledger `p099-s1-rule`)。

stage select : data/processed/p099/frame/<panel>.json から、E180 の偶 (crc32(molecule_id) % 2 == 0) の iso-MRR (1/iso 順位の平均) が最大の w を w*
               (同点は小さい w)。w* の枠を PROP-096 の r2pc の形 (腕 AB = w 0、ABQ = w*) で data/processed/p099/r2pc/<panel>.json に書く
stage cands / gpu : main の scripts/p096_replay.py の同名の段を、入出力の場所だけ p099 に替えて使う (足りない GL/ICE を数えて GPU で付ける)
stage replay : p096_replay.stage_replay と同じ全段の再生。違いは腕 Q のセルと昇格の閾値を変えないこと (S は msa を含めない点で取り直してある)
stage score  : E180 の奇と MB116 で (a) iso-MRR の差 (b) c15 の後の上位 5 本に正解がある分子数の差 (c) 枠の 25 本に正解がある分子数の差、
               (d) 最終 25 本の MRR の差 (記述) → experiments/evidence/p099-s1/i.json (.venv、公式 key)
usage:
  .venv/bin/python scripts/p099_replay.py --stage select
  CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p099_replay.py --stage cands
  CUDA_VISIBLE_DEVICES=$(scripts/gpu_pick.sh) CASMI_MEM_GB=0 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p099_replay.py --stage gpu
  CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p099_replay.py --stage replay --panel e180_400
  CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p099_replay.py --stage score
"""
import argparse, copy, json, os, sys, time, zlib

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
MAIN_ROOT = os.path.dirname(MAIN)
P99 = os.path.join(MAIN, 'processed/p099')
EV = os.path.join(ROOT, 'experiments/evidence/p099-s1')
PANELS = ('e180_400', 'e180_rest1172', 'mb116')
W = ('0.0', '0.05', '0.1', '0.2', '0.3', '0.5')
SUF = os.environ.get('P099_SUF', '')      # '_ens' = 平均の head (p099-ens-rule、w は 0.3 に固定して選び直さない)


def half(m):
    return zlib.crc32(str(m).encode()) % 2


def load_frame(panel):
    return json.load(open(os.path.join(P99, 'frame', f'{panel}{SUF}.json')))['mol']


def stage_select(_):
    import numpy as np
    F = {}
    for p in ('e180_400', 'e180_rest1172'):
        F.update(load_frame(p))
    sel = [m for m in F if half(m) == 0 and F[m].get('iso')]
    tab = {w: float(np.mean([1.0 / F[m]['iso'][w] for m in sel])) for w in W}
    best = max(tab.values())
    wstar = min((w for w in W if tab[w] == best), key=float) if not SUF else '0.3'
    os.makedirs(EV, exist_ok=True)
    out = dict(n_select=len(sel), iso_mrr_select=tab, w_star=wstar, w_star_is_zero=float(wstar) == 0.0, fixed=bool(SUF))
    json.dump(out, open(os.path.join(EV, f'i_select{SUF}.json'), 'w'), indent=1)
    print('[p099 select]', json.dumps(out), flush=True)
    os.makedirs(os.path.join(P99, 'r2pc' + SUF), exist_ok=True)
    for p in PANELS:
        D = load_frame(p)
        mol = {m: dict(arms=dict(AB=r['arms']['0.0'], ABQ=r['arms'][wstar])) for m, r in D.items() if r.get('arms')}
        json.dump(dict(meta=dict(w_star=wstar), mol=mol), open(os.path.join(P99, 'r2pc' + SUF, f'{p}.json'), 'w'))


def _p96():
    sys.path.insert(0, os.path.join(MAIN_ROOT, 'scripts'))
    import p096_replay as P96
    P96.R2PC = os.path.join(P99, 'r2pc' + SUF)
    P96.OUT = os.path.join(P99, 'replay' + SUF)
    return P96


def stage_replay(panels):
    import pandas as pd
    import rdkit
    assert rdkit.__version__ == '2025.03.6', rdkit.__version__
    P96 = _p96()
    import p070_gate0 as G
    import p071_replay as R
    import p079_replay as P79
    import p097_replay as P97
    from p097_gl import inputs
    c97 = P97.code_cells(P97.NB97)
    workers = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
    for panel in panels:
        t0 = time.time()
        od = os.path.join(P96.OUT, 'replay', panel)
        assert not os.path.exists(os.path.join(od, 'p099_variants.parquet')), f'{od} に出力が既にある'
        os.makedirs(os.path.join(od, 'comp'), exist_ok=True)
        raw = os.path.join(MAIN, 'processed/p097/n1gl', panel, 'n1_gl_raw.json')
        I = inputs(panel, workers)
        mids = I['mids']
        pd.DataFrame({'molecule_id': mids, 'smiles': 'CCO'}).to_csv(os.path.join(od, 'comp', 'sample_submission.csv'), index=False)
        PCq = json.load(open(os.path.join(P96.OUT, 'cands', panel, 'pc_abq.json')))
        GLa, ICEa = copy.deepcopy(I['GL']), copy.deepcopy(I['ICE'])
        n_add = {}
        for name, D in (('gl', GLa), ('ice', ICEa)):
            k = 0
            for m, d in R._load_add(os.path.join(P96.OUT, 'add', panel), name).items():
                tg = D.setdefault(m, {})
                for c, v in d.items():
                    if c not in tg:
                        tg[c] = v; k += 1
            n_add[name] = k
        V = pd.read_parquet(os.path.join(MAIN, 'processed/p097/replay', panel, 'p097_variants.parquet'))
        V = V[V.arm == 'B']
        R0 = {v: dict(zip(g.molecule_id.astype(str), g.smiles.astype(str))) for v, g in V.groupby('variant')}
        base = P97.compose(c97, panel, raw, True)
        arms = {'none': (base, dict(I)), 'Q': (base, dict(I, PC=PCq, GL=GLa, ICE=ICEa))}     # 閾値・セルは同じ
        MI, allrows, metas, S = {}, [], {}, {}
        for arm, (cells, J) in arms.items():
            rows, meta = P79.run_arm(panel, J, cells, arm, 1.0, False, set(), MI, od)
            L = open(os.path.join(od, f'exec_{arm}.log')).read()
            for h in ('[p070] HEALTH_OK', '[p086] HEALTH_OK', '[p097] HEALTH_OK'):
                assert h in L, f'{panel} {arm}: {h} が無い'
            allrows += rows
            S[arm] = {}
            for _, st, m, x in rows:
                S[arm].setdefault(st, {})[m] = x
            meta['diff_vs_p097_B'] = {st: sum(S[arm][st][m] != R0[st][m] for m in mids) for st in ('v4', 'c19', 'xf', 'post')}
            metas[arm] = meta
            print(f'[p099 replay] {panel} {arm} {meta["secs"]}s diff_vs_p097_B {meta["diff_vs_p097_B"]}', flush=True)
        assert not any(metas['none']['diff_vs_p097_B'].values()), f'identity: none が p097 の腕 B と違う {metas["none"]["diff_vs_p097_B"]}'
        moved = sum(S['Q']['post'][m] != S['none']['post'][m] for m in mids)
        moved_c15 = sum(S['Q']['pc_c15'][m] != S['none']['pc_c15'][m] for m in mids) if 'pc_c15' in S['Q'] else None
        pd.DataFrame(allrows, columns=['arm', 'variant', 'molecule_id', 'smiles']).to_parquet(os.path.join(od, 'p099_variants.parquet'), index=False)
        json.dump(dict(panel=panel, n_mol=len(mids), n_added=n_add, moved_post=moved, moved_pc_c15=moved_c15, arms=metas,
                       secs=round(time.time() - t0, 1)), open(os.path.join(od, 'p099_meta.json'), 'w'), indent=1, default=str)
        print(f'[p099 replay] {panel} ALL DONE moved_post {moved} moved_pc_c15 {moved_c15} {time.time() - t0:.0f}s', flush=True)


def stage_score(_):
    import numpy as np
    import pandas as pd
    sys.path.insert(0, HERE)
    import p085_score as S85
    S85.WORKERS = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
    TT = S85.truth_tables()
    sel = json.load(open(os.path.join(EV, f'i_select{SUF}.json')))
    ws = sel['w_star']
    res = dict(w_star=ws)
    if float(ws) == 0.0:
        res.update(pass_i=False, reason='w* = 0 (足さないが選ばれた)')
        json.dump(res, open(os.path.join(EV, f'i{SUF}.json'), 'w'), indent=1); print(json.dumps(res)); return
    for name, panels in (('E180_odd', ('e180_400', 'e180_rest1172')), ('MB116', ('mb116',))):
        F, L = {}, {k: {} for k in ('raw_AB', 'raw_Q', 'c15_none', 'c15_Q', 'post_none', 'post_Q')}
        for p in panels:
            F.update(load_frame(p))
            V = pd.read_parquet(os.path.join(P99, 'replay' + SUF, 'replay', p, 'p099_variants.parquet'))
            R2 = json.load(open(os.path.join(P99, 'r2pc' + SUF, f'{p}.json')))['mol']
            for (arm, var), g in V[V.variant.isin(['pc_c15', 'post'])].groupby(['arm', 'variant']):
                tag = ('c15_' if var == 'pc_c15' else 'post_') + arm
                for m, x in zip(g.molecule_id.astype(str), g.smiles.astype(str)):
                    L[tag][m] = S85.toks(x)
            for m in L['post_none']:
                r = R2.get(m)
                L['raw_AB'][m] = list(r['arms']['AB'].get('pc', [])) if r else []
                L['raw_Q'][m] = list(r['arms']['ABQ'].get('pc', [])) if r else []
        mids = sorted(m for m in L['post_none'] if name == 'MB116' or half(m) == 1)
        R = S85.Ranker([(m, L[e][m]) for e in L for m in mids], TT)
        rk = {e: np.array([(R.rank(m, L[e][m])[0] or 26) for m in mids], float) for e in L}
        iso0 = np.array([1.0 / F[m]['iso']['0.0'] if F.get(m, {}).get('iso') else 0.0 for m in mids])
        iso1 = np.array([1.0 / F[m]['iso'][ws] if F.get(m, {}).get('iso') else 0.0 for m in mids])
        rr = lambda r: np.where(r <= 25, 1 / r, 0.0)
        dpost = rr(rk['post_Q']) - rr(rk['post_none'])
        bs = np.random.default_rng(0).choice(len(dpost), (2000, len(dpost)))
        o = dict(n_mol=len(mids), n_iso=int(sum(1 for m in mids if F.get(m, {}).get('iso'))),
                 a_iso_mrr=dict(w0=round(float(iso0.mean()), 5), wstar=round(float(iso1.mean()), 5), delta=round(float((iso1 - iso0).mean()), 5),
                                up=int((iso1 > iso0).sum()), down=int((iso1 < iso0).sum())),
                 b_c15_top5=dict(none=int((rk['c15_none'] <= 5).sum()), Q=int((rk['c15_Q'] <= 5).sum()),
                                 delta=int((rk['c15_Q'] <= 5).sum() - (rk['c15_none'] <= 5).sum()),
                                 only_none=int(((rk['c15_none'] <= 5) & (rk['c15_Q'] > 5)).sum()), only_Q=int(((rk['c15_Q'] <= 5) & (rk['c15_none'] > 5)).sum())),
                 c_frame25=dict(AB=int((rk['raw_AB'] <= 25).sum()), Q=int((rk['raw_Q'] <= 25).sum()),
                                delta=int((rk['raw_Q'] <= 25).sum() - (rk['raw_AB'] <= 25).sum())),
                 d_post_mrr=dict(none=round(float(rr(rk['post_none']).mean()), 5), Q=round(float(rr(rk['post_Q']).mean()), 5),
                                 delta=round(float(dpost.mean()), 5), ci95=[round(float(np.percentile(dpost[bs].mean(1), q)), 5) for q in (2.5, 97.5)],
                                 up=int((dpost > 0).sum()), down=int((dpost < 0).sum())),
                 c15_mrr=dict(none=round(float(rr(rk['c15_none']).mean()), 5), Q=round(float(rr(rk['c15_Q']).mean()), 5)))
        o['passed'] = bool(o['a_iso_mrr']['delta'] >= 0 and o['b_c15_top5']['delta'] >= 0 and o['c_frame25']['delta'] >= 0)
        res[name] = o
    res['pass_i'] = bool(res['E180_odd']['passed'] and res['MB116']['passed'])
    json.dump(res, open(os.path.join(EV, f'i{SUF}.json'), 'w'), indent=1)
    print(json.dumps(res, indent=1), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['select', 'cands', 'gpu', 'replay', 'score'])
    ap.add_argument('--panel', action='append')
    a = ap.parse_args()
    ps = a.panel or list(PANELS)
    if a.stage == 'select':
        stage_select(ps)
    elif a.stage in ('cands', 'gpu'):
        P96 = _p96()
        {'cands': P96.stage_cands, 'gpu': P96.stage_gpu}[a.stage](ps)
    elif a.stage == 'replay':
        stage_replay(ps)
    else:
        stage_score(ps)
