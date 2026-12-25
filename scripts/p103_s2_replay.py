"""PROP-103 段 2 腕 P1: engine 1 の list と枠の窓の pool を pool_v1 に替えた腕の全段の再生 (.venv_fwd、rdkit 2025.3.6)。

型は scripts/p103_s1_replay5.py (関数 q_cells・ag_cells・_merge_add・pc_o12 は p103_s1_replay から import)。
  腕 base_ag = O1O2 の基準と同じ (engine 1 = PROP-102 own3d_fix・枠 = PCq・合意の表 = data/processed/p103/e2ag/q)。
               identity: replay_o12 の保存物の base_ag と全段・全分子一致
  腕 p1      = engine 1 の BASE を P1 の list (data/processed/p103/s2/p1/lists/<panel>.json、p100_replay.arm_base で同じ形に)、
               枠 PC を data/processed/p103/s2/r2pc_p1 の Q 腕 (窓の pool = tables_v1/pool、pctier・知名度は base)、
               合意の表を data/processed/p103/e2ag/p1 に。engine 2 の list・τ′_Q は base のまま (群の isolation、p103-s2-rule)。
               GL/ICE は base_ag と同じ + この段の add、GL2 は add の GL で埋める (replay5 と同じ扱い)
  Pc(p1 − base_ag) は記述 (線は P2 の 2 本の平均、p103-s2-rule)
  stage cands : p1 の cell 15 の ICE/GL の候補のうち base_ag の候補に無く、既存の add に点が無い文字列 → missing.json
  stage gpu   : 足りない GL / ICE を GPU で (p096_replay.stage_gpu、出力先 data/processed/p103/s2/replay_p1/add)
  stage replay: 2 腕 (上)
出力: data/processed/p103/s2/replay_p1/{cands,add,replay}/<panel>/
usage:
  CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p103_s2_replay.py --stage cands
  CUDA_VISIBLE_DEVICES=<gpu> CASMI_MEM_GB=0 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p103_s2_replay.py --stage gpu
  CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p103_s2_replay.py --stage replay --panel mb116
"""
import argparse, copy, json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
sys.path.insert(0, HERE)
import p103_s1_replay as R12  # noqa: E402

P103 = os.path.join(MAIN, 'processed/p103')
S2 = os.path.join(P103, 's2')
OUT = os.path.join(S2, 'replay_p1')
R2P1 = os.path.join(S2, 'r2pc_p1')
# 腕 → engine 1 の list の dir。PROP-103 段 2 P2: env P103_RARMS='p2s11=<dir>,p2s12=<dir>'・P103_ROUT=<出力の根> で複数の腕を 1 回で
# (枠 = r2pc_p1・合意の表 = e2ag/p1 は P1 と同じ: 枠は D・ranker に依らない。GL/ICE の add は全腕の和を 1 つの add に)
ARML = {'p1': os.path.join(S2, 'p1', 'lists')}
if os.environ.get('P103_RARMS'):
    ARML = dict(x.split('=', 1) for x in os.environ['P103_RARMS'].split(','))
    assert ARML and 'base_ag' not in ARML and all(os.path.isdir(v) for v in ARML.values()), ARML
    OUT = os.path.realpath(os.environ['P103_ROUT'])
LROOT = os.path.join(OUT, 'lroot')          # arm_base が読む形 lroot/lists/<腕>/<panel>.json (list の dir への symlink)
R12P = os.path.join(P103, 'replay_o12/replay')
PANELS = ('e180_400', 'mb116')


def base_p1(I, panel, arm='p1'):
    import p100_replay as P100
    d = os.path.join(LROOT, 'lists')
    os.makedirs(d, exist_ok=True)
    ln = os.path.join(d, arm)
    if not os.path.islink(ln):
        os.symlink(ARML[arm], ln)
    assert os.path.realpath(ln) == os.path.realpath(ARML[arm]), (ln, ARML[arm])
    o = P100.OUT
    P100.OUT = LROOT
    try:
        B, meta = P100.arm_base(arm, panel, I, I['chem'])
    finally:
        P100.OUT = o
    return B, meta


def pc_p1(panel, I, form, lib_tau):
    r0 = R12.R2O
    R12.R2O = R2P1
    try:
        return R12.pc_o12(panel, I, form, lib_tau)
    finally:
        R12.R2O = r0


def gl_ice(I, panel):
    import p071_replay as R
    GL3, ICE3, n = R12._gl_ice(I, panel, False)
    GL, ICE = copy.deepcopy(GL3), copy.deepcopy(ICE3)
    ad = os.path.join(OUT, 'add', panel)
    agl, aice = R._load_add(ad, 'gl'), R._load_add(ad, 'ice')
    n['gl_p1'] = R12._merge_add(GL, agl)
    n['ice_p1'] = R12._merge_add(ICE, aice)
    GL2 = copy.deepcopy(I['GL2'])
    k = 0
    for m, d in agl.items():
        tg = GL2.setdefault(m, {})
        for c, v in d.items():
            if c not in tg:
                tg[c] = v; k += 1
    n['gl2_p1'] = k
    return GL3, ICE3, GL, ICE, GL2, n


def stage_cands(panels):
    import rdkit
    assert rdkit.__version__ == '2025.03.6', rdkit.__version__
    import p070_gate0 as G
    import p085_replay as P85
    from p097_gl import inputs
    form = P85._form_fn()
    workers = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
    for panel in panels:
        I = inputs(panel, workers)
        mids = I['mids']
        BA = R12._ba(I, mids, panel)
        BPs = {arm: base_p1(I, panel, arm) for arm in ARML}
        PCq = json.load(open(os.path.join(R12.P102R, 'cands', panel, 'pc_q.json')))
        PCp = pc_p1(panel, I, form, G.LIB_TAU)
        te = I['te']
        has_h = set(te[(te.adduct == '[M+H]+') & (te.ionization_mode == 'positive')].molecule_id.astype(str))
        GLk, ICEk, nadd = R12._gl_ice(I, panel, False)
        C0 = P85.ice_union(BA, PCq, I['ENG'], mids, I['ice_fuse'], form, G.LIB_TAU, G.TOPN)
        C1s = {arm: P85.ice_union(BP, PCp, I['ENG'], mids, I['ice_fuse'], form, G.LIB_TAU, G.TOPN) for arm, (BP, _) in BPs.items()}
        miss_gl, miss_ice = {}, {}
        for m in mids:
            old = set(C0.get(m, []))
            new = list(dict.fromkeys(c for C1 in C1s.values() for c in C1.get(m, []) if c not in old))
            g = [c for c in new if c not in (GLk.get(m) or {})]
            if g and m in has_h:
                miss_gl[m] = g
            gl_any = any(v is not None for v in (GLk.get(m) or {}).values())
            i = [c for c in new if c not in (ICEk.get(m) or {})]
            if i and not gl_any:
                miss_ice[m] = i
        a1 = next(iter(ARML))
        BP, bmeta = BPs[a1]
        C1 = C1s[a1]
        kq = {m: set(PCq[m].get('pc_keys', [])) for m in PCq}
        kp = {m: set(PCp[m].get('pc_keys', [])) for m in PCp}
        meta = dict(panel=panel, n_mol=len(mids), n_add=nadd, base_meta=bmeta,
                    base_keyseq_changed=sum(list(BP[m][1]) != list(BA[m][1]) for m in mids),
                    base_keyset_changed=sum(set(BP[m][1]) != set(BA[m][1]) for m in mids),
                    n_pc_p1=len(PCp), n_pc_p1_list=sum(1 for v in PCp.values() if v['pc']),
                    pc_str_changed_vs_q=sum(PCp[m]['pc'] != (PCq.get(m) or {}).get('pc', []) for m in PCp),
                    pc_keyset_changed_vs_q=sum(kp[m] != kq.get(m, set()) for m in kp),
                    pc_top1_key_changed_vs_q=sum(PCp[m]['pc_keys'][:1] != (PCq.get(m) or {}).get('pc_keys', [])[:1] for m in PCp),
                    pc_mol_only_q=sorted(set(m for m in PCq if PCq[m].get('pc')) - set(m for m in PCp if PCp[m]['pc'])),
                    pc_mol_only_p1=sorted(set(m for m in PCp if PCp[m]['pc']) - set(m for m in PCq if PCq[m].get('pc'))),
                    cand_base=sum(map(len, C0.values())), cand_p1=sum(map(len, C1.values())),
                    mol_cand_changed=sum(set(C0.get(m, [])) != set(C1.get(m, [])) for m in mids),
                    miss_gl_mol=len(miss_gl), miss_gl_cand=sum(map(len, miss_gl.values())),
                    miss_ice_mol=len(miss_ice), miss_ice_cand=sum(map(len, miss_ice.values())))
        meta['arms'] = {arm: dict(base_meta=bm, base_keyseq_changed=sum(list(B_[m][1]) != list(BA[m][1]) for m in mids),
                                  base_keyset_changed=sum(set(B_[m][1]) != set(BA[m][1]) for m in mids),
                                  cand=sum(map(len, C1s[arm].values())),
                                  mol_cand_changed=sum(set(C0.get(m, [])) != set(C1s[arm].get(m, [])) for m in mids))
                        for arm, (B_, bm) in BPs.items()}
        for arm, v in meta['arms'].items():
            assert v['base_keyseq_changed'] > 0, f'{panel}: {arm} の BASE が base と 1 分子も違わない (配線)'
        od = os.path.join(OUT, 'cands', panel)
        os.makedirs(od, exist_ok=True)
        json.dump(dict(gl=miss_gl, ice=miss_ice), open(os.path.join(od, 'missing.json'), 'w'))
        json.dump(PCp, open(os.path.join(od, 'pc_p1.json'), 'w'))
        for arm, (B_, _) in BPs.items():
            json.dump({m: list(v[:2]) for m, v in B_.items()}, open(os.path.join(od, f'base_arm_{arm}.json'), 'w'))
        json.dump(meta, open(os.path.join(od, 'cands_meta.json'), 'w'), indent=1)
        print('[p103 s2 p1 cands]', json.dumps(meta, ensure_ascii=False)[:1500], flush=True)


def stage_gpu(panels):
    import p096_replay as P96
    P96.OUT = OUT
    P96.stage_gpu(panels)


def stage_replay(panels):
    import pandas as pd
    import rdkit
    assert rdkit.__version__ == '2025.03.6', rdkit.__version__
    import p070_gate0 as G
    import p079_replay as P79
    import p097_replay as P97
    from p097_gl import inputs
    c97 = P97.code_cells(P97.NB97)
    workers = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
    for panel in panels:
        t0 = time.time()
        od = os.path.join(OUT, 'replay', panel)
        assert not os.path.exists(os.path.join(od, 'p103_variants.parquet')), f'{od} に出力が既にある'
        os.makedirs(os.path.join(od, 'comp'), exist_ok=True)
        raw = os.path.join(MAIN, 'processed/p097/n1gl', panel, 'n1_gl_raw.json')
        I = inputs(panel, workers)
        mids = I['mids']
        pd.DataFrame({'molecule_id': mids, 'smiles': 'CCO'}).to_csv(os.path.join(od, 'comp', 'sample_submission.csv'), index=False)
        PCq = json.load(open(os.path.join(R12.P102R, 'cands', panel, 'pc_q.json')))
        PCp = json.load(open(os.path.join(OUT, 'cands', panel, 'pc_p1.json')))
        BA = R12._ba(I, mids, panel)
        BPs = {arm: base_p1(I, panel, arm)[0] for arm in ARML}
        GL3, ICE3, GLp, ICEp, GL2p, n_add = gl_ice(I, panel)
        V0 = pd.read_parquet(os.path.join(R12P, panel, 'p103_variants.parquet'))
        V0 = V0[V0.arm == 'base_ag']
        R0 = {v: dict(zip(g.molecule_id.astype(str), g.smiles.astype(str))) for v, g in V0.groupby('variant')}
        qc = R12.q_cells(P97.compose(c97, panel, raw, True))
        agn0 = R12.AGN
        try:
            R12.AGN = os.path.join(P103, 'e2ag')
            c_base, c_p1 = R12.ag_cells(qc, panel, 'q'), R12.ag_cells(qc, panel, 'p1')
        finally:
            R12.AGN = agn0
        arms = {'base_ag': (c_base, dict(I, BASE=BA, PC=PCq, GL=GL3, ICE=ICE3))}
        for arm, BP in BPs.items():
            arms[arm] = (c_p1, dict(I, BASE=BP, PC=PCp, GL=GLp, ICE=ICEp, GL2=GL2p))
        MI, allrows, metas, S = {}, [], {}, {}
        rel0 = G.REL_TH
        for arm, (cells, J) in arms.items():
            G.REL_TH = R12.TAU600
            try:
                rows, meta = P79.run_arm(panel, J, cells, arm, 1.0, False, set(), MI, od)
            finally:
                G.REL_TH = rel0
            L = open(os.path.join(od, f'exec_{arm}.log')).read()
            for h in ('[p070] HEALTH_OK', '[p086] HEALTH_OK', '[p097] HEALTH_OK'):
                assert h in L, f'{panel} {arm}: {h} が無い'
            meta['p097_health'] = json.load(open(os.path.join(od, 'p097_health.json')))
            meta['p086_health'] = json.load(open(os.path.join(od, 'p086_health.json')))
            allrows += rows
            S[arm] = {}
            for _, st, m, x in rows:
                S[arm].setdefault(st, {})[m] = x
            meta['diff_vs_o12_base_ag'] = {st: sum(S[arm][st][m] != R0[st][m] for m in mids) for st in ('v4', 'c19', 'xf', 'post')}
            metas[arm] = meta
            print(f'[p103 s2 p1 replay] {panel} {arm} {meta["secs"]}s diff_vs_o12_base_ag {meta["diff_vs_o12_base_ag"]} '
                  f'gl2_missing {meta["gl2_missing_cand"]} xf {meta.get("xf")} p086 {meta["p086_health"].get("stats")}', flush=True)
            if arm == 'base_ag':
                assert not any(meta['diff_vs_o12_base_ag'].values()), f'identity: base_ag が replay_o12 の保存物と違う {meta["diff_vs_o12_base_ag"]}'
        moved = {a: sum(S[a]['post'][m] != S['base_ag']['post'][m] for m in mids) for a in arms if a != 'base_ag'}
        assert all(v > 0 for v in moved.values()), f'{panel}: 最終が base_ag と 1 分子も違わない (配線切れと区別できない) {moved}'
        pd.DataFrame(allrows, columns=['arm', 'variant', 'molecule_id', 'smiles']).to_parquet(os.path.join(od, 'p103_variants.parquet'), index=False)
        json.dump(dict(panel=panel, n_mol=len(mids), n_added=n_add, moved_post_vs_base_ag=moved, tau=[R12.TAU150, R12.TAU600],
                       arms=metas, secs=round(time.time() - t0, 1)), open(os.path.join(od, 'p103_meta.json'), 'w'), indent=1, default=str)
        print(f'[p103 s2 p1 replay] {panel} ALL DONE moved_post {moved} {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['cands', 'gpu', 'replay'])
    ap.add_argument('--panel', action='append')
    a = ap.parse_args()
    ps = a.panel or list(PANELS)
    {'cands': stage_cands, 'gpu': stage_gpu, 'replay': stage_replay}[a.stage](ps)
