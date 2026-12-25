"""PROP-103 段 1 O5 (`p103-s1-rule` の群 O5): engine 2 の ranker (a) (pv) の学習行 rank_train.npz を自前 (scripts/p103_s1_o5rows.py の seed 0・1) にして学び直した腕の全段の再生 (.venv_fwd、rdkit 2025.3.6)。

型は scripts/p103_s1_replay6.py (O6) の写し。関数 (_ba・q_cells・ag_cells・_gl_ice・_merge_add) は p103_s1_replay から import する。
engine 1 の list (PROP-102 own3d_fix)・枠 (PCq)・τ′_Q は base_ag と同じ。替えるのは engine 2 の list と合意の表だけ
(scripts/p103_s1_e2o5.py の出力 data/processed/p103/e2o5/<arm>/e2k25/<panel>/):
  腕 base_ag = O1O2 の基準と同じ (合意の表 = data/processed/p103/e2ag/q)。identity: replay_o12 の保存物の base_ag と全段・全分子一致
  腕 o5s0 / o5s1 = I['ENG'] と合意の表を e2o5/<arm> に。GL/ICE は base_ag と同じ + この段の add (engine 2 の list の新しい候補の文字列)。
                   GL2 (p062 g01 の保存物) はこの段の add で GL を足した文字列を GL の点で埋める (replay38 と同じ扱い)
  腕 rep    = engine 2 の再走そのもの (床の list が e2ag q と違うときだけ、--with-rep)
  d_O5 = (Pc(o5s0 − base_ag) + Pc(o5s1 − base_ag)) / 2 (主、この段の前に固定)
add は「o5s0 ∪ o5s1 の候補 (cell 15 の ICE/GL の候補) のうち base_ag の候補に無い文字列」で、既存の点に無いものだけ。
  stage cands / gpu / replay (replay38 と同じ)
出力: data/processed/p103/replay_o5/{cands,add,replay}/<panel>/
usage:
  CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p103_s1_replay5.py --stage cands
  CUDA_VISIBLE_DEVICES=<gpu> CASMI_MEM_GB=0 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p103_s1_replay5.py --stage gpu
  CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p103_s1_replay5.py --stage replay --panel mb116
"""
import argparse, copy, json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
sys.path.insert(0, HERE)
import p103_s1_replay as R12  # noqa: E402

OUT = os.path.join(MAIN, 'processed/p103/replay_o5')
P103 = os.path.join(MAIN, 'processed/p103')
E2O = os.path.join(P103, 'e2o5')
R12P = os.path.join(P103, 'replay_o12/replay')
PANELS = ('e180_400', 'mb116')
NEW_ARMS = ['o5s0', 'o5s1']


def eng(arm, panel):
    E = json.load(open(os.path.join(E2O, arm, 'e2k25', panel, 'eng_lists.json')))
    assert len(E) > 0 and all(v.get('smiles') for v in E.values()), (arm, panel)
    return E


def gl_ice6(I, panel):
    import p071_replay as R
    GL3, ICE3, n = R12._gl_ice(I, panel, False)
    GL, ICE = copy.deepcopy(GL3), copy.deepcopy(ICE3)
    ad = os.path.join(OUT, 'add', panel)
    agl, aice = R._load_add(ad, 'gl'), R._load_add(ad, 'ice')
    n['gl_o5'] = R12._merge_add(GL, agl)
    n['ice_o5'] = R12._merge_add(ICE, aice)
    GL2 = copy.deepcopy(I['GL2'])
    k = 0
    for m, d in agl.items():
        tg = GL2.setdefault(m, {})
        for c, v in d.items():
            if c not in tg:
                tg[c] = v; k += 1
    n['gl2_o5'] = k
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
        PCq = json.load(open(os.path.join(R12.P102R, 'cands', panel, 'pc_q.json')))
        te = I['te']
        has_h = set(te[(te.adduct == '[M+H]+') & (te.ionization_mode == 'positive')].molecule_id.astype(str))
        GLk, ICEk, nadd = R12._gl_ice(I, panel, False)
        C0 = P85.ice_union(BA, PCq, I['ENG'], mids, I['ice_fuse'], form, G.LIB_TAU, G.TOPN)
        meta = dict(panel=panel, n_mol=len(mids), n_add=nadd, cand_base=sum(map(len, C0.values())), arms={})
        new_by_mol = {}
        for arm in NEW_ARMS:
            Ea = eng(arm, panel)
            C1 = P85.ice_union(BA, PCq, Ea, mids, I['ice_fuse'], form, G.LIB_TAU, G.TOPN)
            n_new = 0
            for m in mids:
                old = set(C0.get(m, []))
                new = [c for c in dict.fromkeys(C1.get(m, [])) if c not in old]
                n_new += len(new)
                new_by_mol.setdefault(m, {}).update(dict.fromkeys(new))
            meta['arms'][arm] = dict(
                eng_str_changed=sum(Ea[m]['smiles'] != (I['ENG'].get(m) or {}).get('smiles') for m in Ea),
                eng_keyset_changed=sum(set(Ea[m]['keys']) != set((I['ENG'].get(m) or {}).get('keys', [])) for m in Ea),
                eng_top1_key_changed=sum(Ea[m]['keys'][:1] != (I['ENG'].get(m) or {}).get('keys', [])[:1] for m in Ea),
                cand_arm=sum(map(len, C1.values())), cand_new_str=n_new,
                mol_cand_changed=sum(set(C0.get(m, [])) != set(C1.get(m, [])) for m in mids))
            assert meta['arms'][arm]['eng_str_changed'] > 0, f'{panel} {arm}: engine 2 の list が base と 1 分子も違わない (配線)'
        miss_gl, miss_ice = {}, {}
        for m, nd in new_by_mol.items():
            new = list(nd)
            g = [c for c in new if c not in (GLk.get(m) or {})]
            if g and m in has_h:
                miss_gl[m] = g
            gl_any = any(v is not None for v in (GLk.get(m) or {}).values())
            i = [c for c in new if c not in (ICEk.get(m) or {})]
            if i and not gl_any:
                miss_ice[m] = i
        meta.update(miss_gl_mol=len(miss_gl), miss_gl_cand=sum(map(len, miss_gl.values())),
                    miss_ice_mol=len(miss_ice), miss_ice_cand=sum(map(len, miss_ice.values())))
        od = os.path.join(OUT, 'cands', panel)
        os.makedirs(od, exist_ok=True)
        json.dump(dict(gl=miss_gl, ice=miss_ice), open(os.path.join(od, 'missing.json'), 'w'))
        json.dump(meta, open(os.path.join(od, 'cands_meta.json'), 'w'), indent=1)
        print('[p103 o5 cands]', json.dumps(meta, ensure_ascii=False), flush=True)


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
        BA = R12._ba(I, mids, panel)
        GL3, ICE3, GLo, ICEo, GL2o, n_add = gl_ice6(I, panel)
        V0 = pd.read_parquet(os.path.join(R12P, panel, 'p103_variants.parquet'))
        V0 = V0[V0.arm == 'base_ag']
        R0 = {v: dict(zip(g.molecule_id.astype(str), g.smiles.astype(str))) for v, g in V0.groupby('variant')}
        qc = R12.q_cells(P97.compose(c97, panel, raw, True))
        agn0 = R12.AGN
        try:
            R12.AGN = os.path.join(P103, 'e2ag'); c_base = R12.ag_cells(qc, panel, 'q')
            R12.AGN = E2O; c_new = {a: R12.ag_cells(qc, panel, a) for a in NEW_ARMS}
        finally:
            R12.AGN = agn0
        arms = {'base_ag': (c_base, dict(I, BASE=BA, PC=PCq, GL=GL3, ICE=ICE3))}
        for a in NEW_ARMS:
            arms[a] = (c_new[a], dict(I, BASE=BA, PC=PCq, GL=GLo, ICE=ICEo, ENG=eng(a, panel), GL2=GL2o))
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
            print(f'[p103 o5 replay] {panel} {arm} {meta["secs"]}s diff_vs_o12_base_ag {meta["diff_vs_o12_base_ag"]} '
                  f'gl2_missing {meta["gl2_missing_cand"]} xf {meta.get("xf")} p086 {meta["p086_health"].get("stats")}', flush=True)
            if arm == 'base_ag':
                assert not any(meta['diff_vs_o12_base_ag'].values()), f'identity: base_ag が replay_o12 の保存物と違う {meta["diff_vs_o12_base_ag"]}'
        moved = {a: sum(S[a]['post'][m] != S['base_ag']['post'][m] for m in mids) for a in arms if a != 'base_ag'}
        assert all(v > 0 for v in moved.values()), f'{panel}: 最終が base_ag と 1 分子も違わない腕がある (配線切れと区別できない) {moved}'
        pd.DataFrame(allrows, columns=['arm', 'variant', 'molecule_id', 'smiles']).to_parquet(os.path.join(od, 'p103_variants.parquet'), index=False)
        json.dump(dict(panel=panel, n_mol=len(mids), n_added=n_add, moved_post_vs_base_ag=moved, tau=[R12.TAU150, R12.TAU600],
                       arms=metas, secs=round(time.time() - t0, 1)), open(os.path.join(od, 'p103_meta.json'), 'w'), indent=1, default=str)
        print(f'[p103 o5 replay] {panel} ALL DONE moved_post {moved} {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['cands', 'gpu', 'replay'])
    ap.add_argument('--panel', action='append')
    ap.add_argument('--with-rep', action='store_true', help='床の list が e2ag q と違うとき、腕 rep も足す')
    a = ap.parse_args()
    if a.with_rep:
        NEW_ARMS.append('rep')
    ps = a.panel or list(PANELS)
    {'cands': stage_cands, 'gpu': stage_gpu, 'replay': stage_replay}[a.stage](ps)
