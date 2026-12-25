"""PROP-103 段 1 O3O8 (`p103-s1-rule` の群 O3O8): engine 2 の pool の COCONUT bank・BIO・PCL を自前に替えた腕の全段の再生 (.venv_fwd、rdkit 2025.3.6)。

型は scripts/p103_s1_replay.py (O1O2)。関数 (_ba・q_cells・ag_cells・_gl_ice) はそこから import する (同じ PROP の worktree の script)。
engine 1 の list (PROP-102 own3d_fix)・枠 (PCq = PROP-102 の Q)・τ′_Q は base_ag と同じ。替えるのは engine 2 だけ:
  腕 base_ag     = O1O2 の基準と同じ (合意の表 = data/processed/p103/e2ag/q)。identity: replay_o12 の保存物の base_ag と全段・全分子一致
  腕 o38         = I['ENG'] を data/processed/p103/e2pool/o38/e2k25/<panel>/eng_lists.json に、合意の表をその p086_agree.json に。
                   GL/ICE は base_ag と同じ + この段の add (engine 2 の list の文字列が変わる分 = 立体の表記の別の版など)。
                   2 回目の GL (GL2、p062 g01 の保存物で、無い候補は None = XF を動かさない側) も、この段の add で GL を足した文字列を
                   その GL の点で埋める (GL2 と GL は同じ文字列で 93% が一致・最大差 0.005 を mb116 で確認、表記の差の偽の損を避ける)
  腕 o38_g2none  = o38 から GL2 の埋めを外したもの (記述: 埋めの効き)
  d_O38 = Pc(o38 − base_ag) (主、この段の前に固定)
add は「o38 の候補 (cell 15 の ICE/GL の候補) のうち base_ag の候補に無い文字列」で、既存の点に無いものだけ
(base_ag の候補で点の無いものを o38 だけで埋めない = 腕の間の情報の差を作らない)。
  stage cands : 上の missing.json
  stage gpu   : 足りない GL / ICE を GPU で (p096_replay.stage_gpu、出力先 data/processed/p103/replay_o38/add)
  stage replay: 3 腕
出力: data/processed/p103/replay_o38/{cands,add,replay}/<panel>/
usage:
  CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p103_s1_replay38.py --stage cands
  CUDA_VISIBLE_DEVICES=<gpu> CASMI_MEM_GB=0 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p103_s1_replay38.py --stage gpu
  CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p103_s1_replay38.py --stage replay --panel mb116
"""
import argparse, copy, json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
sys.path.insert(0, HERE)
import p103_s1_replay as R12  # noqa: E402

OUT = os.path.join(MAIN, 'processed/p103/replay_o38')
P103 = os.path.join(MAIN, 'processed/p103')
E2P = os.path.join(P103, 'e2pool')                  # engine 2 の再走 (腕 o38)
R12P = os.path.join(P103, 'replay_o12/replay')      # O1O2 の再生の保存物 (base_ag の identity)
PANELS = ('e180_400', 'mb116')
ARMS = ('base_ag', 'o38', 'o38_g2none')


def eng38(panel):
    E = json.load(open(os.path.join(E2P, 'o38/e2k25', panel, 'eng_lists.json')))
    assert len(E) > 0 and all(v.get('smiles') for v in E.values()), panel
    return E


def gl_ice38(I, panel):
    import p071_replay as R
    GL3, ICE3, n = R12._gl_ice(I, panel, False)
    GL, ICE = copy.deepcopy(GL3), copy.deepcopy(ICE3)
    ad = os.path.join(OUT, 'add', panel)
    agl, aice = R._load_add(ad, 'gl'), R._load_add(ad, 'ice')
    n['gl_o38'] = R12._merge_add(GL, agl)
    n['ice_o38'] = R12._merge_add(ICE, aice)
    GL2 = copy.deepcopy(I['GL2'])
    k = 0
    for m, d in agl.items():
        tg = GL2.setdefault(m, {})
        for c, v in d.items():
            if c not in tg:
                tg[c] = v; k += 1
    n['gl2_o38'] = k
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
        E38 = eng38(panel)
        te = I['te']
        has_h = set(te[(te.adduct == '[M+H]+') & (te.ionization_mode == 'positive')].molecule_id.astype(str))
        GLk, ICEk, nadd = R12._gl_ice(I, panel, False)
        C0 = P85.ice_union(BA, PCq, I['ENG'], mids, I['ice_fuse'], form, G.LIB_TAU, G.TOPN)
        C1 = P85.ice_union(BA, PCq, E38, mids, I['ice_fuse'], form, G.LIB_TAU, G.TOPN)
        miss_gl, miss_ice, n_new = {}, {}, 0
        for m in mids:
            old = set(C0.get(m, []))
            new = [c for c in dict.fromkeys(C1.get(m, [])) if c not in old]
            n_new += len(new)
            g = [c for c in new if c not in (GLk.get(m) or {})]
            if g and m in has_h:
                miss_gl[m] = g
            gl_any = any(v is not None for v in (GLk.get(m) or {}).values())
            i = [c for c in new if c not in (ICEk.get(m) or {})]
            if i and not gl_any:
                miss_ice[m] = i
        meta = dict(panel=panel, n_mol=len(mids), n_add=nadd,
                    eng_str_changed=sum(E38[m]['smiles'] != (I['ENG'].get(m) or {}).get('smiles') for m in E38),
                    eng_keyset_changed=sum(set(E38[m]['keys']) != set((I['ENG'].get(m) or {}).get('keys', [])) for m in E38),
                    eng_top1_key_changed=sum(E38[m]['keys'][:1] != (I['ENG'].get(m) or {}).get('keys', [])[:1] for m in E38),
                    cand_base=sum(map(len, C0.values())), cand_o38=sum(map(len, C1.values())), cand_new_str=n_new,
                    mol_cand_changed=sum(set(C0.get(m, [])) != set(C1.get(m, [])) for m in mids),
                    miss_gl_mol=len(miss_gl), miss_gl_cand=sum(map(len, miss_gl.values())),
                    miss_ice_mol=len(miss_ice), miss_ice_cand=sum(map(len, miss_ice.values())))
        assert meta['eng_str_changed'] > 0, f'{panel}: engine 2 の list が base と 1 分子も違わない (配線)'
        od = os.path.join(OUT, 'cands', panel)
        os.makedirs(od, exist_ok=True)
        json.dump(dict(gl=miss_gl, ice=miss_ice), open(os.path.join(od, 'missing.json'), 'w'))
        json.dump(meta, open(os.path.join(od, 'cands_meta.json'), 'w'), indent=1)
        print('[p103 o38 cands]', json.dumps(meta, ensure_ascii=False), flush=True)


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
        GL3, ICE3, GLo, ICEo, GL2o, n_add = gl_ice38(I, panel)
        E38 = eng38(panel)
        V0 = pd.read_parquet(os.path.join(R12P, panel, 'p103_variants.parquet'))
        V0 = V0[V0.arm == 'base_ag']
        R0 = {v: dict(zip(g.molecule_id.astype(str), g.smiles.astype(str))) for v, g in V0.groupby('variant')}
        qc = R12.q_cells(P97.compose(c97, panel, raw, True))
        agn0 = R12.AGN
        try:
            R12.AGN = os.path.join(P103, 'e2ag'); c_base = R12.ag_cells(qc, panel, 'q')
            R12.AGN = E2P; c_o38 = R12.ag_cells(qc, panel, 'o38')
        finally:
            R12.AGN = agn0
        arms = {'base_ag': (c_base, dict(I, BASE=BA, PC=PCq, GL=GL3, ICE=ICE3)),
                'o38': (c_o38, dict(I, BASE=BA, PC=PCq, GL=GLo, ICE=ICEo, ENG=E38, GL2=GL2o)),
                'o38_g2none': (c_o38, dict(I, BASE=BA, PC=PCq, GL=GLo, ICE=ICEo, ENG=E38))}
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
            print(f'[p103 o38 replay] {panel} {arm} {meta["secs"]}s diff_vs_o12_base_ag {meta["diff_vs_o12_base_ag"]} '
                  f'gl2_missing {meta["gl2_missing_cand"]} xf {meta.get("xf")} p086 {meta["p086_health"].get("stats")}', flush=True)
            if arm == 'base_ag':
                assert not any(meta['diff_vs_o12_base_ag'].values()), f'identity: base_ag が replay_o12 の保存物と違う {meta["diff_vs_o12_base_ag"]}'
        moved = {a: sum(S[a]['post'][m] != S['base_ag']['post'][m] for m in mids) for a in ARMS if a != 'base_ag'}
        assert moved['o38'] > 0, f'{panel}: o38 の最終が base_ag と 1 分子も違わない (配線切れと区別できない) {moved}'
        pd.DataFrame(allrows, columns=['arm', 'variant', 'molecule_id', 'smiles']).to_parquet(os.path.join(od, 'p103_variants.parquet'), index=False)
        json.dump(dict(panel=panel, n_mol=len(mids), n_added=n_add, moved_post_vs_base_ag=moved, tau=[R12.TAU150, R12.TAU600],
                       arms=metas, secs=round(time.time() - t0, 1)), open(os.path.join(od, 'p103_meta.json'), 'w'), indent=1, default=str)
        print(f'[p103 o38 replay] {panel} ALL DONE moved_post {moved} {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['cands', 'gpu', 'replay'])
    ap.add_argument('--panel', action='append')
    a = ap.parse_args()
    ps = a.panel or list(PANELS)
    {'cands': stage_cands, 'gpu': stage_gpu, 'replay': stage_replay}[a.stage](ps)
