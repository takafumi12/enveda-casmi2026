"""PROP-096 段 2: 本線 p097 の上で、PubChem 経路の枠の z を AB → AB + Q にした全段の再生 (.venv_fwd、rdkit 2025.3.6)。

仕組みは PROP-085 (p085_replay の cands / gpu / replay) と PROP-097 (p097_replay.compose・p097_gl.inputs) の組み合わせ:
  stage cands : 枠の 25 本を scripts/p096_rmeter.py --arms AB,ABQ --out r2pc の出力 (pc・pc_fz・pc_keys・fz_top・S・top_pop・best_pool_fz) で
                作り直し、cell 15 の ICE/GL の候補 (engine 2 の 40 本 ∪ 枠) のうち保存物に GL / ICE の点が無い文字列を数える
                identity: AB の作り直しの枠・pc_fz が保存物 (p097 の inputs の PC) と全分子一致
  stage gpu   : 足りない GL ([M+H]+ の分子) / ICE (GL の無い分子) を GPU で付ける (p085 と同じ runner)
  stage replay: 腕 none = p097 の提出セル (identity: data/processed/p097/replay の腕 B と全段・全分子一致) と
                腕 Q = PC を AB + Q の枠に、GL/ICE を保存物 ∪ 足した点に、昇格の閾値 rel 150 → τ′_150 146.4936・REL_TH 600 → τ′_600 609.5675
                (`p096-prereg0`・`submission-p096-rule`、セルの文字列の置き換えと REL_TH の差し替え)
出力: data/processed/p096/replay/{cands,add,replay}/<panel>/
usage:
  CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p096_replay.py --stage cands
  CUDA_VISIBLE_DEVICES=$(scripts/gpu_pick.sh) CASMI_MEM_GB=0 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p096_replay.py --stage gpu
  CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p096_replay.py --stage replay
"""
import argparse, copy, json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
sys.path.insert(0, HERE)
OUT = os.path.join(MAIN, 'processed/p096/replay')
R2PC = os.path.join(MAIN, 'processed/p096/r2pc')
PANELS = ('e180_400', 'e180_rest1172', 'mb116')
TAU150, TAU600 = 146.4936, 609.5675      # submission-p096-rule (AB + Q の τ′、p096-r0 の採点)


def pc_abq(panel, I, form, lib_tau):
    """AB + Q の枠を保存物と同じ形に。AB の作り直しが保存物と一致することを確かめる (identity)。"""
    D = json.load(open(os.path.join(R2PC, f'{panel}.json')))['mol']
    PC, bad = {}, []
    for m in I['mids']:
        p0 = I['PC'].get(m)
        r = D.get(m)
        if p0 is None or r is None:
            assert p0 is None or not p0.get('pc'), (panel, m, 'R の出力に無い分子に枠がある')
            continue
        ab = r['arms']['AB']
        if ab.get('pc', []) != p0.get('pc', []) or (p0.get('pc') and max(abs(x - y) for x, y in zip(ab['pc_fz'], p0['pc_fz'])) > 1e-4):
            bad.append(m)
        q = r['arms']['ABQ']
        e = dict(pc=list(q.get('pc', [])), pc_fz=[float(x) for x in q.get('pc_fz', [])], pc_keys=list(q.get('pc_keys', [])),
                 fz_top=q.get('fz_top'), S=float(q.get('S', 0.0)), top_pop=float(q.get('top_pop', 0.0)),
                 best_pool_fz=float(q.get('best_pool_fz', float('nan'))), target=p0.get('target'))
        if e['pc'] and I['BASE'][m][2] < lib_tau:
            e['pc_form'] = [form(x) for x in e['pc']]
        PC[m] = e
    assert not bad, f'{panel}: AB の作り直しの枠が保存物と {len(bad)} 分子で違う {bad[:5]}'
    return PC


def q_cells(cells):
    """腕 Q のセル: 昇格の閾値 150 → τ′_150 (rel と健全性の _rel)。run_arm の assert 用に元の式を注記で 1 回残す。"""
    out, n = [], 0
    for c in cells:
        k = c.count('rel > 150.0') + c.count('_REL70_NEW, _REL70_OLD = 150.0')
        c2 = c.replace('(rel > 150.0)', f'(rel > {TAU150})').replace('_rel > 150.0', f'_rel > {TAU150}') \
              .replace('_REL70_NEW, _REL70_OLD = 150.0', f'_REL70_NEW, _REL70_OLD = {TAU150}')
        if k:
            c2 += '\n# [p096 腕 Q] 元の式 (rel > 150.0) は τ′_150 に置換\n'
        n += k
        out.append(c2)
    assert n >= 4, n
    return out


def stage_cands(panels):
    import pandas as pd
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
        PCq = pc_abq(panel, I, form, G.LIB_TAU)
        te = I['te']
        has_h = set(te[(te.adduct == '[M+H]+') & (te.ionization_mode == 'positive')].molecule_id.astype(str))
        C0 = P85.ice_union(I['BASE'], I['PC'], I['ENG'], mids, I['ice_fuse'], form, G.LIB_TAU, G.TOPN)
        C1 = P85.ice_union(I['BASE'], PCq, I['ENG'], mids, I['ice_fuse'], form, G.LIB_TAU, G.TOPN)
        GL, ICE = I['GL'], I['ICE']
        miss_gl, miss_ice = {}, {}
        for m in mids:
            new = [c for c in C1.get(m, []) if c not in set(C0.get(m, []))]
            g = [c for c in new if c not in (GL.get(m) or {})]
            if g and m in has_h:
                miss_gl[m] = g
            gl_any = any(v is not None for v in (GL.get(m) or {}).values())
            i = [c for c in new if c not in (ICE.get(m) or {})]
            if i and not gl_any:
                miss_ice[m] = i
        od = os.path.join(OUT, 'cands', panel)
        os.makedirs(od, exist_ok=True)
        meta = dict(panel=panel, n_mol=len(mids), n_pc_abq=len(PCq), identity_AB_pc='ok', cand_AB=sum(map(len, C0.values())),
                    cand_ABQ=sum(map(len, C1.values())), miss_gl_mol=len(miss_gl), miss_gl_cand=sum(map(len, miss_gl.values())),
                    miss_ice_mol=len(miss_ice), miss_ice_cand=sum(map(len, miss_ice.values())))
        json.dump(dict(gl=miss_gl, ice=miss_ice), open(os.path.join(od, 'missing.json'), 'w'))
        json.dump(PCq, open(os.path.join(od, 'pc_abq.json'), 'w'))
        json.dump(meta, open(os.path.join(od, 'cands_meta.json'), 'w'), indent=1)
        print('[p096 cands]', json.dumps(meta), flush=True)


def stage_gpu(panels):
    import pandas as pd
    import p070_gate0 as G
    import p071_replay as R
    _, ice_fuse, gl_fuse = R._mods()
    for panel in panels:
        wk = os.path.join(ROOT, G.PANELS[panel], G.WK)
        od = os.path.join(OUT, 'add', panel)
        os.makedirs(od, exist_ok=True)
        M = json.load(open(os.path.join(OUT, 'cands', panel, 'missing.json')))
        te = pd.read_parquet(os.path.join(ROOT, 'data/processed/p033/panels', panel, 'test.parquet'))
        te = te[te.molecule_id.astype(str).isin(set(M['gl']) | set(M['ice']))]
        res, t0 = {}, time.time()
        if M['gl']:
            items = ice_fuse.build_ice_input(te, M['gl'])
            items = [dict(it, spectra=[s for s in it['spectra'] if s.get('adduct') == '[M+H]+']) for it in items]
            items = [it for it in items if it['spectra']]
            out = gl_fuse.run_gl(os.path.join(G.ASSET, 'casmi26-glacier'), items, workdir=os.path.join(od, 'gl_add'), device='cuda',
                                 budget_s=1e6, site=os.path.join(wk, 'ice_site'), wheels=os.path.join(G.ASSET, 'casmi26-iceberg', 'wheels'))
            n = sum(len(v) for v in M['gl'].values()); got = sum(1 for d in out.values() for v in d.values() if v is not None)
            res['gl'] = dict(mols=len(items), cand=n, scored=got, secs=round(time.time() - t0, 1))
            assert got >= 0.9 * n, f'{panel}: GL の点が足りない {got}/{n}'
        t1 = time.time()
        if M['ice']:
            items = ice_fuse.build_ice_input(te, M['ice'])
            items = [it for it in items if it['spectra']]
            out = ice_fuse.run_ice(os.path.join(G.ASSET, 'casmi26-iceberg'), items, workdir=os.path.join(od, 'ice_add'), device='cuda',
                                   budget_s=1e6, site=os.path.join(wk, 'ice_site'))
            n = sum(len(it['cands']) for it in items); got = sum(1 for d in out.values() for v in d.values() if v is not None)
            res['ice'] = dict(mols=len(items), cand=n, scored=got, secs=round(time.time() - t1, 1))
        json.dump(res, open(os.path.join(od, 'gpu_meta.json'), 'w'), indent=1)
        print('[p096 gpu]', panel, res, flush=True)


def stage_replay(panels):
    import pandas as pd
    import rdkit
    assert rdkit.__version__ == '2025.03.6', rdkit.__version__
    import p070_gate0 as G
    import p071_replay as R
    import p079_replay as P79
    import p097_replay as P97
    from p097_gl import inputs
    c97 = P97.code_cells(P97.NB97)
    workers = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
    for panel in panels:
        t0 = time.time()
        od = os.path.join(OUT, 'replay', panel)
        assert not os.path.exists(os.path.join(od, 'p096_variants.parquet')), f'{od} に出力が既にある'
        os.makedirs(os.path.join(od, 'comp'), exist_ok=True)
        raw = os.path.join(MAIN, 'processed/p097/n1gl', panel, 'n1_gl_raw.json')
        I = inputs(panel, workers)
        mids = I['mids']
        pd.DataFrame({'molecule_id': mids, 'smiles': 'CCO'}).to_csv(os.path.join(od, 'comp', 'sample_submission.csv'), index=False)
        PCq = json.load(open(os.path.join(OUT, 'cands', panel, 'pc_abq.json')))
        GLa, ICEa = copy.deepcopy(I['GL']), copy.deepcopy(I['ICE'])
        n_add = {}
        for name, D in (('gl', GLa), ('ice', ICEa)):
            k = 0
            for m, d in R._load_add(os.path.join(OUT, 'add', panel), name).items():
                tg = D.setdefault(m, {})
                for c, v in d.items():
                    if c not in tg:
                        tg[c] = v; k += 1
            n_add[name] = k
        V = pd.read_parquet(os.path.join(MAIN, 'processed/p097/replay', panel, 'p097_variants.parquet'))
        V = V[V.arm == 'B']
        R0 = {v: dict(zip(g.molecule_id.astype(str), g.smiles.astype(str))) for v, g in V.groupby('variant')}
        base = P97.compose(c97, panel, raw, True)
        arms = {'none': (base, dict(I), G.REL_TH), 'Q': (q_cells(base), dict(I, PC=PCq, GL=GLa, ICE=ICEa), TAU600)}
        MI, allrows, metas, S = {}, [], {}, {}
        rel0 = G.REL_TH
        for arm, (cells, J, relth) in arms.items():
            G.REL_TH = relth
            try:
                rows, meta = P79.run_arm(panel, J, cells, arm, 1.0, False, set(), MI, od)
            finally:
                G.REL_TH = rel0
            L = open(os.path.join(od, f'exec_{arm}.log')).read()
            for h in ('[p070] HEALTH_OK', '[p086] HEALTH_OK', '[p097] HEALTH_OK'):
                assert h in L, f'{panel} {arm}: {h} が無い'
            meta['p097_health'] = json.load(open(os.path.join(od, 'p097_health.json')))
            allrows += rows
            S[arm] = {}
            for _, st, m, x in rows:
                S[arm].setdefault(st, {})[m] = x
            meta['diff_vs_p097_B'] = {st: sum(S[arm][st][m] != R0[st][m] for m in mids) for st in ('v4', 'c19', 'xf', 'post')}
            metas[arm] = meta
            print(f'[p096 replay] {panel} {arm} {meta["secs"]}s diff_vs_p097_B {meta["diff_vs_p097_B"]} gl2_missing {meta["gl2_missing_cand"]}',
                  flush=True)
        assert not any(metas['none']['diff_vs_p097_B'].values()), f'identity: none が p097 の腕 B と違う {metas["none"]["diff_vs_p097_B"]}'
        moved = sum(S['Q']['post'][m] != S['none']['post'][m] for m in mids)
        assert moved > 0, f'{panel}: 腕 Q で最終の 25 本が 1 分子も動かない (配線切れと区別できない)'
        pd.DataFrame(allrows, columns=['arm', 'variant', 'molecule_id', 'smiles']).to_parquet(os.path.join(od, 'p096_variants.parquet'), index=False)
        json.dump(dict(panel=panel, n_mol=len(mids), n_added=n_add, moved_post=moved, tau=[TAU150, TAU600], arms=metas,
                       secs=round(time.time() - t0, 1)), open(os.path.join(od, 'p096_meta.json'), 'w'), indent=1, default=str)
        print(f'[p096 replay] {panel} ALL DONE moved_post {moved} {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['cands', 'gpu', 'replay'])
    ap.add_argument('--panel', action='append')
    a = ap.parse_args()
    ps = a.panel or list(PANELS)
    {'cands': stage_cands, 'gpu': stage_gpu, 'replay': stage_replay}[a.stage](ps)
