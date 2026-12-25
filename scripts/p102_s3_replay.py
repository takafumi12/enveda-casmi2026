"""PROP-102 段 3 (`p102-s3-rule`): 全段の再生の腕 own3d_fix_q (主)・own3d_q・feD_fix_jh_q (記述) (.venv_fwd、rdkit 2025.3.6)。

engine 1 の list を scripts/p102_s3.py の ranker (data/processed/p102/lists/<ranker>) に替え、枠 z_Q・τ′_Q は p102-s0fix の own_d_q_fix と同じ
(pc_q.json を使い回す)。scripts/p102_fix_replay.py の腕を足した版で、出力先だけ別:
  stage cands : 各腕の BASE (p100_replay.arm_base)。cell 15 の ICE/GL の候補のうち、保存物 ∪ PROP-100 own-D ∪ p102-s0 ∪ p102-s0fix の add に
                点が無い文字列を 3 腕の和で数える → missing.json
  stage gpu   : 足りない GL / ICE を GPU で (p096_replay.stage_gpu、出力先 data/processed/p102/replay_s3/add)
  stage replay: 腕 none        = p097 の提出セル (identity: p097 の再生の腕 B と全段・全分子一致)
                腕 own_d_q_fix = p102-s0fix の主の腕 (identity: p102-s0fix の再生の保存物と全段・全分子一致、GL/ICE も s0fix と同じ)
                腕 own3d_fix_q (主)・own3d_q・feD_fix_jh_q (記述): GL/ICE = 上 + 段 3 の add
出力: data/processed/p102/replay_s3/{cands,add,replay}/<panel>/
usage:
  CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p102_s3_replay.py --stage cands
  CUDA_VISIBLE_DEVICES=<gpu> CASMI_MEM_GB=0 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p102_s3_replay.py --stage gpu
  CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p102_s3_replay.py --stage replay --panel mb116
"""
import argparse, copy, json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
sys.path.insert(0, HERE)
import p102_replay as PR  # noqa: E402
import p102_fix_replay as FR  # noqa: E402

OUT = os.path.join(MAIN, 'processed/p102/replay_s3')
FIXR = FR.OUT                                   # p102-s0fix の再生
P102 = FR.P102
PANELS = PR.PANELS
NEW = {'own3d_fix_q': 'own3d_fix', 'own3d_q': 'own3d', 'feD_fix_jh_q': 'feD_fix_jh'}   # 再生の腕 → ranker (lists/<ranker>)
MAIN_ARM = 'own3d_fix_q'
ARMS = ('none', 'own_d_q_fix') + tuple(NEW)


def _base(rk, panel, I, chem):
    import p100_replay as P100
    o = P100.OUT
    P100.OUT = P102
    try:
        return P100.arm_base(rk, panel, I, chem)
    finally:
        P100.OUT = o


def _gl_ice(I, panel, with_s3):
    import p071_replay as R
    GL, ICE = copy.deepcopy(I['GL']), copy.deepcopy(I['ICE'])
    n = {}
    srcs = [('p100', os.path.join(PR.P100R, 'add', panel)), ('p102s0', os.path.join(PR.OUT, 'add', panel)),
            ('fix', os.path.join(FIXR, 'add', panel))] + ([('s3', os.path.join(OUT, 'add', panel))] if with_s3 else [])
    for tag, d in srcs:
        n[f'gl_{tag}'] = PR._merge_add(GL, R._load_add(d, 'gl'))
        n[f'ice_{tag}'] = PR._merge_add(ICE, R._load_add(d, 'ice'))
    return GL, ICE, n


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
        chem, mids = I['chem'], I['mids']
        BA0 = json.load(open(os.path.join(FIXR, 'cands', panel, 'base_arm.json')))
        PCq = json.load(open(os.path.join(PR.OUT, 'cands', panel, 'pc_q.json')))
        te = I['te']
        has_h = set(te[(te.adduct == '[M+H]+') & (te.ionization_mode == 'positive')].molecule_id.astype(str))
        GLk, ICEk, nadd = _gl_ice(I, panel, False)
        miss_gl, miss_ice, meta = {}, {}, dict(panel=panel, n_mol=len(mids), n_add=nadd, arms={})
        od = os.path.join(OUT, 'cands', panel)
        os.makedirs(od, exist_ok=True)
        for arm, rk in NEW.items():
            BF, bmeta = _base(rk, panel, I, chem)
            moved = sum(list(BF[m][1]) != list(BA0[m][1]) for m in mids)
            assert moved > 0, f'{panel} {arm}: BASE が own_d_fix と 1 分子も違わない (配線)'
            C1 = P85.ice_union(BF, PCq, I['ENG'], mids, I['ice_fuse'], form, G.LIB_TAU, G.TOPN)
            ng = ni = 0
            for m in mids:
                new = list(dict.fromkeys(C1.get(m, [])))
                g = [c for c in new if c not in (GLk.get(m) or {})]
                if g and m in has_h:
                    s = miss_gl.setdefault(m, [])
                    s += [c for c in g if c not in s]; ng += len(g)
                gl_any = any(v is not None for v in (GLk.get(m) or {}).values())
                i = [c for c in new if c not in (ICEk.get(m) or {})]
                if i and not gl_any:
                    s = miss_ice.setdefault(m, [])
                    s += [c for c in i if c not in s]; ni += len(i)
            meta['arms'][arm] = dict(base_moved_vs_own_d_fix=moved, base_meta=bmeta, cand=sum(map(len, C1.values())), miss_gl_cand=ng, miss_ice_cand=ni)
            json.dump({m: list(v[:2]) for m, v in BF.items()}, open(os.path.join(od, f'base_arm_{arm}.json'), 'w'))
        meta.update(miss_gl_mol=len(miss_gl), miss_gl_cand=sum(map(len, miss_gl.values())),
                    miss_ice_mol=len(miss_ice), miss_ice_cand=sum(map(len, miss_ice.values())))
        json.dump(dict(gl=miss_gl, ice=miss_ice), open(os.path.join(od, 'missing.json'), 'w'))
        json.dump(meta, open(os.path.join(od, 'cands_meta.json'), 'w'), indent=1, default=str)
        print('[p102 s3 cands]', json.dumps({k: v for k, v in meta.items() if k != 'arms'}, ensure_ascii=False, default=str),
              {a: (v['base_moved_vs_own_d_fix'], v['miss_gl_cand'], v['miss_ice_cand']) for a, v in meta['arms'].items()}, flush=True)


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
        assert not os.path.exists(os.path.join(od, 'p102_variants.parquet')), f'{od} に出力が既にある'
        os.makedirs(os.path.join(od, 'comp'), exist_ok=True)
        raw = os.path.join(MAIN, 'processed/p097/n1gl', panel, 'n1_gl_raw.json')
        I = inputs(panel, workers)
        mids = I['mids']
        pd.DataFrame({'molecule_id': mids, 'smiles': 'CCO'}).to_csv(os.path.join(od, 'comp', 'sample_submission.csv'), index=False)
        PCq = json.load(open(os.path.join(PR.OUT, 'cands', panel, 'pc_q.json')))

        def ba(p):
            B0 = json.load(open(p))
            return {m: (list(B0[m][0]), list(B0[m][1]), float(I['BASE'][m][2]), [0.0] * len(B0[m][0]), [''] * len(B0[m][0])) for m in mids}
        GLf, ICEf, n_fix = _gl_ice(I, panel, False)          # p102-s0fix の own_d_q_fix と同じ GL/ICE
        GL3, ICE3, n_s3 = _gl_ice(I, panel, True)            # + 段 3 の add
        V = pd.read_parquet(os.path.join(MAIN, 'processed/p097/replay', panel, 'p097_variants.parquet'))
        V = V[V.arm == 'B']
        R0 = {v: dict(zip(g.molecule_id.astype(str), g.smiles.astype(str))) for v, g in V.groupby('variant')}
        V1 = pd.read_parquet(os.path.join(FIXR, 'replay', panel, 'p102_variants.parquet'))
        V1 = V1[V1.arm == 'own_d_q_fix']
        R1 = {v: dict(zip(g.molecule_id.astype(str), g.smiles.astype(str))) for v, g in V1.groupby('variant')}
        base = P97.compose(c97, panel, raw, True)
        qc = PR.q_cells(base)
        arms = {'none': (base, dict(I), G.REL_TH),
                'own_d_q_fix': (qc, dict(I, BASE=ba(os.path.join(FIXR, 'cands', panel, 'base_arm.json')), PC=PCq, GL=GLf, ICE=ICEf), PR.TAU600)}
        for arm in NEW:
            arms[arm] = (qc, dict(I, BASE=ba(os.path.join(OUT, 'cands', panel, f'base_arm_{arm}.json')), PC=PCq, GL=GL3, ICE=ICE3), PR.TAU600)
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
            meta['rel_th'] = relth
            allrows += rows
            S[arm] = {}
            for _, st, m, x in rows:
                S[arm].setdefault(st, {})[m] = x
            meta['diff_vs_p097_B'] = {st: sum(S[arm][st][m] != R0[st][m] for m in mids) for st in ('v4', 'c19', 'xf', 'post')}
            meta['diff_vs_s0fix'] = {st: sum(S[arm][st][m] != R1[st][m] for m in mids) for st in ('v4', 'c19', 'xf', 'post')}
            metas[arm] = meta
            print(f'[p102 s3 replay] {panel} {arm} {meta["secs"]}s diff_vs_p097_B {meta["diff_vs_p097_B"]} diff_vs_s0fix '
                  f'{meta["diff_vs_s0fix"]} gl2_missing {meta["gl2_missing_cand"]}', flush=True)
            if arm == 'none':
                assert not any(meta['diff_vs_p097_B'].values()), f'identity: none が p097 の腕 B と違う {meta["diff_vs_p097_B"]}'
            if arm == 'own_d_q_fix':
                assert not any(meta['diff_vs_s0fix'].values()), f'identity: own_d_q_fix が p102-s0fix と違う {meta["diff_vs_s0fix"]}'
        moved = {a: sum(S[a]['post'][m] != S['own_d_q_fix']['post'][m] for m in mids) for a in NEW}
        assert moved[MAIN_ARM] > 0, f'{panel}: 主の腕の最終が own_d_q_fix と 1 分子も違わない (配線切れと区別できない) {moved}'
        pd.DataFrame(allrows, columns=['arm', 'variant', 'molecule_id', 'smiles']).to_parquet(os.path.join(od, 'p102_variants.parquet'), index=False)
        json.dump(dict(panel=panel, n_mol=len(mids), n_added=dict(fix=n_fix, s3=n_s3), moved_post_vs_own_d_q_fix=moved, tau=[PR.TAU150, PR.TAU600],
                       arms=metas, secs=round(time.time() - t0, 1)), open(os.path.join(od, 'p102_meta.json'), 'w'), indent=1, default=str)
        print(f'[p102 s3 replay] {panel} ALL DONE moved_post {moved} {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['cands', 'gpu', 'replay'])
    ap.add_argument('--panel', action='append')
    a = ap.parse_args()
    ps = a.panel or list(PANELS)
    {'cands': stage_cands, 'gpu': stage_gpu, 'replay': stage_replay}[a.stage](ps)
