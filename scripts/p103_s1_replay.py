"""PROP-103 段 1 O1O2 (`p103-s1-rule` の群 O1O2): 枠の pctier・知名度を自前に替えた腕の全段の再生 (.venv_fwd、rdkit 2025.3.6)。

型は PROP-102 段 3 の再生 (prop/102-e1-own:scripts/p102_s3_replay.py)。使う関数 (pc_q・q_cells・_merge_add・_gl_ice) は import せず写した。
engine 1 の list は PROP-102 の own3d_fix (data/processed/p102/replay_s3/cands/<panel>/base_arm_own3d_fix_q.json) のまま、τ′_Q も据え置き。
  腕 own3d_fix_q = PROP-102 s3 の主の腕 (identity: data/processed/p102/replay_s3/replay の保存物と全段・全分子一致)
  腕 base_ag     = 同じ + engine 2 の合意の表をこの枠 (Q) で作り直したもの (scripts/p103_s1_e2ag.py --arm q)。O1O2 の基準
  腕 o12         = 枠 PC を data/processed/p103/r2pc_o12 の Q 腕 (自前の pubchem_idx・知名度) に、合意の表を --arm o12 に、
                   GL/ICE は上 + この段の add (足りない文字列を GPU で)
  d_O12 = Pc(o12 − base_ag) (主)。Pc(base_ag − own3d_fix_q) は合意の表の作り直しだけの差 (記述)
合意の表を作り直す理由: 提出 NB の engine 2 は枠の 25 本を pool に注入して合意の表を作るが、再生は保存物 (古い枠) で固定する。
自前の枠は SMILES の表記まで替わるので、保存物のままだと o12 の枠の 1 位はほぼ全分子で表に無く (e180_400 396/400)、合意が引けない。
  stage cands : o12 の cell 15 の ICE/GL の候補のうち、既存の add (PROP-100・102 s0・s0fix・s3) に点が無い文字列 → missing.json
  stage gpu   : 足りない GL / ICE を GPU で (p096_replay.stage_gpu、出力先 data/processed/p103/replay_o12/add)
  stage replay: 3 腕 (上)
出力: data/processed/p103/replay_o12/{cands,add,replay}/<panel>/
usage:
  CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p103_s1_replay.py --stage cands
  CUDA_VISIBLE_DEVICES=<gpu> CASMI_MEM_GB=0 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p103_s1_replay.py --stage gpu
  CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p103_s1_replay.py --stage replay --panel mb116
"""
import argparse, copy, json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
sys.path.insert(0, HERE)

OUT = os.path.join(MAIN, 'processed/p103/replay_o12')
P102 = os.path.join(MAIN, 'processed/p102')
S3 = os.path.join(P102, 'replay_s3')                 # PROP-102 段 3 の再生 (読むだけ)
P102R = os.path.join(P102, 'replay')                 # p102-s0 (pc_q.json・add)
FIXR = os.path.join(P102, 'replay_fix')              # p102-s0fix (add)
P100R = os.path.join(MAIN, 'processed/p100/replay/own_d')
R2O = os.path.join(MAIN, 'processed/p103/r2pc_o12')
AG0 = os.path.join(MAIN, 'processed/p086/e2p84/e2k25')
AGN = os.path.join(MAIN, 'processed/p103/e2ag')
PANELS = ('e180_400', 'mb116')
TAU150, TAU600 = 143.1243, 653.0493                 # p102-rule の τ′_Q (据え置き)
BASE_ARM = 'own3d_fix_q'
ARMS = (BASE_ARM, 'base_ag', 'o12')


def pc_o12(panel, I, form, lib_tau):
    """o12 の枠を保存物と同じ形に (p102_replay.pc_q の写し。AB の identity は外す: AB も自前の pctier で回したので保存物と違う)"""
    D = json.load(open(os.path.join(R2O, f'{panel}.json')))['mol']
    PC = {}
    for m in I['mids']:
        p0 = I['PC'].get(m)
        r = D.get(m)
        if p0 is None or r is None:
            assert p0 is None or not p0.get('pc'), (panel, m, 'R の出力に無い分子に枠がある')
            continue
        q = r['arms']['Q']
        e = dict(pc=list(q.get('pc', [])), pc_fz=[float(x) for x in q.get('pc_fz', [])], pc_keys=list(q.get('pc_keys', [])),
                 fz_top=q.get('fz_top'), S=float(q.get('S', 0.0)), top_pop=float(q.get('top_pop', 0.0)),
                 best_pool_fz=float(q.get('best_pool_fz', float('nan'))), target=p0.get('target'))
        if e['pc'] and I['BASE'][m][2] < lib_tau:
            e['pc_form'] = [form(x) for x in e['pc']]
        PC[m] = e
    n_list = sum(1 for v in PC.values() if v['pc'])
    assert n_list > 0, f'{panel}: 枠 o12 の list が全分子で空 (配線)'
    return PC


def q_cells(cells):
    """枠 Q のセル: 昇格の閾値 150 → τ′_150 (p102_replay.q_cells の写し)"""
    out, n = [], 0
    for c in cells:
        k = c.count('rel > 150.0') + c.count('_REL70_NEW, _REL70_OLD = 150.0')
        c2 = c.replace('(rel > 150.0)', f'(rel > {TAU150})').replace('_rel > 150.0', f'_rel > {TAU150}') \
              .replace('_REL70_NEW, _REL70_OLD = 150.0', f'_REL70_NEW, _REL70_OLD = {TAU150}')
        if k:
            c2 += '\n# [p102 腕 Q] 元の式 (rel > 150.0) は τ′_150 (Q) に置換\n'
        n += k
        out.append(c2)
    assert n >= 4, n
    return out


def ag_cells(cells, panel, arm):
    """合意の表のパスを作り直した表に替える (compose が入れた保存物のパスを 1 か所だけ置き換える)"""
    old = os.path.join(AG0, panel, 'p086_agree.json')
    new = os.path.join(AGN, arm, 'e2k25', panel, 'p086_agree.json')
    assert os.path.exists(new), new
    # 古いパスは 2 か所: cell 5 (engine 2 の AGREE_DIGEST の print、可視のときだけ) と cell 14 の `_AG86_PATH = '...'` (合意の表を読む所)。
    # 読む所が 1 か所であることを assert し、全部を置き換えて古いパスが残らないことを確かめる (10-25: n == 1 は前提違いで落ちた)
    n_read = sum(c.count(f"_AG86_PATH = '{old}'") for c in cells)
    assert n_read == 1, (old, 'の読み込み (_AG86_PATH) が', n_read)
    out = [c.replace(old, new) for c in cells]
    assert not any(old in c for c in out) and sum(c.count(f"_AG86_PATH = '{new}'") for c in out) == 1, (old, '置き換え残り')
    return out


def _merge_add(D, d_add):
    k = 0
    for m, d in d_add.items():
        tg = D.setdefault(m, {})
        for c, v in d.items():
            if c not in tg:
                tg[c] = v; k += 1
    return k


def _gl_ice(I, panel, with_o12):
    import p071_replay as R
    GL, ICE = copy.deepcopy(I['GL']), copy.deepcopy(I['ICE'])
    n = {}
    srcs = [('p100', os.path.join(P100R, 'add', panel)), ('p102s0', os.path.join(P102R, 'add', panel)),
            ('fix', os.path.join(FIXR, 'add', panel)), ('s3', os.path.join(S3, 'add', panel))] + \
        ([('o12', os.path.join(OUT, 'add', panel))] if with_o12 else [])
    for tag, d in srcs:
        n[f'gl_{tag}'] = _merge_add(GL, R._load_add(d, 'gl'))
        n[f'ice_{tag}'] = _merge_add(ICE, R._load_add(d, 'ice'))
    return GL, ICE, n


def _ba(I, mids, panel):
    B0 = json.load(open(os.path.join(S3, 'cands', panel, f'base_arm_{BASE_ARM}.json')))
    return {m: (list(B0[m][0]), list(B0[m][1]), float(I['BASE'][m][2]), [0.0] * len(B0[m][0]), [''] * len(B0[m][0])) for m in mids}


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
        BA = _ba(I, mids, panel)
        PCq = json.load(open(os.path.join(P102R, 'cands', panel, 'pc_q.json')))
        PCo = pc_o12(panel, I, form, G.LIB_TAU)
        te = I['te']
        has_h = set(te[(te.adduct == '[M+H]+') & (te.ionization_mode == 'positive')].molecule_id.astype(str))
        GLk, ICEk, nadd = _gl_ice(I, panel, False)
        C0 = P85.ice_union(BA, PCq, I['ENG'], mids, I['ice_fuse'], form, G.LIB_TAU, G.TOPN)
        C1 = P85.ice_union(BA, PCo, I['ENG'], mids, I['ice_fuse'], form, G.LIB_TAU, G.TOPN)
        miss_gl, miss_ice = {}, {}
        for m in mids:
            new = list(dict.fromkeys(C1.get(m, [])))
            g = [c for c in new if c not in (GLk.get(m) or {})]
            if g and m in has_h:
                miss_gl[m] = g
            gl_any = any(v is not None for v in (GLk.get(m) or {}).values())
            i = [c for c in new if c not in (ICEk.get(m) or {})]
            if i and not gl_any:
                miss_ice[m] = i
        kq = {m: set(PCq[m].get('pc_keys', [])) for m in PCq}
        ko = {m: set(PCo[m].get('pc_keys', [])) for m in PCo}
        meta = dict(panel=panel, n_mol=len(mids), n_add=nadd, n_pc_o12=len(PCo), n_pc_o12_list=sum(1 for v in PCo.values() if v['pc']),
                    pc_str_changed_vs_q=sum(PCo[m]['pc'] != (PCq.get(m) or {}).get('pc', []) for m in PCo),
                    pc_keyset_changed_vs_q=sum(ko[m] != kq.get(m, set()) for m in ko),
                    pc_top1_key_changed_vs_q=sum(PCo[m]['pc_keys'][:1] != (PCq.get(m) or {}).get('pc_keys', [])[:1] for m in PCo),
                    cand_q=sum(map(len, C0.values())), cand_o12=sum(map(len, C1.values())),
                    miss_gl_mol=len(miss_gl), miss_gl_cand=sum(map(len, miss_gl.values())),
                    miss_ice_mol=len(miss_ice), miss_ice_cand=sum(map(len, miss_ice.values())))
        assert meta['pc_str_changed_vs_q'] > 0, f'{panel}: o12 の枠が q と 1 分子も違わない (配線)'
        od = os.path.join(OUT, 'cands', panel)
        os.makedirs(od, exist_ok=True)
        json.dump(dict(gl=miss_gl, ice=miss_ice), open(os.path.join(od, 'missing.json'), 'w'))
        json.dump(PCo, open(os.path.join(od, 'pc_o12.json'), 'w'))
        json.dump(meta, open(os.path.join(od, 'cands_meta.json'), 'w'), indent=1)
        print('[p103 o12 cands]', json.dumps(meta, ensure_ascii=False), flush=True)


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
        PCq = json.load(open(os.path.join(P102R, 'cands', panel, 'pc_q.json')))
        PCo = json.load(open(os.path.join(OUT, 'cands', panel, 'pc_o12.json')))
        BA = _ba(I, mids, panel)
        GL3, ICE3, n_s3 = _gl_ice(I, panel, False)
        GLo, ICEo, n_o = _gl_ice(I, panel, True)
        V1 = pd.read_parquet(os.path.join(S3, 'replay', panel, 'p102_variants.parquet'))
        V1 = V1[V1.arm == BASE_ARM]
        R1 = {v: dict(zip(g.molecule_id.astype(str), g.smiles.astype(str))) for v, g in V1.groupby('variant')}
        qc = q_cells(P97.compose(c97, panel, raw, True))
        arms = {BASE_ARM: (qc, dict(I, BASE=BA, PC=PCq, GL=GL3, ICE=ICE3)),
                'base_ag': (ag_cells(qc, panel, 'q'), dict(I, BASE=BA, PC=PCq, GL=GL3, ICE=ICE3)),
                'o12': (ag_cells(qc, panel, 'o12'), dict(I, BASE=BA, PC=PCo, GL=GLo, ICE=ICEo))}
        MI, allrows, metas, S = {}, [], {}, {}
        rel0 = G.REL_TH
        for arm, (cells, J) in arms.items():
            G.REL_TH = TAU600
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
            meta['diff_vs_p102_s3'] = {st: sum(S[arm][st][m] != R1[st][m] for m in mids) for st in ('v4', 'c19', 'xf', 'post')}
            metas[arm] = meta
            print(f'[p103 o12 replay] {panel} {arm} {meta["secs"]}s diff_vs_p102_s3 {meta["diff_vs_p102_s3"]} '
                  f'gl2_missing {meta["gl2_missing_cand"]} p086 {meta["p086_health"].get("stats")}', flush=True)
            if arm == BASE_ARM:
                assert not any(meta['diff_vs_p102_s3'].values()), f'identity: {BASE_ARM} が p102 s3 の保存物と違う {meta["diff_vs_p102_s3"]}'
        moved = {a: sum(S[a]['post'][m] != S['base_ag']['post'][m] for m in mids) for a in ARMS if a != 'base_ag'}
        assert moved['o12'] > 0, f'{panel}: o12 の最終が base_ag と 1 分子も違わない (配線切れと区別できない) {moved}'
        pd.DataFrame(allrows, columns=['arm', 'variant', 'molecule_id', 'smiles']).to_parquet(os.path.join(od, 'p103_variants.parquet'), index=False)
        json.dump(dict(panel=panel, n_mol=len(mids), n_added=dict(s3=n_s3, o12=n_o), moved_post_vs_base_ag=moved, tau=[TAU150, TAU600],
                       arms=metas, secs=round(time.time() - t0, 1)), open(os.path.join(od, 'p103_meta.json'), 'w'), indent=1, default=str)
        print(f'[p103 o12 replay] {panel} ALL DONE moved_post {moved} {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['cands', 'gpu', 'replay'])
    ap.add_argument('--panel', action='append')
    a = ap.parse_args()
    ps = a.panel or list(PANELS)
    {'cands': stage_cands, 'gpu': stage_gpu, 'replay': stage_replay}[a.stage](ps)
