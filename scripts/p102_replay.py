"""PROP-102 段 0 (縮めた腕、`p102-rule` の frame_q_arm): 本線 p097 v2 の上の全段の再生で、engine 1 の list を PROP-100 の own-D に、
PubChem 経路の枠の z を AB → Q (自前 FPNet Q だけ、c は掛けない) に替える (.venv_fwd、rdkit 2025.3.6)。

PROP-096 の再生 (scripts/p096_replay.py、枠) と PROP-100 の再生 (scripts/p100_replay.py、engine 1 の BASE) の組み合わせ:
  stage cands : 枠 Q の 25 本を scripts/p096_rmeter.py --arms AB,Q --out <p102>/r2pc_q の出力で作り直す (identity: AB の作り直しの枠・pc_fz が
                保存物 = p097 の inputs の PC と全分子一致)。BASE = p100_replay.arm_base('own_d')。cell 15 の ICE/GL の候補のうち、腕 q・own_d_q で
                新しく入り、保存物 ∪ PROP-100 own-D の add に点が無い文字列を数える
  stage gpu   : 足りない GL ([M+H]+ の分子) / ICE (GL の無い分子) を GPU で (p096_replay.stage_gpu、出力先だけ p102)
  stage replay: 腕 none     = p097 の提出セル (identity: p097 の再生の腕 B と全段・全分子一致)
                腕 own_d    = BASE だけ own-D (identity: PROP-100 の再生の腕 own_d と全段・全分子一致)
                腕 own_d_q  = BASE own-D + 枠 Q・τ′_Q (主、段 0 の Pc)
                腕 q        = 枠 Q・τ′_Q だけ (記述: 枠の Q 化の腕だけの差)
                τ′_Q: rel 150 → 143.1243 (セルの文字列の置き換え)、REL_TH 600 → 653.0493 (`p096-r0` の tau.Q、`p102-rule` に固定)
出力: data/processed/p102/replay/{cands,add,replay}/<panel>/
usage:
  P096_NO_ISO=1 CUDA_VISIBLE_DEVICES=$(scripts/gpu_pick.sh) CASMI_MEM_GB=0 CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 \
      .venv_fwd/bin/python scripts/p096_rmeter.py --panel mb116 --c 0.975471 --arms AB,Q --out $PWD/data/processed/p102/r2pc_q
  CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p102_replay.py --stage cands
  CUDA_VISIBLE_DEVICES=$(scripts/gpu_pick.sh) CASMI_MEM_GB=0 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p102_replay.py --stage gpu
  CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p102_replay.py --stage replay --panel mb116
"""
import argparse, copy, json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
sys.path.insert(0, HERE)
OUT = os.path.join(MAIN, 'processed/p102/replay')
R2PC = os.path.join(MAIN, 'processed/p102/r2pc_q')
P100R = os.path.join(MAIN, 'processed/p100/replay/own_d')
PANELS = ('e180_400', 'mb116')
TAU150, TAU600 = 143.1243, 653.0493      # p102-rule の frame_q_arm (p096-r0 の tau.Q、ラベルを見ない規則)
ARMS = ('none', 'own_d', 'own_d_q', 'q')


def pc_q(panel, I, form, lib_tau):
    """Q の枠を保存物と同じ形に。AB の作り直しが保存物と一致することを確かめる (identity)。scripts/p096_replay.pc_abq の腕名だけ Q に"""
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
        q = r['arms']['Q']
        e = dict(pc=list(q.get('pc', [])), pc_fz=[float(x) for x in q.get('pc_fz', [])], pc_keys=list(q.get('pc_keys', [])),
                 fz_top=q.get('fz_top'), S=float(q.get('S', 0.0)), top_pop=float(q.get('top_pop', 0.0)),
                 best_pool_fz=float(q.get('best_pool_fz', float('nan'))), target=p0.get('target'))
        if e['pc'] and I['BASE'][m][2] < lib_tau:
            e['pc_form'] = [form(x) for x in e['pc']]
        PC[m] = e
    assert not bad, f'{panel}: AB の作り直しの枠が保存物と {len(bad)} 分子で違う {bad[:5]}'
    n_list = sum(1 for v in PC.values() if v['pc'])
    assert n_list > 0, f'{panel}: 枠 Q の list が全分子で空 (配線)'
    return PC


def q_cells(cells):
    """枠 Q のセル: 昇格の閾値 150 → τ′_150 (p096_replay.q_cells と同じ 3 種の置き換え、値だけ τ′_Q)"""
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


def _merge_add(D, d_add):
    k = 0
    for m, d in d_add.items():
        tg = D.setdefault(m, {})
        for c, v in d.items():
            if c not in tg:
                tg[c] = v; k += 1
    return k


def stage_cands(panels):
    import rdkit
    assert rdkit.__version__ == '2025.03.6', rdkit.__version__
    import p070_gate0 as G
    import p071_replay as R
    import p085_replay as P85
    import p100_replay as P100
    from p097_gl import inputs
    form = P85._form_fn()
    workers = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
    for panel in panels:
        I = inputs(panel, workers)
        chem, mids = I['chem'], I['mids']
        BA, bmeta = P100.arm_base('own_d', panel, I, chem)
        BA100 = json.load(open(os.path.join(P100R, 'cands', panel, 'base_arm.json')))
        mis100 = [m for m in mids if [list(BA[m][0]), list(BA[m][1])] != [list(x) for x in BA100[m]]]
        assert not mis100, f'{panel}: own-D の BASE が PROP-100 の再生の入力と {len(mis100)} 分子で違う {mis100[:3]}'
        PCq = pc_q(panel, I, form, G.LIB_TAU)
        te = I['te']
        has_h = set(te[(te.adduct == '[M+H]+') & (te.ionization_mode == 'positive')].molecule_id.astype(str))
        GLk, ICEk = copy.deepcopy(I['GL']), copy.deepcopy(I['ICE'])
        n100 = dict(gl=_merge_add(GLk, R._load_add(os.path.join(P100R, 'add', panel), 'gl')),
                    ice=_merge_add(ICEk, R._load_add(os.path.join(P100R, 'add', panel), 'ice')))
        C0 = P85.ice_union(I['BASE'], I['PC'], I['ENG'], mids, I['ice_fuse'], form, G.LIB_TAU, G.TOPN)
        Cs = dict(q=P85.ice_union(I['BASE'], PCq, I['ENG'], mids, I['ice_fuse'], form, G.LIB_TAU, G.TOPN),
                  own_d_q=P85.ice_union(BA, PCq, I['ENG'], mids, I['ice_fuse'], form, G.LIB_TAU, G.TOPN))
        miss_gl, miss_ice = {}, {}
        for m in mids:
            new = []
            for C1 in Cs.values():
                new += [c for c in C1.get(m, []) if c not in set(C0.get(m, [])) and c not in new]
            g = [c for c in new if c not in (GLk.get(m) or {})]
            if g and m in has_h:
                miss_gl[m] = g
            gl_any = any(v is not None for v in (GLk.get(m) or {}).values())
            i = [c for c in new if c not in (ICEk.get(m) or {})]
            if i and not gl_any:
                miss_ice[m] = i
        od = os.path.join(OUT, 'cands', panel)
        os.makedirs(od, exist_ok=True)
        meta = dict(panel=panel, n_mol=len(mids), n_pc_q=len(PCq), n_pc_q_list=sum(1 for v in PCq.values() if v['pc']), identity_AB_pc='ok',
                    identity_base_vs_p100='ok', base_meta=bmeta, n_add_p100=n100, cand_none=sum(map(len, C0.values())),
                    cand={k: sum(map(len, v.values())) for k, v in Cs.items()}, miss_gl_mol=len(miss_gl),
                    miss_gl_cand=sum(map(len, miss_gl.values())), miss_ice_mol=len(miss_ice), miss_ice_cand=sum(map(len, miss_ice.values())),
                    pc_changed_vs_ab=sum(PCq[m]['pc'] != (I['PC'].get(m) or {}).get('pc', []) for m in PCq))
        json.dump(dict(gl=miss_gl, ice=miss_ice), open(os.path.join(od, 'missing.json'), 'w'))
        json.dump(PCq, open(os.path.join(od, 'pc_q.json'), 'w'))
        json.dump({m: list(v[:2]) for m, v in BA.items()}, open(os.path.join(od, 'base_arm.json'), 'w'))
        json.dump(meta, open(os.path.join(od, 'cands_meta.json'), 'w'), indent=1)
        print('[p102 cands]', json.dumps(meta, ensure_ascii=False), flush=True)


def stage_gpu(panels):
    import p096_replay as P96
    P96.OUT = OUT
    P96.stage_gpu(panels)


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
        assert not os.path.exists(os.path.join(od, 'p102_variants.parquet')), f'{od} に出力が既にある'
        os.makedirs(os.path.join(od, 'comp'), exist_ok=True)
        raw = os.path.join(MAIN, 'processed/p097/n1gl', panel, 'n1_gl_raw.json')
        I = inputs(panel, workers)
        mids = I['mids']
        pd.DataFrame({'molecule_id': mids, 'smiles': 'CCO'}).to_csv(os.path.join(od, 'comp', 'sample_submission.csv'), index=False)
        cd = os.path.join(OUT, 'cands', panel)
        PCq = json.load(open(os.path.join(cd, 'pc_q.json')))
        BA0 = json.load(open(os.path.join(cd, 'base_arm.json')))
        BA = {m: (list(BA0[m][0]), list(BA0[m][1]), float(I['BASE'][m][2]), [0.0] * len(BA0[m][0]), [''] * len(BA0[m][0])) for m in mids}
        # GL/ICE: 腕 own_d は PROP-100 と同じ (保存物 ∪ p100 own-D の add)、枠 Q の腕はさらに p102 の add を足す
        GL1, ICE1 = copy.deepcopy(I['GL']), copy.deepcopy(I['ICE'])
        n_add = dict(gl_p100=_merge_add(GL1, R._load_add(os.path.join(P100R, 'add', panel), 'gl')),
                     ice_p100=_merge_add(ICE1, R._load_add(os.path.join(P100R, 'add', panel), 'ice')))
        GL2, ICE2 = copy.deepcopy(GL1), copy.deepcopy(ICE1)
        n_add.update(gl_p102=_merge_add(GL2, R._load_add(os.path.join(OUT, 'add', panel), 'gl')),
                     ice_p102=_merge_add(ICE2, R._load_add(os.path.join(OUT, 'add', panel), 'ice')))
        V = pd.read_parquet(os.path.join(MAIN, 'processed/p097/replay', panel, 'p097_variants.parquet'))
        V = V[V.arm == 'B']
        R0 = {v: dict(zip(g.molecule_id.astype(str), g.smiles.astype(str))) for v, g in V.groupby('variant')}
        V1 = pd.read_parquet(os.path.join(P100R, 'replay', panel, 'p100_variants.parquet'))
        V1 = V1[V1.arm == 'own_d']
        R1 = {v: dict(zip(g.molecule_id.astype(str), g.smiles.astype(str))) for v, g in V1.groupby('variant')}
        base = P97.compose(c97, panel, raw, True)
        qc = q_cells(base)
        arms = {'none': (base, dict(I), G.REL_TH),
                'own_d': (base, dict(I, BASE=BA, GL=GL1, ICE=ICE1), G.REL_TH),
                'own_d_q': (qc, dict(I, BASE=BA, PC=PCq, GL=GL2, ICE=ICE2), TAU600),
                'q': (qc, dict(I, PC=PCq, GL=GL2, ICE=ICE2), TAU600)}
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
            meta['diff_vs_p100_own_d'] = {st: sum(S[arm][st][m] != R1[st][m] for m in mids) for st in ('v4', 'c19', 'xf', 'post')}
            metas[arm] = meta
            print(f'[p102 replay] {panel} {arm} {meta["secs"]}s diff_vs_p097_B {meta["diff_vs_p097_B"]} diff_vs_p100_own_d '
                  f'{meta["diff_vs_p100_own_d"]} gl2_missing {meta["gl2_missing_cand"]}', flush=True)
            if arm == 'none':
                assert not any(meta['diff_vs_p097_B'].values()), f'identity: none が p097 の腕 B と違う {meta["diff_vs_p097_B"]}'
            if arm == 'own_d':
                assert not any(meta['diff_vs_p100_own_d'].values()), f'identity: own_d が PROP-100 の再生と違う {meta["diff_vs_p100_own_d"]}'
        moved = {a: sum(S[a]['post'][m] != S['none']['post'][m] for m in mids) for a in ARMS[1:]}
        moved['own_d_q_vs_own_d'] = sum(S['own_d_q']['post'][m] != S['own_d']['post'][m] for m in mids)
        assert moved['own_d_q_vs_own_d'] > 0 and moved['q'] > 0, f'{panel}: 枠 Q で最終の 25 本が 1 分子も動かない (配線切れと区別できない) {moved}'
        pd.DataFrame(allrows, columns=['arm', 'variant', 'molecule_id', 'smiles']).to_parquet(os.path.join(od, 'p102_variants.parquet'), index=False)
        json.dump(dict(panel=panel, n_mol=len(mids), n_added=n_add, moved_post=moved, tau=[TAU150, TAU600], arms=metas,
                       secs=round(time.time() - t0, 1)), open(os.path.join(od, 'p102_meta.json'), 'w'), indent=1, default=str)
        print(f'[p102 replay] {panel} ALL DONE moved_post {moved} {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['cands', 'gpu', 'replay'])
    ap.add_argument('--panel', action='append')
    a = ap.parse_args()
    ps = a.panel or list(PANELS)
    {'cands': stage_cands, 'gpu': stage_gpu, 'replay': stage_replay}[a.stage](ps)
