"""PROP-100: 本線 p097 の上の全段の再生で、engine 1 の list (BASE) だけを腕の list に差し替える (.venv_fwd、rdkit 2025.3.6)。

PROP-096 の再生 (scripts/p096_replay.py) と同じ仕組み。違いは差し替える物: 096 は PubChem の枠、こちらは engine 1 の 60 本 (BASE の smis・keys)。
  stage cands : 腕の list (data/processed/p100/lists/<arm>/<panel>.json、p100_score.py) を BASE の形に (SMILES の文字列は、保存物の ICE/GL の
                候補に同じ engine key の文字列があればそれ、無ければ pool の文字列 = build_base と同じ優先)。cell 15 の ICE/GL の候補
                (engine 1 の 60 本 ∪ engine 2 の 40 本 ∪ 枠) のうち保存物に点が無い文字列を数える
                identity: base の list (自前 runner + ranker_v4b) の keys = 再生の入力の BASE (p097 の系譜) の keys を分子ごとに数える
  stage gpu   : 足りない GL ([M+H]+ の分子) / ICE (GL の無い分子) を GPU で (p096_replay.stage_gpu をそのまま、出力先だけ腕ごと)
  stage replay: 腕 none = p097 の提出セル (identity: p097 の再生の腕 B と全段・全分子一致) と腕 <arm> = BASE を差し替え、GL/ICE = 保存物 ∪ 足した点
出力: data/processed/p100/replay/<arm>/{cands,add,replay}/<panel>/
usage:
  CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p100_replay.py --stage cands --arm own_d
  CUDA_VISIBLE_DEVICES=$(scripts/gpu_pick.sh) CASMI_MEM_GB=0 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p100_replay.py --stage gpu --arm own_d
  CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p100_replay.py --stage replay --arm own_d
"""
import argparse, copy, json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
sys.path.insert(0, HERE)
OUT = os.path.join(MAIN, 'processed/p100')
PANELS = ('e180_400', 'mb116')


def arm_base(arm, panel, I, chem):
    """腕の list → BASE (smis, keys, lib_max, scs 0, forms '') = build_base と同じ形 (再生は BASE_ICE False で scs・forms を使わない)"""
    L = json.load(open(os.path.join(OUT, 'lists', arm, f'{panel}.json')))
    B = {}
    n_sub, n_lib = 0, 0
    for m in I['mids']:
        r = L[m]
        cand = sorted(set(I['ICE'].get(m) or {}) | set(I['GL'].get(m) or {}) | set(I['BASE'][m][0]),
                      key=lambda x: (x not in I['BASE'][m][0], x))
        loc = {}
        for s in cand:
            k = chem.score_key(s)
            if k:
                loc.setdefault(k, s)
        smis = []
        # 再生の入力の BASE (p033 の routes の base) は cell 11 で 25 本に切った後の list。腕も同じく上位 25 本に切る (base 腕で全一致を確認)
        r = dict(r, smis=r['smis'][:25], keys=r['keys'][:25])
        for s, k in zip(r['smis'], r['keys']):
            if k in loc:
                n_sub += int(loc[k] != s); smis.append(loc[k])
            else:
                smis.append(s)
        n_lib += int(abs(float(r['lib_max']) - float(I['BASE'][m][2])) > 1e-6)
        B[m] = (smis, list(r['keys']), float(I['BASE'][m][2]), [0.0] * len(smis), [''] * len(smis))
    return B, dict(smiles_substituted=n_sub, lib_max_differs=n_lib)


def stage_cands(arm, panels):
    import rdkit
    assert rdkit.__version__ == '2025.03.6', rdkit.__version__
    import p070_gate0 as G
    import p085_replay as P85
    from p097_gl import inputs
    form = P85._form_fn()
    workers = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
    for panel in panels:
        I = inputs(panel, workers)
        chem = I['chem']
        mids = I['mids']
        BA, bmeta = arm_base(arm, panel, I, chem)
        Lb = json.load(open(os.path.join(OUT, 'lists', 'base', f'{panel}.json')))
        key_mis = [m for m in mids if list(Lb[m]['keys'][:25]) != list(I['BASE'][m][1])]
        te = I['te']
        has_h = set(te[(te.adduct == '[M+H]+') & (te.ionization_mode == 'positive')].molecule_id.astype(str))
        C0 = P85.ice_union(I['BASE'], I['PC'], I['ENG'], mids, I['ice_fuse'], form, G.LIB_TAU, G.TOPN)
        C1 = P85.ice_union(BA, I['PC'], I['ENG'], mids, I['ice_fuse'], form, G.LIB_TAU, G.TOPN)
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
        od = os.path.join(OUT, 'replay', arm, 'cands', panel)
        os.makedirs(od, exist_ok=True)
        meta = dict(arm=arm, panel=panel, n_mol=len(mids), base_keys_mismatch_vs_replay_input=len(key_mis), key_mis_examples=key_mis[:5],
                    base_len=sorted({len(I['BASE'][m][1]) for m in mids})[:5], arm_len=sorted({len(BA[m][1]) for m in mids})[:5],
                    top25_changed=sum(BA[m][1][:25] != I['BASE'][m][1][:25] for m in mids), **bmeta,
                    cand_base=sum(map(len, C0.values())), cand_arm=sum(map(len, C1.values())), miss_gl_mol=len(miss_gl),
                    miss_gl_cand=sum(map(len, miss_gl.values())), miss_ice_mol=len(miss_ice), miss_ice_cand=sum(map(len, miss_ice.values())))
        json.dump(dict(gl=miss_gl, ice=miss_ice), open(os.path.join(od, 'missing.json'), 'w'))
        json.dump({m: list(v[:2]) for m, v in BA.items()}, open(os.path.join(od, 'base_arm.json'), 'w'))
        json.dump(meta, open(os.path.join(od, 'cands_meta.json'), 'w'), indent=1)
        print('[p100 cands]', json.dumps(meta), flush=True)


def stage_gpu(arm, panels):
    import p096_replay as P96
    P96.OUT = os.path.join(OUT, 'replay', arm)
    P96.stage_gpu(panels)


def stage_replay(arm, panels):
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
        od = os.path.join(OUT, 'replay', arm, 'replay', panel)
        assert not os.path.exists(os.path.join(od, 'p100_variants.parquet')), f'{od} に出力が既にある'
        os.makedirs(os.path.join(od, 'comp'), exist_ok=True)
        raw = os.path.join(MAIN, 'processed/p097/n1gl', panel, 'n1_gl_raw.json')
        I = inputs(panel, workers)
        mids = I['mids']
        pd.DataFrame({'molecule_id': mids, 'smiles': 'CCO'}).to_csv(os.path.join(od, 'comp', 'sample_submission.csv'), index=False)
        BA0 = json.load(open(os.path.join(OUT, 'replay', arm, 'cands', panel, 'base_arm.json')))
        BA = {m: (list(BA0[m][0]), list(BA0[m][1]), float(I['BASE'][m][2]), [0.0] * len(BA0[m][0]), [''] * len(BA0[m][0])) for m in mids}
        GLa, ICEa = copy.deepcopy(I['GL']), copy.deepcopy(I['ICE'])
        n_add = {}
        for name, D in (('gl', GLa), ('ice', ICEa)):
            k = 0
            for m, d in R._load_add(os.path.join(OUT, 'replay', arm, 'add', panel), name).items():
                tg = D.setdefault(m, {})
                for c, v in d.items():
                    if c not in tg:
                        tg[c] = v; k += 1
            n_add[name] = k
        V = pd.read_parquet(os.path.join(MAIN, 'processed/p097/replay', panel, 'p097_variants.parquet'))
        V = V[V.arm == 'B']
        R0 = {v: dict(zip(g.molecule_id.astype(str), g.smiles.astype(str))) for v, g in V.groupby('variant')}
        base = P97.compose(c97, panel, raw, True)
        arms = {'none': dict(I), arm: dict(I, BASE=BA, GL=GLa, ICE=ICEa)}
        MI, allrows, metas, S = {}, [], {}, {}
        for a_, J in arms.items():
            rows, meta = P79.run_arm(panel, J, base, a_, 1.0, False, set(), MI, od)
            L = open(os.path.join(od, f'exec_{a_}.log')).read()
            for h in ('[p070] HEALTH_OK', '[p086] HEALTH_OK', '[p097] HEALTH_OK'):
                assert h in L, f'{panel} {a_}: {h} が無い'
            allrows += rows
            S[a_] = {}
            for _, st, m, x in rows:
                S[a_].setdefault(st, {})[m] = x
            meta['diff_vs_p097_B'] = {st: sum(S[a_][st][m] != R0[st][m] for m in mids) for st in ('v4', 'c19', 'xf', 'post')}
            metas[a_] = meta
            print(f'[p100 replay] {panel} {a_} {meta["secs"]}s diff_vs_p097_B {meta["diff_vs_p097_B"]} gl2_missing {meta["gl2_missing_cand"]}',
                  flush=True)
        assert not any(metas['none']['diff_vs_p097_B'].values()), f'identity: none が p097 の腕 B と違う {metas["none"]["diff_vs_p097_B"]}'
        moved = sum(S[arm]['post'][m] != S['none']['post'][m] for m in mids)
        assert moved > 0, f'{panel}: 腕 {arm} で最終の 25 本が 1 分子も動かない (配線切れと区別できない)'
        pd.DataFrame(allrows, columns=['arm', 'variant', 'molecule_id', 'smiles']).to_parquet(os.path.join(od, 'p100_variants.parquet'), index=False)
        json.dump(dict(panel=panel, n_mol=len(mids), n_added=n_add, moved_post=moved, arms=metas, secs=round(time.time() - t0, 1)),
                  open(os.path.join(od, 'p100_meta.json'), 'w'), indent=1, default=str)
        print(f'[p100 replay] {panel} {arm} ALL DONE moved_post {moved} {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['cands', 'gpu', 'replay'])
    ap.add_argument('--arm', required=True)
    ap.add_argument('--panel', action='append')
    a = ap.parse_args()
    ps = a.panel or list(PANELS)
    {'cands': stage_cands, 'gpu': stage_gpu, 'replay': stage_replay}[a.stage](a.arm, ps)
