"""PROP-085 gate 0 の再生 (.venv_fwd、rdkit 2025.3.6)。規則 experiments/evidence/p085-prereg/rules.json。

本線 p071 の全段の再生 (PROP-076/079 の仕組み: p079_replay.build_inputs で入力を 1 回作り、腕ごとに ENG・GL/ICE を替えて p079_replay.run_arm で
提出 NB のセルを exec) に、engine 2 の list を替えた腕を通す。

stage oracle (段 0、engine 2 を回さない神託の再生): 腕 none (identity = p076 の保存物と全段・全分子一致) と
  O1 = [正解] + 本線の list[:39] / O2 = [本線の 1 位, 正解] + 本線[1:39] / Ow = [注入の最上位の誤答] + 本線[:39]。
  正解・誤答の文字列は PubChem の 25 本 (cell 11 の生の出力) の文字列 (cell 15 で GL/ICE の点が付いている文字列)。
  正解が 25 本に無い分子と門の分子 (lib_max ≥ LIB_TAU、U7) は本線の list のまま。MB116 は none と Ow だけ (正解は pool の中)。
  正解の位置・最上位の誤答の位置は p085_score.py --stage keys の出力 (公式 key) から読む。
stage cands / gpu (段 2 の準備): e2k25 の list (門の分子は注入を除いた後) で cell 15 の ICE_UNION の候補を再現し、保存物に無い文字列だけ
  GL / ICE を付ける (p083/p084 と同じ runner)。
stage replay (段 2): 腕 none (identity) と e2k25 (ENG = data/processed/p085/e2/e2k25/<panel>/eng_lists.json、門の分子は fuse2 の前に
  注入の文字列を除く = 提出 NB の U7 と同じ、GL/ICE = 保存物 ∪ 足した点)。
出力: data/processed/p085/{oracle,cands,add,replay}/<panel>/
usage:
  CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p085_replay.py --stage oracle --panel e180_400
"""
import argparse, copy, json, os, pickle, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

OUT = os.path.join(ROOT, 'data/processed/p085')
PANELS = ('e180_400', 'e180_rest1172', 'mb116')
E2ARM = os.environ.get('P085_E2ARM', 'e2k25')        # 084 採用時は p084 の土台で回し直す (U3、そのときは別の名前)


def keys_of(panel):
    d = json.load(open(os.path.join(OUT, 'keys', f'{panel}.json')))
    assert d, panel
    return d


def inj_of(panel):
    X = pickle.load(open(os.path.join(OUT, 'e2', E2ARM, panel, 'p085_inj.pkl'), 'rb'))
    return {m: set(v['inj_smiles']) for m, v in X['rec'].items()}


def gated(I, m):
    import p070_gate0 as G
    return I['BASE'][m][2] >= G.LIB_TAU


def eng_e2(panel, I):
    """e2k25 の engine 2 の list。門の分子は注入の文字列を除く (U7: fuse2 の直前に除くのと同じ。rank2 の x1 も注入でない候補に戻る)"""
    E = json.load(open(os.path.join(OUT, 'e2', E2ARM, panel, 'eng_lists.json')))
    inj = inj_of(panel)
    n_gate = n_rm = 0
    out = {}
    for m in I['mids']:
        e = E[m]
        if gated(I, m):
            keep = [(s, k) for s, k in zip(e['smiles'], e['keys']) if s not in inj.get(m, set())]
            n_rm += len(e['smiles']) - len(keep); n_gate += 1
            e = dict(smiles=[s for s, _ in keep], keys=[k for _, k in keep])
        out[m] = e
    return out, dict(n_gated=n_gate, n_removed=n_rm)


def oracle_eng(I, arm, KK):
    """神託の腕の ENG。変えた分子の数を返す"""
    ENG = copy.deepcopy(I['ENG'])
    n = 0
    for m in I['mids']:
        k = KK.get(m)
        e = ENG.get(m)
        if not k or not e or not e.get('smiles') or gated(I, m):
            continue
        pc = I['PC'][m]['pc']; pk = I['PC'][m]['pc_keys']
        if arm in ('O1', 'O2'):
            i = k['truth_idx']
            if i is None:
                continue
            ins = (pc[i], pk[i])
        else:
            i = k['top_wrong_idx']
            if i is None:
                continue
            ins = (pc[i], pk[i])
        sm, ks = list(e['smiles']), list(e['keys'])
        if arm == 'O2':
            sm2, ks2 = sm[:1] + [ins[0]] + sm[1:39], ks[:1] + [ins[1]] + ks[1:39]
        else:
            sm2, ks2 = [ins[0]] + sm[:39], [ins[1]] + ks[:39]
        ENG[m] = dict(smiles=sm2, keys=ks2); n += 1
    return ENG, n


def stage_oracle(panels):
    import pandas as pd
    import rdkit
    assert rdkit.__version__ == '2025.03.6', rdkit.__version__
    import p076_funnel as F
    import p079_replay as P79
    cells = F.code_cells()
    workers = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
    for panel in panels:
        t0 = time.time()
        od = os.path.join(OUT, 'oracle', panel)
        assert not os.path.exists(os.path.join(od, 'p085_variants.parquet')), f'{od} に出力が既にある'
        os.makedirs(os.path.join(od, 'comp'), exist_ok=True)
        I = P79.build_inputs(panel, workers)
        mids = I['mids']
        KK = keys_of(panel)
        pd.DataFrame({'molecule_id': mids, 'smiles': 'CCO'}).to_csv(os.path.join(od, 'comp', 'sample_submission.csv'), index=False)
        V76 = pd.read_parquet(os.path.join(F.OUT, panel, 'p076_variants.parquet'))
        S76 = {v: dict(zip(g.molecule_id.astype(str), g.smiles.astype(str))) for v, g in V76.groupby('variant')}
        arms = ('none', 'Ow') if panel == 'mb116' else ('none', 'O1', 'O2', 'Ow')
        MI, allrows, metas = {}, [], {}
        for arm in arms:
            J = dict(I)
            n_mod = 0
            if arm != 'none':
                J['ENG'], n_mod = oracle_eng(I, arm, KK)
                assert n_mod > 0, f'{panel} {arm}: 神託で変えた分子が 0 (配線)'
            rows, meta = P79.run_arm(panel, J, cells, arm, 1.0, False, set(), MI, od)
            allrows += rows
            S = {}
            for a, st, m, x in rows:
                S.setdefault(st, {})[m] = x
            ic = {st: sum(S[st][m] != S76[st][m] for m in mids) for st in ('v4', 'c19', 'xf', 'post')}
            meta.update(diff_vs_p076=ic, n_modified=n_mod)
            metas[arm] = meta
            print(f'[p085 oracle] {panel} {arm} {meta["secs"]}s n_mod {n_mod} diff_vs_p076 {ic}', flush=True)
            if arm == 'none':
                assert not any(ic.values()), f'identity: none が p076 と違う {ic}'
        pd.DataFrame(allrows, columns=['arm', 'variant', 'molecule_id', 'smiles']).to_parquet(os.path.join(od, 'p085_variants.parquet'), index=False)
        json.dump(dict(panel=panel, n_mol=len(mids), inputs=I['meta'], arms=metas, secs=round(time.time() - t0, 1)),
                  open(os.path.join(od, 'p085_meta.json'), 'w'), indent=1, default=str)
        print(f'[p085 oracle] {panel} ALL DONE {time.time() - t0:.0f}s', flush=True)


def _form_fn():
    import functools
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    @functools.lru_cache(maxsize=None)
    def f(s):
        try:
            return CalcMolFormula(Chem.MolFromSmiles(s))
        except Exception:
            return s
    return f


def ice_union(BASE, PC, ENG, mids, ice_fuse, form, lib_tau, topn):
    """cell 15 の ICE/GL の候補 (engine 2 の 40 本 ∪ PubChem list) の再現 (p084_replay.ice_union と同じ形)"""
    cands = {}
    for m in mids:
        c = []
        e = ENG.get(str(m))
        if e and e.get('smiles'):
            bs, bk = list(BASE[m][0][:topn]), set(BASE[m][1][:topn])
            es = [s for s, k in zip(e['smiles'][:40], e['keys'][:40]) if k not in bk]
            c = list(dict.fromkeys(ice_fuse.ice_candidates(bs + es, [form(s) for s in bs] + [form(s) for s in es], len(bs) + len(es))))
        p = PC.get(m)
        if p and p.get('pc') and BASE[m][2] < lib_tau:
            c = list(dict.fromkeys(c + ice_fuse.ice_candidates(p['pc'], [form(x) for x in p['pc']], 25)))
        if c:
            cands[m] = c
    return cands


def stage_cands(panels):
    import pandas as pd
    import rdkit
    assert rdkit.__version__ == '2025.03.6', rdkit.__version__
    import p070_gate0 as G
    import p079_replay as P79
    form = _form_fn()
    workers = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
    for panel in panels:
        I = P79.build_inputs(panel, workers)
        mids = I['mids']
        E2, gate = eng_e2(panel, I)
        te = pd.read_parquet(os.path.join(ROOT, 'data/processed/p033/panels', panel, 'test.parquet'))
        te['molecule_id'] = te.molecule_id.astype(str)
        has_h = set(te[(te.adduct == '[M+H]+') & (te.ionization_mode == 'positive')].molecule_id)
        C0 = ice_union(I['BASE'], I['PC'], I['ENG'], mids, I['ice_fuse'], form, G.LIB_TAU, G.TOPN)
        C1 = ice_union(I['BASE'], I['PC'], E2, mids, I['ice_fuse'], form, G.LIB_TAU, G.TOPN)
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
        meta = dict(panel=panel, n_mol=len(mids), gate=gate, cand_none=sum(map(len, C0.values())), cand_e2=sum(map(len, C1.values())),
                    miss_gl_mol=len(miss_gl), miss_gl_cand=sum(map(len, miss_gl.values())),
                    miss_ice_mol=len(miss_ice), miss_ice_cand=sum(map(len, miss_ice.values())))
        json.dump(dict(gl=miss_gl, ice=miss_ice), open(os.path.join(od, 'missing.json'), 'w'))
        json.dump(meta, open(os.path.join(od, 'cands_meta.json'), 'w'), indent=1)
        print('[p085 cands]', json.dumps(meta), flush=True)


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
        print('[p085 gpu]', panel, res, flush=True)


def stage_replay(panels):
    import pandas as pd
    import rdkit
    assert rdkit.__version__ == '2025.03.6', rdkit.__version__
    import p076_funnel as F
    import p079_replay as P79
    import p071_replay as R
    cells = F.code_cells()
    workers = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
    for panel in panels:
        t0 = time.time()
        od = os.path.join(OUT, 'replay', panel)
        assert not os.path.exists(os.path.join(od, 'p085_variants.parquet')), f'{od} に出力が既にある'
        os.makedirs(os.path.join(od, 'comp'), exist_ok=True)
        I = P79.build_inputs(panel, workers)
        mids = I['mids']
        pd.DataFrame({'molecule_id': mids, 'smiles': 'CCO'}).to_csv(os.path.join(od, 'comp', 'sample_submission.csv'), index=False)
        E2, gate = eng_e2(panel, I)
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
        V76 = pd.read_parquet(os.path.join(F.OUT, panel, 'p076_variants.parquet'))
        S76 = {v: dict(zip(g.molecule_id.astype(str), g.smiles.astype(str))) for v, g in V76.groupby('variant')}
        MI, allrows, metas = {}, [], {}
        for arm in ('none', 'e2k25'):
            J = dict(I)
            if arm == 'e2k25':
                J.update(ENG=E2, GL=GLa, ICE=ICEa)
            rows, meta = P79.run_arm(panel, J, cells, arm, 1.0, False, set(), MI, od)
            allrows += rows
            S = {}
            for a, st, m, x in rows:
                S.setdefault(st, {})[m] = x
            ic = {st: sum(S[st][m] != S76[st][m] for m in mids) for st in ('v4', 'c19', 'xf', 'post')}
            meta['diff_vs_p076'] = ic
            metas[arm] = meta
            print(f'[p085 replay] {panel} {arm} {meta["secs"]}s diff_vs_p076 {ic} xf {meta["xf"].get("n_moved")} r2 {meta["r2"].get("n_changed")} '
                  f'gl2_missing {meta["gl2_missing_cand"]}', flush=True)
            if arm == 'none':
                assert not any(ic.values()), f'identity (2): none が p076 と違う {ic}'
            else:
                assert ic['v4'] == 0, 'e2k25 で v4 (engine 2 の前の段) が動いた'
        pd.DataFrame(allrows, columns=['arm', 'variant', 'molecule_id', 'smiles']).to_parquet(os.path.join(od, 'p085_variants.parquet'), index=False)
        json.dump(dict(panel=panel, n_mol=len(mids), gate=gate, n_added=n_add, inputs=I['meta'], arms=metas, secs=round(time.time() - t0, 1)),
                  open(os.path.join(od, 'p085_meta.json'), 'w'), indent=1, default=str)
        print(f'[p085 replay] {panel} ALL DONE {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['oracle', 'cands', 'gpu', 'replay'])
    ap.add_argument('--panel', action='append')
    a = ap.parse_args()
    ps = a.panel or list(PANELS)
    {'oracle': stage_oracle, 'cands': stage_cands, 'gpu': stage_gpu, 'replay': stage_replay}[a.stage](ps)
