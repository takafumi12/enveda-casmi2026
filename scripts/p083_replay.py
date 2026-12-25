"""PROP-083 gate 0 の後段: engine 1 の腕 (scripts/p083_e1gen.py の出力) を攻めの本線 p071 の全段の再生 (PROP-076/079 の仕組み) に通す。
規則 experiments/evidence/p083-prereg/rules.json。

stage cands (CPU, .venv_fwd): 腕ごとに cell 15 の ICE/GL の候補 (ICE_UNION = engine 1 の 60 本 (forms は NB と同じ '|gen' つき) + engine 2 の 40 本、
  PubChem list の分は腕に依らない) を再現し、保存物 (p042 の ice_out/gl_out ∪ p071 で足した点) に無い文字列を数える。
  GL = [M+H]+ のある分子、ICE = GL の点が無い分子 (cell 19 で ICE が効く分子) だけ。identity (1): n6 の先頭 25 本の key = routes A の base
stage gpu (GPU, .venv_fwd): 足りない候補 (全腕の和集合) だけ GL / ICE を p071_replay.stage_gpu と同じ runner・site で点付け
stage replay (CPU, .venv_fwd): p079_replay.build_inputs で入力を 1 回作り、腕ごとに BASE (先頭 25 本、文字列は n6 の BASE の同じ key の文字列を優先) と
  GL/ICE (保存物 ∪ 足した点) を替えて p079_replay.run_arm で exec。identity (2): n6 の v4/c19/xf/post = p076 の保存物 (全分子)
出力: data/processed/p083/{cands,add,replay}/<panel>/
usage:
  CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p083_replay.py --stage cands
  CUDA_VISIBLE_DEVICES=1 CASMI_MEM_GB=0 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p083_replay.py --stage gpu --panel mb116
  CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p083_replay.py --stage replay --panel mb116
"""
import argparse, copy, glob, json, os, pickle, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

OUT = os.path.join(ROOT, 'data/processed/p083')
PANELS = ('e180_400', 'e180_rest1172', 'mb116')
ARMS = ('n6', 'n12', 'n20', 'n30', 'n20c')


def load_engine(panel):
    res, metas = {}, []
    fs = sorted(glob.glob(os.path.join(OUT, 'engine', panel, 'c*of*', 'p083_engine.pkl')))
    assert fs, panel
    n = int(fs[0].split('of')[-1].split('/')[0])
    assert len(fs) == n, (panel, fs)
    for f in fs:
        d = pickle.load(open(f, 'rb'))
        metas.append(d['meta'])
        for arm, dd in d['res'].items():
            res.setdefault(arm, {}).update(dd)
    return res, metas


def check_routes(panel, res):
    import pandas as pd
    r = pd.read_parquet(os.path.join(ROOT, 'experiments/evidence/p033-parts', f'routes_{panel}.parquet'))
    r = r[r.variant == 'A'].set_index('molecule_id')
    bad = [m for m in r.index if list(r.at[m, 'base']) != res['n6'][str(m)]['keys'][:25]]
    assert set(map(str, r.index)) == set(res['n6']), (panel, len(r), len(res['n6']))
    return bad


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


def union_cands(e1, eng, ice_fuse, form, topn=60):
    """cell 15 の ICE_UNION (NB の文字列どおり: bf = BASE[m][4][:TOPN] = engine 1 の forms、'|gen' は別の群)"""
    if not eng or not eng.get('smiles'):
        return []
    bs, bk, bf = list(e1['smis'][:topn]), set(e1['keys'][:topn]), list(e1['forms'][:topn])
    es = [s for s, k in zip(eng['smiles'][:40], eng['keys'][:40]) if k not in bk]
    return ice_fuse.ice_candidates(bs + es, bf + [form(s) for s in es], len(bs) + len(es))


def stage_cands(panels):
    import pandas as pd
    import rdkit
    assert rdkit.__version__ == '2025.03.6', rdkit.__version__
    import p070_gate0 as G
    import p071_replay as R
    _, ice_fuse, _ = R._mods()
    form = _form_fn()
    for panel in panels:
        res, metas = load_engine(panel)
        bad = check_routes(panel, res)
        print(f'[p083 cands] {panel} identity n6 vs routes A: mismatch {len(bad)} {bad[:5]}', flush=True)
        # rules_amend_1: 不一致は engine の履歴の数値の揺れとして 0.5% まで (id_noise)
        assert len(bad) <= 0.005 * len(res['n6']), f'{panel}: identity (1) 不一致 {len(bad)} > 0.5%'
        wk = os.path.join(ROOT, G.PANELS[panel], G.WK)
        ICE = json.load(open(os.path.join(wk, 'ice_work', 'ice_out.json')))
        GL = json.load(open(os.path.join(wk, 'gl_work', 'gl_out.json')))
        od71 = R.pdir(panel)
        for name, D in (('gl', GL), ('ice', ICE)):
            for m, d in R._load_add(od71, name).items():
                D.setdefault(m, {}).update({c: v for c, v in d.items() if c not in D.get(m, {})})
        ENG = R.eng('new', panel)
        te = pd.read_parquet(os.path.join(ROOT, 'data/processed/p033/panels', panel, 'test.parquet'))
        te['molecule_id'] = te.molecule_id.astype(str)
        has_h = set(te[(te.adduct == '[M+H]+') & (te.ionization_mode == 'positive')].molecule_id)
        mids = list(res['n6'])
        C6 = {m: union_cands(res['n6'][m], ENG.get(m), ice_fuse, form) for m in mids}
        rep = dict(n6_cand=sum(map(len, C6.values())),
                   n6_not_in_gl=sum(sum(c not in (GL.get(m) or {}) for c in C6[m]) for m in mids if m in has_h),
                   n6_not_in_ice=sum(sum(c not in (ICE.get(m) or {}) for c in C6[m]) for m in mids))
        miss_gl, miss_ice, per_arm = {}, {}, {}
        for arm in ARMS:
            if arm not in res:
                continue
            n_new = n_gl = n_ice = 0
            for m in mids:
                c = union_cands(res[arm][m], ENG.get(m), ice_fuse, form)
                new = [x for x in c if x not in set(C6[m])]
                n_new += len(new)
                g = [x for x in new if x not in (GL.get(m) or {})]
                if g and m in has_h:
                    miss_gl.setdefault(m, []).extend(x for x in g if x not in miss_gl.get(m, []))
                    n_gl += len(g)
                gl_any = any(v is not None for v in (GL.get(m) or {}).values())
                i = [x for x in new if x not in (ICE.get(m) or {})]
                if i and not gl_any:
                    miss_ice.setdefault(m, []).extend(x for x in i if x not in miss_ice.get(m, []))
                    n_ice += len(i)
            per_arm[arm] = dict(cand=sum(len(union_cands(res[arm][m], ENG.get(m), ice_fuse, form)) for m in mids),
                                new_vs_n6=n_new, miss_gl=n_gl, miss_ice=n_ice)
        od = os.path.join(OUT, 'cands', panel)
        os.makedirs(od, exist_ok=True)
        meta = dict(panel=panel, n_mol=len(mids), id_noise=bad, engine_meta=metas, recon_n6=rep, per_arm=per_arm,
                    miss_gl_mol=len(miss_gl), miss_gl_cand=sum(map(len, miss_gl.values())),
                    miss_ice_mol=len(miss_ice), miss_ice_cand=sum(map(len, miss_ice.values())))
        json.dump(dict(gl=miss_gl, ice=miss_ice), open(os.path.join(od, 'missing.json'), 'w'))
        json.dump(meta, open(os.path.join(od, 'cands_meta.json'), 'w'), indent=1)
        print('[p083 cands]', panel, json.dumps({k: v for k, v in meta.items() if k != 'engine_meta'}), flush=True)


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
        res = {}
        t0 = time.time()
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
        print('[p083 gpu]', panel, res, flush=True)


def stage_replay(panels, arms):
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
        assert not os.path.exists(os.path.join(od, 'p083_variants.parquet')), f'{od} に出力が既にある'
        os.makedirs(os.path.join(od, 'comp'), exist_ok=True)
        res, _ = load_engine(panel)
        I = P79.build_inputs(panel, workers)
        mids = I['mids']
        assert set(mids) == set(res['n6']), panel
        pd.DataFrame({'molecule_id': mids, 'smiles': 'CCO'}).to_csv(os.path.join(od, 'comp', 'sample_submission.csv'), index=False)
        # identity (3): n6 の BASE の key 列 = 自前 engine の n6 の先頭 25 本 (rules_amend_1: id_noise の分子だけ違ってよい)
        noise = set(json.load(open(os.path.join(OUT, 'cands', panel, 'cands_meta.json')))['id_noise'])
        bad3 = [m for m in mids if list(I['BASE'][m][1]) != res['n6'][m]['keys'][:25]]
        assert set(bad3) == noise, f'{panel}: identity (3) {sorted(set(bad3) ^ noise)[:3]}'
        str_diff = sum(a != b for m in mids for a, b in zip(I['BASE'][m][0], res['n6'][m]['smis'][:25]))
        add = os.path.join(OUT, 'add', panel)
        GLa, ICEa = copy.deepcopy(I['GL']), copy.deepcopy(I['ICE'])
        n_add = {}
        for name, D in (('gl', GLa), ('ice', ICEa)):
            k = 0
            for m, d in R._load_add(add, name).items():
                tg = D.setdefault(m, {})
                for c, v in d.items():
                    if c not in tg:
                        tg[c] = v; k += 1
            n_add[name] = k
        V76 = pd.read_parquet(os.path.join(F.OUT, panel, 'p076_variants.parquet'))
        S76 = {v: dict(zip(g.molecule_id.astype(str), g.smiles.astype(str))) for v, g in V76.groupby('variant')}
        MI, allrows, metas, base_rows = {}, [], {}, []
        for arm in arms:
            J = dict(I)
            if True:      # rules_amend_1: n6 も自前の engine の n6 から作る (id_noise 以外は p079 の BASE と同じ)
                B = {}
                for m in mids:
                    loc = dict(zip(I['BASE'][m][1], I['BASE'][m][0]))
                    e = res[arm][m]
                    sm = [loc.get(k, s) for s, k in zip(e['smis'][:25], e['keys'][:25])]
                    B[m] = (sm, list(e['keys'][:25]), I['BASE'][m][2], [0.0] * len(sm), [''] * len(sm))
                    assert abs(e['lib_max'] - I['BASE'][m][2]) < 1e-6, (m, e['lib_max'], I['BASE'][m][2])
                if arm != 'n6':
                    J.update(GL=GLa, ICE=ICEa)
            if arm == 'n6':
                same = [m for m in mids if B[m][0] == list(I['BASE'][m][0]) and B[m][1] == list(I['BASE'][m][1])]
                assert set(mids) - set(same) == noise, f'{panel}: n6 の BASE が id_noise 以外で p079 と違う'
            J['BASE'] = B
            base_rows += [(arm, m, ';'.join(B[m][0])) for m in mids]
            rows, meta = P79.run_arm(panel, J, cells, arm, 1.0, False, set(), MI, od)
            allrows += rows
            S = {}
            for a, st, m, x in rows:
                S.setdefault(st, {})[m] = x
            ic = {st: sum(S[st][m] != S76[st][m] for m in mids) for st in ('v4', 'c19', 'xf', 'post')}
            ic_out = {st: sum(S[st][m] != S76[st][m] for m in mids if m not in noise) for st in ic}
            meta['diff_vs_p076'] = ic
            meta['diff_vs_p076_outside_noise'] = ic_out
            metas[arm] = meta
            print(f'[p083 replay] {panel} {arm} {meta["secs"]}s diff_vs_p076 {ic} merge {meta["merge"]} gl2_missing {meta["gl2_missing_cand"]}', flush=True)
            if arm == 'n6':
                assert not any(ic_out.values()), f'identity (2): id_noise の外で p076 と違う {ic_out}'
        V = pd.DataFrame(allrows, columns=['arm', 'variant', 'molecule_id', 'smiles'])
        V = pd.concat([V, pd.DataFrame(base_rows, columns=['arm', 'molecule_id', 'smiles']).assign(variant='base25')], ignore_index=True)
        V.to_parquet(os.path.join(od, 'p083_variants.parquet'), index=False)
        json.dump(dict(panel=panel, n_mol=len(mids), id_noise=sorted(noise), n_base_str_diff_n6=int(str_diff), n_added=n_add, inputs=I['meta'], arms=metas,
                       secs=round(time.time() - t0, 1)), open(os.path.join(od, 'p083_meta.json'), 'w'), indent=1, default=str)
        print(f'[p083 replay] {panel} ALL DONE {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['cands', 'gpu', 'replay'])
    ap.add_argument('--panel', action='append')
    ap.add_argument('--arms', default=','.join(ARMS))
    a = ap.parse_args()
    ps = a.panel or list(PANELS)
    {'cands': lambda: stage_cands(ps), 'gpu': lambda: stage_gpu(ps), 'replay': lambda: stage_replay(ps, a.arms.split(','))}[a.stage]()
