"""PROP-061 gate 0 の E180 部分: 攻めの本線 (casmi26-p059-src) の cell 15 後半・cell 17・cell 19 を、GL の点の 3 案で再生する。

  --stage gl      (GPU、.venv_fwd) E180 の [M+Na]+ を持つ分子について、Ahmed の gl_runner で [M+Na]+ の spectrum だけの GL を出す。
                  候補 = p042 の再生 (*_ref) の ICE の点の候補 (= 攻めの ICE/GL の入力と同じ候補集合)、spectrum = build_ice_input の [M+Na]+ だけ
  --stage replay  (CPU、.venv_fwd) arm ごとに GL_SCORES を差し替え、p059 の NB の code cell 9 の後半 (`def gl_of` 以降)・11・13 を exec。
                  H = p042 の gl_out ([M+H]+ だけ、今) / B = H + Na 専用分子に Na の GL / A = [M+Na]+ を持つ分子は H と Na の
                  spectrum 数の重み付き平均 (= gl_runner の既定の「被覆 spectrum の平均」、候補ごとの予測失敗は無視) 、Na 専用は Na
                  BASE は p046_replay と同じ作り方 (PROP-033 routes の A の key → SMILES)。対象は [M+Na]+ を持つ分子だけ (分子ごとに独立な段)
                  identity = arm H の最終 list が p059 の再生の A+p4+q1q2+mf と chem.score_key の list で一致する割合 (p061-prereg: ≥ 0.95)
出力: data/processed/p061/e180/<panel>/ (gl_na/gl_out.json・p061_variants.parquet・p061_diag.parquet・p061_replay_meta.json)
usage: CUDA_VISIBLE_DEVICES=1 CASMI_MEM_GB=0 scripts/run_limited.sh --cores 4 .venv_fwd/bin/python scripts/p061_e180.py --stage gl
       CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p061_e180.py --stage replay
"""
import argparse, contextlib, copy, functools, io, json, os, sys, time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
ASSET = os.path.join(ROOT, 'data/processed/kaggle_assets/casmi26-p026-b420-assets')
sys.path.insert(0, os.path.join(ASSET, 'casmi26-v3-models/code'))
sys.path.append(os.path.join(ASSET, 'casmi26-iceberg'))
sys.path.append(os.path.join(ASSET, 'casmi26-glacier'))
from casmi import chem  # noqa: E402
import fuse as ice_fuse  # noqa: E402
import gl_fuse  # noqa: E402

NB59 = os.path.join(ROOT, 'data/processed/kaggle_push/casmi26-p059-src/casmi26-p059.ipynb')
EV33 = os.path.join(ROOT, 'experiments/evidence/p033-parts')
P033_E180 = os.path.join(ROOT, 'data/processed/p033/local/e180_all1572_variants.parquet')
WK = 'kroot/kaggle/working'
PANELS = {'e180_400': 'data/processed/p042/local/e180_400_ref', 'e180_rest1172': 'data/processed/p042/local/e180_rest1172_ref'}
P59 = {'e180_400': 'data/processed/p059/local/e180_400', 'e180_rest1172': 'data/processed/p059/local/e180_rest1172'}
OUT = os.path.join(ROOT, 'data/processed/p061/e180')
H, NA = '[M+H]+', '[M+Na]+'
MAX_UNRESOLVED = 5


def na_mols(te):
    ad = te.groupby(te.molecule_id.astype(str)).adduct.agg(set)
    return {m: (H in s) for m, s in ad.items() if NA in s}       # {mid: [M+H]+ もあるか}


def stage_gl():
    for panel, work in PANELS.items():
        wk = os.path.join(ROOT, work, WK)
        te = pd.read_parquet(os.path.join(ROOT, 'data/processed/p033/panels', panel, 'test.parquet'))
        ICE = json.load(open(os.path.join(wk, 'ice_work', 'ice_out.json')))
        nm = na_mols(te)
        cands = {m: list(ICE.get(m) or {}) for m in nm}
        miss = [m for m, c in cands.items() if not c]
        assert len(miss) <= 2, f'{panel}: ICE の候補が無い Na 分子 {miss}'
        items = ice_fuse.build_ice_input(te[te.molecule_id.astype(str).isin(nm)], {m: c for m, c in cands.items() if c})
        items = [dict(it, spectra=[s for s in it['spectra'] if s.get('adduct') == NA]) for it in items]
        items = [it for it in items if it['spectra']]
        assert len(items) >= len(nm) - 2, (panel, len(items), len(nm))
        wd = os.path.join(OUT, panel, 'gl_na')
        os.makedirs(wd, exist_ok=True)
        out = gl_fuse.run_gl(os.path.join(ASSET, 'casmi26-glacier'), items, workdir=wd, device='cuda', budget_s=4000,
                             site=os.path.join(wk, 'ice_site'), wheels=os.path.join(ASSET, 'casmi26-iceberg', 'wheels'))
        n_sc = sum(1 for d in out.values() if any(v is not None for v in d.values()))
        print(f'[p061 gl] {panel}: Na 分子 {len(nm)} 入力 {len(items)} 採点 {n_sc}', flush=True)
        assert n_sc >= len(items) - 2, f'{panel}: GL-Na の採点分子が足りない ({n_sc}/{len(items)})'


def _sk(s):
    try:
        return s, chem.score_key(s)
    except Exception:
        return s, None


def arm_gl(GLH, GLN, nm, te):
    nsp = te[te.adduct.isin([H, NA]) & (te.ionization_mode == 'positive')].groupby([te.molecule_id.astype(str), 'adduct']).size()
    B = copy.deepcopy(GLH)
    A = copy.deepcopy(GLH)
    for m, has_h in nm.items():
        na = GLN.get(m) or {}
        if not has_h:
            B[m] = dict(na); A[m] = dict(na)
            continue
        h = GLH.get(m) or {}
        wh, wn = int(nsp.get((m, H), 0)), int(nsp.get((m, NA), 0))
        assert wh > 0 and wn > 0, m
        mix = {}
        for c in set(h) | set(na):
            parts = [(v, w) for v, w in ((h.get(c), wh), (na.get(c), wn)) if v is not None]
            mix[c] = float(sum(v * w for v, w in parts) / sum(w for _, w in parts)) if parts else None
        A[m] = mix
    return {'H': GLH, 'A': A, 'B': B}


def stage_replay():
    from multiprocessing import Pool
    import rdkit
    assert rdkit.__version__ == '2025.03.6', rdkit.__version__
    workers = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
    nb = json.load(open(NB59))
    cc = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
    c15 = [c for c in cc if 'def gl_of(m):' in c and 'CLAW_GL_HEALTH' in c]
    c17 = [c for c in cc if c.startswith('# [PROP-033 置換 A+p4')]
    c19 = [c for c in cc if c.startswith('# [PROP-042 置換: cell 19')]
    assert len(c15) == len(c17) == len(c19) == 1
    c15, c17, c19 = c15[0], c17[0], c19[0]
    for panel, work in PANELS.items():
        t0 = time.time()
        wk = os.path.join(ROOT, work, WK)
        od = os.path.join(OUT, panel)
        assert not os.path.exists(os.path.join(od, 'p061_variants.parquet')), f'{od} に出力が既にある'
        comp = os.path.join(od, 'comp')
        os.makedirs(comp, exist_ok=True)
        te_all = pd.read_parquet(os.path.join(ROOT, 'data/processed/p033/panels', panel, 'test.parquet'))
        nm = na_mols(te_all)
        mids = sorted(nm)
        te = te_all[te_all.molecule_id.astype(str).isin(nm)].copy()
        pd.DataFrame({'molecule_id': mids, 'smiles': 'CCO'}).to_csv(os.path.join(comp, 'sample_submission.csv'), index=False)
        ENG = json.load(open(os.path.join(wk, 'eng_lists.json')))
        PC = json.load(open(os.path.join(wk, 'pc_lists.json')))
        ICE = json.load(open(os.path.join(wk, 'ice_work', 'ice_out.json')))
        GLH = json.load(open(os.path.join(wk, 'gl_work', 'gl_out.json')))
        GLN = json.load(open(os.path.join(OUT, panel, 'gl_na', 'gl_out.json')))
        GLS = arm_gl(GLH, GLN, nm, te)
        routes = pd.read_parquet(os.path.join(EV33, f'routes_{panel}.parquet'))
        routes = routes[routes.variant == 'A'].set_index('molecule_id')
        # ---- BASE (p046_replay と同じ: key → SMILES は ICE/GL の候補 → pool → 最終 list の順)
        cand = {m: set(ICE.get(m, {}) or {}) | set(GLH.get(m, {}) or {}) | set(GLN.get(m, {}) or {}) for m in mids}
        ref59 = pd.read_parquet(os.path.join(ROOT, P59[panel], WK, 'p059_variants.parquet'))
        fin = [x for s in ref59.smiles for x in str(s).split(';') if x and x != 'CCO']
        v33 = pd.read_parquet(P033_E180, columns=['molecule_id', 'smiles'])
        fin += [x for s in v33[v33.molecule_id.isin(mids)].smiles for x in str(s).split(';') if x and x != 'CCO']
        with Pool(workers) as P:
            km = dict(P.map(_sk, sorted(set([s for c in cand.values() for s in c] + fin)), chunksize=64))
        base_keys = {k for m in mids for k in routes.at[m, 'base']}
        pool = pd.read_parquet(os.path.join(ASSET, 'casmi26-v2-pool/pool_meta.parquet'), columns=['key', 'smiles'])
        pool = pool[pool.key.isin(base_keys)].drop_duplicates('key').set_index('key').smiles.to_dict()
        glob_k = {}
        for s in fin:
            if km.get(s):
                glob_k.setdefault(km[s], s)
        unresolved, BASE = [], {}
        for m in mids:
            loc = {}
            for s in cand[m]:
                if km.get(s):
                    loc.setdefault(km[s], s)
            smis, keys = [], []
            for k in routes.at[m, 'base']:
                s = loc.get(k) or pool.get(k) or glob_k.get(k)
                if s is None:
                    unresolved.append(dict(molecule_id=m, key=k, pos=len(smis) + 1))
                    s = 'C' * (40 + len(unresolved))
                smis.append(s); keys.append(k)
            BASE[m] = (smis, keys, float(routes.at[m, 'lib_max']), [0.0] * len(smis), [''] * len(smis))
        assert len(unresolved) <= MAX_UNRESOLVED, unresolved
        from rdkit.Chem.rdMolDescriptors import CalcMolFormula
        from rdkit import Chem

        def _form(s):
            try:
                return CalcMolFormula(Chem.MolFromSmiles(s))
            except Exception:
                return s
        for m in mids:
            p = PC.get(m)
            if p and p.get('pc') and BASE[m][2] < 0.9:
                p['pc_form'] = [_form(x) for x in p['pc']]
        if not hasattr(chem.score_key, 'cache_info'):
            chem.score_key = functools.lru_cache(maxsize=None)(chem.score_key)
        ns0 = dict(np=np, pd=pd, json=json, os=os, time=time, T0=time.time(), chem=chem, ice_fuse=ice_fuse, gl_fuse=gl_fuse,
                   te=te, COMP=comp, MAN={'families': None}, dev='cpu', n_err=0, CLAW_ICE_HEALTH='ICE replay', CLAW_GL_HEALTH='GL replay',
                   LIB_TAU=0.9, REL_TH=600.0, TOPN=60, ICE_LAM=1.0, GL_LAM=1.0, ICE_PC=True, BASE_ICE=False,
                   SLOTS_AGG=[2, 4, 6, 8, 10], SLOTS_GENTLE=[4, 8, 12, 16, 20])
        tail = c15[c15.index('def gl_of(m):'):]
        rows, meta = [], {}
        cwd = os.getcwd(); os.chdir(od)
        try:
            for arm in ('H', 'A', 'B'):
                ns = dict(ns0, ICE_SCORES=copy.deepcopy(ICE), GL_SCORES=copy.deepcopy(GLS[arm]), ENG=copy.deepcopy(ENG),
                          PC=copy.deepcopy(PC), BASE=copy.deepcopy(BASE),
                          ice_stats=dict(molecules=0, changed_top25=0, changed_top1=0),
                          gl_stats=dict(molecules=0, changed_vs_ice_top25=0, changed_vs_ice_top1=0))
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    exec(compile(tail, f'{arm}:c15tail', 'exec'), ns)
                    exec(compile(c17, f'{arm}:c17', 'exec'), ns)
                    exec(compile(c19, f'{arm}:c19', 'exec'), ns)
                log = buf.getvalue()
                assert log.count('fused ICE rerank failed') == 0 and 'pc rerank failed' not in log, f'{panel} {arm}: except'
                s = pd.read_csv('submission.csv')
                rows += [(arm, str(m), str(x)) for m, x in zip(s.molecule_id, s.smiles)]
                meta[arm] = dict(merge=dict(ns['stats']), changed=int(ns['changed']), n_ice=int(ns['n_ice']),
                                 gl_stats={k: int(v) for k, v in ns['gl_stats'].items()},
                                 pc_changed=int(ns['ice_stats'].get('pc_changed', 0)))
        finally:
            os.chdir(cwd)
        V = pd.DataFrame(rows, columns=['variant', 'molecule_id', 'smiles'])
        allsm = [x for s in V.smiles for x in s.split(';') if x and x != 'CCO']
        with Pool(workers) as P:
            km.update(dict(P.map(_sk, sorted(set(x for x in allsm if x not in km)), chunksize=64)))

        def klist(s):
            return [km.get(x) or chem.score_key(x) for x in str(s).split(';') if x and x != 'CCO'][:25]
        a = V[V.variant == 'H'].set_index('molecule_id').smiles
        b = ref59[ref59.variant == 'A+p4+q1q2+mf'].set_index('molecule_id').smiles.reindex(a.index)
        same = [klist(x) == klist(y) for x, y in zip(a, b)]
        idn = dict(n=len(same), n_same=int(sum(same)), frac=float(np.mean(same)), mismatch=[m for m, o in zip(a.index, same) if not o])
        # 診断: 層・正解が PubChem list にあるか (key は runner の版の chem.score_key、記述用)
        truth = pd.read_parquet(os.path.join(ROOT, 'data/processed/p033/panels', panel, 'truth.parquet'))
        tk = dict(zip(truth.molecule_id.astype(str), truth.key))
        diag = []
        for m in mids:
            p = PC.get(m) or {}
            pk = set((p.get('pc_keys') or [])[:25])
            diag.append(dict(molecule_id=m, layer='both' if nm[m] else 'na_only', truth_in_pc=tk[m] in pk,
                             has_gl_h=any(v is not None for v in (GLH.get(m) or {}).values()),
                             has_gl_na=any(v is not None for v in (GLN.get(m) or {}).values()),
                             ice_finite=any(v is not None for v in (ICE.get(m) or {}).values()), lib_max=float(BASE[m][2])))
        pd.DataFrame(diag).to_parquet(os.path.join(od, 'p061_diag.parquet'), index=False)
        V.to_parquet(os.path.join(od, 'p061_variants.parquet'), index=False)
        M = dict(panel=panel, n_mol=len(mids), unresolved=unresolved, identity=idn, arms=meta, secs=round(time.time() - t0, 1))
        json.dump(M, open(os.path.join(od, 'p061_replay_meta.json'), 'w'), indent=1, default=str)
        print(f'[p061 replay] {panel}', json.dumps(M, default=str), flush=True)
        assert idn['frac'] >= 0.95, f'identity 不足 {idn}'


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['gl', 'replay'])
    s = ap.parse_args().stage
    {'gl': stage_gl, 'replay': stage_replay}[s]()
