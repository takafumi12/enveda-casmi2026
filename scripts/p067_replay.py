"""PROP-067 補助 A1: 攻めの本線 (casmi26-p060-src) の cell 15 後半・17・fraggap・19 を、GL の点だけ arm ごとに差し替えて再生する。

p061_e180.py の stage_replay の写し (BASE の作り方・exec の仕方は同じ)。違い:
  - NB は p060-src (code 9 の `def gl_of` 以降 = cell 15 後半、11 = cell 17、13 = fraggap、14 = cell 19)。fraggap の書き出し先だけ手元に
  - 対象 = GL の届く分子 ([M+H]+ を持ち p042 の gl_out に点がある分子)、panel = E180 の 2 つ + MB116
  - GL の arm: REF = p042 の gl_out (identity control: p060 の再生の fg と一致) / O と FT = data/processed/p067/gl/<tag>/<panel>/gl_out.json
  - 診断 (§2.4 (4)、ICE による吸収): 各 arm を ICE_SCORES = {} でも回す (variant 名 <tag>:noICE)
  --stage replay (.venv_fwd、rdkit 2025.3.6)  →  --stage score (.venv、casmi.metric の key で採点)
出力: data/processed/p067/replay/<panel>/{variants.parquet,meta.json}・experiments/evidence/p067-replay/{per_molecule.parquet,summary.json}
"""
import argparse, contextlib, copy, functools, io, json, os, sys, time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
ASSET = os.path.join(ROOT, 'data/processed/kaggle_assets/casmi26-p026-b420-assets')
NB60 = os.path.join(ROOT, 'data/processed/kaggle_push/casmi26-p060-src/casmi26-p060.ipynb')
EV33 = os.path.join(ROOT, 'experiments/evidence/p033-parts')
P033_E180 = os.path.join(ROOT, 'data/processed/p033/local/e180_all1572_variants.parquet')
WK = 'kroot/kaggle/working'
PANELS = {'e180_400': 'data/processed/p042/local/e180_400_ref', 'e180_rest1172': 'data/processed/p042/local/e180_rest1172_ref',
          'mb116': 'data/processed/p042/local/mb116'}
P59 = {p: f'data/processed/p059/local/{p}' for p in PANELS}
P60 = {p: f'data/processed/p060/local/{p}' for p in PANELS}
OUT = os.path.join(ROOT, 'data/processed/p067/replay')
EV = os.path.join(ROOT, 'experiments/evidence/p067-replay')
MAX_UNRESOLVED = 5


def _sk(s):
    from casmi import chem
    try:
        return s, chem.score_key(s)
    except Exception:
        return s, None


def stage_replay(tags):
    from multiprocessing import Pool
    import rdkit
    assert rdkit.__version__ == '2025.03.6', rdkit.__version__
    sys.path.insert(0, os.path.join(ASSET, 'casmi26-v3-models/code'))
    sys.path.append(os.path.join(ASSET, 'casmi26-iceberg'))
    sys.path.append(os.path.join(ASSET, 'casmi26-glacier'))
    from casmi import chem
    import fuse as ice_fuse
    import gl_fuse
    workers = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
    cc = [''.join(c['source']) for c in json.load(open(NB60))['cells'] if c['cell_type'] == 'code']
    pick = lambda f: [c for c in cc if f(c)]
    c15 = pick(lambda c: 'def gl_of(m):' in c and 'CLAW_GL_HEALTH' in c)
    c17 = pick(lambda c: c.startswith('# [PROP-033 置換 A+p4'))
    cfg = pick(lambda c: c.startswith('# [PROP-060 追加: fraggap'))
    c19 = pick(lambda c: c.startswith('# [PROP-042 置換: cell 19'))
    assert len(c15) == len(c17) == len(cfg) == len(c19) == 1
    c15, c17, cfg, c19 = c15[0], c17[0], cfg[0], c19[0]
    assert 'FRAG_GAP.get(str(mid))' in c19
    for panel, work in PANELS.items():
        t0 = time.time()
        wk = os.path.join(ROOT, work, WK)
        od = os.path.join(OUT, panel)
        os.makedirs(od, exist_ok=True)
        assert cfg.count("'/kaggle/working") == 3
        fgc = cfg.replace("'/kaggle/working", "'" + od)
        comp = os.path.join(od, 'comp')
        os.makedirs(comp, exist_ok=True)
        te_all = pd.read_parquet(os.path.join(ROOT, 'data/processed/p033/panels', panel, 'test.parquet'))
        ENG = json.load(open(os.path.join(wk, 'eng_lists.json')))
        PC = json.load(open(os.path.join(wk, 'pc_lists.json')))
        ICE = json.load(open(os.path.join(wk, 'ice_work', 'ice_out.json')))
        GLR = json.load(open(os.path.join(wk, 'gl_work', 'gl_out.json')))
        mids = sorted(m for m, d in GLR.items() if any(v is not None for v in (d or {}).values()))
        assert len(mids) > 50, f'{panel}: GL の届く分子が少ない {len(mids)}'
        te = te_all[te_all.molecule_id.astype(str).isin(set(mids))].copy()
        pd.DataFrame({'molecule_id': mids, 'smiles': 'CCO'}).to_csv(os.path.join(comp, 'sample_submission.csv'), index=False)
        GLS = {'REF': GLR}
        for t in tags:
            GLS[t] = json.load(open(os.path.join(ROOT, f'data/processed/p067/gl/{t}/{panel}/gl_out.json')))
            miss = [m for m in mids if not any(v is not None for v in (GLS[t].get(m) or {}).values())]
            assert len(miss) <= 2, f'{panel} {t}: GL の点が無い分子 {miss[:5]}'
        routes = pd.read_parquet(os.path.join(EV33, f'routes_{panel}.parquet'))
        routes = routes[routes.variant == 'A'].set_index('molecule_id')
        cand = {m: set(ICE.get(m, {}) or {}) | set(GLR.get(m, {}) or {}) for m in mids}
        ref59 = pd.read_parquet(os.path.join(ROOT, P59[panel], WK, 'p059_variants.parquet'))
        fin = [x for s in ref59.smiles for x in str(s).split(';') if x and x != 'CCO']
        if panel.startswith('e180'):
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
        ns0 = dict(np=np, pd=pd, json=json, os=os, sys=sys, time=time, T0=time.time(), chem=chem, ice_fuse=ice_fuse, gl_fuse=gl_fuse,
                   te=te, COMP=comp, MAN={'families': None}, dev='cpu', n_err=0, CLAW_ICE_HEALTH='ICE replay', CLAW_GL_HEALTH='GL replay',
                   LIB_TAU=0.9, REL_TH=600.0, TOPN=60, ICE_LAM=1.0, GL_LAM=1.0, ICE_PC=True, BASE_ICE=False,
                   SLOTS_AGG=[2, 4, 6, 8, 10], SLOTS_GENTLE=[4, 8, 12, 16, 20], __name__='__main__')
        tail = c15[c15.index('def gl_of(m):'):]
        rows, meta = [], {}
        cwd = os.getcwd(); os.chdir(od)
        try:
            for arm in ['REF'] + list(tags):
                for noice in (False, True):
                    name = arm + (':noICE' if noice else '')
                    ns = dict(ns0, ICE_SCORES={} if noice else copy.deepcopy(ICE), GL_SCORES=copy.deepcopy(GLS[arm]),
                              ENG=copy.deepcopy(ENG), PC=copy.deepcopy(PC), BASE=copy.deepcopy(BASE),
                              ice_stats=dict(molecules=0, changed_top25=0, changed_top1=0),
                              gl_stats=dict(molecules=0, changed_vs_ice_top25=0, changed_vs_ice_top1=0))
                    buf = io.StringIO()
                    with contextlib.redirect_stdout(buf):
                        exec(compile(tail, f'{name}:c15tail', 'exec'), ns)
                        exec(compile(c17, f'{name}:c17', 'exec'), ns)
                        exec(compile(fgc, f'{name}:fg', 'exec'), ns)
                        exec(compile(c19, f'{name}:c19', 'exec'), ns)
                    log = buf.getvalue()
                    assert log.count('fused ICE rerank failed') == 0 and 'pc rerank failed' not in log, f'{panel} {name}: except'
                    s = pd.read_csv('submission.csv')
                    rows += [(name, str(m), str(x)) for m, x in zip(s.molecule_id, s.smiles)]
                    meta[name] = dict(changed=int(ns['changed']), n_ice=int(ns['n_ice']), gl_stats={k: int(v) for k, v in ns['gl_stats'].items()},
                                      pc_changed=int(ns['ice_stats'].get('pc_changed', 0)), n_fg=int(ns.get('N_FG_REORDERED', -1)))
        finally:
            os.chdir(cwd)
        V = pd.DataFrame(rows, columns=['variant', 'molecule_id', 'smiles'])
        allsm = [x for s in V.smiles for x in s.split(';') if x and x != 'CCO']
        with Pool(workers) as P:
            km.update(dict(P.map(_sk, sorted(set(x for x in allsm if x not in km)), chunksize=64)))

        def klist(s):
            return [km.get(x) or chem.score_key(x) for x in str(s).split(';') if x and x != 'CCO'][:25]
        # identity control: REF = p060 の再生の fg (GL の届く分子)
        r60 = pd.read_parquet(os.path.join(ROOT, P60[panel], 'p060_variants.parquet'))
        a = V[V.variant == 'REF'].set_index('molecule_id').smiles
        b = r60[r60.variant == 'fg'].set_index('molecule_id').smiles.reindex(a.index)
        same = [klist(x) == klist(y) for x, y in zip(a, b)]
        idn = dict(n=len(same), n_same=int(sum(same)), frac=float(np.mean(same)), mismatch=[m for m, o in zip(a.index, same) if not o][:20])
        V.to_parquet(os.path.join(od, 'variants.parquet'), index=False)
        M = dict(panel=panel, n_mol=len(mids), unresolved=unresolved, identity=idn, arms=meta, secs=round(time.time() - t0, 1))
        json.dump(M, open(os.path.join(od, 'meta.json'), 'w'), indent=1, default=str)
        print(f'[p067 replay] {panel}', json.dumps({k: M[k] for k in ('n_mol', 'identity', 'secs')}, default=str), flush=True)
        assert idn['frac'] >= 0.95, f'identity 不足 {idn}'


def stage_score(tags):
    sys.path.insert(0, os.path.join(ROOT, 'src'))
    from casmi.metric import dedupe_candidates, metric_key, rdkit_version_ok, paired_delta_ci
    from rdkit import Chem
    from p047_analyze import is_peptide
    assert rdkit_version_ok()
    kc = {}

    def mk(g):
        if g not in kc:
            kc[g] = metric_key(g)
        return kc[g]
    sib = pd.read_parquet(os.path.join(ROOT, 'experiments/evidence/p067-data/e180_sib.parquet')) \
        if os.path.exists(os.path.join(ROOT, 'experiments/evidence/p067-data/e180_sib.parquet')) else None
    rows = []
    for panel in PANELS:
        V = pd.read_parquet(os.path.join(OUT, panel, 'variants.parquet'))
        truth = pd.read_parquet(os.path.join(ROOT, 'data/processed/p033/panels', panel, 'truth.parquet'))
        tk = dict(zip(truth.molecule_id.astype(str), truth.key))
        ts = dict(zip(truth.molecule_id.astype(str), truth.smiles))
        S = {v: dict(zip(g.molecule_id.astype(str), g.smiles)) for v, g in V.groupby('variant')}
        for m in S['REF']:
            rec = dict(panel=panel, molecule_id=m,
                       peptide=bool(is_peptide(Chem.MolFromSmiles(ts[m]))) if panel == 'mb116' else False)
            for v in S:
                ks = [mk(g) for g in dedupe_candidates([x for x in str(S[v][m]).split(';') if x and x != 'CCO'], 25)]
                rec[f'rr_{v}'] = 1.0 / (ks.index(tk[m]) + 1) if tk[m] in ks else 0.0
            rows.append(rec)
    df = pd.DataFrame(rows)
    if sib is not None:
        df = df.merge(sib[['molecule_id', 'maxsim_train']], on='molecule_id', how='left')
    os.makedirs(EV, exist_ok=True)
    df.to_parquet(os.path.join(EV, 'per_molecule.parquet'), index=False)
    layers = {'E180': df.panel.str.startswith('e180'), 'MB116': df.panel.eq('mb116'),
              'MB116_nonpep': df.panel.eq('mb116') & ~df.peptide}
    if 'maxsim_train' in df:
        layers['E180_nosib'] = df.panel.str.startswith('e180') & df.maxsim_train.lt(0.7)
    out = {}
    for name, msk in layers.items():
        d = df[msk]
        out[name] = {'n': int(len(d)), 'mrr': {v: round(float(d[f'rr_{v}'].mean()), 4) for v in ['REF', 'O'] + tags}}
        for v in tags:
            for sfx in ('', ':noICE'):
                if f'rr_{v}{sfx}' in d and f'rr_O{sfx}' in d:
                    m_, (lo, hi) = paired_delta_ci(d[f'rr_O{sfx}'].to_numpy(), d[f'rr_{v}{sfx}'].to_numpy())
                    out[name][f'd_{v}{sfx}'] = dict(d=round(m_, 4), ci=[round(lo, 4), round(hi, 4)],
                                                   up=int((d[f'rr_{v}{sfx}'] > d[f'rr_O{sfx}']).sum()), down=int((d[f'rr_{v}{sfx}'] < d[f'rr_O{sfx}']).sum()))
    json.dump(out, open(os.path.join(EV, 'summary.json'), 'w'), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['replay', 'score'])
    ap.add_argument('--tags', required=True, help='O と FT の tag (例 O,F25_s1,F50_s1)')
    a = ap.parse_args()
    tags = a.tags.split(',')
    assert tags[0] == 'O'
    {'replay': stage_replay, 'score': stage_score}[a.stage](tags)
