"""PROP-047: MB116 で攻めの本線 A+p4+q1q2 の段ごとの list を CPU で再生して保存する (採点経路の外の診断)。

重い段は回さない。p042 の gate の作業 dir (data/processed/p042/local/mb116) の eng_lists.json・pc_lists.json・ice/gl_out.json と
PROP-033 の routes (engine 1 の μ 後の上位 25 の key と lib_max) を読むだけ。BASE の SMILES の引き方は PROP-046 の
scripts/p046_replay.py と同じ規則 (ICE/GL の候補 → v2 pool → 変種の最終 list) をここに複製した (p046 のファイルは import しない)。
b421 の cell 15 の後半 → cell 17 (A+p4) → cell 19 (q1q2) を exec し、cell 19 の融合 list (GL の前) は fuse2 を同じ入力で呼んで作る。
配線の検査: 再生した A+p4+q1q2 の最終 list が p042_variants.parquet の同名の変種と chem.score_key の list で 116/116 一致 (assert)。
出力: data/processed/p047/replay/stages.parquet (molecule_id, stage, rank, smiles, ekey)・gl_ice.parquet (molecule_id, smiles, ekey, gl, ice)・
      replay_meta.json。stage = e1 (μ 後の上位 25) / e2 (上位 40) / pc (cell 15 の並べ替え後、merge に入る分子だけ) / v4 (cell 17 の後) /
      fused (fuse2 n=80、GL の前) / final (cell 19 の後 = 提出の 25 本)
usage: CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p047_replay.py
"""
import contextlib, copy, functools, io, json, os, sys, time
from multiprocessing import Pool

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
ASSET = os.path.join(ROOT, 'data/processed/kaggle_assets/casmi26-p026-b420-assets')
sys.path.insert(0, os.path.join(ASSET, 'casmi26-v3-models/code'))
sys.path.append(os.path.join(ASSET, 'casmi26-iceberg'))
sys.path.append(os.path.join(ASSET, 'casmi26-glacier'))
from casmi import chem                                   # noqa: E402  (b421 の cell 19 と同じ chem)
import fuse as ice_fuse                                  # noqa: E402
import gl_fuse                                           # noqa: E402
from p033_make_nb_a4 import OLD as P4_OLD, NEW as P4_NEW  # noqa: E402
from p042_parts import Q1, Q2, replace_nth               # noqa: E402

B421 = os.path.join(ROOT, 'data/external/pub420/casmi26-b421/casmi26-b421.ipynb')
WK = os.path.join(ROOT, 'data/processed/p042/local/mb116/kroot/kaggle/working')
COMP = os.path.join(ROOT, 'data/processed/p033/panels/mb116')
ROUTES = os.path.join(ROOT, 'experiments/evidence/p033-parts/routes_mb116.parquet')
OUT = os.path.join(ROOT, 'data/processed/p047/replay')
LIB_TAU = 0.9


def _sk(s):
    try:
        return s, chem.score_key(s)
    except Exception:
        return s, None


def keymap(smis, workers):
    with Pool(workers) as P:
        return dict(P.map(_sk, sorted(set(smis)), chunksize=64))


def main():
    import rdkit
    assert rdkit.__version__ == '2025.03.6', rdkit.__version__
    workers = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    nb = json.load(open(B421))
    cells = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
    assert len(cells) == 10
    ENG = json.load(open(os.path.join(WK, 'eng_lists.json')))
    PC = json.load(open(os.path.join(WK, 'pc_lists.json')))
    ICE = json.load(open(os.path.join(WK, 'ice_work', 'ice_out.json')))
    GL = json.load(open(os.path.join(WK, 'gl_work', 'gl_out.json')))
    ref = pd.read_parquet(os.path.join(WK, 'p042_variants.parquet'))
    routes = pd.read_parquet(ROUTES)
    routes = routes[routes.variant == 'A'].set_index('molecule_id')
    te = pd.read_parquet(os.path.join(COMP, 'test.parquet'), columns=['molecule_id', 'adduct'])
    mids = list(te.molecule_id.unique())
    assert set(mids) == set(routes.index) and len(mids) == 116
    cand = {m: set(ICE.get(m, {}) or {}) | set(GL.get(m, {}) or {}) for m in mids}
    fin = [x for s in ref.smiles for x in str(s).split(';') if x and x != 'CCO']
    kmp = os.path.join(OUT, 'km_cache.pkl')            # chem.score_key は大きいペプチドで遅い (1 回目 ~35 分) → 再実行用に保存
    import pickle
    km = pickle.load(open(kmp, 'rb')) if os.path.exists(kmp) else {}
    need = [s for s in set([s for c in cand.values() for s in c] + fin) if s not in km]
    km.update(keymap(need, workers))
    base_keys = {k for m in mids for k in routes.at[m, 'base']}
    pool = pd.read_parquet(os.path.join(ASSET, 'casmi26-v2-pool/pool_meta.parquet'), columns=['key', 'smiles'])
    pool = pool[pool.key.isin(base_keys)].drop_duplicates('key').set_index('key').smiles.to_dict()
    glob_k = {}
    for s in fin:
        if km.get(s):
            glob_k.setdefault(km[s], s)
    src_n = dict(cand=0, pool=0, final=0, missing=0)
    BASE = {}
    for m in mids:
        loc = {}
        for s in sorted(cand[m]):        # 集合の反復順は hash seed で変わる → 並べてから (同じ key の SMILES が 2 個ある分子がある)
            if km.get(s):
                loc.setdefault(km[s], s)
        smis, keys = [], []
        for k in routes.at[m, 'base']:
            if k in pool and pool[k] in cand[m]:
                s = pool[k]; src_n['cand'] += 1          # engine 1 の C.smiles (= v2 pool の SMILES) が ICE/GL の候補にあればそれ
            elif k in loc:
                s = loc[k]; src_n['cand'] += 1
            elif k in pool:
                s = pool[k]; src_n['pool'] += 1
            elif k in glob_k:
                s = glob_k[k]; src_n['final'] += 1
            else:
                src_n['missing'] += 1; continue
            smis.append(s); keys.append(k)
        BASE[m] = (smis, keys, float(routes.at[m, 'lib_max']), [0.0] * len(smis), [''] * len(smis))
    assert src_n['missing'] == 0, src_n
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    def _form(s):
        try:
            return CalcMolFormula(Chem.MolFromSmiles(s))
        except Exception:
            return s
    for m in mids:
        p = PC.get(m)
        if p and p.get('pc') and BASE[m][2] < LIB_TAU:
            p['pc_form'] = [_form(x) for x in p['pc']]
    chem.score_key = functools.lru_cache(maxsize=None)(chem.score_key)
    ns = dict(np=np, pd=pd, json=json, os=os, time=time, T0=time.time(), chem=chem, ice_fuse=ice_fuse, gl_fuse=gl_fuse,
              te=te, COMP=COMP, MAN={'families': None}, dev='cpu', n_err=0, CLAW_ICE_HEALTH='replay', CLAW_GL_HEALTH='replay',
              LIB_TAU=LIB_TAU, REL_TH=600.0, TOPN=60, ICE_LAM=1.0, GL_LAM=1.0, ICE_PC=True, BASE_ICE=False,
              ICE_SCORES=ICE, GL_SCORES=GL, ENG=ENG, PC=PC, BASE=BASE, SLOTS_AGG=[2, 4, 6, 8, 10], SLOTS_GENTLE=[4, 8, 12, 16, 20],
              ice_stats=dict(molecules=0, changed_top25=0, changed_top1=0),
              gl_stats=dict(molecules=0, changed_vs_ice_top25=0, changed_vs_ice_top1=0))
    c15 = cells[7]
    c15_tail = c15[c15.index('def gl_of(m):'):]
    c17 = cells[8]
    assert c17.count(P4_OLD) == 1
    c17 = c17.replace(P4_OLD, P4_NEW)
    c19 = replace_nth(replace_nth(cells[9], *Q1), *Q2)
    cwd = os.getcwd(); os.chdir(OUT)
    try:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            exec(compile(c15_tail, 'b421_cell15_tail', 'exec'), ns)
            pc_after = copy.deepcopy(ns['PC']); base_tr = copy.deepcopy(ns['BASE'])
            exec(compile(c17, 'A+p4:c17', 'exec'), ns)
            v4 = pd.read_csv('submission.csv')
            exec(compile(c19, 'A+p4+q1q2:c19', 'exec'), ns)
        assert buf.getvalue().count('fused ICE rerank failed') == 0
        fs = pd.read_csv('submission.csv')
        merge_stats = dict(ns['stats'])
    finally:
        os.chdir(cwd)
    rows = []

    def add(m, stage, smis):
        for r, s in enumerate(smis, 1):
            rows.append((m, stage, r, s))
    v4d = dict(zip(v4.molecule_id, v4.smiles)); fsd = dict(zip(fs.molecule_id, fs.smiles))
    for m in mids:
        add(m, 'e1', base_tr[m][0])
        e = ENG.get(m) or {}
        add(m, 'e2', (e.get('smiles') or [])[:40])
        p = pc_after.get(m) or {}
        if p.get('pc') and base_tr[m][2] < LIB_TAU:
            add(m, 'pc', p['pc'])
        vs = [x for x in str(v4d[m]).split(';') if x and x != 'CCO']
        add(m, 'v4', vs)
        if e.get('smiles'):
            fsm, _, _ = ns['fuse2'](vs, e['smiles'], e['keys'], n=80)
            add(m, 'fused', fsm)
        else:
            add(m, 'fused', vs)
        add(m, 'final', [x for x in str(fsd[m]).split(';') if x and x != 'CCO'])
    st = pd.DataFrame(rows, columns=['molecule_id', 'stage', 'rank', 'smiles'])
    km.update(keymap([s for s in st.smiles if s not in km], workers))
    st['ekey'] = st.smiles.map(km)
    # 配線の検査: 最終 list が p042 の A+p4+q1q2 と key の list で一致
    r42 = ref[ref.variant == 'A+p4+q1q2'].set_index('molecule_id').smiles
    km.update(keymap([x for s in r42 for x in s.split(';') if x not in km], workers))
    n_same = 0
    for m in mids:
        a = [km.get(x) for x in fsd[m].split(';') if x and x != 'CCO'][:25]
        b = [km.get(x) for x in r42[m].split(';') if x and x != 'CCO'][:25]
        n_same += int(a == b)
    gi = []
    for m in mids:
        g = GL.get(m, {}) or {}; ic = ICE.get(m, {}) or {}
        for s in set(g) | set(ic):
            gi.append((m, s, km.get(s), g.get(s), ic.get(s)))
    gidf = pd.DataFrame(gi, columns=['molecule_id', 'smiles', 'ekey', 'gl', 'ice'])
    pickle.dump(km, open(kmp, 'wb'))
    st.to_parquet(os.path.join(OUT, 'stages.parquet'), index=False)
    gidf.to_parquet(os.path.join(OUT, 'gl_ice.parquet'), index=False)
    meta = dict(n_mol=len(mids), identity_final_vs_p042=n_same, smiles_source=src_n, merge_stats=merge_stats,
                changed=int(ns['changed']), n_ice=int(ns['n_ice']), fuse_n=ns['fuse2'].__defaults__[0], secs=round(time.time() - t0, 1))
    json.dump(meta, open(os.path.join(OUT, 'replay_meta.json'), 'w'), indent=1)
    print('[p047 replay]', json.dumps(meta), flush=True)
    assert n_same == len(mids), f'再生した最終 list が p042 と {len(mids) - n_same} 分子で違う'


if __name__ == '__main__':
    main()
