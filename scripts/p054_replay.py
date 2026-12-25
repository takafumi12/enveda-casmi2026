"""PROP-054 段 1: 攻めの PubChem 25 本の基準点と順だけを arm で替えて、b421 の cell 15 後半・cell 17 (A+p4)・cell 19 (q1q2) を CPU で再生する。

土台は PROP-046 の p046_replay (読むだけ、import して使う): p042 の作業 dir の ENG・PC・ICE/GL の点 + PROP-033 routes の BASE。
p046_replay は cell 15 の後半を 1 回だけ回して cell 17・19 を替えたが、本 PROP は cell 15 の PubChem 並べ替えの**前**で PC を替えるので、
arm ごとに cell 15 の後半から回し直す (BASE・PC・ENG・ICE・GL は arm ごとに deepcopy)。
提出 NB のパッチと同じ順序: pc_form を元の順で作る (NB の ICE_PC ブロック) → reorder で pc・pc_keys・pc_fz・pc_form を同じ置換 → cell 15 の後半。
arm (s_new、z25 = list の中の標準化、SD < 1e-9 の項は 0、list < 3 本は基準のまま):
  base   = pc_fz (今の s_base)
  S3     = z25(pc_fz) + z25(mf)                  (主)
  C-pop  = zf + 0.125·pop  (zf = pc_fz − 0.25·pop) (対照: pop の重みを半分、新しい情報なし)
  C-shuf = z25(pc_fz) + z25(mf を分子の中で並べ替え、seed 54) (記述)
mf・pop は scripts/p054_mf.py の出力 (data/processed/p054/mf/<panel>.parquet)。
identity: base の最終 list が p042 の A+p4+q1q2 と chem.score_key の list で一致 (MB116 116/116・E180 ≥ 99%)。全 arm・全分子で CalcMolFormula(pc[i]) == pc_form[i]。
出力: data/processed/p054/replay/<panel>/{p054_variants.parquet, p054_pc.parquet, p054_replay_meta.json}
usage: CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv_fwd/bin/python scripts/p054_replay.py [panel ...]
"""
import contextlib, copy, functools, io, json, os, sys, time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import p046_replay as R46                                   # noqa: E402  (Ahmed の casmi を sys.path に入れる: 再生は攻めと同じ chem)
from p046_replay import ROOT, WK, PAN, EV33, ASSET, P033_E180, LIB_TAU, REL_TH, TOPN, ICE_LAM, GL_LAM, SLOTS5, MAX_UNRESOLVED  # noqa: E402

chem, ice_fuse, gl_fuse = R46.chem, R46.ice_fuse, R46.gl_fuse
OUT = os.path.join(ROOT, 'data/processed/p054/replay')
MF = os.path.join(ROOT, 'data/processed/p054/mf')
PANELS = R46.PANELS
ARMS = ['base', 'S3', 'C-pop', 'C-shuf']
POP_LAM, SEED = 0.25, 54


def z25(x):
    x = np.asarray(x, np.float64)
    sd = x.std()
    return (x - x.mean()) / sd if sd >= 1e-9 else np.zeros_like(x)


def s_new(arm, p, t, mi):
    """p = PC[m]、t = その分子の mf 表 (i 順)、mi = 分子の通し番号 (C-shuf の seed)。"""
    fz = np.asarray(p['pc_fz'], np.float64)
    if arm == 'base' or len(fz) < 3:
        return fz
    mf = t['mf'].fillna(0.0).to_numpy(np.float64)
    if arm == 'S3':
        return z25(fz) + z25(mf)
    if arm == 'C-pop':
        pop = t['pop'].to_numpy(np.float64)
        return (fz - POP_LAM * pop) + 0.5 * POP_LAM * pop
    if arm == 'C-shuf':
        return z25(fz) + z25(np.random.default_rng([SEED, mi]).permutation(mf))
    raise ValueError(arm)


def reorder(p, sc):
    """NB の code 9 の 1 行パッチと同じ: pc・pc_keys・pc_fz・pc_form を s_new の降順 (同点は元の順) で並べ替え、pc_fz を s_new に。"""
    o = np.argsort(-np.asarray(sc, np.float64), kind='stable')
    p['pc'] = [p['pc'][i] for i in o]
    p['pc_keys'] = [p['pc_keys'][i] for i in o]
    p['pc_fz'] = [float(sc[i]) for i in o]
    if p.get('pc_form'):
        p['pc_form'] = [p['pc_form'][i] for i in o]
    return int(o[0] != 0)


def build_base(panel, work, workers, ref, te, mids, ICE, GL):
    """p046_replay.run_panel の BASE の組み立てと同じ (key → SMILES)。"""
    routes = pd.read_parquet(os.path.join(EV33, f'routes_{panel}.parquet'))
    routes = routes[routes.variant == 'A'].set_index('molecule_id')
    assert set(mids) == set(routes.index), 'routes と panel の分子が合わない'
    cand = {m: set(ICE.get(m, {}) or {}) | set(GL.get(m, {}) or {}) for m in mids}
    fin = [x for s in ref.smiles for x in str(s).split(';') if x and x != 'CCO']
    if panel.startswith('e180'):
        v33 = pd.read_parquet(P033_E180, columns=['molecule_id', 'smiles'])
        fin += [x for s in v33[v33.molecule_id.isin(mids)].smiles for x in str(s).split(';') if x and x != 'CCO']
    km = R46.keymap([s for c in cand.values() for s in c] + fin, workers)
    base_keys = {k for m in mids for k in routes.at[m, 'base']}
    pool = pd.read_parquet(os.path.join(ASSET, 'casmi26-v2-pool/pool_meta.parquet'), columns=['key', 'smiles'])
    pool = pool[pool.key.isin(base_keys)].drop_duplicates('key').set_index('key').smiles.to_dict()
    glob_k = {}
    for s in fin:
        k = km.get(s)
        if k:
            glob_k.setdefault(k, s)
    unresolved, BASE = [], {}
    for m in mids:
        loc = {}
        for s in cand[m]:
            k = km.get(s)
            if k:
                loc.setdefault(k, s)
        smis, keys = [], []
        for k in routes.at[m, 'base']:
            if k in loc:
                s = loc[k]
            elif k in pool:
                s = pool[k]
            elif k in glob_k:
                s = glob_k[k]
            else:
                unresolved.append(dict(molecule_id=m, key=k, pos=len(smis) + 1))
                s = 'C' * (40 + len(unresolved))
            smis.append(s); keys.append(k)
        BASE[m] = (smis, keys, float(routes.at[m, 'lib_max']), [0.0] * len(smis), [''] * len(smis))
    assert len(unresolved) <= MAX_UNRESOLVED, f'base の key の SMILES が見つからない: {unresolved[:5]}'
    return BASE, km, unresolved


def run_panel(panel, work, cells, workers):
    t0 = time.time()
    wk = os.path.join(ROOT, work, WK)
    comp = os.path.join(PAN, panel)
    od = os.path.join(OUT, panel)
    os.makedirs(od, exist_ok=True)
    assert os.path.realpath(od).startswith(os.path.realpath(OUT)), od
    ENG = json.load(open(os.path.join(wk, 'eng_lists.json')))
    PC0 = json.load(open(os.path.join(wk, 'pc_lists.json')))
    ICE = json.load(open(os.path.join(wk, 'ice_work', 'ice_out.json')))
    GL = json.load(open(os.path.join(wk, 'gl_work', 'gl_out.json')))
    ref = pd.read_parquet(os.path.join(wk, 'p042_variants.parquet'))
    te = pd.read_parquet(os.path.join(comp, 'test.parquet'), columns=['molecule_id', 'adduct'])
    mids = list(te.molecule_id.unique())
    mf = pd.read_parquet(os.path.join(MF, f'{panel}.parquet')).sort_values(['molecule_id', 'i'])
    mfg = {m: g for m, g in mf.groupby('molecule_id')}
    for m, p in PC0.items():                                 # mf 表と PC の候補が同じ並び・同じ key であること
        if p.get('pc'):
            assert m in mfg and mfg[m]['key'].tolist() == list(p['pc_keys']), f'{panel} {m}: mf 表と PC の候補が合わない'
            assert p.get('fz_top') is not None, f'{panel} {m}: fz_top が無い (rel が pc_fz[0] に落ちる)'
    BASE0, km, unresolved = build_base(panel, work, workers, ref, te, mids, ICE, GL)
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    from rdkit import Chem

    @functools.lru_cache(maxsize=None)
    def _form(s):
        try:
            return CalcMolFormula(Chem.MolFromSmiles(s))
        except Exception:
            return s
    if not hasattr(chem.score_key, 'cache_info'):
        chem.score_key = functools.lru_cache(maxsize=None)(chem.score_key)
    c15 = cells[7]
    c15_tail = compile(c15[c15.index('def gl_of(m):'):], 'b421_cell15_tail', 'exec')
    c17, V = R46.variant_cells(cells)
    _, c19 = V['A+p4+q1q2']
    c17c, c19c = compile(c17, 'A+p4:c17', 'exec'), compile(c19, 'q1q2:c19', 'exec')
    mi_of = {m: i for i, m in enumerate(sorted(PC0))}
    rows, pcrows, meta = [], [], {}
    cwd = os.getcwd(); os.chdir(od)
    try:
        for arm in ARMS:
            PC = copy.deepcopy(PC0)
            n_top1, n_form = 0, 0
            for m in mids:                                   # NB の ICE_PC ブロック: pc_form を元の順で作る
                p = PC.get(m)
                if p and p.get('pc') and BASE0[m][2] < LIB_TAU:
                    p['pc_form'] = [_form(x) for x in p['pc']]
            for m, p in PC.items():                          # NB の code 9 の 1 行パッチ
                if p.get('pc'):
                    n_top1 += reorder(p, s_new(arm, p, mfg[m], mi_of[m]))
                    if p.get('pc_form'):
                        assert all(_form(s) == f for s, f in zip(p['pc'], p['pc_form'])), f'{arm} {m}: pc と pc_form の式がずれた'
                        n_form += 1
            ns = dict(np=np, pd=pd, json=json, os=os, time=time, T0=time.time(), chem=chem, ice_fuse=ice_fuse, gl_fuse=gl_fuse,
                      te=te, COMP=comp, MAN={'families': None}, dev='cpu', n_err=0, CLAW_ICE_HEALTH='ICE replay',
                      CLAW_GL_HEALTH='GL replay', LIB_TAU=LIB_TAU, REL_TH=REL_TH, TOPN=TOPN, ICE_LAM=ICE_LAM, GL_LAM=GL_LAM,
                      ICE_PC=True, BASE_ICE=False, ICE_SCORES=copy.deepcopy(ICE), GL_SCORES=copy.deepcopy(GL),
                      ENG=copy.deepcopy(ENG), PC=PC, BASE=copy.deepcopy(BASE0),
                      ice_stats=dict(molecules=0, changed_top25=0, changed_top1=0),
                      gl_stats=dict(molecules=0, changed_vs_ice_top25=0, changed_vs_ice_top1=0))
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                exec(c15_tail, ns)
                for m, p in ns['PC'].items():                # cell 15 の後の PubChem list (記述用)
                    if p.get('pc'):
                        pcrows.append((arm, m, json.dumps(list(p['pc_keys'])[:25])))
                ns['SLOTS_AGG'], ns['SLOTS_GENTLE'] = SLOTS5
                exec(c17c, ns)
                exec(c19c, ns)
            out = buf.getvalue()
            nfail = out.count('fused ICE rerank failed')
            assert nfail == 0, f'{panel} {arm}: cell 19 の except {nfail} 回'
            nf15 = out.count('pc rerank failed') + out.count('gl rerank failed')   # cell 15 の except は基準と同数であること
            if arm == 'base':
                nf15_base = nf15
            assert nf15 == nf15_base, f'{panel} {arm}: cell 15 の except {nf15} 回 (基準 {nf15_base})'
            s = pd.read_csv('submission.csv')
            rows += [(arm, str(m), str(x)) for m, x in zip(s.molecule_id, s.smiles)]
            meta[arm] = dict(merge=dict(ns['stats']), pc_top1_changed_before_c15=n_top1, n_mol_form_checked=n_form, c15_except=nf15,
                             ice_stats={k: v for k, v in ns['ice_stats'].items()})
    finally:
        os.chdir(cwd)
    df = pd.DataFrame(rows, columns=['variant', 'molecule_id', 'smiles'])
    allsm = [x for s in df.smiles for x in s.split(';') if x and x != 'CCO']
    km.update(R46.keymap([x for x in allsm if x not in km], workers))

    def klist(s):
        return [km.get(x) for x in str(s).split(';') if x and x != 'CCO'][:25]
    a = df[df.variant == 'base'].set_index('molecule_id').smiles
    b = ref[ref.variant == 'A+p4+q1q2'].set_index('molecule_id').smiles.reindex(a.index)
    same = [klist(x) == klist(y) for x, y in zip(a, b)]
    idn = dict(n=len(same), n_same=int(sum(same)), frac=float(np.mean(same)),
               examples=[m for m, ok in zip(a.index, same) if not ok][:5])
    df.to_parquet(os.path.join(od, 'p054_variants.parquet'), index=False)
    pd.DataFrame(pcrows, columns=['variant', 'molecule_id', 'pc_keys']).to_parquet(os.path.join(od, 'p054_pc.parquet'), index=False)
    M = dict(panel=panel, work=work, n_mol=len(mids), unresolved=unresolved, identity_base_vs_p042=idn, arms=meta,
             secs=round(time.time() - t0, 1))
    json.dump(M, open(os.path.join(od, 'p054_replay_meta.json'), 'w'), indent=1, default=str)
    print(f'[p054 replay] {panel} done {M["secs"]}s identity {json.dumps(idn)}', flush=True)
    return M


def main():
    workers = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
    import rdkit
    assert rdkit.__version__ == '2025.03.6', rdkit.__version__
    cells = R46.code_cells()
    for p in (sys.argv[1:] or list(PANELS)):
        run_panel(p, PANELS[p], cells, workers)


if __name__ == '__main__':
    main()
