"""PROP-121 段 1 (c): A′ = NB と同じ定義 (a121、lane ごとに自分の v5 の run の WORK と z、NB の n_B) で手元で作り直した A の表。

lane ごとの入力 (既定値で e180_400 に落ちない、B1):
  V5 lane (e180_400・rest_0〜2・mb32・jnp_c1): data/processed/p112/runs/9c/<lane>/kroot/kaggle の working (probe_core2・WORK・
    p096_qz.npz・eng_lists.json)・input (pctier・assets の v2-pool・知名度・v3-models/code・test.parquet)
  MM2-A (mm2a_0〜2): data/processed/p111/judge/runs/base/<lane>/kroot/kaggle (同上)、z = p116/mm2z/<lane>.npz、test = p111/judge/comp
  BASE = data/processed/p114/base_v5/<lane>.pkl (v5 の c12 の入力の e1 60、NB の key)、ENG = working/eng_lists.json
出力 (git 外): data/processed/p121/a0/A/<lane>.parquet (A の表 + 付録) / <lane>_mol.jsonl (分子の要約: pc_keys・pc_smi・pc_S・n_B・
  A を作れない理由・秒) / <lane>_meta.json
usage: CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=30 scripts/run_limited.sh --cores 30 .venv_fwd/bin/python scripts/p121_a.py --lanes e180_400 [--max 10 --tag smoke]
"""
import argparse, json, os, pickle, sys, time

os.environ.setdefault('NUMBA_NUM_THREADS', '1')
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
PR = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed')
OUT = os.path.join(PR, 'p121/a0/A')
HEAD = os.path.join(PR, 'p121/head')
E2NT = os.path.join(PR, 'p121/e2_nontrain.parquet')
V5_LANES = ('e180_400', 'rest_0', 'rest_1', 'rest_2', 'mb32', 'jnp_c1')
MM2A = ('mm2a_0', 'mm2a_1', 'mm2a_2')


def lane_paths(lane):
    if lane in V5_LANES:
        kr = os.path.join(PR, 'p112/runs/9c', lane, 'kroot/kaggle')
        z = os.path.join(kr, 'working/p096_qz.npz')
        te = os.path.join(kr, 'input/enveda-CASMI26-molecule-id-mass-spectra/test.parquet')
    elif lane in MM2A:
        kr = os.path.join(PR, 'p111/judge/runs/base', lane, 'kroot/kaggle')
        z = os.path.join(PR, 'p116/mm2z', f'{lane}.npz')
        te = os.path.join(PR, 'p111/judge/comp', lane, 'test.parquet')
    else:
        raise SystemExit(f'lane {lane} は未対応')
    wk = os.path.join(kr, 'working'); asd = os.path.join(kr, 'input/casmi26-p103-assets')
    p = dict(probe_dir=wk, code=os.path.join(asd, 'casmi26-v3-models/code'), pcdir=os.path.join(kr, 'input/casmi26-p103-pctier'),
             pool=os.path.join(asd, 'casmi26-v2-pool'), pop=os.path.join(asd, 'casmi26-pubchem-popularity-prior'),
             work=os.path.join(wk, 'work'), e2=E2NT, z=z, test=te, eng=os.path.join(wk, 'eng_lists.json'),
             base=os.path.join(PR, 'p114/base_v5', f'{lane}.pkl'))
    for k, v in p.items():
        assert os.path.exists(v), (lane, k, v)
    return p


def make_e2_nontrain():
    """p116/e2db_mass.parquet (質量順) から train 以外の行 (NB の Dataset に入れる表)"""
    import pandas as pd
    if os.path.exists(E2NT):
        return
    D = pd.read_parquet(os.path.join(PR, 'p116/e2db_mass.parquet'), columns=['part', 'smiles', 'key', 'mass'])
    D = D[D.part != 'train'].reset_index(drop=True)
    os.makedirs(os.path.dirname(E2NT), exist_ok=True)
    D.to_parquet(E2NT + '.tmp', index=False); os.replace(E2NT + '.tmp', E2NT)


def tasks_of(p, max_n):
    """(tasks, cannot)。cannot = [(molecule_id, 理由)] (A を作れない分子 (i) (ii))"""
    import pandas as pd
    from casmi import chem
    import a121.head as AH
    te = pd.read_parquet(p['test'])
    d = np.load(p['z'])
    qz = dict(zip(d['molecule_id'].astype(str), d['z']))
    te['nm'] = chem.neutral_mass(te.precursor_mz.values.astype(np.float64), te.adduct.values)
    tasks, cannot, lay = [], [], {}
    for mid, sub in te.groupby('molecule_id', sort=False):
        mid = str(mid)
        lay[mid] = AH.lay_code(sub.adduct, sub.ionization_mode)
        nms = sub.nm.values[np.isfinite(sub.nm.values)]
        if not len(nms):
            cannot.append((mid, 'no_mass')); continue
        z = qz.get(mid)
        assert z is not None, ('z の無い分子', mid)
        if not np.isfinite(z).all() or np.abs(z).sum() == 0:
            cannot.append((mid, 'zero_z')); continue
        qs = [(np.asarray(r.ms2_mzs, np.float64), np.asarray(r.ms2_normalized_intensities, np.float64),
               1 if r.ionization_mode == 'positive' else -1) for r in sub.itertuples()][:16]
        tasks.append((mid, float(np.median(nms)), z.astype(np.float32), qs))
    assert tasks, p['test']
    if max_n:
        tasks = tasks[:max_n]
    return tasks, cannot, lay


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lanes', required=True)
    ap.add_argument('--max', type=int, default=0)
    ap.add_argument('--tag', default='')
    a = ap.parse_args()
    import rdkit
    import pandas as pd
    assert rdkit.__version__ == '2025.03.6', rdkit.__version__
    import a121, a121.feat as AF, a121.head as AH
    nw = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
    make_e2_nontrain()
    n0b = json.load(open(os.path.join(ROOT, 'experiments/evidence/p121-a0/n0b.json')))
    assert n0b['N0b_pass']
    shas = {int(k): v['sha256'] for k, v in n0b['models'].items()}
    boosters, _ = AH.load_heads(HEAD, shas)
    os.makedirs(OUT, exist_ok=True)
    import multiprocessing as mp
    for lane in a.lanes.split(','):
        T0 = time.time()
        p = lane_paths(lane)
        info = AF.init(p)
        print(f'[p121 a] {lane} init {info}', flush=True)
        tasks, cannot, lay = tasks_of(p, a.max)
        sfx = '_' + a.tag if a.tag else ''
        print(f'[p121 a] {lane} {len(tasks)} 分子 (作れない {len(cannot)}) workers {nw}', flush=True)
        res, tabs = {}, {}
        t1 = time.time(); nd = 0
        with mp.get_context('fork').Pool(nw) as P:
            for r, tab in P.imap_unordered(AF.probe, tasks, chunksize=1):
                res[r['molecule_id']] = r; nd += 1
                if tab is not None:
                    tabs[r['molecule_id']] = tab
                if nd % 50 == 0 or nd == len(tasks):
                    print(f'  {lane} {nd}/{len(tasks)} {time.time()-t1:.0f}s', flush=True)
        t_probe = time.time() - t1
        order = [t[0] for t in tasks]
        for m in order:
            if res[m].get('cannot'):
                cannot.append((m, res[m]['cannot']))
        T = AH.tables_to_frame([(m, tabs[m]) for m in order if m in tabs])
        M = pd.DataFrame([dict(molecule_id=m, n_pc_window=res[m]['n_pc_window'], n_query_used=res[m]['n_query_used'],
                               lib_max=res[m]['lib_max'], lay=lay[m]) for m in order if m in tabs])
        T = AH.derive(T, M)
        assert (T.fz.abs() > 0).any(), lane
        B = pickle.load(open(p['base'], 'rb')); ENG = json.load(open(p['eng']))
        nB = {}
        for m in order:
            if m in tabs:
                b = B.get(m); e = ENG.get(m) or {}
                nB[m] = AH.n_B_of(b[1] if b else [], res[m]['pc_keys'], e.get('keys'))
        A = AH.build(T, M, boosters, nB)
        A.to_parquet(os.path.join(OUT, f'{lane}{sfx}.parquet.tmp'), index=False)
        os.replace(os.path.join(OUT, f'{lane}{sfx}.parquet.tmp'), os.path.join(OUT, f'{lane}{sfx}.parquet'))
        with open(os.path.join(OUT, f'{lane}{sfx}_mol.jsonl'), 'w') as fo:
            for m in order:
                r = dict(res[m]); r['n_B'] = nB.get(m); r['lay'] = lay[m]
                fo.write(json.dumps(r) + '\n')
            for m, why in cannot:
                if m not in res:
                    fo.write(json.dumps(dict(molecule_id=m, cannot=why, lay=lay[m])) + '\n')
        secs = [res[m]['secs'] for m in order]
        meta = dict(lane=lane, a121=a121.VERSION, paths={k: os.path.relpath(v, PR) for k, v in p.items()}, init=info, workers=nw,
                    n_tasks=len(tasks), n_built=len(tabs), cannot=cannot, rows=int(len(A)), probe_secs=round(t_probe, 1),
                    core_secs_per_mol=round(float(np.mean(secs)), 2), secs=round(time.time() - T0, 1),
                    n_B_median=float(np.median(list(nB.values()))), inB_rows=int(A.A_a_inB.sum()))
        json.dump(meta, open(os.path.join(OUT, f'{lane}{sfx}_meta.json'), 'w'), indent=1)
        print(f'[p121 a] {lane} done {json.dumps({k: v for k, v in meta.items() if k not in ("paths", "cannot")})}', flush=True)


if __name__ == '__main__':
    main()
