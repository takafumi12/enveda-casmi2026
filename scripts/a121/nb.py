"""a121.nb: A の表を作る 1 本の経路 (NB の A のセルと手元の照合の両方が呼ぶ)。

NB では A のセルが **新しい python の子プロセス** で cli(cfg) を走らせる (主プロセスは engine 1 で numba の parallel = GNU OpenMP を
使った後なので、そこから fork した worker が prange を呼ぶと libgomp が "fork() called from a process already using GNU OpenMP" で
落ちる = Pool が止まる。手元の forktest で確認、11-02)。子プロセスは A′ (scripts/p121_a.py) と同じ「新しいプロセスで AF.init →
fork Pool」の形になり、主プロセスの sys.path・import 済みの casmi (V4CODE) にも触らない。

  tasks(te, qz)   : p121_a.tasks_of の逐語 (ファイルを読まず te (nm 列あり)・qz = {molecule_id: z} を受ける)
  build_A(...)    : p121_a.main の lane の中身 (fork Pool で AF.probe → tables_to_frame → derive → n_B_of → build)
  cli(cfg_path)   : cfg (json) の path を読み build_A して out_dir に A.parquet・mol.jsonl・meta.json を書く
cfg のキー: paths (probe_dir・code・pcdir・pool・pop・work・e2、全部必須)・test (parquet)・z (npz: molecule_id・z)・base_keys (pickle:
  {molecule_id: e1 の key の list})・eng (eng_lists.json)・heads (dir)・shas ({seed: sha256})・workers・out_dir
"""
import json, os, pickle, sys, time

import numpy as np


def tasks(te, qz, max_n=0):
    """(tasks, cannot, lay)。te は nm 列 (chem.neutral_mass) を持つ test の表、qz = {str(molecule_id): z}。
    cannot = [(molecule_id, 理由)] (A を作れない分子: no_mass・zero_z)"""
    import a121.head as AH
    tasks_, cannot, lay = [], [], {}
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
        tasks_.append((mid, float(np.median(nms)), z.astype(np.float32), qs))
    assert tasks_ or not len(te), 'a121.nb: 作れる分子が 0'
    if max_n:
        tasks_ = tasks_[:max_n]
    return tasks_, cannot, lay


def probe_safe(task):
    """AF.probe の 1 分子の例外を cannot='exception:…' にする (traceback は mol.jsonl に残す)。経路は panel と hidden で 1 本 —
    panel で例外 0 を守る assert は NB の外 (p121_nb_check・p121_identity の n_exception == 0)、hidden は「作れない + 例外 ≤ 2%」
    (rules amend e′)。worker や子プロセスそのものが落ちたときは止める (全分子を v5 に戻さない)"""
    import a121.feat as AF
    t0 = time.time()
    try:
        return AF.probe(task)
    except Exception as e:
        import traceback
        return dict(molecule_id=task[0], cannot=f'exception:{type(e).__name__}', traceback=traceback.format_exc()[-2000:],
                    secs=round(time.time() - t0, 2)), None


def build_A(paths, te, qz, base_keys, eng, boosters, nw, max_n=0, log=print):
    """(A, res, cannot, meta)。paths は AF.init の 7 つ (必須)。te は nm なしでもよい (ここで chem.neutral_mass)。
    base_keys = {molecule_id: e1 の key の list}、eng = eng_lists (dict)。A を作れない分子は A に行が無い"""
    import multiprocessing as mp
    import pandas as pd
    import a121, a121.feat as AF, a121.head as AH
    T0 = time.time()
    info = AF.init(paths)
    log(f'[a121 nb] init {info}')
    from casmi import chem
    te = te.copy()
    if 'nm' not in te.columns:
        te['nm'] = chem.neutral_mass(te.precursor_mz.values.astype(np.float64), te.adduct.values)
    tk, cannot, lay = tasks(te, qz, max_n)
    log(f'[a121 nb] {len(tk)} 分子 (作れない {len(cannot)}) workers {nw}')
    res, tabs = {}, {}
    t1 = time.time(); nd = 0
    if tk:   # ProcessPoolExecutor: worker が OOM 等で死ぬと BrokenProcessPool で即座に落ちる (Pool は永久に待つ、実装レビュー m2)
        from concurrent.futures import ProcessPoolExecutor, as_completed
        with ProcessPoolExecutor(nw, mp_context=mp.get_context('fork')) as P:
            for fu in as_completed([P.submit(probe_safe, t) for t in tk]):
                r, tab = fu.result()
                res[r['molecule_id']] = r; nd += 1
                if tab is not None:
                    tabs[r['molecule_id']] = tab
                if nd % 50 == 0 or nd == len(tk):
                    log(f'  {nd}/{len(tk)} {time.time()-t1:.0f}s')
    t_probe = time.time() - t1
    order = [t[0] for t in tk]
    for m in order:
        if res[m].get('cannot'):
            cannot.append((m, res[m]['cannot']))
    assert tabs, 'a121.nb: 表が 0 分子 (配線)'
    T = AH.tables_to_frame([(m, tabs[m]) for m in order if m in tabs])
    M = pd.DataFrame([dict(molecule_id=m, n_pc_window=res[m]['n_pc_window'], n_query_used=res[m]['n_query_used'],
                           lib_max=res[m]['lib_max'], lay=lay[m]) for m in order if m in tabs])
    T = AH.derive(T, M)
    assert (T.fz.abs() > 0).any(), 'a121.nb: fz が全部 0 (配線)'
    nB = {}
    for m in order:
        if m in tabs:
            e = eng.get(m) or {}
            nB[m] = AH.n_B_of(base_keys.get(m) or [], res[m]['pc_keys'], e.get('keys'))
    A = AH.build(T, M, boosters, nB)
    for m in order:
        res[m]['n_B'] = nB.get(m); res[m]['lay'] = lay[m]
    secs = [res[m]['secs'] for m in order]
    meta = dict(a121=a121.VERSION, init=info, workers=nw, n_mol=int(te.molecule_id.nunique()), n_tasks=len(tk), n_built=len(tabs),
                cannot=cannot, n_exception=sum(1 for _, why in cannot if str(why).startswith('exception')), rows=int(len(A)), probe_secs=round(t_probe, 1),
                core_secs_per_mol=round(float(np.mean(secs)), 2) if secs else None, secs=round(time.time() - T0, 1),
                n_B_median=float(np.median(list(nB.values()))), inB_rows=int(A.A_a_inB.sum()), lay=lay)
    return A, res, cannot, meta


def cli(cfg_path):
    import pandas as pd
    import a121.head as AH
    cfg = json.load(open(cfg_path))
    os.makedirs(cfg['out_dir'], exist_ok=True)
    boosters, got = AH.load_heads(cfg['heads'], cfg['shas'])
    te = pd.read_parquet(cfg['test'])
    d = np.load(cfg['z'])
    qz = dict(zip(d['molecule_id'].astype(str), d['z']))
    base_keys = pickle.load(open(cfg['base_keys'], 'rb'))
    eng = json.load(open(cfg['eng']))
    A, res, cannot, meta = build_A(cfg['paths'], te, qz, base_keys, eng, boosters, int(cfg['workers']), int(cfg.get('max', 0)),
                                   log=lambda s: print(s, flush=True))
    od = cfg['out_dir']
    A.to_parquet(os.path.join(od, 'A.parquet.tmp'), index=False); os.replace(os.path.join(od, 'A.parquet.tmp'), os.path.join(od, 'A.parquet'))
    with open(os.path.join(od, 'mol.jsonl'), 'w') as fo:
        for m, r in res.items():
            fo.write(json.dumps(r) + '\n')
        for m, why in cannot:
            if m not in res:
                fo.write(json.dumps(dict(molecule_id=m, cannot=why, lay=meta['lay'].get(m))) + '\n')
    import rdkit, lightgbm
    meta.update(head_sha={str(k): v for k, v in got.items()}, rdkit=rdkit.__version__, lightgbm=lightgbm.__version__,
                casmi=sys.modules['casmi'].__file__)
    json.dump(meta, open(os.path.join(od, 'meta.json'), 'w'), indent=1, default=str)
    print('[a121 nb] DONE', json.dumps({k: v for k, v in meta.items() if k not in ('lay', 'cannot')}, default=str), flush=True)


if __name__ == '__main__':
    cli(sys.argv[1])
