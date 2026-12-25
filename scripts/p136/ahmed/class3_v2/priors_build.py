"""Build holdout-clean class-3 prior tables (track C item 1). Replaces research_class3/site_pairs.py, which sampled
parents from all of COCONUT and counted any pool hit (including holdout truths) as 'found'.

Clean rules
  * hold_keys = every key of work/split.parquet whose fold != 'train' (np, nplib, syn, plusk, twin)
  * parents   : random COCONUT pool entries (src 2/3), 5 <= n_heavy <= 80, key not in hold_keys
  * found     : product canonical SMILES in the clean pool SMILES set, or product plain InChIKey14 in the clean pool keys
  * a product matching a holdout structure (SMILES or key) is DROPPED (neither found nor not-found)
  * all 71 derive.py transforms (additions and removals)

python work/analysis/class3_v2/priors_build.py build 24000     # rows parquet (6 processes)
python work/analysis/class3_v2/priors_build.py tables          # prior_tables.pkl + csv + scaffold-split check
"""
import os, sys, time
R = os.environ.get('P136_ROOT', 'C:/Users/omen/Desktop/envedaCasmi'); os.chdir(R)  # P136: root from env
sys.path.insert(0, f'{R}/src'); sys.path.insert(0, f'{R}/work/analysis/class3_v2')
os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np, pandas as pd, pickle
from multiprocessing import Pool as MPool

OUT = 'work/analysis/class3_v2'
G = {}


def init(clean_smi, clean_key, hold_smi, hold_key):
    G.update(clean_smi=clean_smi, clean_key=clean_key, hold_smi=hold_smi, hold_key=hold_key)
    import priors
    G['pr'] = priors


def work(args):
    pid, smi = args
    pr = G['pr']; Chem = pr._rdk()['Chem']
    from casmi import derive
    rows = []
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return rows
    try:
        envs = pr.atom_envs(mol)
        from rdkit.Chem.Scaffolds import MurckoScaffold
        scaf = Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(MurckoScaffold.GetScaffoldForMol(mol)))
    except Exception:
        return rows
    for name in derive._TRANSFORMS:
        prods = pr.enumerate_products(mol, name)
        if not prods:
            continue
        nd = len(prods)
        for pm, s, site in prods:
            if s == smi:
                continue
            found = s in G['clean_smi']; hold = s in G['hold_smi']
            if not found and not hold:
                try:
                    ik = Chem.MolToInchiKey(pm)[:14]
                except Exception:
                    ik = ''
                found = ik in G['clean_key']; hold = ik in G['hold_key']
            e = envs.get(site, (-1, -1, -1))
            a = mol.GetAtomWithIdx(site) if site >= 0 else None
            rows.append((pid, name, nd, bool(found), bool(hold and not found), e[0], e[1], e[2],
                         (a.GetSymbol() + ('ar' if a.GetIsAromatic() else '')) if a is not None else '', scaf))
    return rows


def build(n_parents):
    t0 = time.time()
    split = pd.read_parquet('work/split.parquet', columns=['key', 'fold'])
    hold_keys = set(split.key[split.fold != 'train'])
    meta = pd.read_parquet('work/pool_meta.parquet', columns=['key', 'smiles', 'src', 'pid', 'n_heavy'])
    is_hold = meta.key.isin(hold_keys).values
    clean = meta[~is_hold]
    clean_smi = set(clean.smiles.values); clean_key = set(clean.key.values)
    hold_smi = set(meta.smiles.values[is_hold]); hold_key = set(hold_keys)
    coco = clean[clean.src.isin([2, 3]) & (clean.n_heavy <= 80) & (clean.n_heavy >= 5)]
    par = coco.sample(n_parents, random_state=2026)
    todo = [(int(p), s) for p, s in zip(par.pid, par.smiles)]
    print(f'pool {len(meta):,}  holdout pool entries removed {int(is_hold.sum()):,}  parents {len(todo):,}  prep {time.time()-t0:.0f}s',
          flush=True)
    rows = []
    with MPool(6, initializer=init, initargs=(clean_smi, clean_key, hold_smi, hold_key)) as P:
        for k, r in enumerate(P.imap_unordered(work, todo, chunksize=16)):
            rows.extend(r)
            if (k + 1) % 2000 == 0:
                print(f'  {k+1}/{len(todo)} parents, {len(rows):,} rows, {time.time()-t0:.0f}s', flush=True)
    df = pd.DataFrame(rows, columns=['pid', 'tf', 'n_distinct', 'found', 'hold_hit', 'env1', 'env2', 'env3', 'atom', 'scaf'])
    df.to_parquet(f'{OUT}/prior_rows.parquet', index=False)
    print(f'rows {len(df):,} found {int(df.found.sum()):,} holdout hits dropped later {int(df.hold_hit.sum()):,}  {time.time()-t0:.0f}s')


def fit_tables(d):
    glob = float(d.found.mean())
    tf = {k: (float(v['sum']), float(v['size'])) for k, v in d.groupby('tf').found.agg(['sum', 'size']).iterrows()}
    env = {}
    for r in (1, 2, 3):
        g = d.groupby(['tf', f'env{r}']).found.agg(['sum', 'size'])
        env[r] = {k: (float(s), float(n)) for k, s, n in zip(g.index, g['sum'].values, g['size'].values)}
    return dict(glob=glob, tf=tf, env=env)


def tables():
    import priors
    d = pd.read_parquet(f'{OUT}/prior_rows.parquet')
    n0 = len(d)
    d = d[~d.hold_hit].copy()
    print(f'rows {n0:,} -> {len(d):,} after dropping holdout hits; parents {d.pid.nunique():,}; found {int(d.found.sum()):,}')
    T = fit_tables(d)
    T['meta'] = dict(n_rows=len(d), n_parents=int(d.pid.nunique()), min_n=priors.MIN_N, a=priors.A,
                     built=time.strftime('%Y-%m-%d %H:%M'), note='holdout-clean: non-train-fold keys dropped from parents and found')
    with open(f'{OUT}/prior_tables.pkl', 'wb') as f:
        pickle.dump(T, f)
    g = d.groupby('tf').agg(parents=('pid', 'nunique'), products=('found', 'size'), found=('found', 'sum'))
    g['found_rate_%'] = 100 * g.found / g.products
    g['logfr'] = np.log((g.found + priors.A * T['glob']) / (g.products + priors.A))
    g = g.sort_values('found', ascending=False)
    g.to_csv(f'{OUT}/transform_found_rates.csv')
    print(g.round(3).to_string())
    # (type, site-environment) table as csv (levels with n >= MIN_N)
    envrows = []
    for r in (1, 2, 3):
        for (t, e), (s, n) in T['env'][r].items():
            if n >= priors.MIN_N:
                envrows.append((t, r, e, s, n))
    E = pd.DataFrame(envrows, columns=['tf', 'radius', 'env', 'found', 'n'])
    E['rate'] = E.found / E.n
    E.to_parquet(f'{OUT}/site_env_table.parquet', index=False)
    print('env levels with n>=20:', E.groupby('radius').size().to_dict())
    # ---- scaffold-split check: same-delta product ranking by the site prior vs uniform (as research_class3 did)
    from casmi import derive
    dm = {n: round(derive._delta_mass(v[1]), 3) for n, v in derive._TRANSFORMS.items()}
    d['delta'] = d.tf.map(dm)
    d['half'] = pd.util.hash_array(d.scaf.values.astype(str)) % 2
    res = []
    for k in (0, 1):
        tr, te = d[d.half != k], d[d.half == k]
        Tk = fit_tables(tr)
        pk = priors.Priors.__new__(priors.Priors)
        pk.glob = Tk['glob']; pk.tf = Tk['tf']; pk.env = Tk['env']; pk._cache = {}
        pk.p_tf = {kk: (s + priors.A * pk.glob) / (n + priors.A) for kk, (s, n) in pk.tf.items()}
        ps = np.array([pk.p_site(t, (a, b, c)) for t, a, b, c in zip(te.tf.values, te.env1.values, te.env2.values, te.env3.values)])
        pt = np.array([pk.p_transform(t) for t in te.tf.values])
        te = te.assign(s_site=ps, s_tf=pt)
        for name, col in (('site', 's_site'), ('tf', 's_tf')):
            for grp_name, grp in (('same-delta', ['pid', 'delta']), ('within-transform', ['pid', 'tf'])):
                rr, ru = [], []
                for _, x in te.groupby(grp):
                    if len(x) < 2 or not x.found.any():
                        continue
                    sv = x[col].values
                    for i in np.where(x.found.values)[0]:
                        better = (sv > sv[i]).sum(); ties = (sv == sv[i]).sum() - 1
                        rr.append(np.mean([1.0 / (better + 1 + j) for j in range(ties + 1)]))
                        ru.append(np.mean(1.0 / np.arange(1, len(x) + 1)))
                res.append(dict(half=k, prior=name, task=grp_name, cases=len(rr), MRR_prior=np.mean(rr), MRR_uniform=np.mean(ru)))
    Rr = pd.DataFrame(res).groupby(['prior', 'task']).agg(cases=('cases', 'sum'), MRR_prior=('MRR_prior', 'mean'),
                                                          MRR_uniform=('MRR_uniform', 'mean'))
    print(Rr.round(3).to_string())
    Rr.to_csv(f'{OUT}/prior_scaffold_check.csv')


if __name__ == '__main__':
    if sys.argv[1] == 'build':
        build(int(sys.argv[2]))
    else:
        tables()
