"""Class-3 reachability experiment: for held-out structures (all spectra hidden, structure removed
from the pool), does derivative generation from the top analogs produce the true structure?"""
import os, sys, time, argparse
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import numpy as np, pandas as pd
from casmi.library import Library
from casmi.pool import Pool
from casmi.engine import Engine, EngineCfg
from casmi import chem

ap = argparse.ArgumentParser()
ap.add_argument('--folds', default='np,nplib'); ap.add_argument('--n', type=int, default=300)
ap.add_argument('--configs', default='base')
a = ap.parse_args()
L = Library(verbose=False); P = Pool(verbose=False)
tfp = np.load('work/train_fp_sel.npy')
split = pd.read_parquet('work/split.parquet'); st = pd.read_parquet('work/train_structs.parquet', columns=['sid', 'key', 'mass'])
rng = np.random.default_rng(5)
sids = split[split.fold.isin(a.folds.split(','))].sid.values
sids = rng.choice(sids, min(a.n, len(sids)), replace=False)
CONFIGS = {
    'base': dict(gen_n_analog=6, gen_min_sim=0.3, gen_max_per_parent=60, gen_max_total=150),
    'p10': dict(gen_n_analog=10, gen_min_sim=0.25, gen_max_per_parent=60, gen_max_total=250),
    'p10_big': dict(gen_n_analog=10, gen_min_sim=0.25, gen_max_per_parent=120, gen_max_total=400),
    'p16': dict(gen_n_analog=16, gen_min_sim=0.2, gen_max_per_parent=80, gen_max_total=500),
}
E = Engine(L, P, tfp, EngineCfg(generate=True), None, verbose=False)
queries = []
for sid in sids:
    idx = np.where(L.sid == sid)[0]
    libs = np.unique(L.lib[idx]); l = 9 if 9 in libs else libs[0]
    qidx = idx[L.lib[idx] == l][:4]
    spectra = [dict(mz=L.mz[L.off[i]:L.off[i + 1]], it=L.it[L.off[i]:L.off[i + 1]], mode=int(L.mode[i]),
                    adduct=chem.ADDUCT_LIST[L.adduct_ix[i]], prec=float(L.prec[i]), ce=float(L.meta.ce_mean.values[i]),
                    ce_n=int(L.meta.ce_n.values[i])) for i in qidx]
    if any(s['adduct'] == '<unk>' for s in spectra):
        continue
    queries.append((sid, spectra))
print('queries', len(queries))
# analogs once per query (config-independent)
t0 = time.time()
an = {sid: E.analogs(sp, float(st.mass.values[sid]), exclude=(L.sid == sid), exclude_sid=sid) for sid, sp in queries}
print(f'analogs done {time.time()-t0:.0f}s')
for name in a.configs.split(','):
    cfg = EngineCfg(generate=True, **CONFIGS[name]); E.cfg = cfg
    t0 = time.time(); reach = []; ngen = []; ranks = []
    for sid, sp in queries:
        target = float(st.mass.values[sid]); tk = st.key.values[sid]
        win = P.window(target, cfg.ppm_win); pid = P.key2pid.get(tk, -1)
        win = win[win != pid]
        gen = E.generate(an[sid], target, set(P.key[c] for c in win))
        keys = [g['key'] for g in gen]
        hit = tk in keys
        reach.append(hit); ngen.append(len(gen))
        if hit:
            ranks.append(keys.index(tk))
    print(f'{name:8s}: reach {np.mean(reach):.3f}  mean n_gen {np.mean(ngen):.1f}  median rank-in-list {np.median(ranks) if ranks else -1}  ({time.time()-t0:.0f}s)', flush=True)
