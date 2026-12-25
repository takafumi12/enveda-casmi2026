"""Class-3 reachability: analog-based generation vs model-guided pool parents (and their union)."""
import os, sys, time, argparse
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import numpy as np, pandas as pd
from casmi.library import Library
from casmi.pool import Pool
from casmi.engine import Engine, EngineCfg
from casmi import chem, fpnet

ap = argparse.ArgumentParser()
ap.add_argument('--folds', default='np,nplib'); ap.add_argument('--n', type=int, default=300)
ap.add_argument('--models', nargs='+', default=['work/fpnet_a.pt']); ap.add_argument('--parents', type=int, default=10)
ap.add_argument('--pooldir', default='work')
a = ap.parse_args()
L = Library(verbose=False); P = Pool(a.pooldir, verbose=False)
tfp = np.load('work/train_fp_sel.npy')
split = pd.read_parquet('work/split.parquet'); st = pd.read_parquet('work/train_structs.parquet', columns=['sid', 'key', 'mass'])
rng = np.random.default_rng(5)
sids = split[split.fold.isin(a.folds.split(','))].sid.values
sids = rng.choice(sids, min(a.n, len(sids)), replace=False)
bank = fpnet.ModelBank(a.models)
cfg = EngineCfg(generate=True, gen_n_analog=16, gen_min_sim=0.2, gen_max_per_parent=80, gen_max_total=500,
                gen_pool=True, gen_pool_parents=a.parents, gen_pool_max=300)
E = Engine(L, P, tfp, cfg, bank, verbose=False)
res = []; t0 = time.time()
for k, sid in enumerate(sids):
    idx = np.where(L.sid == sid)[0]
    libs = np.unique(L.lib[idx]); l = 9 if 9 in libs else libs[0]
    qidx = idx[L.lib[idx] == l][:4]
    spectra = [dict(mz=L.mz[L.off[i]:L.off[i + 1]], it=L.it[L.off[i]:L.off[i + 1]], mode=int(L.mode[i]),
                    adduct=chem.ADDUCT_LIST[L.adduct_ix[i]], prec=float(L.prec[i]), ce=float(L.meta.ce_mean.values[i]),
                    ce_n=int(L.meta.ce_n.values[i])) for i in qidx]
    if any(s['adduct'] == '<unk>' for s in spectra):
        continue
    target = float(st.mass.values[sid]); tk = st.key.values[sid]; pid = P.key2pid.get(tk, -1)
    win = P.window(target, cfg.ppm_win); win = win[win != pid]
    ex = set(P.key[c] for c in win)
    an = E.analogs(spectra, target, exclude=(L.sid == sid), exclude_sid=sid)
    g1 = E.generate(an, target, ex)
    ml = E.model_logits(spectra); z = 0.5 * (ml[0] + ml[1])
    parents = E.pool_parents(target, z, a.parents, drop_pid=pid, exclude_sid=sid)
    g2 = E.generate_from_parents(parents, target, ex | set(x['key'] for x in g1), cfg.gen_pool_max)
    k1 = [x['key'] for x in g1]; k2 = [x['key'] for x in g2]
    res.append(dict(analog=tk in k1, pool=tk in k2, union=(tk in k1) or (tk in k2), n1=len(k1), n2=len(k2)))
    if (k + 1) % 50 == 0:
        d = pd.DataFrame(res); print(f'{k+1}: analog {d.analog.mean():.3f} pool {d.pool.mean():.3f} union {d.union.mean():.3f} '
                                     f'n1 {d.n1.mean():.1f} n2 {d.n2.mean():.1f} ({time.time()-t0:.0f}s)', flush=True)
d = pd.DataFrame(res)
print(f'FINAL n={len(d)}: analog-gen reach {d.analog.mean():.3f}  pool-gen reach {d.pool.mean():.3f}  union {d.union.mean():.3f}  '
      f'mean n_gen {d.n1.mean():.1f}+{d.n2.mean():.1f}')
