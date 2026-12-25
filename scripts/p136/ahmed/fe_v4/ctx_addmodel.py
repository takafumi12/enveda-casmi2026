"""Add per-item logits of an extra spectrum->FP model to the replayed contexts (no engine replay needed: the model only
sees the query spectra). Output: ctx_extra/<tag>/<ctx basename>.npz with, per query (in record order), z_s (n_s, nbits),
el_s, z_m (n_m, nbits), el_m concatenated along axis 0 plus offsets. fp16 autocast forced (Kaggle T4 precision).
Items are built by the engine's own model_logits (Engine with bank = [model]) -> identical inputs to the replay.

  python work/analysis/fe_v4/ctx_addmodel.py --model <ckpt> --tag D2 [--check_slot 2]   (--check_slot: compare with the
  stored logits of that model slot, e.g. re-running the replay's D must reproduce slot 2)
"""
import os, sys, glob, time, pickle, argparse
HERE = os.path.dirname(os.path.abspath(__file__))
V6 = os.path.abspath(os.path.join(HERE, '..', 'engine_v6'))
sys.path.insert(0, V6); sys.path.insert(0, HERE)
import simulate as S                          # chdir(repo root); engine_v6/code on sys.path
import numpy as np, pandas as pd, torch
from casmi import fpnet, pipeline
_orig = fpnet.autocast_dtype
fpnet.autocast_dtype = lambda device='cuda': (lambda d: d if d == torch.float32 else torch.float16)(_orig(device))
import ctxlib


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True); ap.add_argument('--tag', required=True)
    ap.add_argument('--check_slot', type=int, default=-1); ap.add_argument('--limit_files', type=int, default=0)
    a = ap.parse_args()
    out = os.path.join(HERE, 'ctx_extra', a.tag); os.makedirs(out, exist_ok=True)
    E = pipeline.build_engine('work', [a.model], 'moderate', 'cuda', mmap=True)
    assert E.bank.autocast and E.bank.dtype == torch.float16
    meta = ctxlib.load_meta_all().set_index('ug')
    from casmi.pipeline import spectra_from_library
    files = ctxlib.ctx_files()
    if a.limit_files:
        files = files[:a.limit_files]
    t0 = time.time(); nq = 0; worst = 0.0
    for f in files:
        dst = os.path.join(out, os.path.basename(f).replace('.pkl', '.npz'))
        if os.path.exists(dst) and a.check_slot < 0:
            continue
        with open(f, 'rb') as fh:
            recs = pickle.load(fh)
        zs_l, es_l, zm_l, em_l, ns, nm, ugs = [], [], [], [], [], [], []
        for r in recs:
            ug = int(r['shard']) * 10_000_000 + int(r['gid'])
            q = meta.loc[ug]
            prep = E.prepare(spectra_from_library(E.L, np.asarray(list(q.qidx), np.int64)))
            ml = E.model_logits(prep)
            zs, es = E.bank.logits_el_each(ml[3]); zm, em = E.bank.logits_el_each(ml[4])
            zs, es, zm, em = zs[0], es[0], zm[0], em[0]
            if a.check_slot >= 0:
                worst = max(worst, float(np.abs(zs - r['z_s'][a.check_slot]).max()), float(np.abs(zm - r['z_m'][a.check_slot]).max()))
            zs_l.append(zs); es_l.append(es); zm_l.append(zm); em_l.append(em); ns.append(len(zs)); nm.append(len(zm)); ugs.append(ug)
            nq += 1
        np.savez(dst, ug=np.array(ugs, np.int64), n_s=np.array(ns), n_m=np.array(nm),
                 z_s=np.concatenate(zs_l).astype(np.float32), el_s=np.concatenate(es_l).astype(np.float32),
                 z_m=np.concatenate(zm_l).astype(np.float32), el_m=np.concatenate(em_l).astype(np.float32))
        print(f'  {os.path.basename(f)} {nq} queries {time.time()-t0:.0f}s' + (f' max|dz| vs slot {a.check_slot}: {worst:.3g}' if a.check_slot >= 0 else ''), flush=True)
    print('done', nq, f'{time.time()-t0:.0f}s')


if __name__ == '__main__':
    main()
