"""Resources of the `derivation` family + parity check of the class-3 prior port.

  python work/analysis/fe_v4/res_derivation.py [--n 1500]

1. ships work/analysis/class3_v2/prior_tables.pkl as res/derivation/prior_tables.pkl (md5-checked copy);
2. parity: collects (parent smiles, transform combo, product smiles) triples of generated candidates and derivable pool
   candidates from the replayed contexts, evaluates fams/derivation.Priors (engine_v6 casmi) in this process and the
   ORIGINAL work/analysis/class3_v2/priors.py (src/casmi) in a clean subprocess, and requires identical outputs for every
   product feature dict AND every full sibling group (all products of the parent+combo). Exit code 1 on any mismatch.
3. on success writes res/derivation/parity_fixture.pkl (200 cases + rdkit version): fams.derivation.self_test() re-runs
   them at deployment (Kaggle) to catch an RDKit version that changes reaction enumeration or Morgan environment ids
   (the site-prior tables are keyed by unfolded Morgan ids).
The family needs no per-pool table: derivation evidence is per query (parents = analogs of that query).
"""
import os, sys, time, shutil, hashlib, pickle, argparse, subprocess, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
SRC_TABLES = os.path.join(ROOT, 'work', 'analysis', 'class3_v2', 'prior_tables.pkl')
DST = os.path.join(HERE, 'res', 'derivation', 'prior_tables.pkl')
FIXTURE = os.path.join(HERE, 'res', 'derivation', 'parity_fixture.pkl')

ORIG_RUNNER = r'''
import sys, pickle
sys.path.insert(0, r"%(c3)s")
import priors                                   # inserts <repo>/src first -> src/casmi
import casmi
assert 'engine_v6' not in casmi.__file__, casmi.__file__
pr = priors.Priors(r"%(tables)s")
trip = pickle.load(open(r"%(inp)s", "rb"))
out = []
for psmi, combo, prod in trip:
    g = pr.group(psmi, combo)
    out.append((pr.features(psmi, prod, combo), {k: dict(v) for k, v in g.items()}))
pickle.dump(dict(out=out, casmi=casmi.__file__), open(r"%(outp)s", "wb"))
'''


def md5(p):
    return hashlib.md5(open(p, 'rb').read()).hexdigest()


def collect(n_max):
    import numpy as np
    import ctxlib
    from fams import derivation as D
    res = ctxlib.Resources(); D.prepare(res)
    meta = ctxlib.load_meta_all(); base = ctxlib.BaseRows()
    trip = []; seen = set(); n_pool = 0
    for v in ctxlib.iter_views(ctxlib.ctx_files()[:12], res, base, meta):
        sup = D.supports(v)
        for i in range(v.n):
            for p, _, c in sup[i]:
                t = (res.L.struct_smiles[p], tuple(c), v.smiles[i])
                if t in seen:
                    continue
                seen.add(t); trip.append(t); n_pool += int(v.pid[i] >= 0)
        if len(trip) >= n_max:
            break
    return trip[:n_max], n_pool


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--n', type=int, default=1500); a = ap.parse_args()
    os.makedirs(os.path.dirname(DST), exist_ok=True)
    if not os.path.exists(DST) or md5(DST) != md5(SRC_TABLES):
        shutil.copyfile(SRC_TABLES, DST)
    print('tables', DST, md5(DST), flush=True)
    t0 = time.time()
    trip, n_pool = collect(a.n)
    print(f'{len(trip)} triples ({n_pool} of pool candidates) {time.time()-t0:.0f}s', flush=True)
    from fams import derivation as D
    pr = D.Priors(DST)
    t1 = time.time()
    mine = []
    for psmi, combo, prod in trip:
        g = pr.group(psmi, combo)
        mine.append((pr.features(psmi, prod, combo), {k: dict(v) for k, v in g.items()}))
    t_port = time.time() - t1
    td = tempfile.mkdtemp()
    inp, outp = os.path.join(td, 'in.pkl'), os.path.join(td, 'out.pkl')
    pickle.dump(trip, open(inp, 'wb'))
    code = ORIG_RUNNER % dict(c3=os.path.join(ROOT, 'work', 'analysis', 'class3_v2'), tables=SRC_TABLES, inp=inp, outp=outp)
    env = dict(os.environ); env.pop('PYTHONPATH', None)
    r = subprocess.run([sys.executable, '-c', code], cwd=td, env=env, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stderr[-3000:]); sys.exit(1)
    O = pickle.load(open(outp, 'rb'))
    print('original priors.py ran on', O['casmi'])
    orig = O['out']
    bad = n_feat = n_none = n_grp = 0
    for t, (fm, gm), (fo, go) in zip(trip, mine, orig):
        if fm != fo or gm != go:
            bad += 1
            if bad <= 5:
                print('MISMATCH', t, fm, fo)
        n_feat += fm is not None; n_none += fm is None; n_grp += len(gm)
    shutil.rmtree(td, ignore_errors=True)
    if not bad:                                   # deployment fixture: fams.derivation.self_test() re-checks it on Kaggle
        import rdkit
        fx = dict(rdkit=rdkit.__version__, cases=[(t, fm, gm) for t, (fm, gm) in list(zip(trip, mine))[:200]])
        pickle.dump(fx, open(FIXTURE, 'wb'))
        print('fixture', FIXTURE, len(fx['cases']), 'cases, rdkit', fx['rdkit'])
    print(f'parity: {len(trip)} products, {n_feat} with prior features, {n_none} not reproduced by the prior enumeration '
          f'(both implementations agree), {n_grp} sibling entries compared; mismatches {bad}; port {t_port:.1f}s')
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
