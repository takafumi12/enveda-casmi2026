"""Local dry run of the v4b notebook (v3.6 backbone + families; build_v4v1.py) -- ALL cells, in order, one namespace -- against a faked /kaggle/input tree
(hard links, no copies). Cell edits (exact substitutions, each asserted once): Kaggle paths -> <dry>, rdkit wheel install
skipped, os.symlink -> os.link, build_spec_cache -> hard links to work/spec_*, PubChem runner limited to --n_mol molecules,
molecules -> the first --n_mol. Checks: every cell runs; submission / diag / run_manifest consistent.

  python work/analysis/fe_v4/dryrun_v4.py --fams model_views --ranker work/analysis/fe_v4/rankers/ranker_v4.pkl [--dreams ...] --n_mol 20
"""
import os, sys, json, time, argparse, shutil, subprocess, glob
HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
NB = os.path.join(R, 'kaggle', 'nb_v4', 'casmi26-v4-inference.ipynb')
NB_E = os.path.join(R, 'kaggle', 'nb_v4e', 'casmi26-v4e-inference.ipynb')


def link(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if not os.path.exists(dst):
        os.link(src, dst)


def link_tree(src, dst):
    for p in glob.glob(os.path.join(src, '**', '*'), recursive=True):
        if os.path.isfile(p):
            link(p, os.path.join(dst, os.path.relpath(p, src)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fams', required=True); ap.add_argument('--ranker', required=True)
    ap.add_argument('--n_mol', type=int, default=20); ap.add_argument('--dry', default=os.path.join(HERE, '_dryrun_v4b'))
    ap.add_argument('--skip_pubchem', action='store_true'); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--builder', default='build_v4v1.py'); ap.add_argument('--extra', default='')
    ap.add_argument('--v4e', action='store_true'); ap.add_argument('--ice_python', default=''); ap.add_argument('--nb', default='')
    a = ap.parse_args()
    t00 = time.time()
    dry = os.path.abspath(a.dry).replace(os.sep, '/')
    if os.path.isdir(dry):
        shutil.rmtree(dry)
    inp, wrk = f'{dry}/input', f'{dry}/working'
    os.makedirs(wrk)
    for f in ['pool_meta.parquet', 'pool_fp.npy', 'pool_frag_off.npy', 'pool_frag_mass.npy', 'fp_bits.npy',
              'train_structs.parquet', 'train_fp_sel.npy']:
        link(f'{R}/work/{f}', f'{inp}/casmi26-v2-pool/{f}')
    comp = f'{inp}/enveda-CASMI26-molecule-id-mass-spectra'
    for f in ['test.parquet', 'sample_submission.csv', 'train.parquet']:
        link(f'{R}/data/{f}', f'{comp}/{f}')
    link_tree(f'{R}/kaggle/ds_models_v3', f'{inp}/casmi26-v3-models')
    link_tree(f'{R}/work/analysis/pubchem_upload', f'{inp}/casmi26-pubchem-tier')
    cmd = [sys.executable, f'{HERE}/{a.builder}', '--ds_dir', f'{inp}/casmi26-v4b-models', '--no_notebook', '--link',
           '--fams', a.fams, '--ranker', a.ranker] + a.extra.split()
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=R)
    print(r.stdout.strip()[-800:], r.stderr.strip()[-1500:])
    assert r.returncode == 0, 'build_v4 failed'
    for f in ['spec_off.npy', 'spec_mz.npy', 'spec_it.npy', 'spec_meta.parquet']:
        link(f'{R}/work/{f}', f'{wrk}/work/{f}')
    if a.v4e:
        link_tree(f'{R}/work/analysis/fwd/iceberg_deploy/pkg', f'{inp}/casmi26-iceberg')
    nb = json.load(open(a.nb or (NB_E if a.v4e else NB), encoding='utf-8'))
    cells = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
    subs = [
        (0, "r = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-index', '--no-deps', whl[0]], capture_output=True, text=True)",
         "r = subprocess.CompletedProcess([], 0, '[dryrun] rdkit wheel install skipped', '')"),
        (1, "os.path.join(COMP, 'test.parquet'), '/kaggle/working/pc_lists.json', '4'],",
         f"os.path.join(COMP, 'test.parquet'), '/kaggle/working/pc_lists.json', '4', '{a.n_mol}'],"),
        (2, "os.symlink(src, dst)", "os.link(src, dst)"),
        (2, "build_spec_cache(os.path.join(COMP, 'train.parquet'), 'work')",
         "print('[dryrun] build_spec_cache skipped: work/spec_* hard-linked from the local cache')"),
        (4, "mols = list(te.groupby('molecule_id', sort=False))",
         (f"mols = list(te.groupby('molecule_id', sort=False))[:{a.n_mol}]" if a.seed < 0 else f"mols = list(te.groupby('molecule_id', sort=False)); mols = [mols[i] for i in sorted(__import__('numpy').random.default_rng({a.seed}).choice(len(mols), {a.n_mol}, replace=False))]")),
    ]
    if a.v4e:
        subs = [(ci + (1 if ci >= 5 else 0), o, n) for ci, o, n in subs]      # the ICE cell is inserted before the merge
        if a.ice_python:
            subs.append((5, "site='/kaggle/working/ice_site')", f"site='none', python=r'{a.ice_python}')"))
    if a.skip_pubchem:
        subs.append((1, "    rr = subprocess.run(", "    raise RuntimeError('[dryrun] PubChem channel skipped')\n    rr = subprocess.run("))
    for ci, old, new in subs:
        assert cells[ci].count(old) == 1, (ci, old)
        cells[ci] = cells[ci].replace(old, new)
    for ci in range(len(cells)):
        cells[ci] = cells[ci].replace('/kaggle/input', inp).replace('/kaggle/working', wrk)
    os.chdir(wrk)
    ns = {'__name__': '__main__'}
    for ci, src in enumerate(cells):
        t0 = time.time()
        print(f'\n===== cell {ci} =====', flush=True)
        exec(compile(src, f'{NB}:cell{ci}', 'exec'), ns)
        print(f'===== cell {ci} ok ({time.time()-t0:.0f}s)', flush=True)
    import pandas as pd
    sub = pd.read_csv(f'{wrk}/submission.csv')
    run = json.load(open(f'{wrk}/run_manifest.json'))
    samp = pd.read_csv(f'{comp}/sample_submission.csv')
    n_list = sub.smiles.map(lambda s: len(s.split(';')))
    ok = (len(sub) == len(samp) and run.get('n_errors') == 0)
    rep = dict(ok=bool(ok), n_rows=len(sub), n_errors=run.get('n_errors'), merge=run.get('merge'),
               secs=run.get('secs'),
               families=run.get('families'), total_secs=round(time.time() - t00, 1))
    print('\n[dryrun] ' + json.dumps(rep, default=str))
    json.dump(rep, open(os.path.join(HERE, 'dryrun_v4b.json'), 'w'), indent=1, default=str)
    shutil.copy2(f'{wrk}/submission.csv', os.path.join(HERE, 'dryrun_v4b_submission.csv'))
    print(f"== notebook dry run {'PASS' if ok else 'FAIL'}")


if __name__ == '__main__':
    main()
