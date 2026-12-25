"""Local dry run of the v4 notebook -- ALL cells, in order, one namespace -- against a faked /kaggle/input tree
(hard links, no copies). Cell edits (exact substitutions, each asserted once): Kaggle paths -> <dry>, rdkit wheel install
skipped, os.symlink -> os.link, build_spec_cache -> hard links to work/spec_*, PubChem runner limited to --n_mol molecules,
molecules -> the first --n_mol. Checks: every cell runs; submission / diag / run_manifest consistent.

  python work/analysis/fe_v4/dryrun_v4.py --fams model_views --ranker work/analysis/fe_v4/rankers/ranker_v4.pkl [--dreams ...] --n_mol 20
"""
import os, sys, json, time, argparse, shutil, subprocess, glob
HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
NB = os.path.join(R, 'kaggle', 'nb_v4', 'casmi26-v4-inference.ipynb')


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
    ap.add_argument('--fams', required=True); ap.add_argument('--ranker', required=True); ap.add_argument('--dreams', default='')
    ap.add_argument('--n_mol', type=int, default=20); ap.add_argument('--dry', default=os.path.join(HERE, '_dryrun'))
    ap.add_argument('--skip_pubchem', action='store_true'); ap.add_argument('--seed', type=int, default=0)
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
    cmd = [sys.executable, f'{HERE}/build_v4.py', '--ds_dir', f'{inp}/casmi26-v4-models', '--no_notebook', '--link',
           '--fams', a.fams, '--ranker', a.ranker] + (['--dreams', a.dreams] if a.dreams else [])
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=R)
    print(r.stdout.strip()[-800:], r.stderr.strip()[-1500:])
    assert r.returncode == 0, 'build_v4 failed'
    for f in ['spec_off.npy', 'spec_mz.npy', 'spec_it.npy', 'spec_meta.parquet']:
        link(f'{R}/work/{f}', f'{wrk}/work/{f}')
    nb = json.load(open(NB, encoding='utf-8'))
    cells = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
    subs = [
        (0, "r = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-index', '--no-deps', whl[0]], capture_output=True, text=True)",
         "r = subprocess.CompletedProcess([], 0, '[dryrun] rdkit wheel install skipped', '')"),
        (1, "os.path.join(COMP, 'test.parquet'), '/kaggle/working/pc_lists.json', '4'],",
         f"os.path.join(COMP, 'test.parquet'), '/kaggle/working/pc_lists.json', '4', '{a.n_mol}'],"),
        (2, "os.symlink(src, dst)", "os.link(src, dst)"),
        (2, "build_spec_cache(os.path.join(COMP, 'train.parquet'), 'work')",
         "print('[dryrun] build_spec_cache skipped: work/spec_* hard-linked from the local cache')"),
        (5, "mols = list(te.groupby('molecule_id', sort=False))",
         f"mols = list(te.groupby('molecule_id', sort=False)); mols = [mols[i] for i in sorted(__import__('numpy').random.default_rng({a.seed}).choice(len(mols), {a.n_mol}, replace=False))]"),
    ]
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
    sub = pd.read_csv(f'{wrk}/submission.csv'); diag = pd.read_csv(f'{wrk}/diag.csv')
    run = json.load(open(f'{wrk}/run_manifest.json'))
    samp = pd.read_csv(f'{comp}/sample_submission.csv')
    n_list = sub.smiles.map(lambda s: len(s.split(';')))
    ok = (len(sub) == len(samp) and len(diag) == a.n_mol and run.get('n_errors') == 0 and 'finished' in run)
    rep = dict(ok=bool(ok), n_rows=len(sub), n_diag=len(diag), n_errors=run.get('n_errors'), merge=run.get('merge'),
               mean_list_len_processed=float(n_list[sub.molecule_id.isin(diag.molecule_id)].mean()),
               mean_n_cand=float(diag.n_cand.mean()), mean_n_gen=float(diag.n_gen.mean()), secs=run.get('secs'),
               families=run.get('families'), total_secs=round(time.time() - t00, 1))
    print('\n[dryrun] ' + json.dumps(rep, default=str))
    json.dump(rep, open(os.path.join(HERE, 'dryrun_v4.json'), 'w'), indent=1, default=str)
    shutil.copy2(f'{wrk}/submission.csv', os.path.join(HERE, 'dryrun_v4_submission.csv'))
    print(f"== notebook dry run {'PASS' if ok else 'FAIL'}")


if __name__ == '__main__':
    main()
