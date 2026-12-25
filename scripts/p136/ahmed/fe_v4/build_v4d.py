"""v4d = v4b with the ENGINE model bank switched from FPNet A to DreamsFP D2 (d2_p100_60k best EMA): the isomer-level
discriminator measured on the real timsTOF isomer panel (np within-formula MRR A 0.621 -> D2 0.676, nplib 0.754 ->
0.768). Everything else as v4b (v1 engine, families, v3.6 fixed PubChem gate); the ranker is retrained on sim1x_d2
(the same queries simulated with the D2 engine bank).

  python work/analysis/fe_v4/build_v4d.py --fams ... --ranker work/analysis/v1fe/ranker_v4d.pkl
"""
import os, sys, json, argparse
HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, HERE)
import build_v4v1 as V

ENGINE_MODEL = 'work/analysis/dreams_ft/ckpt/d2_p100_60k.pt'
ENGINE = V.ENGINE.replace(
    "bank = fpnet.ModelBank([os.path.join(V4MOD, 'fpnet_0.pt')], device=dev)",
    "from casmi import fpnet6\nbank = fpnet6.ModelBank([os.path.join(V4MOD, 'engine_0.pt')], device=dev)   # DreamsFP D2 (fp16 on T4)\n"
    "print('engine bank', bank.describe())")
assert 'engine_0.pt' in ENGINE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fams', required=True); ap.add_argument('--ranker', required=True)
    ap.add_argument('--ds_dir', default=''); ap.add_argument('--link', action='store_true'); ap.add_argument('--no_notebook', action='store_true')
    a = ap.parse_args()
    V.cells = lambda: [V.SETUP.replace("# CASMI26 v4 (v4b)", "# CASMI26 v4d = v4b with the DreamsFP D2 engine bank"),
                       V.pubchem_cell(), V.WORK, ENGINE, V.RUN, V.MERGE] if hasattr(V, 'pubchem_cell') else None
    import build_v4 as B
    V.cells = lambda: [V.SETUP.replace("# CASMI26 v4 (v4b)", "# CASMI26 v4d = v4b with the DreamsFP D2 engine bank"),
                       B.pubchem_cell(), V.WORK, ENGINE, V.RUN, V.MERGE]
    sys.argv = ['build_v4v1.py', '--fams', a.fams, '--ranker', a.ranker] + (['--ds_dir', a.ds_dir] if a.ds_dir else []) + \
               (['--link'] if a.link else []) + (['--no_notebook'] if a.no_notebook else [])
    V.main()
    ds = os.path.abspath(a.ds_dir) if a.ds_dir else V.DS
    V.DS = ds
    man = json.load(open(os.path.join(ds, 'MANIFEST.json')))
    V.put(os.path.join(R, ENGINE_MODEL), 'engine_0.pt', man['files'], a.link)
    man['engine_model'] = dict(file='engine_0.pt', source=ENGINE_MODEL, arch='dreams_fp')
    json.dump(man, open(os.path.join(ds, 'MANIFEST.json'), 'w'), indent=1, default=str)
    print('[build_v4d] engine bank = D2 (engine_0.pt)')


if __name__ == '__main__':
    main()
