"""v4e = v4d (v3.6 backbone, DreamsFP D2 engine bank, families, ranker_v4d, v3.6 PubChem gate) + ICEBERG post-ranker
isomer re-scoring: same-formula groups among the ranker's top 60 are re-ordered IN THEIR OWN SLOTS by
z(ranker score) + 0.5 z(ICEBERG ice_ex_mean) (dataset casmi26-iceberg: subprocess runner with its own RDKit 2025.03,
pure-torch DGL shim; any failure -> ranker order). Panel evidence (within-formula MRR on top of D2): syn +0.027
[+0.015,+0.039], nplib +0.013, np +0.055 (leakage-inflated).
Separate kernel ahmedberatozer/casmi26-v4e-inference (kaggle/nb_v4e) so it can run next to v4d.

  python work/analysis/fe_v4/build_v4e.py --fams ... --ranker work/analysis/v1fe/ranker_v4d.pkl --no_dataset
"""
import os, sys, json, argparse
HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, HERE)
import build_v4v1 as V
import build_v4d as D4
import build_v4 as B

NBD = os.path.join(R, 'kaggle', 'nb_v4e')   # overridden by --kernel
TOPN, LAM, BUDGET = 60, 0.5, 2700

RUN = V.RUN.replace("""    smis, keys, lib_max = [], [], 0.0
    if len(nms):""", """    smis, keys, lib_max, scs, forms = [], [], 0.0, [], []
    if len(nms):""").replace(
    """                    seen.add(k); smis.append(C.smiles[i]); keys.append(k)
                    if len(smis) >= 25: break""",
    """                    seen.add(k); smis.append(C.smiles[i]); keys.append(k); scs.append(float(score[i])); forms.append(C.formula[i])
                    if len(smis) >= TOPN: break""").replace(
    """    BASE[mid] = (smis, keys, lib_max)""", """    BASE[mid] = (smis, keys, lib_max, scs, forms)""")
assert RUN.count('forms.append') == 1 and 'TOPN' in RUN

ICE = r'''# ICEBERG post-ranker isomer re-scoring (casmi26-iceberg). Optional: any failure keeps the ranker order.
import gc
ICE_SCORES, ice_stats = {}, dict(molecules=0, changed_top25=0, changed_top1=0)
try:
    ICE_PKG = os.path.dirname(find('casmi26-iceberg/**/ice_runner.py'))
    sys.path.append(ICE_PKG)
    import fuse as ice_fuse
    del V, E, bank; gc.collect(); torch.cuda.empty_cache()
    # priority: molecules without a library-level match first (class 1 rarely changes), then the rest
    mids = sorted(BASE, key=lambda m: BASE[m][2])
    cands = {m: ice_fuse.ice_candidates(BASE[m][0], BASE[m][4], TOPN) for m in mids}
    if ICE_PC:                          # also the PubChem-only list of molecules the v3.6 gate may use (lib_max < LIB_TAU)
        from rdkit.Chem.rdMolDescriptors import CalcMolFormula
        from rdkit import Chem as _Chem
        def _form(s):
            try:
                return CalcMolFormula(_Chem.MolFromSmiles(s))
            except Exception:
                return s
        for m in mids:
            p = PC.get(m) if isinstance(PC, dict) else None
            if p and p.get('pc') and BASE[m][2] < LIB_TAU:
                p['pc_form'] = [_form(x) for x in p['pc']]
                extra = ice_fuse.ice_candidates(p['pc'], p['pc_form'], 25)
                cands[m] = list(dict.fromkeys(list(cands.get(m, [])) + extra))
    cands = {m: c for m, c in cands.items() if c}
    items = ice_fuse.build_ice_input(te, cands)
    print('ICE input molecules', len(items), 'candidates', sum(len(it['cands']) for it in items), f'{time.time()-T0:.0f}s', flush=True)
    ICE_SCORES = ice_fuse.run_ice(ICE_PKG, items, workdir='/kaggle/working/ice_work', device='cuda', budget_s=ICE_BUDGET,
                                  site='/kaggle/working/ice_site')
    meta_f = '/kaggle/working/ice_work/ice_out.json.meta.json'
    if os.path.exists(meta_f):
        print('ICE meta', open(meta_f).read()[:1500])
except Exception as e:
    print('ICE FAILED -> ranker order kept:', repr(e))
for m in list(BASE):
    smis, keys, lib_max, scs, forms = BASE[m]
    ice = ICE_SCORES.get(str(m), {}) if ICE_SCORES else {}
    if ice and any(v is not None for v in ice.values()):
        try:
            order = ice_fuse.rerank(smis, keys, scs, forms, ice, lam=ICE_LAM, top_n=TOPN)
            s2 = [smis[i] for i in order]; k2 = [keys[i] for i in order]
            ice_stats['molecules'] += 1
            ice_stats['changed_top25'] += int(s2[:25] != smis[:25]); ice_stats['changed_top1'] += int(bool(s2) and s2[0] != smis[0])
            smis, keys = s2, k2
        except Exception as e:
            print('rerank failed', m, repr(e))
    BASE[m] = (smis[:25], keys[:25], lib_max)
    p = PC.get(m) if (ICE_PC and isinstance(PC, dict)) else None
    if p and p.get('pc_form') and ice:
        try:                             # re-order the PubChem list by z(f.z) + lam z(ice) inside same-formula groups;
            o = ice_fuse.rerank(p['pc'], p['pc_keys'], p['pc_fz'], p['pc_form'], ice, lam=ICE_LAM, top_n=25)
            fz0 = p['pc_fz'][0]          # the gate keeps using the ORIGINAL top f.z (rel), so gate decisions are unchanged
            p['pc'] = [p['pc'][i] for i in o]; p['pc_keys'] = [p['pc_keys'][i] for i in o]
            p['pc_fz'] = [fz0] + [p['pc_fz'][i] for i in o][1:]
            ice_stats['pc_changed'] = ice_stats.get('pc_changed', 0) + int(o[:1] != [0])
        except Exception as e:
            print('pc rerank failed', m, repr(e))
print('ICE rerank stats', ice_stats, f'{time.time()-T0:.0f}s')
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fams', required=True); ap.add_argument('--ranker', required=True)
    ap.add_argument('--ds_dir', default=''); ap.add_argument('--link', action='store_true'); ap.add_argument('--no_notebook', action='store_true')
    ap.add_argument('--no_dataset', action='store_true', help='only write the notebook (dataset = the v4d version already pushed)')
    ap.add_argument('--engine', default='D2', choices=['D2', 'A'], help='engine FP bank: D2 (v4e) or FPNet A (v4f = v4b + ICEBERG)')
    ap.add_argument('--kernel', default='casmi26-v4e-inference')
    ap.add_argument('--pc_ice', action='store_true', help='also ICEBERG-rerank the PubChem-only list (v4g)')
    a = ap.parse_args()
    setup = V.SETUP.replace("# CASMI26 v4 (v4b)", "# CASMI26 v4e = v4d (D2 engine bank) + ICEBERG post-ranker isomer re-scoring").replace(
        "LIB_TAU, REL_TH = 0.9, 600.0", f"LIB_TAU, REL_TH = 0.9, 600.0\nTOPN, ICE_LAM, ICE_BUDGET, ICE_PC = {TOPN}, {LAM}, {BUDGET}, {bool(a.pc_ice)}")
    if a.engine == 'A':
        setup = setup.replace('v4e = v4d (D2 engine bank)', 'v4f = v4b (FPNet A engine bank, LB 0.354)')
    cells = [setup, B.pubchem_cell(), V.WORK, D4.ENGINE if a.engine == 'D2' else V.ENGINE, RUN, ICE, V.MERGE]
    for c in cells:
        compile(c, 'cell', 'exec')
    if not a.no_dataset:
        V.cells = lambda: cells
        sys.argv = ['build_v4v1.py', '--fams', a.fams, '--ranker', a.ranker, '--no_notebook'] + \
                   (['--ds_dir', a.ds_dir] if a.ds_dir else []) + (['--link'] if a.link else [])
        V.main()
        ds = os.path.abspath(a.ds_dir) if a.ds_dir else V.DS
        V.DS = ds
        man = json.load(open(os.path.join(ds, 'MANIFEST.json')))
        if a.engine == 'D2':
            V.put(os.path.join(R, D4.ENGINE_MODEL), 'engine_0.pt', man['files'], a.link)
            man['engine_model'] = dict(file='engine_0.pt', source=D4.ENGINE_MODEL, arch='dreams_fp')
            json.dump(man, open(os.path.join(ds, 'MANIFEST.json'), 'w'), indent=1, default=str)
    global NBD
    NBD = os.path.join(R, 'kaggle', 'nb_' + a.kernel.replace('casmi26-', '').replace('-inference', ''))
    if not a.no_notebook:
        def cell(src):
            lines = src.strip('\n').split('\n')
            return dict(cell_type='code', execution_count=None, metadata={}, outputs=[],
                        source=[l + '\n' for l in lines[:-1]] + [lines[-1]])
        os.makedirs(NBD, exist_ok=True)
        nb = dict(cells=[cell(c) for c in cells], metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3')),
                  nbformat=4, nbformat_minor=4)
        json.dump(nb, open(os.path.join(NBD, f'{a.kernel}.ipynb'), 'w', encoding='utf-8'), indent=1)
        km = dict(id=f'ahmedberatozer/{a.kernel}', title=a.kernel, code_file=f'{a.kernel}.ipynb',
                  language='python', kernel_type='notebook', is_private='true', enable_gpu='true', enable_internet='false',
                  dataset_sources=['ahmedberatozer/casmi26-v2-pool', V.DATASET_ID, 'ahmedberatozer/casmi26-v3-models',
                                   'ahmedberatozer/casmi26-pubchem-tier', 'ahmedberatozer/casmi26-iceberg', 'metric/rdkit-2026-3-3-wheel'],
                  competition_sources=['enveda-CASMI26-molecule-id-mass-spectra'], kernel_sources=[])
        json.dump(km, open(os.path.join(NBD, 'kernel-metadata.json'), 'w'), indent=1)
        print('[build_v4e] notebook', NBD)


if __name__ == '__main__':
    main()
