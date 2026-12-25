"""v5 = v4g (v4b backbone: FPNet A engine bank + ranker_v4b + v3.6 PubChem gate; ICEBERG post-ranker isomer rerank of
the base list AND the PubChem-only list) with the ICEBERG INTENSITY model replaced by our timsTOF fine-tune
(work/analysis/fwd/ice_ft; same IntenGNN hyper-parameters / state-dict keys as pkg/ckpt/inten.pt -> drop-in).
The FT weights ship as a small separate dataset (casmi26-ice-ft: inten.pt); the notebook copies the casmi26-iceberg
package to /kaggle/working/ice_pkg and overwrites ckpt/inten.pt. Missing FT dataset -> stock ICEBERG (== v4g).
Kernel casmi26-v5-inference (kaggle/nb_v5).

  python work/analysis/fe_v4/build_v5.py --fams <v4b fams> --ranker work/analysis/v1fe/ranker_v4b.pkl --ft_ckpt <path>
"""
import os, sys, json, shutil, argparse
HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, HERE)
import build_v4e as E4

FT_DS = 'ahmedberatozer/casmi26-ice-ft'
FT_DIR = os.path.join(R, 'kaggle', 'ds_ice_ft')

OLD = """    ICE_PKG = os.path.dirname(find('casmi26-iceberg/**/ice_runner.py'))
    sys.path.append(ICE_PKG)"""
NEW = """    ICE_PKG = os.path.dirname(find('casmi26-iceberg/**/ice_runner.py'))
    try:                                 # v5: timsTOF fine-tuned intensity model (drop-in inten.pt)
        import shutil as _sh
        ft = glob.glob('/kaggle/input/**/casmi26-ice-ft/**/inten.pt', recursive=True) or \\
             glob.glob('/kaggle/input/casmi26-ice-ft/**/inten.pt', recursive=True)
        if ft:
            dst = '/kaggle/working/ice_pkg'
            if not os.path.exists(dst):
                _sh.copytree(ICE_PKG, dst)
            _sh.copyfile(ft[0], os.path.join(dst, 'ckpt', 'inten.pt'))
            ICE_PKG = dst
            print('ICE intensity model = FT', ft[0], os.path.getsize(ft[0]), flush=True)
        else:
            print('ICE intensity model = stock (casmi26-ice-ft not found)', flush=True)
    except Exception as e:
        print('ICE FT swap failed -> stock:', repr(e))
    sys.path.append(ICE_PKG)"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fams', required=True); ap.add_argument('--ranker', required=True)
    ap.add_argument('--ft_ckpt', required=True, help='FT inten checkpoint ({hyper_parameters, state_dict})')
    ap.add_argument('--kernel', default='casmi26-v5-inference')
    a = ap.parse_args()
    assert E4.ICE.count(OLD) == 1
    E4.ICE = E4.ICE.replace(OLD, NEW)
    compile(E4.ICE, 'ice', 'exec')
    # FT dataset folder (inten.pt with the exact deploy format)
    import torch
    c = torch.load(a.ft_ckpt, map_location='cpu', weights_only=True)
    ref = torch.load(os.path.join(R, 'work/analysis/fwd/iceberg_deploy/pkg/ckpt/inten.pt'), map_location='cpu', weights_only=True)
    assert c['hyper_parameters'] == ref['hyper_parameters'] and set(c['state_dict']) == set(ref['state_dict'])
    os.makedirs(FT_DIR, exist_ok=True)
    torch.save(dict(hyper_parameters=c['hyper_parameters'], state_dict=c['state_dict'],
                    source=f'ice_ft fine-tune of ICEBERG 2.1 msg_all inten_contr (MIT): {os.path.relpath(a.ft_ckpt, R)}'),
               os.path.join(FT_DIR, 'inten.pt'))
    json.dump(dict(title='casmi26-ice-ft', id=FT_DS, licenses=[dict(name='other')]),
              open(os.path.join(FT_DIR, 'dataset-metadata.json'), 'w'), indent=1)
    sys.argv = ['build_v4e.py', '--fams', a.fams, '--ranker', a.ranker, '--engine', 'A', '--pc_ice', '--no_dataset',
                '--kernel', a.kernel]
    E4.main()
    nbd = os.path.join(R, 'kaggle', 'nb_' + a.kernel.replace('casmi26-', '').replace('-inference', ''))
    km_f = os.path.join(nbd, 'kernel-metadata.json'); km = json.load(open(km_f))
    km['dataset_sources'].append(FT_DS); json.dump(km, open(km_f, 'w'), indent=1)
    nb_f = os.path.join(nbd, f'{a.kernel}.ipynb'); nb = json.load(open(nb_f, encoding='utf-8'))
    src0 = ''.join(nb['cells'][0]['source'])
    nb['cells'][0]['source'] = ['# CASMI26 v5 = v4g + timsTOF fine-tuned ICEBERG intensity model\n'] + nb['cells'][0]['source']
    json.dump(nb, open(nb_f, 'w', encoding='utf-8'), indent=1)
    print('[build_v5] FT dataset', FT_DIR, '| notebook', nbd, '| sources', km['dataset_sources'])


if __name__ == '__main__':
    main()
