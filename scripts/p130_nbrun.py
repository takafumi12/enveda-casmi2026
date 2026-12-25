"""PROP-130 LB の段の smoke: scripts/p125_nbrun.py (v5 の 4 本 + casmi26-p121-a + casmi26-p125-c) に casmi26-p130-c (scripts/p130_dataset.py の木そのもの。
--fault なら故障注入の木) を足す (scripts/p128_nbrun.py の写しで Dataset だけ p130)。kernel-metadata の dataset_sources (casmi26-p130g-src) と INPUTS の一致を assert。
usage: scripts/p130_nbrun.py [--fault] <p096_nbrun の引数...>
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
fault = '--fault' in sys.argv
if fault:
    sys.argv.remove('--fault')
import p125_nbrun  # noqa: E402,F401
import p096_nbrun as R  # noqa: E402

assert not p125_nbrun.fault
KA = os.path.join(R.MAIN, 'processed/kaggle_assets')
R.INPUTS['casmi26-p130-c'] = os.path.join(KA, 'casmi26-p130-c-fault' if fault else 'casmi26-p130-c', 'casmi26-p130-c')
assert os.path.isfile(os.path.join(R.INPUTS['casmi26-p130-c'], 'MANIFEST.json')), R.INPUTS['casmi26-p130-c']
assert sorted(R.INPUTS) == ['casmi26-p103-assets', 'casmi26-p103-own', 'casmi26-p103-pcl', 'casmi26-p103-pctier', 'casmi26-p121-a',
                            'casmi26-p125-c', 'casmi26-p130-c'], sorted(R.INPUTS)
_km = json.load(open(os.path.join(R.MAIN, 'processed/kaggle_push/casmi26-p130g-src/kernel-metadata.json')))
assert sorted(s.split('/')[-1] for s in _km['dataset_sources']) == sorted(R.INPUTS), ('kernel-metadata の dataset_sources と INPUTS が違う', _km['dataset_sources'])
print('[p130 nbrun] p130-c', R.INPUTS['casmi26-p130-c'], '| P128_GUARD', os.environ.get('P128_GUARD', '(NB の既定)'), flush=True)
if __name__ == '__main__':
    R.main()
