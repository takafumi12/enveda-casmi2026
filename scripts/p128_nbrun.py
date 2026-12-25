"""PROP-128 段 3 の smoke: scripts/p125_nbrun.py (v5 の 4 本 + casmi26-p121-a + casmi26-p125-c) に casmi26-p128-c (scripts/p128_dataset.py の木そのもの。
--fault なら故障注入の木) を足す。casmi26-p125-c は常に正の木 (PROP-125 の故障注入は使わない)。p128 の NB は c127 を casmi26-p128-c の写しから読むので
casmi26-p127-c は入れない (kernel-metadata の dataset_sources = p125b + casmi26-p128-c と同じ)。
usage: scripts/p128_nbrun.py [--fault] <p096_nbrun の引数...>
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
R.INPUTS['casmi26-p128-c'] = os.path.join(KA, 'casmi26-p128-c-fault' if fault else 'casmi26-p128-c', 'casmi26-p128-c')
assert os.path.isfile(os.path.join(R.INPUTS['casmi26-p128-c'], 'MANIFEST.json')), R.INPUTS['casmi26-p128-c']
assert sorted(R.INPUTS) == ['casmi26-p103-assets', 'casmi26-p103-own', 'casmi26-p103-pcl', 'casmi26-p103-pctier', 'casmi26-p121-a',
                            'casmi26-p125-c', 'casmi26-p128-c'], sorted(R.INPUTS)
_km = json.load(open(os.path.join(R.MAIN, 'processed/kaggle_push/casmi26-p128d-src/kernel-metadata.json')))
assert sorted(s.split('/')[-1] for s in _km['dataset_sources']) == sorted(R.INPUTS), ('kernel-metadata の dataset_sources と INPUTS が違う', _km['dataset_sources'])
print('[p128 nbrun] p128-c', R.INPUTS['casmi26-p128-c'], '| P128_GUARD', os.environ.get('P128_GUARD', '(NB の既定)'), flush=True)
if __name__ == '__main__':
    R.main()
