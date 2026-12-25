"""PROP-129 段 3 の smoke: scripts/p128_nbrun.py (v5 の 4 本 + casmi26-p121-a + casmi26-p125-c + casmi26-p128-c、常に正の木) に casmi26-p129-c
(scripts/p129_dataset.py の木そのもの。--fault なら故障注入の木) を足す。kernel-metadata の dataset_sources = p128g + casmi26-p129-c と同じ。
usage: scripts/p129_nbrun.py [--fault] <p096_nbrun の引数...>
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
fault = '--fault' in sys.argv
if fault:
    sys.argv.remove('--fault')
import p128_nbrun  # noqa: E402,F401  (--fault を抜いた後に読む = casmi26-p128-c は正の木)
import p096_nbrun as R  # noqa: E402

KA = os.path.join(R.MAIN, 'processed/kaggle_assets')
R.INPUTS['casmi26-p129-c'] = os.path.join(KA, 'casmi26-p129-c-fault' if fault else 'casmi26-p129-c', 'casmi26-p129-c')
assert os.path.isfile(os.path.join(R.INPUTS['casmi26-p129-c'], 'MANIFEST.json')), R.INPUTS['casmi26-p129-c']
assert 'fault' not in R.INPUTS['casmi26-p128-c'], R.INPUTS['casmi26-p128-c']
_km = json.load(open(os.path.join(R.MAIN, 'processed/kaggle_push/casmi26-p129-src/kernel-metadata.json')))
assert sorted(s.split('/')[-1] for s in _km['dataset_sources']) == sorted(R.INPUTS), ('kernel-metadata の dataset_sources と INPUTS が違う', _km['dataset_sources'])
print('[p129 nbrun] p129-c', R.INPUTS['casmi26-p129-c'], '| P129_ARM', os.environ.get('P129_ARM', '(NB の既定)'), flush=True)
if __name__ == '__main__':
    R.main()
