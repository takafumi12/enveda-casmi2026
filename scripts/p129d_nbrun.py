"""PROP-129 段 4 の LB (D+守り) の smoke: scripts/p128_nbrun.py の INPUTS (v5 の 4 本 + casmi26-p121-a + casmi26-p125-c + casmi26-p128-c) の
casmi26-p128-c を 130 の casmi26-p130-c (δ_J、常に正の木) に替え、casmi26-p129d-c (scripts/p129d_dataset.py の木そのもの。--fault なら故障注入の木) を足す。
kernel-metadata (casmi26-p129d-src) の dataset_sources と同じ 8 本。
usage: scripts/p129d_nbrun.py [--fault] <p096_nbrun の引数...>
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
fault = '--fault' in sys.argv
if fault:
    sys.argv.remove('--fault')
import p128_nbrun  # noqa: E402,F401  (--fault を抜いた後に読む = 上流の木は正の木)
import p096_nbrun as R  # noqa: E402

KA = os.path.join(R.MAIN, 'processed/kaggle_assets')
del R.INPUTS['casmi26-p128-c']
R.INPUTS['casmi26-p130-c'] = os.path.join(KA, 'casmi26-p130-c', 'casmi26-p130-c')
R.INPUTS['casmi26-p129d-c'] = os.path.join(KA, 'casmi26-p129d-c-fault' if fault else 'casmi26-p129d-c', 'casmi26-p129d-c')
for k in ('casmi26-p130-c', 'casmi26-p129d-c'):
    assert os.path.isfile(os.path.join(R.INPUTS[k], 'MANIFEST.json')), R.INPUTS[k]
assert 'fault' not in R.INPUTS['casmi26-p130-c'] and 'fault' not in R.INPUTS['casmi26-p125-c'], R.INPUTS
_km = json.load(open(os.path.join(R.MAIN, 'processed/kaggle_push/casmi26-p129d-src/kernel-metadata.json')))
assert sorted(s.split('/')[-1] for s in _km['dataset_sources']) == sorted(R.INPUTS), ('kernel-metadata の dataset_sources と INPUTS が違う', _km['dataset_sources'])
print('[p129d nbrun] p129d-c', R.INPUTS['casmi26-p129d-c'], '| p130-c', R.INPUTS['casmi26-p130-c'], '| P129_ARM', os.environ.get('P129_ARM', '(NB の既定)'), flush=True)
if __name__ == '__main__':
    R.main()
