"""PROP-147 段 4 の smoke の nbrun (提出 NB casmi26-<欄>-src、欄は env P147_K = p147b2|p147b2o|p147b3n|p147b3c|p147ap): scripts/p136/nbrun_d.py の写し。
scripts/p125_nbrun.py (v5 の 4 本 + casmi26-p121-a + casmi26-p125-c) に、R_s の engine 1 の役の木 casmi26-p136-rs と C の木 (欄の Dataset、
scripts/p147/lb_dataset.py の木。ap は casmi26-p136d-c のまま。--fault なら故障注入の木) を足す。kernel-metadata の dataset_sources と同じ 8 本を assert する。
usage: P147_K=<欄> scripts/p147/nbrun.py [--fault] <p096_nbrun の引数...>
"""
import json, os, sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))   # scripts/
fault = '--fault' in sys.argv
if fault:
    sys.argv.remove('--fault')
import p125_nbrun  # noqa: E402,F401
import p096_nbrun as R  # noqa: E402

K = os.environ.get('P147_K', '')
DSN = {'p147b2': 'casmi26-p147b2-c', 'p147b2o': 'casmi26-p147b2-c', 'p147b3n': 'casmi26-p147b3n-c', 'p147b3c': 'casmi26-p147b3c-c', 'p147ap': 'casmi26-p136d-c'}
assert K in DSN, ('P147_K', K)
assert not p125_nbrun.fault
KA = os.path.join(R.MAIN, 'processed/kaggle_assets')
name, rs = DSN[K], 'casmi26-p136-rs'
R.INPUTS[name] = os.path.join(KA, f'{name}-fault' if fault else name, name)
R.INPUTS[rs] = os.path.join(KA, rs, rs)
for n in (name, rs):
    assert os.path.isfile(os.path.join(R.INPUTS[n], 'MANIFEST.json')), R.INPUTS[n]
assert sorted(R.INPUTS) == sorted(['casmi26-p103-assets', 'casmi26-p103-own', 'casmi26-p103-pcl', 'casmi26-p103-pctier', 'casmi26-p121-a',
                                   'casmi26-p125-c', name, rs]), sorted(R.INPUTS)
_km = json.load(open(os.path.join(R.MAIN, f'processed/kaggle_push/casmi26-{K}-src/kernel-metadata.json')))
assert sorted(s.split('/')[-1] for s in _km['dataset_sources']) == sorted(R.INPUTS), ('kernel-metadata の dataset_sources と INPUTS が違う', _km['dataset_sources'])
print('[p147 nbrun]', K, name, R.INPUTS[name], '|', rs, '| P128_GUARD', os.environ.get('P128_GUARD', '(NB の既定)'), flush=True)
if __name__ == '__main__':
    R.main()
