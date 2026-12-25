"""PROP-136 S3-6 の smoke の nbrun (δ_R+守りの NB casmi26-p136d-src): scripts/p137/nbrun.py の型。scripts/p125_nbrun.py (v5 の 4 本 + casmi26-p121-a +
casmi26-p125-c) に、R_s の engine 1 の役の木 casmi26-p136-rs (scripts/p136/e1_datasets.py の木そのもの) と δ の木 casmi26-p136d-c
(scripts/p136/lb_dataset.py の木。--fault なら故障注入の木) を足す。kernel-metadata (casmi26-p136d-src) の dataset_sources と同じ 8 本を assert する。
usage: scripts/p136/nbrun_d.py [--fault] <p096_nbrun の引数...>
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

assert not p125_nbrun.fault
KA = os.path.join(R.MAIN, 'processed/kaggle_assets')
name, rs = 'casmi26-p136d-c', 'casmi26-p136-rs'
R.INPUTS[name] = os.path.join(KA, f'{name}-fault' if fault else name, name)
R.INPUTS[rs] = os.path.join(KA, rs, rs)
for n in (name, rs):
    assert os.path.isfile(os.path.join(R.INPUTS[n], 'MANIFEST.json')), R.INPUTS[n]
assert sorted(R.INPUTS) == sorted(['casmi26-p103-assets', 'casmi26-p103-own', 'casmi26-p103-pcl', 'casmi26-p103-pctier', 'casmi26-p121-a',
                                   'casmi26-p125-c', name, rs]), sorted(R.INPUTS)
_km = json.load(open(os.path.join(R.MAIN, 'processed/kaggle_push/casmi26-p136d-src/kernel-metadata.json')))
assert sorted(s.split('/')[-1] for s in _km['dataset_sources']) == sorted(R.INPUTS), ('kernel-metadata の dataset_sources と INPUTS が違う', _km['dataset_sources'])
print('[p136d nbrun]', name, R.INPUTS[name], '|', rs, '| P128_GUARD', os.environ.get('P128_GUARD', '(NB の既定)'), flush=True)
if __name__ == '__main__':
    R.main()
