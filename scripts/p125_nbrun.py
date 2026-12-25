"""PROP-125 段 3 の smoke: scripts/p121_nbrun.py (v5 の 4 本 + casmi26-p121-a) に casmi26-p125-c (scripts/p125_dataset.py の木そのもの。
--fault なら故障注入の木) を足す。
usage: scripts/p125_nbrun.py [--fault] <p096_nbrun の引数...>
"""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
fault = '--fault' in sys.argv
if fault:
    sys.argv.remove('--fault')
import p121_nbrun  # noqa: E402,F401  (INPUTS = v5 の 4 本 + casmi26-p121-a)
import p096_nbrun as R  # noqa: E402

KA = os.path.join(R.MAIN, 'processed/kaggle_assets')
R.INPUTS['casmi26-p125-c'] = os.path.join(KA, 'casmi26-p125-c-fault' if fault else 'casmi26-p125-c', 'casmi26-p125-c')
assert os.path.isfile(os.path.join(R.INPUTS['casmi26-p125-c'], 'MANIFEST.json')), R.INPUTS['casmi26-p125-c']
assert not p121_nbrun.fault
assert sorted(R.INPUTS) == ['casmi26-p103-assets', 'casmi26-p103-own', 'casmi26-p103-pcl', 'casmi26-p103-pctier', 'casmi26-p121-a',
                            'casmi26-p125-c'], sorted(R.INPUTS)
print('[p125 nbrun] p125-c', R.INPUTS['casmi26-p125-c'], '| P125_ARM', os.environ.get('P125_ARM', '(NB の既定)'), flush=True)
if __name__ == '__main__':
    R.main()
