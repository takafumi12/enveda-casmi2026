"""PROP-127 段 3 の smoke: scripts/p125_nbrun.py (v5 の 4 本 + casmi26-p121-a + casmi26-p125-c) に casmi26-p127-c (scripts/p127_dataset.py の木そのもの。
--fault なら故障注入の木) を足す。casmi26-p125-c は常に正の木 (PROP-125 の故障注入は使わない)。
usage: scripts/p127_nbrun.py [--fault] <p096_nbrun の引数...>
"""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
fault = '--fault' in sys.argv
if fault:
    sys.argv.remove('--fault')
import p125_nbrun  # noqa: E402,F401  (INPUTS = v5 の 4 本 + casmi26-p121-a + casmi26-p125-c、--fault は上で外したので p125 は正の木)
import p096_nbrun as R  # noqa: E402

assert not p125_nbrun.fault
KA = os.path.join(R.MAIN, 'processed/kaggle_assets')
R.INPUTS['casmi26-p127-c'] = os.path.join(KA, 'casmi26-p127-c-fault' if fault else 'casmi26-p127-c', 'casmi26-p127-c')
assert os.path.isfile(os.path.join(R.INPUTS['casmi26-p127-c'], 'MANIFEST.json')), R.INPUTS['casmi26-p127-c']
assert sorted(R.INPUTS) == ['casmi26-p103-assets', 'casmi26-p103-own', 'casmi26-p103-pcl', 'casmi26-p103-pctier', 'casmi26-p121-a',
                            'casmi26-p125-c', 'casmi26-p127-c'], sorted(R.INPUTS)
print('[p127 nbrun] p127-c', R.INPUTS['casmi26-p127-c'], '| P127_GUARD_THETA', os.environ.get('P127_GUARD_THETA', '(NB の既定 1)'), flush=True)
if __name__ == '__main__':
    R.main()
