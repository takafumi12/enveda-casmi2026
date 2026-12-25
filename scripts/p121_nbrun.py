"""PROP-121 段 3 の smoke: scripts/p112_nbrun.py (v5 の自前の 4 本 = own v2・assets v3・pcl・pctier の upload する木) に
casmi26-p121-a (scripts/p121_dataset.py の木そのもの。--fault なら故障注入の木) を足す。
usage: scripts/p121_nbrun.py [--fault] <p096_nbrun の引数...>
"""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
fault = '--fault' in sys.argv
if fault:
    sys.argv.remove('--fault')
import p112_nbrun  # noqa: E402,F401  (INPUTS = v5 の 4 本)
import p096_nbrun as R  # noqa: E402

KA = os.path.join(R.MAIN, 'processed/kaggle_assets')
R.INPUTS['casmi26-p121-a'] = os.path.join(KA, 'casmi26-p121-a-fault' if fault else 'casmi26-p121-a', 'casmi26-p121-a')
assert os.path.isfile(os.path.join(R.INPUTS['casmi26-p121-a'], 'MANIFEST.json')), R.INPUTS['casmi26-p121-a']
assert sorted(R.INPUTS) == ['casmi26-p103-assets', 'casmi26-p103-own', 'casmi26-p103-pcl', 'casmi26-p103-pctier', 'casmi26-p121-a'], sorted(R.INPUTS)
print('[p121 nbrun] p121-a', R.INPUTS['casmi26-p121-a'], '| P121_MODE', os.environ.get('P121_MODE', '(既定 alpha_d)'), flush=True)
if __name__ == '__main__':
    R.main()
