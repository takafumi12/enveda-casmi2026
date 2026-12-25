"""PROP-103 段 3 の smoke: scripts/p096_nbrun.py をそのまま使い、/kaggle/input を δ′4 の提出版の Dataset の組 (自前の 4 本) だけにする
(casmi26-p103-{assets,pctier,pcl,own}。p071-assets・p026-pctier・casmi26-pcl・p102-own・p096-q は置かない = 提出物がそれに頼らないことも見る)。
usage: scripts/p103_s3_nbrun.py <p096_nbrun の引数...>
"""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import p096_nbrun as R  # noqa: E402

R.INPUTS.clear()
for _d in ('casmi26-p103-assets', 'casmi26-p103-pctier', 'casmi26-p103-pcl', 'casmi26-p103-own'):
    R.INPUTS[_d] = os.path.join(R.MAIN, 'processed/kaggle_assets', _d)
    assert os.path.isfile(os.path.join(R.INPUTS[_d], 'MANIFEST.json')), R.INPUTS[_d]
if __name__ == '__main__':
    R.main()
