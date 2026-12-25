"""PROP-102 段 4 の smoke: scripts/p096_nbrun.py をそのまま使い、/kaggle/input を提出版 δ の Dataset の組に替える
(PubChemLite は private の写し casmi26-pcl、自前は casmi26-p102-own だけ。p096-q・p102p-own は置かない = 提出物がそれに頼らないことも見る)。
usage: scripts/p102s_nbrun.py <p096_nbrun の引数...>
"""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import p096_nbrun as R  # noqa: E402

R.INPUTS.pop('casmi26-pubchemlite-cc0-candidate-fingerprints')
for k in ('casmi26-p096-q', 'casmi26-p102p-own'):
    R.INPUTS.pop(k, None)
R.INPUTS['casmi26-pcl'] = os.path.join(R.MAIN, 'processed/kaggle_assets/casmi26-pcl')
R.INPUTS['casmi26-p102-own'] = os.path.join(R.MAIN, 'processed/kaggle_assets/casmi26-p102-own')
if __name__ == '__main__':
    R.main()
