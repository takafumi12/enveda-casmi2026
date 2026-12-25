"""[PROP-103 段 0] prop/102-e1-own の scripts/p102p_nbrun.py の写し (棚卸しの strace 用、中身は同じ)。
PROP-102 LB probe の smoke: scripts/p096_nbrun.py をそのまま使い、/kaggle/input の PubChemLite だけを private の写し casmi26-pcl に替える
(公開版の名前を置かない = cell 12 の pubchemlite_fp.npy がちょうど 1 本・private の写しの assert を本番と同じ形で通す)。
usage: scripts/p102p_nbrun.py <p096_nbrun の引数...>
"""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import p096_nbrun as R  # noqa: E402

R.INPUTS.pop('casmi26-pubchemlite-cc0-candidate-fingerprints')
R.INPUTS['casmi26-pcl'] = os.path.join(R.MAIN, 'processed/kaggle_assets/casmi26-pcl')
R.INPUTS['casmi26-p096-q'] = os.path.join(R.MAIN, 'processed/kaggle_assets/casmi26-p096-q')
R.INPUTS['casmi26-p102p-own'] = os.path.join(R.MAIN, 'processed/kaggle_assets/casmi26-p102p-own')
if __name__ == '__main__':
    R.main()
