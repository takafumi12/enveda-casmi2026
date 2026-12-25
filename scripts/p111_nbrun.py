"""PROP-111 段 4: p103_s3_nbrun (δ′4 の Dataset の組 4 本だけ) と同じで、環境変数 P111_OWN があれば casmi26-p103-own をその dir
(私的な写し: ranker だけ新、data/processed/p111/judge/own_new) に差し替える。NB の cell 9 が ranker と MANIFEST の sha を assert する。
usage: P111_OWN=<dir> scripts/p111_nbrun.py <p096_nbrun の引数...>
"""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import p103_s3_nbrun as S  # noqa: E402

R = S.R
own = os.environ.get('P111_OWN', '')
if own:
    assert os.path.isfile(os.path.join(own, 'MANIFEST.json')), own
    R.INPUTS['casmi26-p103-own'] = os.path.realpath(own)
print('[p111 nbrun] casmi26-p103-own =', R.INPUTS['casmi26-p103-own'], flush=True)
if __name__ == '__main__':
    R.main()
