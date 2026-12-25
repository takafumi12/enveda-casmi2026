"""PROP-112 段 3 の smoke: scripts/p103_s3_nbrun.py と同じ入力の組 (自前の 4 本) で、casmi26-p103-own と casmi26-p103-assets を
δ′ v5 の新しい版 (scripts/p112_own.py・scripts/p112_assets.py の出力 = upload する木そのもの) に替える。
usage: scripts/p112_nbrun.py <p096_nbrun の引数...>
"""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import p103_s3_nbrun  # noqa: E402,F401  (INPUTS を自前の 4 本にする)
import p096_nbrun as R  # noqa: E402

KA = os.path.join(R.MAIN, 'processed/kaggle_assets')
R.INPUTS['casmi26-p103-own'] = os.path.join(KA, 'casmi26-p112-own/casmi26-p103-own')
R.INPUTS['casmi26-p103-assets'] = os.path.join(KA, 'casmi26-p112-assets/casmi26-p103-assets')
for k in ('casmi26-p103-own', 'casmi26-p103-assets'):
    assert os.path.isfile(os.path.join(R.INPUTS[k], 'MANIFEST.json')), R.INPUTS[k]
assert sorted(R.INPUTS) == ['casmi26-p103-assets', 'casmi26-p103-own', 'casmi26-p103-pcl', 'casmi26-p103-pctier'], sorted(R.INPUTS)
print('[p112 nbrun] own', R.INPUTS['casmi26-p103-own'], '| assets', R.INPUTS['casmi26-p103-assets'], flush=True)
if __name__ == '__main__':
    R.main()
