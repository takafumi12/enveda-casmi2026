"""PROP-104 段 2 (c1027-C) の smoke: scripts/p103_s3_nbrun.py と同じ入力の組 (自前の 4 本) で、casmi26-p103-assets だけを
新しい版 (scripts/p104_c_assets.py の出力、読まない第三者の重み 9 本を外した) に替える。--assets old で元の版 (故障注入用)。
usage: scripts/p104_c_nbrun.py [--assets new|old] <p096_nbrun の引数...>
"""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
which = 'new'
if len(sys.argv) > 2 and sys.argv[1] == '--assets':
    which = sys.argv[2]
    del sys.argv[1:3]
assert which in ('new', 'old'), which
import p103_s3_nbrun  # noqa: E402,F401  (INPUTS を自前の 4 本にする)
import p096_nbrun as R  # noqa: E402

if which == 'new':
    R.INPUTS['casmi26-p103-assets'] = os.path.join(R.MAIN, 'processed/kaggle_assets/casmi26-p104c-assets/casmi26-p103-assets')
assert os.path.isfile(os.path.join(R.INPUTS['casmi26-p103-assets'], 'MANIFEST.json')), R.INPUTS['casmi26-p103-assets']
assert sorted(R.INPUTS) == ['casmi26-p103-assets', 'casmi26-p103-own', 'casmi26-p103-pcl', 'casmi26-p103-pctier'], sorted(R.INPUTS)
print('[p104c nbrun] assets', which, R.INPUTS['casmi26-p103-assets'], flush=True)
if __name__ == '__main__':
    R.main()
