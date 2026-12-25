"""PROP-133 段 ④ の smoke: scripts/p125_nbrun.py (v5 の 4 本 + casmi26-p121-a + casmi26-p125-c) に casmi26-p133<x>-c (scripts/p133/lb_dataset.py の木
そのもの。--fault なら D の故障注入の木) を足す。x は env P133_ARM (d = D_r3+守り、a = A′+守り、既定 d)。kernel-metadata (casmi26-p133<x>-src) の
dataset_sources と同じ 7 本 (p130_nbrun の casmi26-p130-c を替えた形)。
usage: P133_ARM=d|a scripts/p133/nbrun.py [--fault] <p096_nbrun の引数...>
"""
import json, os, sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))   # scripts/
fault = '--fault' in sys.argv
if fault:
    sys.argv.remove('--fault')
X = os.environ.get('P133_ARM', 'd')
assert X in ('d', 'a'), X
assert not (fault and X != 'd'), '故障注入の木は d だけ'
import p125_nbrun  # noqa: E402,F401
import p096_nbrun as R  # noqa: E402

assert not p125_nbrun.fault
KA = os.path.join(R.MAIN, 'processed/kaggle_assets')
name = f'casmi26-p133{X}-c'
R.INPUTS[name] = os.path.join(KA, f'{name}-fault' if fault else name, name)
assert os.path.isfile(os.path.join(R.INPUTS[name], 'MANIFEST.json')), R.INPUTS[name]
assert sorted(R.INPUTS) == sorted(['casmi26-p103-assets', 'casmi26-p103-own', 'casmi26-p103-pcl', 'casmi26-p103-pctier', 'casmi26-p121-a',
                                   'casmi26-p125-c', name]), sorted(R.INPUTS)
_km = json.load(open(os.path.join(R.MAIN, f'processed/kaggle_push/casmi26-p133{X}-src/kernel-metadata.json')))
assert sorted(s.split('/')[-1] for s in _km['dataset_sources']) == sorted(R.INPUTS), ('kernel-metadata の dataset_sources と INPUTS が違う', _km['dataset_sources'])
print('[p133 nbrun]', X, name, R.INPUTS[name], '| P128_GUARD', os.environ.get('P128_GUARD', '(NB の既定)'), flush=True)
if __name__ == '__main__':
    R.main()
