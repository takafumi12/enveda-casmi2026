"""PROP-136 の smoke の nbrun: scripts/p121_nbrun.py (α_d の入力 = v5 の 4 本 + casmi26-p121-a) に、腕の engine 1 の Dataset を足す。
腕は env P136_SMK_ARM (O・P・Rs)。O は足さない (I1 用、α_d と同じ 5 本)。P は casmi26-p136-p、Rs は casmi26-p136-rs
(scripts/p136/e1_datasets.py の木そのもの。--fault なら scripts/p136/fault_tree.py の故障注入の木)。
kernel-metadata (P・Rs は kaggle_push の src、O は data/processed/p136/nb の写し) の dataset_sources と INPUTS が同じことを assert する。
usage: P136_SMK_ARM=P scripts/p136/nbrun.py [--fault] <p096_nbrun の引数...>
"""
import json, os, sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))   # scripts/
fault = '--fault' in sys.argv
if fault:
    sys.argv.remove('--fault')   # p121_nbrun の --fault (casmi26-p121-a の故障注入) は使わない
import p121_nbrun  # noqa: E402,F401
import p096_nbrun as R  # noqa: E402

assert not p121_nbrun.fault
ARM = os.environ.get('P136_SMK_ARM', '')
assert ARM in ('O', 'P', 'Rs'), ('P136_SMK_ARM は O・P・Rs のどれか', ARM)
KA = os.path.join(R.MAIN, 'processed/kaggle_assets')
SRC = {'O': os.path.join(R.MAIN, 'processed/p136/nb/casmi26-p136o-src'),
       'P': os.path.join(R.MAIN, 'processed/kaggle_push/casmi26-p136p-src'),
       'Rs': os.path.join(R.MAIN, 'processed/kaggle_push/casmi26-p136a-src')}[ARM]
name = {'O': None, 'P': 'casmi26-p136-p', 'Rs': 'casmi26-p136-rs'}[ARM]
assert not (fault and name is None), 'O に故障注入の木は無い'
if name:
    R.INPUTS[name] = os.path.join(KA, f'{name}-fault' if fault else name, name)
    assert os.path.isfile(os.path.join(R.INPUTS[name], 'MANIFEST.json')), R.INPUTS[name]
_km = json.load(open(os.path.join(SRC, 'kernel-metadata.json')))
assert sorted(s.split('/')[-1] for s in _km['dataset_sources']) == sorted(R.INPUTS), ('kernel-metadata の dataset_sources と INPUTS が違う', _km['dataset_sources'], sorted(R.INPUTS))
print('[p136 nbrun] arm', ARM, '| role', name, R.INPUTS.get(name) if name else '-', '| fault', fault, flush=True)
if __name__ == '__main__':
    R.main()
