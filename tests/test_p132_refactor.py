"""PROP-132 R1 の部品の単体の検査 (照合の器 refactor_golden の check が coverage の下で走らせる)。data/ は読まない・書かない。"""
import os, pickle, sys, types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
import pytest  # noqa: E402
import srcload  # noqa: E402


def test_load_reuses_copy():
    a = srcload.load('lanes'); b = srcload.load('lanes')
    assert a is b and a.__file__.endswith('src/casmi/lanes.py')


def test_load_package_branch(monkeypatch):
    pkg = types.ModuleType('casmi'); pkg.__file__ = os.path.join(ROOT, 'src/casmi/__init__.py'); pkg.__path__ = [os.path.join(ROOT, 'src/casmi')]
    for k in ('casmi', 'casmi.judge', '_casmi_src_judge'):
        monkeypatch.delitem(sys.modules, k, raising=False)
    monkeypatch.setitem(sys.modules, 'casmi', pkg)
    m = srcload.load('judge')
    assert m.__name__ == 'casmi.judge' and srcload.load('judge') is m


def test_guard_raises_only_for_moved():
    mod = types.ModuleType('p132_fake'); mod.x = 1; mod.y = 2
    sys.modules['p132_fake'] = mod
    srcload.guard('p132_fake', {'x'})
    with pytest.raises(AttributeError):
        mod.x = 3
    with pytest.raises(AttributeError):
        del mod.x
    mod.y = 5; del mod.y
    assert mod.x == 1 and not hasattr(mod, 'y')


def test_shim_guard_real():
    import p114_spec as SP
    with pytest.raises(AttributeError):
        SP.rp = None
    o = SP.OUT; SP.OUT = o          # 外から書かれる名前は通す


def test_mkeys_key1_and_v2(tmp_path, monkeypatch):
    MK = srcload.load('mkeys')
    s, k, e = MK.key1('CCO'); assert k and not e
    s, k, e = MK.key1('not_a_smiles(('); assert k is None and not e   # 読めない SMILES は metric_key が None を返す (例外ではない)
    import importlib
    M = importlib.import_module('casmi.metric')
    with monkeypatch.context() as mp:
        mp.setattr(M, 'metric_key', lambda s: (_ for _ in ()).throw(ValueError('x')))
        s, k, e = MK.key1('CCO'); assert k is None and e          # 例外は err で数える (元の _mk1 は黙って None)
    assert MK._key2('CCO')[1] == MK.key1('CCO')[1]
    store = {}
    got = MK.cached_legacy(['CCO', None, 'CCO'], store, str(tmp_path / 'c.pkl'), MK._key2, 1)
    assert got[0] == got[2] and got[1] is None and pickle.load(open(tmp_path / 'c.pkl', 'rb')) == store
    p = str(tmp_path / 'k.mk2.pkl')
    MK.save_v2(p, {'CCO': got[0]}, 0)
    assert MK.load_v2(p) == {'CCO': got[0]}
    with pytest.raises(AssertionError):
        MK.save_v2(str(tmp_path / 'p120/mkey.pkl'), {}, 0)
