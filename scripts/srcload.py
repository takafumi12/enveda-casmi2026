"""PROP-132 R1: shim が src/casmi の部品を読む入口と、移した名前への書き換えを大きく落とす守り。

load(name): src/casmi/<name>.py を返す。sys.modules['casmi'] がこの worktree の src/casmi なら通常の import、そうでなければ
  (.venv_fwd の engine の process では engine の code/casmi が `casmi` という同じ名前の package なので) package を import せず
  file の path から `_casmi_src_<name>` として読む。src の `casmi` を import すると engine の `from casmi import chem` が落ちる (PROP-132 §6 K1)。
  → load で読む部品 (lanes・fwdmods・judge) は相対 import と `casmi` の import を持たない (mkeys は .venv だけ)。
guard(modname, names): その module の属性のうち names への代入・del を AttributeError で落とす (移した名前は書き換えても
  移した先の関数に効かず黙って別の値を読むため、PROP §論点 3)。
"""
import importlib, importlib.util, os, sys, types

_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src', 'casmi')


def load(name):
    p = os.path.join(_SRC, name + '.py')
    assert os.path.exists(p), p
    key = '_casmi_src_' + name
    for k in ('casmi.' + name, key):     # 既に読んだ写しを使う (path 読みと package の import で 2 つにしない)
        m = sys.modules.get(k)
        if m is not None and os.path.realpath(getattr(m, '__file__', '') or '') == os.path.realpath(p):
            return m
    m = sys.modules.get('casmi')
    if m is not None and getattr(m, '__file__', None) and os.path.realpath(os.path.dirname(m.__file__)) == os.path.realpath(_SRC):
        return importlib.import_module('casmi.' + name)
    sp = importlib.util.spec_from_file_location(key, p)
    mod = importlib.util.module_from_spec(sp)
    sys.modules[key] = mod
    sp.loader.exec_module(mod)
    return mod


class _Guarded(types.ModuleType):
    _P132_MOVED = frozenset()

    def __setattr__(self, k, v):
        if k in type(self)._P132_MOVED:
            raise AttributeError(f'{self.__name__}.{k} は src/casmi へ移した名前 (PROP-132)。書き換えても移した先に効かない → 引数で渡す')
        super().__setattr__(k, v)

    def __delattr__(self, k):
        if k in type(self)._P132_MOVED:
            raise AttributeError(f'{self.__name__}.{k} は src/casmi へ移した名前 (PROP-132)')
        super().__delattr__(k)


def guard(modname, names):
    mod = sys.modules[modname]
    cls = type(f'_Guarded_{modname}', (_Guarded,), dict(_P132_MOVED=frozenset(names)))
    mod.__class__ = cls
    return mod
