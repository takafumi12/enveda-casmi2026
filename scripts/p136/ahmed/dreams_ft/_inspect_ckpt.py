import sys, types, pickle, time
import torch

class _StubBase(dict):
    _qual = '?'
    def __new__(cls, *a, **k):
        o = dict.__new__(cls)
        o.__dict__['_args'] = a
        return o
    def __init__(self, *a, **k):
        pass
    def __setstate__(self, st):
        if isinstance(st, tuple) and len(st) == 2 and (st[0] is None or isinstance(st[0], dict)):
            st = {**(st[0] or {}), **(st[1] or {})}
        if isinstance(st, dict):
            self.__dict__.update(st)
        else:
            self.__dict__['_state'] = st
    def __repr__(self):
        d = {k: v for k, v in self.__dict__.items()}
        return f'<{self._qual} {d} items={dict(self)}>'

_cache = {}
def _stub(mod, name):
    k = (mod, name)
    if k not in _cache:
        _cache[k] = type(name, (_StubBase,), {'_qual': f'{mod}.{name}'})
    return _cache[k]

SAFE_PREFIX = ('torch', 'collections', 'builtins', 'numpy', 'argparse', 'copyreg', '_codecs', 'pathlib', 'typing')
class Unpickler(pickle.Unpickler):
    def find_class(self, mod, name):
        if mod.startswith('pathlib') and name in ('PosixPath', 'WindowsPath', 'Path'):
            import pathlib
            return pathlib.PurePosixPath
        if mod.split('.')[0] in SAFE_PREFIX:
            try:
                return super().find_class(mod, name)
            except Exception:
                pass
        return _stub(mod, name)

pm = types.ModuleType('stub_pickle'); pm.Unpickler = Unpickler; pm.load = pickle.load; pm.__name__ = 'stub_pickle'
t0 = time.time()
ck = torch.load('data/external/dreams/ssl_model.ckpt', map_location='cpu', pickle_module=pm, weights_only=False, mmap=True)
print('loaded %.1fs' % (time.time() - t0))
print('top keys', list(ck.keys()))
for k, v in ck.items():
    if k not in ('state_dict', 'optimizer_states'):
        print('==', k, repr(v)[:3000])
sd = ck['state_dict']
tot = 0
for k, v in sd.items():
    print(f'{k:70s} {tuple(v.shape)} {v.dtype}')
    tot += v.numel()
print('total params in state_dict', tot)
print('stubs used:', sorted(_cache.keys()))
