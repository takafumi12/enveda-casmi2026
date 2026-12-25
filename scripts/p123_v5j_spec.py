"""PROP-123 段 0c (v5_J−): p114_spec を import 時に差し替える (p114_spec.py そのものは変えない = 他の PROP・lane の既定は不変)。
  - SP.OUT = data/processed/p123/v5j/p114 (base_v5・keys・replay をここに。p114 の dir には書かない)
  - SP.spec に名前を足す (SP.SPECS・V5・MM2A のリストには足さない):
      v5j_<ln>  : v5 の BASE (capture × 9c の ranker)。ln = j_c1np・j_c1x (p123/v5j/runs と cap) は identity=True (post = NB の submission.csv)
      v5jm_<ln> : BASE を e1_J− に差し替えた再生。identity=False。kw_add に p123/v5j/add/v5jm_<ln>/r*/kwadd (GL/ICE/GL2 の足し) を順に足す
      ln = mm2a_0〜2 は p114_spec の mm2a_k と同じ run (kw・kw_add・comp・capture)
p114_replay・p114_prep・p119_add はモジュール属性 SP.spec・SP.OUT を呼ぶ時点で読むので、先にこのモジュールを import すれば効く。
"""
import glob, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import p114_spec as SP  # noqa: E402

V5J = os.path.join(SP.PR, 'p123/v5j')
SP.OUT = os.path.join(V5J, 'p114')
J_LANES = ['j_c1np', 'j_c1x']
MM2A = list(SP.MM2A)
_spec0 = SP.spec


def kwadd(name):
    return sorted(glob.glob(os.path.join(V5J, 'add', name, 'r*', 'kwadd')))


def spec(name):
    for pre, ident in (('v5jm_', False), ('v5j_', True)):
        if name.startswith(pre):
            ln = name[len(pre):]
            if ln in J_LANES:
                kw = os.path.join(V5J, 'runs', ln, 'kroot/kaggle/working')
                s = dict(name=name, kw=kw, kw_add=[], comp=os.path.join(V5J, 'comp', ln), identity=ident,
                         capture=os.path.join(V5J, 'cap', ln, 'kroot/kaggle/working/p111_feats.pkl'), layer=ln)
            elif ln in MM2A:
                s = dict(_spec0(ln)); s['name'] = name; s['kw_add'] = list(s['kw_add'])
            else:
                raise KeyError(name)
            if pre == 'v5jm_':
                s['kw_add'] = s['kw_add'] + kwadd(name)
            return s
    return _spec0(name)


SP.spec = spec
