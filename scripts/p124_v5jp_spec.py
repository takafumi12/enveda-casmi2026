"""PROP-124 (C) v5_J−′ の再生: p123_v5j_spec の上に p114_spec をもう一段差し替える (p114_spec・p123_v5j_spec そのものは変えない)。
  - SP.OUT = data/processed/p124/p114 (base_v5・keys・replay をここに。p123 の dir には書かない)
  - spec 'v5jp_<ln>_<arm>' (ln = j_c1np・j_c1x・mm2a_0〜2、arm = base・f0〜f4・xf):
      v5jm_<ln> (v5_J− の再生 = BASE は e1_J−、kw_add は GL/ICE の足し) と同じで、kw だけ p124/v5jp/kw/<ln>_<arm>
      (v5 の run の kw の全 entry への symlink、eng_lists.json・p086_agree.json だけ p124/e2/arms/<arm>/<ln>/ の物) に替える
先にこのモジュールを import すれば p114_replay・p114_prep が呼ぶ時点の SP.spec・SP.OUT に効く。
"""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import p123_v5j_spec as VS  # noqa: E402  (p114_spec の 1 段目の差し替え)
import p114_spec as SP  # noqa: E402

P124 = os.path.join(SP.PR, 'p124')
SP.OUT = os.path.join(P124, 'p114')
KWROOT = os.path.join(P124, 'v5jp', 'kw')
ARMSDIR = os.path.join(P124, 'e2', 'arms')
LANES = ['j_c1np', 'j_c1x'] + list(VS.MM2A)
ARMS = ['base', 'f0', 'f1', 'f2', 'f3', 'f4', 'xf']
_spec1 = SP.spec   # p123_v5j_spec.spec
assert not SP.OUT.startswith(os.path.join(SP.PR, 'p123'))


def parse(name):
    assert name.startswith('v5jp_'), name
    ln, arm = name[len('v5jp_'):].rsplit('_', 1)
    assert ln in LANES and arm in ARMS, name
    return ln, arm


def spec(name):
    if not name.startswith('v5jp_'):
        return _spec1(name)
    ln, arm = parse(name)
    s = dict(_spec1('v5jm_' + ln))
    s.update(name=name, kw=os.path.join(KWROOT, f'{ln}_{arm}'), kw_add=list(s['kw_add']), identity=False,
             kw_src=s['kw'], e2_src=os.path.join(ARMSDIR, arm, ln))
    return s


SP.spec = spec
