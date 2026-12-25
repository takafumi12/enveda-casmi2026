"""PROP-132 照合の器の陽性対照 (refactor_golden の子の process で、env P132_NEG=<名前> のときだけ import される)。
わざと壊して、照合が落ちることを見る ([[guards-and-monitors-exist-when-fired]])。check --neg <名前> --only <対象> で使う。
"""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
NEG = os.environ['P132_NEG']
from srcload import load  # noqa: E402

PR = os.path.realpath(os.path.join(ROOT, 'data')) + '/processed'
OD = sys.argv[3]       # 子の argv = [器, '_target', 対象, 出力先]。対象と同じ redirect を import の前に (共有の cache に書かない)
if NEG == 'one_key':
    os.environ['P120_REDIRECT'] = f"p120/mkey.pkl={os.path.relpath(os.path.join(OD, 'k3_mkey_tmp.pkl'), PR)}"
elif NEG == 'feat_one':
    _fd = os.path.join(OD, 'r1_term')
    os.environ['P120_REDIRECT'] = (f"p120/feat/mb32.parquet={os.path.relpath(_fd, PR)}/mb32.parquet,"
                                   f"p120/mkey.pkl={os.path.relpath(os.path.join(_fd, 'mkey_tmp.pkl'), PR)}")

if NEG == 'rp_shortest':          # K2: 最長一致 → 最短一致 (対象と同じ env を lanes を読む前に)
    from refactor_golden import _src_env
    _src_env(sys.argv[2][len('k2_lanes_'):])
    L = load('lanes')
    L._RD.sort(key=lambda t: len(t[0]))
elif NEG == 'assign_moved':       # K2: shim の移した名前に代入 → AttributeError で子が落ちる
    import p114_spec
    p114_spec.rp = lambda rel: rel
elif NEG == 'engine_path':        # K1: engine の module の path を別の版に
    FM = load('fwdmods')
    _m = FM.mods
    FM.mods = lambda asset: _m(os.path.join(ROOT, 'data/processed/kaggle_assets/casmi26-p112-assets/casmi26-p103-assets')
                               if os.path.isdir(os.path.join(ROOT, 'data/processed/kaggle_assets/casmi26-p112-assets/casmi26-p103-assets')) else '/nonexistent')
elif NEG == 'one_key':            # K3: 標本の 1 本の key を変える (IK14 は stereo を含まないので stereo を残しても変わらない → key を直接変える)
    MK = load('mkeys')
    _k = MK._key2
    _done = []

    def _key2(s):
        s2, k = _k(s)
        if k and s.startswith('C') and '@' in s and len(s) % 97 == 0:
            k = k[:-1] + ('A' if k[-1] != 'A' else 'B')
        return s2, k
    MK._key2 = _key2
    import p120_feat as FE
    FE.__dict__['_mk1'] = _key2       # guard を通さず (器の中の対照だけ)
elif NEG == 'cluster_reverse':    # K4: 塊の並びを逆に
    J = load('judge')
    _init = J.BootV114.__init__

    def __init__(self, groups, n, seed):
        _init(self, groups, n, seed)
        k = len(self.u)
        self.u = self.u[::-1]; self.inv = (k - 1) - self.inv; self.c = self.c[::-1]
    J.BootV114.__init__ = __init__
elif NEG == 'feat_one':           # R1 終端: 特徴の表の 1 列を 1 行だけ変える
    import pandas as pd
    import p120_feat as FE
    _b = FE.build

    def build(lane):
        st = _b(lane)
        p = FE.SP.rp(f'p120/feat/{lane}.parquet')
        F = pd.read_parquet(p)
        i = int(F.index[F.y][0])
        F.loc[i, 'A_a'] = F.loc[i, 'A_a'] - 50.0
        F.to_parquet(p, index=False)
        return st
    FE.__dict__['build'] = build
elif NEG == 'write_p120':         # 全段: p120 の下に空ファイルを 1 つ書く
    open(os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed/p120/_p132_neg_probe'), 'w').close()
else:
    raise KeyError(NEG)
