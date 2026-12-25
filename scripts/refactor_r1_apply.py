"""PROP-132 R1 の shim の書き換え (1 回だけ、照合の固定値を取った後に)。各置換は元の文字列が 1 回だけ在ることを assert。
usage: .venv/bin/python scripts/refactor_r1_apply.py   (済みなら何もしない)
"""
import os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
LOADER = "from srcload import load as _p132_load, guard as _p132_guard  # noqa: E402  (PROP-132 R1)\n"


def sub(path, pairs, tail):
    p = os.path.join(HERE, path)
    s = open(p, encoding='utf-8').read()
    if 'PROP-132 R1' in s:
        print('済み', path); return
    for old, new in pairs:
        assert s.count(old) == 1, (path, old[:80], s.count(old))
        s = s.replace(old, new)
    s = s.rstrip('\n') + '\n' + tail
    if "if __name__ == '__main__':" in s:
        # guard は module の最後の定義の後・main の呼び出しの前に
        i = s.rfind("\nif __name__ == '__main__':")
        body, g = s[:i], s[i:]
        tl = tail
        g = g.replace(tl, '')
        s = body.rstrip('\n') + '\n\n\n' + tl + g.rstrip('\n') + '\n'
    open(p, 'w', encoding='utf-8').write(s)
    print('書き換え', path)


def fn(src, name):
    """src の中の top-level の def name(...) の全文 (次の top-level 文の前まで)"""
    m = re.search(rf'^def {name}\(.*?(?=^\S)', src, re.S | re.M)
    assert m, name
    return m.group(0)


def cls(src, name):
    m = re.search(rf'^class {name}\b.*?(?=^\S)', src, re.S | re.M)
    assert m, name
    return m.group(0)


def main():
    # ---------------- K2 p114_spec
    s = open(os.path.join(HERE, 'p114_spec.py'), encoding='utf-8').read()
    a = s.index("MAIN = os.path.realpath"); b = s.index("OUT = os.path.join(PR, 'p114')")
    c = s.index("NB_V5 = "); d = s.index("def spec(name):")
    sub('p114_spec.py', [(s[a:b], LOADER + "_L = _p132_load('lanes')   # lane の登録 (src/casmi/lanes.py)。rp を唯一の入口に\n"
                          "MAIN, PR, _RD, rp = _L.MAIN, _L.PR, _L._RD, _L.rp\n"),
                         (s[c:d], "NB_V5, RANKER_9C, FEATS_MM2A = _L.NB_V5, _L.RANKER_9C, _L.FEATS_MM2A\n"
                          "V5, MM2A, SPECS, LAYER, _wk = _L.V5, _L.MM2A, _L.SPECS, _L.LAYER, _L._wk\n\n\n")],
        "# spec・truth・OUT は外から書き換えられる (p123_v5j_spec・p124_v5jp_spec) ので元に残す。移した名前への代入は落とす (PROP-132)\n"
        "_p132_guard(__name__, {'MAIN', 'PR', '_RD', 'rp', 'NB_V5', 'RANKER_9C', 'FEATS_MM2A', 'V5', 'MM2A', 'SPECS', 'LAYER', '_wk'})\n")
    # ---------------- K1 p070_gate0・p071_replay
    sub('p070_gate0.py', [("ASSET = os.path.join(ROOT, 'data/processed/kaggle_assets/casmi26-p026-b420-assets')\nWK = 'kroot/kaggle/working'\n",
                           LOADER + "_FM = _p132_load('fwdmods')   # engine・ICE・GL の読み込み (src/casmi/fwdmods.py)\nASSET, WK = _FM.ASSET, _FM.WK\n")],
        "_p132_guard(__name__, {'ASSET', 'WK'})   # REL_TH は外から 20 か所書かれる (凍結の側) ので元に残す\n")
    s = open(os.path.join(HERE, 'p071_replay.py'), encoding='utf-8').read()
    sub('p071_replay.py', [(fn(s, '_mods'), "def _mods():\n    return _FM.mods(G.ASSET)   # PROP-132 R1: src/casmi/fwdmods.mods\n\n\n"),
                           ("import p070_gate0 as G  # noqa: E402\n", "import p070_gate0 as G  # noqa: E402\n" + LOADER + "_FM = _p132_load('fwdmods')\n")],
        "_p132_guard(__name__, {'_mods'})   # pdir は外から書かれる (凍結の側) ので元に残す\n")
    # ---------------- K4 p119_score
    s = open(os.path.join(HERE, 'p119_score.py'), encoding='utf-8').read()
    sub('p119_score.py', [
        ("import p119_lists as PL  # noqa: E402\n", "import p119_lists as PL  # noqa: E402\n" + LOADER + "_J = _p132_load('judge')   # 判定の統計 (src/casmi/judge.py、_v119)\n"),
        (fn(s, 'rr'), "rr = _J.rr\n\n\n"),
        (fn(s, 'cell_mask'), "def cell_mask(X, c):\n    return _J.cell_mask_v119(X, c, CELLS)\n\n\n"),
        (fn(s, 'boot_cell'), "def boot_cell(X, c, col):\n    return _J.boot_cell_v119(X, c, col, CELLS, NB, SEED, MP.Boot)\n\n\n"),
        (fn(s, 'd3'), "def d3(cells):\n    return _J.d3_v119(cells, W)\n\n\n"),
        (fn(s, 'contrast'), "def contrast(X, a, b='base'):\n    \"\"\"腕 a − 腕 b の層ごとの G と D3 中心 (bootstrap)\"\"\"\n    return _J.contrast_v119(X, a, b, CELLS, W, NB, SEED, MP.Boot)\n\n\n"),
        (fn(s, 'split_mrr'), "def split_mrr(X, arm, c):\n    return _J.split_mrr_v119(X, arm, c, CELLS)\n\n\n")],
        "_p132_guard(__name__, {'rr', 'cell_mask', 'boot_cell', 'd3', 'contrast', 'split_mrr'})   # OUT は外から書かれる (凍結の側) ので元に残す\n")
    # ---------------- K4 p114_map
    s = open(os.path.join(HERE, 'p114_map.py'), encoding='utf-8').read()
    sub('p114_map.py', [
        ("import p114_spec as SP  # noqa: E402\n", "import p114_spec as SP  # noqa: E402\n" + LOADER + "_J = _p132_load('judge')   # 判定の統計 (src/casmi/judge.py、_v114)\n"),
        (fn(s, 'rr'), "rr = _J.rr\n\n\n"),
        (cls(s, 'Boot'), "class Boot(_J.BootV114):\n    \"\"\"塊の bootstrap (塊ごとの和と数で、同じ index を腕の間で共有 = paired)。class path は p114_map.Boot のまま (pickle)\"\"\"\n"
                         "    def __init__(self, groups, n=NB, seed=SEED):\n        super().__init__(groups, n, seed)\n\n\n"),
        (fn(s, 'summ'), "def summ(d, groups, seed=SEED):\n    return _J.summ_v114(d, groups, seed, Boot)\n\n\n"),
        (fn(s, 'cell_mask'), "def cell_mask(W, c):\n    return _J.cell_mask_v114(W, c, CELL_PANELS, LAYER_OF)\n\n\n")],
        "_p132_guard(__name__, {'rr', 'Boot', 'summ', 'cell_mask'})   # load_mol は SP.OUT (外から書かれる) を読むので元に残す\n")
    # ---------------- K4 p117_score
    s = open(os.path.join(HERE, 'p117_score.py'), encoding='utf-8').read()
    sub('p117_score.py', [
        ("from casmi import metric  # noqa: E402\n", "from casmi import metric  # noqa: E402\n" + LOADER + "_J = _p132_load('judge')   # 判定の統計 (src/casmi/judge.py、_v117)\n"),
        (cls(s, 'Boot'), "class Boot(_J.BootV117):\n    \"\"\"塊の bootstrap (MH + neg)。G は呼んだ時点の WMN で。class path は p117_score.Boot のまま\"\"\"\n"
                         "    def __init__(self, cl, lay, seed, nb=NB):\n        super().__init__(cl, lay, seed, nb)\n\n"
                         "    def G(self, v, mask=None):\n        \"\"\"分子ごとの値 v → (点, bootstrap の列)、層 MH・neg の平均を WMN で\"\"\"\n        return self.G_wmn(v, mask, WMN)\n\n\n"),
        (fn(s, 'summ'), "summ = _J.summ_v117\n\n\n"),
        (fn(s, 'd3'), "d3 = _J.d3_v117\n\n\n")],
        "_p132_guard(__name__, {'Boot', 'summ', 'd3'})   # load_lane は外から書かれる (p118_score) ので元に残す\n")
    # ---------------- K4 p126_s0
    s = open(os.path.join(HERE, 'p126_s0.py'), encoding='utf-8').read()
    sub('p126_s0.py', [
        ("import p124_s0 as S4  # noqa: E402\n", "import p124_s0 as S4  # noqa: E402\n" + LOADER + "_J = _p132_load('judge')\n"),
        (fn(s, 'cap_rr'), "cap_rr = _J.cap_rr   # PROP-132 R1 (src/casmi/judge.py)\n\n\n")],
        "_p132_guard(__name__, {'cap_rr'})   # NS は外から書かれる (凍結の側) ので元に残す\n")
    # ---------------- K3 p120_feat
    s = open(os.path.join(HERE, 'p120_feat.py'), encoding='utf-8').read()
    sub('p120_feat.py', [
        ("import p114_spec as SP  # noqa: E402\n", "import p114_spec as SP  # noqa: E402\n" + LOADER + "_MKS = _p132_load('mkeys')   # metric key のまとめ計算と cache (src/casmi/mkeys.py)\n"),
        (fn(s, '_mk1'), "_mk1 = _MKS._key2   # (s, metric_key(s))、例外は None (PROP-132 R1)\n\n\n"),
        (fn(s, 'mkeys'), "def mkeys(smis):\n    \"\"\"SMILES → metric_key (cache つき、並列)\"\"\"\n"
                         "    return _MKS.cached_legacy(smis, _MK, MKF, _mk1, int(os.environ.get('CASMI_MAX_WORKERS', '8')), log)\n\n\n")],
        "_p132_guard(__name__, {'_mk1', 'mkeys'})\n")


if __name__ == '__main__':
    sys.exit(main())
