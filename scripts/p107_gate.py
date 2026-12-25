"""PROP-107: δ′ の cell 15 の promote に門 gate<th> を付ける置換 (再生の腕と段 1 の版で同じ文面を使う)。

門: promote の分子のうち、枠の 1 位 pc₀ (= final[0]) の metric_identity が e1 (BASE の smis の全部) の key に無く、
かつ e1 の 1 位の engine 2 の順位 (ENG[str(mid)]['smiles'] を metric_identity で重複除去した順位、fuse2 と同じ数え方、上位 200 まで) ≤ TH107
なら final[0] と final[1] (= e1 の 1 位) を入れ替える。th 0 = identity control (誰も入れ替わらない)。
metric_identity は cell 19 (提出 NB の code cell 20) の定義 (# [PROP-059 置換 から metric_identity の定義の終わりまで) をそのまま前に置く。
数: _G107 = dict(promoted, gated, pc_in_e1, no_eng, short, e1top_not_in_eng, e1top_rank_gt)、門を通った分子 = _G107_MIDS。
"""

PROMOTE_LINE = "            final = promote(smis, keys, p['pc'], p['pc_keys'], slots)\n"
GATED_LINE = "            final = _gate107(mid, smis, promote(smis, keys, p['pc'], p['pc_keys'], slots))   # [PROP-107 置換] promote の門\n"
MI_HEAD = '# [PROP-059 置換: fuse2 を metric-identity fusion に'

GATE_SRC = '''
# [PROP-107 追加] promote の門: 枠の 1 位 pc₀ が e1 に居らず、e1 の 1 位を engine 2 が上位 TH107 に置く分子は pc₀ を 2 位に
TH107 = {th}
_G107 = dict(promoted=0, gated=0, pc_in_e1=0, no_eng=0, short=0, e1top_not_in_eng=0, e1top_rank_gt=0)
_G107_MIDS = []


def _gate107(mid, smis, final):
    _G107['promoted'] += 1
    if len(final) < 2 or not smis:
        _G107['short'] += 1
        return final
    e1k = {{metric_identity(s) for s in smis}}
    e1k.discard(None)
    if metric_identity(final[0]) in e1k:
        _G107['pc_in_e1'] += 1
        return final
    e = ENG.get(str(mid))
    if not e or not e.get('smiles'):
        _G107['no_eng'] += 1
        return final
    k1 = metric_identity(smis[0])
    seen, r = set(), None
    for s in e['smiles']:
        k = metric_identity(s)
        if k is None or k in seen:
            continue
        seen.add(k)
        if k == k1:
            r = len(seen)
            break
        if len(seen) >= 200:
            break
    if r is None:
        _G107['e1top_not_in_eng'] += 1
        return final
    if r > TH107:
        _G107['e1top_rank_gt'] += 1
        return final
    assert final[1] == smis[0], (mid, 'promote の 2 位が e1 の 1 位でない')
    _G107['gated'] += 1
    _G107_MIDS.append(str(mid))
    return [final[1], final[0]] + list(final[2:])


'''


def mi_prelude(c19, mi_end):
    """c19 (提出 NB の cell 19 の文面) から metric_identity の定義までを切り出す。mi_end = metric_identity の定義の文面 (再生では MI_NEW)"""
    assert c19.count(MI_HEAD) == 1 and c19.count(mi_end) == 1
    i, j = c19.index(MI_HEAD), c19.index(mi_end) + len(mi_end)
    return c19[i:j]


def patch_c15(c15, c19, mi_end, th):
    assert c15.count(PROMOTE_LINE) == 1, '置換の 1 か所 (promote の行) が見つからない'
    return mi_prelude(c19, mi_end) + GATE_SRC.format(th=int(th)) + c15.replace(PROMOTE_LINE, GATED_LINE)
