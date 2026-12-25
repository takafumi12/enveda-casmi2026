"""PROP-082 部品の文字列の唯一の場所 (提出 NB と再生で同じ文字列を exec する)。

ADJ_SRC: cell 19 の群の中の並べ替えに渡す GL の点の dict を、対の判別器で作り直す関数 `_p82_adjust`。
  - 群 = gl_fuse.rerank_multi と同じ (list の先頭 top_n の中の同じ分子式、GL の点の引き方も smiles → key の順)
  - 門 (gate) = 'group' (主、2026-10-18 に J の記述を見て対の門から変更 — rules_addendum.json): 群の covered な候補が 1 つでも
    MSG (公式 GLACIER の学習集合 train ∪ val) の key にある (か key が作れない) なら、その群は判別器を使わない (B0 のまま)。
    'pair' (最初に登録した形): 対の 2 候補とも MSG に無い対だけ判別器。'none': 門なし (記述用)。
    門が開いても logit の出ない対 (両方の予測がある spectrum が無い) は k·(B0a − B0b) (= 今の GL の点と同じ順の情報)
  - 点 = PROP-081 の rr_scores_d と同じ 1 次変換: s_a = B0_a + (1/(k n)) Σ_b [L(a,b) − k (B0_a − B0_b)] (門の閉じた対は 0)。
    門の開く対が群に無ければ s = B0 そのもの (浮動小数も同じ) → 判別器を使わない分子・群は今の本線と同じ順
  - 返す dict は元の g の写しに、群の covered な候補の smiles の点だけ書き換えたもの
CELL19_OLD / CELL19_NEW: cell 19 の 1 か所の置換 (rerank_multi に渡す GL の dict を _P82_ADJ(...) の戻り値に)。
"""

ADJ_SRC = r'''
import math as _m82


def _p82_clean(v):
    try:
        return float(v) if v is not None and _m82.isfinite(float(v)) else None
    except (TypeError, ValueError):
        return None


def _p82_adjust(mid, smis, keys, forms, g, pair_L, in_msg, k_b0, gate='group', stats=None, top_n=None):
    """g = gl_of(mid) ({smiles: GL の点})。pair_L(mid, [(a, b), ...]) -> {(a, b): logit} (出ない対は入れない)。
    in_msg(smiles) -> bool | None (None = key が作れない → 門は閉じる)。戻り値 = 書き換えた dict (g は変えない)。"""
    st = stats if stats is not None else {}
    n = len(smis) if top_n is None else min(int(top_n), len(smis))
    src, val = [], []
    for i in range(n):
        s = smis[i]
        v = g.get(s)
        r = s
        if v is None and keys is not None and keys[i] is not None:
            v = g.get(keys[i]); r = keys[i]
        src.append(r); val.append(_p82_clean(v))
    groups = {}
    for i in range(n):
        if val[i] is not None:
            groups.setdefault(forms[i], []).append(i)
    out = dict(g)
    want, members = [], []
    for f, idx in groups.items():
        if len(idx) < 2:
            continue
        if gate == 'group':
            ms = [in_msg(smis[i]) for i in idx]
            if any(x is None for x in ms):
                st['groups_gate_nokey'] = st.get('groups_gate_nokey', 0) + 1
                continue
            if any(ms):
                st['groups_gate_msg'] = st.get('groups_gate_msg', 0) + 1
                continue
        st['groups_open'] = st.get('groups_open', 0) + 1
        members.append(idx)
        for x in range(len(idx)):
            for y in range(x + 1, len(idx)):
                a, b = idx[x], idx[y]
                if src[a] == src[b]:
                    continue
                st['pairs_group'] = st.get('pairs_group', 0) + 1
                if gate == 'pair':
                    ma, mb = in_msg(smis[a]), in_msg(smis[b])
                    if ma is None or mb is None:
                        st['pairs_gate_nokey'] = st.get('pairs_gate_nokey', 0) + 1
                        continue
                    if ma or mb:
                        st['pairs_gate_msg'] = st.get('pairs_gate_msg', 0) + 1
                        continue
                want.append((a, b))
    if not want:
        return out
    L = pair_L(mid, [(src[a], src[b]) for a, b in want])
    dev = {}
    used = 0
    for a, b in want:
        l = L.get((src[a], src[b]))
        if l is None or not _m82.isfinite(l):
            st['pairs_no_logit'] = st.get('pairs_no_logit', 0) + 1
            continue
        d = float(l) - k_b0 * (val[a] - val[b])
        dev[a] = dev.get(a, 0.0) + d
        dev[b] = dev.get(b, 0.0) - d
        used += 1
    st['pairs_used'] = st.get('pairs_used', 0) + used
    if used:
        st['mols_used'] = st.get('mols_used', 0) + 1
    for idx in members:
        nn = len(idx)
        for i in idx:
            if i in dev:
                out[smis[i]] = val[i] + dev[i] / (k_b0 * nn)
    return out
'''

CELL19_OLD = "[(ice if CELL19_ICE else {}), _g]"
CELL19_NEW = "[(ice if CELL19_ICE else {}), _P82_ADJ(str(mid), fsm, fk, [_form2(x) for x in fsm], _g)]"
