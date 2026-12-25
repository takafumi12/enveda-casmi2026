"""PROP-060: fraggap の部品 (提出 NB と手元の再生で共有する文字列。numpy も rdkit も import しない)。

移植元 = 公開 ahmedberatozer/casmi26-v7c-e006-fraggap v1 の code 29 (逐語、sha256 を assert)。中身は frag_rescore.py
(Huseyin Emre Aksoy、Apache-2.0 と移植元に明記) を文字列で書き出して import し、GLACIER の点も ICEBERG の有限の点も無い分子だけ、
cell 17 の list (PREFUSION_LISTS) + engine 2 の list の候補に MetFrag-lite の点 (1-2 結合切断の断片で説明できる強度の割合) を付ける。
cell 19 では、その分子の融合 list を gl_fuse.rerank_multi で同式群の中だけ z(融合の点) + 0.5 z(frag) で並べ替える
(移植元の E006 overlay の `frag_gap` 枝と同じ式。差は窓 40 → 本線の 80 と、cell 19 の中で回すこと)。
"""
import hashlib, json, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_NB = os.path.join(ROOT, 'data/external/pub_weekly/ahmedberatozer__casmi26-v7c-e006-fraggap/v1.ipynb')
SRC_CELL_IX = 29
SRC_CELL_SHA = '61d9cde75957a0435e4c89ffc8c8e26f88c30ab825180ceb91da413f54051168'
TAG = '# [PROP-060 追加'


def frag_cell_src():
    """移植元の code 29 (FRAG_GAP を作るセル) を逐語で返す。"""
    nb = json.load(open(SRC_NB))
    code = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
    s = code[SRC_CELL_IX]
    assert hashlib.sha256(s.encode()).hexdigest() == SRC_CELL_SHA, '移植元の code 29 が保存版と違う'
    return s


# cell 19 の直前に足すセル: 移植元は cell 19 の後に PREFUSION_LISTS (= cell 17 の submission.csv) を作ってから code 29 を回す。
# 本線には PREFUSION_LISTS が無いので同じ定義 (移植元 code 23 の 1 行) を先頭に置く。以降は移植元の code 29 をそのまま
def fg_cell():
    return ('# [PROP-060 追加: fraggap — GLACIER も ICEBERG の有限の点も無い分子だけ MetFrag-lite の点を作る。公開 '
            'ahmedberatozer/casmi26-v7c-e006-fraggap v1 の code 29 を逐語で (frag_rescore.py は Huseyin Emre Aksoy、Apache-2.0)]\n'
            "PREFUSION_LISTS = {str(r.molecule_id): str(r.smiles).split(';') for r in pd.read_csv('submission.csv').itertuples(index=False)}\n"
            + frag_cell_src())


# cell 19 の分岐: frag の点がある分子 (= GL も有限の ICE も無い) は、既存の `if ice:` (ICE が全部 None なら並べ替えは恒等) の前で
# 同式群を z(融合) + 0.5 z(frag) で並べ替える。移植元の rerank_row の `frag_gap` 枝と同じ引数 (λ 0.5、top_n = list の長さ)
C19_OLD = ("            ice = ICE_SCORES.get(str(mid), {}) if isinstance(ICE_SCORES, dict) else {}\n"
           "            if ice:\n")
C19_NEW = ("            ice = ICE_SCORES.get(str(mid), {}) if isinstance(ICE_SCORES, dict) else {}\n"
           "            if FRAG_GAP.get(str(mid)) and not gl_of(mid) and not any(v is not None for v in ice.values()):   # [PROP-060 追加: fraggap]\n"
           "                try:\n"
           "                    o = gl_fuse.rerank_multi(fsm, fk, fsc, [_form2(x) for x in fsm], [FRAG_GAP[str(mid)]], [0.5], top_n=len(fsm))\n"
           "                    N_FG_REORDERED += int(o[:25] != list(range(min(25, len(o)))))\n"
           "                    fsm = [fsm[i] for i in o]\n"
           "                except Exception as ex:\n"
           "                    print('fused ICE rerank failed', mid, repr(ex))\n"
           "                    N_C19_FAIL += 1\n"
           "            elif ice:\n")
CNT_OLD = "N_C19_FAIL = 0  # [PROP-042 追加]\n"
CNT_NEW = CNT_OLD + "N_FG_REORDERED = 0  # [PROP-060 追加] fraggap で融合 list の上位 25 の順が変わった分子\n"

# 健全性セル (PROP-059 の健全性セルの後): 記録してから assert。採点の経路は変えない。
# 可視 (commit) の 12 分子は全部 [M+H]+ を持ち frag の枝を通らないので、1 分子で frag の点と並べ替えを試す (smoke、submission は触らない)
HEALTH = '''# [PROP-060 追加] fraggap の健全性 — 記録してから assert。採点の経路は変えない
import sys as _sys
_fr = _sys.modules.get('frag_rescore')
_elig = _elig_fg = 0
for _mid in v4.molecule_id.astype(str):
    _e = ENG.get(_mid) or {}
    _ice = ICE_SCORES.get(_mid, {}) if isinstance(ICE_SCORES, dict) else {}
    if not _e.get('smiles') or gl_of(_mid) or any(v is not None for v in _ice.values()):
        continue
    _elig += 1; _elig_fg += int(bool(FRAG_GAP.get(_mid)))
_smoke = None
if _fr is not None:
    _m0 = str(v4.molecule_id.iloc[0]); _e0 = ENG.get(_m0) or {}
    _c0 = [x for x in dict.fromkeys(str(v4.smiles.iloc[0]).split(';') + list(_e0.get('smiles') or [])) if x and x != 'CCO'][:40]
    _sp0 = [dict(mz=np.asarray(r.ms2_mzs, np.float64), it=np.asarray(r.ms2_normalized_intensities, np.float64), adduct=r.adduct,
                 prec=float(r.precursor_mz), mode=1 if r.ionization_mode == 'positive' else -1)
            for r in te[te.molecule_id.astype(str) == _m0].itertuples()][:16]
    _sc0 = _fr.score_molecule(_sp0, _c0, cache={})
    _d0 = {s: float(v) for s, v in zip(_c0, _sc0) if v is not None}
    _o0 = gl_fuse.rerank_multi(_c0, [chem.score_key(x) or x for x in _c0], [1.0 / (3 + i) for i in range(len(_c0))],
                               [_form2(x) for x in _c0], [_d0], [0.5], top_n=len(_c0))
    _smoke = dict(mid=_m0, n_cand=len(_c0), n_scored=len(_d0), n_pos=sum(v > 0 for v in _d0.values()),
                  n_moved=sum(i != j for i, j in enumerate(_o0)), secs=round(time.time() - T0))
P60_H = dict(frag_module=_fr is not None, have_numba=bool(getattr(_fr, 'HAVE_NUMBA', False)), n_frag_gap=len(FRAG_GAP),
             n_eligible=_elig, n_eligible_with_frag=_elig_fg, n_fg_reordered=int(N_FG_REORDERED), n_c19_fail=int(N_C19_FAIL), smoke=_smoke)
json.dump(P60_H, open('p060_health.json', 'w'), indent=1)
print('[p060] HEALTH', json.dumps(P60_H), flush=True)
_p60_bad = []
if _fr is None: _p60_bad.append('frag_rescore が import されていない (FRAG FAILED)')
if not P60_H['have_numba']: _p60_bad.append('numba が無い (純 Python は 100 倍遅い)')
if _smoke is not None and (_smoke['n_scored'] < 2 or _smoke['n_pos'] < 1): _p60_bad.append(f'smoke で frag の点が付かない {_smoke}')
if _elig_fg < _elig: _p60_bad.append(f'frag の点が無い対象分子 {_elig - _elig_fg}/{_elig}')
if _sig != '654e030e4173780e945252b4a5adf70b' and _elig >= 5 and N_FG_REORDERED < 1: _p60_bad.append('hidden で fraggap が 1 分子も並べ替えない')
print('[p060] HEALTH_FAIL' if _p60_bad else '[p060] HEALTH_OK', _p60_bad)
assert not _p60_bad, _p60_bad
'''
