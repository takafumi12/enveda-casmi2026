"""PROP-068 の部品 = rank2 の文字列 (唯一の場所)。gate 0 の再生と、承認後の提出 NB の両方がここから読む。

移植元: 公開 antriksharya/casmi26-e006-e2rank2 v1 の code 30 (`MODE = 'rank2'`、保存版
`data/external/pub_weekly/antriksharya__casmi26-e006-e2rank2/v1.ipynb`)。中身は「engine 2 の 1 位 (x1) が提出の 1 位 (r1) と
chem.score_key で違う分子だけ、r1 を残して x1 を 2 位に差し込み、key で重複を除いて 25 本に詰める」。
移植元からの変更 (採点に関わるもの):
  - probe・r1probe・swap の分岐を外し rank2 だけにする (P68_MODE は gate 0 の参照 arm 'swap' のためだけに残す。NB では 'rank2' を assert)
  - 提出の list が空の分子は x1 を 1 位に置く (移植元は 'CCO;x1')。本線では engine 2 の list がある分子の融合 list は空にならない (gate 0 で 0 件を数える)
  - 置き場所は XF (PROP-062) とその健全性セルの後・stereo 除去セルの前 (移植元は E006 の最後のセル、stereo 除去は無い)
  - sample_submission との照合・probe_applied.txt の書き出しは本線の健全性セルが持つので外す
"""

R2_G0 = '''# [PROP-068 追加 (採点経路)] rank2: engine 2 の 1 位 (x1) が提出の 1 位と key で違う分子だけ、1 位を残して x1 を 2 位に差し込む
# (公開 antriksharya/casmi26-e006-e2rank2 v1 の code 30 の MODE='rank2'。key は chem.score_key、重複は key で除いて 25 本に詰める)
P68_MODE = 'rank2'
from functools import lru_cache as _lru68
@_lru68(maxsize=None)
def _p68_key(s):
    if not isinstance(s, str) or not s or s == 'CCO':
        return None
    try:
        return (chem.score_key(s) or None) if _Ch2.MolFromSmiles(s) is not None else None
    except Exception:
        return None
P68 = dict(mode=P68_MODE, rows=0, x1_missing=0, x1_invalid=0, same_as_r1=0, guess=0, empty_list=0, x1_was_in_list=0, x1_new=0, n_changed=0)
P68_LISTS = {}
_s68 = pd.read_csv('submission.csv')
_o68 = []
for _m, _s in zip(_s68.molecule_id, _s68.smiles.fillna('')):
    P68['rows'] += 1
    _toks = [t for t in str(_s).split(';') if t and t != 'CCO']
    _e = ENG.get(str(_m)) if isinstance(ENG, dict) else None
    _l = [x for x in (_e.get('smiles') or []) if x and x != 'CCO'] if _e else []
    _out = None                     # 発火しない分子は元の文字列のまま
    if not _l:
        P68['x1_missing'] += 1
    else:
        _kx = _p68_key(_l[0])
        if _kx is None:
            P68['x1_invalid'] += 1
        elif _toks and _kx == _p68_key(_toks[0]):
            P68['same_as_r1'] += 1
        else:
            P68['guess'] += 1
            P68['empty_list'] += int(not _toks)
            _in = any(_p68_key(t) == _kx for t in _toks)
            P68['x1_was_in_list'] += int(_in); P68['x1_new'] += int(not _in)
            _new = (_toks[:1] + [_l[0]] + _toks[1:]) if P68_MODE == 'rank2' else ([_l[0]] + _toks)
            _seen, _out = set(), []
            for t in _new:
                k = _p68_key(t) or t
                if k not in _seen:
                    _seen.add(k); _out.append(t)
            _out = _out[:25]
    if _out is None:
        _o68.append((_m, _s if _s else 'CCO')); continue
    if _out != _toks:
        P68['n_changed'] += 1
        P68_LISTS[str(_m)] = (_toks[:3], _out[:3])
    _o68.append((_m, ';'.join(_out)))
_fs68 = pd.DataFrame(_o68, columns=['molecule_id', 'smiles'])
assert len(_fs68) == len(_s68) and (_fs68.molecule_id.values == _s68.molecule_id.values).all()
assert _fs68.smiles.map(lambda s: len(s.split(';'))).max() <= 25
_fs68.to_csv('submission.csv', index=False)
print('[p068] RANK2', json.dumps(P68), flush=True)
'''


def r2_cell(mode='rank2'):
    """gate 0 の再生用 (R2_G0、ledger p068-gate0 はこの文字列で回した)。mode='swap' = x1 を 1 位に (移植元の swap と同じ、参照 arm)"""
    assert mode in ('rank2', 'swap')
    assert R2_G0.count("P68_MODE = 'rank2'") == 1
    return R2_G0.replace("P68_MODE = 'rank2'", f"P68_MODE = '{mode}'")


# ---- 提出 NB に足す 2 セル (設計レビュー B2: 黙った採点の経路を塞ぐ file の受け渡し + 合成の陽性対照) ----
# 差し込みの規則は R2_G0 の rank2 と同じ (gate 0 の再生の rank2:pre と全分子で文字列一致を scripts/p068_smoke.py で assert)。
TAG = '# [PROP-068 追加'
R2 = '''# [PROP-068 追加 (採点経路)] rank2: engine 2 の 1 位 (x1) が提出の 1 位と key で違う分子だけ、1 位を残して x1 を 2 位に差し込む
# (公開 antriksharya/casmi26-e006-e2rank2 v1 の code 30 の MODE='rank2' を逐語の規則で。key は chem.score_key、重複は key で除いて 25 本に詰める)
# 黙った採点を塞ぐ: submission.csv を submission_pre68.csv に移して読み、出力は submission_p68.csv に書く。
# 次の健全性セルが全部通ったときだけ submission.csv を書く (途中で落ちると submission.csv が無い = 前の file が黙って採点されない)
import shutil as _sh68
from functools import lru_cache as _lru68
@_lru68(maxsize=None)
def _p68_key(s):
    if not isinstance(s, str) or not s or s == 'CCO':
        return None
    try:
        return (chem.score_key(s) or None) if _Ch2.MolFromSmiles(s) is not None else None
    except Exception:
        return None
def p68_rank2(toks, x1):
    """toks: 提出の list (CCO 除く)、x1: engine 2 の 1 位。(新しい list か None, 状態) を返す。None = 動かさない"""
    kx = _p68_key(x1)
    if kx is None:
        return None, 'x1_invalid'
    if toks and kx == _p68_key(toks[0]):
        return None, 'same_as_r1'
    seen, out = set(), []
    for t in toks[:1] + [x1] + toks[1:]:
        k = _p68_key(t) or t
        if k not in seen:
            seen.add(k); out.append(t)
    return out[:25], 'guess'
_t68 = time.time()
assert os.path.exists('submission.csv'), 'rank2 の入力 submission.csv が無い'
_sh68.move('submission.csv', 'submission_pre68.csv')
P68 = dict(rows=0, eng_list=0, x1_missing=0, x1_invalid=0, same_as_r1=0, guess=0, empty_list=0, x1_was_in_list=0, x1_new=0, n_changed=0)
P68_LISTS, P68_X1 = {}, {}
_s68 = pd.read_csv('submission_pre68.csv')
_o68 = []
for _m, _s in zip(_s68.molecule_id, _s68.smiles.fillna('')):
    P68['rows'] += 1
    _toks = [t for t in str(_s).split(';') if t and t != 'CCO']
    _e = ENG.get(str(_m)) if isinstance(ENG, dict) else None
    _l = [x for x in (_e.get('smiles') or []) if x and x != 'CCO'] if _e else []
    _out = None
    if not _l:
        P68['x1_missing'] += 1
    else:
        P68['eng_list'] += 1
        _out, _st = p68_rank2(_toks, _l[0])
        P68[_st] += 1
        if _st == 'guess':
            P68['empty_list'] += int(not _toks)
            _in = any(_p68_key(t) == _p68_key(_l[0]) for t in _toks)
            P68['x1_was_in_list'] += int(_in); P68['x1_new'] += int(not _in)
    if _out is None:
        _o68.append((_m, _s if _s else 'CCO')); continue
    if _out != _toks:
        P68['n_changed'] += 1
        P68_LISTS[str(_m)] = (_toks[:3], _out[:3]); P68_X1[str(_m)] = _l[0]
    _o68.append((_m, ';'.join(_out)))
pd.DataFrame(_o68, columns=['molecule_id', 'smiles']).to_csv('submission_p68.csv', index=False)
P68['seconds'] = round(time.time() - _t68, 1)
print('[p068] RANK2', json.dumps(P68), flush=True)
'''

HEALTH = '''# [PROP-068 追加] rank2 の健全性 — 記録してから assert し、全部通ったときだけ submission.csv を書く (採点の経路は rank2 の出力をそのまま渡すだけ)
_bad68 = []
# ① 合成の陽性対照 (データに依らず差し込みの配線を証明): r1 = phenol、x1 = aspirin、他 = triethylamine
_r1, _x1, _r3 = 'Oc1ccccc1', 'CC(=O)Oc1ccccc1C(=O)O', 'CCN(CC)CC'
_pc = [p68_rank2([_r1, _r3], _x1) == ([_r1, _x1, _r3], 'guess'),          # 新しい x1 → 2 位
       p68_rank2([_r1, _r3, _x1], _x1) == ([_r1, _x1, _r3], 'guess'),     # 下にいた x1 → 2 位 (重複は消える)
       p68_rank2([_x1, _r1], _x1) == (None, 'same_as_r1'),                # 1 位と同じ → 動かさない
       p68_rank2(['CC(N)C(=O)O', _r3], 'C[C@H](N)C(=O)O') == (None, 'same_as_r1'),   # stereo だけ違う → 同じ key
       p68_rank2([], _x1) == ([_x1], 'guess')]                             # 空の list → x1 を 1 位に
if not all(_pc): _bad68.append(f'合成の陽性対照が合わない {_pc}')
# ② 出力と入力の照合: 行・順序・25 本以下、動いた分子は 1 位が同じで 2 位 = x1、動かない分子は元の文字列のまま
_a68 = pd.read_csv('submission_pre68.csv'); _b68 = pd.read_csv('submission_p68.csv')
if len(_a68) != len(_b68) or not (_a68.molecule_id.values == _b68.molecule_id.values).all(): _bad68.append('rank2 の前後で行が違う')
elif _b68.smiles.isna().any() or _b68.smiles.map(lambda s: len(str(s).split(';'))).max() > 25: _bad68.append('25 本を超える / 空の行')
else:
    _pre = dict(zip(_a68.molecule_id.astype(str), _a68.smiles.fillna('')))
    _n_ok = _n_keep_bad = 0
    for _m, _s in zip(_b68.molecule_id.astype(str), _b68.smiles):
        if _m in P68_LISTS:
            _t = [t for t in _pre[_m].split(';') if t and t != 'CCO']; _n = _s.split(';')
            _n_ok += int((not _t and _n[0] == P68_X1[_m]) or (_t and _n[0] == _t[0] and _n[1] == P68_X1[_m]))
        else:
            _n_keep_bad += int(_s != (_pre[_m] if _pre[_m] else 'CCO'))
    if _n_ok != len(P68_LISTS): _bad68.append(f'動いた分子の 1-2 位が規則と合わない ({_n_ok}/{len(P68_LISTS)})')
    if _n_keep_bad: _bad68.append(f'動かないはずの分子が {_n_keep_bad} 行変わった')
if P68['eng_list'] + P68['x1_missing'] != P68['rows'] or P68['x1_invalid'] + P68['same_as_r1'] + P68['guess'] != P68['eng_list']: _bad68.append('数の会計が合わない')
# ③ hidden だけ: engine 2 の list がある分子の 5% 以上で食い違う (手元 MB116 47%・E180 69%)。可視 test は両 engine が一致して 0 でありうる
if _sig != '654e030e4173780e945252b4a5adf70b' and P68['guess'] < 0.05 * max(P68['eng_list'], 1): _bad68.append('hidden で rank2 の発火が engine 2 の list の 5% 未満')
if _sig != '654e030e4173780e945252b4a5adf70b' and P68['eng_list'] < 0.9 * te.molecule_id.nunique(): _bad68.append('hidden で engine 2 の list が分子数の 9 割未満')
P68_H = dict(P68, positive_control=_pc, moved_examples=dict(list(P68_LISTS.items())[:3]))
json.dump(P68_H, open('p068_health.json', 'w'), indent=1)
print('[p068] HEALTH', json.dumps(P68_H), flush=True)
print('[p068] HEALTH_FAIL' if _bad68 else '[p068] HEALTH_OK', _bad68)
assert not _bad68, _bad68
_sh68.copyfile('submission_p68.csv', 'submission.csv')
'''
