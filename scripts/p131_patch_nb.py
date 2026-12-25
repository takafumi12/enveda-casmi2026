"""PROP-131 段 1: δ 系の NB (PROP-128 の p128d・p128g) に M1 (key の memo)・M2 (集合の key の先回し)・M4 (nb37 の抜き取り)・H (健全性) を差す。

import できる形 (PROP-129・130 の make_nb が δ 系の NB の作りの最後の段で呼ぶ、§4):
    from p131_patch_nb import patch_nb
    nb2, info, old, new = patch_nb(nb)   # nb = json.load した NB。セルの数・順は変えない
    # 許す code の数は既定で (45, 48)。PROP-130 などで増えたら n_code_ok=(N,) を渡す。H を差すセルは h_head (見出し) で替えられる
差すセルは見出しで探す (infra-patchnb、11-06): 各セルは 1 行目が HEAD の見出しで始まる code セルを 1 つだけ探す (0 個・2 個以上は assert で落とす)。
  並びの順 (ORDER) と、P131_AT の範囲 = 「v1 engine」のセルの次 (`# all molecules`) から最後の code まで、も確かめる。
  H の必須の名前 (_NEED131・nb37 の当たり) と M1・M35 の注釈の nbNN も、見出しから引いた全セルの序数で埋める (テンプレートの __NB_X__)。
  identity control: p128g・p128d の NB の出力は直す前と同じバイト (sha 6c7e9d30・2f1f86be)。PROP-129 の NB (code 48) では
  e1 = nb23・M35 = nb36・M37 = nb38・足し = nb50 になる。確かめは scripts/patchnb_check.py → experiments/evidence/infra-patchnb/check.json
差すもの (下の code の序数・nbNN は p128 の 45 code の NB の値。nbNN は全セルの序数 = PROP doc の呼び名):
  code 9  (nb15 engine 1 の準備 V1FE) の末尾 : src/c131/keys.py をそのまま埋め込み (sha 固定) → chem.score_key を memo に差し替え、
                                              canonicalize の memo (nb35 から抜いた source を exec)、P131_AT (セルの名前)
  code 10〜44 の 2 行目                     : globals().get('P131_AT', 無し)('nbNN') (memo の呼び出しをセルごとに数える。1 行目の見出しは変えない)
  code 15 (nb22 e1 の注入) の P128_SEQ の直後 : 先回し (std は主、score_key(std) と canonicalize(s) は 4 worker の子)。memo に詰める
  code 25 (nb35 fuse2) の canonicalize の定義 : 同じ source の文字列 (P131_CANON_SRC) を exec し、sha を assert して memo に差し替え
  code 27 (nb37 PROP-059 の健全性)           : assert 3 つは全分子のまま、旧と新の fuse2 の比較と票の数は crc32 の小さい順に 30 分子
  code 43 (nb55 δ の健全性) の末尾           : H (抜き取り 200 本の再計算・呼び出し数・sha) → p131_health.json、落ちたら submission.csv を消す
R8: 差したセル以外の source が変わらないこと、差したセルは上の変換そのままであることを assert する。
usage (main): scripts/run_limited.sh --cores 1 .venv/bin/python scripts/p131_patch_nb.py
  → data/processed/kaggle_push/casmi26-p131{d,g}-src/ (NB と kernel-metadata、push はしない)、experiments/evidence/p131-smoke/make_nb.json・nb_diff.txt
"""
import difflib, hashlib, json, sys
from pathlib import Path

WT = Path(__file__).resolve().parent.parent
KEYS_PY = WT / 'src/c131/keys.py'
TAG = '[PROP-131]'
CANON_BEGIN = 'from rdkit import Chem, RDLogger\n'
CANON_END = '\ndef heavy_atom_composition('
# 差す・見る code セルは 1 行目の見出しで探す (序数は NB ごとに引く。p128 の 45 code では 9・10・15・25・27・37・38・43・44)
HEAD = dict(m1='# v1 engine exactly as in v3.6',                        # M1 を末尾に (engine 1 の準備 V1FE)
            at='# all molecules -> base lists',                         # ここから最後の code まで 2 行目に P131_AT
            e1='# [PROP-128] δ の e1 の注入',                            # M2 (P128_SEQ の行の直後)
            m35='# [PROP-042 置換: cell 19',                             # canonicalize の定義を exec と memo に
            m37='# [PROP-059 追加] metric-identity fusion の健全性',      # M4 (置き換え)
            add='# [PROP-125] 集合の全候補へ GL・ICE・frag',              # H の必須の名前 (canonicalize)
            c125='# [PROP-125] C の表と 2 腕の list',                    # 在ることだけ確かめる
            h='# [PROP-128] δ と守りの健全性',                           # H を末尾に (既定。h_head で替えられる)
            last='# [PROP-026 追加] 段の健全性')                          # 最後の code セル
ORDER = ('m1', 'at', 'e1', 'm35', 'm37', 'add', 'c125', 'h', 'last')
N_CODE_OK = (45, 48)   # p128 の δ+守り (45)・PROP-129 の束+守り (48)。PROP-130 などで増えたら呼ぶ側が n_code_ok で渡す
SEQ_LINE = "P128_SEQ = _CF125.load_set(P121_A, lambda _s: None)[['molecule_id', 'key', 'smiles']].reset_index(drop=True)\n"

M1 = '''
# [PROP-131] M1: key の memo — chem.score_key と canonicalize_smiles_to_ik14 を関数ごとの辞書で包む (str の入力だけ・None は入れない)。
# 包むのは同じ関数に同じ文字列を渡すだけ (答えは変わらない、I0 = p131-i0)。部品は src/c131/keys.py をそのまま埋め込み、sha を固定
import hashlib as _hl131, types as _ty131
P131_KEYS_SRC = __KEYS_SRC__
P131_KEYS_SHA = '__KEYS_SHA__'
P131_CANON_SRC = __CANON_SRC__
P131_CANON_SHA = '__CANON_SHA__'
assert _hl131.sha256(P131_KEYS_SRC.encode('utf-8')).hexdigest() == P131_KEYS_SHA, '[p131] 埋め込んだ c131.keys の sha が違う'
_K131 = _ty131.ModuleType('c131_keys')
exec(compile(P131_KEYS_SRC, 'c131_keys.py', 'exec'), _K131.__dict__)
assert _K131.sha256_text(P131_CANON_SRC) == P131_CANON_SHA, '[p131] canonicalize の source の sha が違う'
assert not hasattr(chem.score_key, 'stats'), '[p131] chem.score_key が既に包まれている'
P131_SK = _K131.memo(chem.score_key, 'score_key')
chem.score_key = P131_SK
P131_MK = _K131.memo(_K131.canon_from_src(P131_CANON_SRC), 'canonicalize_smiles_to_ik14')
def P131_AT(c):   # 今のセルの名前 (memo の呼び出し・当たり・外れをセルごとに数える)
    P131_SK.cell = c; P131_MK.cell = c
P131_AT('__NB_M1__')
P131 = dict(keys_sha=P131_KEYS_SHA[:16], canon_sha=P131_CANON_SHA)
'''

M2 = '''# [PROP-131] M2: 先回し — 集合の SMILES の重複なしの列で std (Injector.rec と同じ 2 段) を主で、score_key(std) と canonicalize(s) を
# 4 worker の新しい python の子で計算して memo に詰める (締切・子の異常終了では終わった chunk だけ使い、残りは主で同じ関数を順に)
import shutil as _sh131, rdkit as _rd131
from rdkit import Chem as _Ch131
T131p = time.time()
_s131 = list(dict.fromkeys(x for x in P128_SEQ.smiles.tolist() if isinstance(x, str) and x))
_std131, _kc131 = {}, []
for _x131 in _s131:
    _y131 = chem.standardize_smiles(_x131)
    if _y131 is None:
        _y131 = chem.standardize_smiles(_x131, keep_charged=True)
        if _y131 is not None:
            _kc131.append(_x131)
    _std131[_x131] = _y131
P131_TASKS = [('k', _y) for _y in dict.fromkeys(v for v in _std131.values() if v is not None)] + [('m', _x) for _x in _s131]
def _nh131(s):
    m = _Ch131.MolFromSmiles(s, sanitize=False) if isinstance(s, str) else None
    return m.GetNumHeavyAtoms() if m is not None else len(s or '')
_nhv131 = [_nh131(_s) for _, _s in P131_TASKS]
P131['secs_std'] = round(time.time() - T131p, 1)
_wd131 = os.path.abspath('p131_pool')
_vals131, P131_HP = _K131.prefetch(P131_TASKS, _nhv131, P131_SK.f, P131_MK.f, _wd131, os.path.dirname(os.path.dirname(os.path.abspath(chem.__file__))),
                                   P131_CANON_SRC, chem.__file__, _rd131.__version__)
P131_SECS_TASK = list(getattr(_K131.prefetch, 'last_secs', None) or [None] * len(P131_TASKS))
for (_k131, _x131), _v131 in zip(P131_TASKS, _vals131):
    if _v131 is not None:
        (P131_SK.d if _k131 == 'k' else P131_MK.d)[_x131] = _v131
_sh131.rmtree(_wd131, ignore_errors=True)
P131.update(prefetch=P131_HP, n_set=len(_s131), n_k=sum(1 for _t in P131_TASKS if _t[0] == 'k'), n_m=len(_s131), keep_charged=len(_kc131),
            filled=dict(score_key=len(P131_SK.d), canon=len(P131_MK.d)), secs_prefetch=round(time.time() - T131p, 1))
json.dump(P131, open('p131_health.json', 'w'), indent=1, default=str)
print('[p131] PREFETCH', json.dumps({k: P131[k] for k in ('prefetch', 'n_set', 'n_k', 'keep_charged', 'filled', 'secs_std', 'secs_prefetch')}, default=str), flush=True)
'''

M35 = '''exec(P131_CANON_SRC, globals())   # [PROP-131] B2: 先回しの子と同じ source の文字列 (__NB_M35__ の元の定義と同じ、p131_patch_nb で照合済み)
assert _K131.sha256_text(P131_CANON_SRC) == P131_CANON_SHA == P131_HP['canon_sha'], '[p131] 先回しと __NB_M35__ の canonicalize の source の sha が違う'
canonicalize_smiles_to_ik14 = P131_MK   # [PROP-131] M1: metric_identity (lru) は大域の名前を呼ぶ時に引く
'''

M37 = '''# [PROP-059 追加] metric-identity fusion の健全性 — 記録してから assert。採点の経路は変えない
# [PROP-131] M4: assert 3 つ (融合後の list が空・metric_identity が None の候補が 5% 超・hidden で fuse2 を通る分子が半数未満) は全分子のまま。
# 旧と新の fuse2 の比較と票の数 (記録だけ) は molecule_id の crc32 の小さい順に 30 分子 (sampled: 30)
import zlib as _zl131
_OLD_SRC = __OLD_SRC__
_p59ns = {'chem': chem, 'KRR': KRR, 'ALPHA': ALPHA}
exec(_OLD_SRC, _p59ns)
_fuse2_old = _p59ns['_p59_fuse2_old']
_n_call = _n_diff_fused = _n_diff_fused25 = _n_empty = _n_votes_old = _n_votes_new = _n_none = _n_cand = 0
_smp59 = []
for _mid, _s in zip(v4.molecule_id, v4.smiles):
    _e = ENG.get(str(_mid))
    if not (_e and _e.get('smiles')):
        continue
    _vs = [x for x in _s.split(';') if x and x != 'CCO']
    _n_call += 1
    _b = fuse2(_vs, _e['smiles'], _e['keys'])[0]
    _n_empty += int(not _b)
    _n_cand += len(_vs) + len(_e['smiles'])
    _n_none += sum(metric_identity(x) is None for x in list(_vs) + list(_e['smiles']))
    _smp59.append((_zl131.crc32(str(_mid).encode('utf-8')), str(_mid), _vs, _e, _b))
_smp59 = sorted(_smp59, key=lambda t: (t[0], t[1]))[:30]
for _, _mid, _vs, _e, _b in _smp59:
    _a = _fuse2_old(_vs, _e['smiles'], _e['keys'])[0]
    _n_diff_fused += int(_a != _b); _n_diff_fused25 += int(_a[:25] != _b[:25])
    _n_votes_old += len({chem.score_key(x) or x for x in _vs}) + len({k for k in _e['keys'] if k})
    _n_votes_new += len({metric_identity(x) for x in _vs} - {None}) + len({metric_identity(x) for x in _e['smiles']} - {None})
P59_H = dict(n_fuse_mol=_n_call, n_mol_fused_list_changed=_n_diff_fused, n_mol_fused_top25_changed=_n_diff_fused25,
             n_mol_fused_empty=_n_empty, n_cand=_n_cand, n_cand_key_none=_n_none,
             n_unique_votes_old=_n_votes_old, n_unique_votes_new=_n_votes_new,
             metric_identity_cache=str(metric_identity.cache_info()), sampled=len(_smp59))
json.dump(P59_H, open('p059_health.json', 'w'), indent=1)
print('[p059] HEALTH', json.dumps(P59_H), flush=True)
_p59_bad = []
if _n_call and _n_empty: _p59_bad.append(f'融合後の list が空の分子が {_n_empty}')
if _n_cand and _n_none > 0.05 * _n_cand: _p59_bad.append(f'metric_identity が None の候補が 5% 超 ({_n_none}/{_n_cand})')
if _sig != '654e030e4173780e945252b4a5adf70b' and _n_call < 0.5 * te.molecule_id.nunique(): _p59_bad.append('hidden で fuse2 を通る分子が半数未満')
print('[p059] HEALTH_FAIL' if _p59_bad else '[p059] HEALTH_OK', _p59_bad)
assert not _p59_bad, _p59_bad
'''

H = '''
# [PROP-131] H: memo と先回しの健全性 — 記録してから assert (落ちるときは submission.csv を消す)。採点の経路は変えない
# ① 抜き取り 200 本 (子の秒の上位・keep_charged に戻した分を必ず含む) を包む前の関数で計算し直して memo の値と全一致
# ② 関数ごとに使うセルで呼び出し数 > 0、__NB_M37__ の score_key で当たり > 0 (R9)  ③ 先回しの source の sha = __NB_M35__ で exec した source の sha (B2)
import random as _rn131
T131h = time.time()
_bad131 = []
_ix131 = list(range(len(P131_TASKS)))
_pick131 = []
for _kd in ('k', 'm'):
    _pick131 += sorted((i for i in _ix131 if P131_TASKS[i][0] == _kd), key=lambda i: -(P131_SECS_TASK[i] or -1.0))[:50]
_pick131 = [P131_TASKS[i] for i in _pick131] + [('k', _std131[x]) for x in _kc131[:30] if _std131[x] is not None]
_rr131 = _rn131.Random(131)
_pool131 = [('k', x) for x in P131_SK.d] + [('m', x) for x in P131_MK.d]
_seen131 = set(_pick131)
for _t in _rr131.sample(_pool131, min(len(_pool131), 400)):
    if len(_seen131) >= 200:
        break
    _seen131.add(_t)
_mis131 = []
for _kd, _x in sorted(_seen131):
    _ref = P131_SK.f(_x) if _kd == 'k' else P131_MK.f(_x)
    _got = (P131_SK.d if _kd == 'k' else P131_MK.d).get(_x)
    if _got != _ref:
        _mis131.append((_kd, _x[:80], _got, _ref))
_NEED131 = {'score_key': ('__NB_E1__', '__NB_M35__', '__NB_M37__'), 'canonicalize_smiles_to_ik14': ('__NB_M35__', '__NB_ADD__')}
_ST131 = {g.name: {c: dict(calls=v[0], hit=v[1], miss=v[2]) for c, v in g.stats.items()} for g in (P131_SK, P131_MK)}
for _fn, _cs in _NEED131.items():
    for _c in _cs:
        if _ST131[_fn].get(_c, {}).get('calls', 0) <= 0:
            _bad131.append(f'{_fn} の呼び出しが {_c} で 0 (memo が届いていない)')
if _ST131['score_key'].get('__NB_M37__', {}).get('hit', 0) <= 0:
    _bad131.append('__NB_M37__ で score_key の当たりが 0')
if _mis131:
    _bad131.append(f'抜き取り {len(_seen131)} 本で memo の値と包む前の関数が違う {len(_mis131)} 本 {_mis131[:3]}')
if not (P131_HP['canon_sha'] == P131_CANON_SHA == _K131.sha256_text(P131_CANON_SRC)):
    _bad131.append('先回しと __NB_M35__ の canonicalize の source の sha が違う')
if chem.score_key is not P131_SK or canonicalize_smiles_to_ik14 is not P131_MK:
    _bad131.append('memo の差し替えが途中で外れた')
P131.update(stats=_ST131, dict_n=dict(score_key=len(P131_SK.d), canon=len(P131_MK.d)), recheck=dict(n=len(_seen131), mis=len(_mis131), ex=_mis131[:3]),
            mode=P131_HP['mode'], secs_h=round(time.time() - T131h, 1), bad=_bad131)
json.dump(P131, open('p131_health.json', 'w'), indent=1, default=str)
print('[p131] HEALTH_FAIL' if _bad131 else '[p131] HEALTH_OK', _bad131, json.dumps(dict(mode=P131_HP['mode'], recheck=P131['recheck'], dict_n=P131['dict_n']), default=str), flush=True)
if _bad131 and os.path.exists('submission.csv'):
    os.remove('submission.csv')
assert not _bad131, _bad131
'''


def _S(c):
    return ''.join(c['source']) if isinstance(c['source'], list) else c['source']


def _sha(s):
    return hashlib.sha256(s.encode('utf-8')).hexdigest()


def canon_src(cell_src):
    assert cell_src.count(CANON_BEGIN) == 1 and cell_src.count(CANON_END) == 1, '[p131] nb35 の canonicalize の目印が 1 つでない'
    i, j = cell_src.index(CANON_BEGIN), cell_src.index(CANON_END)
    return cell_src[i:j] + '\n', i, j


def label(src, name):
    first, rest = src.split('\n', 1)
    assert first.startswith('#'), ('[p131] 1 行目が注釈でない (P131_AT を 2 行目に置けない)', first[:60])
    # globals().get: PROP-070 の健全性 (code 22) が cell 17 の文字列を合成の名前空間で exec する → そこでは数えずに素通り (p131-smoke 1 回目の NameError)
    return first + '\n' + f"globals().get('P131_AT', lambda _c: None)('{name}')   # [PROP-131] memo の呼び出しをセルごとに数える\n" + rest


def find_code(old, head):
    """code の source の列 old から 1 行目が head で始まるセルを 1 つだけ探して序数を返す (0 個・2 個以上は落とす)"""
    ks = [k for k, s in enumerate(old) if s.startswith(head)]
    assert len(ks) == 1, ('[p131] 見出しのセルが 1 つでない', head, ks)
    return ks[0]


def locate(old, h_head=None):
    """見出しから序数を引く。戻り値 {名前: code の序数}。並びの順・P131_AT の範囲 (v1 engine の次から最後まで) も確かめる"""
    heads = dict(HEAD, h=h_head or HEAD['h'])
    at = {k: find_code(old, heads[k]) for k in ORDER}
    seq = [at[k] for k in ORDER if not (k == 'h' and h_head)]   # h_head を替えたときは h の位置は順に入れない (健全性のセルのどれか)
    assert seq == sorted(seq), ('[p131] 見出しのセルの順が想定と違う', at)
    assert at['at'] == at['m1'] + 1 and at['last'] == len(old) - 1, ('[p131] P131_AT の範囲が v1 engine の次〜最後でない', at, len(old))
    return at


def fill(tmpl, names):
    """テンプレートの __NB_X__ を全セルの序数の名前 (nbNN) に"""
    for k, v in names.items():
        tmpl = tmpl.replace(f'__NB_{k.upper()}__', v)
    assert '__NB_' not in tmpl, '[p131] 埋めていない名前が残った'
    return tmpl


def patch_nb(nb, keys_src=None, n_code_ok=N_CODE_OK, h_head=None):
    """nb (dict) を写して M1・M2・M4・H を差す。戻り値 (新しい nb, info, 旧の code の source の列, 新の列)。元の nb は変えない。
    差すセルは見出しで探す (find_code)。n_code_ok = 許す code セルの数、h_head = H を差すセルの見出し (既定は PROP-128 の健全性)"""
    keys_src = KEYS_PY.read_text() if keys_src is None else keys_src
    nb = json.loads(json.dumps(nb))
    cells = nb['cells']
    code_at = [i for i, c in enumerate(cells) if c['cell_type'] == 'code']
    n_code = len(code_at)
    assert n_code in n_code_ok, ('[p131] code セルの数が許す集合の外', n_code, n_code_ok)
    old = [_S(cells[i]) for i in code_at]
    at = locate(old, h_head)
    nm = {k: f'nb{code_at[at[k]]}' for k in ('m1', 'e1', 'm35', 'm37', 'add')}   # H の必須の呼び出しの名前 (p128 では nb15・22・35・37・49)
    csrc, ci, cj = canon_src(old[at['m35']])
    new = list(old)
    m1 = (fill(M1, nm).replace('__KEYS_SRC__', repr(keys_src)).replace('__KEYS_SHA__', _sha(keys_src))
          .replace('__CANON_SRC__', repr(csrc)).replace('__CANON_SHA__', _sha(csrc)))
    new[at['m1']] = old[at['m1']].rstrip('\n') + '\n' + m1
    assert old[at['e1']].count(SEQ_LINE) == 1, '[p131] e1 のセルに P128_SEQ の行が 1 つでない'
    new[at['e1']] = old[at['e1']].replace(SEQ_LINE, SEQ_LINE + M2)
    new[at['m35']] = old[at['m35']][:ci] + fill(M35, nm) + old[at['m35']][cj:]
    o37 = old[at['m37']]
    a = o37.index("_OLD_SRC = '"); b = o37.index('\n', a)
    old_src_lit = o37[a + len('_OLD_SRC = '):b]
    assert eval(old_src_lit).startswith('def _p59_fuse2_old(')   # noqa: S307 (NB の文字列定数)
    new[at['m37']] = M37.replace('__OLD_SRC__', old_src_lit)
    new[at['h']] = new[at['h']].rstrip('\n') + '\n' + fill(H, nm)
    for k in range(at['at'], n_code):
        new[k] = label(new[k], f'nb{code_at[k]}')
    for k, s in enumerate(new):
        compile(s, f'p131cell{k}', 'exec')
    changed = [k for k in range(n_code) if new[k] != old[k]]
    modified = sorted(at[k] for k in ('m1', 'e1', 'm35', 'm37', 'h'))
    # R8: 差したセル以外は 2 行目の P131_AT だけ、差したセルは上の変換そのまま
    for k in changed:
        if k in modified:
            continue
        assert new[k] == label(old[k], f'nb{code_at[k]}'), ('[p131] 想定外のセルの差', k)
    assert set(range(at['at'], n_code)) | {at['m1']} == set(changed), changed
    for k, i in enumerate(code_at):
        cells[i]['source'] = new[k].splitlines(keepends=True)
        cells[i]['outputs'] = []
        cells[i]['execution_count'] = None
    info = dict(keys_sha=_sha(keys_src), canon_sha=_sha(csrc), changed_code=changed, modified=modified, n_code=n_code,
                at=at, names=nm,
                note=f"code {at['at']}〜{n_code - 1} は 2 行目に P131_AT だけ。{at['m1']} = M1、{at['e1']} = M2、"
                     f"{at['m35']} = canonicalize の exec と memo、{at['m37']} = M4、{at['h']} = H")
    return nb, info, old, new


def main():
    WTD = (WT / 'data').resolve()
    KP = WTD / 'processed/kaggle_push'
    EV = WT / 'experiments/evidence/p131-smoke'
    EV.mkdir(parents=True, exist_ok=True)
    mk128 = json.load(open(WT / 'experiments/evidence/p128-smoke/make_nb.json'))
    res = dict(keys_py=str(KEYS_PY.relative_to(WT)), kernels={})
    outs = {}
    for kn in ('d', 'g'):
        src = Path(mk128['kernels'][kn]['out'])
        raw = src.read_bytes()
        assert hashlib.sha256(raw).hexdigest() == mk128['kernels'][kn]['out_sha'], ('p128 の NB が make_nb の出力と違う', kn)
        nb2, info, old, new = patch_nb(json.loads(raw))
        kid = f'casmi26-p131{kn}-src'; nbname = f'casmi26-p131{kn}.ipynb'
        outd = KP / kid; outd.mkdir(parents=True, exist_ok=True)
        out = json.dumps(nb2, indent=1, ensure_ascii=False) + '\n'
        (outd / nbname).write_text(out)
        km0 = json.load(open(src.parent / 'kernel-metadata.json'))
        km = dict(km0, id=f'kanekotakafumi/{kid}', title=kid, code_file=nbname)
        json.dump(km, open(outd / 'kernel-metadata.json', 'w'), indent=1)
        if kn == 'd':
            diff = '\n'.join(difflib.unified_diff('\n'.join(f'### code {k}\n' + s for k, s in enumerate(old)).split('\n'),
                                                  '\n'.join(f'### code {k}\n' + s for k, s in enumerate(new)).split('\n'),
                                                  'p128d', 'p131d', lineterm='', n=1))
            (EV / 'nb_diff.txt').write_text(diff + '\n')
        outs[kn] = out
        res['kernels'][kn] = dict(kernel_id=km['id'], base=str(src), base_sha=mk128['kernels'][kn]['out_sha'], out=str(outd / nbname),
                                  out_sha=_sha(out), dataset_sources=km['dataset_sources'], **info)
    a, b = outs['d'].split('\n'), outs['g'].split('\n')
    dd = [(x, y) for x, y in zip(a, b) if x != y]
    assert len(a) == len(b) and len(dd) == 1 and "P128_KERNEL = 'd'" in dd[0][0], dd
    res['kernels_differ_lines'] = 1
    json.dump(res, open(EV / 'make_nb.json', 'w'), indent=1, ensure_ascii=False)
    print('[p131 patch_nb]', json.dumps({k: (v['out_sha'][:12], v['changed_code'][:3]) for k, v in res['kernels'].items()}))


if __name__ == '__main__':
    sys.exit(main())
