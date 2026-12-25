"""PROP-074 の部品の文字列 (唯一の場所)。提出 NB の生成 (p074_make_nb.py) と offline smoke (p074_smoke.py) がここから読む。

本線 casmi26-p071-src v2 (LB 0.451、38 セル) に対して:
  - engine 2 のセル (code 4) の ENG_FILES の `max_depth=6` → `max_depth=7` の 2 か所 (casmi_engine.py の RANK.GBM・pv.py の CFG.GBM)。
    効かない seed の 2 行 (公開 v51 の RANK.SEEDS (0..5)・pv.SEEDS (0..7)) は入れない (ユーザー決定 10-17、U2 変更)
  - 健全性セル 1 つ (engine 2 の BIO 健全性の直後、[p074] HEALTH_OK)。記録してから assert、落ちたら submission.csv を消す:
      ① 差分は depth の 2 か所だけ: 書き出した 4 file が ENG_FILES と同じ、casmi_engine.py・pv.py は sha256 = この版、7 → 6 に戻すと p071 の sha256、
         pv_fp.py・eng_runner.py は p071 と同じ sha256 (eng_runner 35b5e8cc… が GBM を上書きせず SEEDS を (0, 1) に上書きすることで depth 7・seed 不変が決まる)
      ② depth の実値: casmi_engine.py の RANK.GBM・pv.py の CFG.GBM を ast で読んで max_depth 7、eng_runner に GBM の代入なし
      ③ engine 2 のログの GBM の本数: `our ranker: 4 GBMs`・`prvsiyan ranker: 8 GBMs`
      ④ 陽性対照 (commit = 可視 12 分子、配線の確認だけ): engine 2 の list (上位 25 の SMILES) が **本線 p071-src v2 の Kaggle の commit の
         list と違う分子 ≥ 6** (depth 7 が効かない・古い file なら Kaggle は決定的なので 12 分子とも同じになる)、かつ 1 位が手元の depth 7 の
         1 位と同じ分子 ≥ 10 (大きく壊れていないことの確認)。手元の engine 2 は Kaggle と 2-25 位の順が一致しない (同じ depth 6 で
         位置の一致 5-15/25、1 位と候補の集合は同じ) ので、手元の list との完全一致は対照にできない (10-17 smoke で判明)。
         hidden では engine 2 の list の分子数 ≥ 分子数の 9 割だけ
"""
import hashlib

TAG = '# [PROP-074 追加'
ENG_HEAD = '# Our engine (two-ranker + BIO + AFIX) in a subprocess'
BIO_TAG = '# [PROP-071 追加] 新 BIO'
DEPTH_OLD, DEPTH_NEW = 'max_depth=6', 'max_depth=7'
ENG_COMMENT = '# [PROP-074 置換] ENG_FILES の engine 2 の GBM の max_depth 6 → 7 (casmi_engine.py の RANK.GBM・pv.py の CFG.GBM の 2 か所、公開 dmitriigluzdov v51 の効く差分、ledger submission-p074-rule)\n'
RUNNER_SHA = '35b5e8cc4bd05dfd46d21762bbecf717eddc86ba7f23de135cdb19a2f47dc9a2'


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


def list_sig(smiles):
    """engine 2 の 1 分子の list の指紋 (上位 25 の SMILES を | で連結した sha256 の先頭 16)。健全性セルの中の関数と同じ"""
    return sha('|'.join(list(smiles)[:25]))[:16]


def health(orig: dict, new: dict, top1_d7: dict, sig_k71: dict, n_differ: int = 6, n_top1: int = 10) -> str:
    """orig/new: {file: sha256} (p071 / この版)。top1_d7: 可視 12 分子の手元 depth 7 の 1 位の SMILES。
    sig_k71: 本線 p071-src v2 の Kaggle の commit の engine 2 の list の指紋 {molecule_id: list_sig}"""
    return f'''# [PROP-074 追加] engine 2 の depth 7 の健全性 — engine 2 (と BIO の健全性) の直後。記録してから assert (採点の経路は変えない)
import ast as _a74, hashlib as _h74
_bad74 = []
P74 = dict(mode='hidden' if IS_RERUN else 'commit')
_s74 = lambda s: _h74.sha256(s.encode()).hexdigest()
_ORIG74 = {orig!r}
_NEW74 = {new!r}
_TOP1_D7 = {top1_d7!r}
_SIG_K71 = {sig_k71!r}
# ① 差分は depth の 2 か所だけ (書き出した file = ENG_FILES、depth を戻すと p071 と同じ)
_ef74 = globals().get('ENG_FILES') or {{}}
P74['files'] = {{}}
for _n in ('casmi_engine.py', 'pv.py', 'pv_fp.py', 'eng_runner.py'):
    _p = os.path.join(ENG_DIR, _n)
    _d = open(_p).read() if os.path.exists(_p) else ''
    _ok = _s74(_d) == _NEW74.get(_n, _ORIG74[_n]) and (_n == 'eng_runner.py' or _d == _ef74.get(_n))
    if _n in _NEW74:
        _ok = _ok and _d.count('{DEPTH_NEW}') == 1 and _d.count('{DEPTH_OLD}') == 0 and _s74(_d.replace('{DEPTH_NEW}', '{DEPTH_OLD}')) == _ORIG74[_n]
    P74['files'][_n] = bool(_ok)
    if not _ok:
        _bad74.append(f'{{_n}} が期待と違う (差分は max_depth の 2 か所だけのはず)')
# ② depth の実値 (ast で GBM の dict を読む) と eng_runner が GBM を上書きしないこと
def _gbm74(path, cls):
    for _nd in _a74.walk(_a74.parse(open(path).read())):
        if isinstance(_nd, _a74.ClassDef) and _nd.name == cls:
            for _b in _nd.body:
                if isinstance(_b, _a74.Assign) and any(getattr(t, 'id', '') == 'GBM' for t in _b.targets):
                    return {{k.arg: _a74.literal_eval(k.value) for k in _b.value.keywords}}
    return {{}}
try:
    P74['depth'] = dict(ours=_gbm74(os.path.join(ENG_DIR, 'casmi_engine.py'), 'RANK').get('max_depth'),
                        pv=_gbm74(os.path.join(ENG_DIR, 'pv.py'), 'CFG').get('max_depth'))
    _rn74 = open(os.path.join(ENG_DIR, 'eng_runner.py')).read()
    P74['runner_overrides_gbm'] = 'GBM' in _rn74
except Exception as _e74:
    P74['depth'] = None; _bad74.append(f'depth の読み取りに失敗 {{_e74!r}}')
if P74.get('depth') != dict(ours=7, pv=7) or P74.get('runner_overrides_gbm'):
    _bad74.append(f'depth の実値が 7 でない / eng_runner が GBM を上書きする {{P74.get("depth")}}')
# ③ engine 2 のログの GBM の本数 (seed は変えていない = 4・8 のまま)
_out74 = (rr.stdout or '') if 'rr' in globals() else ''
P74['gbm_log'] = dict(ours='our ranker: 4 GBMs' in _out74, pv='prvsiyan ranker: 8 GBMs' in _out74)
if not all(P74['gbm_log'].values()):
    _bad74.append(f'engine 2 のログの GBM の本数が 4・8 でない {{P74["gbm_log"]}}')
# ④ 陽性対照 (commit = 可視 12 分子) / hidden は分子数だけ
_sig74 = lambda L: _s74('|'.join(list(L)[:25]))[:16]
_eng74 = ENG if isinstance(globals().get('ENG'), dict) else {{}}
if not IS_RERUN:
    _l74 = {{str(m): list((_eng74.get(m) or {{}}).get('smiles') or []) for m in _SIG_K71}}
    P74['control'] = dict(n=len(_SIG_K71), differ_p071=sum(_sig74(_l74[m]) != _SIG_K71[m] for m in _SIG_K71),
                          top1_eq_local_d7=sum(bool(_l74[m]) and _l74[m][0] == _TOP1_D7[m] for m in _TOP1_D7))
    if P74['control']['differ_p071'] < {n_differ} or P74['control']['top1_eq_local_d7'] < {n_top1}:
        _bad74.append(f'陽性対照が合わない (本線 p071 の commit の list と違う分子 ≥ {n_differ}、1 位 = 手元の depth 7 ≥ {n_top1} のはず) {{P74["control"]}}')
else:
    P74['eng_mols'] = len(_eng74)
    if len(_eng74) < 0.9 * _te.molecule_id.nunique():
        _bad74.append(f'hidden で engine 2 の list が分子数の 9 割未満 ({{len(_eng74)}})')
json.dump(P74, open('p074_health.json', 'w'), indent=1, default=str)
print('[p074] HEALTH', json.dumps(P74, default=str), flush=True)
print('[p074] HEALTH_FAIL' if _bad74 else '[p074] HEALTH_OK', _bad74, flush=True)
if _bad74 and os.path.exists('submission.csv'):
    os.remove('submission.csv')
assert not _bad74, _bad74
'''
