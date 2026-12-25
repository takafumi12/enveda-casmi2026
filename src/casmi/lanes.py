"""lane の登録 (PROP-132 R1 K2、元 = scripts/p114_spec.py)。rdkit・pandas・`casmi` を import しない (.venv と .venv_fwd の両方から
scripts/srcload.load で読む)。

rp(rel) は data/processed の下の相対 path を実体へ。env P120_REDIRECT='src=dst,...' (PR からの相対、境界つきの最長一致の前方一致) で
差し替える (PROP-122)。未設定なら恒等。**path を作る入口は rp だけ**にする (redirect が外れる危険 #2)。
spec()・truth()・OUT は外から書き換えられる (p123_v5j_spec・p124_v5jp_spec の `SP.spec =`・`SP.OUT =`) ので p114_spec に残す (132b で引数に)。
"""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
PR = os.path.join(MAIN, 'processed')
_RD = sorted((tuple(x.split('=', 1)) for x in os.environ.get('P120_REDIRECT', '').split(',') if '=' in x), key=lambda t: -len(t[0]))


def rp(rel):
    for s, d in _RD:
        if rel == s or rel.startswith(s.rstrip('/') + '/'):
            return os.path.join(PR, d + rel[len(s):])
    return os.path.join(PR, rel)


NB_V5 = os.path.join(PR, 'p112/nb/casmi26-p103s_p112_9c.ipynb')
RANKER_9C = os.path.join(PR, 'p112/own_9c/p103_p2nodv_s11.pkl')
FEATS_MM2A = os.path.join(PR, 'p111/e1/dprime/mm2a/kroot/kaggle/working/p111_feats.pkl')

V5 = ['mb32', 'e180_400', 'rest_0', 'rest_1', 'rest_2', 'jnp_c1']
MM2A = ['mm2a_0', 'mm2a_1', 'mm2a_2']
SPECS = V5 + MM2A
LAYER = {'mb32': 'mb32', 'e180_400': 'e180_400', 'rest_0': 'rest1172', 'rest_1': 'rest1172', 'rest_2': 'rest1172', 'jnp_c1': 'jnp_c1',
         'mm2a_0': 'mm2a', 'mm2a_1': 'mm2a', 'mm2a_2': 'mm2a'}


def _wk(root):
    return os.path.join(root, 'kroot/kaggle/working')


# ---------------------------------------------------------------- 評価の組 v3 (PROP-134、eval-protocol v3 §2.3)
# 用途: main = 主の量 D_EV1 の組 / guard = 守り (毎回記録、判定には使わない) / sealed = 最終確認 (封印、最終選定に 1 回) /
# diag = 診断 (旧の組を旧の特徴のまま凍結、作り直さない)。path は rp() の相対 (data/processed の下)。前段の版は全部 up1 (diag を除く)
# FC1 の版は台帳の版に従う (PROP-133 K0)。lanes は .venv_fwd (engine の `casmi` が同じ名前の package) からも srcload で読まれるので
# `from casmi.roles import` を書かず、同じ dir の roles.py を path から読む (roles.py の top level は標準 library だけ、PROP-133 段 0 で
# glice_reuse.py が ModuleNotFoundError で落ちた)
def _load_roles():
    import importlib.util as _ilu
    import sys as _sys
    _p = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'roles.py')
    for _k in ('casmi.roles', '_casmi_src_roles'):
        _m = _sys.modules.get(_k)
        if _m is not None and os.path.realpath(getattr(_m, '__file__', '') or '') == os.path.realpath(_p):
            return _m
    _sp = _ilu.spec_from_file_location('_casmi_src_roles', _p)
    _m = _ilu.module_from_spec(_sp)
    _sys.modules['_casmi_src_roles'] = _m
    _sp.loader.exec_module(_m)
    return _m


_FC1_N, _ROLES_VERSION = _load_roles().FC1_N, _load_roles().ROLES_VERSION

EVAL_SETS_V3 = {
    'EV1': dict(use='main', upstream='up1', n_mol=1571, layers=('C1', 'C2a', 'C2b'),
                panel='p134/panels/ev1/meta.parquet', table='p134/feat/ev1.parquet',
                note='np-examples 241 + 未使用の天然物 C1 250 / J-alt の MSG の外 353 + 補い 240 (C2a) / 207 + 280 (C2b)'),
    'MM2-A': dict(use='guard', upstream='up1', n_mol=1180, layers=('C1',),
                  table=('p134/feat/mm2a_0.parquet', 'p134/feat/mm2a_1.parquet', 'p134/feat/mm2a_2.parquet')),
    'MB32': dict(use='guard', upstream='up1', n_mol=32, layers=('C2a',), table=('p134/feat/mb32.parquet',)),
    'E180': dict(use='guard', upstream='up1', n_mol=1572, layers=('C2b', 'C3'),
                 table=('p134/feat/e180_400.parquet', 'p134/feat/e180_rest1172.parquet')),
    'FC1': dict(use='sealed', upstream='up1', n_mol=_FC1_N[_ROLES_VERSION], layers=('C1', 'C2a', 'C2b'), sealed=True,
                roles=_ROLES_VERSION, keys=f'splits/{_ROLES_VERSION}/structs.parquet (role == final)',
                note='候補の表・特徴は作らない。読むのは最終選定に 1 回、casmi.roles.require_fc1_read を通す'),
    'diag': dict(use='diag', upstream='old (提出版 / all_q・dft_v1、組ごとに当時のまま)', frozen=True,
                 members=('jnp_c1', 'J-c1np', 'J-c1x', 'J-np(c2)', 'tims300', 'J-alt', 'J-e180', 'MB116', 'H の OOF (旧)'),
                 note='旧の特徴のまま凍結 (up1 では J-c1x・J-e180 が上流の学習内に変わる)。過去の数字との照合だけ'),
}


def eval_set(name):
    """評価の組 v3 の登録を返す。封印の組 (FC1) は env CASMI_FC1_READ が無ければ例外 (中身の検査は casmi.roles.require_fc1_read)"""
    e = EVAL_SETS_V3[name]
    if e.get('sealed') and not os.environ.get('CASMI_FC1_READ'):
        raise RuntimeError(f'{name} は封印の組 (eval-protocol v3 §2.5): CASMI_FC1_READ=<ledger id> と casmi.roles.require_fc1_read が要る')
    return e
