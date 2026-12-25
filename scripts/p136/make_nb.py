"""PROP-136 の C なしの土台の NB 3 本: α_d の NB (casmi26-p121-src、sha256 を assert) の engine 1 を設定で O・P・R_s に切り替える。

  O  (casmi26-p136o、push しない): identity control I1 用。新しい cell 15 に O の設定 (Q の bank・Q s7/s17 + 自前の D の view・derivation なし・
     自前の fragnet の表・ranker p103_p2nodv_s11 141 列・el を 0) を通す。cell 3・18・38・48 は α_d のまま → smoke で α_d の smoke
     (data/processed/p121/smoke) と答えが一致すれば、作り直した経路の組み違いが無い
  P  (casmi26-p136p、検査 3、§3.2): bank fpnet_full1・view fe_A/fe_B/fe_D・derivation あり (Ahmed の prior_tables、parity_fixture で self_test)・
     fragnet の stageA/B は Ahmed の物 + rec_* は自前 (pool_v1)・ranker_v4b 160 列・el は 0 にしない (Ahmed の v4n と同じ)。Dataset casmi26-p136-p
  Rs (casmi26-p136a、段 2 の土台の腕): 同じ経路に R_s の一式 (fpnet_s_full・s_a・s_b・d_s・ranker_s・tab_s の表)。derivation の parity_fixture は
     R_s の表で作っていないので self_test は回さず記録だけ。Dataset casmi26-p136-rs
下流 (cell 19 以降の α_d の list 変換・融合・閾値) は合わせ直さない (§3.2)。PubChem の枠 (cell 8) は Q のまま (engine 1 ではない)。
I2: P・Rs の NB は入口で Dataset の MANIFEST の sha256 (この script が evidence から凍結) と役 8 つの file の sha256 を assert し log に出す。
    cell 38 (LOADED) で、読んだ file に役の 5 つの重みと stageA・prior_tables が在り sha256 が凍結値と一致・自前の ranker と D は読んでいないを確かめる
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p136/make_nb.py   (先に scripts/p136/e1_datasets.py)
"""
import hashlib, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
sys.path.insert(0, os.path.dirname(HERE))
from p026_make_nb import code_cell  # noqa: E402

BASE = os.path.join(MAIN, 'processed/kaggle_push/casmi26-p121-src/casmi26-p121.ipynb')
BASE_SHA = '95a99361bf94e62c70b464c22e276422f99f65cd6041279018bfb14e3506dcaa'
BASE_META = os.path.join(MAIN, 'processed/kaggle_push/casmi26-p121-src/kernel-metadata.json')
EV = os.path.join(ROOT, 'experiments/evidence/p136-s0')
ARMS = {'O': dict(slug='casmi26-p136o-src', nb='casmi26-p136o.ipynb', ds=None, push=False),
        'P': dict(slug='casmi26-p136p-src', nb='casmi26-p136p.ipynb', ds='casmi26-p136-p', push=True),
        'Rs': dict(slug='casmi26-p136a-src', nb='casmi26-p136a.ipynb', ds='casmi26-p136-rs', push=True)}
H15 = '# v1 engine exactly as in v3.6 (FPNet A, EngineCfg(generate=True)) wrapped by V1FE'
H17_OLD = "_Q102.set_query(sub.iloc[:16]); C, X, F, names, info = _v102_run(spectra, target)   # [PROP-102p 置換] engine 1 = Q + own_d"
H17_NEW = "C, X, F, names, info = _e1_run(sub, spectra, target)   # [PROP-136 置換] engine 1 = 設定 E1CFG の 1 経路 (O・P・Rs)"
H18 = '# [PROP-102p 追加] engine 1 (Q + own_d) の健全性'
H38 = '# [PROP-102p 追加] LOADED の検査'
H48 = '# [PROP-026 追加] 段の健全性'
L48_OLD = "if _H['fp_bank_full1'] or P102P.get('bank') != 'Q': _bad.append('[p102p] engine1 の FP bank が Q でない (full1 を読んだ)')   # [PROP-102p 置換]"
L48_NEW = "if not _H['fp_bank_full1'] or P102P.get('bank') != P136_ARM: _bad.append(f'[p136] engine1 の FP bank が {P136_ARM} の bank でない')   # [PROP-136 置換]"

CELL15 = r'''# v1 engine exactly as in v3.6 (FPNet A, EngineCfg(generate=True)) wrapped by V1FE (recording hooks + families)
# [PROP-136 置換] engine 1 を設定 E1CFG (bank・view・D・ranker・families・fragnet と derivation の表・el を 0 にするか) で切り替える 1 つの経路。
# O = α_d (PROP-121) の engine 1 (Q + 自前の D・表・ranker)、P = Ahmed の v4n の一式、Rs = PROP-136 で学び直した一式。下流は α_d のまま
P136_ARM = '@ARM@'
P136_DSNAME = @DSNAME@
P136_MAN_SHA = @MANSHA@
P136_ROLE_SHA = @ROLESHA@
import numpy as np, pandas as pd, torch, lightgbm as lgb
from casmi.library import Library
from casmi.pool import Pool
from casmi.engine import Engine, EngineCfg, FEATURES
from casmi import fpnet, chem
import v1engine
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
L = Library('work'); P = Pool('work')
tfp = np.load('work/train_fp_sel.npy')
# LOADED の記録をここから (cell 8 の Q の sha256 の確認の後。runner は自分で記録する)
import builtins as _b102, os as _o102
_P102_LOADED, _P102_ON = [], [True]
_P102_OPEN0 = _b102.open
def _p102_open(file, mode="r", *a, **k):
    try:
        if _P102_ON[0] and isinstance(file, (str, bytes, _o102.PathLike)) and not any(c in str(mode) for c in "wax+"):
            _p = _o102.path.abspath(_o102.fsdecode(file))
            if _p.startswith("/kaggle/input/") and _p not in _P102_LOADED:
                _P102_LOADED.append(_p)
    except Exception:
        pass
    return _P102_OPEN0(file, mode, *a, **k)
if getattr(_b102.open, "__name__", "") != "_p102_open":
    _b102.open = _p102_open
NB_Q = 10226
QNETS = {7: ('fp_single_all_qfull_s7_last.pt', 'fp_merged_all_qfull_s7_last.pt'), 17: ('fp_single_all_qfull_s17_last.pt', 'fp_merged_all_qfull_s17_last.pt')}
@QCLASSES@
P102S_DS = os.path.dirname(find('p103_p2nodv_s11.pkl'))   # [PROP-103s] 自前の Dataset casmi26-p103-own (pool_v1 の上の D・ranker・fragnet の rec_*)
P102P_OWN_SHA, P102P_MAN_SHA = '87fcb3e39e7d6585854e75cb629f4623ddd889d38e190d5b030b35d96c78ee4f', 'e095409cb8ff8077958b2dcc1a29bbee082b2f67e663634d5c5d06a1256c3281'   # [PROP-112] own v2 (ranker 9c′)
_OWN_D_SHA = '69d7ce7a3807d457980776785c451477d7f326f3538997d22a6315f8a2d5efd5'
if P136_ARM == 'O':
    E1CFG = dict(bank='Q', views=('Q7', 'Q17', os.path.join(P102S_DS, 'p103_own_d_full.pt')), fams=[f for f in MAN['families'] if f != 'derivation'],
                 stage_dir=os.path.join(P102S_DS, 'fragnet'), rec_dir=os.path.join(P102S_DS, 'fragnet'), deriv=None, parity=None,
                 ranker=os.path.join(P102S_DS, 'p103_p2nodv_s11.pkl'), rk_shape=(4, 141, 500), el0=True)
    assert E1CFG['fams'] == ['frag2', 'analog_struct', 'model_views', 'fragnet'], E1CFG['fams']
else:
    P136_DIR = os.path.dirname(find(f'{P136_DSNAME}/**/MANIFEST.json'))
    _P102_ON[0] = False
    assert sha256(os.path.join(P136_DIR, 'MANIFEST.json')) == P136_MAN_SHA, f'[p136] {P136_DSNAME} の MANIFEST の sha256 が凍結値と違う'
    P136_MAN = json.load(open(os.path.join(P136_DIR, 'MANIFEST.json')))
    P136_SHA_GOT = {r: sha256(os.path.join(P136_DIR, rel)) for r, rel in P136_MAN['role'].items()}
    _P102_ON[0] = True
    for _r, _h in P136_ROLE_SHA.items():   # I2 (入口): 役の file の sha256 = 凍結値 = MANIFEST
        print(f'[p136] I2 {P136_ARM} {_r} {P136_MAN["role"][_r]} {P136_SHA_GOT[_r]}', flush=True)
        assert P136_SHA_GOT[_r] == _h == P136_MAN['sha256'][P136_MAN['role'][_r]], f'[p136] I2: {_r} の sha256 が凍結値と違う'
    assert P136_MAN['arm'] == P136_ARM, P136_MAN['arm']
    _rp = lambda r: os.path.join(P136_DIR, P136_MAN['role'][r])
    E1CFG = dict(bank=_rp('bank'), views=(_rp('view_a'), _rp('view_b'), _rp('view_d')), fams=list(MAN['families']),
                 stage_dir=os.path.dirname(_rp('fragnet_stageA')), rec_dir=os.path.join(P102S_DS, 'fragnet'), deriv=_rp('deriv_tables'),
                 parity=_rp('deriv_parity') if 'deriv_parity' in P136_MAN['role'] else None, ranker=_rp('ranker'), rk_shape=(4, 160, 500), el0=False)
    assert E1CFG['fams'] == ['derivation', 'frag2', 'analog_struct', 'model_views', 'fragnet'], E1CFG['fams']
    assert os.path.dirname(_rp('fragnet_stageB')) == E1CFG['stage_dir']
print('[p136] E1CFG', P136_ARM, json.dumps(E1CFG, default=str), flush=True)
# bank (engine の FP)
if E1CFG['bank'] == 'Q':
    _Q102 = QCtx(dev)
    bank = QBank(_Q102)
    _FULL = []   # full1 を読まない (cell 48 の段の健全性)
    print('[p102p] engine FP bank: Q (seed 7, 17)', P096_Q_DIR, flush=True)
else:
    _Q102 = None
    bank = fpnet.ModelBank([E1CFG['bank']], device=dev)
    _FULL = [E1CFG['bank']]
    print('[p136] engine FP bank:', E1CFG['bank'], flush=True)
E = Engine(L, P, tfp, EngineCfg(generate=True), bank)
# fragnet の表: stageA・stageB は stage_dir、pool の行の rec_* は rec_dir (自前の pool_v1)。PoolRecords の既定の path は def のときに束縛されるので __defaults__ も替える
import fams.fragnet as _fn102s
_FRAG102S = E1CFG['stage_dir']
_fn102s.RES = _FRAG102S
_fn102s.PoolRecords.__init__.__defaults__ = (None, E1CFG['rec_dir'])
if E1CFG['deriv']:   # derivation の事前の表 (Priors の既定の path も def のときに束縛される)
    import fams.derivation as _dv136
    _dv136.TABLES = E1CFG['deriv']
    _dv136.Priors.__init__.__defaults__ = (E1CFG['deriv'],)
_FAM102S = E1CFG['fams']
if E1CFG['views'][0] == 'Q7':
    _FE102 = [E1CFG['views'][2]]
    _P102_ON[0] = False
    assert sha256(_FE102[0]) == _OWN_D_SHA, '[p102s] 自前の D の sha256 が違う'
    _P102_ON[0] = True
else:
    _FE102 = list(E1CFG['views'])
V = v1engine.V1FE(E, _FE102, _FAM102S, device=dev)
assert V.mods['fragnet'] is _fn102s and _fn102s.RES == _FRAG102S, '[p136] fragnet の RES の差し替え'
if E1CFG['deriv']:
    assert V.mods['derivation'] is _dv136 and _dv136.TABLES == E1CFG['deriv'], '[p136] derivation の表の差し替え'
else:
    assert 'derivation' not in V.mods and 'fams.derivation' not in sys.modules, '[p102s] derivation が import された'
if E1CFG['views'][0] == 'Q7':
    V.banks = [QView(_Q102, 7), QView(_Q102, 17), V.banks[0]]   # slots A, B, D = Q s7, Q s17, 自前の D (全 train) (p100_rows --fp own と同じ)
P136_DERIV_SELFTEST = None
if E1CFG['parity']:
    P136_DERIV_SELFTEST = int(V.mods['derivation'].self_test(path=E1CFG['parity']))
    print('derivation prior self-test mismatches:', P136_DERIV_SELFTEST, flush=True)
    assert P136_DERIV_SELFTEST == 0, 'RDKit build differs from the one the derivation priors were built with'
elif E1CFG['deriv']:
    print('[p136] derivation の parity_fixture は R_s の表で作っていないので self_test は回さない', flush=True)
_own102 = E1CFG['ranker']
if P136_ARM == 'O':
    _P102_ON[0] = False
    _man102 = os.path.join(os.path.dirname(_own102), 'MANIFEST.json')
    assert sha256(_own102) == P102P_OWN_SHA and sha256(_man102) == P102P_MAN_SHA, '[p102p] 自前の ranker か MANIFEST の sha256 が違う'
    P102P_MAN = json.load(open(_man102))
    _P102_ON[0] = True
RK = pickle.load(open(_own102, 'rb'))
assert (len(RK['boosters']), len(RK['features']), int(RK['rounds'])) == E1CFG['rk_shape'], ('[p136] ranker の形', len(RK['boosters']), len(RK['features']), RK['rounds'])
if P136_ARM == 'O':
    assert not any(f.startswith('derivation') for f in RK['features']), '[p102s] ranker が derivation の列を持つ'
RK_FEATS = list(RK['features']); RK_B = [lgb.Booster(model_str=s) for s in RK['boosters']]
def rank_score(X, names):
    pos = {n: i for i, n in enumerate(names)}
    miss = [f for f in RK_FEATS if f not in pos]
    assert not miss, f'ranker features not produced (would be zero-filled): {miss}'
    Xs = np.ascontiguousarray(X[:, [pos[f] for f in RK_FEATS]], dtype=np.float32)
    return np.mean([b.predict(Xs, num_threads=4) for b in RK_B], axis=0)
print('engine ready; ranker features', len(RK_FEATS), 'boosters', len(RK_B), f'{time.time()-T0:.0f}s')
_EL102 = [list(FEATURES).index(e) for e in ['el_c', 'el_n', 'el_o', 'el_sum', 'el_rank']]
P102P = dict(bank='Q' if E1CFG['bank'] == 'Q' else P136_ARM, n_run=0, n_el0=0, own_sha=P102P_OWN_SHA if P136_ARM == 'O' else None,
             rk_features=len(RK_FEATS), rk_boosters=len(RK_B), arm=P136_ARM, deriv_selftest=P136_DERIV_SELFTEST, n_el_nonzero=0)
def _e1_run(sub, spectra, target):
    """1 分子の engine 1 (O は p100_rows --fp own の 1 query と同じ手順、P・Rs は v1engine.V1FE.run と同じ手順)"""
    from casmi.engine import FEATURES as F1
    q = E1CFG['bank'] == 'Q'
    if q:
        _Q102.set_query(sub.iloc[:16])
        E.bank.call = 0; V.banks[0].call = 0; V.banks[1].call = 0
    v1engine.hooks_v1.reset(E)
    C, X, info = E.run(spectra, target)
    P102P['n_run'] += 1
    if len(C.pid) == 0:
        return C, X, np.zeros((0, 0), np.float32), [], info
    if q:
        assert E.bank.call == 2 and V.banks[0].call == 0, (E.bank.call, V.banks[0].call)
    if E1CFG['el0']:
        X[:, _EL102] = 0.0; P102P['n_el0'] += 1
    elif np.abs(X[:, _EL102]).sum() > 0:
        P102P['n_el_nonzero'] += 1
    rec, prep = V.context(spectra, target, C, X)
    if q:
        assert V.banks[0].call == 2 and V.banks[1].call == 2, '[p102p] Q の view の呼び順'
    F, names = V.features(V.view(rec, prep, target, C, X, list(F1)))
    if V.names is None:
        V.names = names
    assert names == V.names
    return C, X, F, names, info'''

CELL18 = r'''# [PROP-136 追加] engine 1 (@ARM@ の一式) の健全性 — 記録してから assert (落ちるときは submission.csv を消す)。0 は配線切れと区別できないので数で見る
_bad136 = []
_nm136 = len(mols)
P102P.update(n_mol=_nm136, base_nonempty=sum(1 for v in BASE.values() if v[0]), n_err=int(n_err),
             bank_type=type(E.bank).__name__, views=[type(b).__name__ for b in V.banks], fams=list(V.mods), fragnet_res=_fn102s.RES)
if P102P['bank_type'] != 'ModelBank' or P102P['views'] != ['ModelBank'] * 3:
    _bad136.append(f"engine 1 の bank・view が {P136_ARM} の ModelBank でない {P102P['bank_type']} {P102P['views']}")
if P102P['fams'] != ['derivation', 'frag2', 'analog_struct', 'model_views', 'fragnet'] or _fn102s.RES != E1CFG['stage_dir']:
    _bad136.append(f"families か fragnet の表の dir が違う {P102P['fams']} {_fn102s.RES}")
if P102P['n_run'] < 0.9 * _nm136 or P102P['n_el0'] != 0:
    _bad136.append(f"engine 1 の run が足りないか el を 0 にした ({P102P['n_run']}, el0 {P102P['n_el0']}) / {_nm136}")
if P102P['n_el_nonzero'] < 0.5 * P102P['n_run']:
    _bad136.append(f"el の 5 特徴が 0 でない query が少ない (元素の頭が配線切れ) {P102P['n_el_nonzero']} / {P102P['n_run']}")
if P102P['base_nonempty'] < 0.9 * _nm136 or n_err > 0.05 * _nm136:
    _bad136.append(f"engine 1 の list が足りない・ERROR が多い ({P102P['base_nonempty']}, {n_err})")
json.dump(dict(P102P, bad=_bad136), open('p136_e1.json', 'w'), indent=1, default=str)
print('[p136] E1', json.dumps(P102P, default=str), flush=True)
print('[p136] E1_FAIL' if _bad136 else '[p136] E1_OK', _bad136, flush=True)
torch.cuda.empty_cache()
if _bad136 and os.path.exists('submission.csv'):
    os.remove('submission.csv')
assert not _bad136, _bad136'''


def sha(b):
    return hashlib.sha256(b).hexdigest()


def cell38_arm(src):
    """α_d の cell 38 (LOADED) を P・Rs 用に: 自前の ranker・D・fragnet の stage の正の対照を、役の重み 5 つと表の正の対照 (I2) に替える。
    Q は枠の runner だけが読む (主プロセスは Q を読まない)。I4 の Dataset に役の Dataset を足し、FORBID103 から役の file の sha を外す"""
    lines = src.split('\n')
    i0 = next(i for i, l in enumerate(lines) if l.startswith('_hm = {'))
    i1 = next(i for i, l in enumerate(lines) if l.startswith('# [PROP-103s 追加] I4'))
    new = '''_hm = {os.path.basename(p): h for p, h in _LM102.items() if h}
_hr = {os.path.basename(p): h for p, h in _LR102.items() if h}
# [PROP-136 置換] I2 (LOADED): 役の重み 5 つと stageA・prior_tables が主プロセスの LOADED にあり sha256 が凍結値と一致。stageB は lightgbm が C で読むので sha と RES で見る
for _r in ('bank', 'view_a', 'view_b', 'view_d', 'ranker', 'fragnet_stageA', 'deriv_tables'):
    _p = os.path.join(P136_DIR, P136_MAN['role'][_r])
    if _p not in _LM102 or (_LM102[_p] or sha256(_p)) != P136_ROLE_SHA[_r]:
        _bad102L.append(f'[p136] I2: {_r} ({_p}) が LOADED に無いか sha256 が凍結値と違う')
    else:
        print(f'[p136] I2 LOADED {_r} {P136_ROLE_SHA[_r]}', flush=True)
if sha256(os.path.join(P136_DIR, P136_MAN['role']['fragnet_stageB'])) != P136_ROLE_SHA['fragnet_stageB'] or _fn102s.RES != E1CFG['stage_dir']:
    _bad102L.append('[p136] I2: stageB の sha256 か fragnet の RES が違う')
for _f in ('fragnet/rec_ok.npy', 'fragnet/rec_aoff.npy', 'fragnet/rec_atom.npy', 'fragnet/rec_boff.npy', 'fragnet/rec_bond.npy'):
    if os.path.join(P102S_DS, _f) not in _LM102:
        _bad102L.append(f'[p136] 自前の pool_v1 の fragnet の {_f} が LOADED に無い')
for _bn in ('p103_p2nodv_s11.pkl', 'p103_own_d_full.pt') + tuple(_QSHA102):
    if _bn in _hm:
        _bad102L.append(f'[p136] 主プロセスが O の部品 {_bn} を読んだ')
for _f, _h in _QSHA102.items():
    if _hr.get(_f) != _h:
        _bad102L.append(f'Q の {_f} が枠の runner の LOADED に無いか sha256 が違う')
if _rl102 is None or _rl102.get('bank_ab_loaded') is not False:
    _bad102L.append(f'枠の runner の LOADED が無いか AB を読んだ: {_rl102 and _rl102.get("bank_ab_loaded")}')'''.split('\n')
    lines = lines[:i0] + new + lines[i1:]
    out = '\n'.join(lines)
    # I4: 役の Dataset を許す・FORBID103 から役の file の sha を外す (P の表は p071 の写しの Ahmed の表と同じ sha)
    old_ds = "_DS103 = ['casmi26-p103-assets', 'casmi26-p103-pctier', 'casmi26-p103-pcl', 'casmi26-p103-own', 'casmi26-p121-a']"
    assert out.count(old_ds) == 1
    out = out.replace(old_ds, old_ds[:-1] + ', P136_DSNAME]   # [PROP-136] 役の Dataset')
    k = next(l for l in out.split('\n') if l.startswith('_FORBID103 = '))
    out = out.replace(k, k + '\n_FORBID103 = {h: v for h, v in _FORBID103.items() if h not in set(P136_ROLE_SHA.values())}   # [PROP-136] 役の file (P の表) は許す')
    # _FORBID102 (Ahmed の重みを名前か sha256 で 0 件) から役の file を外す: P は役の 5 本 (ファイル名は P_* なので名前では当たらない)、Rs は何も外れない
    k = next(l for l in out.split('\n') if l.startswith('_FORBID102 = '))
    out = out.replace(k, k + '\n_FORBID102 = {n: h for n, h in _FORBID102.items() if h not in set(P136_ROLE_SHA.values())}   # [PROP-136] 役の file は許す')
    # 他の O 専用の行が残っていないこと
    for bad in ('P102P_MAN[', "'p103_own_d_full.pt') != "):
        assert bad not in out, bad
    return out


def qclasses(base15):
    """α_d の cell 15 から QCtx・QBank・QView の class 定義をそのまま取る (O の経路が α_d と同じ class を使う)"""
    i0 = base15.index('class QCtx:')
    i1 = base15.index('_Q102 = QCtx(dev)')
    return base15[i0:i1].rstrip('\n')


def build(arm, base, frozen):
    a = ARMS[arm]
    nb = json.loads(json.dumps(base))
    cells = nb['cells']
    src = lambda i: ''.join(cells[i]['source'])
    def put(i, s):
        cells[i]['source'] = s.splitlines(keepends=True)
        if cells[i]['cell_type'] == 'code':
            cells[i]['outputs'] = []; cells[i]['execution_count'] = None
    assert src(15).startswith(H15) and src(18).startswith(H18) and src(38).startswith(H38) and src(48).startswith(H48)
    ds = frozen.get(arm)
    c15 = (CELL15.replace('@ARM@', arm).replace('@DSNAME@', repr(a['ds'])).replace('@QCLASSES@', qclasses(src(15)))
           .replace('@MANSHA@', repr(ds['manifest_sha'] if ds else None))
           .replace('@ROLESHA@', repr({r: ds['sha256'][rel] for r, rel in ds['role'].items()} if ds else {})))
    put(15, c15)
    assert src(17).count(H17_OLD) == 1
    put(17, src(17).replace(H17_OLD, H17_NEW))
    if arm != 'O':
        put(18, CELL18.replace('@ARM@', arm))
        put(38, cell38_arm(src(38)))
        assert src(48).count(L48_OLD) == 1
        put(48, src(48).replace(L48_OLD, L48_NEW))
        note = {'P': '> **[PROP-136 段 0 の測りの版]** engine 1 を Ahmed Berat Özer の v4n の一式 (fpnet_full1・fe_A/B/D・ranker_v4b・学習で決まる表 3 つ) に戻した版。候補 DB は自前の pool_v1、下流は α_d のまま。最終の候補にしない。\n\n',
                'Rs': '> **[PROP-136 段 2 の土台の腕]** engine 1 を、Ahmed Berat Özer の公開の学習コード (MIT) を写して自前で学び直した一式 (R_s) にした版。候補 DB は自前の pool_v1、下流は α_d のまま。\n\n'}[arm]
        put(1, note + src(1))
    for i, c in enumerate(cells):
        if c['cell_type'] == 'code':
            compile(''.join(c['source']), f'cell{i}', 'exec')
    return nb


def main():
    raw = open(BASE, 'rb').read()
    assert sha(raw) == BASE_SHA, 'α_d の NB が凍結した版と違う'
    base = json.loads(raw)
    dsj = json.load(open(os.path.join(EV, 'e1_datasets.json')))
    frozen = {'P': dsj['p'], 'Rs': dsj['rs']}
    meta0 = json.load(open(BASE_META))
    out = dict(base=BASE, base_sha=BASE_SHA, kernels={}, datasets={k: dict(tree=v['tree'], manifest_sha=v['manifest_sha']) for k, v in frozen.items()})
    for arm, a in ARMS.items():
        nb = build(arm, base, frozen)
        d = os.path.join(MAIN, 'processed/kaggle_push', a['slug']) if a['push'] else os.path.join(MAIN, 'processed/p136/nb', a['slug'])
        os.makedirs(d, exist_ok=True)
        p = os.path.join(d, a['nb'])
        with open(p, 'w') as f:
            json.dump(nb, f, indent=1, ensure_ascii=False)
        dss = list(meta0['dataset_sources']) + ([f'kanekotakafumi/{a["ds"]}'] if a['ds'] else [])
        meta = dict(meta0, id=f'kanekotakafumi/{a["slug"]}', title=a['slug'], code_file=a['nb'], dataset_sources=dss)
        json.dump(meta, open(os.path.join(d, 'kernel-metadata.json'), 'w'), indent=1)
        out['kernels'][arm] = dict(out=p, out_sha=sha(open(p, 'rb').read()), kernel_id=meta['id'], dataset_sources=dss, push=a['push'],
                                   changed_cells=[15, 17] + ([1, 18, 38, 48] if arm != 'O' else []))
        print(arm, p, out['kernels'][arm]['out_sha'][:16], dss[-1])
    json.dump(out, open(os.path.join(EV, 'make_nb.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
