"""PROP-102 段 0 後の LB probe (`submission-p102-probe-rule`): 測る版の engine 1 (PROP-100 own-D の ranker + Q の FP) と枠 Q の提出 NB と、
自前の重みだけの Dataset casmi26-p102p-own を作る (push はしない)。
v2 (10-24、`p102-fix-rule` の後): ranker を ENS4 の欠けを直した own_d_fix (scripts/p102_fix.py、`p102-s0fix`) に替えた (Dataset の新しい版、
  ファイル名も p102_own_d_fix.pkl に)。v1 の smoke の失敗を直した: 枠の runner の LOADED の記録が `del bank` の後に `bank` を引いて
  NameError で書かれていなかった (runner は Q を読んでいて AB は読んでいない、記録の配線だけの欠け) → AB を読んだかを del の前に _P102_AB に取る

土台 = 本線 casmi26-p097-src v2 (sha256 を assert)。変えるセル (他は無改変、sha256 を nb_build.json に):
  cell 3  : REL_TH 600 → τ′_600 653.0493 (scripts/p102_make_nb.py と同じ)
  cell 8  : PubChem 枠の pc_runner の z = z_Q (Q 4 net の平均、c は掛けない)。**枠の FPNet A/B (Ahmed v3 の fpnet_0/1) は読まない**
            (p102_make_nb は AB を読んで Q で上書き・Q が空なら AB に落とした。ここは Q が空の分子は枠を作らず数える)。runner の中にも LOADED の記録
  cell 12 : PubChemLite を private の写し kanekotakafumi/casmi26-pcl から読むことを記録して assert (scripts/p092_make_nb.py と同じ)
  cell 15 : engine 1 の FP bank = Q (QBank、seed 7・17 の平均)、V1FE の view = [Q s7, Q s17, fe_D] (fe_A・fe_B は読まない)、
            ranker = 自前の own_d_fix.pkl (v2、scripts/p102_fix.py。v1 は own_d.pkl・scripts/p100_train.py、Dataset casmi26-p102p-own、sha256 を assert)。fpnet_full1・ranker_v4b は読まない。
            Q の adapter は scripts/p100_rows.py の QCtx・QBank・QView の写し (PROP-100 の own の特徴と同じ: el の 5 特徴は 0)
  cell 17 : V.run → _v102_run (p100_rows の --fp own の 1 query と同じ手順: Q の set_query → E.run → el を 0 → context・view・features)
  cell 23・24・25 : 昇格の閾値 rel > 150 → τ′_150 143.1243 (p102_make_nb と同じ)
  cell 42 : 段の健全性の「FP bank が full1」の行を「FP bank が Q で full1 を読んでいない」に
  md 35   : PCL の attribution に private の写しを 1 文
  追加: cell 17 の後に engine 1 の健全性 [p102p] E1、cell 33 の後に枠 Q の健全性 (p102_make_nb の HEALTH、会計だけ直す) と LOADED の検査 [p102p] LOADED
LOADED: cell 15 の頭から builtins.open を包み、/kaggle/input の下で読んだファイルを記録 (runner も同じ)。検査 = 自前の重み (own_d_fix.pkl・Q 4 本・fe_D) が
  読まれて sha256 が MANIFEST と一致 (正の対照) / Ahmed の ranker_v4b・ranker_0・fpnet_full1・fe_A (= v3 fpnet_0)・fe_B (= v3 fpnet_1) の名前か sha256 が 0 件
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p102p_make_nb.py
"""
import ast, hashlib, json, os, shutil, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
sys.path.insert(0, HERE)
from p026_make_nb import code_cell  # noqa: E402
import p102_make_nb as P2  # noqa: E402

BASE = os.path.join(MAIN, 'processed/kaggle_push/casmi26-p097-src')
BASE_SHA = 'c83a4a3afdb05cda5cb750e0245657091b8195a793bfa94cc7b04425ba15b287'
OUTD = os.path.join(MAIN, 'processed/kaggle_push/casmi26-p102p-src')
SLUG = 'casmi26-p102p-src'
NBNAME = 'casmi26-p102p.ipynb'
DS = os.path.join(MAIN, 'processed/kaggle_assets/casmi26-p102p-own')
DS_ID = 'kanekotakafumi/casmi26-p102p-own'
OWN_PKL = os.path.join(MAIN, 'processed/p102/rankers/own_d_fix.pkl')   # v2: ENS4 を直した own (p102-s0fix)
OWN_NAME = 'p102_own_d_fix.pkl'
PCL_PUBLIC = 'franciscoangulo/casmi26-pubchemlite-cc0-candidate-fingerprints'
PCL_PRIVATE = 'kanekotakafumi/casmi26-pcl'
AS = os.path.join(MAIN, 'processed/kaggle_assets/casmi26-p071-assets')
FORBID = {'ranker_v4b.pkl': 'casmi26-v4b-models/ranker_v4b.pkl', 'fe_A.pt': 'casmi26-v4b-models/fe_A.pt', 'fe_B.pt': 'casmi26-v4b-models/fe_B.pt',
          'ranker_0.pkl': 'casmi26-v3-models/ranker_0.pkl', 'fpnet_full1.pt': 'casmi26-fpnet-full1/fpnet_full1.pt',
          'fpnet_0.pt': 'casmi26-v3-models/fpnet_0.pt', 'fpnet_1.pt': 'casmi26-v3-models/fpnet_1.pt'}
FE_D_SHA = '8ae5bee2c978f4f01ea7cfe29b514cd3e9112006ab51aa8b13f20e26e9365362'
TAG = '# [PROP-102p'


def fsha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


def rep(s, old, new, what, n=1):
    assert s.count(old) == n, (what, s.count(old), old[:80])
    return s.replace(old, new)


# ------------------------------------------------------------------ LOADED の記録 (主プロセスと runner に同じ文字列)
REC = ('import builtins as _b102, os as _o102\n'
       '_P102_LOADED, _P102_ON = [], [True]\n'
       '_P102_OPEN0 = _b102.open\n'
       'def _p102_open(file, mode="r", *a, **k):\n'
       '    try:\n'
       '        if _P102_ON[0] and isinstance(file, (str, bytes, _o102.PathLike)) and not any(c in str(mode) for c in "wax+"):\n'
       '            _p = _o102.path.abspath(_o102.fsdecode(file))\n'
       '            if _p.startswith("/kaggle/input/") and _p not in _P102_LOADED:\n'
       '                _P102_LOADED.append(_p)\n'
       '    except Exception:\n'
       '        pass\n'
       '    return _P102_OPEN0(file, mode, *a, **k)\n'
       'if getattr(_b102.open, "__name__", "") != "_p102_open":\n'
       '    _b102.open = _p102_open\n')


# ------------------------------------------------------------------ cell 8 (pc_runner): AB を読まず z = z_Q
R_TOP_OLD = "\nif __name__ == '__main__':\n"
R_TOP_NEW = "\n# [PROP-102p] LOADED の記録 (/kaggle/input の下で読んだファイル)\n" + REC + R_TOP_OLD
R_LOAD_OLD = "    bank = fpnet.ModelBank(models, device=dev)\n"
R_LOAD_NEW = ("    bank = None   # [PROP-102p] 枠の FPNet A/B (Ahmed v3 の fpnet_0/1) は読まない。z は Q だけ\n"
              "    import pubfp_q as _pq   # [PROP-096] Q (自前 FPNet、Ahmed の 10,226 bit、J・H 抜き) の 4 net\n"
              "    _QD, _QC = os.environ['P096_Q_DIR'], float(os.environ['P096_C'])\n"
              "    _qnets = [_pq.load_pair(os.path.join(_QD, f'fp_single_all_q_s{_s}_last.pt'), os.path.join(_QD, f'fp_merged_all_q_s{_s}_last.pt'),\n"
              "                            device=dev, nbits=10226) for _s in (7, 17)]\n"
              "    _P102_AB = bank is not None   # [PROP-102p v2] AB を読んだかを del bank の前に取る (v1 は del の後に bank を引き NameError で記録が無かった)\n")
R_Z_OLD = "            z = pc.molecule_logits(bank, spectra)\n"
R_Z_NEW = ("            z = _QZ.get(str(mid))   # [PROP-102p] z = z_Q (c は掛けない)。Q が空なら枠を作らず数える (健全性で 1% を超えたら止める)\n"
           "            if z is None or not (np.isfinite(z).all() and np.abs(z).sum() > 0):\n"
           "                _QEMPTY.append(str(mid)); z = None\n"
           "            else:\n"
           "                z = z.astype(np.float32); _QMIX += 1\n")
R_OUT_EXTRA = ("    json.dump(dict(loaded=_P102_LOADED, bank_ab_loaded=_P102_AB), open(os.path.join(os.path.dirname(OUT), 'p102p_runner_loaded.json'), 'w'))\n")


def c8_new(s8):
    pubfp_src = open(P2.PUBFP).read()
    pre = P2.c8_pre(pubfp_src)
    reps = [(R_TOP_OLD, R_TOP_NEW), (R_LOAD_OLD, R_LOAD_NEW), (P2.R_GRP_OLD, P2.R_GRP_NEW), (R_Z_OLD, R_Z_NEW),
            (P2.R_OUT_OLD, P2.R_OUT_NEW + R_OUT_EXTRA)]
    i = pre.index('for _o96, _n96 in ')
    j = pre.index(':\n', i)
    pre = pre[:i] + f'for _o96, _n96 in {reps!r}' + pre[j:]
    pre = pre.replace(f'{P2.TAG} PubChem 経路の枠の z = z_Q', f'{TAG} 追加] PubChem 経路の枠の z = z_Q (枠の FPNet A/B は読まない)', 1)
    return rep(s8, P2.C8_ANCHOR, pre + P2.C8_ANCHOR, 'c8 anchor'), pubfp_src


HEALTH_Q = (P2.HEALTH
            .replace("    if _qm96['n_mix'] + len(_qm96['q_empty']) != _qm96['n_tasks'] or _qm96['n_mix'] == 0:\n",
                     "    if _qm96['n_mix'] != _qm96['n_tasks'] or _qm96['n_mix'] == 0:   # [PROP-102p] Q が空の分子は task にしない\n")
            .replace("    if len(_qm96['q_empty']) > 0.01 * max(_qm96['n_tasks'], 1):\n",
                     "    if len(_qm96['q_empty']) > 0.01 * max(_qm96['n_groups'], 1):\n")
            .replace("混ぜた分子の会計が合わない (mix {_qm96['n_mix']} + 空 {len(_qm96['q_empty'])} vs {_qm96['n_tasks']})",
                     "Q の z の会計が合わない (mix {_qm96['n_mix']} vs task {_qm96['n_tasks']}、空 {len(_qm96['q_empty'])})"))
assert HEALTH_Q.count('[PROP-102p]') == 1 and 'n_groups' in HEALTH_Q and 'vs task' in HEALTH_Q


# ------------------------------------------------------------------ cell 15 (engine 1): Q の bank・view と自前の ranker
def q_adapter_src():
    """scripts/p100_rows.py の QCtx・QBank・QView の文字列 (PROP-100 の own の特徴を作った物)。__init__ の 2 か所だけ NB 用に"""
    src = open(os.path.join(HERE, 'p100_rows.py')).read()
    tree = ast.parse(src)
    segs = {n.name: ast.get_source_segment(src, n) for n in tree.body if isinstance(n, ast.ClassDef) and n.name in ('QCtx', 'QBank', 'QView')}
    assert set(segs) == {'QCtx', 'QBank', 'QView'}
    q = segs['QCtx']
    q = rep(q, "spec = importlib.util.spec_from_file_location('p100_pubfp', os.path.join(WT, 'src/casmi/channels/pubfp.py'))",
            "spec = importlib.util.spec_from_file_location('p102_pubfp', '/kaggle/working/pubfp_q.py')   # [PROP-102p] cell 8 が書いた pubfp", 'qctx pubfp')
    q = rep(q, "os.path.join(QDIR, a), os.path.join(QDIR, b)", "os.path.join(P096_Q_DIR, a), os.path.join(P096_Q_DIR, b)", 'qctx qdir')
    return segs, '\n\n\n'.join([q, segs['QBank'], segs['QView']]) + '\n'


C15_BANK_OLD = ("_FULL = glob.glob('/kaggle/input/**/casmi26-fpnet-full1/**/fpnet_full1.pt', recursive=True)   # v4m\n"
                "bank = fpnet.ModelBank([_FULL[0] if _FULL else os.path.join(V4MOD, 'fpnet_0.pt')], device=dev)\n"
                "print('engine FP bank:', _FULL[0] if _FULL else 'fpnet_0 (A) FALLBACK', flush=True)\n")
C15_V_OLD = "V = v1engine.V1FE(E, [os.path.join(V4MOD, m['file']) for m in MAN['fe_models']], MAN['families'], device=dev)\n"
C15_RK_OLD = "RK = pickle.load(open(os.path.join(V4MOD, MAN['ranker']['file']), 'rb'))\n"


def c15_new(s15, own_sha, man_sha):
    _, qsrc = q_adapter_src()
    bank = (f"{TAG} 置換] engine 1 の FP bank = Q (自前 FPNet、seed 7・17 の平均、PROP-100 の own の特徴)。fpnet_full1 (Ahmed) は読まない\n"
            "# LOADED の記録をここから (cell 8 の Q の sha256 の確認の後。runner は自分で記録する)\n"
            + REC +
            "NB_Q = 10226\n"
            "QNETS = {7: ('fp_single_all_q_s7_last.pt', 'fp_merged_all_q_s7_last.pt'), 17: ('fp_single_all_q_s17_last.pt', 'fp_merged_all_q_s17_last.pt')}\n"
            + qsrc +
            "_Q102 = QCtx(dev)\n"
            "bank = QBank(_Q102)\n"
            "_FULL = []   # full1 を読まない (cell 42 の段の健全性は fp_bank_full1 = False と Q を見る)\n"
            "print('[p102p] engine FP bank: Q (seed 7, 17)', P096_Q_DIR, flush=True)\n")
    vnew = ("_FE102 = [os.path.join(V4MOD, m['file']) for m in MAN['fe_models'] if m['file'] == 'fe_D.pt']   # [PROP-102p] fe_A・fe_B は読まない\n"
            "assert [os.path.basename(p) for p in _FE102] == ['fe_D.pt'], _FE102\n"
            "V = v1engine.V1FE(E, _FE102, MAN['families'], device=dev)\n"
            "V.banks = [QView(_Q102, 7), QView(_Q102, 17), V.banks[0]]   # slots A, B, D = Q s7, Q s17, fe_D (p100_rows --fp own と同じ)\n")
    rknew = (f"{TAG} 置換] ranker = 自前の own_d_fix (scripts/p102_fix.py、PROP-100 の own の行の ENS4 を直した列、160 特徴・500 round・seed 0-3)。ranker_v4b は読まない\n"
             f"P102P_OWN_SHA, P102P_MAN_SHA = {own_sha!r}, {man_sha!r}\n"
             f"_own102 = find({OWN_NAME!r})\n"
             "_P102_ON[0] = False\n"
             "_man102 = os.path.join(os.path.dirname(_own102), 'MANIFEST.json')\n"
             "assert sha256(_own102) == P102P_OWN_SHA and sha256(_man102) == P102P_MAN_SHA, '[p102p] 自前の ranker か MANIFEST の sha256 が違う'\n"
             "P102P_MAN = json.load(open(_man102))\n"
             "_P102_ON[0] = True\n"
             "RK = pickle.load(open(_own102, 'rb'))\n"
             "assert len(RK['boosters']) == 4 and len(RK['features']) == 160 and int(RK['rounds']) == 500, '[p102p] own_d_fix の形'\n")
    tail = ("\n# [PROP-102p 追加] V.run の代わり (p100_rows --fp own の 1 query と同じ手順): Q の set_query は cell 17 で、E.run の後に el の 5 特徴を 0\n"
            "_EL102 = [list(FEATURES).index(e) for e in ['el_c', 'el_n', 'el_o', 'el_sum', 'el_rank']]\n"
            "P102P = dict(bank='Q', n_run=0, n_el0=0, own_sha=P102P_OWN_SHA, rk_features=len(RK_FEATS), rk_boosters=len(RK_B))\n"
            "def _v102_run(spectra, target):\n"
            "    from casmi.engine import FEATURES as F1\n"
            "    E.bank.call = 0; V.banks[0].call = 0; V.banks[1].call = 0\n"
            "    v1engine.hooks_v1.reset(E)\n"
            "    C, X, info = E.run(spectra, target)\n"
            "    P102P['n_run'] += 1\n"
            "    if len(C.pid) == 0:\n"
            "        return C, X, np.zeros((0, 0), np.float32), [], info\n"
            "    assert E.bank.call == 2 and V.banks[0].call == 0, (E.bank.call, V.banks[0].call)\n"
            "    X[:, _EL102] = 0.0; P102P['n_el0'] += 1\n"
            "    rec, prep = V.context(spectra, target, C, X)\n"
            "    assert V.banks[0].call == 2 and V.banks[1].call == 2, '[p102p] Q の view の呼び順'\n"
            "    F, names = V.features(V.view(rec, prep, target, C, X, list(F1)))\n"
            "    if V.names is None:\n"
            "        V.names = names\n"
            "    assert names == V.names\n"
            "    return C, X, F, names, info\n")
    s = rep(s15, C15_BANK_OLD, bank, 'c15 bank')
    s = rep(s, C15_V_OLD, vnew, 'c15 V')
    s = rep(s, C15_RK_OLD, rknew, 'c15 RK')
    return s + tail


C17_OLD = "            C, X, F, names, info = V.run(spectra, target)\n"
C17_NEW = "            _Q102.set_query(sub.iloc[:16]); C, X, F, names, info = _v102_run(spectra, target)   # [PROP-102p 置換] engine 1 = Q + own_d\n"

E1_HEALTH = (f"{TAG} 追加] engine 1 (Q + own_d) の健全性 — 記録してから assert (落ちるときは submission.csv を消す)。0 は配線切れと区別できないので数で見る\n"
             "_bad102 = []\n"
             "_nm102 = len(mols)\n"
             "P102P.update(n_mol=_nm102, q_stats=dict(_Q102.stats), base_nonempty=sum(1 for v in BASE.values() if v[0]), n_err=int(n_err),\n"
             "             bank_is_q=type(E.bank).__name__ == 'QBank', views=[type(b).__name__ for b in V.banks], rk_sha=P102P_OWN_SHA)\n"
             "if not P102P['bank_is_q'] or P102P['views'][:2] != ['QView', 'QView'] or len(P102P['views']) != 3:\n"
             "    _bad102.append(f\"engine 1 の bank・view が Q でない {type(E.bank).__name__} {P102P['views']}\")\n"
             "if P102P['q_stats']['queries'] < 0.9 * _nm102 or P102P['n_run'] < 0.9 * _nm102:\n"
             "    _bad102.append(f\"Q の query の数が足りない {P102P['q_stats']} / run {P102P['n_run']} / {_nm102}\")\n"
             "if P102P['q_stats']['no_input'] > 0.01 * _nm102 + 1:\n"
             "    _bad102.append(f\"Q の入力が空の query が多い {P102P['q_stats']}\")\n"
             "if P102P['n_el0'] < 0.9 * _nm102:\n"
             "    _bad102.append(f\"el を 0 にした query が足りない {P102P['n_el0']}\")\n"
             "if P102P['base_nonempty'] < 0.9 * _nm102 or n_err > 0.05 * _nm102:\n"
             "    _bad102.append(f\"engine 1 の list が足りない・ERROR が多い ({P102P['base_nonempty']}, {n_err})\")\n"
             "json.dump(P102P, open('p102p_e1.json', 'w'), indent=1, default=str)\n"
             "print('[p102p] E1', json.dumps(P102P, default=str), flush=True)\n"
             "print('[p102p] E1_FAIL' if _bad102 else '[p102p] E1_OK', _bad102, flush=True)\n"
             "_Q102.nets = None; torch.cuda.empty_cache()   # Q の 4 net を GPU から外す (cell 19 の ICE・GL の前)\n"
             "if _bad102 and os.path.exists('submission.csv'):\n"
             "    os.remove('submission.csv')\n"
             "assert not _bad102, _bad102\n")


def loaded_cell(forbid_sha, q_sha):
    return (f"{TAG} 追加] LOADED の検査 — /kaggle/input の下で読んだファイル (cell 15 から、主プロセスと枠の runner) を記録してから assert\n"
            "# 正の対照: 自前の ranker・Q 4 本・fe_D が読まれて sha256 が一致 (記録が配線切れなら落ちる) / Ahmed の ranker・full1・fe_A・fe_B・v3 の重みは名前でも sha256 でも 0 件\n"
            "_P102_ON[0] = False\n"
            f"_FORBID102 = {forbid_sha!r}\n"
            f"_QSHA102 = {q_sha!r}\n"
            "_rl102 = json.load(open('/kaggle/working/p102p_runner_loaded.json')) if os.path.exists('/kaggle/working/p102p_runner_loaded.json') else None\n"
            "_W102 = ('.pt', '.pth', '.pkl', '.ckpt', '.npz', '.bin', '.safetensors', '.onnx')\n"
            "def _ld102(paths):\n"
            "    return {p: (sha256(p) if p.endswith(_W102) and os.path.isfile(p) else None) for p in paths}\n"
            "_LM102 = _ld102(list(_P102_LOADED))\n"
            "_LR102 = _ld102(_rl102['loaded']) if _rl102 else {}\n"
            "_bad102L = []\n"
            "_allsha = {}\n"
            "for _who, _L in (('main', _LM102), ('runner', _LR102)):\n"
            "    for _p, _h in _L.items():\n"
            "        _bn = os.path.basename(_p)\n"
            "        if _bn in _FORBID102 or (_h is not None and _h in _FORBID102.values()):\n"
            "            _bad102L.append(f'{_who} が Ahmed の重みを読んだ: {_p}')\n"
            "        if _h is not None:\n"
            "            _allsha.setdefault(_who, []).append((_bn, _h[:16]))\n"
            "_hm = {os.path.basename(p): h for p, h in _LM102.items() if h}\n"
            "_hr = {os.path.basename(p): h for p, h in _LR102.items() if h}\n"
            f"if _hm.get({OWN_NAME!r}) != P102P_OWN_SHA or P102P_MAN['sha256'].get({OWN_NAME!r}) != P102P_OWN_SHA:\n"
            "    _bad102L.append('自前の ranker が LOADED に無いか MANIFEST と違う')\n"
            "for _f, _h in _QSHA102.items():\n"
            "    if _hm.get(_f) != _h or P102P_MAN['sha256'].get(_f) != _h:\n"
            "        _bad102L.append(f'Q の {_f} が主プロセスの LOADED に無いか sha256 が違う')\n"
            "    if _hr.get(_f) != _h:\n"
            "        _bad102L.append(f'Q の {_f} が枠の runner の LOADED に無いか sha256 が違う')\n"
            f"if _hm.get('fe_D.pt') != {FE_D_SHA!r}:\n"
            "    _bad102L.append('fe_D (測る版の範囲で Ahmed のまま) が LOADED に無い')\n"
            "if _rl102 is None or _rl102.get('bank_ab_loaded') is not False:\n"
            "    _bad102L.append(f'枠の runner の LOADED が無いか AB を読んだ: {_rl102 and _rl102.get(\"bank_ab_loaded\")}')\n"
            "P102L = dict(n_main=len(_LM102), n_runner=len(_LR102), weights=_allsha, bad=_bad102L)\n"
            "json.dump(dict(P102L, main=_LM102, runner=_LR102), open('p102p_loaded.json', 'w'), indent=1)\n"
            "for _who, _w in _allsha.items():\n"
            "    for _bn, _h in _w:\n"
            "        print(f'[p102p] LOADED {_who} {_bn} {_h}', flush=True)\n"
            "print('[p102p] LOADED_FAIL' if _bad102L else '[p102p] LOADED_OK', _bad102L, flush=True)\n"
            "if _bad102L and os.path.exists('submission.csv'):\n"
            "    os.remove('submission.csv')\n"
            "assert not _bad102L, _bad102L\n")


C12_OLD = "    _pd84 = os.path.dirname(_pf84[0])\n"
C12_NEW = ("    _pd84 = os.path.dirname(_pf84[0])\n"
           "    P84['pcl_private_copy'] = os.path.basename(_pd84) == 'casmi26-pcl' and 'franciscoangulo' not in _pf84[0]   # [PROP-102p] private の写し\n"
           "    if not P84['pcl_private_copy']:\n"
           "        _bad84.append(f'PCL が private の写し (kanekotakafumi/casmi26-pcl) でない: {_pf84[0]}')\n")
C42_OLD = "if not _H['fp_bank_full1']: _bad.append('engine1 の FP bank が fpnet_0 に fallback')\n"
C42_NEW = ("if _H['fp_bank_full1'] or P102P.get('bank') != 'Q': _bad.append('[p102p] engine1 の FP bank が Q でない (full1 を読んだ)')   # [PROP-102p 置換]\n")
MD_OLD = "Engine 2 also reads `franciscoangulo/casmi26-pubchemlite-cc0-candidate-fingerprints`"
MD_NEW = "Engine 2 also reads `kanekotakafumi/casmi26-pcl`, a private copy (files identical by sha256) of `franciscoangulo/casmi26-pubchemlite-cc0-candidate-fingerprints`"


def build_ds():
    os.makedirs(DS, exist_ok=True)
    for f in os.listdir(DS):   # v2: 新しい版はこの dir の中身で置き換わる。v1 の p102_own_d.pkl (= p100/rankers/own_d.pkl の写し) は外す
        if f not in (OWN_NAME, 'MANIFEST.json', 'dataset-metadata.json'):
            os.remove(os.path.join(DS, f))
    dst = os.path.join(DS, OWN_NAME)
    if not os.path.exists(dst):
        shutil.copy(OWN_PKL, dst)
    own_sha = fsha(dst)
    assert own_sha == fsha(OWN_PKL)
    man = dict(prop='PROP-102 (LB probe after stage 0, v2: ENS4-fixed ranker own_d_fix)', sha256={OWN_NAME: own_sha, **P2.Q_SHA},
               files={OWN_NAME: 'this dataset', **{f: 'kanekotakafumi/casmi26-p096-q' for f in P2.Q_SHA}},
               sources={OWN_NAME: 'self-trained LightGBM lambdarank (4 seeds, 160 features, 500 rounds) on our own simulated ranking rows '
                                  '(scripts/p102_fix.py arm own_d_fix = scripts/p100_train.py params on rows from scripts/p100_rows.py --fp own with the '
                                  'four ensemble columns recomputed by scripts/p102_dcol.py feD_fix; competition train data only)',
                        'fp_*_q_*.pt': 'self-trained FPNet Q (PROP-096), competition train data only, in kanekotakafumi/casmi26-p096-q'})
    json.dump(man, open(os.path.join(DS, 'MANIFEST.json'), 'w'), indent=1, ensure_ascii=False)
    json.dump(dict(title='casmi26-p102p-own', id=DS_ID, licenses=[dict(name='other')],
                   description='PROP-102: self-trained engine-1 ranker (own_d_fix) trained only on competition train data. No third-party weights.'),
              open(os.path.join(DS, 'dataset-metadata.json'), 'w'), indent=1)
    return own_sha, fsha(os.path.join(DS, 'MANIFEST.json'))


def main():
    own_sha, man_sha = build_ds()
    nbp = os.path.join(BASE, 'casmi26-p097.ipynb')
    assert fsha(nbp) == BASE_SHA, '土台の NB が p097 v2 でない'
    nb = json.load(open(nbp)); md = json.load(open(os.path.join(BASE, 'kernel-metadata.json')))
    cells = nb['cells']; srcs = [''.join(c['source']) if isinstance(c['source'], list) else c['source'] for c in cells]
    kinds = [c['cell_type'] for c in cells]
    assert len(cells) == 43

    def one(head, kind='code'):
        i = [k for k, s in enumerate(srcs) if kinds[k] == kind and s.startswith(head)]
        assert len(i) == 1, (head, i)
        return i[0]
    i3, i8, i12 = one('# CASMI26 v4n'), one('V17_PATCH = '), one('# [PROP-084 追加] PubChemLite')
    i15, i17 = one('# v1 engine exactly'), one('# all molecules -> base lists')
    i23, i24, i25 = one('# [PROP-033 置換 A+p4'), one('# [PROP-033 追加] arm A+p4'), one('# [PROP-070 追加] 昇格の条件 rel > 150 の健全性')
    i33, i42 = one('# [PROP-097 追加] N1 challenger の健全性'), one('# [PROP-026 追加] 段の健全性')
    imd = one('# [PROP-084 追加] PubChemLite attribution', 'markdown')
    new = {}
    new[i3] = rep(srcs[i3], 'LIB_TAU, REL_TH = 0.9, 600.0\n',
                  f'LIB_TAU, REL_TH = 0.9, {P2.TAU600!r}   # [PROP-102 置換] REL_TH 600 → τ′_600 (Q の z の分布で p095-prereg の規則、p102-rule)\n', 'c3')
    new[i8], pubfp_src = c8_new(srcs[i8])
    new[i12] = rep(srcs[i12], C12_OLD, C12_NEW, 'c12')
    new[i15] = c15_new(srcs[i15], own_sha, man_sha)
    new[i17] = rep(srcs[i17], C17_OLD, C17_NEW, 'c17')
    for i, n_exp in ((i23, 1), (i24, 3), (i25, 1)):
        s = srcs[i]
        k = s.count('(rel > 150.0)') + s.count('_rel > 150.0') + s.count('_REL70_NEW, _REL70_OLD = 150.0')
        assert k == n_exp, (i, k, n_exp)
        s = s.replace('(rel > 150.0)', f'(rel > {P2.TAU150})').replace('_rel > 150.0', f'_rel > {P2.TAU150}') \
             .replace('_REL70_NEW, _REL70_OLD = 150.0', f'_REL70_NEW, _REL70_OLD = {P2.TAU150}')
        new[i] = s + f'\n# [PROP-102 置換] 昇格の閾値 rel > 150.0 → τ′_150 {P2.TAU150} (Q の z の分布で p095-prereg の規則、ledger p102-rule)\n'
    new[i42] = rep(srcs[i42], C42_OLD, C42_NEW, 'c42')
    new[imd] = rep(srcs[imd], MD_OLD, MD_NEW, 'md pcl')
    forbid = {bn: fsha(os.path.join(AS, rel)) for bn, rel in FORBID.items()}
    assert FE_D_SHA not in forbid.values() and not set(forbid.values()) & set(P2.Q_SHA.values()) and own_sha not in forbid.values()
    LOADED = loaded_cell(forbid, P2.Q_SHA)
    for i, s in list(new.items()) + [(-1, E1_HEALTH), (-2, HEALTH_Q), (-3, LOADED)]:
        if i < 0 or kinds[i] == 'code':
            compile(s, f'cell{i}', 'exec')
    out = []
    for i in range(len(srcs)):
        if i in new:
            out.append(code_cell(new[i]) if kinds[i] == 'code' else dict(cells[i], source=new[i]))
        else:
            out.append(cells[i])
        if i == i17:
            out.append(code_cell(E1_HEALTH))
        if i == i33:
            out.append(code_cell(HEALTH_Q)); out.append(code_cell(LOADED))
    assert len(out) == 46
    nb['cells'] = out
    os.makedirs(OUTD, exist_ok=True)
    json.dump(nb, open(os.path.join(OUTD, NBNAME), 'w'), indent=1, ensure_ascii=False)
    ds = list(md['dataset_sources'])
    assert PCL_PUBLIC in ds and md['enable_gpu'] is False and md['enable_internet'] is False
    ds = [PCL_PRIVATE if d == PCL_PUBLIC else d for d in ds] + [P2.Q_DS, DS_ID]
    md.update(id=f'kanekotakafumi/{SLUG}', title=SLUG, code_file=NBNAME, enable_gpu=False, dataset_sources=ds)
    json.dump(md, open(os.path.join(OUTD, 'kernel-metadata.json'), 'w'), indent=1)
    unchanged = [i for i in range(len(srcs)) if i not in new]
    info = dict(arm='測る版の engine 1 (Q + own_d_fix、fe_D・表は Ahmed) + 枠 Q (AB を読まない)・τ′_Q + PCL private', slug=SLUG, base='casmi26-p097-src v2',
                base_nb_sha256=BASE_SHA, changed={f'cell{i}': sha(s) for i, s in new.items()},
                added=dict(e1_health=sha(E1_HEALTH), health_q=sha(HEALTH_Q), loaded=sha(LOADED)),
                unchanged_cells=unchanged, unchanged_sha={str(i): sha(srcs[i]) for i in unchanged},
                pos=dict(c3=i3, c8=i8, c12=i12, c15=i15, c17=i17, c23=i23, c24=i24, c25=i25, c33=i33, c42=i42, md=imd),
                own_d_sha256=own_sha, manifest_sha256=man_sha, q_sha256=P2.Q_SHA, forbid_sha256=forbid, fe_d_sha256=FE_D_SHA,
                pubfp_sha256=sha(pubfp_src), tau150=P2.TAU150, tau600=P2.TAU600, n_cells=len(out),
                nb_sha256=fsha(os.path.join(OUTD, NBNAME)), dataset_sources=ds, docker_image=md.get('docker_image'))
    json.dump(info, open(os.path.join(OUTD, 'nb_build.json'), 'w'), indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in info.items() if k not in ('unchanged_sha', 'forbid_sha256')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
