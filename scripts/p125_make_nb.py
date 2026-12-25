"""PROP-125 段 2: PROP-121 の NB (casmi26-p121-src、sha 95a99361 = α_d NB、LB 0.393) に C (β′・δ のまとめた C) を挿す (push はしない)。

挿すもの (序数は p121 の NB の 0 始まりの cell 番号。上流・A・α_d・GL/ICE・v5 の下流の source は変えない、§2.2):
  cell 17 (base lists) : pop の並べ替えの前の ranker の点を退避し、並べ替えと同じ順で E1RAW125 に残す (K1、list は変えない)
  load のセル          : 19 (A) の後。P125_ARM・casmi26-p125-c の MANIFEST (sha を NB に固定)・全ファイルの sha・c125・重み 16 本 (S5 はここで発火)
  LOADED (38)          : _DS103 に casmi26-p125-c、重み 16 本が LOADED にあり sha256 が MANIFEST と一致する正の対照
  add のセル           : 45 (rank2 の健全性 = submission.csv を書く) の後。集合の全候補へ GL・ICE (上限つき、rules_add2)・frag
  C のセル             : add の後・46 (stereo 除去) の前 (R6)。C の表 → 2 腕の list → P125_ARM の腕で submission.csv を置き換え (off は置き換えない)
  健全性のセル         : 47 (p121 の健全性) の後・48 (c33) の前。記録してから assert (分布型の線は experiments/evidence/p125-smoke/lines.json、無ければ記録だけ)
  kernel-metadata      : 2 本 (casmi26-p125b-src = P125_ARM 既定 bp_allow、casmi26-p125d-src = c_rel)、dataset_sources に casmi26-p125-c
出力: data/processed/kaggle_push/casmi26-p125{b,d}-src/{casmi26-p125{b,d}.ipynb,kernel-metadata.json}、
      evidence experiments/evidence/p125-smoke/make_nb.json・nb_diff.txt (b の NB と p121 の差。d は既定の腕の 1 行だけ違う)
usage: scripts/run_limited.sh --cores 1 .venv/bin/python scripts/p125_make_nb.py
"""
import difflib, hashlib, json
from pathlib import Path

WT = Path(__file__).resolve().parent.parent
MAIN = (WT / 'data').resolve()
KP = MAIN / 'processed/kaggle_push'
BASE = KP / 'casmi26-p121-src/casmi26-p121.ipynb'
BASE_SHA = '95a99361'
EV = WT / 'experiments/evidence/p125-smoke'
TAG = '[PROP-125]'
H_L = f'# {TAG} C の Dataset と腕'
H_ADD = f'# {TAG} 集合の全候補へ GL・ICE・frag を足す'
H_C = f'# {TAG} C の表と 2 腕の list'
H_H = f'# {TAG} C の健全性'
KERNELS = {'b': ('bp_allow', 'casmi26-p125b-src', 'casmi26-p125b.ipynb'), 'd': ('c_rel', 'casmi26-p125d-src', 'casmi26-p125d.ipynb')}

# ---------------------------------------------------------------- cell 17 の退避 (K1)
E1_EDITS = [
    ("BASE, n_err = {}, 0\n", "BASE, n_err = {}, 0\nE1RAW125 = {}   # [PROP-125] K1: pop の並べ替えの前の ranker の点 (並べ替えと同じ順、list は変えない)\n"),
    ("    if POOLPOP_MU > 0 and len(scs) > 1:", "    _e1r125 = list(scs)   # [PROP-125]\n    if POOLPOP_MU > 0 and len(scs) > 1:"),
    ("            smis = [smis[i] for i in o_]; keys = [keys[i] for i in o_]; scs = [float(f_[i]) for i in o_]\n",
     "            _e1r125 = [_e1r125[i] for i in o_]   # [PROP-125]\n            smis = [smis[i] for i in o_]; keys = [keys[i] for i in o_]; scs = [float(f_[i]) for i in o_]\n"),
    ("    BASE[mid] = (smis, keys, lib_max, scs, forms)\n",
     "    BASE[mid] = (smis, keys, lib_max, scs, forms)\n    E1RAW125[str(mid)] = (list(smis), _e1r125)   # [PROP-125]\n"),
]

CELL_L = H_L + ''' — A のセルの後・ICE/GL の前。重み 16 本・c125 の sha を MANIFEST と NB の固定値で照合する (S5 の fault はここで発火)
import lightgbm as _lgb125
P125_ARM = os.environ.get('P125_ARM', '__ARM__')   # kernel b = bp_allow (β′)、kernel d = c_rel (δ)。off = C の表は作り submission は α_d のまま (S4)
assert P125_ARM in ('bp_allow', 'c_rel', 'off'), f'[p125] P125_ARM が不正 {P125_ARM}'
assert not P121_HIDDEN or P125_ARM in ('bp_allow', 'c_rel'), f'[p125] hidden で P125_ARM が腕でない ({P125_ARM})'
assert P121_MODE == 'alpha_d', f'[p125] C は α_d の上流の上に作る (P121_MODE {P121_MODE})'
P125_CAP_TEST = os.environ.get('P125_CAP_TEST') == '1'   # 上限の逃げ道の配線検査 (rules_add2 fallback_test)、hidden では立てない
assert not (P121_HIDDEN and P125_CAP_TEST), '[p125] hidden で P125_CAP_TEST'
P125_GL_CAP, P125_ICE_CAP = (1.0, 1.0) if P125_CAP_TEST else (2000.0, 2700.0)   # 走らせる機械の壁時計の秒 (hidden = T4)
P125_DIR = os.path.dirname(find('casmi26-p125-c/MANIFEST.json'))
P125_MAN = json.load(open(os.path.join(P125_DIR, 'MANIFEST.json')))
P125_MAN_SHA = '__P125_MAN_SHA__'   # NB を Dataset の版に縛る
assert sha256(os.path.join(P125_DIR, 'MANIFEST.json')) == P125_MAN_SHA, ('[p125] casmi26-p125-c の MANIFEST の版が NB と違う', sha256(os.path.join(P125_DIR, 'MANIFEST.json'))[:12])
_bad125m = [f for f, h in sorted(P125_MAN['files'].items()) if not os.path.isfile(os.path.join(P125_DIR, f)) or sha256(os.path.join(P125_DIR, f)) != h]
assert not _bad125m and len(P125_MAN['files']) == P125_MAN['n_files'] and len(P125_MAN['models']) == 16, ('[p125] casmi26-p125-c のファイルが MANIFEST と違う', _bad125m)
_dwb125 = sys.dont_write_bytecode; sys.dont_write_bytecode = True
sys.path.insert(0, P125_DIR)
import c125 as _c125
from c125 import feat as _CF125, nbio as _CN125
sys.path.remove(P125_DIR); sys.dont_write_bytecode = _dwb125
assert _c125.VERSION == P125_MAN['c125_version'], (_c125.VERSION, P125_MAN['c125_version'])
assert os.path.realpath(_CF125.__file__).startswith(os.path.realpath(P125_DIR) + os.sep), ('[p125] c125 が Dataset の外から読まれた', _CF125.__file__)
P125_B = {_a: [_lgb125.Booster(model_file=os.path.join(P125_DIR, 'models', f'{_a}_s{_s}.txt')) for _s in _CF125.SEEDS] for _a in _CF125.ARMS}
_CF125.check_boosters(P125_B)
P125 = dict(arm=P125_ARM, hidden=P121_HIDDEN, cap_test=P125_CAP_TEST, cap=dict(GL=P125_GL_CAP, ICE=P125_ICE_CAP), man_sha=P125_MAN_SHA[:16],
            lightgbm=_lgb125.__version__, c125=_c125.VERSION, n_models=sum(map(len, P125_B.values())))
json.dump(P125, open('p125_health.json', 'w'), indent=1, default=str)
print('[p125] LOAD', json.dumps(P125, default=str), flush=True)
'''

CELL_ADD = H_ADD + ''' — rank2 の健全性 (submission.csv を書く) の後・stereo 除去の前 (rules_add2 add_cell)。off でも走らせる (時間を揃える)。
# 適用分子 = gl_out.json・ice_out.json に有限の点が 1 本以上ある分子 (判定の lane_saved と同じ)。その集合の候補で点の無い (分子, key) にだけ足す。
# GL・ICE の runner には上限 (budget_s) を渡し、止まった分子は C の list を使わず α_d の list のまま (rules_add2 cap)
# [rules_add5 P2] runner の status が ok 以外 (budget・error・bad_input・no_meta・no_status) は、頼んだ分子のうち足しの点が 1 本も有限でない分子を
# α_d に戻す (capped と同じ扱い)。配線型 (submission を消す) はこのセルの Python の例外 (status が exception で始まる) だけ。
# [rules_add5 R7] frag の 1 分子の例外はその分子を α_d に戻す。(GL・ICE・frag で α_d に戻した分子) / (C を使う分子) > 0.2 は健全性で止める
import threading as _th125
T125 = time.time()
P125_W = os.path.abspath('p125'); os.makedirs(P125_W, exist_ok=True)
_m0125 = _mem121(os.getpid())
_mpk125 = dict(before=_m0125[0], peak=_m0125[0], anon_before=_m0125[1], anon_peak=_m0125[1], run=True)
def _msamp125():
    while _mpk125['run']:
        _mq125 = _mem121(os.getpid())
        _mpk125['peak'] = max(_mpk125['peak'], _mq125[0]); _mpk125['anon_peak'] = max(_mpk125['anon_peak'], _mq125[1]); time.sleep(2)
_mt125 = _th125.Thread(target=_msamp125, daemon=True); _mt125.start()
_MK125 = {}   # [rules_add4 R1] smiles → NB の key の写像 (p125/mk_nb.json に書き出す)
def _mk125(s):   # NB の key (cell 32、rules_add1 mkey)
    if s not in _MK125:
        _MK125[s] = canonicalize_smiles_to_ik14(s)
    return _MK125[s]
P125_S = _CF125.load_set(P121_A, _mk125)
def _rj125(p):   # [rules_add4 m2] 本体の GL/ICE は走っている前提 (無ければ止まる)
    assert os.path.exists(p), ('[p125] 本体の出力が無い', p)
    return json.load(open(p))
_GLd125 = _rj125('/kaggle/working/gl_work/gl_out.json')
_ICEd125 = _rj125('/kaggle/working/ice_work/ice_out.json')
P125_APP = dict(gl=_CN125.app_mols(_GLd125), ice=_CN125.app_mols(_ICEd125))
_need125 = dict(gl=_CN125.need_adds(P125_S, _GLd125, P125_APP['gl'], _mk125), ice=_CN125.need_adds(P125_S, _ICEd125, P125_APP['ice'], _mk125))
_te125 = te.copy(); _te125['molecule_id'] = _te125.molecule_id.astype(str)
_add125, _st125, _sec125 = {}, {}, {}
for _k125 in ('ice', 'gl'):
    _req125 = _need125[_k125]; _t0 = time.time(); _out125, _s125 = {}, 'ok'
    if _req125:
        try:
            gc.collect(); torch.cuda.empty_cache()
            _it125 = ice_fuse.build_ice_input(_te125[_te125.molecule_id.isin(set(_req125))], _req125)
            if _k125 == 'gl':
                _it125 = [dict(it, spectra=[s for s in it['spectra'] if s.get('adduct') == '[M+H]+']) for it in _it125]
                _it125 = [it for it in _it125 if it['spectra']]
                _out125 = gl_fuse.run_gl(GL_PKG, _it125, workdir=os.path.join(P125_W, 'gl_add'), device='cuda', budget_s=P125_GL_CAP,
                                         site='/kaggle/working/ice_site', wheels=os.path.join(ICE_PKG, 'wheels'))
                _mf125 = os.path.join(P125_W, 'gl_add/gl_out.json.meta.json')
            else:
                _it125 = [it for it in _it125 if it['spectra']]
                _out125 = ice_fuse.run_ice(ICE_PKG, _it125, workdir=os.path.join(P125_W, 'ice_add'), device='cuda', budget_s=P125_ICE_CAP,
                                           site='/kaggle/working/ice_site')
                _mf125 = os.path.join(P125_W, 'ice_add/ice_out.json.meta.json')
            _s125 = json.load(open(_mf125)).get('status', 'no_status') if os.path.exists(_mf125) else 'no_meta'
        except Exception as _e125:
            _out125, _s125 = {}, f'exception {_e125!r}'[:300]
    _add125[_k125], _st125[_k125], _sec125[_k125] = (_out125 or {}), _s125, round(time.time() - _t0, 1)
    print(f'[p125] ADD {_k125} req mols {len(_req125)} cands {sum(map(len, _req125.values()))} status {_s125} {_sec125[_k125]}s', flush=True)
P125_CAPPED = {_k: sorted(_CN125.capped(_need125[_k], _add125[_k], _st125[_k])) if not str(_st125[_k]).startswith('exception') else []
               for _k in ('gl', 'ice')}   # [rules_add5 P2] 例外は配線型 (健全性で止める) なので α_d に戻さない
# frag: cell 29 (fraggap) と同じ条件 (gl_of も ICE の not None も無い分子) で、集合の候補を p120_frag と同じ規則で作り直す
def _cov125(m):
    _i = ICE_SCORES.get(m, {}) if isinstance(ICE_SCORES, dict) else {}
    return bool(gl_of(m)) or any(_CF125.fin(v) for v in (_i or {}).values())   # [rules_add4 m4] ICE は有限で見る
_unc125 = {m for m in P125_S.molecule_id.unique() if not _cov125(m)}
_ftk125 = _CN125.frag_tasks(P125_S, _unc125, _te125)
_t0 = time.time(); P125_FRAG, _ffail125 = {}, []
if _ftk125:
    if '/kaggle/working' not in sys.path:
        sys.path.insert(0, '/kaggle/working')
    import frag_rescore as _fr125
    _fc125 = _fcache if '_fcache' in globals() else {}
    for _m, _sp, _c in _ftk125:
        try:
            _sc = _fr125.score_molecule(_sp, _c, cache=_fc125)
            P125_FRAG[_m] = {s: float(v) for s, v in zip(_c, _sc) if v is not None}
        except Exception as _e125:
            _ffail125.append((_m, repr(_e125)[:200]))
_sec125['frag'] = round(time.time() - _t0, 1)
P125_CAPPED['frag'] = sorted({str(_m) for _m, _ in _ffail125})   # [rules_add5 R7]
P125_FB125 = set(P125_CAPPED['gl']) | set(P125_CAPPED['ice']) | set(P125_CAPPED['frag'])   # α_d に戻す分子の全件
P125['add'] = dict(need={k: dict(mols=len(v), cands=sum(map(len, v.values()))) for k, v in _need125.items()},
                   app={k: len(v) for k, v in P125_APP.items()}, status=_st125, secs=_sec125,
                   scored={k: sum(1 for m, cs in _need125[k].items() for c in cs if _CF125.fin((_add125[k].get(m) or {}).get(c))) for k in _need125},
                   capped={k: len(v) for k, v in P125_CAPPED.items()}, capped_mols=sorted(P125_FB125)[:50], capped_n=len(P125_FB125),
                   frag=dict(uncovered=len(_unc125), tasks=len(_ftk125), scored_mols=len(P125_FRAG), fail=len(_ffail125), fail_ex=_ffail125[:5]))
json.dump(dict(gl=_add125['gl'], ice=_add125['ice'], frag=P125_FRAG), open(os.path.join(P125_W, 'adds.json'), 'w'))
json.dump(P125_CAPPED, open(os.path.join(P125_W, 'capped.json'), 'w'))   # [rules_add4 m1] 全件 ([rules_add5] gl・ice・frag)
P125['secs_add'] = round(time.time() - T125, 1)
json.dump(P125, open('p125_health.json', 'w'), indent=1, default=str)
print('[p125] ADD', json.dumps(P125['add'], default=str), flush=True)
'''

CELL_C = H_C + ''' — add の後・stereo 除去の前 (R6)。c125.feat.build (p120_feat の式 + p123_fit.rel) → 8 seed の点の平均 → c125.feat.order。
# A を作れない分子・C の表に居ない分子・上限で止まった分子は α_d の list のまま。集合が 25 本に満たない分子は α_d の list で埋める (rules.json aggregate)
import shutil as _sh125
T125c = time.time()
_pop125 = _CN125.PcPop(PC_DIR, os.environ['CASMI_POP_DIR'])
_pc5125 = json.load(open('/kaggle/working/pc_lists_v5.json'))   # A のセルが α_d の変換の前に退避した v5 の PC の list (K4)
_P125pc, _pcmiss125 = _CF125.pc_long(_pc5125, _pop125, _mk125)
_pctot125 = sum(len(list((p or {}).get('pc') or [])[:25]) for p in _pc5125.values())   # [rules_add4 m5] 割合の分母
_GL125 = _CF125.merge_first(_GLd125, _add125['gl']); _ICE125 = _CF125.merge_first(_ICEd125, _add125['ice'])
P125_F = _CF125.build(P125_S, _CF125.long_scores(_GL125, 'gl', _mk125), _CF125.long_scores(_ICE125, 'ice', _mk125),
                      _CF125.long_scores(P125_FRAG, 'frag', _mk125), _CF125.e1_long(E1RAW125, _mk125), _P125pc)
P125_WIRE = _CF125.wiring_check(P125_F)
for _a in _CF125.ARMS:
    P125_F['p_' + _a] = _CF125.predict_agg(P125_B[_a], P125_F, _CF125.ARMS[_a])
_sh125.copyfile('submission.csv', os.path.join(P125_W, 'submission_alpha_d.csv'))
_fsa125 = pd.read_csv('submission.csv')
_alp125 = {str(m): [x for x in str(s).split(';') if x] for m, s in zip(_fsa125.molecule_id, _fsa125.smiles.fillna(''))}
_capm125 = P125_FB125   # [rules_add5 P2・R7] 上限・runner の error・no_meta・frag の例外で α_d に戻す分子
P125_LISTS, _why125, P125_CUSED = {}, {}, {}
for _a in _CF125.ARMS:
    _L = _CF125.order(P125_F, P125_F['p_' + _a].values)
    _out, _w = {}, dict(c=0, capped=0, not_in_c=0, filled_mols=0, filled_rows=0)
    for _m in _alp125:
        if _m in _capm125:
            _out[_m] = list(_alp125[_m]); _w['capped'] += 1
        elif not _L.get(_m):
            _out[_m] = list(_alp125[_m]); _w['not_in_c'] += 1
        else:
            _out[_m], _nf = _CF125.fill_short(_L[_m], _alp125[_m], _mk125)
            _w['c'] += 1; _w['filled_mols'] += int(_nf > 0); _w['filled_rows'] += _nf
            P125_CUSED.setdefault(_a, set()).add(_m)
    P125_LISTS[_a], _why125[_a] = _out, _w
json.dump(P125_LISTS, open(os.path.join(P125_W, 'lists.json'), 'w'))
json.dump({str(k): v for k, v in E1RAW125.items()}, open(os.path.join(P125_W, 'e1raw.json'), 'w'))   # [rules_add4 R1] 同じ run の作り直し用
json.dump(_MK125, open(os.path.join(P125_W, 'mk_nb.json'), 'w'))
_keep125 = ['molecule_id', 'key', 'mkey', 'smiles', 'formula', 'gl', 'ice', 'frag'] + _CF125.F_ALLOW + \\
    [c for c in _CF125.F_REL if c not in _CF125.F_ALLOW] + ['p_' + a for a in _CF125.ARMS]
P125_F[_keep125].to_parquet(os.path.join(P125_W, 'ctab.parquet'), index=False)
# <cov125> [rules_add6 B1] 被覆は C の list を使う分子の行だけで数える (α_d に戻した P125_FB125 の行は足しの点が無くて当然なので除く)
def _cov_count125(F, app, fb):
    _mid = F.molecule_id.astype(str)
    _keep = ~_mid.isin({str(m) for m in fb})
    _g = _mid.isin({str(m) for m in app['gl']}) & _keep
    _i = _mid.isin({str(m) for m in app['ice']}) & _keep
    return dict(gl_app_rows=int(_g.sum()), gl_app_rows_with_pt=int((_g & F.gl.notna()).sum()),
                ice_app_rows=int(_i.sum()), ice_app_rows_with_pt=int((_i & F.ice.notna()).sum()),
                fb_rows_excluded=int((~_keep).sum()))
# </cov125>
_diff125 = sum(1 for _m in _alp125 if P125_LISTS['bp_allow'][_m] != P125_LISTS['c_rel'][_m])
if P125_ARM != 'off':
    pd.DataFrame([(m, ';'.join(P125_LISTS[P125_ARM][str(m)])) for m in _fsa125.molecule_id], columns=['molecule_id', 'smiles']).to_csv('submission.csv', index=False)
_mpk125['run'] = False; _mt125.join()
P125.update(rows=int(len(P125_F)), mols=int(P125_F.molecule_id.nunique()), pc_window_miss=_pcmiss125, pc_rows_total=_pctot125, wiring=P125_WIRE, why=_why125,
            nosmiles_rows=_CF125.n_nosmiles(P125_F), mk_nb_n=len(_MK125),
            arms_differ_mols=_diff125, replaced=P125_ARM != 'off', secs_c=round(time.time() - T125c, 1), secs_total=round(time.time() - T125, 1),
            mem_gb=dict(before=round(_mpk125['before'], 2), peak=round(_mpk125['peak'], 2), anon_before=round(_mpk125['anon_before'], 2),
                        anon_peak=round(_mpk125['anon_peak'], 2)),
            cov=_cov_count125(P125_F, P125_APP, P125_FB125),
            flat_mols={a: int(P125_F.groupby('molecule_id')['p_' + a].agg(lambda x: len(x) > 1 and x.nunique() == 1).sum()) for a in _CF125.ARMS},
            multi_mols=int((P125_F.groupby('molecule_id').size() > 1).sum()))
_elig125 = {m for m in _alp125 if m in _capm125 or _L.get(m)}   # C を使う分子 (α_d に戻さなければ C の list を使った分子)。_L は最後の腕、集合は腕で同じ
P125['fallback'] = dict(n=len(_capm125 & _elig125), eligible=len(_elig125), frac=len(_capm125 & _elig125) / max(len(_elig125), 1),
                        by={k: len(set(v) & _elig125) for k, v in P125_CAPPED.items()}, status=P125['add']['status'])
json.dump(P125, open('p125_health.json', 'w'), indent=1, default=str)
print('[p125] C', json.dumps({k: P125[k] for k in ('rows', 'mols', 'why', 'fallback', 'arms_differ_mols', 'replaced', 'secs_c', 'mem_gb', 'cov', 'flat_mols')}, default=str), flush=True)
'''

CELL_H = H_H + ''' — 記録してから assert (落ちるときは submission.csv を消す)。採点の経路は変えない (rules.json health_cell)
P125_LINES = __LINES__   # 分布型の線 (experiments/evidence/p125-smoke/lines.json、由来は p125-smoke)。None は記録だけ
T125h = time.time()
_bad125 = []
_te125s = set(te.molecule_id.astype(str))
_samp125 = set(pd.read_csv(os.path.join(COMP, 'sample_submission.csv')).molecule_id.astype(str))   # [rules_add5] submission は sample の分子で書かれる (visible は test 12 ⊂ sample 400、hidden は cell 24 が sample == test を assert)
_LK125 = ('cov_miss_gl', 'cov_miss_ice', 'flat_frac', 'pc_window_miss')   # [rules_add8 R11] 焼く線は 4 つ (pc_window_miss も lines.json の線)
_fs125 = pd.read_csv('submission.csv') if os.path.exists('submission.csv') else None
_empty125 = int(_fs125.smiles.fillna('').map(lambda s: len([x for x in s.split(';') if x]) == 0).sum()) if _fs125 is not None else -1
_sec125h = {}
for _k, _f in (('ICE', 'ice_work/ice_out.json.meta.json'), ('GL', 'gl_work/gl_out.json.meta.json'), ('GL2', 'gl_work2/gl_out.json.meta.json'),
               ('ICE_add', 'p125/ice_add/ice_out.json.meta.json'), ('GL_add', 'p125/gl_add/gl_out.json.meta.json')):
    try:
        _sec125h[_k] = float(json.load(open(f'/kaggle/working/{_f}')).get('seconds'))
    except Exception:
        _sec125h[_k] = None
_bud125 = dict(ICE=float(ICE_BUDGET), GL=float(GL_BUDGET), GL2=1200.0)
_ratio125 = dict(ICE=(_sec125h['ICE'] or 0) / _bud125['ICE'], GL=(_sec125h['GL'] or 0) / _bud125['GL'], GL2=(_sec125h['GL2'] or 0) / _bud125['GL2'])   # [rules_add4 B1 (a)] 本体だけ
_ratio_all125 = dict(ICE=((_sec125h['ICE'] or 0) + (_sec125h['ICE_add'] or 0)) / _bud125['ICE'], GL=((_sec125h['GL'] or 0) + (_sec125h['GL_add'] or 0)) / _bud125['GL'])   # 記述
# [rules_add4 R5] 最終の list (stereo 除去の後) の NB の key の重複: C の list を使った分子は 0 が配線型、α_d のままの分子は記録だけ
_dup125 = {}
_t0dup125 = time.time()
if _fs125 is not None:
    for _m, _s in zip(_fs125.molecule_id.astype(str), _fs125.smiles.fillna('')):
        _ks = [_mk125(x) for x in _s.split(';') if x]
        _ks = [k for k in _ks if k is not None]
        if len(_ks) != len(set(_ks)):
            _dup125[_m] = len(_ks) - len(set(_ks))
_cu125 = P125_CUSED.get(P125_ARM, set()) if P125_ARM != 'off' else set()
_dupc125 = {m: v for m, v in _dup125.items() if m in _cu125}
_secdup125 = round(time.time() - _t0dup125, 1)   # [rules_add5 R8] worst_T の再計算に入れる
_pcfr125 = P125['pc_window_miss'] / max(P125['pc_rows_total'], 1)
_n125 = max(len(_te125s), 1)
_cv125 = P125['cov']
_gfr125 = 1 - _cv125['gl_app_rows_with_pt'] / max(_cv125['gl_app_rows'], 1)
_ifr125 = 1 - _cv125['ice_app_rows_with_pt'] / max(_cv125['ice_app_rows'], 1)
_flat125 = max(P125['flat_mols'].values()) / max(P125['multi_mols'], 1)
P125.update(empty_lists=_empty125, sim_secs=_sec125h, sim_budget=_bud125, sim_ratio=_ratio125, sim_ratio_with_add=_ratio_all125, n_te=len(_te125s),
            cov_miss_frac=dict(gl=_gfr125, ice=_ifr125), flat_frac=_flat125, lines=P125_LINES, dup_key=dict(c_mols=len(_dupc125), alpha_mols=len(_dup125) - len(_dupc125),
            ex=dict(list(_dup125.items())[:5])), pc_window_miss_frac=_pcfr125, nolines_override=P125_LINES is None and os.environ.get('P125_ALLOW_NOLINES') == '1',
            secs_dup=_secdup125, secs_health=round(time.time() - T125h, 1), n_samp=len(_samp125))
json.dump(P125, open('p125_health.json', 'w'), indent=1, default=str)
print('[p125] HEALTH', json.dumps({k: P125[k] for k in ('arm', 'empty_lists', 'sim_ratio', 'sim_ratio_with_add', 'cov_miss_frac', 'flat_frac', 'wiring', 'why', 'fallback', 'dup_key', 'secs_dup')}, default=str), flush=True)
# 配線型 (定義で決まる、値で揺れない)
if P125['wiring']:
    _bad125.append(f"C の特徴の列の配線切れ {P125['wiring']}")
if P121_HIDDEN and P125_LINES is None and os.environ.get('P125_ALLOW_NOLINES') != '1':   # [rules_add4 R6]
    _bad125.append('hidden で分布型の線が焼かれていない')
if P125_LINES is not None and any(P125_LINES.get(k) is None for k in _LK125):   # [rules_add9 R7] 焼いた線は _LK125 の 4 つとも要る (rules_add5 R11)
    _bad125.append(f'分布型の線の key が欠けている {[k for k in _LK125 if P125_LINES.get(k) is None]}')
if P121_HIDDEN and P125_ARM not in ('bp_allow', 'c_rel'):
    _bad125.append(f'hidden で P125_ARM が腕でない {P125_ARM}')
if P121_HIDDEN and P125_CAP_TEST: _bad125.append('hidden で P125_CAP_TEST (上限の逃げ道の検査の旗)')   # [rules_add7 r3]
if _empty125 != 0:
    _bad125.append(f'最終の list が空の分子 {_empty125}')
if _fs125 is None or set(_fs125.molecule_id.astype(str)) != _samp125 or not _te125s <= _samp125:
    _bad125.append('submission の分子が sample_submission と違う')
_exc125 = {k: v for k, v in P125['add']['status'].items() if str(v).startswith('exception')}   # [rules_add5 P2] このセルの Python の例外だけ
if _exc125:
    _bad125.append(f"足しのセルの例外 {_exc125}")
if P125['add']['frag']['tasks'] and not P125['add']['frag']['scored_mols'] and not P125['add']['frag']['fail']:
    _bad125.append('frag の課題があるのに点 0 で例外も 0 (配線切れ)')
if P125['add']['frag']['tasks'] >= 5 and P125['add']['frag']['fail'] == P125['add']['frag']['tasks']:   # [rules_add6 R12] 全件の例外は API 違い等の配線切れ (1 分子の例外は R7 で α_d)
    _bad125.append(f"frag の課題が全件例外 ({P125['add']['frag']['fail']} / {P125['add']['frag']['tasks']}, {P125['add']['frag']['fail_ex'][:2]})")
if P125['fallback']['frac'] > 0.2 and not P125_CAP_TEST:   # [rules_add5 P2] 黙って α_d に戻る分子が多いと LB が C を測らない → U1 として止める
    _bad125.append(f"α_d に戻した分子が C を使う分子の 0.2 超 ({P125['fallback']['n']} / {P125['fallback']['eligible']}, {P125['fallback']['by']}, {P125['fallback']['status']})")
if _dupc125:
    _bad125.append(f'C の list を使った分子で key の重複 {len(_dupc125)} {dict(list(_dupc125.items())[:3])}')
if P125_ARM != 'off' and P125['why'][P125_ARM]['c'] == 0 and P125['why'][P125_ARM]['capped'] < P125['mols']:   # [rules_add5 P3]
    _bad125.append('C の list を使った分子が 0 (配線切れ)')
if P125['n_models'] != 16:
    _bad125.append(f"重みの数 {P125['n_models']}")
# 分布型 (hidden の 400 分子で誤発火しうる、線は smoke の 6 lane から事前に、None は記録だけ)
_L = P125_LINES or {}
if _L.get('cov_miss_gl') is not None and _gfr125 > _L['cov_miss_gl']:
    _bad125.append(f"GL の足しの後の欠けの割合 {_gfr125:.4f} > {_L['cov_miss_gl']}")
if _L.get('cov_miss_ice') is not None and _ifr125 > _L['cov_miss_ice']:
    _bad125.append(f"ICE の足しの後の欠けの割合 {_ifr125:.4f} > {_L['cov_miss_ice']}")
if _L.get('flat_frac') is not None and _flat125 > _L['flat_frac']:
    _bad125.append(f"C の点が分子の中で全部同じの割合 {_flat125:.4f} > {_L['flat_frac']}")
if _pcfr125 > (_L.get('pc_window_miss') or 0.001):   # [rules_add8 pc] 線は lines.json (分子の床の式)、線が無いときは旧の 0.001 (rules_add4 m5)
    _bad125.append(f"PC の smiles が窓に無い割合 {_pcfr125:.4f} > {_L.get('pc_window_miss') or 0.001} ({P125['pc_window_miss']} / {P125['pc_rows_total']})")
for _k, _r in _ratio125.items():
    if _r >= 0.8:
        _bad125.append(f'{_k} の本体の経過が予算の 0.8 以上 ({_r:.2f})')
print('[p125] HEALTH_FAIL' if _bad125 else '[p125] HEALTH_OK', _bad125, flush=True)
if _bad125 and os.path.exists('submission.csv'):
    os.remove('submission.csv')
assert not _bad125, _bad125
'''

LOADED_DS_OLD = "'casmi26-p121-a']   # [PROP-121] A の Dataset"
LOADED_DS_NEW = "'casmi26-p121-a', 'casmi26-p125-c']   # [PROP-121] A の Dataset / [PROP-125] C の Dataset"
LOADED_P_OLD = "P102L = dict(n_main=len(_LM102)"
LOADED_P_NEW = f'''# {TAG} 正の対照: casmi26-p125-c の重み 16 本 (load のセルの MANIFEST の照合で主プロセスが読んだ) が LOADED にあり sha256 が MANIFEST と一致
for _f125, _h125 in sorted(P125_MAN['files'].items()):
    if _f125.startswith('models/'):
        _p125 = os.path.join(P125_DIR, _f125)
        if _p125 not in _LM102 or (_LM102[_p125] or sha256(_p125)) != _h125:
            _bad102L.append(f'[p125] casmi26-p125-c の {{_f125}} が LOADED に無いか MANIFEST と違う')
''' + LOADED_P_OLD


def sha_b(b):
    return hashlib.sha256(b).hexdigest()


def code_cell(src):
    compile(src, 'p125cell', 'exec')
    return dict(cell_type='code', execution_count=None, metadata={}, outputs=[], source=src.splitlines(keepends=True))


def build(arm, ds, lines):
    raw = BASE.read_bytes()
    assert sha_b(raw).startswith(BASE_SHA), 'p121 の NB の sha が違う'
    nb = json.loads(raw)
    C = nb['cells']
    S = lambda c: ''.join(c['source'])
    orig = [S(c) for c in C]
    heads = {17: '# all molecules -> base lists', 19: '# [PROP-121] A (H′) の表と α_d の list 変換', 20: '## 7. ICEBERG + GLACIER',
             38: '# [PROP-102p 追加] LOADED の検査', 45: '# [PROP-068 追加] rank2 の健全性', 46: '# [PROP-026 追加] 採点経路の唯一の改変',
             47: '# [PROP-121] A (H′) と α_d の健全性', 48: '# [PROP-026 追加] 段の健全性'}
    for i, h in heads.items():
        assert orig[i].startswith(h), (i, orig[i][:80])
    s17 = orig[17]
    for o, n in E1_EDITS:
        assert s17.count(o) == 1, ('cell 17', o[:60])
        s17 = s17.replace(o, n)
    C[17]['source'] = s17.splitlines(keepends=True); compile(s17, 'cell17', 'exec')
    s38 = orig[38]
    assert s38.count(LOADED_DS_OLD) == 1 and s38.count(LOADED_P_OLD) == 1
    C[38]['source'] = s38.replace(LOADED_DS_OLD, LOADED_DS_NEW).replace(LOADED_P_OLD, LOADED_P_NEW).splitlines(keepends=True)
    compile(S(C[38]), 'cell38', 'exec')
    cl = CELL_L.replace('__P125_MAN_SHA__', ds['manifest_sha']).replace("'__ARM__'", repr(arm))
    assert cl.count(ds['manifest_sha']) == 1 and repr(arm) in cl
    ch = CELL_H.replace('__LINES__', repr(lines))
    new = C[:20] + [code_cell(cl)] + C[20:46] + [code_cell(CELL_ADD), code_cell(CELL_C)] + C[46:48] + [code_cell(ch)] + C[48:]
    nb['cells'] = new
    allc = [S(c) for c in new]
    idx = {k: next(i for i, s in enumerate(allc) if s.startswith(h)) for k, h in (('load', H_L), ('add', H_ADD), ('c', H_C), ('health', H_H))}
    i46 = next(i for i, s in enumerate(allc) if s.startswith(heads[46]))
    assert idx['load'] == 20 and idx['add'] == 47 and idx['c'] == 48 and i46 == 49 and idx['health'] == 51 and len(new) == len(C) + 4, (idx, i46, len(new))
    return nb, orig, allc, idx


def main():
    ds = json.load(open(EV / 'dataset.json'))
    lf = EV / 'lines.json'
    lines = json.load(open(lf))['lines'] if lf.exists() else None
    if lines is not None:   # [rules_add5 R11・rules_add8] 焼く線は 4 つとも非 None
        assert all(lines.get(k) is not None for k in ('cov_miss_gl', 'cov_miss_ice', 'flat_frac', 'pc_window_miss')), ('lines.json の key の欠け', lines)   # [rules_add8] 4 つ
    res = dict(base=str(BASE), base_sha=sha_b(BASE.read_bytes()), manifest_sha=ds['manifest_sha'], lines=lines, push_ready=lines is not None, kernels={})   # rules_add4 R6
    km0 = json.load(open(KP / 'casmi26-p121-src/kernel-metadata.json'))
    assert km0['enable_gpu'] is False and km0['enable_internet'] is False and km0['is_private'] is True
    for kk, (arm, kid, nbname) in KERNELS.items():
        nb, orig, allc, idx = build(arm, ds, lines)
        outd = KP / kid; outd.mkdir(parents=True, exist_ok=True)
        out = json.dumps(nb, indent=1, ensure_ascii=False) + '\n'
        (outd / nbname).write_text(out)
        km = dict(km0, id=f'kanekotakafumi/{kid}', title=kid, code_file=nbname, dataset_sources=list(km0['dataset_sources']) + ['kanekotakafumi/casmi26-p125-c'])
        json.dump(km, open(outd / 'kernel-metadata.json', 'w'), indent=1)
        res['kernels'][kk] = dict(arm=arm, kernel_id=km['id'], out=str(outd / nbname), out_sha=sha_b(out.encode()), cells=idx, n_cells=len(allc),
                                  dataset_sources=km['dataset_sources'])
        if kk == 'b':
            diff = '\n'.join(difflib.unified_diff('\n'.join(f'### cell {k}\n' + s for k, s in enumerate(orig)).split('\n'),
                                                  '\n'.join(f'### cell {k}\n' + s for k, s in enumerate(allc)).split('\n'),
                                                  'p121 (95a99361)', 'p125b', lineterm='', n=1))
            (EV / 'nb_diff.txt').write_text(diff + '\n')
    a, b = [json.loads(Path(res['kernels'][k]['out']).read_text()) for k in ('b', 'd')]
    nd = [i for i, (x, y) in enumerate(zip(a['cells'], b['cells'])) if x['source'] != y['source']]
    assert nd == [20], ('b と d の NB は load のセル (既定の腕) だけ違うはず', nd)
    res['b_vs_d_cells'] = nd
    # [rules_add7 C3] smoke で回した NB (b 2a1f4486・d 1d3506d5) との行の差を記録し、許した行 (B1・R12・線・r3) に収まることを確かめる
    import p125_c3_check as _c3
    res['diff_vs_smoke'] = {k: _c3.diff_vs_smoke(k, res['kernels'][k]['out'], lines) for k in ('b', 'd')}
    EV.mkdir(parents=True, exist_ok=True)
    assert all(v['ok'] for v in res['diff_vs_smoke'].values()), ('smoke の NB との差が許した行の外 [C3]', res['diff_vs_smoke'])
    json.dump(res, open(EV / 'make_nb.json', 'w'), indent=1, ensure_ascii=False)
    print('[p125 make_nb]', json.dumps({k: v for k, v in res.items() if k != 'kernels'} | {'kernels': {k: (v['out_sha'][:12], v['cells']) for k, v in res['kernels'].items()}}, ensure_ascii=False))


if __name__ == '__main__':
    main()
