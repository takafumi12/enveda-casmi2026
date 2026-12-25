"""PROP-128 段 3: PROP-125 の C の NB (casmi26-p125b-src、sha 97635858 = R4 を通った版 2、触らない) を複製し、δ (厚い 1 本の C) と守りを挿す
(scripts/p127_make_nb.py の型、push はしない)。kernel 2 本: casmi26-p128d-src = δ (P128_GUARD 既定 off)、casmi26-p128g-src = δ+守り (既定 on、θ = q50)。

挿すもの (序数は p125b の NB の 0 始まりの cell 番号。PROP-125 の cell は LOADED の 2 か所の追記のほか変えない):
  load のセル   : 20 (PROP-125 の load) の後。P128_KERNEL (焼く)・P128_GUARD・casmi26-p128-c の MANIFEST (sha を NB に固定)・c128・c127・features.json・重み 8 本
  e1 のセル     : load のセルの直後 (= cell 22 の `del V, E, bank` の前、engine 1 が生きている間)。A の集合を c125.load_set と同じ行の順で作り、
                  c128.Injector (set のモード、H・9 lane・J の器と同じ版) で engine 1 を回し、M (= [X, F]) を分子ごとに持つ。engine の候補の差し替えは finally で戻す
  LOADED (39)   : _DS103 に casmi26-p128-c、重み 8 本が LOADED にあり sha256 が MANIFEST と一致する正の対照
  C128 のセル   : 48 (PROP-125 の C) の後・49 (stereo 除去) の前。C の表 (P125_F) の行が注入の集合と同じ順か (配線、違えば submission を消して止める)
                  → c128.nb.e1_attach + m6 → 8 本の確率の平均 s̄・raw の平均 r̄ → c127.ranked_table → guard (θ = 0 と θ = q50) → cut
                  → α_d に戻す分子 (PROP-125 の上限 P125_FB125・C の表に居ない分子)・PROP-125 の C (bp_allow) に戻す分子 (e1 の注入に失敗、R3)・fill_short → submission.csv を on / off の list で置き換え
  健全性のセル  : 51 (PROP-125 の C の健全性) の後・52 (段の健全性) の前。記録してから assert
  kernel-metadata : casmi26-p128{d,g}-src (P125_ARM は p125b の既定 bp_allow のまま = PROP-125 の C の表と健全性をそのまま通す)、dataset_sources に casmi26-p128-c
出力: data/processed/kaggle_push/casmi26-p128{d,g}-src/{casmi26-p128{d,g}.ipynb,kernel-metadata.json}、evidence experiments/evidence/p128-smoke/make_nb.json・nb_diff.txt
usage: scripts/run_limited.sh --cores 1 .venv/bin/python scripts/p128_make_nb.py
"""
import difflib, hashlib, json
from pathlib import Path

WT = Path(__file__).resolve().parent.parent
MAIN = (WT / 'data').resolve()
KP = MAIN / 'processed/kaggle_push'
BASE = KP / 'casmi26-p125b-src/casmi26-p125b.ipynb'
BASE_SHA = '97635858722f26e99b5493046457cdaace22fc0a84f84c03dd4b196173f898d2'
EV = WT / 'experiments/evidence/p128-smoke'
TAG = '[PROP-128]'
H_L = f'# {TAG} δ の重み・注入の器・守りの Dataset'
H_E = f'# {TAG} δ の e1 の注入'
H_C = f'# {TAG} δ のまとめた C と守り'
H_H = f'# {TAG} δ と守りの健全性'
THETA = '1.9543314552835986'   # p128-s1 guard.theta_value (q50)
KERNELS = {'d': ('casmi26-p128d-src', 'casmi26-p128d.ipynb'), 'g': ('casmi26-p128g-src', 'casmi26-p128g.ipynb')}

CELL_L = H_L + ''' — PROP-125 の load のセルの後。重み 8 本・c128・c127 の sha を MANIFEST と NB の固定値で照合する (S5 の fault はここで発火)
P128_KERNEL = '__P128_KERNEL__'   # d = δ (守り off)、g = δ+守り (θ = q50)。kernel ごとに焼く (p128-s1 guard.lb: δ が先、δ+守りが次)
_g128 = os.environ.get('P128_GUARD', 'on' if P128_KERNEL == 'g' else 'off')
assert P128_KERNEL in ('d', 'g') and _g128 in ('on', 'off'), f'[p128] P128_KERNEL・P128_GUARD が不正 {P128_KERNEL} {_g128}'
P128_GUARD = _g128 == 'on'
assert not P121_HIDDEN or P128_GUARD == (P128_KERNEL == 'g'), '[p128] hidden で守りが kernel の既定と違う'
P128_DIR = os.path.dirname(find('casmi26-p128-c/MANIFEST.json'))
P128_MAN = json.load(open(os.path.join(P128_DIR, 'MANIFEST.json')))
P128_MAN_SHA = '__P128_MAN_SHA__'   # NB を Dataset の版に縛る
assert sha256(os.path.join(P128_DIR, 'MANIFEST.json')) == P128_MAN_SHA, ('[p128] casmi26-p128-c の MANIFEST の版が NB と違う', sha256(os.path.join(P128_DIR, 'MANIFEST.json'))[:12])
_bad128m = [f for f, h in sorted(P128_MAN['files'].items()) if not os.path.isfile(os.path.join(P128_DIR, f)) or sha256(os.path.join(P128_DIR, f)) != h]
assert not _bad128m and len(P128_MAN['files']) == P128_MAN['n_files'] and len(P128_MAN['models']) == 8, ('[p128] casmi26-p128-c のファイルが MANIFEST と違う', _bad128m)
_dwb128 = sys.dont_write_bytecode; sys.dont_write_bytecode = True
sys.path.insert(0, P128_DIR)
import c128 as _c128, c127 as _c127g
from c128 import nb as _CN128
sys.path.remove(P128_DIR); sys.dont_write_bytecode = _dwb128
assert _c128.VERSION == P128_MAN['c128_version'] and _c127g.VERSION == P128_MAN['c127_version'], (_c128.VERSION, _c127g.VERSION)
for _mod128 in (_c128, _CN128, _c127g):
    assert os.path.realpath(_mod128.__file__).startswith(os.path.realpath(P128_DIR) + os.sep), ('[p128] 部品が Dataset の外から読まれた', _mod128.__file__)
P128_FJ = json.load(open(os.path.join(P128_DIR, 'features.json')))
P128_FEATS, P128_E1, P128_THETA_ON = list(P128_FJ['feats']), list(P128_FJ['e1_names']), float(P128_FJ['theta'])
assert P128_THETA_ON == ''' + THETA + ''' and P128_FJ['n_trees'] == 251 and len(P128_FEATS) == 150 and len(P128_E1) == 121, ('[p128] features.json の形', P128_THETA_ON)
assert P128_E1 == _CN128.e1_names(P128_FEATS) and list(P128_FJ['m6']) == _CN128.M6
_com128 = [f for f in P128_FEATS if not f.startswith('e1__') and f not in _CN128.M6]
assert len(_com128) == 23 and set(_com128) <= set(_CF125.F_ALLOW), ('[p128] 共通 23 列が β′ の列の部分でない', _com128)
assert not {'e1_raw', 'e1_rank', 'e1_gap', 'pc_z', 'pc_rank'} & set(P128_FEATS), '[p128] 経路の点が δ の特徴にある (H4)'
assert list(P128_FJ['seeds']) == list(_CF125.SEEDS), (P128_FJ['seeds'], _CF125.SEEDS)
P128_B = [_lgb125.Booster(model_file=os.path.join(P128_DIR, 'models', f'delta_s{_s}.txt')) for _s in P128_FJ['seeds']]
for _b128 in P128_B:
    assert _b128.feature_name() == P128_FEATS, ('[p128] 重みの特徴が features.json と違う', _b128.feature_name()[:5])
    assert _b128.current_iteration() == 251, ('[p128] 木の数が違う', _b128.current_iteration())
P128 = dict(kernel=P128_KERNEL, guard=P128_GUARD, theta_on=P128_THETA_ON, hidden=P121_HIDDEN, man_sha=P128_MAN_SHA[:16], c128=_c128.VERSION,
            c127=_c127g.VERSION, n_models=len(P128_B), n_feats=len(P128_FEATS), p125_arm=P125_ARM)
json.dump(P128, open('p128_health.json', 'w'), indent=1, default=str)
print('[p128] LOAD', json.dumps(P128, default=str), flush=True)
'''

CELL_E = H_E + ''' — load のセルの直後 = cell 22 の `del V, E, bank` の前 (engine 1 が生きている間)。採点の経路は変えない (候補だけを差し替えて特徴を作る)。
# A の集合を c125.load_set と同じ行の順 (molecule_id, A_a_rank の安定ソート) で作り、分子ごとに集合の SMILES を Injector (set のモード) に渡して
# engine 1 (_v102_run = Q + own_d + V1FE) を回す。M = [X, F] (列 = FEATURES + V1FE の names) を分子ごとに持ち、C128 のセルで C の表の行に揃える。
# [実装レビュー B1] cell 18 の末尾で Q の 4 net は GPU から外されている (_Q102.nets = None) → cell 15 と同じ QNETS・P096_Q_DIR・NB_Q で読み直す
# (sha は cell 8 の P096_Q_SHA と照合)。finally で engine の候補・generate を元に戻し、Q を外し、注入の器を消す (R5・m1)。
# 分子の失敗は C の list を使わず PROP-125 の C (β′ = bp_allow) の list に戻す (R3、C128 のセル)。失敗が max(3, 1%) を超えたらここで止める (R1・R2)
import casmi.engine as _ce128, casmi.frag as _fr128
T128e = time.time()
assert _Q102.nets is None, '[p128] cell 18 の後なのに Q が載っている (置き場所の前提が違う)'
assert sorted(P096_Q_SHA) == sorted(x for _ab in QNETS.values() for x in _ab), ('[p128] Q の重みの名前', sorted(P096_Q_SHA))
_P102_ON[0] = False
_qbad128 = [f for f, h in P096_Q_SHA.items() if sha256(os.path.join(P096_Q_DIR, f)) != h]
_P102_ON[0] = True
assert not _qbad128, ('[p128] 読み直す Q の重みの sha256 が違う', _qbad128)
_Q102.nets = {s: _Q102.pf.load_pair(os.path.join(P096_Q_DIR, a), os.path.join(P096_Q_DIR, b), device=dev, nbits=NB_Q) for s, (a, b) in QNETS.items()}
P128_SEQ = _CF125.load_set(P121_A, lambda _s: None)[['molecule_id', 'key', 'smiles']].reset_index(drop=True)
_cand128, _gen128 = E.candidates, E.cfg.generate
_INJ128 = None
try:
    _INJ128 = _c128.Injector(E, chem, _fr128, _ce128, 'set')
    P128_R, P128_COLS, P128_ERR, _rec128 = _CN128.inject_e1(P128_SEQ, te, lambda _sub: _Q102.set_query(_sub.iloc[:16]), _v102_run, _INJ128,
                                                            FEATURES, log=lambda _x: print(_x, flush=True))
    _rec128['cache'] = dict(n=len(_INJ128.cache), stats=dict(_INJ128.stats))   # R5: 記録だけ (器は下で消す)
finally:
    E.candidates, E.cfg.generate = _cand128, _gen128
    _Q102.nets = None; torch.cuda.empty_cache()
    del _INJ128
# R2: 失敗の理由を 3 つに分ける。data = test に居ない・nm が全部欠け・集合の SMILES が全部計算できない (ok 0)。exception = Python の例外。
# mismatch = 本数・列名の食い違い・ok があるのに候補 0 (配線型)。smoke は exception と mismatch に 0 を要求する (p128_identity)
def _kind128(v):
    if v.startswith('例外'):
        return 'exception'
    if v in ('test に居ない', 'nm が全部欠け') or v.startswith('候補 0 (ok 0,'):
        return 'data'
    return 'mismatch'
_rec128['err_kind'] = {k: sum(1 for v in P128_ERR.values() if _kind128(v) == k) for k in ('data', 'exception', 'mismatch')}
_rec128['keyne_frac'] = _rec128['keyne'] / max(len(P128_SEQ), 1)
P128_ELINE = max(3, 0.01 * _rec128['mols'])   # R2 (a): 手元の H・9 lane・J の 516,474 行で分子の失敗 0
P128.update(e1=_rec128, e1_seq_rows=int(len(P128_SEQ)), e1_cols_missing=[c for c in P128_E1 if c not in (P128_COLS or [])],
            e1_line=P128_ELINE, secs_e1=round(time.time() - T128e, 1))
json.dump(P128, open('p128_health.json', 'w'), indent=1, default=str)
print('[p128] E1', json.dumps({k: P128[k] for k in ('e1', 'e1_seq_rows', 'e1_cols_missing', 'e1_line', 'secs_e1')}, default=str), flush=True)
# R1・R4: 配線切れは ICE/GL の前にここで止める (cell 55 の線も残す)
_bad128e = []
if _rec128['ok_mols'] == 0:
    _bad128e.append('e1 の注入で計算できた分子が 0 (配線切れ)')
if _rec128['err'] > P128_ELINE:
    _bad128e.append(f"e1 の注入の失敗 {_rec128['err']} / {_rec128['mols']} 分子 > max(3, 1%) ({_rec128['err_kind']}, {_rec128['err_ex']})")
if P128['e1_cols_missing']:
    _bad128e.append(f"e1 の列が engine 1 の出力に無い {P128['e1_cols_missing'][:5]}")
if _rec128['keyne_frac'] > 0.005:   # 手元 0〜0.07% (e180_400 7/39,623、h 97/147,606)
    _bad128e.append(f"注入の score_key と C の表の key の食い違い {_rec128['keyne']} / {len(P128_SEQ)} 行 > 0.5%")
if _bad128e:
    print('[p128] E1_FAIL', _bad128e, flush=True)
    if os.path.exists('submission.csv'):
        os.remove('submission.csv')
assert not _bad128e, _bad128e
'''

CELL_C = H_C + ''' — PROP-125 の C のセルの後・stereo 除去の前。C の表の行 = 注入の集合の行 (順も) を確かめ、e1__ 121 列 + M6 を付けて
# 8 本の確率の平均 s̄ で並べ raw の平均 r̄ で守りの差 (p128-s1 guard、p128-s1b の dA・dAg と同じ作り)。off (θ = 0) と on (θ = q50) の両方の list を毎回作って保存し、
# off の list = c125.order(P125_F, s̄) を全分子で確かめる (G0)。submission.csv は P128_GUARD で on / off の list に置き換える
import numpy as _np128
T128c = time.time()
_seq128 = (len(P125_F) == len(P128_SEQ) and (P125_F.molecule_id.astype(str).values == P128_SEQ.molecule_id.astype(str).values).all()
           and (P125_F.key.astype(str).values == P128_SEQ.key.astype(str).values).all()
           and (P125_F.smiles.fillna('').astype(str).values == P128_SEQ.smiles.fillna('').astype(str).values).all())
if not _seq128:
    if os.path.exists('submission.csv'):
        os.remove('submission.csv')
    raise AssertionError(('[p128] C の表の行が注入の集合と違う (配線)', len(P125_F), len(P128_SEQ)))
assert 'bp_allow' in P125_LISTS and set(P125_LISTS['bp_allow']) == set(_alp125), '[p128] e1 の失敗の戻し先 (PROP-125 の bp_allow の list) が無い'
_F128 = _CN128.m6(_CN128.e1_attach(P125_F, P128_R, P128_COLS, P128_E1))
_X128 = _F128[P128_FEATS]
_pr128 = _np128.array([_b.predict(_X128) for _b in P128_B])
_rw128 = _np128.array([_b.predict(_X128, raw_score=True) for _b in P128_B])
_D128 = pd.DataFrame(dict(m=P125_F.molecule_id.astype(str).values, s=_pr128.mean(axis=0), r=_rw128.mean(axis=0), a=P125_F.A_a_rank.values,
                          k=P125_F.mkey.fillna('#' + P125_F.key.astype(str)).values, e1top=(P125_F.e1_rank == 1).values,
                          smiles=P125_F.smiles.values, _row=_np128.arange(len(P125_F))))
_R128 = _c127g.ranked_table(_D128)                        # smiles の無い行を除く → s̄ の降順・同点 A_a_rank → metric key の重複除去
_Gon128, _inf128 = _c127g.guard(_R128, P128_THETA_ON)    # G3 型の assert (発火した分子の 1 位 = e1 の 1 位・本数) は guard の中
_Goff128, _ = _c127g.guard(_R128, 0.0)
def _lists128(G):
    G = _c127g.cut(G)
    return {m: list(g.smiles.values) for m, g in G.groupby('m', sort=False)}
_Loff128, _Lon128 = _lists128(_Goff128), _lists128(_Gon128)
_ord128 = _CF125.order(P125_F, _D128.s.values)
_tops128 = _Gon128[_Gon128.pos == 1].set_index('m').smiles.to_dict()
P128_LISTS, _w128 = {'off': {}, 'on': {}}, {}
for _nm, _L in (('off', _Loff128), ('on', _Lon128)):
    _w = dict(c=0, capped=0, e1_err=0, e1_err_c125=0, not_in_c=0, filled_mols=0, filled_rows=0)
    for _m in _alp125:
        if _m in P125_FB125:
            P128_LISTS[_nm][_m] = list(_alp125[_m]); _w['capped'] += 1
        elif _m in P128_ERR:   # R3: PROP-125 の C (β′ = bp_allow) の list に戻す (C の系列で一番近い。C を使っていない分子は α_d のまま = PROP-125 と同じ)
            P128_LISTS[_nm][_m] = list(P125_LISTS['bp_allow'][_m]); _w['e1_err'] += 1; _w['e1_err_c125'] += int(_m in P125_CUSED.get('bp_allow', set()))
        elif not _L.get(_m):
            P128_LISTS[_nm][_m] = list(_alp125[_m]); _w['not_in_c'] += 1
        else:
            P128_LISTS[_nm][_m], _nf = _CF125.fill_short(_L[_m], _alp125[_m], _mk125)
            _w['c'] += 1; _w['filled_mols'] += int(_nf > 0); _w['filled_rows'] += _nf
    _w128[_nm] = _w
_used128 = {_m for _m in _alp125 if _m not in P125_FB125 and _m not in P128_ERR and _Lon128.get(_m)}
_fire128 = set(_inf128.index[_inf128.fire.values].astype(str)) & _used128
_chg128 = {_m for _m in _alp125 if P128_LISTS['on'][_m] != P128_LISTS['off'][_m]}
_eg128 = _inf128[_inf128.e_pos >= 2]
_dth128 = (_eg128.gap - P128_THETA_ON).abs()
P128_SUB = 'on' if P128_GUARD else 'off'
pd.DataFrame([(m, ';'.join(P128_LISTS[P128_SUB][str(m)])) for m in _fsa125.molecule_id], columns=['molecule_id', 'smiles']).to_csv('submission.csv', index=False)
P128_W = os.path.abspath('p128'); os.makedirs(P128_W, exist_ok=True)
json.dump(P128_LISTS, open(os.path.join(P128_W, 'lists.json'), 'w'))
json.dump(P128_ERR, open(os.path.join(P128_W, 'e1_err.json'), 'w'), ensure_ascii=False)
_inf128.reset_index().to_parquet(os.path.join(P128_W, 'info.parquet'), index=False)
_E1C128 = ['e1__' + c for c in P128_E1]
_ct128 = _F128[['molecule_id', 'key', 'mkey', 'smiles', 'e1_rank', 'A_a_rank', 'e1_ok'] + [c for c in P128_FEATS if c not in ('A_a_rank',)]].copy()
_ct128['s'] = _D128.s.values; _ct128['r'] = _D128.r.values
for _i, _sd in enumerate(P128_FJ['seeds']):
    _ct128[f'p_{_sd}'] = _pr128[_i]; _ct128[f'raw_{_sd}'] = _rw128[_i]
_ct128.to_parquet(os.path.join(P128_W, 'ctab.parquet'), index=False)
_um128 = _F128.molecule_id.astype(str).isin(_used128).values
_ok128 = _F128.e1_ok.values & _um128
_E1u128 = _F128.loc[_ok128, _E1C128]
P128.update(rows=int(len(_D128)), ranked_rows=int(len(_R128)), why=_w128, sub=P128_SUB, used=len(_used128),
            e1_rows=dict(used_rows=int(_um128.sum()), ok_rows=int(_ok128.sum()), ok_frac=float(_ok128.sum() / max(int(_um128.sum()), 1)),
                         allnan=[c for c in _E1C128 if len(_E1u128) and _E1u128[c].isna().all()],
                         allzero=[c for c in _E1C128 if len(_E1u128) and (_E1u128[c].fillna(0) == 0).all()],
                         m6_finite={c: float(_F128.loc[_um128, c].notna().mean()) if _um128.any() else 0.0 for c in _CN128.M6}),
            g0=dict(order_eq=_Loff128 == _ord128, n_mols=len(_ord128),
                    n_diff=sum(1 for _m in set(_ord128) | set(_Loff128) if _ord128.get(_m) != _Loff128.get(_m))),
            g3=dict(set_eq=set(zip(_Gon128.m, _Gon128.k)) == set(zip(_R128.m, _R128.k)) and len(_Gon128) == len(_R128),
                    len_eq=set(_Lon128) == set(_Loff128) and all(len(_Lon128[_m]) == len(_Loff128[_m]) for _m in _Loff128),
                    top_is_e=all(P128_LISTS['on'][_m][0] == _tops128[_m] for _m in _fire128),
                    changed_eq_fired=_chg128 == _fire128),
            fire=dict(n=len(_fire128), frac=len(_fire128) / max(len(_used128), 1), mols=sorted(_fire128)[:50],
                      gap_neg=int(sum(1 for _m in _fire128 if _inf128.loc[_m, 'gap'] < 0)),
                      e_pos_hist={int(k): int(v) for k, v in _inf128.loc[sorted(_fire128), 'e_pos'].value_counts().items()} if _fire128 else {}),
            no_e=int(sum(1 for _m in _used128 if _inf128.e_pos.get(_m, 0) == 0)), e_top1=int(sum(1 for _m in _used128 if _inf128.e_pos.get(_m, 0) == 1)),
            boundary=dict(tol=int((_dth128 <= _c127g.gap_tol(_eg128.w_r, _eg128.e_r)).sum()), le_1e9=int((_dth128 <= 1e-9).sum()),
                          le_1e6=int((_dth128 <= 1e-6).sum()), le_1e3=int((_dth128 <= 1e-3).sum()), n_e_pos2=int(len(_eg128))),
            secs_c128=round(time.time() - T128c, 1))
json.dump(P128, open('p128_health.json', 'w'), indent=1, default=str)
print('[p128] C', json.dumps({k: P128[k] for k in ('rows', 'used', 'why', 'sub', 'e1_rows', 'g0', 'g3', 'fire', 'no_e', 'boundary', 'secs_c128')}, default=str), flush=True)
'''

CELL_H = H_H + ''' — 記録してから assert (落ちるときは submission.csv を消す)。採点の経路は変えない。key の重複・空の list・分子の集合は PROP-125 の健全性が最終の list で見る
_bad128 = []
_hid128 = dict(kernel=P128_KERNEL, guard=P128_GUARD, theta_on=P128_THETA_ON, sub=P128['sub'])
P128['health_in'] = _hid128
if P128['n_models'] != 8:
    _bad128.append(f"重みの数 {P128['n_models']}")
if P121_HIDDEN and not (P128_GUARD == (P128_KERNEL == 'g') and P128_THETA_ON == ''' + THETA + ''' and P128['sub'] == ('on' if P128_KERNEL == 'g' else 'off')):
    _bad128.append(f'hidden で kernel・θ・submission の list が規則と違う {_hid128}')
if P128['e1_cols_missing']:
    _bad128.append(f"e1 の列が engine 1 の出力に無い {P128['e1_cols_missing'][:5]}")
if P128['e1']['err'] > P128['e1_line']:   # R2 (a): max(3, 1%)。9 lane・H・J の器では失敗 0 (CELL_E の直後でも止めている、R1)
    _bad128.append(f"e1 の注入の失敗 {P128['e1']['err']} / {P128['e1']['mols']} 分子 > max(3, 1%) ({P128['e1']['err_kind']}, {P128['e1']['err_ex']})")
if P128['e1']['keyne_frac'] > 0.005:   # R4
    _bad128.append(f"注入の score_key と C の表の key の食い違い {P128['e1']['keyne']} 行 > 0.5%")
if P128['e1_rows']['used_rows'] and P128['e1_rows']['ok_frac'] < 0.99:   # 手元の表は 516,474 行で ok でない行 15
    _bad128.append(f"C を使う分子の行で e1 を計算できた割合 {P128['e1_rows']['ok_frac']:.4f} < 0.99")
if P128['e1_rows']['allnan']:
    _bad128.append(f"e1 の列が C を使う行で全欠け {P128['e1_rows']['allnan'][:5]}")
if P128['e1_rows']['ok_rows'] >= 1000 and len(P128['e1_rows']['allzero']) > 3:   # 手元の 9 lane は xs_* を除き 0〜1 列
    _bad128.append(f"e1 の列が C を使う行で全ゼロ {len(P128['e1_rows']['allzero'])} 列 > 3 ({P128['e1_rows']['allzero'][:5]})")
if not P128['g0']['order_eq']:
    _bad128.append(f"G0: guard(θ=0) → cut の list が c125.order と違う ({P128['g0']['n_diff']} 分子)")
for _k, _v in P128['g3'].items():
    if not _v:
        _bad128.append(f'G3: {_k} が偽')
if P128['used'] == 0:
    _bad128.append('C の list を使う分子が 0 (配線切れ)')
if P128['fire']['frac'] > 0.5:   # 全分子の発火を捕まえる広い線 (PROP-127 R3 と同じ)
    _bad128.append(f"発火の割合 {P128['fire']['frac']:.3f} > 0.5")
if P128['used'] >= 100 and P128['fire']['n'] == 0:   # 配線切れ = 発火 0。visible (12 分子)・mb32 は数えない
    _bad128.append(f"C を使う {P128['used']} 分子で発火 0 (配線切れ)")
if P128['sub'] not in ('on', 'off') or (P128['sub'] == 'on') != P128_GUARD:
    _bad128.append(f"submission の list が P128_GUARD と違う ({P128['sub']}, {P128_GUARD})")
P128.update(bad=_bad128)
json.dump(P128, open('p128_health.json', 'w'), indent=1, default=str)
print('[p128] HEALTH_FAIL' if _bad128 else '[p128] HEALTH_OK', _bad128, json.dumps(dict({k: P128[k] for k in ('sub', 'used', 'fire', 'no_e')}, e1_err=P128['e1']['err'], e1_err_kind=P128['e1']['err_kind']), default=str), flush=True)
if _bad128 and os.path.exists('submission.csv'):
    os.remove('submission.csv')
assert not _bad128, _bad128
'''

LOADED_DS_OLD = "'casmi26-p125-c']   # [PROP-121] A の Dataset / [PROP-125] C の Dataset"
LOADED_DS_NEW = "'casmi26-p125-c', 'casmi26-p128-c']   # [PROP-121] A の Dataset / [PROP-125] C の Dataset / [PROP-128] δ と守り"
LOADED_P_OLD = "P102L = dict(n_main=len(_LM102)"
LOADED_P_NEW = f'''# {TAG} 正の対照: casmi26-p128-c の重み 8 本 (load のセルで主プロセスが読んだ) が LOADED にあり sha256 が MANIFEST と一致
for _f128, _h128 in sorted(P128_MAN['files'].items()):
    if _f128.startswith('models/'):
        _p128 = os.path.join(P128_DIR, _f128)
        if _p128 not in _LM102 or (_LM102[_p128] or sha256(_p128)) != _h128:
            _bad102L.append(f'[p128] casmi26-p128-c の {{_f128}} が LOADED に無いか MANIFEST と違う')
''' + LOADED_P_OLD


def sha_b(b):
    return hashlib.sha256(b).hexdigest()


def code_cell(src):
    compile(src, 'p128cell', 'exec')
    return dict(cell_type='code', execution_count=None, metadata={}, outputs=[], source=src.splitlines(keepends=True))


def build(ds, kernel):
    raw = BASE.read_bytes()
    assert sha_b(raw) == BASE_SHA, 'p125b の NB の sha が違う'
    nb = json.loads(raw)
    C = nb['cells']
    S = lambda c: ''.join(c['source'])  # noqa: E731
    orig = [S(c) for c in C]
    heads = {20: '# [PROP-125] C の Dataset と腕', 22: '# --- CLAW FIX', 39: '# [PROP-102p 追加] LOADED の検査', 48: '# [PROP-125] C の表と 2 腕の list',
             49: '# [PROP-026 追加] 採点経路の唯一の改変', 51: '# [PROP-125] C の健全性', 52: '# [PROP-026 追加] 段の健全性'}
    for i, h in heads.items():
        assert orig[i].startswith(h), (i, orig[i][:80])
    assert 'del V, E, bank' in orig[22] and all('del V, E, bank' not in s for s in orig[:22]), 'engine 1 を消す場所が cell 22 でない'
    assert "P125_ARM = os.environ.get('P125_ARM', 'bp_allow')" in orig[20], 'p125b の既定の腕が bp_allow でない'
    s39 = orig[39]
    assert s39.count(LOADED_DS_OLD) == 1 and s39.count(LOADED_P_OLD) == 1
    C[39]['source'] = s39.replace(LOADED_DS_OLD, LOADED_DS_NEW).replace(LOADED_P_OLD, LOADED_P_NEW).splitlines(keepends=True)
    compile(S(C[39]), 'cell39', 'exec')
    cl = CELL_L.replace('__P128_MAN_SHA__', ds['manifest_sha']).replace('__P128_KERNEL__', kernel)
    assert cl.count(ds['manifest_sha']) == 1
    new = C[:21] + [code_cell(cl), code_cell(CELL_E)] + C[21:49] + [code_cell(CELL_C)] + C[49:52] + [code_cell(CELL_H)] + C[52:]
    nb['cells'] = new
    allc = [S(c) for c in new]
    idx = {k: next(i for i, s in enumerate(allc) if s.startswith(h)) for k, h in (('load', H_L), ('e1', H_E), ('c', H_C), ('health', H_H))}
    code = [i for i, c in enumerate(new) if c['cell_type'] == 'code']
    cidx = {k: code.index(v) for k, v in idx.items()}
    st = next(i for i, s in enumerate(allc) if s.startswith(heads[49]))
    cidx.update(stereo=code.index(st), casmi=code.index(next(i for i, s in enumerate(allc) if s.startswith(heads[52]))),
                claw=code.index(next(i for i, s in enumerate(allc) if s.startswith(heads[22]))))
    assert idx == dict(load=21, e1=22, c=51, health=55) and len(new) == len(C) + 4, (idx, len(new))
    assert cidx['e1'] == cidx['load'] + 1 and cidx['claw'] == cidx['e1'] + 1 and cidx['stereo'] == cidx['c'] + 1, cidx
    return nb, orig, allc, idx, cidx


def main():
    ds = json.load(open(EV / 'dataset.json'))
    km0 = json.load(open(KP / 'casmi26-p125b-src/kernel-metadata.json'))
    assert km0['enable_gpu'] is False and km0['enable_internet'] is False and km0['is_private'] is True
    res = dict(base=str(BASE), base_sha=BASE_SHA, manifest_sha=ds['manifest_sha'], theta=float(THETA), kernels={})
    EV.mkdir(parents=True, exist_ok=True)
    for kernel, (kid, nbname) in KERNELS.items():
        nb, orig, allc, idx, cidx = build(ds, kernel)
        outd = KP / kid; outd.mkdir(parents=True, exist_ok=True)
        out = json.dumps(nb, indent=1, ensure_ascii=False) + '\n'
        (outd / nbname).write_text(out)
        km = dict(km0, id=f'kanekotakafumi/{kid}', title=kid, code_file=nbname,
                  dataset_sources=list(km0['dataset_sources']) + ['kanekotakafumi/casmi26-p128-c'])
        json.dump(km, open(outd / 'kernel-metadata.json', 'w'), indent=1)
        if kernel == 'd':
            diff = '\n'.join(difflib.unified_diff('\n'.join(f'### cell {k}\n' + s for k, s in enumerate(orig)).split('\n'),
                                                  '\n'.join(f'### cell {k}\n' + s for k, s in enumerate(allc)).split('\n'),
                                                  'p125b (97635858)', 'p128d', lineterm='', n=1))
            (EV / 'nb_diff.txt').write_text(diff + '\n')
        res['kernels'][kernel] = dict(kernel_id=km['id'], out=str(outd / nbname), out_sha=sha_b(out.encode()), cells=idx, code_cells=cidx,
                                      n_cells=len(allc), dataset_sources=km['dataset_sources'])
    # 2 本の NB の差は P128_KERNEL の 1 行だけ
    a = (KP / KERNELS['d'][0] / KERNELS['d'][1]).read_text().split('\n')
    b = (KP / KERNELS['g'][0] / KERNELS['g'][1]).read_text().split('\n')
    dd = [(x, y) for x, y in zip(a, b) if x != y]
    assert len(a) == len(b) and len(dd) == 1 and "P128_KERNEL = 'd'" in dd[0][0] and "P128_KERNEL = 'g'" in dd[0][1], dd
    res['kernels_differ_lines'] = 1
    json.dump(res, open(EV / 'make_nb.json', 'w'), indent=1, ensure_ascii=False)
    print('[p128 make_nb]', json.dumps(res, ensure_ascii=False))


if __name__ == '__main__':
    main()
