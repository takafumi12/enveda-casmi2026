"""PROP-129 段 3: δ+守りの NB (casmi26-p128g-src、sha f5b423ec = R4 を通り LB 0.372 の版 2、触らない) を複製し、束 (RELX 主 10 列 + lambdarank) と
束自身の守り θ を挿す (scripts/p128_make_nb.py の型、push はしない)。kernel 1 本: casmi26-p129-src (P129_ARM 既定 lr = 束+守り、off = p128g と同じ submission)。
規則は experiments/evidence/submission-p129-rule/rule.json (smoke の前に固定)。

挿すもの (p128g の NB の 0 始まりの cell 番号。PROP-128 以前の cell は LOADED の 2 か所の追記のほか変えない):
  load のセル (P129) : 21 (PROP-128 の load) の直後。casmi26-p129-c の MANIFEST (sha を NB に固定)・c129・features.json・重み 8 本 (S5 の fault はここで発火)
  LOADED (41)        : _DS103 に casmi26-p129-c、重み 8 本が LOADED にあり sha256 が MANIFEST と一致する正の対照
  C のセル (P129)    : 51 (PROP-128 の C) の後・52 (stereo 除去) の前。P128 の _F128 (e1 の注入 + M6) に c129.relx の主 10 列 (float32) → 8 本の raw →
                       c129.agg_scores (分子の中の標準化の平均) → c127.ranked_table → guard (θ = 0 と θ_sel) → cut → 戻し先は PROP-128 と同じ
                       → P129_ARM = lr なら submission.csv を束+守りの list で置き換え (p128 の lists は同じ run に残る)
  健全性のセル (P129): 55 (PROP-128 の健全性) の後・56 (段の健全性) の前。記録してから assert
最後の段 (11-06、ユーザー決定 B): scripts/p131_patch_nb.patch_nb (PROP-131 の M1・M2・M4・H、答えは不変) を当てる。発火の上限は 0.9 (11-06 司令の判断、元 0.6)
出力: data/processed/kaggle_push/casmi26-p129-src/{casmi26-p129.ipynb,kernel-metadata.json}、evidence experiments/evidence/p129-smoke/make_nb.json・nb_diff.txt (p128g → p129)・nb_diff_p131.txt (改修)
usage: scripts/run_limited.sh --cores 1 .venv/bin/python scripts/p129_make_nb.py
"""
import difflib, hashlib, json, sys
from pathlib import Path

WT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WT / 'scripts'))
from p131_patch_nb import patch_nb  # noqa: E402
MAIN = (WT / 'data').resolve()
KP = MAIN / 'processed/kaggle_push'
BASE = KP / 'casmi26-p128g-src/casmi26-p128g.ipynb'
BASE_SHA = 'f5b423ec02c6ebd154955fe7baea2de76b767ce68a41eb6d0d7396d190633350'
EV = WT / 'experiments/evidence/p129-smoke'
RULE = WT / 'experiments/evidence/submission-p129-rule/rule.json'
TAG = '[PROP-129]'
H_L = f'# {TAG} 束の重み・RELX・守りの Dataset'
H_C = f'# {TAG} 束のまとめた C と守り'
H_H = f'# {TAG} 束と守りの健全性'
KID, NBNAME = 'casmi26-p129-src', 'casmi26-p129.ipynb'

CELL_L = H_L + ''' — PROP-128 の load のセルの直後。重み 8 本・c129 の sha を MANIFEST と NB の固定値で照合する (S5 の fault はここで発火)
P129_ARM = os.environ.get('P129_ARM', 'lr')   # lr = 束+守り (submission-p129-rule の LB の腕)、off = 束を計算するが submission は p128g のまま
assert P129_ARM in ('lr', 'off'), f'[p129] P129_ARM が不正 {P129_ARM}'
assert not P121_HIDDEN or P129_ARM == 'lr', '[p129] hidden で P129_ARM が lr でない'
P129_DIR = os.path.dirname(find('casmi26-p129-c/MANIFEST.json'))
P129_MAN = json.load(open(os.path.join(P129_DIR, 'MANIFEST.json')))
P129_MAN_SHA = '__P129_MAN_SHA__'   # NB を Dataset の版に縛る
assert sha256(os.path.join(P129_DIR, 'MANIFEST.json')) == P129_MAN_SHA, ('[p129] casmi26-p129-c の MANIFEST の版が NB と違う', sha256(os.path.join(P129_DIR, 'MANIFEST.json'))[:12])
_bad129m = [f for f, h in sorted(P129_MAN['files'].items()) if not os.path.isfile(os.path.join(P129_DIR, f)) or sha256(os.path.join(P129_DIR, f)) != h]
assert not _bad129m and len(P129_MAN['files']) == P129_MAN['n_files'] and len(P129_MAN['models']) == 8, ('[p129] casmi26-p129-c のファイルが MANIFEST と違う', _bad129m)
_dwb129 = sys.dont_write_bytecode; sys.dont_write_bytecode = True
sys.path.insert(0, P129_DIR)
import c129 as _c129
from c129 import agg as _AG129
sys.path.remove(P129_DIR); sys.dont_write_bytecode = _dwb129
assert _c129.VERSION == P129_MAN['c129_version'], (_c129.VERSION, P129_MAN['c129_version'])
for _mod129 in (_c129, _AG129):
    assert os.path.realpath(_mod129.__file__).startswith(os.path.realpath(P129_DIR) + os.sep), ('[p129] 部品が Dataset の外から読まれた', _mod129.__file__)
P129_FJ = json.load(open(os.path.join(P129_DIR, 'features.json')))
P129_FEATS, P129_THETA_ON = list(P129_FJ['feats']), float(P129_FJ['theta'])
assert P129_THETA_ON == __THETA__ and P129_FJ['n_trees'] == 175 and P129_FJ['objective'] == 'lambdarank', ('[p129] features.json の形', P129_THETA_ON)
assert P129_FEATS == P128_FEATS + list(_c129.R_MAIN) and len(P129_FEATS) == 160, '[p129] 束の列が δ の 150 列 + RELX 主 10 列でない'
assert list(P129_FJ['seeds']) == list(_CF125.SEEDS), (P129_FJ['seeds'], _CF125.SEEDS)
P129_B = [_lgb125.Booster(model_file=os.path.join(P129_DIR, 'models', f'deltaLR_s{_s}.txt')) for _s in P129_FJ['seeds']]
for _b129 in P129_B:
    assert _b129.feature_name() == P129_FEATS, ('[p129] 重みの特徴が features.json と違う', _b129.feature_name()[-5:])
    assert _b129.current_iteration() == 175, ('[p129] 木の数が違う', _b129.current_iteration())
P129 = dict(arm=P129_ARM, theta_on=P129_THETA_ON, hidden=P121_HIDDEN, man_sha=P129_MAN_SHA[:16], c129=_c129.VERSION, n_models=len(P129_B), n_feats=len(P129_FEATS))
json.dump(P129, open('p129_health.json', 'w'), indent=1, default=str)
print('[p129] LOAD', json.dumps(P129, default=str), flush=True)
'''

CELL_C = H_C + ''' — PROP-128 の C のセルの後・stereo 除去の前。P128 の _F128 (C の表の行 = 注入の集合、e1__ 121 列 + M6) に RELX 主 10 列を足し、
# 8 本の raw を分子の中で標準化して平均 (並べ・守りの差とも、論点 6) → guard (θ = 0 と θ_sel) → cut。戻し先は PROP-128 の C のセルと同じ規則。
# P128_LISTS (δ・δ+守り) は触らない。P129_ARM = lr なら submission.csv を束+守り (on) の list で置き換える
T129c = time.time()
assert len(_F128) == len(P125_F) and (_F128.molecule_id.astype(str).values == P125_F.molecule_id.astype(str).values).all(), '[p129] _F128 の行が C の表と違う'
_m129 = P125_F.molecule_id.astype(str).values
_RX129 = _c129.relx(pd.DataFrame({'_m129': _m129, **{c: _F128[c].values for c in ('A_a', 'e1__fz', 'e1__fr_int', 'e1__fragnet__fn_score', 'gl', 'ice')}}),
                    grp='_m129', parts=('main',))
assert list(_RX129.columns) == list(_c129.R_MAIN), list(_RX129.columns)
_F129 = _F128[P128_FEATS].copy()
for _c in _c129.R_MAIN:
    _F129[_c] = _RX129[_c].astype('float32').values   # 手元の表 (p129/feat) と同じ float32
_X129 = _F129[P129_FEATS]
_rw129 = _np128.array([_b.predict(_X129, raw_score=True) for _b in P129_B])
_s129, _r129 = _AG129.agg_scores('lambdarank', _m129, _rw129)
_sd0129 = _AG129.zscore(_m129, _rw129[0])[1]
_D129 = pd.DataFrame(dict(m=_m129, s=_s129, r=_r129, a=P125_F.A_a_rank.values, k=P125_F.mkey.fillna('#' + P125_F.key.astype(str)).values,
                          e1top=(P125_F.e1_rank == 1).values, smiles=P125_F.smiles.values, _row=_np128.arange(len(P125_F))))
_R129 = _c127g.ranked_table(_D129)
_Gon129, _inf129 = _c127g.guard(_R129, P129_THETA_ON)
_Goff129, _ = _c127g.guard(_R129, 0.0)
_Loff129, _Lon129 = _lists128(_Goff129), _lists128(_Gon129)
_ord129 = _CF125.order(P125_F, _s129)
_tops129 = _Gon129[_Gon129.pos == 1].set_index('m').smiles.to_dict()
P129_LISTS, _w129 = {'off': {}, 'on': {}}, {}
for _nm, _L in (('off', _Loff129), ('on', _Lon129)):
    _w = dict(c=0, capped=0, e1_err=0, not_in_c=0, filled_mols=0, filled_rows=0)
    for _m in _alp125:
        if _m in P125_FB125:
            P129_LISTS[_nm][_m] = list(_alp125[_m]); _w['capped'] += 1
        elif _m in P128_ERR:
            P129_LISTS[_nm][_m] = list(P125_LISTS['bp_allow'][_m]); _w['e1_err'] += 1
        elif not _L.get(_m):
            P129_LISTS[_nm][_m] = list(_alp125[_m]); _w['not_in_c'] += 1
        else:
            P129_LISTS[_nm][_m], _nf = _CF125.fill_short(_L[_m], _alp125[_m], _mk125)
            _w['c'] += 1; _w['filled_mols'] += int(_nf > 0); _w['filled_rows'] += _nf
    _w129[_nm] = _w
_used129 = {_m for _m in _alp125 if _m not in P125_FB125 and _m not in P128_ERR and _Lon129.get(_m)}
_fire129 = set(_inf129.index[_inf129.fire.values].astype(str)) & _used129
_chg129 = {_m for _m in _alp125 if P129_LISTS['on'][_m] != P129_LISTS['off'][_m]}
P129_SUB = 'on' if P129_ARM == 'lr' else 'p128'
if P129_ARM == 'lr':
    pd.DataFrame([(m, ';'.join(P129_LISTS['on'][str(m)])) for m in _fsa125.molecule_id], columns=['molecule_id', 'smiles']).to_csv('submission.csv', index=False)
P129_W = os.path.abspath('p129'); os.makedirs(P129_W, exist_ok=True)
json.dump(P129_LISTS, open(os.path.join(P129_W, 'lists.json'), 'w'))
_inf129.reset_index().to_parquet(os.path.join(P129_W, 'info.parquet'), index=False)
_hd129 = P125_F[['molecule_id', 'key', 'mkey', 'smiles', 'e1_rank', 'A_a_rank']].reset_index(drop=True)
_hd129 = _hd129.rename(columns={c: 'hd__' + c for c in _hd129.columns if c in _F129.columns})   # A_a_rank は 160 列にもある (smoke 1 回目の重複)
_ct129 = pd.concat([_hd129,
                    _F128[['e1__fz', 'e1__fr_int', 'e1__fragnet__fn_score', 'gl', 'ice']].reset_index(drop=True).add_prefix('in__'),
                    _F129.reset_index(drop=True)], axis=1)
assert _ct129.columns.is_unique, ('[p129] ctab の列名が重複', list(_ct129.columns[_ct129.columns.duplicated()]))
_ct129['s'] = _s129
for _i, _sd in enumerate(P129_FJ['seeds']):
    _ct129[f'raw_{_sd}'] = _rw129[_i]
_ct129.to_parquet(os.path.join(P129_W, 'ctab.parquet'), index=False)
_um129 = _np128.isin(_m129, list(_used129))
P129.update(rows=int(len(_D129)), ranked_rows=int(len(_R129)), why=_w129, sub=P129_SUB, used=len(_used129), sd0_rows_seed0=_sd0129,
            rx=dict(allnan=[c for c in _c129.R_MAIN if _um129.any() and _F129.loc[_um129, c].isna().all()],
                    finite={c: float(_F129.loc[_um129, c].notna().mean()) if _um129.any() else 0.0 for c in _c129.R_MAIN}),
            g0=dict(order_eq=_Loff129 == _ord129, n_mols=len(_ord129), n_diff=sum(1 for _m in set(_ord129) | set(_Loff129) if _ord129.get(_m) != _Loff129.get(_m))),
            g3=dict(set_eq=set(zip(_Gon129.m, _Gon129.k)) == set(zip(_R129.m, _R129.k)) and len(_Gon129) == len(_R129),
                    len_eq=set(_Lon129) == set(_Loff129) and all(len(_Lon129[_m]) == len(_Loff129[_m]) for _m in _Loff129),
                    top_is_e=all(P129_LISTS['on'][_m][0] == _tops129[_m] for _m in _fire129),
                    changed_eq_fired=_chg129 == _fire129),
            fire=dict(n=len(_fire129), frac=len(_fire129) / max(len(_used129), 1)),
            vs_p128_on=dict(top1_same=int(sum(1 for _m in _used129 if P129_LISTS['on'][_m][:1] == P128_LISTS['on'][_m][:1])), n=len(_used129)),
            secs_c129=round(time.time() - T129c, 1))
json.dump(P129, open('p129_health.json', 'w'), indent=1, default=str)
print('[p129] C', json.dumps({k: P129[k] for k in ('rows', 'used', 'why', 'sub', 'rx', 'g0', 'g3', 'fire', 'vs_p128_on', 'secs_c129')}, default=str), flush=True)
'''

CELL_H = H_H + ''' — 記録してから assert (落ちるときは submission.csv を消す)。採点の経路は変えない
_bad129 = []
if P129['n_models'] != 8:
    _bad129.append(f"重みの数 {P129['n_models']}")
if P121_HIDDEN and not (P129_ARM == 'lr' and P129_THETA_ON == __THETA__ and P129['sub'] == 'on'):
    _bad129.append(f"hidden で腕・θ・submission の list が規則と違う {P129_ARM} {P129_THETA_ON} {P129['sub']}")
if P129['rx']['allnan']:
    _bad129.append(f"RELX の列が C を使う行で全欠け {P129['rx']['allnan']}")
if not P129['g0']['order_eq']:
    _bad129.append(f"G0: guard(θ=0) → cut の list が c125.order と違う ({P129['g0']['n_diff']} 分子)")
for _k, _v in P129['g3'].items():
    if not _v:
        _bad129.append(f'G3: {_k} が偽')
if P129['used'] == 0:
    _bad129.append('C の list を使う分子が 0 (配線切れ)')
if P129['fire']['frac'] > 0.9:   # 全分子の発火 (C が死んだ配線) を捕まえる線。11-06 司令の判断で 0.6 → 0.9 (事後の変更・答えを変えない線):
    _bad129.append(f"発火の割合 {P129['fire']['frac']:.3f} > 0.9")   # jnp_c1 の 0.760 は手元の再生と同じ = panel の性質、250 分子の SE ~0.027 の 5 倍の余裕
if P129['used'] >= 100 and P129['fire']['n'] == 0:
    _bad129.append(f"C を使う {P129['used']} 分子で発火 0 (配線切れ)")
if P129['secs_c129'] > 300:
    _bad129.append(f"束のセルの時間 {P129['secs_c129']} s > 300")
P129.update(bad=_bad129)
json.dump(P129, open('p129_health.json', 'w'), indent=1, default=str)
print('[p129] HEALTH_FAIL' if _bad129 else '[p129] HEALTH_OK', _bad129, json.dumps({k: P129[k] for k in ('sub', 'used', 'fire', 'secs_c129')}, default=str), flush=True)
if _bad129 and os.path.exists('submission.csv'):
    os.remove('submission.csv')
assert not _bad129, _bad129
'''

LOADED_DS_OLD = "'casmi26-p125-c', 'casmi26-p128-c']   # [PROP-121] A の Dataset / [PROP-125] C の Dataset / [PROP-128] δ と守り"
LOADED_DS_NEW = "'casmi26-p125-c', 'casmi26-p128-c', 'casmi26-p129-c']   # [PROP-121] A の Dataset / [PROP-125] C の Dataset / [PROP-128] δ と守り / [PROP-129] 束"
LOADED_P_OLD = "P102L = dict(n_main=len(_LM102)"
LOADED_P_NEW = f'''# {TAG} 正の対照: casmi26-p129-c の重み 8 本 (load のセルで主プロセスが読んだ) が LOADED にあり sha256 が MANIFEST と一致
for _f129, _h129 in sorted(P129_MAN['files'].items()):
    if _f129.startswith('models/'):
        _p129 = os.path.join(P129_DIR, _f129)
        if _p129 not in _LM102 or (_LM102[_p129] or sha256(_p129)) != _h129:
            _bad102L.append(f'[p129] casmi26-p129-c の {{_f129}} が LOADED に無いか MANIFEST と違う')
''' + LOADED_P_OLD


def sha_b(b):
    return hashlib.sha256(b).hexdigest()


def code_cell(src):
    compile(src, 'p129cell', 'exec')
    return dict(cell_type='code', execution_count=None, metadata={}, outputs=[], source=src.splitlines(keepends=True))


def build(ds, theta):
    raw = BASE.read_bytes()
    assert sha_b(raw) == BASE_SHA, 'p128g の NB の sha が違う'
    nb = json.loads(raw)
    C = nb['cells']
    S = lambda c: ''.join(c['source'])  # noqa: E731
    orig = [S(c) for c in C]
    heads = {21: '# [PROP-128] δ の重み・注入の器・守りの Dataset', 22: '# [PROP-128] δ の e1 の注入', 41: '# [PROP-102p 追加] LOADED の検査',
             51: '# [PROP-128] δ のまとめた C と守り', 52: '# [PROP-026 追加] 採点経路の唯一の改変', 55: '# [PROP-128] δ と守りの健全性',
             56: '# [PROP-026 追加] 段の健全性'}
    for i, h in heads.items():
        assert orig[i].startswith(h), (i, orig[i][:80])
    assert "P128_KERNEL = 'g'" in orig[21], 'p128g の kernel が g でない'
    s41 = orig[41]
    assert s41.count(LOADED_DS_OLD) == 1 and s41.count(LOADED_P_OLD) == 1
    C[41]['source'] = s41.replace(LOADED_DS_OLD, LOADED_DS_NEW).replace(LOADED_P_OLD, LOADED_P_NEW).splitlines(keepends=True)
    compile(S(C[41]), 'cell41', 'exec')
    th = repr(float(theta))
    cl = CELL_L.replace('__P129_MAN_SHA__', ds['manifest_sha']).replace('__THETA__', th)
    assert cl.count(ds['manifest_sha']) == 1
    new = C[:22] + [code_cell(cl)] + C[22:52] + [code_cell(CELL_C)] + C[52:56] + [code_cell(CELL_H.replace('__THETA__', th))] + C[56:]
    nb['cells'] = new
    allc = [S(c) for c in new]
    idx = {k: next(i for i, s in enumerate(allc) if s.startswith(h)) for k, h in (('load', H_L), ('c', H_C), ('health', H_H))}
    code = [i for i, c in enumerate(new) if c['cell_type'] == 'code']
    cidx = {k: code.index(v) for k, v in idx.items()}
    for k, h in (('load128', heads[21]), ('e1', heads[22]), ('c128', heads[51]), ('stereo', heads[52]), ('health128', heads[55]), ('casmi', heads[56])):
        cidx[k] = code.index(next(i for i, s in enumerate(allc) if s.startswith(h)))
    assert idx == dict(load=22, c=53, health=58) and len(new) == len(C) + 3, (idx, len(new))
    assert cidx['load'] == cidx['load128'] + 1 and cidx['c'] == cidx['c128'] + 1 and cidx['stereo'] == cidx['c'] + 1, cidx
    assert cidx['health'] == cidx['health128'] + 1 and cidx['casmi'] == cidx['health'] + 1, cidx
    return nb, orig, allc, idx, cidx


def main():
    rule = json.load(open(RULE))
    theta = rule['arm']['guard']['theta']
    ds = json.load(open(EV / 'dataset.json'))
    assert ds['theta'] == theta, (ds['theta'], theta)
    km0 = json.load(open(KP / 'casmi26-p128g-src/kernel-metadata.json'))
    assert km0['enable_gpu'] is False and km0['enable_internet'] is False and km0['is_private'] is True
    nb0, orig, allc, idx, cidx = build(ds, theta)
    pre = json.dumps(nb0, indent=1, ensure_ascii=False) + '\n'
    # [PROP-131 の改修] 最後の段で p131_patch_nb.patch_nb (見出しでセルを探す形、main 2ba96751) を当てる。H は既定 (PROP-128 の健全性のセルの末尾)
    nb, pinfo, pold, pnew = patch_nb(nb0, n_code_ok=(48,))
    outd = KP / KID; outd.mkdir(parents=True, exist_ok=True)
    out = json.dumps(nb, indent=1, ensure_ascii=False) + '\n'
    (outd / NBNAME).write_text(out)
    km = dict(km0, id=f'kanekotakafumi/{KID}', title=KID, code_file=NBNAME,
              dataset_sources=list(km0['dataset_sources']) + ['kanekotakafumi/casmi26-p129-c'])
    json.dump(km, open(outd / 'kernel-metadata.json', 'w'), indent=1)
    diff = '\n'.join(difflib.unified_diff('\n'.join(f'### cell {k}\n' + s for k, s in enumerate(orig)).split('\n'),
                                          '\n'.join(f'### cell {k}\n' + s for k, s in enumerate(allc)).split('\n'),
                                          'p128g (f5b423ec)', 'p129', lineterm='', n=1))
    EV.mkdir(parents=True, exist_ok=True)
    (EV / 'nb_diff.txt').write_text(diff + '\n')
    d131 = '\n'.join(difflib.unified_diff('\n'.join(f'### code {k}\n' + s for k, s in enumerate(pold)).split('\n'),
                                         '\n'.join(f'### code {k}\n' + s for k, s in enumerate(pnew)).split('\n'),
                                         'p129 (改修の前)', 'p129 + p131_patch_nb', lineterm='', n=1))
    (EV / 'nb_diff_p131.txt').write_text(d131 + '\n')
    res = dict(base=str(BASE), base_sha=BASE_SHA, manifest_sha=ds['manifest_sha'], theta=theta, kernel_id=km['id'], out=str(outd / NBNAME),
               pre131_sha=sha_b(pre.encode()), out_sha=sha_b(out.encode()), cells=idx, code_cells=cidx,
               p131=dict(patch_nb_sha=sha_b((WT / 'scripts/p131_patch_nb.py').read_bytes()), **pinfo),
               fire_line=dict(frac_max=0.9, was=0.6, why='11-06 司令の判断: 事前登録の外の NB の健全性の線、答え・判定を変えない。jnp_c1 0.760 = 手元の再生と同じ'), n_cells=len(allc), dataset_sources=km['dataset_sources'])
    json.dump(res, open(EV / 'make_nb.json', 'w'), indent=1, ensure_ascii=False)
    print('[p129 make_nb]', json.dumps(res, ensure_ascii=False))


if __name__ == '__main__':
    main()
