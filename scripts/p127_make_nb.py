"""PROP-127 段 2: PROP-125 の C の NB (casmi26-p125b-src、sha 97635858 = R4 を通った版 2、触らない) を複製し、β″_abs の重み 8 本と守りの 1 段を挿す (push はしない)。

挿すもの (序数は p125b の NB の 0 始まりの cell 番号。PROP-125 の cell は LOADED の 1 行の追加のほか変えない、§2.2):
  load のセル     : 20 (PROP-125 の load) の後。P127_ARM・P127_GUARD_THETA・casmi26-p127-c の MANIFEST (sha を NB に固定)・c127・重み 8 本 (S5 はここで発火)
  LOADED (39)     : _DS103 に casmi26-p127-c、重み 8 本が LOADED にあり sha256 が MANIFEST と一致する正の対照
  C127 のセル     : 48 (PROP-125 の C) の後・49 (stereo 除去) の前。s̄ (確率の平均)・r̄ (raw の平均) → c127.ranked_table → guard (θ=0 と θ=1) → cut
                    → PROP-125 と同じ α_d に戻す分子・fill_short → submission.csv を on (既定) / off の list で置き換え
  健全性のセル    : 51 (PROP-125 の C の健全性) の後・52 (段の健全性) の前。記録してから assert
  kernel-metadata : casmi26-p127-src (P125_ARM は p125b の既定 bp_allow のまま = PROP-125 の C の表と健全性をそのまま通す)、dataset_sources に casmi26-p127-c
code cell の序数: stereo 除去 37 → 39、A・α_d の健全性 38 → 40、C の健全性 39 → 41、C127 の健全性 42、段の健全性 40 → 43 (p127_usable.py)
出力: data/processed/kaggle_push/casmi26-p127-src/{casmi26-p127.ipynb,kernel-metadata.json}、evidence experiments/evidence/p127-smoke/make_nb.json・nb_diff.txt
usage: scripts/run_limited.sh --cores 1 .venv/bin/python scripts/p127_make_nb.py
"""
import difflib, hashlib, json
from pathlib import Path

WT = Path(__file__).resolve().parent.parent
MAIN = (WT / 'data').resolve()
KP = MAIN / 'processed/kaggle_push'
BASE = KP / 'casmi26-p125b-src/casmi26-p125b.ipynb'
BASE_SHA = '97635858722f26e99b5493046457cdaace22fc0a84f84c03dd4b196173f898d2'
EV = WT / 'experiments/evidence/p127-smoke'
TAG = '[PROP-127]'
H_L = f'# {TAG} β″_abs の重みと守りの Dataset'
H_C = f'# {TAG} β″_abs のまとめた C と守り'
H_H = f'# {TAG} 守りの健全性'
KID, NBNAME = 'casmi26-p127-src', 'casmi26-p127.ipynb'

CELL_L = H_L + ''' — PROP-125 の load のセルの後。重み 8 本・c127 の sha を MANIFEST と NB の固定値で照合する (S5 の fault はここで発火)
P127_ARM = os.environ.get('P127_ARM', 'b2_abs')   # 腕は β″_abs だけ (p127-rule arm)
assert P127_ARM == 'b2_abs', f'[p127] P127_ARM が不正 {P127_ARM}'
_th127 = os.environ.get('P127_GUARD_THETA', '1')   # 1 = 守り on (θ = 1、p127-rule guard.theta)、off = β″_abs のまとめた C の list そのもの (G0)
assert _th127 in ('1', 'off'), f'[p127] P127_GUARD_THETA が不正 {_th127}'
P127_GUARD = _th127 != 'off'
P127_THETA_ON = 1.0
assert not P121_HIDDEN or P127_GUARD, '[p127] hidden で守りが off'
P127_DIR = os.path.dirname(find('casmi26-p127-c/MANIFEST.json'))
P127_MAN = json.load(open(os.path.join(P127_DIR, 'MANIFEST.json')))
P127_MAN_SHA = '__P127_MAN_SHA__'   # NB を Dataset の版に縛る
assert sha256(os.path.join(P127_DIR, 'MANIFEST.json')) == P127_MAN_SHA, ('[p127] casmi26-p127-c の MANIFEST の版が NB と違う', sha256(os.path.join(P127_DIR, 'MANIFEST.json'))[:12])
_bad127m = [f for f, h in sorted(P127_MAN['files'].items()) if not os.path.isfile(os.path.join(P127_DIR, f)) or sha256(os.path.join(P127_DIR, f)) != h]
assert not _bad127m and len(P127_MAN['files']) == P127_MAN['n_files'] and len(P127_MAN['models']) == 8, ('[p127] casmi26-p127-c のファイルが MANIFEST と違う', _bad127m)
_dwb127 = sys.dont_write_bytecode; sys.dont_write_bytecode = True
sys.path.insert(0, P127_DIR)
import c127 as _c127
sys.path.remove(P127_DIR); sys.dont_write_bytecode = _dwb127
assert _c127.VERSION == P127_MAN['c127_version'], (_c127.VERSION, P127_MAN['c127_version'])
assert os.path.realpath(_c127.__file__).startswith(os.path.realpath(P127_DIR) + os.sep), ('[p127] c127 が Dataset の外から読まれた', _c127.__file__)
P127_B = [_lgb125.Booster(model_file=os.path.join(P127_DIR, 'models', f'b2_abs_s{_s}.txt')) for _s in _CF125.SEEDS]
for _b127 in P127_B:   # β″_abs の列 = β′ の 28 列 (p123_fit.F_ABS == p122_fit.F_ALLOW)、木 193
    assert _b127.feature_name() == _CF125.F_ALLOW, ('[p127] 重みの特徴が F_ALLOW と違う', _b127.feature_name()[:5])
    assert _b127.current_iteration() == 193, ('[p127] 木の数が違う', _b127.current_iteration())
P127 = dict(arm=P127_ARM, guard=P127_GUARD, theta_on=P127_THETA_ON, hidden=P121_HIDDEN, man_sha=P127_MAN_SHA[:16], c127=_c127.VERSION,
            n_models=len(P127_B), p125_arm=P125_ARM)
json.dump(P127, open('p127_health.json', 'w'), indent=1, default=str)
print('[p127] LOAD', json.dumps(P127, default=str), flush=True)
'''

CELL_C = H_C + ''' — PROP-125 の C のセルの後・stereo 除去の前。8 本の確率の平均 s̄ で並べ raw の平均 r̄ で守りの差 (p127-rule aggregate・guard)。
# C の表 (P125_F)・α_d に戻す分子 (P125_FB125)・C の表に居ない分子・fill_short は PROP-125 と同じ。off (θ = 0) と on (θ = 1) の両方の list を毎回作って保存し、
# off の list = c125.order(P125_F, s̄) を全分子で確かめる (G0)。submission.csv は P127_GUARD で on / off の list に置き換える
import numpy as _np127
T127c = time.time()
_X127 = P125_F[_CF125.F_ALLOW]
_pr127 = _np127.array([_b.predict(_X127) for _b in P127_B])
_rw127 = _np127.array([_b.predict(_X127, raw_score=True) for _b in P127_B])
_D127 = pd.DataFrame(dict(m=P125_F.molecule_id.values, s=_pr127.mean(axis=0), r=_rw127.mean(axis=0), a=P125_F.A_a_rank.values,
                          k=P125_F.mkey.fillna('#' + P125_F.key.astype(str)).values, e1top=(P125_F.e1_rank == 1).values,
                          smiles=P125_F.smiles.values, _row=_np127.arange(len(P125_F))))
_R127 = _c127.ranked_table(_D127)                        # smiles の無い行を除く → s̄ の降順・同点 A_a_rank → metric key の重複除去
_Gon127, _inf127 = _c127.guard(_R127, P127_THETA_ON)    # G3 型の assert (発火した分子の 1 位 = e1 の 1 位・本数) は guard の中
_Goff127, _ = _c127.guard(_R127, 0.0)
def _lists127(G):
    G = _c127.cut(G)
    return {m: list(g.smiles.values) for m, g in G.groupby('m', sort=False)}
_Loff127, _Lon127 = _lists127(_Goff127), _lists127(_Gon127)
_ord127 = _CF125.order(P125_F, _D127.s.values)
_tops127 = _Gon127[_Gon127.pos == 1].set_index('m').smiles.to_dict()
P127_LISTS, _w127 = {'off': {}, 'on': {}}, {}
for _nm, _L in (('off', _Loff127), ('on', _Lon127)):
    _w = dict(c=0, capped=0, not_in_c=0, filled_mols=0, filled_rows=0)
    for _m in _alp125:
        if _m in P125_FB125:
            P127_LISTS[_nm][_m] = list(_alp125[_m]); _w['capped'] += 1
        elif not _L.get(_m):
            P127_LISTS[_nm][_m] = list(_alp125[_m]); _w['not_in_c'] += 1
        else:
            P127_LISTS[_nm][_m], _nf = _CF125.fill_short(_L[_m], _alp125[_m], _mk125)
            _w['c'] += 1; _w['filled_mols'] += int(_nf > 0); _w['filled_rows'] += _nf
    _w127[_nm] = _w
_used127 = {_m for _m in _alp125 if _m not in P125_FB125 and _Lon127.get(_m)}
_fire127 = set(_inf127.index[_inf127.fire.values].astype(str)) & _used127
_chg127 = {_m for _m in _alp125 if P127_LISTS['on'][_m] != P127_LISTS['off'][_m]}
_eg127 = _inf127[_inf127.e_pos >= 2]
_dth127 = (_eg127.gap - P127_THETA_ON).abs()
P127_SUB = 'on' if P127_GUARD else 'off'
pd.DataFrame([(m, ';'.join(P127_LISTS[P127_SUB][str(m)])) for m in _fsa125.molecule_id], columns=['molecule_id', 'smiles']).to_csv('submission.csv', index=False)
P127_W = os.path.abspath('p127'); os.makedirs(P127_W, exist_ok=True)
json.dump(P127_LISTS, open(os.path.join(P127_W, 'lists.json'), 'w'))
_inf127.reset_index().to_parquet(os.path.join(P127_W, 'info.parquet'), index=False)
_ct127 = P125_F[['molecule_id', 'key', 'mkey', 'smiles', 'e1_rank', 'A_a_rank']].copy()
_ct127['s'] = _D127.s.values; _ct127['r'] = _D127.r.values
for _i, _sd in enumerate(_CF125.SEEDS):
    _ct127[f'p_{_sd}'] = _pr127[_i]; _ct127[f'raw_{_sd}'] = _rw127[_i]
_ct127.to_parquet(os.path.join(P127_W, 'ctab.parquet'), index=False)
P127.update(rows=int(len(_D127)), ranked_rows=int(len(_R127)), why=_w127, sub=P127_SUB, used=len(_used127),
            g0=dict(order_eq=_Loff127 == _ord127, n_mols=len(_ord127),
                    n_diff=sum(1 for _m in set(_ord127) | set(_Loff127) if _ord127.get(_m) != _Loff127.get(_m))),
            g3=dict(set_eq=set(zip(_Gon127.m, _Gon127.k)) == set(zip(_R127.m, _R127.k)) and len(_Gon127) == len(_R127),
                    len_eq=set(_Lon127) == set(_Loff127) and all(len(_Lon127[_m]) == len(_Loff127[_m]) for _m in _Loff127),
                    top_is_e=all(P127_LISTS['on'][_m][0] == _tops127[_m] for _m in _fire127),
                    changed_eq_fired=_chg127 == _fire127),
            fire=dict(n=len(_fire127), frac=len(_fire127) / max(len(_used127), 1), mols=sorted(_fire127)[:50],
                      gap_neg=int(sum(1 for _m in _fire127 if _inf127.loc[_m, 'gap'] < 0)),
                      e_pos_hist={int(k): int(v) for k, v in _inf127.loc[sorted(_fire127), 'e_pos'].value_counts().items()} if _fire127 else {}),
            no_e=int(sum(1 for _m in _used127 if _inf127.e_pos.get(_m, 0) == 0)), e_top1=int(sum(1 for _m in _used127 if _inf127.e_pos.get(_m, 0) == 1)),
            boundary=dict(tol=int((_dth127 <= _c127.gap_tol(_eg127.w_r, _eg127.e_r)).sum()), le_1e9=int((_dth127 <= 1e-9).sum()),
                          le_1e6=int((_dth127 <= 1e-6).sum()), le_1e3=int((_dth127 <= 1e-3).sum()), n_e_pos2=int(len(_eg127))),
            secs_c127=round(time.time() - T127c, 1))
json.dump(P127, open('p127_health.json', 'w'), indent=1, default=str)
print('[p127] C', json.dumps({k: P127[k] for k in ('rows', 'used', 'why', 'sub', 'g0', 'g3', 'fire', 'no_e', 'boundary', 'secs_c127')}, default=str), flush=True)
'''

CELL_H = H_H + ''' — 記録してから assert (落ちるときは submission.csv を消す)。採点の経路は変えない。key の重複・空の list・分子の集合は PROP-125 の健全性が最終の list で見る
_bad127 = []
_hid127 = dict(arm=P127_ARM, guard=P127_GUARD, theta_on=P127_THETA_ON, sub=P127['sub'])
P127['health_in'] = _hid127
if P127['n_models'] != 8:
    _bad127.append(f"重みの数 {P127['n_models']}")
if P121_HIDDEN and not (P127_ARM == 'b2_abs' and P127_GUARD and P127_THETA_ON == 1.0 and P127['sub'] == 'on'):
    _bad127.append(f'hidden で腕・θ・submission の list が規則と違う {_hid127}')
if not P127['g0']['order_eq']:
    _bad127.append(f"G0: guard(θ=0) → cut の list が c125.order と違う ({P127['g0']['n_diff']} 分子)")
for _k, _v in P127['g3'].items():
    if not _v:
        _bad127.append(f'G3: {_k} が偽')
if P127['used'] == 0:
    _bad127.append('C の list を使う分子が 0 (配線切れ)')
if P127['fire']['frac'] > 0.5:   # R3: 全分子の発火を捕まえる広い線
    _bad127.append(f"発火の割合 {P127['fire']['frac']:.3f} > 0.5")
if P127['used'] >= 100 and P127['fire']['n'] == 0:   # R3: 配線切れ = 発火 0。visible (12 分子)・mb32 は期待の発火が 1 未満なので数えない
    _bad127.append(f"C を使う {P127['used']} 分子で発火 0 (配線切れ)")
if P127['sub'] not in ('on', 'off') or (P127['sub'] == 'on') != P127_GUARD:
    _bad127.append(f"submission の list が P127_GUARD と違う ({P127['sub']}, {P127_GUARD})")
P127.update(bad=_bad127)
json.dump(P127, open('p127_health.json', 'w'), indent=1, default=str)
print('[p127] HEALTH_FAIL' if _bad127 else '[p127] HEALTH_OK', _bad127, json.dumps({k: P127[k] for k in ('sub', 'used', 'fire', 'no_e')}, default=str), flush=True)
if _bad127 and os.path.exists('submission.csv'):
    os.remove('submission.csv')
assert not _bad127, _bad127
'''

LOADED_DS_OLD = "'casmi26-p125-c']   # [PROP-121] A の Dataset / [PROP-125] C の Dataset"
LOADED_DS_NEW = "'casmi26-p125-c', 'casmi26-p127-c']   # [PROP-121] A の Dataset / [PROP-125] C の Dataset / [PROP-127] β″_abs と守り"
LOADED_P_OLD = "P102L = dict(n_main=len(_LM102)"
LOADED_P_NEW = f'''# {TAG} 正の対照: casmi26-p127-c の重み 8 本 (load のセルで主プロセスが読んだ) が LOADED にあり sha256 が MANIFEST と一致
for _f127, _h127 in sorted(P127_MAN['files'].items()):
    if _f127.startswith('models/'):
        _p127 = os.path.join(P127_DIR, _f127)
        if _p127 not in _LM102 or (_LM102[_p127] or sha256(_p127)) != _h127:
            _bad102L.append(f'[p127] casmi26-p127-c の {{_f127}} が LOADED に無いか MANIFEST と違う')
''' + LOADED_P_OLD


def sha_b(b):
    return hashlib.sha256(b).hexdigest()


def code_cell(src):
    compile(src, 'p127cell', 'exec')
    return dict(cell_type='code', execution_count=None, metadata={}, outputs=[], source=src.splitlines(keepends=True))


def build(ds):
    raw = BASE.read_bytes()
    assert sha_b(raw) == BASE_SHA, 'p125b の NB の sha が違う'
    nb = json.loads(raw)
    C = nb['cells']
    S = lambda c: ''.join(c['source'])
    orig = [S(c) for c in C]
    heads = {20: '# [PROP-125] C の Dataset と腕', 39: '# [PROP-102p 追加] LOADED の検査', 48: '# [PROP-125] C の表と 2 腕の list',
             49: '# [PROP-026 追加] 採点経路の唯一の改変', 51: '# [PROP-125] C の健全性', 52: '# [PROP-026 追加] 段の健全性'}
    for i, h in heads.items():
        assert orig[i].startswith(h), (i, orig[i][:80])
    assert "P125_ARM = os.environ.get('P125_ARM', 'bp_allow')" in orig[20], 'p125b の既定の腕が bp_allow でない'
    s39 = orig[39]
    assert s39.count(LOADED_DS_OLD) == 1 and s39.count(LOADED_P_OLD) == 1
    C[39]['source'] = s39.replace(LOADED_DS_OLD, LOADED_DS_NEW).replace(LOADED_P_OLD, LOADED_P_NEW).splitlines(keepends=True)
    compile(S(C[39]), 'cell39', 'exec')
    cl = CELL_L.replace('__P127_MAN_SHA__', ds['manifest_sha'])
    assert cl.count(ds['manifest_sha']) == 1
    new = C[:21] + [code_cell(cl)] + C[21:49] + [code_cell(CELL_C)] + C[49:52] + [code_cell(CELL_H)] + C[52:]
    nb['cells'] = new
    allc = [S(c) for c in new]
    idx = {k: next(i for i, s in enumerate(allc) if s.startswith(h)) for k, h in (('load', H_L), ('c', H_C), ('health', H_H))}
    code = [i for i, c in enumerate(new) if c['cell_type'] == 'code']
    cidx = {k: code.index(v) for k, v in idx.items()}
    st = next(i for i, s in enumerate(allc) if s.startswith(heads[49]))
    cidx.update(stereo=code.index(st), casmi=code.index(next(i for i, s in enumerate(allc) if s.startswith(heads[52]))))
    assert idx == dict(load=21, c=50, health=54) and len(new) == len(C) + 3, (idx, len(new))
    assert cidx == dict(load=cidx['load'], c=38, health=42, stereo=39, casmi=43), cidx
    return nb, orig, allc, idx, cidx


def main():
    ds = json.load(open(EV / 'dataset.json'))
    nb, orig, allc, idx, cidx = build(ds)
    outd = KP / KID; outd.mkdir(parents=True, exist_ok=True)
    out = json.dumps(nb, indent=1, ensure_ascii=False) + '\n'
    (outd / NBNAME).write_text(out)
    km0 = json.load(open(KP / 'casmi26-p125b-src/kernel-metadata.json'))
    assert km0['enable_gpu'] is False and km0['enable_internet'] is False and km0['is_private'] is True
    km = dict(km0, id=f'kanekotakafumi/{KID}', title=KID, code_file=NBNAME, dataset_sources=list(km0['dataset_sources']) + ['kanekotakafumi/casmi26-p127-c'])
    json.dump(km, open(outd / 'kernel-metadata.json', 'w'), indent=1)
    diff = '\n'.join(difflib.unified_diff('\n'.join(f'### cell {k}\n' + s for k, s in enumerate(orig)).split('\n'),
                                          '\n'.join(f'### cell {k}\n' + s for k, s in enumerate(allc)).split('\n'),
                                          'p125b (97635858)', 'p127', lineterm='', n=1))
    EV.mkdir(parents=True, exist_ok=True)
    (EV / 'nb_diff.txt').write_text(diff + '\n')
    res = dict(base=str(BASE), base_sha=BASE_SHA, manifest_sha=ds['manifest_sha'], kernel_id=km['id'], out=str(outd / NBNAME), out_sha=sha_b(out.encode()),
               cells=idx, code_cells=cidx, n_cells=len(allc), dataset_sources=km['dataset_sources'])
    json.dump(res, open(EV / 'make_nb.json', 'w'), indent=1, ensure_ascii=False)
    print('[p127 make_nb]', json.dumps(res, ensure_ascii=False))


if __name__ == '__main__':
    main()
