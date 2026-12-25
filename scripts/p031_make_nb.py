"""PROP-031: 公開 huseyinemreaksoy/casmi26-v4n-fusion-pubchem-on-public-0-421 (Version 1 = LB 0.420) の複製 NB を作る。

元の 10 セル (v1、全てコード) は 1 文字も変えない (セル数・順・source の sha256 を assert)。足すセル:
  - SMOKE switch (v1 の cell 3) の直前: 主 rdkit の期待値 / [fullsmoke のみ] KAGGLE_IS_COMPETITION_RERUN=1
  - fusion (v1 の cell 9) の直前: sample_submission と test の molecule_id の一致 (PROP-026 と同じ文字列)
  - 末尾: stereo 除去 (PROP-026 と同じ処理、この NB は /kaggle/working/submission.csv に書くので path だけ変える) → 健全性
健全性は PROP-031 §2 (設計レビュー B1-B3・R1・R7 を反映)。場面は 3 つ: commit (可視・12 分子・join の gate 無し) /
fullsmoke (可視 400 分子・IS_RERUN=True で gate あり、全分子が library 一致) / hidden (_sig で判定)。
usage: .venv/bin/python scripts/p031_make_nb.py --mode {submit,fullsmoke} --out <dir> --slug <kernel slug>
"""
import argparse, hashlib, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import p026_make_nb as p026

SRC = os.path.join(ROOT, 'data/external/pub420/hus420/hus_v1.ipynb')   # experiments/evidence/p031-s1/version_check.py で取得
SRC_NB_SHA = None                       # main で versions.json の v1 と照合する
N_CELLS, IDX_SMOKE, IDX_FUSION = 10, 3, 9
DOCKER = 'gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461'   # 作者の v1-v5
DATASETS = ['kanekotakafumi/casmi26-p026-b420-assets', 'kanekotakafumi/casmi26-p026-pctier', 'metric/rdkit-2026-3-3-wheel']

CONF_CELL = '''# [PROP-031 追加] 健全性 assert の期待値 (採点の経路は変えない)
CASMI_RDKIT_MAIN = '2026.03.3'   # 元の NB も assert する (metric の pin)
CASMI_PY = (3, 12)               # 作者の commit log: cp312 wheel・torch 2.10.0+cu128
'''

STEREO_CELL = p026.STEREO_CELL.replace("pd.read_csv('submission.csv')", "pd.read_csv(os.path.join(WORK, 'submission.csv'))") \
    .replace("_fs1.to_csv('submission.csv', index=False)", "_fs1.to_csv(os.path.join(WORK, 'submission.csv'), index=False)") \
    .replace('# [PROP-026 追加]', '# [PROP-031 追加 (PROP-026 と同じ処理、path だけ WORK 基準)]')
assert STEREO_CELL.count('os.path.join(WORK') == 2

HEALTH_CELL = '''# [PROP-031 追加] 段の健全性 — 記録してから assert する。採点の経路は変えない
# 場面: commit (可視、IS_RERUN False、12 分子、join の gate 無し) / fullsmoke (可視、IS_RERUN True、全分子 library 一致) / hidden (_sig で判定)
import rdkit as _rd, platform as _pf
_F = 0.9
_n_mol = int(te.molecule_id.nunique())
_hidden = _sig != '654e030e4173780e945252b4a5adf70b'
_scene = 'hidden' if _hidden else ('fullsmoke' if IS_RERUN else 'commit')
_fs = pd.read_csv(os.path.join(WORK, 'submission.csv'))
_lists = _fs.smiles.fillna('').map(lambda s: [x for x in s.split(';') if x])
def _meta(p):
    try:
        return json.load(open(p))
    except Exception as e:
        return dict(status=f'missing {e!r}')
_im = _meta(os.path.join(WORK, 'ice_work', 'ice_out.json.meta.json'))
_gm = _meta(os.path.join(WORK, 'gl_work', 'gl_out.json.meta.json'))
_cov = lambda d: isinstance(d, dict) and any(v is not None for v in d.values())
_lib = {str(m): float(v[2]) for m, v in BASE.items()}
_covered = [it['mid'] for it in (items or []) if it.get('spectra')]
_cov_nonlib = [m for m in _covered if _lib.get(m, 0.0) < LIB_TAU]
_den = _cov_nonlib if len(_cov_nonlib) >= 10 else _covered       # ICE は library 非一致から採点し、時間予算で打ち切る (B2)
_ice_ok = [m for m in _den if _cov(ICE_SCORES.get(m))]
_gl_ok = [m for m in _den if _cov(GL_SCORES.get(m))]
_pop_den = sum(1 for v in BASE.values() if len(v[3]) > 1 and len(v) > 5)
_join_den_commit = sum(1 for m, p in PC_DEEP.items() if p.get('pc'))
_join_den_hidden = sum(1 for m, p in PC_DEEP.items() if p.get('pc') and _lib.get(str(m), 1.0) < CFG['PC_JOIN_MAX_LIB'])
_H = dict(
    scene=_scene, n_mol=_n_mol, is_rerun=bool(IS_RERUN), hidden=_hidden, ice_budget=ICE_BUDGET, secs=round(time.time() - T0),
    rdkit_main=_rd.__version__, python=_pf.python_version(), torch=torch.__version__,
    gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    eng_nonempty=sum(1 for v in ENG.values() if v.get('smiles')), pc_lists=len(PC), pc_deep=len(PC_DEEP),
    base_nonempty=sum(1 for v in BASE.values() if v[0]), n_errors=int(n_err), n_rk_err=int(n_rk_err),
    fp_bank=list(_fp), pool_pop=None if POOL_POP is None else int(len(POOL_POP)),
    join_rows=int(n_join), join_mol=int(n_join_mol), join_err=int(n_join_err),
    join_den_commit=_join_den_commit, join_den_hidden=_join_den_hidden,
    ice_meta={k: _im.get(k) for k in ('status', 'n_mols', 'n_mols_covered', 'n_mols_scored', 'n_cands', 'n_scored', 'seconds')},
    gl_meta={k: _gm.get(k) for k in ('status', 'n_mols', 'n_mols_covered', 'n_mols_scored', 'n_cands', 'n_scored', 'seconds')},
    ice_covered=len(_covered), ice_covered_nonlib=len(_cov_nonlib), ice_den=len(_den), ice_scored_den=len(_ice_ok), gl_scored_den=len(_gl_ok),
    frag_mols=len(FRAG), pop_den=_pop_den, fstats=FSTATS,
    sub_rows=len(_fs), sub_cco_only=int((_lists.map(lambda l: l == ['CCO'] or len(l) == 0)).sum()),
    sub_len_mean=float(_lists.map(len).mean()), sub_with_stereo=int(_fs.smiles.fillna('').str.contains(r'[@/\\\\]').sum()),
    stereo=STEREO_STATS,
)
json.dump(_H, open(os.path.join(WORK, 'casmi_health.json'), 'w'), indent=1, default=str)
print('[casmi] HEALTH', json.dumps(_H, default=str))
_bad = []
if _rd.__version__ != CASMI_RDKIT_MAIN: _bad.append(f'rdkit_main {_rd.__version__}')
if tuple(sys.version_info[:2]) != CASMI_PY: _bad.append(f'python {_pf.python_version()} (作者は 3.12)')
if _H['eng_nonempty'] < _F * _n_mol: _bad.append('engine2 の list が分子数に足りない')
if _H['pc_lists'] < _F * _n_mol: _bad.append('PubChem channel の list が分子数に足りない')
if _H['pc_deep'] < _F * _n_mol: _bad.append('join 用の深い PubChem list が分子数に足りない')
if _H['base_nonempty'] < _F * _n_mol: _bad.append('engine1 の list が分子数に足りない')
if _scene == 'hidden':
    if _H['n_errors'] > (1 - _F) * _n_mol: _bad.append('engine1 の ERROR が多い')
elif _H['n_errors'] != 0: _bad.append('可視 test で engine1 の ERROR がある (R7)')
if _H['n_rk_err'] != 0: _bad.append('ranker の fallback がある')
if not (len(_fp) == 1 and _fp[0].endswith('fpnet_full1.pt')): _bad.append(f'engine1 の FP bank が full1 でない {_fp}')
if POOL_POP is None: _bad.append('人気度 prior が読めていない')
if _H['join_err'] > (1 - _F) * _n_mol: _bad.append('PubChem join の失敗が多い')
if _scene == 'commit' and _H['join_mol'] < _F * max(_join_den_commit, 1): _bad.append('commit (gate 無し) で join の注入分子が足りない')
if _scene == 'hidden' and _join_den_hidden >= 10 and _H['join_mol'] < 0.5 * _join_den_hidden: _bad.append('hidden で join の注入分子が少ない (R1)')
for _nm, _m, _ok in (('ICE', _im, _ice_ok), ('GLACIER', _gm, _gl_ok)):
    if _m.get('status') != 'ok': _bad.append(f'{_nm} の meta status {_m.get("status")}')
    if _scene == 'hidden':
        if len(_den) >= 10 and len(_ok) < 1: _bad.append(f'hidden で {_nm} の採点分子が 0')
    elif len(_ok) < _F * len(_den): _bad.append(f'{_nm} の採点分子 {len(_ok)} が被覆 {len(_den)} に足りない')
_ice_A = FSTATS.get('ice', {}).get('molecules', 0)
if _ice_A < _F * len([m for m in BASE if _cov(ICE_SCORES.get(str(m)))]): _bad.append(f'段 A の ICE 並べ替えが落ちている ({_ice_A}) (B3)')
if FSTATS.get('pop', {}).get('molecules', 0) < _F * _pop_den: _bad.append('人気度 prior の並べ替えが落ちている (B3)')
if _H['frag_mols'] < _F * _n_mol: _bad.append('断片の採点分子が足りない')
if _H['sub_rows'] != len(samp): _bad.append('submission の行数が sample_submission と違う')
if _H['sub_with_stereo'] != 0: _bad.append('提出に stereo が残っている')
if int(_lists[_fs.molecule_id.astype(str).isin(set(te.molecule_id.astype(str)))].map(lambda l: l == ['CCO'] or len(l) == 0).sum()) > (1 - _F) * _n_mol: _bad.append('CCO だけ (空) の分子が多い')
# 可視 test は train の抜粋で library が自分を引く → merge・join の gate は hidden でだけ動く (B1)
if _hidden and FSTATS['merge'].get('untouched', 0) >= _n_mol: _bad.append('hidden で PubChem merge が 1 分子も動いていない')
print('[casmi] HEALTH_FAIL' if _bad else '[casmi] HEALTH_OK', _bad)
assert not _bad, _bad
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['submit', 'fullsmoke'], required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--slug', required=True, help='kernel slug (kanekotakafumi/<slug>)')
    a = ap.parse_args()
    raw = open(SRC, 'rb').read()
    ver = json.load(open(os.path.join(ROOT, 'experiments/evidence/p031-s1/versions.json')))
    assert hashlib.sha256(raw).hexdigest() == ver['v1']['nb_sha256'], '元の NB が version_check で取った v1 と違う'
    assert ver['_same_code_all_versions'] and ver['_same_sources_all_versions']
    assert ver['v1']['docker_image'] == DOCKER, ver['v1']['docker_image']
    nb = json.loads(raw)
    cells = nb['cells']
    assert len(cells) == N_CELLS and all(c['cell_type'] == 'code' for c in cells), len(cells)
    assert 'SMOKE switch' in ''.join(cells[IDX_SMOKE]['source'])
    assert '# fusion_core:' in ''.join(cells[IDX_FUSION]['source'])
    src_sha = [hashlib.sha256(''.join(c['source']).encode()).hexdigest() for c in cells]
    assert src_sha == ver['v1']['code_sha256']
    new = []
    for i, c in enumerate(cells):
        c = dict(c, outputs=[], execution_count=None)
        if i == IDX_SMOKE:
            new.append(p026.code_cell(CONF_CELL))
            if a.mode == 'fullsmoke':
                new.append(p026.code_cell(p026.FULL_CELL))
        if i == IDX_FUSION:
            new.append(p026.code_cell(p026.IDS_CELL))
        new.append(c)
    new.append(p026.code_cell(STEREO_CELL))
    new.append(p026.code_cell(HEALTH_CELL))
    added = ('# [PROP-026 追加', '# [PROP-031 追加')
    kept = [hashlib.sha256(''.join(c['source']).encode()).hexdigest() for c in new if not ''.join(c['source']).startswith(added)]
    assert kept == src_sha, '元のセルが変わった'
    nb['cells'] = new
    assert nb['metadata'].get('language_info', {}).get('name', '') in ('', 'python'), nb['metadata']
    nb['metadata'].pop('language_info', None)   # PROP-026 と同じ (language_info があると起動直後に ERROR になった)
    os.makedirs(a.out, exist_ok=True)
    name = 'casmi26-p031-hus420.ipynb'
    json.dump(nb, open(os.path.join(a.out, name), 'w'), indent=1, ensure_ascii=False)
    md = dict(id=f'kanekotakafumi/{a.slug}', title=a.slug, code_file=name, language='python', kernel_type='notebook',
              is_private=True, enable_gpu=True, enable_tpu=False, enable_internet=False, keywords=[],
              dataset_sources=DATASETS, kernel_sources=[], competition_sources=['enveda-CASMI26-molecule-id-mass-spectra'],
              model_sources=[], docker_image=DOCKER, machine_shape='NvidiaTeslaT4')
    json.dump(md, open(os.path.join(a.out, 'kernel-metadata.json'), 'w'), indent=1)
    info = dict(src=os.path.relpath(SRC, ROOT), src_sha256=ver['v1']['nb_sha256'], mode=a.mode, slug=a.slug,
                n_cells_src=len(cells), n_cells_out=len(new), docker=DOCKER, datasets=DATASETS, src_cell_sha256=src_sha)
    json.dump(info, open(os.path.join(a.out, 'nb_build.json'), 'w'), indent=1)
    print(json.dumps({k: v for k, v in info.items() if k != 'src_cell_sha256'}))


if __name__ == '__main__':
    main()
