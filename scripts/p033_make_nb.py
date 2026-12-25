"""PROP-033: 公開 rajrajak99/casmi26-apex-v180-sovereign-titan (v1、= lszlst b429 v1) の複製 NB を作る。

v180 の 21 セルは 1 文字も変えない (NB 全体の sha256 を versions.json と照合し、セルごとの sha256 を assert)。
セルの並びは b421 と同じ (SMOKE switch = cell 4、merge = cell 17、融合 = cell 19) なので、足すセルは PROP-029 と同じ:
  - 先頭: GPU ガード (scripts/p032_guard.py、API で置く CPU の v1 を即終了)
  - SMOKE switch の前: 主 rdkit の期待値 (2025.03.6、作者 log) / [fullsmoke のみ] KAGGLE_IS_COMPETITION_RERUN=1
  - merge の前: sample と test の molecule_id の一致
  - cell 19 (融合・DreaMS・pool 充填) の後: stereo 除去 → 健全性 (p029 の検査 + v180 の部品の検査、設計レビュー B1・B2・R8)
kernel-metadata は src 方式 (CPU のみ、machine_shape 無し。ユーザーが Web で Edit → GPU T4 → Save Version)。
資産は A (b421s) と同じ private 2 個・同じ image (PROP-033 §1)。
usage: .venv/bin/python scripts/p033_make_nb.py --mode {submit,fullsmoke} --out <dir> --slug <kernel slug>
"""
import argparse, hashlib, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import p026_make_nb as p026
import p029_make_nb as p029
from p032_guard import GUARD_CELL

KID = 'rajrajak99/casmi26-apex-v180-sovereign-titan'
SRC = os.path.join(ROOT, 'data/external/pub433/rajrajak99__casmi26-apex-v180-sovereign-titan/v1.ipynb')   # experiments/evidence/p033-s1/version_check.py
VERSIONS = os.path.join(ROOT, 'experiments/evidence/p033-s1/versions.json')
N_CELLS, IDX_SMOKE, IDX_MERGE, IDX_FUSE = 21, 4, 17, 19
DOCKER = 'gcr.io/kaggle-private-byod/python@sha256:2757e0c7d1e0a9cb43da657b97e223c321a98f5014bdf64f44f2f6b083ad2b2f'   # 作者 = A (b421s) と同じ
DATASETS = ['kanekotakafumi/casmi26-p026-b420-assets', 'kanekotakafumi/casmi26-p026-pctier']
RDKIT_MAIN = '2025.03.6'
TAGS = ('# [PROP-026 追加', '# [PROP-032 追加', '# [PROP-033 追加')

V180_CHECK = """# [PROP-033] v180 の部品の検査 (設計レビュー B1・B2・R8)。記録してから assert (上の _bad に足す)
_te_ids = set(te.molecule_id.astype(str))          # 処理した分子 (commit は 12、fullsmoke・hidden は全分子)
_eng_src = open(os.path.join(ENG_DIR, 'eng_runner.py')).read()
_H['p1_seeds4'] = 'E.RANK.SEEDS = (0, 1, 2, 3)' in _eng_src
_H['p1_nanalog250'] = 'E.CFG.N_ANALOG = 250' in _eng_src
if not (_H['p1_seeds4'] and _H['p1_nanalog250']): _bad.append('engine 2 の seed 4・N_ANALOG 250 が書き出されていない (p1)')
_pp_den = sum(1 for v in BASE.values() if len(v[0]) > 1)   # cell 15 で BASE は (smis[:25], keys[:25], lib_max) に詰め直される
_H.update(poolpop_mu=POOLPOP_MU, n_pp=int(n_pp), pp_den=_pp_den, n_recon=int(n_recon), promoted=stats.get('promoted'))
if POOLPOP_MU != 0.25: _bad.append(f'POOLPOP_MU {POOLPOP_MU} (p3 は 0.25)')
if n_pp < _F * _pp_den: _bad.append(f'pool の人気度の並べ替えが落ちている ({n_pp}/{_pp_den})')
for _k in ('n_lib_shield', 'n_consensus_shield', 'n_backfill', 'n_pool_fill', 'changed', 'n_ice'):
    _H[_k] = int(globals().get(_k, -1))
_H['dreams_dir'] = None if globals().get('DREAMS_DIR') is None else str(DREAMS_DIR)
if globals().get('DREAMS_DIR') is not None: _bad.append(f'DreaMS の末尾足しが動いた ({DREAMS_DIR}) — 作者の run では空振り')
# B1: v180 は --any-rdkit で ICE/GL の rdkit 版の検査を外す → meta の rdkit を見る
for _nm, _mf in (('ice', '/kaggle/working/ice_work/ice_out.json.meta.json'), ('gl', '/kaggle/working/gl_work/gl_out.json.meta.json')):
    _m = json.load(open(_mf)) if os.path.exists(_mf) else {}
    _H[f'{_nm}_rdkit'] = _m.get('rdkit')
    if not str(_m.get('rdkit', '')).startswith('2025.03.6'): _bad.append(f'{_nm} の rdkit {_m.get("rdkit")} (作者は 2025.03.6)')
# B2: pool 充填 (p7) の後の数は常に合格する → 融合直後の fs (DreaMS・充填の前) で数える
if 'fs' not in globals():
    _bad.append('融合の出力 fs が無い (ENG が空)')
else:
    _pl = fs[fs.molecule_id.astype(str).isin(_te_ids)].smiles.fillna('').map(lambda s: [x for x in s.split(';') if x and x != 'CCO'])
    _H.update(pre_fill_n=int(len(_pl)), pre_fill_empty=int((_pl.map(len) == 0).sum()), pre_fill_lt25=int((_pl.map(len) < 25).sum()))
    if _H['pre_fill_n'] != _n_mol: _bad.append(f'融合の出力の分子数 {_H["pre_fill_n"]} != {_n_mol}')
    if _H['pre_fill_empty'] > (1 - _F) * _n_mol: _bad.append(f'融合直後に空の分子が多い ({_H["pre_fill_empty"]})')
    if _H['pre_fill_lt25'] > (1 - _F) * _n_mol: _bad.append(f'融合直後に 25 本未満の分子が多い ({_H["pre_fill_lt25"]})')
if IS_RERUN and _H['n_pool_fill'] > (1 - _F) * _n_mol: _bad.append(f'pool 充填の分子が多い ({_H["n_pool_fill"]})')   # commit は未処理の行も数える
if IS_RERUN and not _hidden and _H['n_lib_shield'] < 1: _bad.append('fullsmoke (全分子 library 一致) で Lib Shield が 0')
json.dump(_H, open('casmi_health.json', 'w'), indent=1, default=str)
print('[casmi] HEALTH v180', json.dumps({k: _H[k] for k in _H if k.startswith(('p1_', 'pool', 'n_', 'pp_', 'promoted', 'dreams', 'ice_rdkit', 'gl_rdkit', 'pre_fill', 'changed'))}, default=str))
"""
_ANCHOR = "print('[casmi] HEALTH_FAIL' if _bad else '[casmi] HEALTH_OK', _bad)\n"
assert p029.HEALTH_CELL.count(_ANCHOR) == 1
HEALTH_CELL = p029.HEALTH_CELL.replace(_ANCHOR, V180_CHECK + _ANCHOR).replace('# [PROP-026 追加] 段の健全性', '# [PROP-033 追加] 段の健全性 (PROP-026/029 + v180)', 1)


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['submit', 'fullsmoke'], required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--slug', required=True, help='kernel slug (kanekotakafumi/<slug>)')
    a = ap.parse_args()
    raw = open(SRC, 'rb').read()
    ver = json.load(open(VERSIONS))[KID]['v1']
    assert hashlib.sha256(raw).hexdigest() == ver['nb_sha256'], '元の NB が version_check で取った v1 と違う'
    assert ver['docker_image'] == DOCKER, ver['docker_image']
    nb = json.loads(raw)
    cells = nb['cells']
    assert len(cells) == N_CELLS, len(cells)
    src = lambda c: ''.join(c['source'])
    assert 'SMOKE switch' in src(cells[IDX_SMOKE])
    assert 'gated PubChem merge' in src(cells[IDX_MERGE])
    assert 'CELL19_ICE = False' in src(cells[IDX_FUSE]) and 'Final Dense Guaranteer' in src(cells[IDX_FUSE])
    code_sha = [sha(src(c)) for c in cells if c['cell_type'] == 'code']
    assert code_sha == ver['code_sha256'], 'コードセルが versions.json と違う'
    all_sha = [sha(src(c)) for c in cells]
    new = [p026.code_cell(GUARD_CELL)]
    for i, c in enumerate(cells):
        if c['cell_type'] == 'code':
            c = dict(c, outputs=[], execution_count=None)
        if i == IDX_SMOKE:
            new.append(p026.code_cell(p026.CONF_CELL.format(rdkit=RDKIT_MAIN)))
            if a.mode == 'fullsmoke':
                new.append(p026.code_cell(p026.FULL_CELL))
        if i == IDX_MERGE:
            new.append(p026.code_cell(p026.IDS_CELL))
        new.append(c)
        if i == IDX_FUSE:                     # cell 19 (融合・DreaMS・pool 充填) の後 (R7)
            new.append(p026.code_cell(p026.STEREO_CELL))
            new.append(p026.code_cell(HEALTH_CELL))
    for c in new:
        if c['cell_type'] == 'code':
            compile(src(c), 'cell', 'exec')
    kept = [sha(src(c)) for c in new if not src(c).startswith(TAGS)]
    assert kept == all_sha, '元のセルが変わった'
    nb['cells'] = new
    assert nb['metadata'].get('language_info', {}).get('name', '') in ('', 'python'), nb['metadata']
    nb['metadata'].pop('language_info', None)   # PROP-026 と同じ (language_info があると起動直後に ERROR になった)
    os.makedirs(a.out, exist_ok=True)
    name = 'casmi26-p033-v180.ipynb'
    json.dump(nb, open(os.path.join(a.out, name), 'w'), indent=1, ensure_ascii=False)
    md = dict(id=f'kanekotakafumi/{a.slug}', title=a.slug, code_file=name, language='python', kernel_type='notebook',
              is_private=True, enable_gpu=False, enable_tpu=False, enable_internet=False, keywords=[],
              dataset_sources=DATASETS, kernel_sources=[], competition_sources=['enveda-CASMI26-molecule-id-mass-spectra'],
              model_sources=[], docker_image=DOCKER)     # src 方式: CPU のみで置く (Web で GPU T4 に切り替える)
    json.dump(md, open(os.path.join(a.out, 'kernel-metadata.json'), 'w'), indent=1)
    info = dict(src=os.path.relpath(SRC, ROOT), src_sha256=ver['nb_sha256'], mode=a.mode, slug=a.slug, rdkit_main=RDKIT_MAIN,
                n_cells_src=len(cells), n_cells_out=len(new), docker=DOCKER, datasets=DATASETS,
                added=[sha(src(c)) for c in new if src(c).startswith(TAGS)], src_cell_sha256=all_sha)
    json.dump(info, open(os.path.join(a.out, 'nb_build.json'), 'w'), indent=1)
    print(json.dumps({k: v for k, v in info.items() if k not in ('src_cell_sha256', 'added')}))


if __name__ == '__main__':
    main()
