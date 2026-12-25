"""PROP-026 段 2: 公開 lszlst/casmi26-b420 の複製 NB を作る (採点に関わる経路は無改変、健全性の assert だけ足す — B3)。

足すセル (元のセルは 1 文字も変えない。元のセル数・順・source の sha256 を assert):
  - [fullsmoke のみ] SMOKE switch の直前: KAGGLE_IS_COMPETITION_RERUN=1 を立て、可視 400 分子・本番予算で全経路を走らせる
  - PubChem merge の直前: sample_submission と test の molecule_id 集合の一致 (不一致は fillna('CCO') で黙って 0 点行 — R4)
  - 末尾の前: stereo 除去の後処理 (採点経路の唯一の改変、規約)
  - 末尾: 段の健全性 (engine2・PubChem・engine1・ICE・GLACIER の生存と分子数、FP bank の fallback 無し、rdkit の版)
    を casmi_health.json に書いてから assert。落ちれば提出は LB に乗らない (黙った劣化版と区別できる)
usage: .venv/bin/python scripts/p026_make_nb.py --mode {submit,fullsmoke} --out <dir>
"""
import argparse, hashlib, json, os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC = os.path.join(ROOT, 'data/external/pub420/casmi26-b420/casmi26-b420.ipynb')
SRC_SHA = None   # 下の main で記録 (取得した版の NB 全体の sha256)
N_CELLS = 21
IDX_SMOKE, IDX_MERGE = 4, 17          # cell 4 = SMOKE switch、cell 17 = gated PubChem merge → submission.csv

FULL_CELL = '''# [PROP-026 追加: fullsmoke 版のみ] 本番相当 smoke — 可視 test でも全 400 分子・本番の時間予算で走らせる (B3)
os.environ['KAGGLE_IS_COMPETITION_RERUN'] = '1'
print('[casmi] FULLSMOKE: KAGGLE_IS_COMPETITION_RERUN=1 を設定')
'''

IDS_CELL = '''# [PROP-026 追加] sample_submission と test の molecule_id が一致することを確かめる (R4)。採点の経路は変えない
_samp_ids = set(pd.read_csv(os.path.join(COMP, 'sample_submission.csv')).molecule_id.astype(str))
_te_ids = set(te.molecule_id.astype(str))
print('[casmi] ids sample', len(_samp_ids), 'test', len(_te_ids), 'sample-test', len(_samp_ids - _te_ids), 'test-sample', len(_te_ids - _samp_ids))
if IS_RERUN:
    assert _samp_ids == _te_ids, 'sample_submission と test の molecule_id が一致しない (fillna で 0 点行になる)'
'''

STEREO_CELL = '''# [PROP-026 追加] 採点経路の唯一の改変 = stereo 除去の後処理 (CLAUDE.md の規約。solution 側だけ stereo が除去される — discussion 744556)
# 各 SMILES の stereo を除き、除去後の canonical SMILES で順序を保って重複を除き、25 件以内に詰める
from rdkit import Chem as _ChS
import re as _re
_STEREO = _re.compile(r'[@/\\\\\\\\]')
def _destereo(s):
    m = _ChS.MolFromSmiles(s)
    if m is None:
        return None if _STEREO.search(s) else s
    _ChS.RemoveStereochemistry(m)
    return _ChS.MolToSmiles(m)
_fs0 = pd.read_csv('submission.csv')
_out, _n_in, _n_st, _n_dup = [], 0, 0, 0
for _mid, _s in zip(_fs0.molecule_id, _fs0.smiles.fillna('CCO')):
    _seen, _lst = set(), []
    for _x in [x for x in _s.split(';') if x]:
        _n_in += 1; _n_st += int(bool(_STEREO.search(_x)))
        _y = _destereo(_x)
        if _y is None or _y in _seen:
            _n_dup += 1; continue
        _seen.add(_y); _lst.append(_y)
    _out.append((_mid, ';'.join(_lst[:25])))
_fs1 = pd.DataFrame(_out, columns=['molecule_id', 'smiles'])
assert len(_fs1) == len(_fs0) and (_fs1.molecule_id.values == _fs0.molecule_id.values).all()
assert not _fs1.smiles.str.contains(_STEREO).any(), 'stereo が残っている'
assert (_fs1.smiles.map(lambda s: len([x for x in s.split(';') if x])) >= 1).all(), '重複除去後に空の分子がある'
assert _fs1.smiles.map(lambda s: len(s.split(';'))).max() <= 25
_fs1.to_csv('submission.csv', index=False)
STEREO_STATS = dict(entries_in=_n_in, entries_with_stereo=_n_st, dropped_dup_or_unparsable=_n_dup)
print('[casmi] STEREO', STEREO_STATS)
'''

HEALTH_CELL = '''# [PROP-026 追加] 段の健全性 — 記録してから assert する (B3)。採点の経路は変えない
import rdkit as _rd
_n_mol = int(te.molecule_id.nunique())
_rm = json.load(open('run_manifest.json'))
_fs = pd.read_csv('submission.csv')
_lists = _fs.smiles.fillna('').map(lambda s: [x for x in s.split(';') if x])
_H = dict(
    n_mol=_n_mol, is_rerun=bool(IS_RERUN), ice_budget=ICE_BUDGET, secs=round(time.time() - T0),
    rdkit_main=_rd.__version__,
    eng_lists=len(ENG), eng_nonempty=sum(1 for v in ENG.values() if v.get('smiles')),
    pc_lists=len(PC), base_nonempty=sum(1 for v in BASE.values() if v[0]), n_errors=int(n_err),
    fp_bank_full1=bool(_FULL),
    ice_health=CLAW_ICE_HEALTH, gl_health=CLAW_GL_HEALTH,
    ice_input_mols=len(items) if 'items' in globals() else -1,
    gl_input_mols=len(gl_items) if 'gl_items' in globals() else -1,
    ice_n_scored=_rm.get('ice_n_scored'), gl_n_scored=_rm.get('gl_n_scored'),
    merge=stats, ice_stats=ice_stats, gl_stats=gl_stats,
    sub_rows=len(_fs), sub_cco_only=int((_lists.map(len) <= 1).sum()),
    sub_len_mean=float(_lists.map(len).mean()),
    sub_with_stereo=int(_fs.smiles.fillna('').str.contains(r'[@/\\\\]').sum()),
    gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
)
json.dump(_H, open('casmi_health.json', 'w'), indent=1, default=str)
print('[casmi] HEALTH', json.dumps(_H, default=str))
_F = CASMI_HEALTH_MIN_FRAC = 0.9
_bad = []
if not _rd.__version__.startswith(CASMI_RDKIT_MAIN): _bad.append(f'rdkit_main {_rd.__version__} != {CASMI_RDKIT_MAIN}')
if _H['eng_nonempty'] < _F * _n_mol: _bad.append('engine2 の list が分子数に足りない')
if _H['pc_lists'] < _F * _n_mol: _bad.append('PubChem channel の list が分子数に足りない')
if _H['base_nonempty'] < _F * _n_mol: _bad.append('engine1 の list が分子数に足りない')
if _H['n_errors'] > (1 - _F) * _n_mol: _bad.append('engine1 の ERROR が多い')
if not _H['fp_bank_full1']: _bad.append('engine1 の FP bank が fpnet_0 に fallback')
if str(CLAW_ICE_HEALTH).startswith('ICE FAILED'): _bad.append(CLAW_ICE_HEALTH)
if str(CLAW_GL_HEALTH).startswith('GL FAILED'): _bad.append(CLAW_GL_HEALTH)
if _H['ice_input_mols'] < _F * _n_mol: _bad.append('ICE の入力分子が少ない')
if (_H['ice_n_scored'] or 0) < _F * max(_H['ice_input_mols'], 1): _bad.append('ICE の採点済み分子が入力に足りない')
if (_H['gl_n_scored'] or 0) < _F * max(_H['gl_input_mols'], 1): _bad.append('GLACIER の採点済み分子が入力に足りない')
_H['stereo'] = STEREO_STATS
if _H['sub_with_stereo'] != 0: _bad.append('提出に stereo が残っている')
if _H['sub_rows'] != len(samp): _bad.append('submission の行数が sample_submission と違う')
# CLAW の "ICE NOT RUN" は成功時に上書きされない初期値。b420 は BASE_ICE=False で base list の ICE/GL を切っているので、
# rerank stats の 0 は正常。ICE/GL が効くのは融合後の並べ替え (cell 19 の n_ice) → そこを見る
_n_ice = int(globals().get('n_ice', -1)); _H['fused_ice_reordered'] = _n_ice
if _n_ice < 0.5 * max(_H['ice_n_scored'] or 0, 1): _bad.append(f'融合後の ICE 並べ替えが少ない ({_n_ice})')
_pc_ok = sum(1 for v in PC.values() if v.get('pc') and all(v.get(k) is not None for k in ('S', 'top_pop', 'best_pool_fz', 'fz_top')))
_H['pc_fields_ok'] = _pc_ok
if _pc_ok < _F * _n_mol: _bad.append(f'PubChem list の S/top_pop/best_pool_fz/fz_top の欠け ({_pc_ok})')
# 可視 test は train の抜粋で library が自分を引く → 全分子 untouched (PubChem merge・昇格は動かない)。hidden でだけ確かめる
_hidden = _sig != '654e030e4173780e945252b4a5adf70b'
_H['hidden'] = _hidden
if _hidden and stats.get('untouched', 0) >= _n_mol: _bad.append('hidden で PubChem merge が 1 分子も動いていない')
print('[casmi] HEALTH_FAIL' if _bad else '[casmi] HEALTH_OK', _bad)
assert not _bad, _bad
'''

CONF_CELL = '''# [PROP-026 追加] 健全性 assert の期待値 (採点の経路は変えない)
CASMI_RDKIT_MAIN = {rdkit!r}     # 主プロセスに入る rdkit の版 (作者の commit log で確認した値)
'''


def code_cell(src):
    return dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=src.splitlines(keepends=True))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['submit', 'fullsmoke'], required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--rdkit-main', required=True, help='主プロセスに入るべき rdkit の版の接頭辞 (例 2026.03.3)')
    a = ap.parse_args()
    raw = open(SRC, 'rb').read()
    nb = json.loads(raw)
    cells = nb['cells']
    assert len(cells) == N_CELLS, len(cells)
    assert 'SMOKE switch' in ''.join(cells[IDX_SMOKE]['source'])
    assert 'gated PubChem merge' in ''.join(cells[IDX_MERGE]['source'])
    src_sha = [hashlib.sha256(''.join(c['source']).encode()).hexdigest() for c in cells]
    new = []
    for i, c in enumerate(cells):
        if c['cell_type'] == 'code':
            c = dict(c, outputs=[], execution_count=None)
        if i == IDX_SMOKE:
            new.append(code_cell(CONF_CELL.format(rdkit=a.rdkit_main)))
            if a.mode == 'fullsmoke':
                new.append(code_cell(FULL_CELL))
        if i == IDX_MERGE:
            new.append(code_cell(IDS_CELL))
        new.append(c)
    new.append(code_cell(STEREO_CELL))
    new.append(code_cell(HEALTH_CELL))
    # 元のセルが順序どおり無改変で残っていること
    kept = [hashlib.sha256(''.join(c['source']).encode()).hexdigest() for c in new if not ''.join(c['source']).startswith('# [PROP-026 追加')]
    assert kept == src_sha, '元のセルが変わった'
    nb['cells'] = new
    # kernels pull で取った NB は language_info.name が空なので標準の 'python' にそろえる。セルには触れない
    # (2026-10-06 の ERROR との関係は未確定。v8 の失敗は probe 自体のバグ (GPU なしで nvidia-smi) で、v6・v7 の理由は Web の表示待ち)
    assert nb['metadata'].get('language_info', {}).get('name', '') in ('', 'python'), nb['metadata']
    nb['metadata'].pop('language_info', None)   # 通った probe (v2) と同じく language_info を置かない (司令指示 2026-10-07)
    os.makedirs(a.out, exist_ok=True)
    name = 'casmi26-p026-b420.ipynb'
    json.dump(nb, open(os.path.join(a.out, name), 'w'), indent=1, ensure_ascii=False)
    info = dict(src=os.path.relpath(SRC, ROOT), src_sha256=hashlib.sha256(raw).hexdigest(), mode=a.mode,
                rdkit_main=a.rdkit_main, n_cells_src=len(cells), n_cells_out=len(new), src_cell_sha256=src_sha)
    json.dump(info, open(os.path.join(a.out, 'nb_build.json'), 'w'), indent=1)
    print(json.dumps({k: v for k, v in info.items() if k != 'src_cell_sha256'}))


if __name__ == '__main__':
    main()
