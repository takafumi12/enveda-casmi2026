"""PROP-071 の部品の文字列 (唯一の場所)。提出 NB の生成 (p071_make_nb.py) と offline smoke (p071_smoke.py) がここから読む。

本線 casmi26-p070-src (LB 0.446) に対して:
  - 資産 Dataset を casmi26-p026-b420-assets → casmi26-p071-assets (旧 BIO を外し新 BIO = sergiomalv、CC BY 4.0 を入れた版、
    scripts/p071_build_assets.py)。engine 2 のコードは変えない (find('bio_fp.npy') が新 BIO を拾う)
  - rank2 (PROP-068 の R2 セル) の key 関数だけを chem.score_key → metric_identity (cell 19 で定義済み、公式 key + 重原子組成) に (U2 = 束ねる)
  - 健全性セル 2 つ (採点の経路は変えない):
      BIO_HEALTH (engine 2 の直後): ① /kaggle/input 全体で bio_fp.npy が 1 本 ② BIO 3 ファイルの sha256 ③ engine 2 のログの
        `+ ChEBI/LIPID MAPS N new structures` の N = その場で数えた bnew.sum() (COCONUT の key に無い BIO 行) = 手元で数えた 98,433
        ④ 資産の他ファイルの sha256 = 前の版の MANIFEST_p026.json (旧 BIO を除く 187 本)
      GL_HEALTH (cell 15 = ICE/GL の直後、[p071] HEALTH_OK を出す): GL の点の被覆率 (PROP-067 考察レビュー R3)。分母 = GL の対象の分子
        (gl_items = [M+H]+ の spectrum と候補がある分子)、分子 = 点が 1 本でも付いた分子 / 候補の本数でも同じく数える。線 0.95
        (p068・p070 の commit は 11/11 分子・755/755 本 = 1.0、手元の全分子の実走 MB116 97/97・E180 408/408 も 1.0。hidden の GL は
        ~400 分子で ~900-1,300 s の見込みで budget 4,000 s の内側 → 0.95 を割るのは GL が配線で落ちたときだけ、偽の失敗の余地は小さい)
"""

TAG = '# [PROP-071 追加'
ENG_HEAD = '# Our engine (two-ranker + BIO + AFIX) in a subprocess'
GL_HEAD = '# --- CLAW FIX (b418/b419)'
R2_HEAD = '# [PROP-068 追加 (採点経路)] rank2'
ASSET_OLD, ASSET_NEW = 'kanekotakafumi/casmi26-p026-b420-assets', 'kanekotakafumi/casmi26-p071-assets'

R2_KEY_OLD = "        return (chem.score_key(s) or None) if _Ch2.MolFromSmiles(s) is not None else None\n"
R2_KEY_NEW = ("        # [PROP-071 置換] key = metric_identity (公式 key + 重原子組成、cell 19 で定義。公開 omer v3 の rank2 と同じ key、ledger submission-p071-rule)\n"
              "        return (metric_identity(s) or None) if _Ch2.MolFromSmiles(s) is not None else None\n")
R2_DOC_OLD = "# (公開 antriksharya/casmi26-e006-e2rank2 v1 の code 30 の MODE='rank2' を逐語の規則で。key は chem.score_key、重複は key で除いて 25 本に詰める)\n"
R2_DOC_NEW = "# (公開 antriksharya/casmi26-e006-e2rank2 v1 の code 30 の MODE='rank2' を逐語の規則で。key は metric_identity (PROP-071)、重複は key で除いて 25 本に詰める)\n"

BIO_SHA = {'bio_fp.npy': 'daa609d2b598f5b7e4a7692116f05b39b508d1a5565a9f19ef163cd0d4e98544',
           'bio_mass.npy': '2407a2ee04bd6bc468db876e7c0569842e7652432386cf1101dc85ef5a5611df',
           'bio_meta.pkl': 'bfc92d81dafe8244a86f3a7b74b0da66b61605a9581b78c60acea619908404d4'}
N_BNEW = 98433      # 手元で engine 2 の build_pool と同じ規則 (COCONUT の key に無い BIO 行) で数えた値 (experiments/evidence/p071-gate0/e2_meta_new_*.json)
GL_MIN = 0.95

BIO_HEALTH = f'''# [PROP-071 追加] 新 BIO (sergiomalv/casmi-chebi-lmsd-structures、CC BY 4.0) の健全性 — engine 2 の直後。記録してから assert (採点の経路は変えない)
import glob as _g71, hashlib as _h71, pickle as _pk71, re as _re71
_bad71 = []
P71 = dict(mode='hidden' if IS_RERUN else 'commit')
_BIO_SHA71 = {BIO_SHA!r}
def _sha71(p):
    _h = _h71.sha256()
    with open(p, 'rb') as _f:
        for _b in iter(lambda: _f.read(1 << 22), b''):
            _h.update(_b)
    return _h.hexdigest()
_t71 = time.time()
# ① bio_fp.npy は /kaggle/input 全体で 1 本 (旧 BIO が残っていない)
_bio71 = sorted(_g71.glob('/kaggle/input/**/bio_fp.npy', recursive=True))
P71['bio_fp_paths'] = _bio71
if len(_bio71) != 1:
    _bad71.append(f'bio_fp.npy が {{len(_bio71)}} 本 (1 本のはず)')
else:
    _bd71 = os.path.dirname(_bio71[0])
    # ② BIO 3 ファイルの sha256
    P71['bio_sha_ok'] = {{_n: _sha71(os.path.join(_bd71, _n)) == _s for _n, _s in _BIO_SHA71.items()}}
    if not all(P71['bio_sha_ok'].values()):
        _bad71.append(f'BIO の sha256 が違う {{P71["bio_sha_ok"]}}')
    # ③ engine 2 のログの BIO の行数 = その場で数えた bnew = 手元の値
    _cd71 = os.path.dirname(sorted(_g71.glob('/kaggle/input/**/coco_meta.pkl', recursive=True), key=len)[0])
    _ck71 = set(map(str, _pk71.load(open(os.path.join(_cd71, 'coco_meta.pkl'), 'rb'))['keys']))
    _bk71 = [str(k) for k in _pk71.load(open(os.path.join(_bd71, 'bio_meta.pkl'), 'rb'))['keys']]
    P71['bnew_counted'] = int(sum(k not in _ck71 for k in _bk71))
    _lg71 = _re71.findall(r'\\+ ChEBI/LIPID MAPS ([0-9,]+) new structures', (rr.stdout or '') if 'rr' in globals() else '')
    P71['bnew_log'] = int(_lg71[-1].replace(',', '')) if _lg71 else None
    if not (P71['bnew_log'] == P71['bnew_counted'] == {N_BNEW}):
        _bad71.append(f'BIO の行数が合わない (log {{P71["bnew_log"]}}・その場 {{P71["bnew_counted"]}}・期待 {N_BNEW})')
# ④ 資産の他のファイル = 前の版 (MANIFEST_p026.json、旧 BIO の 3 本を除く)
_mf71 = sorted(_g71.glob('/kaggle/input/**/MANIFEST_p071.json', recursive=True))
if len(_mf71) != 1:
    _bad71.append(f'MANIFEST_p071.json が {{len(_mf71)}} 本')
else:
    _ar71 = os.path.dirname(_mf71[0])
    _m26 = json.load(open(os.path.join(_ar71, 'MANIFEST_p026.json')))['files']
    _keep71 = {{k: v for k, v in _m26.items() if not k.startswith('chebi-lipidmaps-casmi26/')}}
    _diff71 = [k for k, v in _keep71.items() if not os.path.exists(os.path.join(_ar71, k)) or _sha71(os.path.join(_ar71, k)) != v['sha256']]
    P71.update(asset_files_checked=len(_keep71), asset_files_diff=_diff71[:5], asset_old_bio_present=os.path.isdir(os.path.join(_ar71, 'chebi-lipidmaps-casmi26')))
    if _diff71 or len(_keep71) != 187 or P71['asset_old_bio_present']:
        _bad71.append(f'資産の他ファイルが前の版と違う ({{len(_diff71)}} 本、{{len(_keep71)}} 本中)')
P71['bio_secs'] = round(time.time() - _t71, 1)
print('[p071] BIO', json.dumps(P71, default=str), flush=True)
print('[p071] BIO_FAIL' if _bad71 else '[p071] BIO_OK', _bad71, flush=True)
if _bad71 and os.path.exists('submission.csv'):
    os.remove('submission.csv')
assert not _bad71, _bad71
'''

GL_HEALTH = f'''# [PROP-071 追加] GL の点の被覆率 (PROP-067 考察レビュー R3) — 記録してから assert し、BIO の結果と合わせて [p071] HEALTH_OK (採点の経路は変えない)
_badg71 = []
_gi71 = gl_items if 'gl_items' in globals() else []
_gs71 = GL_SCORES if isinstance(GL_SCORES, dict) else {{}}
_nm71 = len(_gi71)
_ms71 = sum(1 for _it in _gi71 if any(v is not None for v in (_gs71.get(str(_it['mid'])) or {{}}).values()))
_nc71 = sum(len(_it['cands']) for _it in _gi71)
_cs71 = sum(1 for _it in _gi71 for _c in _it['cands'] if (_gs71.get(str(_it['mid'])) or {{}}).get(_c) is not None)
P71.update(gl_input_mols=_nm71, gl_mols_scored=_ms71, gl_cands=_nc71, gl_cands_scored=_cs71,
           gl_mol_frac=round(_ms71 / max(_nm71, 1), 4), gl_cand_frac=round(_cs71 / max(_nc71, 1), 4), gl_min={GL_MIN})
if _nm71 == 0:
    _badg71.append('GL の対象の分子が 0')
elif P71['gl_mol_frac'] < {GL_MIN} or P71['gl_cand_frac'] < {GL_MIN}:
    _badg71.append(f'GL の被覆率が線 {GL_MIN} 未満 (分子 {{_ms71}}/{{_nm71}}・候補 {{_cs71}}/{{_nc71}})')
_badg71 = _bad71 + _badg71
json.dump(P71, open('p071_health.json', 'w'), indent=1, default=str)
print('[p071] HEALTH', json.dumps(P71, default=str), flush=True)
print('[p071] HEALTH_FAIL' if _badg71 else '[p071] HEALTH_OK', _badg71, flush=True)
if _badg71 and os.path.exists('submission.csv'):
    os.remove('submission.csv')
assert not _badg71, _badg71
'''
