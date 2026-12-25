"""PROP-084 の部品の文字列と定数 (唯一の場所)。提出 NB の生成 (p084_make_nb.py)・手元の engine 2 (p084_e2.py)・offline smoke が読む。

本線 casmi26-p071-src v2 (LB 0.451) に対して:
  - cell 8 (engine 2) の ENG_FILES['casmi_engine.py'] の build_pool に、BIO の追加の直後で ahmed v14 の 17 行 (PubChemLite、try 付き) を逐語で入れる
    (v14 の casmi_engine.py = 本線の casmi_engine.py + 17 行、他は一致を assert)
  - dataset_sources に franciscoangulo/casmi26-pubchemlite-cc0-candidate-fingerprints を足す (公開 Dataset をそのまま attach、U2)
  - 健全性セル PCL_HEALTH を BIO_HEALTH (p071) の直後に入れる (U3・設計レビュー m1)
"""
import hashlib
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
V14_NB = os.path.join(ROOT, 'data/external/pub_weekly/ahmedberatozer__casmi26-v14-pubchemlite/v1.ipynb')
PCL_DS = 'franciscoangulo/casmi26-pubchemlite-cc0-candidate-fingerprints'
PCL_DS_NAME = 'casmi26-pubchemlite-cc0-candidate-fingerprints'
PCL_LOCAL = os.path.join(ROOT, 'data/external/pubchemlite_fa/files')
PCL_SHA = {'pubchemlite_fp.npy': '724926ecb4bfb2efc7e63014e7f6b8bed8aec34882a435f039c0ddab139e569c',
           'pubchemlite_mass.npy': 'f107bdf361b75fb2f6115abb2a28eda053b476b6c3694f4b0a2bfdadb248730f',
           'pubchemlite_meta.pkl': '3c9a18c7662022bce51759b1660292b712fe7544459020e38299d2f0747517ce'}
N_PCNEW = 356820    # 手元で engine 2 の build_pool と同じ規則 (COCONUT ∪ 新 BIO の IK14 に無い PCL 行) で数えた値 (ledger p084-g0)
TAG = '# [PROP-084 追加'
BIO_LOG_LINE = '    log(f"+ ChEBI/LIPID MAPS {int(bnew.sum()):,} new structures")\n'
V14_HEAD = '    # v14 (from Hongbin Gu, guhongbin/casmi26-v447-pubchemlite): PubChemLite CC0 candidates\n'
V14_SHA_ENGINE = None   # engine_sources() が v14 の NB から取り出して検査する


def _sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


def _engfiles(cell_src):
    import ast
    t = ast.parse(cell_src)
    for n in t.body:
        if isinstance(n, ast.Assign) and getattr(n.targets[0], 'id', '') == 'ENG_FILES':
            return ast.literal_eval(n.value)
    return None


def v14_engine():
    nb = json.load(open(V14_NB))
    got = []
    for c in nb['cells']:
        s = ''.join(c['source']) if isinstance(c['source'], list) else c['source']
        if 'ENG_FILES' in s and 'casmi_engine.py' in s:
            E = _engfiles(s)
            if E:
                got.append(E['casmi_engine.py'])
    assert len(got) == 1, len(got)
    return got[0]


def patch_engine(ours):
    """本線の casmi_engine.py に v14 の 17 行を入れたもの。v14 の casmi_engine.py と完全一致を assert。"""
    v14 = v14_engine()
    assert ours.count(BIO_LOG_LINE) == 1 and v14.count(V14_HEAD) == 1
    i = v14.index(V14_HEAD)
    j = v14.index('    tr = pd.DataFrame({"ik": L["ik"]', i)
    block = v14[i:j]
    assert block.count('\n') == 17, block.count('\n')
    new = ours.replace(BIO_LOG_LINE, BIO_LOG_LINE + block)
    assert new == v14, 'v14 の casmi_engine.py = 本線 + 17 行 になっていない'
    return new, block


def engine_sources():
    import p035_e2 as E2
    src = E2.sources()
    src['casmi_engine.py'], _ = patch_engine(src['casmi_engine.py'])
    return src


ATTRIB_MD = ('# [PROP-084 追加] PubChemLite attribution\n\nEngine 2 also reads `franciscoangulo/casmi26-pubchemlite-cc0-candidate-fingerprints` '
             '(fingerprints of PubChemLite structures absent from COCONUT). Upstream: PubChemLite for Exposomics, Schymanski et al. (2021) '
             'J Cheminform 13:19, doi:10.1186/s13321-021-00489-0; data on Zenodo (concept DOI 10.5281/zenodo.5995885), CC BY 4.0. '
             'The Kaggle copy is labelled CC0; we treat it as CC BY 4.0 and keep this attribution.')

PCL_HEALTH = f'''# [PROP-084 追加] PubChemLite (franciscoangulo/casmi26-pubchemlite-cc0-candidate-fingerprints、上流 PubChemLite for Exposomics = Schymanski et al. 2021 J Cheminform 13:19、Zenodo 10.5281/zenodo.5995885、CC BY 4.0) の健全性 — engine 2 と BIO の健全性の直後。
# engine 2 の 17 行は失敗すると黙って元の pool に戻る (try) ので、ここで落とす。記録してから assert (採点の経路は変えない)
import glob as _g84, hashlib as _h84, pickle as _pk84, re as _re84
_bad84 = []
P84 = dict(mode='hidden' if IS_RERUN else 'commit')
_PCL_SHA84 = {PCL_SHA!r}
def _sha84(p):
    _h = _h84.sha256()
    with open(p, 'rb') as _f:
        for _b in iter(lambda: _f.read(1 << 22), b''):
            _h.update(_b)
    return _h.hexdigest()
_t84 = time.time()
_pf84 = sorted(_g84.glob('/kaggle/input/**/pubchemlite_fp.npy', recursive=True))
P84['pcl_fp_paths'] = _pf84
if len(_pf84) != 1:
    _bad84.append(f'pubchemlite_fp.npy が {{len(_pf84)}} 本 (1 本のはず)')
else:
    _pd84 = os.path.dirname(_pf84[0])
    P84['pcl_sha_ok'] = {{_n: os.path.exists(os.path.join(_pd84, _n)) and _sha84(os.path.join(_pd84, _n)) == _s for _n, _s in _PCL_SHA84.items()}}
    if not all(P84['pcl_sha_ok'].values()):
        _bad84.append(f'PCL の sha256 が違う {{P84["pcl_sha_ok"]}}')
    # その場で数える: COCONUT ∪ BIO の key に無い PCL の key (engine 2 の 17 行の pcnew と同じ規則)
    _cd84 = os.path.dirname(sorted(_g84.glob('/kaggle/input/**/coco_meta.pkl', recursive=True), key=len)[0])
    _bd84 = os.path.dirname(sorted(_g84.glob('/kaggle/input/**/bio_meta.pkl', recursive=True), key=len)[0])
    _ck84 = set(map(str, _pk84.load(open(os.path.join(_cd84, 'coco_meta.pkl'), 'rb'))['keys']))
    _ck84 |= set(map(str, _pk84.load(open(os.path.join(_bd84, 'bio_meta.pkl'), 'rb'))['keys']))
    _pk = [str(k) for k in _pk84.load(open(os.path.join(_pd84, 'pubchemlite_meta.pkl'), 'rb'))['keys']]
    P84['pcnew_counted'] = int(sum(k not in _ck84 for k in _pk))
_out84 = (rr.stdout or '') if 'rr' in globals() else None
if _out84 is None or not _out84.strip():
    _bad84.append('engine 2 のログが読めない')
else:
    _lg84 = _re84.findall(r'\\+ PubChemLite CC0 ([0-9,]+) new structures', _out84)
    P84['pcnew_log'] = int(_lg84[-1].replace(',', '')) if _lg84 else None
    P84['pcl_skipped_in_log'] = 'PubChemLite CC0 skipped' in _out84
    _pl84 = _re84.findall(r'pool ([0-9,]+) structures', _out84)
    P84['pool_log'] = _pl84[-1] if _pl84 else None
    if P84['pcl_skipped_in_log']:
        _bad84.append('engine 2 のログに PubChemLite CC0 skipped (17 行が黙って元の pool に戻った)')
    if not (P84['pcnew_log'] == P84.get('pcnew_counted') == {N_PCNEW}):
        _bad84.append(f'PCL の行数が合わない (log {{P84["pcnew_log"]}}・その場 {{P84.get("pcnew_counted")}}・期待 {N_PCNEW})')
P84['pcl_secs'] = round(time.time() - _t84, 1)
print('[p084] PCL', json.dumps(P84, default=str), flush=True)
print('[p084] PCL_FAIL' if _bad84 else '[p084] PCL_OK', _bad84, flush=True)
json.dump(P84, open('p084_health.json', 'w'), indent=1, default=str)
if _bad84 and os.path.exists('submission.csv'):
    os.remove('submission.csv')
assert not _bad84, _bad84
'''
