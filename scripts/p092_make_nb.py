"""PROP-092: 本線 casmi26-p086-src に腕 ab (engine 1 で fe_D を読まず、fe_D だけの 3 特徴を A・B の平均の同じ量で足す) を入れた提出 NB を作る。
PubChemLite の Dataset は公開版から private の写し kanekotakafumi/casmi26-pcl に替える (push はしない)。

変えるもの (他のセルは無改変、sha256 で assert):
  ① cell 15 (`# v1 engine exactly`): V1FE に渡す bank を fe_A・fe_B の 2 本に (assert つき)。rank_score の前に _p92_fill を挟む。
     _p92_fill は「欠けた特徴がちょうど fzD の 3 本」を assert してから 3 列を足す。元の miss の assert (0 埋めの禁止) はそのまま残る
  ② cell 17 (base list) の直後に健全性セル [p092] HEALTH (bank 2 本・呼び出し回数・足した列が定数でない・fzD_gap = fzABD_gap・engine 1 の ERROR)
  ③ cell 12 (PCL の健全性): pcl_private_copy (見つけた pubchemlite_fp.npy の dir が casmi26-pcl で、公開版の path でない) を記録して assert
  ④ markdown 2 つ (Notes・PCL attribution) に 1 文ずつ
  ⑤ kernel-metadata: slug casmi26-p092-src、dataset_sources の PCL を kanekotakafumi/casmi26-pcl に
usage: scripts/run_limited.sh --cores 1 .venv/bin/python scripts/p092_make_nb.py
"""
import argparse, hashlib, json, os

MAIN = '/path/to/enveda'
BASE_DIR = os.path.join(MAIN, 'data/processed/kaggle_push/casmi26-p086-src')
BASE_NB = os.path.join(BASE_DIR, 'casmi26-p086.ipynb')
BASE_SHA = 'ee9534a2caac47187c4efb00c0c5f53d5118082d3ac3549a7eff57672e5e1c80'
OUT_DIR = os.path.join(MAIN, 'data/processed/kaggle_push/casmi26-p092-src')
SLUG = 'casmi26-p092-src'
PCL_PUBLIC = 'franciscoangulo/casmi26-pubchemlite-cc0-candidate-fingerprints'
PCL_PRIVATE = 'kanekotakafumi/casmi26-pcl'
TAG = '# [PROP-092'

V_OLD = "V = v1engine.V1FE(E, [os.path.join(V4MOD, m['file']) for m in MAN['fe_models']], MAN['families'], device=dev)\n"
V_NEW = ("_FE92 = [os.path.join(V4MOD, m['file']) for m in MAN['fe_models'] if m['file'] != 'fe_D.pt']   # [PROP-092] fe_D (DreaMS の fine-tune) を読まない\n"
         "assert [os.path.basename(p) for p in _FE92] == ['fe_A.pt', 'fe_B.pt'], f'[p092] engine 1 の FP bank が fe_A・fe_B でない: {_FE92}'\n"
         "V = v1engine.V1FE(E, _FE92, MAN['families'], device=dev)\n"
         "P92 = dict(bank_paths=[os.path.basename(p) for p in _FE92], n_banks=len(V.banks), n_call=0, n_row=0, n_const=0, n_neq=0)\n")
RS_OLD = "def rank_score(X, names):\n    pos = {n: i for i, n in enumerate(names)}\n"
FILL = (
    "# [PROP-092 追加] fe_D を読まない engine 1 は fzD_gap・fzD_rank・fzD_z を作らない (model_views は bank 2 本で fzABD_* を A・B の平均、\n"
    "# rank_spread/worst を A・B の 2 本で作る)。欠けた 3 本を A・B の平均の同じ量で足す (0 埋めではない)。ranker は学び直さない\n"
    "from ctxlib import _z as _z92\n"
    "_D92 = ['model_views__fzD_gap', 'model_views__fzD_rank', 'model_views__fzD_z']\n"
    "def _p92_fill(X, names):\n"
    "    miss = [f for f in RK_FEATS if f not in names]\n"
    "    assert miss == [f for f in RK_FEATS if f in _D92] and len(miss) == 3, f'[p092] 欠けた特徴が fe_D の 3 本と違う: {miss}'\n"
    "    pos = {n: i for i, n in enumerate(names)}\n"
    "    g = X[:, pos['model_views__fzABD_gap']]\n"
    "    add = {'model_views__fzD_gap': g, 'model_views__fzD_rank': X[:, pos['model_views__fzABD_rank']], 'model_views__fzD_z': _z92(g)}\n"
    "    A = np.stack([np.asarray(add[f], np.float64) for f in _D92], 1).astype(X.dtype)\n"
    "    P92['n_call'] += 1; P92['n_row'] += len(X)\n"
    "    if len(X) > 1:\n"
    "        P92['n_const'] += int(any(float(np.std(A[:, j])) == 0.0 for j in range(A.shape[1])))\n"
    "    P92['n_neq'] += int(not np.array_equal(A[:, 0], X[:, pos['model_views__fzABD_gap']]))\n"
    "    return np.concatenate([X, A], 1), list(names) + _D92\n"
)
RS_NEW = ("def rank_score(X, names):\n"
          "    X, names = _p92_fill(X, names)   # [PROP-092] fe_D 由来の 3 列を足す。下の miss の assert (0 埋めの禁止) はそのまま\n"
          "    pos = {n: i for i, n in enumerate(names)}\n")
HEALTH92 = (
    "# [PROP-092 追加] fe_D を外した engine 1 の健全性 — 記録してから assert (落ちるときは submission.csv を消す)。採点の経路は変えない\n"
    "_bad92 = []\n"
    "_ne92 = sum(1 for _v in BASE.values() if _v[0])\n"
    "P92.update(mode='hidden' if IS_RERUN else 'commit', n_mol=len(BASE), base_nonempty=_ne92, n_err=int(n_err))\n"
    "if P92['bank_paths'] != ['fe_A.pt', 'fe_B.pt'] or P92['n_banks'] != 2 or len(V.banks) != 2:\n"
    "    _bad92.append(f\"engine 1 の FP bank が fe_A・fe_B の 2 本でない ({P92['bank_paths']}, {len(V.banks)})\")\n"
    "if P92['n_call'] == 0 or P92['n_call'] < _ne92:\n"
    "    _bad92.append(f\"_p92_fill の呼び出し {P92['n_call']} が候補のある分子 {_ne92} より少ない (配線)\")\n"
    "if _ne92 < 0.9 * max(1, len(BASE)) or n_err > 0.1 * max(1, len(BASE)):\n"
    "    _bad92.append(f'engine 1 の list が足りない / ERROR が多い ({_ne92}/{len(BASE)}, err {n_err})')\n"
    "if P92['n_const']:\n"
    "    _bad92.append(f\"足した列が定数の分子 {P92['n_const']} (0 埋めなど)\")\n"
    "if P92['n_neq']:\n"
    "    _bad92.append(f\"fzD_gap が A・B の平均の gap と違う分子 {P92['n_neq']}\")\n"
    "json.dump(P92, open('p092_health.json', 'w'), indent=1, default=str)\n"
    "print('[p092] HEALTH', json.dumps(P92, default=str), flush=True)\n"
    "print('[p092] HEALTH_FAIL' if _bad92 else '[p092] HEALTH_OK', _bad92, flush=True)\n"
    "if _bad92 and os.path.exists('submission.csv'):\n"
    "    os.remove('submission.csv')\n"
    "assert not _bad92, _bad92\n"
)
PCL_OLD = "    _pd84 = os.path.dirname(_pf84[0])\n"
PCL_NEW = ("    _pd84 = os.path.dirname(_pf84[0])\n"
           "    P84['pcl_private_copy'] = os.path.basename(_pd84) == 'casmi26-pcl' and 'franciscoangulo' not in _pf84[0]   # [PROP-092] private の写し\n"
           "    if not P84['pcl_private_copy']:\n"
           "        _bad84.append(f'PCL が private の写し (kanekotakafumi/casmi26-pcl) でない: {_pf84[0]}')\n")
MD_NOTES_OLD = "- **Output.** `submission.csv` with up to 25 SMILES per molecule, separated by `;`.\n"
MD_NOTES_NEW = MD_NOTES_OLD + "- **[PROP-092] Engine 1 without `fe_D`.** The v1 engine loads only FP models A and B; the three `fzD_*` ranker features are filled with the same quantities of the A+B mean (the ranker itself is unchanged).\n"
MD_PCL_OLD = "Engine 2 also reads `franciscoangulo/casmi26-pubchemlite-cc0-candidate-fingerprints`"
MD_PCL_NEW = "Engine 2 also reads `kanekotakafumi/casmi26-pcl`, a private copy (files identical by sha256) of `franciscoangulo/casmi26-pubchemlite-cc0-candidate-fingerprints`"


def src(c):
    return ''.join(c['source']) if isinstance(c['source'], list) else c['source']


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


def rep(s, old, new, what):
    assert s.count(old) == 1, (what, old[:70], s.count(old))
    return s.replace(old, new)


def build_cells(srcs, kinds):
    """(セルの文字列, kind) の列 → 新しい列と変えたセルの添字。p092_smoke.py も使う"""
    def one(head, kind='code'):
        i = [k for k, s in enumerate(srcs) if kinds[k] == kind and s.startswith(head)]
        assert len(i) == 1, (head, i)
        return i[0]
    i15, i17, i12 = one('# v1 engine exactly'), one('# all molecules -> base lists'), one('# [PROP-084 追加] PubChemLite')
    inotes, ipclmd = one('## Notes', 'markdown'), one('# [PROP-084 追加] PubChemLite attribution', 'markdown')
    assert i17 == i15 + 2 and not any(s.startswith(TAG) for s in srcs)
    out = list(srcs)
    s15 = rep(srcs[i15], V_OLD, V_NEW, 'cell 15 V')
    out[i15] = rep(s15, RS_OLD, FILL + RS_NEW, 'cell 15 rank_score')
    out[i12] = rep(srcs[i12], PCL_OLD, PCL_NEW, 'cell 12 PCL')
    out[inotes] = rep(srcs[inotes], MD_NOTES_OLD, MD_NOTES_NEW, 'notes')
    out[ipclmd] = rep(srcs[ipclmd], MD_PCL_OLD, MD_PCL_NEW, 'pcl md')
    for nm, s in (('c15', out[i15]), ('c12', out[i12]), ('h92', HEALTH92)):
        compile(s, nm, 'exec')
    k = list(kinds)
    out.insert(i17 + 1, HEALTH92); k.insert(i17 + 1, 'code')
    changed = dict(cell15=i15, cell12=i12, notes=inotes, pcl_md=ipclmd)
    return out, k, changed, i17 + 1


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', default=OUT_DIR); a = ap.parse_args()
    raw = open(BASE_NB, 'rb').read()
    assert hashlib.sha256(raw).hexdigest() == BASE_SHA, '土台の NB (casmi26-p086-src) が想定と違う'
    nb = json.loads(raw)
    srcs = [src(c) for c in nb['cells']]; kinds = [c['cell_type'] for c in nb['cells']]
    out, k, changed, ih = build_cells(srcs, kinds)
    # 変えたセル以外は無改変 (sha256)
    old_left = [sha(s) for i, s in enumerate(srcs) if i not in changed.values()]
    new_left = [sha(s) for i, s in enumerate(out) if i != ih and (i if i < ih else i - 1) not in changed.values()]
    assert old_left == new_left and len(out) == len(srcs) + 1
    cells = []
    for s, kind in zip(out, k):
        c = dict(cell_type=kind, metadata={}, source=s)
        if kind == 'code':
            c.update(outputs=[], execution_count=None)
        cells.append(c)
    nb2 = dict(nb, cells=cells)
    os.makedirs(a.out, exist_ok=True)
    nbp = os.path.join(a.out, 'casmi26-p092.ipynb')
    json.dump(nb2, open(nbp, 'w'), indent=1, ensure_ascii=False)
    km = json.load(open(os.path.join(BASE_DIR, 'kernel-metadata.json')))
    assert PCL_PUBLIC in km['dataset_sources'] and km['enable_gpu'] is False and km['enable_internet'] is False
    km.update(id=f'kanekotakafumi/{SLUG}', title=SLUG, code_file='casmi26-p092.ipynb',
              dataset_sources=[PCL_PRIVATE if d == PCL_PUBLIC else d for d in km['dataset_sources']])
    json.dump(km, open(os.path.join(a.out, 'kernel-metadata.json'), 'w'), indent=1)
    build = dict(arm='本線 p086 + ab (engine 1 で fe_D を読まない) + PCL を private の写しに', slug=SLUG, base='casmi26-p086-src', base_sha=BASE_SHA,
                 n_cells_base=len(srcs), n_cells_out=len(out), changed={kk: dict(index=v, sha=sha(out[v if v < ih else v + 1]))
                                                                        for kk, v in changed.items()},
                 added=dict(health92=dict(index=ih, sha=sha(HEALTH92))), dataset_sources=km['dataset_sources'],
                 docker_image=km.get('docker_image'), nb_sha=hashlib.sha256(open(nbp, 'rb').read()).hexdigest())
    json.dump(build, open(os.path.join(a.out, 'nb_build.json'), 'w'), indent=1, ensure_ascii=False)
    print(json.dumps(build, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
