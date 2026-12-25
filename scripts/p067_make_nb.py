"""PROP-067: 攻めの本線 (push 済みの src のセル) の GLACIER を fine-tune した重みに差し替えた提出 NB を作る。

土台 = --base (既定 casmi26-p068-src。PROP-070 が先に採用なら casmi26-p070-src)。土台の build 記録 (nb_build.json の added の sha256) と照合。
変更 = cell 15 (ICE/GL のセル) の直前に `p067_nbcells.PREP`、その中の GL_PKG の 1 行を `C15_NEW` に、直後に `HEALTH`。他のセルは無改変 (sha256 で assert)。
kernel-metadata に private Dataset kanekotakafumi/casmi26-p067-glacier-ft を足す。src 方式 (CPU のみで置く)。
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p067_make_nb.py --base data/processed/kaggle_push/casmi26-p068-src \
         --out data/processed/kaggle_push/casmi26-p067-src --slug casmi26-p067-src
"""
import argparse, glob, hashlib, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from p026_make_nb import code_cell
from p067_nbcells import PREP, C15_OLD, C15_NEW, HEALTH, TAG, FT_SHA

DATASET = 'kanekotakafumi/casmi26-p067-glacier-ft'


def src(c):
    return ''.join(c['source'])


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', default=os.path.join(ROOT, 'data/processed/kaggle_push/casmi26-p068-src'))
    ap.add_argument('--out', required=True)
    ap.add_argument('--slug', required=True)
    a = ap.parse_args()
    assert os.path.abspath(a.out) != os.path.abspath(a.base), '土台の dir に書かない'
    nbf = glob.glob(os.path.join(a.base, '*.ipynb'))
    assert len(nbf) == 1, nbf
    nb = json.load(open(nbf[0]))
    md = json.load(open(os.path.join(a.base, 'kernel-metadata.json')))
    bld = json.load(open(os.path.join(a.base, 'nb_build.json')))
    cells = nb['cells']
    srcs = [src(c) for c in cells]
    assert all(h in map(sha, srcs) for h in bld['added'].values()), '土台が push した src と違う'
    assert not any(s.startswith(TAG) for s in srcs)
    i15 = [i for i, s in enumerate(srcs) if cells[i]['cell_type'] == 'code' and s.count(C15_OLD) == 1 and 'def gl_of(m):' in s]
    assert len(i15) == 1, i15
    i = i15[0]
    assert sum(s.count("find('casmi26-glacier/**/gl_runner.py')") for s in srcs) == 1, 'GL の package を探す行が cell 15 以外にもある'
    assert sum('gl_fuse.run_gl(GL_PKG' in s for s in srcs) == 2, 'GL の実行が cell 15 と N0F2 の 2 か所でない'
    c15 = dict(cells[i], source=srcs[i].replace(C15_OLD, C15_NEW).splitlines(keepends=True), outputs=[], execution_count=None)
    out = cells[:i] + [code_cell(PREP), c15, code_cell(HEALTH)] + cells[i + 1:]
    keep = [sha(src(c)) for j, c in enumerate(out) if j not in (i, i + 1, i + 2)]
    assert keep == [sha(s) for j, s in enumerate(srcs) if j != i], '土台のセルが変わった'
    nb['cells'] = out
    os.makedirs(a.out, exist_ok=True)
    name = 'casmi26-p067.ipynb'
    json.dump(nb, open(os.path.join(a.out, name), 'w'), indent=1, ensure_ascii=False)
    ds = list(md.get('dataset_sources', []))
    if DATASET not in ds:
        ds.append(DATASET)
    md.update(id=f'kanekotakafumi/{a.slug}', title=a.slug, code_file=name, enable_gpu=False, dataset_sources=ds)
    json.dump(md, open(os.path.join(a.out, 'kernel-metadata.json'), 'w'), indent=1)
    info = dict(arm=f"{bld.get('slug')} + GLACIER の重みを F25_s1 (PROP-067) に差し替え", slug=a.slug, base=bld.get('slug'),
                n_cells_base=len(cells), n_cells_out=len(out), ft_sha256=FT_SHA, dataset=DATASET, c15_index=i,
                added=dict(prep=sha(PREP), health=sha(HEALTH), c15_new=sha(src(c15))), c15_old_sha=sha(srcs[i]))
    json.dump(info, open(os.path.join(a.out, 'nb_build.json'), 'w'), indent=1, ensure_ascii=False)
    print(json.dumps(info, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
