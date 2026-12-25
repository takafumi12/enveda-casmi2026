"""PROP-067 §6.9 配線の確認: LB 0.425 の casmi26-p067-src v2 のセルのうち健全性の 2 か所だけを替えた NB を作る (中身は p067w_parts の docstring)。

土台 = data/processed/kaggle_push/casmi26-p067-src (push した v1 のセル)。Kaggle から pull した v2 のセル (--pulled) と全セル一致を assert
(v2 = Web で Save & Run All しただけの版なので、セルは v1 と同じはず)。変更 = p067_nbcells.HEALTH のセル 1 つ → p067w_parts.HEALTH_W、
[p062] HEALTH のセルの直後に p067w_parts.POST_W を挿入。他の 36 セルは sha256 で無改変を assert。kernel-metadata は slug だけ替える (Dataset・docker image・enable_gpu false は土台のまま)。
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p067w_make_nb.py --pulled <pull した dir> \
         --out data/processed/kaggle_push/casmi26-p067w-src --slug casmi26-p067w-src
"""
import argparse, glob, hashlib, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from p026_make_nb import code_cell  # noqa: E402
from p067_nbcells import HEALTH, PREP, C15_NEW  # noqa: E402
from p067w_parts import HEALTH_W, POST_W, GL_MIN, P62_HEALTH_HEAD  # noqa: E402

BASE = os.path.join(ROOT, 'data/processed/kaggle_push/casmi26-p067-src')


def src(c):
    return ''.join(c['source']) if isinstance(c['source'], list) else c['source']


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pulled', required=True, help='kaggle kernels pull kanekotakafumi/casmi26-p067-src の出力 dir (v2 のセル)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--slug', required=True)
    a = ap.parse_args()
    assert os.path.abspath(a.out) != os.path.abspath(BASE), '土台の dir に書かない'
    nb = json.load(open(os.path.join(BASE, 'casmi26-p067.ipynb')))
    md = json.load(open(os.path.join(BASE, 'kernel-metadata.json')))
    bld = json.load(open(os.path.join(BASE, 'nb_build.json')))
    cells = nb['cells']
    srcs = [src(c) for c in cells]
    assert all(h in map(sha, srcs) for h in bld['added'].values()), '土台が push した p067-src と違う'
    pf = glob.glob(os.path.join(a.pulled, '*.ipynb'))
    assert len(pf) == 1, pf
    pulled = json.load(open(pf[0]))['cells']
    assert [(c['cell_type'], src(c)) for c in pulled] == [(c['cell_type'], s) for c, s in zip(cells, srcs)], 'Kaggle の v2 のセルが手元の土台と違う'
    ih = [i for i, s in enumerate(srcs) if s == HEALTH]
    assert len(ih) == 1, ih
    i = ih[0]
    assert srcs[i - 2] == PREP and C15_NEW in srcs[i - 1], '健全性セルの位置が PREP → cell 15 → HEALTH の並びでない'
    ip = [j for j, s in enumerate(srcs) if s.startswith(P62_HEALTH_HEAD)]
    assert len(ip) == 1 and ip[0] > i, ip
    p = ip[0]
    assert 'gl_work2' in srcs[p - 1] and 'run_gl(GL_PKG' in srcs[p - 1], 'N0F2 の GL のセルが [p062] HEALTH の直前にない'
    out = [dict(c) for c in cells]
    out[i] = dict(cells[i], source=HEALTH_W.splitlines(keepends=True), outputs=[], execution_count=None)
    out = out[:p + 1] + [code_cell(POST_W)] + out[p + 1:]
    keep = [sha(src(c)) for j, c in enumerate(out) if j not in (i, p + 1)]
    assert keep == [sha(s) for j, s in enumerate(srcs) if j != i], '土台のセルが変わった'
    assert sum(src(c) == HEALTH_W for c in out) == 1 and not any(src(c) == HEALTH for c in out) and src(out[p + 1]) == POST_W
    nb['cells'] = out
    os.makedirs(a.out, exist_ok=True)
    name = 'casmi26-p067w.ipynb'
    json.dump(nb, open(os.path.join(a.out, name), 'w'), indent=1, ensure_ascii=False)
    md.update(id=f'kanekotakafumi/{a.slug}', title=a.slug, code_file=name, enable_gpu=False)
    json.dump(md, open(os.path.join(a.out, 'kernel-metadata.json'), 'w'), indent=1)
    info = dict(arm='casmi26-p067-src v2 (LB 0.425) の健全性を 2 か所 (cell 15 の直後の置き換え・N0F2 の後の追加) だけ替えた版 (PROP-067 §6.9)', slug=a.slug,
                base='casmi26-p067-src', base_v2_cells_equal=True, n_cells=len(out), health_index=i, post_index=p + 1, gl_min=GL_MIN,
                health_old_sha=sha(HEALTH), health_new_sha=sha(HEALTH_W), post_sha=sha(POST_W),
                other_cells_sha=[sha(src(c)) for j, c in enumerate(out) if j not in (i, p + 1)],
                dataset_sources=md['dataset_sources'], docker_image=md.get('docker_image'))
    json.dump(info, open(os.path.join(a.out, 'nb_build.json'), 'w'), indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in info.items() if k != 'other_cells_sha'}, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
