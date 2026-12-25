"""PROP-071: 攻めの本線 casmi26-p070-src (LB 0.446 の版のコードセル) に、新 BIO の資産 Dataset・rank2 の key 替え・健全性セル 2 つを足した提出 NB を作る。

変える場所 (文字列は scripts/p071_parts.py):
  - kernel-metadata の dataset_sources: casmi26-p026-b420-assets → casmi26-p071-assets (pctier はそのまま)
  - rank2 セル (PROP-068 の R2) の key 関数 1 行 (+ コメント 1 行): chem.score_key → metric_identity
  - BIO_HEALTH を engine 2 のセルの直後、GL_HEALTH を cell 15 (ICE/GL) の直後に挿入
他のセルは無改変 (sha256 で assert)、土台 = push 済み p070-src (build 記録の sha256 と照合)。
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p071_make_nb.py --out data/processed/kaggle_push/casmi26-p071-src --slug casmi26-p071-src
"""
import argparse, hashlib, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from p026_make_nb import code_cell
import p071_parts as Q

P070_DIR = os.path.join(ROOT, 'data/processed/kaggle_push/casmi26-p070-src')


def src(c):
    return ''.join(c['source']) if isinstance(c['source'], list) else c['source']


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--slug', required=True)
    a = ap.parse_args()
    assert os.path.abspath(a.out) != os.path.abspath(P070_DIR), '土台の dir に書かない'
    nb = json.load(open(os.path.join(P070_DIR, 'casmi26-p070.ipynb')))
    md = json.load(open(os.path.join(P070_DIR, 'kernel-metadata.json')))
    b70 = json.load(open(os.path.join(P070_DIR, 'nb_build.json')))
    cells = nb['cells']
    srcs = [src(c) for c in cells]
    assert len(cells) == 36
    assert all(h in map(sha, srcs) for h in list(b70['added'].values()) + list(b70['changed'].values())), '土台が push した p070-src と違う'
    assert not any(s.startswith(Q.TAG) for s in srcs)

    def one(head):
        i = [k for k, s in enumerate(srcs) if cells[k]['cell_type'] == 'code' and s.startswith(head)]
        assert len(i) == 1, (head, i)
        return i[0]
    ie, ig, ir = one(Q.ENG_HEAD), one(Q.GL_HEAD), one(Q.R2_HEAD)
    assert ie < ig < ir
    s_r = srcs[ir]
    assert s_r.count(Q.R2_KEY_OLD) == 1 and s_r.count(Q.R2_DOC_OLD) == 1, 'rank2 の key 関数の行'
    n_r = s_r.replace(Q.R2_KEY_OLD, Q.R2_KEY_NEW).replace(Q.R2_DOC_OLD, Q.R2_DOC_NEW)
    assert n_r.count('chem.score_key') == 0 and n_r.count('metric_identity(s)') == 1
    out = []
    for i, c in enumerate(cells):
        out.append(dict(c, source=n_r) if i == ir else c)
        if i == ie:
            out.append(code_cell(Q.BIO_HEALTH))
        elif i == ig:
            out.append(code_cell(Q.GL_HEALTH))
    keep = [sha(src(c)) for c in out if not src(c).startswith(Q.TAG)]
    ref = [sha(s) for s in srcs]
    ref[ir] = sha(n_r)
    assert keep == ref, '土台のセルが変わった'
    for code in (Q.BIO_HEALTH, Q.GL_HEALTH):
        compile(code, 'p071', 'exec')
    nb['cells'] = out
    os.makedirs(a.out, exist_ok=True)
    name = 'casmi26-p071.ipynb'
    json.dump(nb, open(os.path.join(a.out, name), 'w'), indent=1, ensure_ascii=False)
    ds = list(md['dataset_sources'])
    assert ds.count(Q.ASSET_OLD) == 1
    md.update(id=f'kanekotakafumi/{a.slug}', title=a.slug, code_file=name, enable_gpu=False,   # src 方式: CPU のみで置く
              dataset_sources=[Q.ASSET_NEW if d == Q.ASSET_OLD else d for d in ds])
    json.dump(md, open(os.path.join(a.out, 'kernel-metadata.json'), 'w'), indent=1)
    info = dict(arm='本線 p070 (rel150) + 新 BIO (sergiomalv) + rank2 の key = metric_identity', slug=a.slug, base='casmi26-p070-src',
                n_cells_base=len(cells), n_cells_out=len(out), changed=dict(rank2=sha(n_r)),
                added=dict(bio_health=sha(Q.BIO_HEALTH), gl_health=sha(Q.GL_HEALTH)), dataset_sources=md['dataset_sources'],
                insert_after=dict(bio_health=ie, gl_health=ig))
    json.dump(info, open(os.path.join(a.out, 'nb_build.json'), 'w'), indent=1, ensure_ascii=False)
    print(json.dumps(info, ensure_ascii=False))


if __name__ == '__main__':
    main()
