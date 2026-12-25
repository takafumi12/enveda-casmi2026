"""PROP-084: 攻めの本線 casmi26-p071-src v2 (LB 0.451) に、engine 2 の 17 行 (ahmed v14 の逐語、PubChemLite) ・PCL の健全性セル・
帰属の markdown を足し、dataset_sources に PCL Dataset を足した提出 NB を作る (文字列は scripts/p084_parts.py)。
他のセルは無改変 (sha256 で assert)、土台 = push 済み p071-src (nb_build.json の sha256 と照合)。
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p084_make_nb.py --out data/processed/kaggle_push/casmi26-p084-src --slug casmi26-p084-src
"""
import argparse, hashlib, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from p026_make_nb import code_cell
import p084_parts as Q
import p035_e2 as E2

BASE_DIR = os.path.join(ROOT, 'data/processed/kaggle_push/casmi26-p071-src')
ENG_HEAD = '# Our engine (two-ranker + BIO + AFIX) in a subprocess'
BIOH_HEAD = '# [PROP-071 追加] 新 BIO'
NOTES_HEAD = '## Notes'


def src(c):
    return ''.join(c['source']) if isinstance(c['source'], list) else c['source']


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--slug', required=True)
    a = ap.parse_args()
    assert os.path.abspath(a.out) != os.path.abspath(BASE_DIR), '土台の dir に書かない'
    nb = json.load(open(os.path.join(BASE_DIR, 'casmi26-p071.ipynb')))
    md = json.load(open(os.path.join(BASE_DIR, 'kernel-metadata.json')))
    b71 = json.load(open(os.path.join(BASE_DIR, 'nb_build.json')))
    cells = nb['cells']
    srcs = [src(c) for c in cells]
    assert len(cells) == 38
    assert all(h in map(sha, srcs) for h in list(b71['added'].values()) + list(b71['changed'].values())), '土台が push した p071-src と違う'
    assert not any(s.startswith(Q.TAG) for s in srcs)

    def one(head, kind='code'):
        i = [k for k, s in enumerate(srcs) if cells[k]['cell_type'] == kind and s.startswith(head)]
        assert len(i) == 1, (head, i)
        return i[0]
    ie, ib, inotes = one(ENG_HEAD), one(BIOH_HEAD), one(NOTES_HEAD, 'markdown')
    assert ib == ie + 1
    old_eng = E2.sources()['casmi_engine.py']
    new_eng, block = Q.patch_engine(old_eng)
    s_e = srcs[ie]
    assert s_e.count(repr(old_eng)) == 1, 'cell 8 の casmi_engine.py の文字列が見つからない'
    n_e = s_e.replace(repr(old_eng), repr(new_eng))
    assert Q._engfiles(n_e)['casmi_engine.py'] == new_eng
    E_old, E_new = Q._engfiles(s_e), Q._engfiles(n_e)
    assert {k: v for k, v in E_old.items() if k != 'casmi_engine.py'} == {k: v for k, v in E_new.items() if k != 'casmi_engine.py'}
    assert n_e.replace(repr(new_eng), '') == s_e.replace(repr(old_eng), ''), 'cell 8 の他の部分が変わった'
    out = []
    for i, c in enumerate(cells):
        out.append(dict(c, source=n_e) if i == ie else c)
        if i == ib:
            out.append(code_cell(Q.PCL_HEALTH))
        elif i == inotes:
            out.append(dict(cell_type='markdown', metadata={}, source=Q.ATTRIB_MD))
    keep = [sha(src(c)) for c in out if not src(c).startswith(Q.TAG)]
    ref = [sha(s) for s in srcs]
    ref[ie] = sha(n_e)
    assert keep == ref, '土台のセルが変わった'
    compile(Q.PCL_HEALTH, 'p084', 'exec')
    nb['cells'] = out
    os.makedirs(a.out, exist_ok=True)
    name = 'casmi26-p084.ipynb'
    json.dump(nb, open(os.path.join(a.out, name), 'w'), indent=1, ensure_ascii=False)
    ds = list(md['dataset_sources'])
    assert Q.PCL_DS not in ds
    md.update(id=f'kanekotakafumi/{a.slug}', title=a.slug, code_file=name, enable_gpu=False,   # src 方式: CPU のみで置く
              dataset_sources=ds + [Q.PCL_DS])
    json.dump(md, open(os.path.join(a.out, 'kernel-metadata.json'), 'w'), indent=1)
    info = dict(arm='本線 p071 v2 + engine 2 に PubChemLite (ahmed v14 の 17 行)', slug=a.slug, base='casmi26-p071-src v2',
                n_cells_base=len(cells), n_cells_out=len(out), changed=dict(engine2_cell=sha(n_e)),
                engine=dict(old=sha(old_eng), new=sha(new_eng), block17=sha(block)),
                added=dict(pcl_health=sha(Q.PCL_HEALTH), attrib_md=sha(Q.ATTRIB_MD)), dataset_sources=md['dataset_sources'],
                docker_image=md.get('docker_image'), insert_after=dict(pcl_health=ib, attrib_md=inotes))
    json.dump(info, open(os.path.join(a.out, 'nb_build.json'), 'w'), indent=1, ensure_ascii=False)
    print(json.dumps(info, ensure_ascii=False))


if __name__ == '__main__':
    main()
