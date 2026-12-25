"""PROP-103 段 1 O3O8 の jnp_c1: PROP-102 の測る NB (casmi26-p102q、own3d_fix_q の c1 と同じ) の engine 2 の pool の入力 3 つだけを自前に替える。

(1) 資産の写しの dir: data/processed/p103/o38/assets71 = casmi26-p071-assets の各 entry へのシンボリックリンク。ただし
    coconut-casmi26-candidates → data/processed/p103/o3/c10/coconut-casmi26-candidates (O3)
    casmi-chebi-lmsd-structures → data/processed/p103/o7/c10_coco (O7 の最終版、除く key は O3 の bank)
    p096_nbrun.py に --input casmi26-p071-assets=<写し> で渡す (パスの形は元と同じ = NB の find は変えない)。
    PCL は --input casmi26-pubchemlite-cc0-candidate-fingerprints=data/processed/p103/o8/c10/... (O8) で上書きする。
(2) NB の健全性セルの assert は外さず、期待値を自前の資産の値に替える (各置換の一致数を assert):
    cell 6 [PROP-071] BIO: _BIO_SHA71 の 3 本の sha256 → 自前の BIO、行数 98433 → 自前 (engine 2 のログの BIO new と同じ規則で数えた値)、
                     MANIFEST_p026 の照合 (_keep71) の coconut-casmi26-candidates/* の 4 本の sha256 → 自前の bank (本数 187 は不変)
    cell 7 [PROP-084] PCL: _PCL_SHA84 の 3 本 → 自前の PCL、行数 356820 → 自前 (COCONUT ∪ BIO の key に無い PCL の key)
    行数の期待値は data/processed/p103/e2pool/o38/e2k25/mb116/p103_check.json (engine 2 の再走のログの値) と一致を assert。
出力: data/processed/p103/nb/casmi26-p103o38/casmi26-p103o38.ipynb・data/processed/p103/o38/assets71 (git 外)
usage: scripts/run_limited.sh --cores 1 .venv/bin/python scripts/p103_s1_c1nb38.py
"""
import hashlib, json, os, pickle
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
P103 = os.path.join(MAIN, 'processed/p103')
SRC = os.path.join(MAIN, 'processed/p102/nb/casmi26-p102q/casmi26-p102q.ipynb')
DST = os.path.join(P103, 'nb/casmi26-p103o38/casmi26-p103o38.ipynb')
A71 = os.path.join(MAIN, 'processed/kaggle_assets/casmi26-p071-assets')
COPY = os.path.join(P103, 'o38/assets71')
COCO = os.path.join(P103, 'o3/c10/coconut-casmi26-candidates')
BIO = os.path.join(P103, 'o7/c10_coco')
PCL = os.path.join(P103, 'o8/c10/casmi26-pubchemlite-cc0-candidate-fingerprints')
CHK = os.path.join(P103, 'e2pool/o38/e2k25/mb116/p103_check.json')
OLD_BIO_SHA = {'bio_fp.npy': 'daa609d2b598f5b7e4a7692116f05b39b508d1a5565a9f19ef163cd0d4e98544',
               'bio_mass.npy': '2407a2ee04bd6bc468db876e7c0569842e7652432386cf1101dc85ef5a5611df',
               'bio_meta.pkl': 'bfc92d81dafe8244a86f3a7b74b0da66b61605a9581b78c60acea619908404d4'}
OLD_PCL_SHA = {'pubchemlite_fp.npy': '724926ecb4bfb2efc7e63014e7f6b8bed8aec34882a435f039c0ddab139e569c',
               'pubchemlite_mass.npy': 'f107bdf361b75fb2f6115abb2a28eda053b476b6c3694f4b0a2bfdadb248730f',
               'pubchemlite_meta.pkl': '3c9a18c7662022bce51759b1660292b712fe7544459020e38299d2f0747517ce'}


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def keys(d, name):
    return [str(k) for k in pickle.load(open(os.path.join(d, name), 'rb'))['keys']]


def main():
    # (1) 資産の写し
    os.makedirs(COPY, exist_ok=True)
    over = {'coconut-casmi26-candidates': COCO, 'casmi-chebi-lmsd-structures': BIO}
    for nm in sorted(os.listdir(A71)):
        src = str(Path(over.get(nm, os.path.join(A71, nm))).resolve())
        dst = os.path.join(COPY, nm)
        if os.path.islink(dst):
            assert os.readlink(dst) == src, (dst, os.readlink(dst), src)
        else:
            os.symlink(src, dst)
    assert all(os.path.isdir(os.path.join(COPY, k)) for k in over)
    # (2) 期待値
    bio_sha = {n: sha(os.path.join(BIO, n)) for n in OLD_BIO_SHA}
    pcl_sha = {n: sha(os.path.join(PCL, n)) for n in OLD_PCL_SHA}
    m26 = json.load(open(os.path.join(A71, 'MANIFEST_p026.json')))['files']
    coco_files = sorted(k for k in m26 if k.startswith('coconut-casmi26-candidates/'))
    assert len(coco_files) == 4, coco_files
    coco_sha = {k: {'sha256': sha(os.path.join(COCO, os.path.basename(k)))} for k in coco_files}
    ck = set(keys(COCO, 'coco_meta.pkl'))
    bk = keys(BIO, 'bio_meta.pkl')
    bnew = sum(k not in ck for k in bk)
    ck |= set(bk)
    pnew = sum(k not in ck for k in keys(PCL, 'pubchemlite_meta.pkl'))
    chk = json.load(open(CHK))
    assert (bnew, pnew) == (chk['bio_new'], chk['pcl_new']), ('engine 2 の再走のログの数と違う', bnew, pnew, chk['bio_new'], chk['pcl_new'])
    nb = json.load(open(SRC))
    REPL = [("'%s': '%s'" % (n, OLD_BIO_SHA[n]), "'%s': '%s'" % (n, bio_sha[n])) for n in OLD_BIO_SHA] + \
           [("'%s': '%s'" % (n, OLD_PCL_SHA[n]), "'%s': '%s'" % (n, pcl_sha[n])) for n in OLD_PCL_SHA] + [
        ("P71['bnew_log'] == P71['bnew_counted'] == 98433", f"P71['bnew_log'] == P71['bnew_counted'] == {bnew}"),
        ("期待 98433)')", f"期待 {bnew}  [p103 O3O8])')"),
        ("P84['pcnew_log'] == P84.get('pcnew_counted') == 356820", f"P84['pcnew_log'] == P84.get('pcnew_counted') == {pnew}"),
        ("期待 356820)')", f"期待 {pnew}  [p103 O3O8])')"),
        ("    _keep71 = {k: v for k, v in _m26.items() if not k.startswith('chebi-lipidmaps-casmi26/')}\n",
         "    _keep71 = {k: v for k, v in _m26.items() if not k.startswith('chebi-lipidmaps-casmi26/')}\n"
         f"    _keep71.update({json.dumps(coco_sha)})  # [p103 O3O8] COCONUT bank は自前 (build_coconut.py を COCONUT 10-2026 に) の sha256\n"),
    ]
    n = {o: 0 for o, _ in REPL}
    n_comp = 0
    for c in nb['cells']:
        if c['cell_type'] != 'code':
            continue
        s = ''.join(c['source']) if isinstance(c['source'], list) else c['source']
        s0 = s
        for o, nw in REPL:
            n[o] += s.count(o)
            s = s.replace(o, nw)
        if any(o in s0 for o, _ in REPL):
            compile(s, 'p103_c1nb38_check', 'exec')   # 置き換えたセルが構文として通ること (10-25: 字下げ違いで c1 が 54 分後に落ちた)
            n_comp += 1
        c['source'] = s
    assert all(v == 1 for v in n.values()), n
    assert n_comp == 2, n_comp
    os.makedirs(os.path.dirname(DST), exist_ok=True)
    json.dump(nb, open(DST, 'w'), indent=1, ensure_ascii=False)
    meta = dict(nb=DST, assets71=COPY, bio_sha=bio_sha, pcl_sha=pcl_sha, coco_sha={k: v['sha256'] for k, v in coco_sha.items()},
                bnew=bnew, pnew=pnew, n_repl=len(REPL))
    json.dump(meta, open(os.path.join(os.path.dirname(DST), 'p103_c1nb38.json'), 'w'), indent=1)
    print('[p103 c1nb38]', json.dumps(meta, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
