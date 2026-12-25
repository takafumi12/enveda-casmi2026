"""PROP-136 の smoke の故障注入の木と器の dataset.json を作る (scripts/p136_smoke_chain.sh が smoke の前に回す)。

故障注入の木 = data/processed/kaggle_assets/<slug>-fault/<slug>/: 役の木 (scripts/p136/e1_datasets.py) の file を hardlink で並べ、
fragnet/stageB.txt だけを写して末尾に 1 行足す (MANIFEST.json は元のまま)。NB の cell 15 の I2 の入口の assert
'[p136] I2: fragnet_stageB の sha256 が凍結値と違う' が発火することを smoke の fault の区画で見る。元の file は書き換えない (hardlink に書かない)。
dataset.json = [{tree, manifest_sha}] (器の smk_preflight が木の MANIFEST の sha を照らす)。
usage: scripts/run_limited.sh --cores 1 .venv/bin/python scripts/p136/fault_tree.py <p|rs> <evidence の dir>
"""
import hashlib, json, os, shutil, sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
KA = os.path.join(MAIN, 'processed/kaggle_assets')
SLUG = {'p': 'casmi26-p136-p', 'rs': 'casmi26-p136-rs'}
BROKEN = 'fragnet/stageB.txt'


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def main(arm, ev):
    slug = SLUG[arm]
    src = os.path.join(KA, slug, slug)
    frozen = json.load(open(os.path.join(ROOT, 'experiments/evidence/p136-s0/e1_datasets.json')))[arm]
    assert os.path.realpath(frozen['tree']) == os.path.realpath(src), (frozen['tree'], src)
    man_sha = sha(os.path.join(src, 'MANIFEST.json'))
    assert man_sha == frozen['manifest_sha'], ('役の木の MANIFEST が凍結値と違う', man_sha)
    man = json.load(open(os.path.join(src, 'MANIFEST.json')))
    assert BROKEN in man['sha256'], BROKEN
    dst = os.path.join(KA, f'{slug}-fault', slug)
    if os.path.isdir(os.path.dirname(dst)):
        shutil.rmtree(os.path.dirname(dst))
    n = 0
    for dp, dns, fs in os.walk(src):
        dns[:] = [d for d in dns if d != '__pycache__']
        for f in fs:
            rel = os.path.relpath(os.path.join(dp, f), src)
            out = os.path.join(dst, rel)
            os.makedirs(os.path.dirname(out), exist_ok=True)
            if rel == BROKEN:
                shutil.copyfile(os.path.join(dp, f), out)
                with open(out, 'a') as g:
                    g.write('\n# PROP-136 smoke fault\n')
            else:
                os.link(os.path.join(dp, f), out)
            n += 1
    assert sha(os.path.join(src, BROKEN)) == man['sha256'][BROKEN], '元の stageB が変わった'
    assert sha(os.path.join(dst, BROKEN)) != man['sha256'][BROKEN]
    assert sha(os.path.join(dst, 'MANIFEST.json')) == man_sha
    os.makedirs(ev, exist_ok=True)
    json.dump([dict(tree=src, manifest_sha=man_sha, arm=arm)], open(os.path.join(ev, 'dataset.json'), 'w'), indent=1)
    print(f'[p136 fault_tree] {slug}: {n} file (hardlink、{BROKEN} だけ写して壊した) → {dst} | dataset.json {ev}', flush=True)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
