"""PROP-103 段 2 腕 P1 の jnp_c1 用 NB: PROP-102 の測る NB (casmi26-p102q、own3d_fix_q の c1 と同じ) を写し、
MANIFEST_p026 の照合 (cell 11 の _keep71) の期待値を資産の木 assets_v1 の実体の sha256 に update する (型は p103_s1_c1nb5.py)。

- 資産の木 data/processed/p103/s2/assets_v1/casmi26-p071-assets (scripts/p103_s2_assets.py) を p096_nbrun.py に
  --input casmi26-p071-assets=<木> で渡す。NB の find は変えない:
    cell 3 POOL_DIR = find('pool_meta.parquet') → 木の casmi26-v2-pool (= tables_v1/pool、/kaggle/input に pool_meta は 1 本だけ)
    cell 8 の PubChem の枠 (pc_runner) は POOL_DIR の pool_meta・pool_fp・fp_bits → pool_v1 (r-meter の P096_POOL と同じ)
    cell 17 (知名度 pool_lsid) は p1_capture.pkl の inject で exec しない (P1 の list は tables_v1/pop で作った)
- 照合の期待値: _keep71 の全 key について木の実体の sha256 を計算し、元と違う key だけ update する。違う key は全部
  evidence p103-s2/assets_v1.json の replaced (差し替えた entry) か casmi26-v4b-models/MANIFEST.json (書き換えた写し) に入ることを assert
出力: data/processed/p103/s2/nb/casmi26-p103p1/casmi26-p103p1.ipynb (git 外)、evidence experiments/evidence/p103-s2/c1nb_p1.json
usage: scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p103_s2_c1nb.py [--which v1d --name p103p2]
  P2 (10-26): --which v1d = 資産の木 assets_v1d (derivation の表も自前、evidence assets_v1d.json) → nb/casmi26-p103p2、evidence c1nb_p2.json
"""
import argparse, hashlib, json, os
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
S2 = os.path.join(MAIN, 'processed/p103/s2')
SRC = os.path.join(MAIN, 'processed/p102/nb/casmi26-p102q/casmi26-p102q.ipynb')
A71 = os.path.join(MAIN, 'processed/kaggle_assets/casmi26-p071-assets')
TREE = os.path.join(S2, 'assets_v1/casmi26-p071-assets')
EV = os.path.join(ROOT, 'experiments/evidence/p103-s2')


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def main():
    global TREE
    ap = argparse.ArgumentParser()
    ap.add_argument('--which', default='v1', choices=['v1', 'v1d'])
    ap.add_argument('--name', default='p103p1')
    a = ap.parse_args()
    TREE = os.path.join(S2, f'assets_{a.which}/casmi26-p071-assets')
    m26 = json.load(open(os.path.join(A71, 'MANIFEST_p026.json')))['files']
    keep = {k: v for k, v in m26.items() if not k.startswith('chebi-lipidmaps-casmi26/')}
    assert len(keep) == 187, len(keep)
    for k in keep:
        assert os.path.exists(os.path.join(TREE, k)), ('木に無い', k)
    with ThreadPoolExecutor(4) as ex:
        got = dict(zip(keep, ex.map(lambda k: sha(os.path.join(TREE, k)), keep)))
    upd = {k: {'sha256': got[k]} for k in keep if got[k] != keep[k]['sha256']}
    ev = json.load(open(os.path.join(EV, f'assets_{a.which}.json')))
    assert os.path.realpath(ev['root']) == os.path.realpath(TREE), (ev['root'], TREE)
    rep = {('casmi26-v4b-models/' + r if r.startswith('code/') else r): s for r, s in ev['replaced'].items()}
    allowed = set(rep) | {'casmi26-v4b-models/MANIFEST.json'}
    stray = sorted(set(upd) - allowed)
    assert not stray, ('差し替えていない entry の sha256 が違う', stray)
    same = sorted(k for k in keep if k in rep and k not in upd)
    assert upd, '差し替えが 1 本も照合に出ない'
    nb = json.load(open(SRC))
    old = "    _keep71 = {k: v for k, v in _m26.items() if not k.startswith('chebi-lipidmaps-casmi26/')}\n"
    new = old + f"    _keep71.update({json.dumps(upd)})  # [p103 P1] pool・知名度・v4b res を自前の表 (pool_v1、assets_v1) に替えた sha256\n"
    n = 0
    for c in nb['cells']:
        if c['cell_type'] != 'code':
            continue
        s = ''.join(c['source']) if isinstance(c['source'], list) else c['source']
        if old in s:
            n += s.count(old)
            s = s.replace(old, new)
            compile(s, 'p103_s2_c1nb_check', 'exec')
        c['source'] = s
    assert n == 1, n
    dst = os.path.join(S2, f'nb/casmi26-{a.name}/casmi26-{a.name}.ipynb')
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    json.dump(nb, open(dst, 'w'), indent=1, ensure_ascii=False)
    meta = dict(nb=dst, nb_sha256=sha(dst), tree=TREE, n_keep=len(keep), n_update=len(upd), update=sorted(upd),
                replaced_in_keep_but_same_sha=same, replaced_not_in_manifest=sorted(set(rep) - set(keep)))
    json.dump(meta, open(os.path.join(EV, 'c1nb_p1.json' if a.name == 'p103p1' else f'c1nb_{a.name[4:]}.json'), 'w'), indent=1, ensure_ascii=False)
    print('[p103 s2 c1nb]', json.dumps({k: v for k, v in meta.items() if k != 'update'}, ensure_ascii=False), flush=True)
    print('[p103 s2 c1nb] update', meta['update'], flush=True)


if __name__ == '__main__':
    main()
