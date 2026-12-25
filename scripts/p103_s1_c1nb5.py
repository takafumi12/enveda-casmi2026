"""PROP-103 段 1 O5 の jnp_c1: PROP-102 の測る NB (casmi26-p102q、own3d_fix_q の c1 と同じ) の engine 2 の ranker (a) (pv) の学習行
(casmi26-ranker-features/rank_train.npz) だけを自前の行 (scripts/p103_s1_o5rows.py の seed 0・1) に替える (型は p103_s1_c1nb6.py)。
NB は E.find('rank_train.npz') で探し fit_pv_rankers が X・Y・M だけを読む。

(1) 学習行の dir: data/processed/p103/o5/rkfeat_s<seed>/ = seed dir の rank_train.npz 1 本だけへのリンク (feat_*.pkl は入れない)
(2) 資産の写しの dir: data/processed/p103/o5/assets71_s<seed> = casmi26-p071-assets の各 entry へのリンク、ただし
    casmi26-simulated-ranker-rows → (1)。p096_nbrun.py に --input casmi26-p071-assets=<写し> で渡す (NB の find は変えない)
(3) NB の健全性セルの assert は外さず、MANIFEST_p026 の照合 (_keep71) の casmi26-simulated-ranker-rows/* の 2 本の sha256 だけを
    自前の値に update する (本数 187 は不変)。置き換えたセルは compile で検査
出力: data/processed/p103/nb/casmi26-p103o5s<seed>/casmi26-p103o5s<seed>.ipynb (git 外)
usage: scripts/run_limited.sh --cores 1 .venv/bin/python scripts/p103_s1_c1nb5.py
"""
import hashlib, json, os
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
P103 = os.path.join(MAIN, 'processed/p103')
SRC = os.path.join(MAIN, 'processed/p102/nb/casmi26-p102q/casmi26-p102q.ipynb')
A71 = os.path.join(MAIN, 'processed/kaggle_assets/casmi26-p071-assets')
SIM = 'casmi26-ranker-features'
FILES = ('rank_train.npz',)


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def _link(src, dst):
    src = str(Path(src).resolve())
    if os.path.islink(dst):
        assert os.readlink(dst) == src, (dst, os.readlink(dst), src)
    else:
        os.symlink(src, dst)


def build(seed: int) -> dict:
    sd = os.path.join(P103, f'o5/rows/seed{seed}')
    sim = os.path.join(P103, f'o5/rkfeat_s{seed}')
    os.makedirs(sim, exist_ok=True)
    for f in FILES:
        assert os.path.getsize(os.path.join(sd, f)) > 0, (sd, f)
        _link(os.path.join(sd, f), os.path.join(sim, f))
    cp = os.path.join(P103, f'o5/assets71_s{seed}')
    os.makedirs(cp, exist_ok=True)
    for nm in sorted(os.listdir(A71)):
        _link(sim if nm == SIM else os.path.join(A71, nm), os.path.join(cp, nm))
    m26 = json.load(open(os.path.join(A71, 'MANIFEST_p026.json')))['files']
    upd = {f'{SIM}/{f}': {'sha256': sha(os.path.join(sim, f))} for f in FILES}
    assert all(k in m26 and m26[k]['sha256'] != v['sha256'] for k, v in upd.items()), '学習行が元と同じ sha256 (替わっていない)'
    ev = json.load(open(os.path.join(ROOT, f'experiments/evidence/p103-s1/o5_rows_seed{seed}.json')))
    assert ev['sha256'] == upd[f'{SIM}/rank_train.npz']['sha256'], 'evidence の sha256 と違う'
    nb = json.load(open(SRC))
    old = "    _keep71 = {k: v for k, v in _m26.items() if not k.startswith('chebi-lipidmaps-casmi26/')}\n"
    new = old + f"    _keep71.update({json.dumps(upd)})  # [p103 O5] ranker (a) の学習行 rank_train.npz は自前 (make_ranker3 の手順、seed {seed}) の sha256\n"
    n = 0
    for c in nb['cells']:
        if c['cell_type'] != 'code':
            continue
        s = ''.join(c['source']) if isinstance(c['source'], list) else c['source']
        if old in s:
            n += s.count(old)
            s = s.replace(old, new)
            compile(s, 'p103_c1nb5_check', 'exec')
        c['source'] = s
    assert n == 1, n
    dst = os.path.join(P103, f'nb/casmi26-p103o5s{seed}/casmi26-p103o5s{seed}.ipynb')
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    json.dump(nb, open(dst, 'w'), indent=1, ensure_ascii=False)
    meta = dict(seed=seed, nb=dst, assets71=cp, simrows=sim, sha=upd)
    json.dump(meta, open(os.path.join(os.path.dirname(dst), 'p103_c1nb5.json'), 'w'), indent=1)
    print('[p103 c1nb5]', json.dumps(meta, ensure_ascii=False), flush=True)
    return meta


if __name__ == '__main__':
    for s in (0, 1):
        build(s)
