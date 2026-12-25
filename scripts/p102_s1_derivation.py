"""PROP-102 段 1: derivation の class-3 事前表 (res/derivation/prior_tables.pkl) を自前で作る (.venv、rdkit 2026.3.3、CPU)。

元の builder (work/analysis/class3_v2/priors.py・res_derivation.py) は無いので、fe_v4/fams/derivation.py の docstring と Priors (表の読み方)
に合わせて組み直す:
  親     : COCONUT の pool の行 (v2-pool の src 2・3) から seed 0 で 30,000 (Ahmed の meta: n_parents 29,994)
  産物   : 親ごとに 71 変換 (derive6._TRANSFORMS) を derivation.enumerate_products (max 200、重原子数の検査・canonical SMILES で重複除去)
  found  : 産物の casmi.metric key が pool の key の集合にある (「target is pool existence of the product」)。key の計算は
           (式 + rdMolHash ElementGraph) が pool のどれかと一致する産物だけ (互変異性体は式と重原子の骨格を保つ → 取りこぼし無し、
           --check で無作為の産物に直接 key を当てて確かめる)
  表     : glob = Σfound / Σ産物、tf[name] = (found, 産物)、env[r][(name, Morgan r の site 環境 id)] = (found, 産物) (r = 1, 2, 3、site < 0 は env に数えない)
--ver full : 除く key なし (全 train) / jh : exclude_keys (J ∪ H ∪ 読む panel の正解、p102_s1_keys.py) を親と found の両方から除く。
           同じ親の抽出 (jh は除く key の親を落とす) と同じ産物で両版を 1 回で作る
出力: data/processed/p102/tables/<ver>/res/derivation/prior_tables.pkl (git 外、推論コードと同じ path 構成) と build_log.json
usage: scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p102_s1_derivation.py
"""
import argparse, importlib.util, json, os, pickle, sys, time
from collections import defaultdict
from multiprocessing import Pool

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
CODE = os.path.join(MAIN, 'processed/kaggle_assets/casmi26-p071-assets/casmi26-v4b-models/code')
# repo の casmi.metric をファイルから別名で読む (Ahmed の casmi パッケージと名前がぶつかるため)
_spec = importlib.util.spec_from_file_location('own_metric', os.path.join(ROOT, 'src/casmi/metric.py'))
metric = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(metric)
sys.path[:0] = [CODE, os.path.join(CODE, 'fe_v4')]
from fams import derivation as dv  # noqa: E402
import derive6  # noqa: E402

V2 = os.path.join(MAIN, 'processed/kaggle_assets/casmi26-p071-assets/casmi26-v2-pool')
S1 = os.path.join(MAIN, 'processed/p102/s1')
# PROP-103 段 2: pool・res・表の出力先を env で替えられる (既定は不変)。P103_POOL = pool_meta の dir、P103_FNRES = fragnet の rec_* の dir、
# P103_S1 = pool_mkeys・exclude_keys・pool_skel の dir、P103_TAB = 表の出力の根 (既定 processed/p102/tables)
V2 = os.environ.get('P103_POOL', V2)
S1 = os.environ.get('P103_S1', S1)
TABROOT = os.environ.get('P103_TAB', os.path.join(MAIN, 'processed/p102/tables'))

N_PARENTS = 30000
G = {}


def skel(smi):
    from rdkit import Chem
    from rdkit.Chem import rdMolHash, rdMolDescriptors
    m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
    if m is None:
        return ''
    try:
        return rdMolDescriptors.CalcMolFormula(m) + '|' + rdMolHash.MolHash(m, rdMolHash.HashFunction.ElementGraph)
    except Exception:
        return ''


def _skel_chunk(smis):
    return [skel(s) for s in smis]


def pool_skel(nw):
    f = os.path.join(S1, 'pool_skel.npy')
    if os.path.exists(f):
        return np.load(f, allow_pickle=True)
    smi = pd.read_parquet(os.path.join(V2, 'pool_meta.parquet'), columns=['smiles']).smiles.astype(str).tolist()
    with Pool(nw) as p:
        sk = [k for part in p.imap(_skel_chunk, [smi[i:i + 2000] for i in range(0, len(smi), 2000)]) for k in part]
    sk = np.array(sk, dtype=object)
    np.save(f, sk, allow_pickle=True)
    return sk


def _parent_chunk(args):
    """親の束 → 親ごとの産物の行 (tf 番号, env1, env2, env3, found_full, found_jh) の list (束と同じ順) と数え。"""
    chunk, check = args
    from rdkit import Chem
    names = G['names']
    per = []
    cnt = dict(parents=0, parse_fail=0, products=0, skel_pass=0, key_fail=0, check_n=0, check_miss=0)
    for psmi in chunk:
        rows = []
        mol = Chem.MolFromSmiles(psmi)
        if mol is None:
            cnt['parse_fail'] += 1
            per.append(np.zeros((0, 6), np.int64))
            continue
        cnt['parents'] += 1
        envs = dv.atom_envs(mol)
        for ti, name in enumerate(names):
            for pm, s, site in dv.enumerate_products(mol, name, dv.MAX_PROD_TABLE):
                cnt['products'] += 1
                e = envs.get(site, (-1, -1, -1)) if site >= 0 else (-1, -1, -1)
                ff = fj = False
                if skel(s) in G['skset']:
                    cnt['skel_pass'] += 1
                    k = metric.metric_key(s)
                    if k is None:
                        cnt['key_fail'] += 1
                    else:
                        ff = k in G['keys_full']; fj = k in G['keys_jh']
                elif check and cnt['products'] % 50 == 0:       # 取りこぼしの検査: 骨格で落ちた産物に直接 key を当てる
                    cnt['check_n'] += 1
                    k = metric.metric_key(s)
                    if k is not None and k in G['keys_full']:
                        cnt['check_miss'] += 1
                rows.append((ti, e[0], e[1], e[2], ff, fj))
        per.append(np.array(rows, dtype=np.int64).reshape(-1, 6))
    return per, cnt


def make_tables(R, names, n_par, note):
    """R: (n, 6) 行 (tf, e1, e2, e3, found_full, found_jh) → Priors が読む dict。"""
    out = {}
    for ver, col in (('full', 4), ('jh', 5)):
        r = R[ver]
        f = r[:, col].astype(np.float64)
        tf = {}
        for ti, nm in enumerate(names):
            m = r[:, 0] == ti
            if m.any():
                tf[nm] = (float(f[m].sum()), float(m.sum()))
        env = {}
        for rr in (1, 2, 3):
            ok = r[:, rr] >= 0
            k = r[ok, 0] * (1 << 33) + r[ok, rr]          # Morgan の unfolded id は uint32
            u, inv = np.unique(k, return_inverse=True)
            s = np.bincount(inv, weights=f[ok]); n = np.bincount(inv)
            env[rr] = {(names[int(x >> 33)], int(x & ((1 << 33) - 1))): (float(a), float(b)) for x, a, b in zip(u, s, n)}
        out[ver] = dict(glob=float(f.sum() / len(f)), tf=tf, env=env,
                        meta=dict(n_rows=int(len(r)), n_parents=int(n_par[ver]), min_n=dv.MIN_N, a=dv.A,
                                  built=time.strftime('%Y-%m-%d %H:%M'), note=note[ver]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n-parents', type=int, default=N_PARENTS)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--tag', default='', help='出力の版名の接尾 (抽出の揺れの床: --seed 1 --tag _s1)')
    a = ap.parse_args()
    assert metric.rdkit_version_ok()
    t0 = time.time()
    nw = int(os.environ.get('CASMI_MAX_WORKERS', '4'))
    pm = pd.read_parquet(os.path.join(V2, 'pool_meta.parquet'), columns=['smiles', 'src'])
    pkey = np.load(os.path.join(S1, 'pool_mkeys.npy'))
    X = set(pd.read_parquet(os.path.join(S1, 'exclude_keys.parquet')).metric_key)
    assert len(pkey) == len(pm) and len(X) > 5000
    sk = pool_skel(nw)
    print(f'pool の骨格 {len(sk):,} ({(sk == "").sum()} 失敗)、{time.time() - t0:.0f}s', flush=True)
    G['skset'] = set(sk[sk != '']) ; G['names'] = sorted(derive6._TRANSFORMS)
    assert len(G['names']) == 71, len(G['names'])
    G['keys_full'] = set(pkey[pkey != '']); G['keys_jh'] = G['keys_full'] - X
    rng = np.random.default_rng(a.seed)
    cand = np.flatnonzero(np.isin(pm.src.values, (2, 3)) & (pkey != ''))
    par = rng.choice(cand, a.n_parents, replace=False)
    par_jh = par[~np.isin(pkey[par], list(X))]
    smi = pm.smiles.astype(str).values
    jobs = [(list(smi[par[i:i + 100]]), True) for i in range(0, len(par), 100)]
    per, cnt = [], defaultdict(int)
    with Pool(nw) as p:
        for k, (r, c) in enumerate(p.imap(_parent_chunk, jobs)):
            per.extend(r)
            for kk, v in c.items():
                cnt[kk] += v
            if k % 30 == 0:
                print(f'  {k + 1}/{len(jobs)} 束、産物 {cnt["products"]:,}、{time.time() - t0:.0f}s', flush=True)
    assert len(per) == len(par)
    keep_par = ~np.isin(pkey[par], list(X))
    R = np.concatenate(per)
    R_jh = np.concatenate([r for r, kp in zip(per, keep_par) if kp])
    tabs = make_tables({'full': R, 'jh': R_jh}, G['names'], {'full': int(cnt['parents']), 'jh': int(sum(len(r) > 0 for r, kp in zip(per, keep_par) if kp))},
                       {'full': 'PROP-102 段 1 自前 (全 train、除く key なし)', 'jh': 'PROP-102 段 1 自前 (J ∪ H ∪ 読む panel の正解の key を親と found から除く)'})
    log = dict(counts=dict(cnt), n_parents_sampled=int(len(par)), n_parents_jh=int(len(par_jh)), rows_full=int(len(R)), rows_jh=int(len(R_jh)),
               secs=round(time.time() - t0))
    for ver, T in tabs.items():
        od = os.path.join(TABROOT, ver + a.tag, 'res/derivation'); os.makedirs(od, exist_ok=True)
        pickle.dump(T, open(os.path.join(od, 'prior_tables.pkl'), 'wb'))
        log[ver] = dict(glob=T['glob'], n_rows=T['meta']['n_rows'], n_env={r: len(T['env'][r]) for r in (1, 2, 3)},
                        found=float(sum(s for s, n in T['tf'].values())))
    # 除く key の親・found が jh に 0 であることの検査 (found は key の集合で除いている)
    assert not (set(pkey[par_jh]) & X)
    json.dump(log, open(os.path.join(TABROOT, f'derivation_build_log{a.tag}.json'), 'w'), indent=1, ensure_ascii=False)
    print(json.dumps(log, ensure_ascii=False))


if __name__ == '__main__':
    main()
