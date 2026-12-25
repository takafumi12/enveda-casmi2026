"""PROP-138 0a: 近さの表 (遠い帯の差は見ない。正解構造の近さだけ)。

近さ = 評価の分子の正解構造と参照の構造の ECFP4 (radius 2・2048 bit、casmi.roles._fps) の Tanimoto の最大 (同じ key14 の構造は除く)。
参照 2 つ:
  up  = roles_v2 の役割 upstream (前段 up1 が学ぶ構造、260,661)
  old = split_v2 の train (fold != 'J') の全構造 (D3 の時代の提出版の前段が学んだ構造の近似、要確認: §1 の前提表・論点 6)
問いの組:
  ev1  = roles_v2 の role dev (EV1 1,571)。up に居ないことを assert (§3.3 T3)
  d3   = D3 の 9 lane (p128/s1b/per_mol9 の 3,034 分子)。同じ key を除くだけ
  j    = J-c1np 250・J-c1x 501 (C1 の材料、記述だけ)
  coco = train に居ない COCONUT から無作為の 2,000 (test の C2 の代理 ①、§1.2・0c)。電荷 0・質量 150〜1,200
出力: data/processed/p138/tc_{ev1,d3,j,coco}.parquet (git 外)、experiments/evidence/p138-pre/tc_meta.json
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p138/tc.py
"""
import hashlib, json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'src'))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from rdkit import Chem, DataStructs, RDLogger  # noqa: E402
from rdkit.Chem import rdFingerprintGenerator  # noqa: E402
from casmi import roles as RO  # noqa: E402

RDLogger.DisableLog('rdApp.*')
PR = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed')
OUT = os.path.join(PR, 'p138'); os.makedirs(OUT, exist_ok=True)
EV = os.path.join(ROOT, 'experiments/evidence/p138-pre'); os.makedirs(EV, exist_ok=True)
GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)   # casmi.roles._fps と同じ設定
COCO_N, COCO_SEED = 2000, 138


def fps_safe(smiles):
    out, bad = [], []
    for i, s in enumerate(smiles):
        m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        if m is None:
            bad.append(i); out.append(None)
        else:
            out.append(GEN.GetFingerprint(m))
    return out, bad


def refs():
    st = pd.read_parquet(RO.RV / 'structs.parquet', columns=['key', 'smiles_orig', 'role'])
    up = st[st.role == 'upstream'].drop_duplicates('key').reset_index(drop=True)
    g = pd.read_parquet(os.path.join(PR, 'splits/split_v2/groups.parquet'), columns=['metric_key', 'normalized_smiles', 'fold'])
    old = g[g.fold.astype(str) != 'J'].drop_duplicates('metric_key').rename(columns={'metric_key': 'key', 'normalized_smiles': 'smiles_orig'})
    out = {}
    for nm, d in (('up', up), ('old', old.reset_index(drop=True))):
        t0 = time.time(); f, bad = fps_safe(d.smiles_orig.tolist())
        assert len(bad) <= 0.001 * len(d), f'{nm}: 読めない SMILES が多い {len(bad)}'
        keep = [i for i in range(len(d)) if f[i] is not None]
        keys = d.key.values[keep]
        out[nm] = dict(fps=[f[i] for i in keep], keys=keys, n=len(keep), n_bad=len(bad),
                       sha=hashlib.sha256('\n'.join(sorted(keys)).encode()).hexdigest()[:16])
        print(f'参照 {nm}: {len(keep)} 構造 (読めない {len(bad)})、{time.time() - t0:.0f}s', flush=True)
    return out, set(st.key)


def nearest(qsmiles, qkeys, R):
    fq = RO._fps(qsmiles)            # 問いは読めなければ落とす
    keys = R['keys']; idx = {}
    for i, k in enumerate(keys):
        idx.setdefault(k, []).append(i)
    mx = np.empty(len(fq)); nk = np.empty(len(fq), dtype=object); nself = np.zeros(len(fq), dtype=int)
    for j, (f, k) in enumerate(zip(fq, qkeys)):
        s = np.asarray(DataStructs.BulkTanimotoSimilarity(f, R['fps']))
        if k in idx:
            s[idx[k]] = -1.0; nself[j] = len(idx[k])
        a = int(s.argmax()); mx[j] = s[a]; nk[j] = keys[a]
    assert np.isfinite(mx).all() and (mx >= 0).all() and (mx <= 1).all()
    return mx, nk, nself


def queries(train_keys):
    st = pd.read_parquet(RO.RV / 'structs.parquet', columns=['key', 'smiles_orig', 'role', 'source', 'layer0', 'cluster', 'np_score'])
    ev1 = st[st.role == 'dev'].rename(columns={'smiles_orig': 'smiles', 'cluster': 'cl'}).reset_index(drop=True)
    assert len(ev1) == 1571 and ev1.key.is_unique
    ev1['molecule_id'] = ev1.key
    # D3 の 9 lane
    p9 = pd.read_parquet(os.path.join(PR, 'p128/s1b/per_mol9.parquet'), columns=['lane', 'molecule_id', 'panel', 'layer', 'cl'])
    assert len(p9) == 3034 and p9.molecule_id.is_unique
    tr = pd.concat([pd.read_parquet(os.path.join(PR, p, 'truth.parquet'))[['molecule_id', 'smiles', 'key']] for p in
                    ('p033/panels/e180_all1572', 'p033/panels/mb116', 'p110/panels/mm2a')])
    # J の正解は split_v2 の groups から (J_<group_id>。候補の表の y は窓に正解の無い 3 分子を欠く)
    gj = pd.read_parquet(os.path.join(PR, 'splits/split_v2/groups.parquet'), columns=['group_id', 'normalized_smiles', 'metric_key'])
    gj = gj.drop_duplicates('group_id').set_index('group_id')   # group は SMILES の表記ごとの行 (同じ metric の群)
    js = []
    for lane, f in (('j_c1np', 'p122/featc/j_c1np.parquet'), ('j_c1x', 'p123/featc/j_c1x.parquet')):
        ids = pd.read_parquet(os.path.join(PR, f), columns=['molecule_id']).molecule_id.drop_duplicates()
        t = pd.DataFrame(dict(molecule_id=ids.values, lane=lane))
        gid = t.molecule_id.str.split('_').str[1].astype(int)
        t['smiles'] = gj.normalized_smiles.reindex(gid).values; t['key'] = gj.metric_key.reindex(gid).values
        assert t.smiles.notna().all(), lane
        js.append(t)
    jn, jx = js
    assert len(jn) == 250 and len(jx) == 501, (len(jn), len(jx))
    jn_map = dict(zip('jnp_' + jn.key.str[:14], jn.smiles))
    sm = dict(zip(tr.molecule_id, tr.smiles)); sm.update(jn_map)
    p9['smiles'] = p9.molecule_id.map(sm)
    assert p9.smiles.notna().all(), f'D3 の SMILES が引けない {p9.smiles.isna().sum()}'
    p9['key'] = p9.molecule_id.str.split('_', n=1).str[1].str[:14]
    mm = p9.lane.str.startswith('mm2a')        # M2A_xxxxx は key を truth から
    p9.loc[mm, 'key'] = p9.loc[mm, 'molecule_id'].map(dict(zip(tr.molecule_id, tr.key))).str[:14]
    assert p9.key.str.len().eq(14).all()
    j = pd.concat([jn, jx])[['lane', 'molecule_id', 'key', 'smiles']].reset_index(drop=True); j['key'] = j.key.str[:14]
    # COCONUT の代理 ①: train (roles_v2 の全構造) と EV1・D3・J の key に居ない、電荷 0・質量 150〜1,200
    co = pd.read_parquet(os.path.join(PR, 'candidate_db/coconut_2026-10.parquet'), columns=['key', 'smiles', 'mass', 'charge'])
    excl = train_keys | set(p9.key) | set(j.key)
    co = co[(co.charge == 0) & co.mass.between(150, 1200) & ~co.key.str[:14].isin(excl)].drop_duplicates('key')
    co = co.sample(n=COCO_N * 2, random_state=COCO_SEED)
    co = co[co.smiles.map(lambda s: Chem.MolFromSmiles(s) is not None)].head(COCO_N).reset_index(drop=True)
    assert len(co) == COCO_N
    co['molecule_id'] = 'coco_' + co.key.str[:14]; co['key'] = co.key.str[:14]
    return dict(ev1=ev1, d3=p9, j=j, coco=co)


def main():
    t0 = time.time()
    R, train_keys = refs()
    Q = queries(train_keys)
    # T3: EV1 の構造は upstream に居ない
    up_keys = set(R['up']['keys'])
    n_in = int(Q['ev1'].key.isin(up_keys).sum())
    assert n_in == 0, f'EV1 の構造が upstream に {n_in} 件居る (T3)'
    meta = dict(prop='PROP-138', stage='0a 近さの表', fp='ECFP4 radius 2 2048 bit (casmi.roles._fps)', self_excl='同じ key14 を除く',
                refs={k: dict(n=v['n'], n_bad=v['n_bad'], key_sha16=v['sha']) for k, v in R.items()},
                ref_def={'up': 'roles_v2 role upstream (drop_duplicates key)', 'old': "split_v2 groups fold != 'J' (metric_key で重複除去、normalized_smiles)"},
                t3_ev1_in_upstream=n_in, n={})
    for nm, q in Q.items():
        for r in ('up', 'old'):
            t1 = time.time()
            mx, nk, ns = nearest(q.smiles.tolist(), q.key.tolist(), R[r])
            q[f'tc_{r}'] = mx; q[f'nn_{r}'] = nk; q[f'nself_{r}'] = ns
            print(f'{nm} × {r}: {len(q)} 分子 {time.time() - t1:.0f}s', flush=True)
        q.to_parquet(os.path.join(OUT, f'tc_{nm}.parquet'), index=False)
        meta['n'][nm] = int(len(q))
        meta.setdefault('nself_up_pos', {})[nm] = int((q.nself_up > 0).sum())
    meta['sec'] = round(time.time() - t0)
    json.dump(meta, open(os.path.join(EV, 'tc_meta.json'), 'w'), ensure_ascii=False, indent=1)
    print(json.dumps(meta, ensure_ascii=False))


if __name__ == '__main__':
    main()
