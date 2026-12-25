"""PROP-140 考察 (考察レビュー 1 巡目 M11、記述、.venv、CPU): MB32 (正解 32 個が全部 PS に居る = Q_ps は正解そのものの擬似を学んだ) の
FP 単独の窓の順位を、Q_up1 (base) と Q_ps up1 (80k、s7・s17) で比べる。g02_win.py の窓の作り (A の集合 = p134/feat/mb32.parquet の行、
Ahmed の 10,226 bit、fz = FP · z、正解の順位 = 1 + 正解でない候補で fz ≥ 正解の fz の数、≤ 25 の外は 0) をそのまま mb32 の lane に。
z: base = p134/qz/mb32_q_up1_s{7,17}.npz (Q_up1、80k、2 view の平均)、腕 = p140/qz_s1/mb32_q_ps_up1_s{7,17}.npz (g02_80k の EV1 と同じ作り)。
窓: raw (全候補、MB32 の主) / out (PS に居る decoy を除く。正解は PS に居るので残す)。正解より上の decoy の数 (PS の内 / 外) も。
→ experiments/evidence/p140-s1/m11_mb32.json (分子ごとの表は書かない、32 行)
usage: CASMI_MAX_WORKERS=4 scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p140/m11_mb32.py
"""
import json, os, sys
from multiprocessing import get_context

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'scripts')); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, 'src'))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import g02_win as G  # noqa: E402

PR = G.PR
EVP = os.path.join(ROOT, 'experiments/evidence/p140-s1/m11_mb32.json')
ZS = dict(base_s7='p134/qz/mb32_q_up1_s7.npz', base_s17='p134/qz/mb32_q_up1_s17.npz',
          ps_s7='p140/qz_s1/mb32_q_ps_up1_s7.npz', ps_s17='p140/qz_s1/mb32_q_ps_up1_s17.npz')


def main():
    assert not os.path.exists(EVP), ('済み', EVP)
    T = pd.read_parquet(os.path.join(PR, 'p134/feat/mb32.parquet'), columns=['molecule_id', 'key', 'mkey', 'smiles', 'y'])
    T['molecule_id'] = T.molecule_id.astype(str)
    smi = T.smiles.tolist(); CH = 500
    with get_context('spawn').Pool(int(os.environ.get('CASMI_MAX_WORKERS', 4))) as pool:
        res = pool.map(G._fp, [smi[i:i + CH] for i in range(0, len(smi), CH)])
    fp = np.concatenate([r[0] for r in res]); ok = np.concatenate([r[1] for r in res])
    assert len(fp) == len(T) and ok.mean() > 0.99, ok.mean()
    ps = set(pd.read_parquet(os.path.join(PR, 'p140/pseudo/ps_keys.parquet')).key)
    T['in_ps'] = T.mkey.astype(str).str[:14].isin(ps).values
    tin = T[T.y == 1].groupby('molecule_id').in_ps.any()
    assert T.molecule_id.nunique() == 32, T.molecule_id.nunique()
    rep = dict(prop='PROP-140', id='p140-b5 (M11 の記述)', window='p134/feat/mb32.parquet (A の集合)', n_rows=int(len(T)),
               n_mol=int(T.molecule_id.nunique()), n_truth_in_window=int(len(tin)), n_truth_in_ps=int(tin.sum()),
               ps_share_of_window=round(float(T.in_ps.mean()), 4), z=ZS)
    R = {}
    for nm, zp in ZS.items():
        zf = np.load(os.path.join(PR, zp)); zi = dict(zip(zf['molecule_id'].astype(str), range(len(zf['molecule_id'])))); Z = zf['z']
        assert np.abs(Z).sum(1).min() > 0, (nm, 'z が全ゼロの分子')
        rows = []
        for mid, idx in T.groupby('molecule_id', sort=False).indices.items():
            sub = T.iloc[idx]
            F = np.unpackbits(fp[idx], axis=1)[:, :G.NB].astype(np.float32)
            fz = F @ Z[zi[mid]]
            fz[~ok[idx]] = -np.inf
            y = sub.y.values == 1; inps = sub.in_ps.values
            r = dict(molecule_id=mid, has_truth=bool(y.any()))
            if y.any():
                tv = fz[y].max(); oth = ~y; ab = oth & (fz >= tv)
                for w, m in (('raw', oth), ('out', oth & ~inps)):
                    rk = 1 + int((ab & m).sum()); r[f'rr_{w}'] = 1.0 / rk if rk <= 25 else 0.0; r[f'rank_{w}'] = rk
                r['nab_in'] = int((ab & inps).sum()); r['nab_out'] = int((ab & ~inps).sum())
            else:
                r.update(rr_raw=0.0, rr_out=0.0, rank_raw=np.nan, rank_out=np.nan, nab_in=0, nab_out=0)
            rows.append(r)
        R[nm] = pd.DataFrame(rows).set_index('molecule_id')
    mids = R['base_s7'].index
    for nm in R:
        R[nm] = R[nm].reindex(mids)
    for w in ('raw', 'out'):
        b = (R['base_s7'][f'rr_{w}'] + R['base_s17'][f'rr_{w}']) / 2; p = (R['ps_s7'][f'rr_{w}'] + R['ps_s17'][f'rr_{w}']) / 2
        d = p - b
        rep[w] = dict(rr_base=round(float(b.mean()), 4), rr_ps=round(float(p.mean()), 4), d=round(float(d.mean()), 5),
                      se=round(float(d.std(ddof=1) / np.sqrt(len(d))), 5),
                      d_s7=round(float((R['ps_s7'][f'rr_{w}'] - R['base_s7'][f'rr_{w}']).mean()), 5),
                      d_s17=round(float((R['ps_s17'][f'rr_{w}'] - R['base_s17'][f'rr_{w}']).mean()), 5),
                      n_up=int((d > 0).sum()), n_down=int((d < 0).sum()),
                      top1_base=round(float(((R['base_s7'][f'rank_{w}'] == 1).astype(float) + (R['base_s17'][f'rank_{w}'] == 1)).mean() / 2), 4),
                      top1_ps=round(float(((R['ps_s7'][f'rank_{w}'] == 1).astype(float) + (R['ps_s17'][f'rank_{w}'] == 1)).mean() / 2), 4))
    rep['decoy_above'] = dict(base_in=round(float((R['base_s7'].nab_in + R['base_s17'].nab_in).mean() / 2), 3),
                              base_out=round(float((R['base_s7'].nab_out + R['base_s17'].nab_out).mean() / 2), 3),
                              ps_in=round(float((R['ps_s7'].nab_in + R['ps_s17'].nab_in).mean() / 2), 3),
                              ps_out=round(float((R['ps_s7'].nab_out + R['ps_s17'].nab_out).mean() / 2), 3))
    rep['c_side'] = 'C の上 (守りつき、p140-s1 guards3): MB32 −0.0047 (32 分子)'
    os.makedirs(os.path.dirname(EVP), exist_ok=True)
    json.dump(rep, open(EVP, 'w'), indent=1, ensure_ascii=False)
    print(json.dumps(rep, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
