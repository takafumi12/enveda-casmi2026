"""PROP-140 起案の段 G0-0 (学習なし、CPU): 擬似スペクトルを作る構造の集合 (COCONUT のうち train に居ない構造) は、
遠い帯の分子の近くに構造を持つか (施策が救う対象は実在するか、memory wiring-proposals-need-target-exists-gate)。

近さ = ECFP4 (radius 2・2048 bit、casmi.roles._fps と同じ) の Tanimoto の最大 (同じ key14 を除く)。PROP-138 の tc.py と同じ定義。
  tc_up = 前段が学ぶ構造 (roles_v2 の role upstream) との近さ (PROP-138 の表をそのまま読む)
  tc_ps = 擬似の集合 PS (COCONUT 2026-10 のうち roles_v2 の全構造に居ない key14、電荷 0・質量 150〜1,200) との近さ
問いの組:
  ev1  = EV1 の C2a・C2b (p138/farband_ev1.parquet)。PS に同じ key が居ないことを assert (EV1 は train の構造)
  coco = PROP-138 の test の C2 の代理 ① (train に居ない COCONUT の無作為 2,000、p138/tc_coco.parquet)。PS は自分を含むので自分を除く
読むだけの量 (線にしない): 帯ごとの tc_ps の中央・tc_ps ≥ 0.70 / 0.85 の割合・max(tc_up, tc_ps) で遠い帯 (< 0.70) を出る割合。
  伸びしろの上限の目安: 遠い帯を出た分子が「新しい近さの帯の MRR」に上がるとしたときの D_EV1 の増え (相関の外挿、上限側)。
  RR は p137 の NPX+守り (交差、X_on) の分子ごと (next-moves-2026-11-11 §1.3 と同じ材料)
出力: data/processed/p140/g00/tc_ps_{ev1,coco}.parquet (git 外)・experiments/evidence/p140-g00/g00.json
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p140/g00_tc.py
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
OUT = os.path.join(PR, 'p140', 'g00'); os.makedirs(OUT, exist_ok=True)
EV = os.path.join(ROOT, 'experiments/evidence/p140-g00'); os.makedirs(EV, exist_ok=True)
GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)   # casmi.roles._fps と同じ設定
BANDS = [0.0, 0.40, 0.55, 0.70, 0.85, 1.01]
LAB = ['<0.40', '0.40-0.55', '0.55-0.70', '0.70-0.85', '>=0.85']
W = {'C1': 0.2, 'C2a': 0.3, 'C2b': 0.3}


def ps_set():
    co = pd.read_parquet(os.path.join(PR, 'candidate_db/coconut_2026-10.parquet'), columns=['key', 'smiles', 'mass', 'charge'])
    tr = set(pd.read_parquet(RO.RV / 'structs.parquet', columns=['key']).key)
    co['k14'] = co.key.str[:14]
    n0 = len(co)
    co = co[(co.charge == 0) & co.mass.between(150, 1200) & ~co.k14.isin(tr)].drop_duplicates('k14').reset_index(drop=True)
    fps, keep = [], []
    for i, s in enumerate(co.smiles.tolist()):
        m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        if m is not None:
            fps.append(GEN.GetFingerprint(m)); keep.append(i)
    assert len(keep) >= 0.99 * len(co), f'読めない SMILES が多い {len(co) - len(keep)}'
    co = co.iloc[keep].reset_index(drop=True)
    return co, fps, dict(n_coconut=n0, n_ps=len(co), n_bad=len(keep) and (len(co) - len(keep)),
                         key_sha16=hashlib.sha256('\n'.join(sorted(co.k14)).encode()).hexdigest()[:16])


def nearest(qsmiles, qkeys, fps, keys):
    idx = {k: i for i, k in enumerate(keys)}
    fq = RO._fps(qsmiles)
    assert len(fq) == len(qsmiles), '問いの SMILES が読めない'
    mx = np.empty(len(fq)); nself = np.zeros(len(fq), dtype=int)
    for j, (f, k) in enumerate(zip(fq, qkeys)):
        s = np.asarray(DataStructs.BulkTanimotoSimilarity(f, fps))
        if k in idx:
            s[idx[k]] = -1.0; nself[j] = 1
        mx[j] = s.max()
    assert np.isfinite(mx).all() and (mx >= 0).all() and (mx <= 1).all()
    return mx, nself


def band(x):
    return pd.cut(x, BANDS, labels=LAB, right=False)


def main():
    t0 = time.time()
    co, fps, meta_ps = ps_set()
    keys = co.k14.tolist()
    print(f'PS {len(keys)} 構造 {time.time() - t0:.0f}s', flush=True)
    # EV1 の C2
    F = pd.read_parquet(os.path.join(PR, 'p138/farband_ev1.parquet'))
    st = pd.read_parquet(RO.RV / 'structs.parquet', columns=['key', 'smiles_orig'])
    F = F.merge(st, on='key', how='left', validate='many_to_one')
    assert F.smiles_orig.notna().all() and len(F) == 1571
    E = F[F.layer.isin(['C2a', 'C2b'])].reset_index(drop=True)
    E['tc_ps'], E['nself_ps'] = nearest(E.smiles_orig.tolist(), E.key.tolist(), fps, keys)
    assert int(E.nself_ps.sum()) == 0, 'EV1 の C2 の構造が PS に居る (PS は train の構造を外したはず)'
    print(f'EV1 C2 {len(E)} 分子 {time.time() - t0:.0f}s', flush=True)
    # test の C2 の代理 ① (PROP-138)
    C = pd.read_parquet(os.path.join(PR, 'p138/tc_coco.parquet'), columns=['molecule_id', 'key', 'smiles', 'tc_up'])
    C['tc_ps'], C['nself_ps'] = nearest(C.smiles.tolist(), C.key.tolist(), fps, keys)
    print(f'coco 代理 {len(C)} 分子 (自分が PS に居る {int(C.nself_ps.sum())}) {time.time() - t0:.0f}s', flush=True)
    E.drop(columns=['smiles_orig']).to_parquet(os.path.join(OUT, 'tc_ps_ev1.parquet'), index=False)
    C.to_parquet(os.path.join(OUT, 'tc_ps_coco.parquet'), index=False)

    # RR (NPX+守り、交差の X_on) と帯の MRR
    R = pd.read_parquet(os.path.join(PR, 'p137/fit/s1/ev1_s1.parquet'), columns=['molecule_id', 'layer', 'X_on'])
    R['molecule_id'] = R.molecule_id.astype(str)
    E['molecule_id'] = E.molecule_id.astype(str)
    E = E.merge(R[['molecule_id', 'X_on']], on='molecule_id', how='left', validate='one_to_one')
    assert E.X_on.notna().all()
    E['b_up'] = band(E.tc_up); E['tc_new'] = np.maximum(E.tc_up, E.tc_ps); E['b_new'] = band(E.tc_new)
    out = dict(prop='PROP-140', stage='起案の段 G0-0 (学習なし)', fp='ECFP4 r2 2048 (casmi.roles._fps)', ps=meta_ps,
               ps_def='COCONUT 2026-10 ∖ roles_v2 の全構造 (key14)、電荷 0・質量 150〜1,200', rr='p137/fit/s1/ev1_s1.parquet X_on (NPX+守り、交差)',
               ev1={}, coco={})
    for lay, g in E.groupby('layer'):
        mrr_b = g.groupby('b_up', observed=False).X_on.mean()
        far = g[g.tc_up < 0.70]
        d = dict(n=int(len(g)), n_far=int(len(far)),
                 tc_ps_median_by_band={str(k): round(float(v), 3) for k, v in g.groupby('b_up', observed=False).tc_ps.median().items()},
                 tc_up_median_by_band={str(k): round(float(v), 3) for k, v in g.groupby('b_up', observed=False).tc_up.median().items()},
                 mrr_by_band={str(k): round(float(v), 3) for k, v in mrr_b.items()},
                 far_ps_ge070=round(float((far.tc_ps >= 0.70).mean()), 3), far_ps_ge085=round(float((far.tc_ps >= 0.85).mean()), 3),
                 far_ps_gt_up=round(float((far.tc_ps > far.tc_up).mean()), 3),
                 far_leave=round(float((far.tc_new >= 0.70).mean()), 3),
                 far_gain_median=round(float((far.tc_new - far.tc_up).median()), 3))
        # 伸びしろの上限の目安: 帯が上がった分子が新しい帯の MRR に届くとしたとき (下がる分子は無い: tc_new ≥ tc_up)
        lift = g.b_new.map(mrr_b).astype(float) - g.b_up.map(mrr_b).astype(float)
        d['cap_cell'] = round(float(lift.clip(lower=0).mean()), 4)
        d['cap_cell_far_only'] = round(float(lift.where(g.tc_up < 0.70, 0).clip(lower=0).mean()), 4)
        d['cap_D_EV1'] = round(W[lay] * d['cap_cell'], 4)
        out['ev1'][lay] = d
    out['ev1']['cap_D_EV1_sum'] = round(sum(out['ev1'][l]['cap_D_EV1'] for l in ('C2a', 'C2b')), 4)
    C['b_up'] = band(C.tc_up)
    out['coco'] = dict(n=int(len(C)), tc_up_median=round(float(C.tc_up.median()), 3), tc_ps_median=round(float(C.tc_ps.median()), 3),
                       far_frac=round(float((C.tc_up < 0.70).mean()), 3),
                       far_ps_ge070=round(float((C[C.tc_up < 0.70].tc_ps >= 0.70).mean()), 3),
                       far_ps_ge085=round(float((C[C.tc_up < 0.70].tc_ps >= 0.85).mean()), 3),
                       band_frac={str(k): round(float(v), 3) for k, v in C.b_up.value_counts(normalize=True).sort_index().items()},
                       note='代理の分子は自分が PS に居る (test の C2a と同じ)。tc_ps は自分を除いた近さ = 外挿の側だけ')
    out['sec'] = round(time.time() - t0)
    json.dump(out, open(os.path.join(EV, 'g00.json'), 'w'), ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
