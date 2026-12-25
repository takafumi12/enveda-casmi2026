"""PROP-140 段 0a・0b のジョブ表 (.venv、CPU 数分): GLACIER に渡す (構造 × [M+H]+ × CE) の表を作る。

0a 擬似 (PS): COCONUT 2026-10 ∖ roles_v2 の全構造 (key14)、電荷 0・質量 150〜1,200 (p140-g00 と同じ定義、g00_tc.ps_set を呼び
   key の sha を g00.json と照合) × [M+H]+ × CE 2 つ。CE = train の timsTOF・[M+H]+ の collision_energy_ev の**成分**の 33・67 百分位
   (40・60 eV。spectrum ごとの平均だと 33・67 が両方 40 で 1 つに潰れるので成分で取る、p140-rule に記す)。
   装置の token は timsTOF → "QTOF" (p003_fwd_jobs.instr_token と同じ判定)。
0b G0-1 (擬似の質): roles_v2 の upstream のうち MSG の外 (in_msg 偽)・np_score > 0・positive の [M+H]+ の実測を持つ構造から
   2,000 を seed 140 で引き、その実測 spectrum (構造ごとに最大 4 本、seed 固定) の CE (成分の平均 = Q の入力と同じ ce_value) で予測する。
出力: data/processed/p140/pseudo/jobs_ps_{0,1}.parquet (2 枚の GPU に分ける shard、smiles・adduct・ce・instr・job・key)・
      jobs_g01.parquet (+ row)・ps_keys.parquet (PS の key・smiles・pool の pidx)
usage: scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p140/ps_jobs.py
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, 'src'))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from casmi import roles as RO  # noqa: E402
from casmi.channels.pubfp import ce_value  # noqa: E402

PR = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed')
OUT = os.path.join(PR, 'p140', 'pseudo')
EV = os.path.join(ROOT, 'experiments/evidence/p140-rule')
N_G01, MAX_SPEC, SEED = 2000, 4, 140


def main():
    os.makedirs(OUT, exist_ok=True); os.makedirs(EV, exist_ok=True)
    rep = {}
    # ---- CE (train の timsTOF・[M+H]+ の成分)
    t = pd.read_parquet(os.path.join(PR, 'train_meta.parquet'),
                        columns=['row', 'normalized_smiles', 'inchikey14', 'ingest_lib', 'instrument_type', 'adduct',
                                 'ionization_mode', 'collision_energy_ev', 'collision_energy_orig_units', 'precursor_mz'])
    tims = t.instrument_type.astype(str).str.lower().str.contains('timstof') & (t.adduct == '[M+H]+')
    s = t[tims]
    assert (s.collision_energy_orig_units == 'eV').all(), s.collision_energy_orig_units.value_counts()
    comp = np.concatenate([np.atleast_1d(np.asarray(v, float)) for v in s.collision_energy_ev]); comp = comp[np.isfinite(comp)]
    ce_lo, ce_hi = (float(x) for x in np.percentile(comp, [33, 67]))
    mean_ce = np.array([ce_value(v) for v in s.collision_energy_ev])
    rep['ce'] = dict(n_spectra=int(len(s)), n_components=int(len(comp)), p33=ce_lo, p67=ce_hi,
                     p33_p67_of_spectrum_mean=[float(x) for x in np.percentile(mean_ce, [33, 67])],
                     units=s.collision_energy_orig_units.value_counts().to_dict(),
                     top_lists=s.collision_energy_ev.map(lambda v: str([float(x) for x in np.atleast_1d(v)])).value_counts().head(6).to_dict())
    assert ce_lo != ce_hi, rep['ce']
    # ---- PS (g00 と同じ定義)
    import g00_tc
    co, _fps, info = g00_tc.ps_set()
    g00 = json.load(open(os.path.join(ROOT, 'experiments/evidence/p140-g00/g00.json')))
    ref_sha = json.dumps(g00, ensure_ascii=False)
    assert info['key_sha16'] in ref_sha and info['n_ps'] == 422657, (info, 'PS が p140-g00 と違う')
    pool = pd.read_parquet(os.path.join(PR, 'candidate_db/pool_v1/pool.parquet'), columns=['pidx', 'key'])
    k2p = pool.drop_duplicates('key').set_index('key').pidx
    co['pidx'] = co.k14.map(k2p)
    assert co.pidx.notna().all(), int(co.pidx.isna().sum())
    co[['k14', 'smiles', 'pidx']].rename(columns={'k14': 'key'}).to_parquet(os.path.join(OUT, 'ps_keys.parquet'), index=False)
    J = pd.concat([co.assign(ce=c) for c in (ce_lo, ce_hi)], ignore_index=True)
    J = pd.DataFrame(dict(smiles=J.smiles.values, adduct='[M+H]+', ce=J.ce.values, instr='QTOF', key=J.k14.values))
    J['job'] = np.arange(len(J), dtype=np.int64)
    sh = (J.key.map(lambda k: int(k[0] < 'N'))).values   # 文字で 2 つに (同じ構造の 2 CE は同じ shard)
    for i in (0, 1):
        J[sh == i].reset_index(drop=True).to_parquet(os.path.join(OUT, f'jobs_ps_{i}.parquet'), index=False)
    rep['ps'] = dict(info, n_jobs=int(len(J)), shard_sizes=[int((sh == i).sum()) for i in (0, 1)])
    # ---- G0-1 の構造と実測
    S = pd.read_parquet(RO.RV / 'structs.parquet', columns=['key', 'role', 'in_msg', 'np_score', 'smiles_orig'])
    meta_k = pd.read_parquet(os.path.join(PR, 'splits/split_v2/groups.parquet'), columns=['normalized_smiles', 'metric_key'])
    t = t.merge(meta_k, on='normalized_smiles', how='left')
    pos = t[(t.adduct == '[M+H]+') & (t.ionization_mode == 'positive')]
    up = S[(S.role == 'upstream') & ~S.in_msg.astype(bool) & (S.np_score > 0)]
    up = up[up.key.isin(set(pos.metric_key.dropna()))]
    rng = np.random.default_rng(SEED)
    pick = up.iloc[np.sort(rng.choice(len(up), N_G01, replace=False))]
    P = pos[pos.metric_key.isin(set(pick.key))]
    P = P.sample(frac=1.0, random_state=SEED).groupby('metric_key', sort=False).head(MAX_SPEC).sort_values('row')
    smi = pick.set_index('key').smiles_orig
    G = pd.DataFrame(dict(smiles=P.metric_key.map(smi).values, adduct='[M+H]+', ce=[ce_value(v) for v in P.collision_energy_ev],
                          instr=['QTOF' if 'tof' in str(x).lower() and 'orbi' not in str(x).lower() else
                                 ('Orbitrap' if any(k in str(x).lower() for k in ('orbitrap', 'qft', 'ftms', 'hybrid ft', 'itft', 'exactive'))
                                  else 'QTOF') for x in P.instrument_type],
                          key=P.metric_key.values, row=P.row.values, ingest_lib=P.ingest_lib.values,
                          instrument_type=P.instrument_type.astype(str).values))
    G['job'] = np.arange(len(G), dtype=np.int64)
    assert G.smiles.notna().all()
    G.to_parquet(os.path.join(OUT, 'jobs_g01.parquet'), index=False)
    rep['g01'] = dict(n_candidates=int(len(up)), n_struct=int(G.key.nunique()), n_jobs=int(len(G)),
                      n_lib_per_struct=G.groupby('key').ingest_lib.nunique().value_counts().sort_index().to_dict(),
                      instr=G.instrument_type.value_counts().head(5).to_dict())
    json.dump(rep, open(os.path.join(EV, 'ps_jobs.json'), 'w'), ensure_ascii=False, indent=1, default=str)
    print(json.dumps(rep, ensure_ascii=False, indent=1, default=str))


if __name__ == '__main__':
    main()
