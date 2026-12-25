"""PROP-050 §3: 事前登録の規則で読む (p050_eval.py の出力から)。

--stage floor  R0 (F100 の paired 76 の z_non が p048 と一致) と 床_F = |p(F100 s7 対) − p(F100 s17 対)|、
               分子ごとの s7−s17 の差を帰無にした gate_power の通過確率 (δ = 0.03/0.06/0.09/0.12、T = max(0.066, 2×床_F)) と偽通過率
--stage judge  床_FT・T・T0 → R+ / R− / R= (FTa だけ)、統合の追加条件、FTb の扱い、記録 (層・型・兄弟・変種・MH)
p_X = J-np paired 76 の X_non_ll_rank ≤ 25 の率。CI = 分子の paired 復元抽出 2,000 回 (seed 50) の 2.5-97.5%
出力: experiments/evidence/p050-{floor,judge}/{read.json, table.csv, per_molecule.parquet}
usage: scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p050_read.py --stage floor
"""
import argparse, json, os, sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, 'src'))
from gate_power import power  # noqa: E402

D = os.path.join(ROOT, 'data/processed/p050')
P048 = os.path.join(ROOT, 'experiments/evidence/p048/per_molecule.parquet')
B, SEED, TOP = 2000, 50, 25
POSN = ['[M-H2O+H]+', '[M-2H2O+H]+', '[M+NH4]+', '[M+Na]+', '[M+K]+']


def load(stage):
    m = pd.read_parquet(os.path.join(D, f'{stage}_tasks_meta.parquet'))
    r = pd.read_parquet(os.path.join(D, f'{stage}_ranks.parquet'))
    df = m.merge(r, on='k')
    assert len(df) == len(m) == len(r)
    return df


def hit(df, col):
    return (df[col] <= TOP).astype(float).to_numpy()


def boot_diff(a, b, seed=SEED):
    d = a - b
    rng = np.random.default_rng(seed)
    bs = d[rng.integers(0, len(d), (B, len(d)))].mean(1)
    return float(d.mean()), float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))


def paired76(df):
    p = df[(df.panel == 'J-np') & df['f100_non_ll_rank'].notna()].copy()
    assert len(p) == 76, len(p)
    return p


def r0(p):
    """p048 の順位 (同点の扱いが揺れる旧定義) が、本 PROP の [楽観の順位, 楽観 + 同一 FP の行数] に入る分子の割合 (PROP-051 と同じ R0)。"""
    ref = pd.read_parquet(P048)
    ref = ref[ref.panel == 'J-np'].set_index('molecule_id')['f100_non_ll_rank'].reindex(p.molecule_id).to_numpy()
    lo = p['f100_non_ll_rank_opt'].to_numpy()
    return float(((ref >= lo) & (ref <= lo + p['n_same_fp'].to_numpy())).mean())


def stage_floor():
    ev = os.path.join(ROOT, 'experiments/evidence/p050-floor')
    df = load('floor')
    p = paired76(df)
    ident = r0(p)
    a, b = hit(p, 'f100_s7_non_ll_rank'), hit(p, 'f100_s17_non_ll_rank')
    floor_f = abs(a.mean() - b.mean())
    T_lb = max(5 / 76, 2 * floor_f)
    d = a - b
    pw = {}
    if np.abs(d).sum() > 0:
        for delta in (0.0, 0.03, 0.06, 0.09, 0.12):
            pw[str(delta)] = power(d, delta, min_diff=T_lb, n_sim=4000, seed=SEED)
    out = dict(R0_identity_frac=ident, p_f100=float(hit(p, 'f100_non_ll_rank').mean()), p_f100_s7=float(a.mean()), p_f100_s17=float(b.mean()),
               floor_F=float(floor_f), n_disagree=int(np.abs(d).sum()), T_lower_bound=float(T_lb),
               note='T = max(0.066, 2×床_F, 2×床_FT)。床_FT は FT0 と FT0′ の結果で決まる (judge 段)。ここでの T は下限',
               gate_power=pw)
    json.dump(out, open(os.path.join(ev, 'read.json'), 'w'), indent=1, default=str)
    p[['molecule_id', 'adducts', 'adducts_non', 'f100_non_ll_rank', 'f100_s7_non_ll_rank', 'f100_s17_non_ll_rank']].to_parquet(
        os.path.join(ev, 'per_molecule.parquet'), index=False)
    print(json.dumps(out, indent=1, default=str))
    assert ident >= 0.95, f'R0: F100 の paired 76 で p048 の順位が同点の区間に入る割合 < 0.95 ({ident})'


def sib_tc(smiles):
    """S1・S2 (学習に足した Zenodo の構造) との ECFP4 2048 Tc 最大。"""
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    z = pd.read_parquet(os.path.join(D, 'zen_spectra.parquet'), columns=['set', 'key'])
    keys = set(z[z.set.isin(['S1', 'S2pos', 'S2mh'])].key)
    g = pd.read_parquet(os.path.join(ROOT, 'data/processed/splits/split_v2/groups.parquet'), columns=['normalized_smiles', 'metric_key'])
    smi = g[g.metric_key.isin(keys)].drop_duplicates('metric_key').normalized_smiles.tolist()
    smi += pd.read_parquet(os.path.join(D, 'e180_learned.parquet')).smiles.tolist()
    ref = [gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in smi]
    return np.array([max(DataStructs.BulkTanimotoSimilarity(gen.GetFingerprint(Chem.MolFromSmiles(s)), ref)) for s in smiles])


def stage_judge():
    ev = os.path.join(ROOT, 'experiments/evidence/p050-judge')
    df = load('judge')
    fl = json.load(open(os.path.join(ROOT, 'experiments/evidence/p050-floor/read.json')))
    p = paired76(df)
    ident = r0(p)
    H = {m: hit(p, f'{m}_non_ll_rank') for m in ('f100', 'f100_s7', 'f100_s17', 'ft0', 'ft0p', 'ftb', 'fta')}
    P = {m: float(v.mean()) for m, v in H.items()}
    floor_ft = abs(P['ft0'] - P['ft0p'])
    T = max(5 / 76, 2 * fl['floor_F'], 2 * floor_ft)
    T0 = max(3 / 76, 2 * floor_ft)
    d1, lo1, hi1 = boot_diff(H['fta'], H['f100'])
    d0 = P['fta'] - P['ft0']
    if d1 >= T and lo1 > 0 and d0 >= T0:
        verdict = 'R+'
    elif d1 <= 0 or hi1 < T:
        verdict = 'R-'
    else:
        verdict = 'R='
    # 層 (paired 76 の posnon の型、z_non に使った行の adduct)
    na = p.adducts_non.str.split(';').map(set)
    layers = {'Na_only': na.map(lambda s: s == {'[M+Na]+'}), 'NH4_any': na.map(lambda s: '[M+NH4]+' in s),
              'H2O_any': na.map(lambda s: bool(s & {'[M-H2O+H]+', '[M-2H2O+H]+'}))}
    lay = {}
    for k, msk in layers.items():
        msk = msk.to_numpy()
        lay[k] = dict(n=int(msk.sum()), **{f'p_{m}': float(H[m][msk].mean()) for m in ('f100', 'ft0', 'ftb', 'fta')},
                      d1=float(H['fta'][msk].mean() - H['f100'][msk].mean()),
                      med_rank_f100=float(p.loc[msk, 'f100_non_ll_rank'].median()), med_rank_fta=float(p.loc[msk, 'fta_non_ll_rank'].median()))
    # 副
    jnp = df[df.panel == 'J-np']
    pn = jnp[jnp.group.isin(['NH4', 'Na', 'H2O', 'K'])]
    sub = {}
    sub['posnon22'] = dict(n=len(pn), **dict(zip(('d', 'lo', 'hi'), boot_diff(hit(pn, 'fta_all_ll_rank'), hit(pn, 'f100_all_ll_rank')))),
                           p_f100=float(hit(pn, 'f100_all_ll_rank').mean()), p_fta=float(hit(pn, 'fta_all_ll_rank').mean()))
    e = df[(df.panel == 'E180') & df.group.isin(['H2O', 'NH4', 'Na', 'K'])]
    sub['e180_400_nonMH'] = dict(n=len(e), **dict(zip(('d', 'lo', 'hi'), boot_diff(hit(e, 'fta_all_ll_rank'), hit(e, 'f100_all_ll_rank')))),
                                 p_f100=float(hit(e, 'f100_all_ll_rank').mean()), p_fta=float(hit(e, 'fta_all_ll_rank').mean()))
    for pan in ('J-alt', 'J-c1'):
        x = df[df.panel == pan]
        sub[f'{pan}_nonMH_only'] = dict(n=len(x), **dict(zip(('d', 'lo', 'hi'), boot_diff(hit(x, 'fta_all_ll_rank'), hit(x, 'f100_all_ll_rank')))),
                                        p_f100=float(hit(x, 'f100_all_ll_rank').mean()), p_fta=float(hit(x, 'fta_all_ll_rank').mean()))
    cond = dict(a_NH4_layer_point_ge0=lay['NH4_any']['d1'] >= 0, b_posnon22_point_ge0=sub['posnon22']['d'] >= 0,
                c_e180_ci_hi_ge0=sub['e180_400_nonMH']['hi'] >= 0, c_jalt_ci_hi_ge0=sub['J-alt_nonMH_only']['hi'] >= 0,
                c_jc1_ci_hi_ge0=sub['J-c1_nonMH_only']['hi'] >= 0)
    integrate = verdict == 'R+' and all(cond.values())
    # FTb (FTa が R+ と追加条件を満たしたときだけ)
    d1b, lob, _ = boot_diff(H['ftb'], H['f100'])
    d0b = P['ftb'] - P['ft0']
    use_ftb = bool(integrate and d1b >= T and lob > 0 and d0b >= T0 and d1b >= d1 - 2 / 76)
    # 記録: z の変種・負イオンだけ・MH・JH2O・J-e180・兄弟の層・型別
    rec = {}
    for v in ('all', 'pos', 'neg'):
        c = f'f100_{v}_ll_rank'
        if c in pn:
            x = pn[pn[c].notna()]
            rec[f'posnon22_{v}'] = dict(n=len(x), p_f100=float(hit(x, c).mean()), p_fta=float(hit(x, f'fta_{v}_ll_rank').mean()))
    x = pn[pn.group == 'NH4']   # PROP-051: J-np の NH4 は E180 の NH4 と別物 → J-np の NH4 分子だけの差も記録
    rec['posnon22_NH4'] = dict(n=len(x), **dict(zip(('d', 'lo', 'hi'), boot_diff(hit(x, 'fta_all_ll_rank'), hit(x, 'f100_all_ll_rank')))),
                               **{f'p_{m}': float(hit(x, f'{m}_all_ll_rank').mean()) for m in ('f100', 'ft0', 'ftb', 'fta')})
    ng = jnp[jnp.group == 'neg']
    rec['neg_only18'] = dict(n=len(ng), **dict(zip(('d', 'lo', 'hi'), boot_diff(hit(ng, 'fta_all_ll_rank'), hit(ng, 'f100_all_ll_rank')))))
    mh = jnp[jnp.group == 'MH']
    rec['jnp_MH_all'] = dict(n=len(mh), **dict(zip(('d', 'lo', 'hi'), boot_diff(hit(mh, 'fta_all_ll_rank'), hit(mh, 'f100_all_ll_rank')))))
    rec['paired76_z_mh'] = dict(zip(('d', 'lo', 'hi'), boot_diff(hit(p, 'fta_mh_ll_rank'), hit(p, 'f100_mh_ll_rank'))))
    for pan in ('JH2O', 'J-e180'):
        x = df[df.panel == pan]
        if pan == 'J-e180':
            x = x[x.group != 'MH']
        rec[pan] = dict(n=len(x), **{f'p_{m}': float(hit(x, f'{m}_all_ll_rank').mean()) for m in ('f100', 'ft0', 'ftb', 'fta')},
                        **dict(zip(('d', 'lo', 'hi'), boot_diff(hit(x, 'fta_all_ll_rank'), hit(x, 'f100_all_ll_rank')))))
    for g, x in e.groupby('group'):
        rec[f'e180_{g}'] = dict(n=len(x), **{f'p_{m}': float(hit(x, f'{m}_all_ll_rank').mean()) for m in ('f100', 'ft0', 'ftb', 'fta')})
    rec['window_mrr_paired76'] = {m: float((1 / p[f'{m}_non_ll_rank']).mean()) for m in ('f100', 'ft0', 'ftb', 'fta')}
    rec['bit_auc_paired76'] = {m: float(p[f'{m}_non_bit_auc'].mean()) for m in ('f100', 'ft0', 'ftb', 'fta')}
    sibset = pd.concat([p.assign(set_='paired76', h1=H['fta'], h0=H['f100']),
                        pn.assign(set_='posnon22', h1=hit(pn, 'fta_all_ll_rank'), h0=hit(pn, 'f100_all_ll_rank')),
                        df[df.panel == 'JH2O'].pipe(lambda x: x.assign(set_='JH2O', h1=hit(x, 'fta_all_ll_rank'), h0=hit(x, 'f100_all_ll_rank')))])
    sibset['tc_new'] = sib_tc(sibset.tsmi.tolist())
    for s_, x in sibset.groupby('set_'):
        y = x[x.tc_new < 0.7]
        rec[f'nosib_{s_}'] = dict(n_all=len(x), n=len(y), d_all=float((x.h1 - x.h0).mean()), d=float((y.h1 - y.h0).mean()) if len(y) else None)
    out = dict(R0_identity_frac=ident, p=P, floor_F=fl['floor_F'], floor_FT=floor_ft, T=T, T0=T0, d1=d1, d1_ci=[lo1, hi1], d0=d0,
               verdict=verdict, layers=lay, sub=sub, conditions=cond, integrate=integrate,
               ftb=dict(d1=d1b, lo=lob, d0=d0b, use_ftb=use_ftb), records=rec)
    json.dump(out, open(os.path.join(ev, 'read.json'), 'w'), indent=1, default=str)
    sibset.drop(columns=['h1', 'h0']).to_parquet(os.path.join(ev, 'per_molecule_sib.parquet'), index=False)
    df.to_parquet(os.path.join(ev, 'per_molecule.parquet'), index=False)
    rows = [dict(item='p_' + k, value=v) for k, v in P.items()] + [dict(item=k, value=out[k]) for k in ('floor_F', 'floor_FT', 'T', 'T0', 'd1', 'd0', 'verdict', 'integrate')]
    pd.DataFrame(rows).to_csv(os.path.join(ev, 'table.csv'), index=False)
    print(json.dumps(out, indent=1, default=str))
    assert ident >= 0.95, f'R0: F100 の paired 76 で p048 の順位が同点の区間に入る割合 < 0.95 ({ident})'


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['floor', 'judge'])
    a = ap.parse_args()
    stage_floor() if a.stage == 'floor' else stage_judge()
