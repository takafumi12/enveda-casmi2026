"""PROP-140 段 0 G0-2 (窓の順位) と p140-rule の s (.venv、CPU)。

窓 = A の集合 (δ@up1 の C の表 p134/feat/ev1.parquet の行 = A_a_inB、分子あたり ~79、固定)。候補の FP = Ahmed の 10,226 bit
(p096_prep._fp と同じ raw_fingerprint → fp_bits、.venv の rdkit 2026.3.3)。fz = FP · z (z = qz_single.py の single の z)。
正解の順位 = 1 + (正解でない候補で fz ≥ 正解の fz の数) (正解に悲観、同点は上に数える)。正解の行が複数なら fz の最大の行。
RR = 1/順位 (≤ 25)、外は 0。正解の行が窓に無い分子は RR 0 (両腕で同じ、has_truth で数える)。
窓は 2 通り: raw (全候補) / out (**PS に居る候補を除いた窓** = 正解と decoy で PS の所属がそろう、B2)。PS の所属 = mkey の key14 ∈ ps_keys。
記述: 正解より上の decoy の数 (PS の内 / 外)。
--mode rule : base の 2 本 (base_s7・base_s17) だけで s = √(SE_塊² + τ²) を出し、§3.1 の止まる確率の表を置き直す (腕の値は読まない)
              SE_塊 = C2a の遠い帯 (302 分子) の e_i = (RR_s7 − RR_s17)/√2 の平均の塊の bootstrap の SD (farband と同じ塊・B・seed)
              τ = |G(s7) − G(s17)|/√2 (G = 同じ窓・同じ分子の RR の平均)
--mode arms --arms ps_s7,ps_s17 --base base_s7,base_s17 : G0-2 の値 (g = 分子ごとの (d_s7 + d_s17)/2 の平均、線は p140-rule)
出力: data/processed/p140/g02/ev1_rr_<name>.parquet (分子ごと)・experiments/evidence/<ev>/g02_*.json
usage: CASMI_MAX_WORKERS=12 scripts/run_limited.sh --cores 12 .venv/bin/python scripts/p140/g02_win.py --mode rule
"""
import argparse, json, os, sys
from math import erf, sqrt
from multiprocessing import get_context

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'scripts')); sys.path.insert(0, os.path.join(ROOT, 'src'))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from casmi import farband as FB  # noqa: E402

PR = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed')
OUT = os.path.join(PR, 'p140', 'g02'); QZ = os.path.join(PR, 'p140', 'qz')
NB = 10226
M_STAR = 0.020


def _fp(chunk):
    import p096_prep as P
    if P._chem is None:
        P._init()
    return P._fp(chunk)


def window():
    T = pd.read_parquet(os.path.join(PR, 'p134/feat/ev1.parquet'), columns=['molecule_id', 'key', 'mkey', 'smiles', 'y', 'gl_rank'])
    T['molecule_id'] = T.molecule_id.astype(str)
    fpp = os.path.join(OUT, 'ev1_fp.npz')
    if os.path.exists(fpp):
        d = np.load(fpp, allow_pickle=False)
        assert len(d['fp']) == len(T)
        fp, ok = d['fp'], d['ok']
    else:
        smi = T.smiles.tolist(); CH = 2000
        with get_context('spawn').Pool(int(os.environ.get('CASMI_MAX_WORKERS', 8))) as pool:
            res = pool.map(_fp, [smi[i:i + CH] for i in range(0, len(smi), CH)])
        fp = np.concatenate([r[0] for r in res]); ok = np.concatenate([r[1] for r in res])
        os.makedirs(OUT, exist_ok=True); np.savez(fpp, fp=fp, ok=ok)
    assert ok.mean() > 0.995, ok.mean()
    ps = set(pd.read_parquet(os.path.join(PR, 'p140/pseudo/ps_keys.parquet')).key)
    T['in_ps'] = T.mkey.astype(str).str[:14].isin(ps).values
    T['fp_ok'] = ok
    assert not T.loc[T.y == 1, 'in_ps'].any(), 'EV1 の正解が PS に居る (PS は train の構造を外したはず)'
    return T, fp


def rr_table(T, fp, name):
    zf = np.load(os.path.join(QZ, f'ev1_{name}.npz'))
    zi = dict(zip(zf['molecule_id'].astype(str), range(len(zf['molecule_id']))))
    Z = zf['z']
    rows = []
    for mid, idx in T.groupby('molecule_id', sort=False).indices.items():
        sub = T.iloc[idx]
        F = np.unpackbits(fp[idx], axis=1)[:, :NB].astype(np.float32)
        fz = F @ Z[zi[mid]]
        fz[~sub.fp_ok.values] = -np.inf
        y = sub.y.values == 1; inps = sub.in_ps.values
        r = dict(molecule_id=mid, has_truth=bool(y.any()))
        if y.any():
            tv = fz[y].max(); oth = ~y
            ab = oth & (fz >= tv)
            for w, m in (('raw', oth), ('out', oth & ~inps)):
                rk = 1 + int((ab & m).sum())
                r[f'rr_{w}'] = 1.0 / rk if rk <= 25 else 0.0
            r['nab_in'] = int((ab & inps).sum()); r['nab_out'] = int((ab & ~inps).sum())
            r['gl_rank'] = float(sub.gl_rank.values[y].min()) if np.isfinite(sub.gl_rank.values[y]).any() else np.nan
        else:
            r.update(rr_raw=0.0, rr_out=0.0, nab_in=0, nab_out=0, gl_rank=np.nan)
        r['n_win'] = int(len(idx)); r['n_ps'] = int(inps.sum())
        rows.append(r)
    R = pd.DataFrame(rows)
    os.makedirs(OUT, exist_ok=True); R.to_parquet(os.path.join(OUT, f'ev1_rr_{name}.parquet'), index=False)
    return R


def panel(names, T, fp):
    tc = FB.load_tc()
    X = tc[['layer', 'cl', 'tc_up']].copy()
    for nm in names:
        R = rr_table(T, fp, nm).set_index('molecule_id')
        for c in ('rr_raw', 'rr_out', 'nab_in', 'nab_out'):
            X[f'{c}__{nm}'] = R[c].reindex(X.index).fillna(0.0)
        X['has_truth'] = R.has_truth.reindex(X.index).fillna(False)
        X['gl_rank'] = R.gl_rank.reindex(X.index)
    X['far'] = X.tc_up < FB.CUT
    return X


def boot_se(d, cl):
    out, _ = FB._cell(np.asarray(d, float), np.ones(len(d), bool), np.asarray(cl), FB.NB, FB.BSEED)
    return out['all']


def Phi(x):
    return 0.5 * (1 + erf(x / sqrt(2)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['rule', 'arms'], required=True)
    ap.add_argument('--base', default='base_s7,base_s17'); ap.add_argument('--arms', default='ps_s7,ps_s17')
    ap.add_argument('--ev', default=os.path.join(ROOT, 'experiments/evidence/p140-rule'))
    ap.add_argument('--qz', default='', help='PROP-140 段 1: z の dir (data/processed から、既定 p140/qz)')
    ap.add_argument('--tag', default='', help='PROP-140 段 1: 分子ごとの表の名の接尾 (G0-2 の表を上書きしない)')
    a = ap.parse_args()
    global QZ
    if a.qz:
        QZ = os.path.join(PR, a.qz)
        assert a.tag and os.path.realpath(a.ev) != os.path.realpath(os.path.join(ROOT, 'experiments/evidence/p140-g02')), '--qz のときは --tag と別の --ev'
    T, fp = window()
    b7, b17 = a.base.split(',')
    rep = dict(window='p134/feat/ev1.parquet (A の集合)', n_rows=int(len(T)), n_mol=int(T.molecule_id.nunique()),
               frac_cand_in_ps=round(float(T.in_ps.mean()), 4), fp_ok=round(float(T.fp_ok.mean()), 5))
    if a.mode == 'rule':
        X = panel([b7, b17], T, fp)
        C = X[(X.layer == 'C2a') & X.far]
        rep['n_c2a_far'] = int(len(C)); rep['n_c2a_far_has_truth'] = int(C.has_truth.sum())
        rep['frac_cand_in_ps_c2a_far'] = round(float(T[T.molecule_id.isin(C.index)].in_ps.mean()), 4)
        for w in ('out', 'raw'):
            g7, g17 = C[f'rr_{w}__{b7}'].mean(), C[f'rr_{w}__{b17}'].mean()
            e = (C[f'rr_{w}__{b7}'] - C[f'rr_{w}__{b17}']).values / sqrt(2)
            se = boot_se(e, C.cl.values)['se']; tau = abs(g7 - g17) / sqrt(2); s = sqrt(se ** 2 + tau ** 2)
            tab = {f'{g:+.2f}': round(Phi((M_STAR - 1.96 * s - g) / s), 4) for g in (0.0, 0.01, 0.02, 0.03, 0.05)}
            rep[f'win_{w}'] = dict(G_base_s7=round(float(g7), 4), G_base_s17=round(float(g17), 4), se_block=round(float(se), 5),
                                   tau=round(float(tau), 5), s=round(float(s), 5), stop_prob_by_true_g=tab,
                                   line='g + 1.96·s < m* = +0.020 で止める' if w == 'out' else '記述 (線にしない)')
        # 記述: 正解より上の decoy (base の 2 本の平均、層ごと)
        lay = {}
        for L, g in X.groupby('layer'):
            lay[L] = dict(n=int(len(g)), nab_in=round(float((g[f'nab_in__{b7}'] + g[f'nab_in__{b17}']).mean() / 2), 2),
                          nab_out=round(float((g[f'nab_out__{b7}'] + g[f'nab_out__{b17}']).mean() / 2), 2),
                          frac_mol_ps_decoy_above=round(float(((g[f'nab_in__{b7}'] > 0)).mean()), 3),
                          rr_out=round(float(g[f'rr_out__{b7}'].mean()), 4), rr_raw=round(float(g[f'rr_raw__{b7}'].mean()), 4))
        rep['base_by_layer_s7'] = lay
        os.makedirs(a.ev, exist_ok=True)
        json.dump(rep, open(os.path.join(a.ev, 'g02_s.json'), 'w'), ensure_ascii=False, indent=1)
        print(json.dumps(rep, ensure_ascii=False, indent=1))
        return
    # ---- arms: G0-2 の値 (線は p140-rule の rule.json の s・m* を読むだけ、ここで置き直さない)
    rule = json.load(open(os.path.join(ROOT, 'experiments/evidence/p140-rule/rule.json')))['g02']
    s_rule, m_star = float(rule['s']), float(rule['m_star'])
    assert m_star == M_STAR
    p7, p17 = a.arms.split(',')
    X = panel([b7, b17, p7, p17], T, fp)
    tps = pd.read_parquet(os.path.join(PR, 'p140/g00/tc_ps_ev1.parquet'), columns=['molecule_id', 'tc_ps'])
    tps['molecule_id'] = tps.molecule_id.astype(str)
    X['tc_ps'] = tps.set_index('molecule_id').tc_ps.reindex(X.index)
    X['ps70'] = X.tc_ps >= 0.70
    for w in ('out', 'raw'):
        X[f'd_{w}'] = ((X[f'rr_{w}__{p7}'] - X[f'rr_{w}__{b7}']) + (X[f'rr_{w}__{p17}'] - X[f'rr_{w}__{b17}'])) / 2
    for c in ('nab_in', 'nab_out'):
        X[f'dn_{c}'] = ((X[f'{c}__{p7}'] - X[f'{c}__{b7}']) + (X[f'{c}__{p17}'] - X[f'{c}__{b17}'])) / 2

    def cell(g, w='out'):
        se = boot_se(g[f'd_{w}'].values, g.cl.values)['se'] if len(g) > 1 else float('nan')
        return dict(n=int(len(g)), d=round(float(g[f'd_{w}'].mean()), 5), se_block=round(float(se), 5),
                    rr_base=round(float((g[f'rr_{w}__{b7}'] + g[f'rr_{w}__{b17}']).mean() / 2), 4),
                    rr_ps=round(float((g[f'rr_{w}__{p7}'] + g[f'rr_{w}__{p17}']).mean() / 2), 4),
                    d_s7=round(float((g[f'rr_{w}__{p7}'] - g[f'rr_{w}__{b7}']).mean()), 5),
                    d_s17=round(float((g[f'rr_{w}__{p17}'] - g[f'rr_{w}__{b17}']).mean()), 5),
                    dn_ps_decoy_above=round(float(g.dn_nab_in.mean()), 3), dn_nonps_decoy_above=round(float(g.dn_nab_out.mean()), 3))

    C = X[(X.layer == 'C2a') & X.far]
    assert len(C) == 302, len(C)
    g = float(C.d_out.mean()); up = g + 1.96 * s_rule
    rep['g02'] = dict(g=round(g, 5), s_rule=s_rule, upper=round(up, 5), m_star=m_star, stop=bool(up < m_star),
                      verdict='止める (線の下)' if up < m_star else '通る', main_cell=cell(C, 'out'), raw_cell=cell(C, 'raw'))
    D = {}
    for L in ('C1', 'C2a', 'C2b'):
        for band, m in (('far', True), ('near', False), ('all', None)):
            sub = X[(X.layer == L) & ((X.far == m) if m is not None else True)]
            if len(sub):
                D[f'{L}_{band}'] = dict(out=cell(sub, 'out'), raw=cell(sub, 'raw'))
    rep['by_cell'] = D
    rep['c2a_far_by_ps70'] = {str(k): dict(out=cell(v, 'out'), raw=cell(v, 'raw')) for k, v in C.groupby(C.ps70.fillna(False))}
    C2 = C.assign(glb=np.where(C.gl_rank <= 3, 'gl_le3', np.where(C.gl_rank > 3, 'gl_gt3', 'gl_na')))
    rep['c2a_far_by_gl_rank'] = {k: cell(v, 'out') for k, v in C2.groupby('glb')}
    os.makedirs(a.ev, exist_ok=True)
    X.reset_index().to_parquet(os.path.join(OUT, f'g02_arms_per_mol{"_" + a.tag if a.tag else ""}.parquet'), index=False)
    json.dump(rep, open(os.path.join(a.ev, 'g02.json'), 'w'), ensure_ascii=False, indent=1)
    print(json.dumps(rep, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
