"""PROP-127 起案の帯の値 (起案の値 [計算 + 仮]、学び直しなし・数秒)。

β″_abs (p126 の 8 seed の順位、data/processed/p126/s0/rows.parquet) と守り θ = 1 の分子ごとの RR (seed 平均) から、
LB の対 = α_d NB (0.393) に対する中心・SE・τ・帯を PROP-125 §3.3 と同じ式で出す。
**提出物はまとめた C (8 seed の raw の平均) なので、この値は起案の値**。段 1 でまとめた C + 守りの再生に置き換えて登録し直す。

中心 = ρ × [ (C − α_d の全分子の D3_tt) + (守り − C の読む半分の D3_tt) ]   (PROP-126 §8.1、R4)
  D3_tt = 0.2·C1_np + 0.3·C2a + 0.3·C2b、C1_np = (J-c1np + J-c1x)/2 の腕 − v5_J−′ から α_d′ − v5 (jnp_c1、−0.0015) を引く
SE = 分子ごとの Δrr (守り込みの腕 − α_d、全分子) を test 型の層の重みで混ぜた SD と GL の揺れ 0.026 の二乗和 ÷ √124
τ  = √(0.010² + (0.25·D3_tt)² + (ρ·SE_ctr)²)

出力: experiments/evidence/p127-band0/band0.json (集計だけ。分子ごとの表は書かない)
  scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p127_band0.py
"""
from __future__ import annotations

import json
import os
import sys
import zlib

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p119_score as PS  # noqa: E402
import p124_s0 as S4  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PR = S4.PR
EV = os.path.join(ROOT, 'experiments/evidence/p127-band0')
W = {'C1': 0.2, 'C2a': 0.3, 'C2b': 0.3, 'C3': 0.2}
RHO, RHO_LO, RHO_HI = 0.35, 0.1, 0.6
GL_SD = 0.026            # PROP-121 の GLACIER の揺れの分子ごとの SD (σ_T4 の上側の代理、PROP-125 §3.3)
ALPHA_J = -0.0015        # α_d′ − v5 (jnp_c1、p121-a0/alpha_prime.json) — α_d の J は未測 (PROP-125 論点 2)
N_PUB = 124
TH = '1'


def cap_rr(pos):
    pos = np.asarray(pos, float)
    return np.where((pos >= 1) & (pos <= 25), 1.0 / np.maximum(pos, 1), 0.0)


def half(m):
    return zlib.crc32(str(m).encode()) % 2


def main():
    R = pd.read_parquet(os.path.join(PR, 'p126/s0/rows.parquet'))
    R = R[R.arm == 'b2_abs']
    assert R.seed.nunique() == 8, R.seed.unique()
    c = R.assign(rr=cap_rr(R.r_c.values)).groupby(['lane', 'molecule_id']).rr.mean()
    g = R.assign(rr=cap_rr(R[f'g_{TH}'].values)).groupby(['lane', 'molecule_id']).rr.mean().reindex(c.index)
    fire = R.groupby(['lane', 'molecule_id'])[f'gp_{TH}'].mean().reindex(c.index)
    assert not g.isna().any()
    out = compute(c, g, fire)
    out.pop('_D')
    os.makedirs(EV, exist_ok=True)
    json.dump(out, open(os.path.join(EV, 'band0.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    show(out)


def compute(c, g, fire, src=None):
    """c・g・fire: (lane, molecule_id) の Series (C の RR・守り込みの RR・発火)。J の分子は c の index に居る分子"""
    S1 = pd.read_parquet(os.path.join(PR, 'p119/s1_per_mol_final.parquet'))
    S1['molecule_id'] = S1.molecule_id.astype(str)
    B = S4.bases()
    out = dict(src=src or dict(rows='data/processed/p126/s0/rows.parquet (b2_abs, 8 seed)', s1='data/processed/p119/s1_per_mol_final.parquet',
                               j_base='v5_J−′ (p124/v5jp)', theta=1.0, note='seed ごとの RR の平均 = 起案の値。まとめた C ではない'))
    jm = {l: set(c.loc[l].index) for l in ('j_c1np', 'j_c1x')}
    # 層ごとの分子の Δ (C − α_d、守り − C、守り − α_d、C − v5)
    D = {}
    for cl in ('C1', 'C2a', 'C2b'):
        s = S1[PS.cell_mask(S1, cl)]
        key = list(zip(s.lane, s.molecule_id))
        cv, gv = c.reindex(key).values, g.reindex(key).values
        assert not np.isnan(cv).any() and not np.isnan(gv).any(), (cl, 'C の RR が無い分子')
        D[cl] = pd.DataFrame(dict(h=[half(m) for m in s.molecule_id], C=cv, G=gv, v5=s.base.values, ad=s.alpha_d.values,
                                  fire=fire.reindex(key).values))
    for l in ('j_c1np', 'j_c1x'):
        b = B[(l, 'v5jp')]
        b = b[b.index.isin(jm[l])]
        key = [(l, m) for m in b.index]
        cv, gv = c.reindex(key).values, g.reindex(key).values
        assert not np.isnan(cv).any()
        D[l] = pd.DataFrame(dict(h=[half(m) for m in b.index], C=cv, G=gv, v5=b.values, ad=b.values + ALPHA_J,
                                 fire=fire.reindex(key).values))

    def mean(k, a, r, hs=(0, 1)):
        x = D[k][D[k].h.isin(hs)]
        return float((x[a] - x[r]).mean())

    def d3tt(a, r, hs=(0, 1)):
        c1 = (mean('j_c1np', a, r, hs) + mean('j_c1x', a, r, hs)) / 2
        return dict(C1_np=c1, C2a=mean('C2a', a, r, hs), C2b=mean('C2b', a, r, hs), G_C1=mean('C1', a, r, hs),
                    D3_tt=0.2 * c1 + 0.3 * mean('C2a', a, r, hs) + 0.3 * mean('C2b', a, r, hs),
                    D3=0.2 * mean('C1', a, r, hs) + 0.3 * mean('C2a', a, r, hs) + 0.3 * mean('C2b', a, r, hs),
                    D3_x2a_tt=0.2 * c1 + 0.6 * mean('C2b', a, r, hs))
    Cv5, Cad = d3tt('C', 'v5'), d3tt('C', 'ad')
    Grd = d3tt('G', 'C', (1,))
    Gad_all = d3tt('G', 'ad')
    ctr_raw = Cad['D3_tt'] + Grd['D3_tt']
    ctr_raw_v5 = Cv5['D3_tt'] + Grd['D3_tt']
    out['parts'] = dict(C_minus_v5_all=Cv5, C_minus_alpha_all=Cad, guard_minus_C_read=Grd, guard_minus_alpha_all=Gad_all)
    # SE: 守り込みの腕 − α_d (全分子) を test 型の層の重みで混ぜる。C1 は np 型の J の 2 panel を合わせた分布
    lay = {'C1': np.concatenate([(D[l].G - D[l].ad).values for l in ('j_c1np', 'j_c1x')]),
           'C2a': (D['C2a'].G - D['C2a'].ad).values, 'C2b': (D['C2b'].G - D['C2b'].ad).values, 'C3': np.zeros(1)}
    mu = sum(W[k] * lay[k].mean() for k in W)
    var = sum(W[k] * (lay[k].var() + lay[k].mean() ** 2) for k in W) - mu ** 2
    se = float(np.sqrt(var + GL_SD ** 2) / np.sqrt(N_PUB))
    # 動く分子の割合 (記述)。C1 の J は α_d を v5 + 定数で置くので v5 相手で数える
    mv = dict(lay, C1=np.concatenate([(D[l].G - D[l].v5).values for l in ('j_c1np', 'j_c1x')]))
    moved = {k: float((np.abs(v) > 1e-9).mean()) for k, v in mv.items() if k != 'C3'}
    se_c2 = {k: float(lay[k].std(ddof=1) / np.sqrt(len(lay[k]))) for k in ('C2a', 'C2b')}
    se_ctr = float(np.sqrt((0.3 * se_c2['C2a']) ** 2 + (0.3 * se_c2['C2b']) ** 2))
    tau = float(np.sqrt(0.010 ** 2 + (0.25 * ctr_raw) ** 2 + (RHO * se_ctr) ** 2))
    half_w = float(np.sqrt((1.96 * se) ** 2 + tau ** 2))
    ctr = RHO * ctr_raw
    out['band_vs_alpha_d'] = dict(D3_tt_raw=ctr_raw, rho=RHO, center=ctr, center_rho_range=[RHO_LO * ctr_raw, RHO_HI * ctr_raw],
                                  se=se, sd_mix=float(np.sqrt(var)), moved_frac=moved, se_c2=se_c2, se_ctr=se_ctr, tau=tau,
                                  half_width=half_w, delta1=[ctr - half_w, ctr + half_w], lb=[0.393 + ctr - half_w, 0.393 + ctr + half_w])
    out['center_vs_v5_desc'] = dict(D3_tt_raw=ctr_raw_v5, center=RHO * ctr_raw_v5, lb_center=0.399 + RHO * ctr_raw_v5)
    # 感度 (記述): C2a を除く (C2 を C2b で置く)、C1 を MM2-A で読む
    out['sens'] = dict(x2a_tt=RHO * (Cad['D3_x2a_tt'] + Grd['D3_x2a_tt']), c1_mm2a=RHO * (Cad['D3'] + Grd['D3']),
                       c2a_share_of_raw=float(0.3 * (Cad['C2a'] + Grd['C2a']) / ctr_raw) if ctr_raw else None,
                       guard_only_center=RHO * Grd['D3_tt'], guard_only_mol_pub=RHO * Grd['D3_tt'] * N_PUB)
    # 発火 (記述)
    out['fire'] = {k: float(v.fire.mean()) for k, v in D.items()}
    # 見つけられる大きさ: 真のずれ δ のとき帯の外に出る確率 (正規、LB の揺れ SE だけ)
    from math import erf, sqrt
    Phi = lambda z: 0.5 * (1 + erf(z / sqrt(2)))
    out['power'] = {f'{d:+.3f}': float(Phi((-half_w - d) / se) + 1 - Phi((half_w - d) / se)) for d in (0.0, -0.016, -0.024, -0.040, -0.064)}
    out['_D'] = D
    return out


def show(out):
    out.pop('_D', None)
    Cad, Grd = out['parts']['C_minus_alpha_all'], out['parts']['guard_minus_C_read']
    ctr_raw, ctr, moved = out['band_vs_alpha_d']['D3_tt_raw'], out['band_vs_alpha_d']['center'], out['band_vs_alpha_d']['moved_frac']
    se, tau, half_w = out['band_vs_alpha_d']['se'], out['band_vs_alpha_d']['tau'], out['band_vs_alpha_d']['half_width']
    ctr_raw_v5 = out['center_vs_v5_desc']['D3_tt_raw']
    b = out['band_vs_alpha_d']
    print('C − α_d 全分子 D3_tt %.4f / 守り − C 読む半分 %.4f → raw %.4f × ρ → 中心 %+.4f' % (Cad['D3_tt'], Grd['D3_tt'], ctr_raw, ctr))
    print('SE %.4f τ %.4f 帯 ±%.4f → Δ1 %+.3f〜%+.3f (LB %.3f〜%.3f)' % (se, tau, half_w, *b['delta1'], *b['lb']))
    print('対 v5 (記述) raw %.4f 中心 %+.4f (LB %.3f)' % (ctr_raw_v5, RHO * ctr_raw_v5, 0.399 + RHO * ctr_raw_v5))
    print('感度', json.dumps(out['sens'], default=float))
    print('動く分子', json.dumps(moved), '発火', json.dumps(out['fire']))
    print('検出力', json.dumps(out['power']))


if __name__ == '__main__':
    main()
