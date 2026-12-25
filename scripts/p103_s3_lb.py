"""PROP-103 段 3 の提出版 δ′4 (casmi26-p103s-src v2、ref 57669315) の LB を submission-p103-rule の帯と採用の線で読む (.venv、rdkit 2026.3.3)。

読む順 (rule.json の order): 先に配線の帯 (主の中心 = P2 の Pc)、次に採用の線 (Δ′ ≥ −0.0148)。
帯の外のときの照合 (§3 段 3、1 回だけ): Kaggle の Web GPU の版の出力 (visible) と手元の visible smoke の list を metric key で並べ、
  δ4 (casmi26-p102s-src v2) の Web の出力と手元の smoke の差を床にして比べる (内容は保存せず数だけ)。
記述 (LB を見た後、線にしない):
  - 中心の候補ごとの帯の内外 (P2 の Pc・d̂₃・d̂₃ + I6・2 本目の予報 Pc(sub103 − δ4)・2 本目 + 群の E180/MB の部分)
  - 2 本目の予報の鎖 δ4 → base_ag → p2nodv_s11 (g1) → sub103 と層ごとの上下の分子数・1 分子あたりの RR の差 (量 × 影響)
  - 採用の線の q の感度と、δ′ が δ を上回る q の境 (s = 1)
  - δ 系の LB と予報の差の並び
入力: experiments/evidence/submission-p103-rule/rule.json・data/processed/p103/s3/i6_per_molecule.parquet・
      experiments/evidence/p103-s1/{o12,o38,o6,o5}_score.json・experiments/evidence/p103-s3/web/submission.csv・
      data/processed/p103/s3/psmoke/visible/kroot/kaggle/working/submission.csv・
      data/processed/p103/lb/p102s_web/submission.csv (δ4 の Web の版の出力、kg.sh kernels output で 10-27 取得)・
      data/processed/p102/psmoke_s4r/visible/kroot/kaggle/working/submission.csv
出力: experiments/evidence/submission-p103-lb/lb.json
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p103_s3_lb.py
"""
import json, math, os, sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'src'))
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
EV = os.path.join(ROOT, 'experiments/evidence/submission-p103-lb')
LB, REF, LB_D4 = 0.403, 57669315, 0.425
W = {'jnp_c1': 0.10, 'mb_np': 0.515, 'e180': 0.385}
G_STAR, SIG = 0.023, 0.020


def Phi(z):
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def pkeep(g):
    return Phi((G_STAR - g) / SIG)


def cmp_lists(path_a, path_b):
    """2 つの submission.csv を metric key の列で並べる。数だけ返す (内容は保存しない)"""
    from casmi.metric import metric_key
    a = pd.read_csv(path_a).set_index('molecule_id'); b = pd.read_csv(path_b).set_index('molecule_id')
    assert len(a) == len(b) > 0 and set(a.index) == set(b.index), (len(a), len(b))
    n_str = n_keys = n_top1 = 0; jac = []; first = []
    for m in a.index:
        sa, sb = str(a.loc[m, 'smiles']), str(b.loc[m, 'smiles'])
        assert sa and sa != 'nan', m
        if sa == sb:
            n_str += 1; n_keys += 1; n_top1 += 1; continue
        ka = [metric_key(s) for s in sa.split(';') if s]; kb = [metric_key(s) for s in sb.split(';') if s]
        n_keys += ka == kb; n_top1 += ka[:1] == kb[:1]
        jac.append(len(set(ka) & set(kb)) / len(set(ka) | set(kb)))
        first.append(next((i + 1 for i, (x, y) in enumerate(zip(ka, kb)) if x != y), None))
    return dict(n_rows=len(a), same_string=n_str, same_key_list=n_keys, same_top1_key=n_top1, n_diff=len(jac),
                diff_keyset_jaccard_min=round(min(jac), 3) if jac else None,
                diff_first_rank_min=min(f for f in first if f) if first else None,
                diff_first_rank_median=sorted(f for f in first if f)[len(first) // 2] if first else None)


def layers(P):
    L = {'e180': P[P.panel == 'e180_400'], 'jnp_c1': P[P.panel == 'jnp_c1']}
    mb = P[P.panel == 'mb116']; L['mb_np'] = mb[~mb.pep.astype(bool)]
    assert {k: len(v) for k, v in L.items()} == {'e180': 400, 'jnp_c1': 250, 'mb_np': 32}
    return L


def col(k, arm):
    # jnp_c1 の base_ag は own3d_fix_q の c1 (p103-s1-o12 の基準と同じ)。p2nodv_s11 の c1 は g1 (提出 NB に capture を inject、engine 2 = 5 群)
    return 'rr_own3d_fix_q' if (k == 'jnp_c1' and arm == 'base_ag') else f'rr_{arm}'


def step(L, a, b):
    out = {}; pc = 0.0
    for k, df in L.items():
        d = df[col(k, b)] - df[col(k, a)]
        assert not d.isna().any(), (k, a, b)
        up, dn = d[d > 1e-9], d[d < -1e-9]
        out[k] = dict(n=len(d), d=round(d.mean(), 5), contrib=round(W[k] * d.mean(), 5),
                      up=len(up), down=len(dn), up_mean_rr=round(up.mean(), 3) if len(up) else 0.0,
                      down_mean_rr=round(dn.mean(), 3) if len(dn) else 0.0,
                      up_share=round(len(up) / len(d), 4), down_share=round(len(dn) / len(d), 4))
        pc += W[k] * d.mean()
    return dict(Pc=round(pc, 5), layers=out)


def main():
    from casmi.metric import rdkit_version_ok
    assert rdkit_version_ok()
    R = json.load(open(os.path.join(ROOT, 'experiments/evidence/submission-p103-rule/rule.json')))
    assert R['lb_delta4'] == LB_D4
    d = round(LB - LB_D4, 4)
    rr = [round(d - 0.001, 4), round(d + 0.001, 4)]  # 両方とも 3 桁の丸め (±0.0005 ずつ)
    lo, hi = R['band_main']['delta']; wlo, whi = R['band_wide']['delta']
    sig = R['band_main']['half'] / 1.96
    in_band = bool(lo <= d <= hi)

    # 帯の外 → 照合を 1 回だけ: Web の版 (visible) と手元の smoke の list。δ4 の同じ対を床に
    vis = dict(
        p103=cmp_lists(os.path.join(ROOT, 'experiments/evidence/p103-s3/web/submission.csv'),
                       os.path.join(MAIN, 'processed/p103/s3/psmoke/visible/kroot/kaggle/working/submission.csv')),
        p102_delta4_floor=cmp_lists(os.path.join(MAIN, 'processed/p103/lb/p102s_web/submission.csv'),
                                    os.path.join(MAIN, 'processed/p102/psmoke_s4r/visible/kroot/kaggle/working/submission.csv')))
    hw = json.load(open(os.path.join(ROOT, 'experiments/evidence/p103-s3/web/casmi_health.json')))
    vis['web_health'] = {k: hw.get(k) for k in ('n_mol', 'secs', 'n_errors', 'eng_nonempty', 'pc_lists', 'base_nonempty', 'sub_rows', 'sub_with_stereo')}
    v1, v0 = vis['p103'], vis['p102_delta4_floor']
    wiring_ok = (v1['same_top1_key'] == v1['n_rows'] and v1['n_diff'] <= v0['n_diff'] + 2 and hw.get('n_errors') == 0)
    vis['reading'] = ('Web の版と手元の smoke の差は δ4 の床と同じ型 (visible の実 12 分子の下位の順の入れ替わり、1 位の key は全分子一致)'
                      ' → 提出物の配線の誤りは見えない' if wiring_ok else '床より大きい差 → 要確認')

    # 採用の線
    A = R['adopt']; g = A['g']
    adopt = dict(line=A['line'], lb_line=A['lb_adopt_if_displayed_ge'], adopted=bool(d >= A['line']),
                 adopted_rounding=[bool(x >= A['line']) for x in rr],
                 by_q={q: dict(line=v, adopted=bool(d >= v), adopted_rounding=[bool(x >= v) for x in rr]) for q, v in A['lines_by_q'].items()})
    # δ′ が δ を上回る q の境 (s = 1): P_keep(g − d) ≥ (1 − q)·P_keep(g) ⇔ q ≥ 1 − P_keep(g − d)/P_keep(g)
    qx = lambda dd: round(1 - pkeep(g - dd) / pkeep(g), 3)  # noqa: E731
    adopt['q_crossover_s1'] = dict(at_lb=qx(d), at_rounding=[qx(rr[0]), qx(rr[1])],
                                   P_keep_delta_prime=round(pkeep(g - d), 4), P_keep_delta=round(pkeep(g), 4),
                                   note='V(δ′)/V(δ) = P_keep(g − d)/((1 − q)·P_keep(g))、s = 1・g 0.038。q がこれ以上なら δ′ の方が価値が大きい')

    # 記述: 2 本目の予報の鎖 (分子ごと)
    P = pd.read_parquet(os.path.join(MAIN, 'processed/p103/s3/i6_per_molecule.parquet'))
    L = layers(P)
    chain = {f'{b} − {a}': step(L, a, b) for a, b in (('delta4', 'base_ag'), ('base_ag', 'p2nodv_s11'), ('p2nodv_s11', 'sub103'), ('delta4', 'sub103'))}
    tot = chain['sub103 − delta4']['Pc']
    assert abs(tot - R['second_forecast_descriptive']['center']) < 1e-4, tot
    assert abs(sum(chain[k]['Pc'] for k in list(chain)[:3]) - tot) < 1e-4
    # 段 1 の群の E180・MB 非ペプチドの部分 (再生の sub103 は engine 2 が base_ag の構成で、この部分を含まない)
    S1 = {nm: json.load(open(os.path.join(ROOT, f'experiments/evidence/p103-s1/{nm}_score.json')))['cmp'] for nm in ('o12', 'o38', 'o6', 'o5')}
    def grp(arms):
        e = sum(S1[nm][a]['layers']['E180_400']['d'] for nm, a in arms)
        m = sum(S1[nm][a]['layers']['MB116_nonpep']['d'] for nm, a in arms)
        c = sum(S1[nm][a]['layers']['jnp_c1']['d'] for nm, a in arms if 'jnp_c1' in S1[nm][a]['layers'])
        return dict(e180=round(e, 5), mb_np=round(m, 5), c1=round(c, 5), Pc_no_c1=round(W['e180'] * e + W['mb_np'] * m, 5))
    g_s0 = grp([('o12', 'o12'), ('o38', 'o38'), ('o6', 'o6s0'), ('o5', 'o5s0')])
    g_s1 = grp([('o12', 'o12'), ('o38', 'o38'), ('o6', 'o6s1'), ('o5', 'o5s1')])
    g_avg = {k: round((g_s0[k] + g_s1[k]) / 2, 5) for k in g_s0}

    # 中心の候補ごとの帯 (記述、主は登録どおり P2 の Pc)
    half = R['band_main']['half']
    cands = {
        '主: P2 の Pc (d_E1、測る版どうし − base_ag)': R['center'],
        'd̂₃ (段 1 の群の和 −0.0065 + Pc(p2nodv_s11 − base_ag))': -0.0097,
        'd̂₃ + I6': round(-0.0097 + R['other_descriptive']['I6'], 4),
        '2 本目: Pc(sub103 − δ4 revF) (E180・MB の engine 2 は群なし)': tot,
        '2 本目 + 群の E180・MB 部分 (seed 0 = 提出物の行)': round(tot + g_s0['Pc_no_c1'], 4),
        '2 本目 + 群の E180・MB 部分 (seed 2 本の平均)': round(tot + g_avg['Pc_no_c1'], 4),
    }
    by_center = {k: dict(center=c, band=[round(c - half, 4), round(c + half, 4)], in_band=bool(c - half <= d <= c + half),
                         lb_minus_center=round(d - c, 4), z=round((d - c) / sig, 2)) for k, c in cands.items()}

    hist = dict(
        probe_p102=dict(ref=57584223, forecast=-0.0349, lb_delta=-0.041, gap=-0.0061),
        s4_p102_delta4=dict(ref=57623132, forecast=-0.0236, lb_delta=-0.038, gap=-0.0144),
        p103_delta_prime4=dict(ref=REF, forecast_main=R['center'], forecast_second=tot, lb_delta=d,
                               gap_main=round(d - R['center'], 4), gap_second=round(d - tot, 4)),
        note='3 本とも LB が予報より低い。probe・δ4 は本線 p097 v2 (0.463) 比、δ′4 は δ4 比。同じ public の分子で独立でない (provisional)')

    out = dict(
        submission=dict(ref=REF, kernel='kanekotakafumi/casmi26-p103s-src v2 (Web GPU T4)', nb_sha='3974382a',
                        date_utc='2026-10-26 14:25:44', description='PROP-103 attack delta-prime4 own pool_v1 + engine2 5 groups',
                        status='COMPLETE', public=LB, source='data/processed/p103/lb/lb_57669315.csv (notify_run p103-lb、10-27 04:11 JST)'),
        rule='submission-p103-rule', lb_delta4=LB_D4, delta_prime=d, delta_prime_rounding_range=rr,
        band_main=dict(delta=[lo, hi], lb=R['band_main']['lb'], sigma=round(sig, 4), in_band=in_band,
                       rounding_overlaps_band=bool(rr[1] >= lo)),
        band_wide_n100=dict(delta=[wlo, whi], in_band=bool(wlo <= d <= whi)),
        wiring_check=vis,
        adopt=adopt,
        net_rr_units_public_n400=round(d * 400, 1),
        by_center_descriptive=by_center,
        chain_second_forecast=chain,
        stage1_groups_non_c1=dict(seed0=g_s0, seed1=g_s1, avg=g_avg,
                                  note='段 1 の群の d (base_ag 比) の層。再生の sub103 の E180・MB は engine 2 が base_ag の構成なのでこの分を含まない。足し算は加法の仮定 (記述)'),
        lb_forecast_gap_history=hist,
        reading=('主の帯の外 (−0.022 < −0.0211、表示の丸めの幅 [−0.023, −0.021] は帯の端をまたぐ) → 照合を 1 回: Web の版と手元の smoke は δ4 の床と同じ'
                 ' → 配線の誤りは見えない。採用の線 −0.0148 を割る → δ を組 (c) に残し、δ′4 は組 (c) に入らない (q 0.9 なら採用、境は q ≈ 0.86)'),
        prize_eligible=False,
        prize_note=('重みの側に資格を確実に落とす行は無い (experiments/evidence/p103-s3/weights_inventory.json、中 = prvsiyan fp-models-v2 の 2 本)。'
                    '重み以外 (ICE/GL の runner・shim = Ahmed の packaging、公開 NB のコード) が下流の本線 p097 v2 に残るので δ4 と同じく false (要確認)'),
    )
    os.makedirs(EV, exist_ok=True)
    json.dump(out, open(os.path.join(EV, 'lb.json'), 'w'), indent=1, ensure_ascii=False)
    print('[p103 s3 lb]', json.dumps(dict(d=d, in_band=in_band, wiring=vis['reading'], adopt=adopt, by_center=by_center), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
