"""PROP-119 段 0 (`p119-rule`): 腕・規則・予測・線・健全性の許容幅を凍結し、s と SE_C1 の見込みを保存物から計算して誤り率の表を確定する (.venv、CPU)。

見込みの 2 通り (設計レビュー B4、PROP §3.4 の表を保存物で置き換える):
  (A) proxy: 再生の前に分子ごとに計算できる Δ の代理 (下流は通さない) — e1 単独 (BASE 60 ∩ 集合の先頭 25 本の RR − v5 の e1 25 本の RR、
      起案の count_d の型) と PC の枠 (merge の先頭 5 本の正解の枠の位置の RR の差、α_f = v5 の PC 25 ∩ 集合、α_d = 集合の PC だけの key を
      H′ の順。rev119/chk_c2b2 の型)。分子の Δ = 正解が PC だけの候補なら枠の Δ、それ以外は e1 単独の Δ。層ごとに塊の paired bootstrap の SD
  (B) map: `p114-map` の同じ層で触った分子の数が近い腕 (promote・frame・gate107) の SE の中央値
  s = sqrt(Σ (w_l SE_l)^2) (w = D3 中心の重み 0.2・0.3・0.3)。表は (A)・(B) と大きい方 (登録値) の 3 通り
出力: experiments/evidence/p119-rule/rules.json
usage: scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p119_rule.py
"""
import json, os, pickle, sys
from math import erf, sqrt

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import p114_spec as SP  # noqa: E402
import p114_map as MP  # noqa: E402

EV = os.path.join(ROOT, 'experiments/evidence/p119-rule')
LANES = SP.SPECS
W = {'C1': 0.2, 'C2a': 0.3, 'C2b': 0.3}
CELL = {'C1': ('mm2a', 'C1'), 'C2a': ('mb32', 'C2a'), 'C2b': (('e180_400', 'rest1172'), 'C2b')}
G_SLOT, A_SLOT = [4, 8, 12, 16, 20], [2, 4, 6, 8, 10]


def rr(p):
    return 1.0 / p if p else 0.0


def Phi(x):
    return 0.5 * (1 + erf(x / sqrt(2)))


def proxy_rows():
    rows = []
    for ln in LANES:
        sp = SP.spec(ln)
        B = pickle.load(open(os.path.join(SP.OUT, 'base_v5', f'{ln}.pkl'), 'rb'))
        PC = json.load(open(os.path.join(sp['kw'], 'pc_lists.json')))
        a = pd.read_parquet(os.path.join(SP.PR, 'p118/a_out', f'{ln}.parquet'), columns=['molecule_id', 'key', 'A_a', 'A_a_inB', 'y', 'f_pconly'])
        a['molecule_id'] = a.molecule_id.astype(str)
        tk = a[a.y].groupby('molecule_id').key.agg(set).to_dict()
        inB = a[a.A_a_inB].groupby('molecule_id').key.agg(set).to_dict()
        S = a[a.A_a_inB & a.f_pconly].sort_values(['molecule_id', 'A_a'], ascending=[True, False], kind='stable')
        hpc = S.groupby('molecule_id').key.agg(list).to_dict()
        tpc = set(a[a.y & a.f_pconly].molecule_id)
        for m, v in B.items():
            t = tk.get(m, set()); s = inB.get(m, set())
            keys = list(dict.fromkeys(v[1]))[:60]
            k0 = keys[:25]; k1 = [k for k in keys if k in s][:25]
            p0 = next((i + 1 for i, k in enumerate(k0) if k in t), 0)
            p1 = next((i + 1 for i, k in enumerate(k1) if k in t), 0)
            d_e1 = rr(p1) - rr(p0)
            d_f = d_d = 0.0; pconly = False
            p = PC.get(m)
            if p and p.get('pc') and v[2] < 0.9:
                rel = p['fz_top'] - p['best_pool_fz'] if np.isfinite(p['best_pool_fz']) else 1e9
                sl = A_SLOT if rel > 653.0493 else G_SLOT
                b0, b1 = set(k0), set(k1)
                l0 = [k for k in p['pc_keys'] if k not in b0]
                lf = [k for k in p['pc_keys'] if k in s and k not in b1]
                ld = [k for k in hpc.get(m, []) if k not in b1]

                def slot(L):
                    return next((sl[i] for i, k in enumerate(L[:5]) if k in t), 0)
                s0 = slot(l0)
                pconly = m in tpc
                d_f, d_d = rr(slot(lf)) - rr(s0), rr(slot(ld)) - rr(s0)
            rows.append(dict(lane=ln, molecule_id=m, d_e1=d_e1, d_f=d_f, d_d=d_d, pconly=pconly))
    R = pd.DataFrame(rows)
    R['px_f'] = np.where(R.pconly, R.d_f, R.d_e1)
    R['px_d'] = np.where(R.pconly, R.d_d, R.d_e1)
    return R


def cell_se(R, M, col):
    X = R.merge(M, on=['lane', 'molecule_id'], how='left')
    assert X.layer.notna().all()
    out = {}
    for c, (pn, ly) in CELL.items():
        pn = pn if isinstance(pn, tuple) else (pn,)
        mk = X.panel.isin(pn) & (X.layer == ly)
        out[c] = MP.summ(X.loc[mk, col].values, X.loc[mk, 'cl'].values, seed=119)
    mk = X.panel == 'jnp_c1'
    out['jnp_c1'] = MP.summ(X.loc[mk, col].values, X.loc[mk, 'cl'].values, seed=119)
    return out


def table(s, se1):
    th1 = lambda: max(0.004, 1.96 * s)   # 行 1: 点 ≥ +0.004 かつ下端 > 0
    return {'s': round(s, 5), 'SE_C1': round(se1, 5),
            'row1_threshold_point': round(th1(), 5),
            'P(row1 | dD=+0.004)': round(1 - Phi((th1() - 0.004) / s), 3),
            'P(row1 | dD=0) (偽)': round(1 - Phi(th1() / s), 3),
            'P(row3 主 Δ の側 | dD=0) (偽)': round(Phi(-max(0.004, 1.96 * s) / s), 3),
            'P(row3 C1 の守り | G_C1=0) (偽)': round(Phi(-0.006 / se1), 3),
            'P(C1 の守り | G_C1=-0.006)': 0.5,
            'P(row1 | dD=+0.008)': round(1 - Phi((th1() - 0.008) / s), 3)}


def main():
    os.makedirs(EV, exist_ok=True)
    M = MP.load_mol()
    R = proxy_rows()
    se_f, se_d, se_e1 = cell_se(R, M, 'px_f'), cell_se(R, M, 'px_d'), cell_se(R, M, 'd_e1')
    mp = json.load(open(os.path.join(ROOT, 'experiments/evidence/p114-map/map.json')))['stages']
    ana = ['promote', 'frame', 'gate107']
    se_map = {c: float(np.median([mp[a]['cells'][c]['se'] for a in ana])) for c in W}
    sfun = lambda se: sqrt(sum((W[c] * se[c]) ** 2 for c in W))
    s_px = max(sfun({c: se_d[c]['se'] for c in W}), sfun({c: se_f[c]['se'] for c in W}))
    se1_px = max(se_d['C1']['se'], se_f['C1']['se'])
    s_mp, se1_mp = sfun(se_map), se_map['C1']
    s_reg, se1_reg = max(s_px, s_mp), max(se1_px, se1_mp)
    proxy_mean = {k: {c: round(v[c]['d'], 5) for c in list(W) + ['jnp_c1']} for k, v in (('alpha_d', se_d), ('alpha_f', se_f), ('e1_only', se_e1))}
    rules = dict(
        prop='PROP-119', frozen_at='2026-11-01 (再生の前、probe の再実行の走行中)', script='scripts/p119_rule.py',
        arms={'base': 'v5 のまま', 'alpha_d': '主: e1 60・e2 40・_ag86 rank を集合で絞る (順は各源)、PC = 集合 ∩ pass 2 ∖ pool を H′ の順 (S・top_pop は新しい先頭)',
              'alpha_f': '記述: 3 本を集合で絞る、PC = v5 の 25 本 ∩ 集合 (v5 の順)、S・top_pop は新しい先頭',
              'alpha_id': 'identity: 全候補を含む集合で同じ変換の経路 (PC = v5 の 25 本、S・top_pop は probe の再実行の値で計算し直す) → base と全分子一致',
              'alpha_U': '記述: U = e1 20 ∪ PC 50 (probe の再実行の S の順) ∪ e2 40 で絞る、PC = v5 25 ∩ U',
              'alpha_e1': '記述: e1 だけ集合で絞る', 'alpha_e2': '記述: e2 (と _ag86 rank) だけ集合で絞る',
              'alpha_keep': '記述: alpha_d と同じ list、S・top_pop は v5 の値を据え置く'},
        list_rule=dict(member='候補の key (e1 = BASE の保存の key、e2 = eng_lists の keys、PC = pc_keys / probe の再実行の key、rank = SMILES → 上の key の表、無ければ chem.score_key) が a_out の A_a_inB の key に居るか',
                       e1='BASE 60 ∩ 集合 (e1 の順、c12 で先頭 25 本に切る)', e2='ENG 40 ∩ 集合 (e2 の順)',
                       pc_d='集合 ∩ pass 2 ∖ pool (probe の再実行で見つかった集合の PC だけの key) を A_a の降順 (同点は a_out の表の順)、pc_fz = 各候補の S の値',
                       pc_f='v5 の pc_lists の 25 本 ∩ 集合 (v5 の順と値)', ag86='rank (SMILES → 順位) から集合の外を除き、残りを元の順位の順に 1.. と詰め直す。inj は v5 のまま',
                       gate='fz_top・best_pool_fz は v5 の値 (H3 (b) で集合の量と一致を確かめる)、S = 変換後の PC の list の先頭の pc_fz、top_pop = その候補の知名度 (probe の再実行)',
                       empty='変換後の PC の list が空なら PC 無し (v5 の no_pc と同じ扱い)', e1_outside='e1 60 の外の pool の候補は渡さない (数を記録)'),
        quantities=dict(primary='D3 中心 (0.2, 0.2, 0.5) = 0.2 G_C1 + 0.3 G_C2a + 0.3 G_C2b、G = post の RR の層平均の差 (alpha_d − base)',
                        layers='G_C1 = MM2-A の C1 (1,180)、G_C2a = MB32 (32)、G_C2b = E180 400 + rest1172 の C2b (1,527)、jnp_c1 = 害の符号',
                        boot='塊 (p114_map.load_mol の cl) の paired bootstrap 2,000 回 (seed 20261101)、s = D3 の重みで合わせた SD'),
        lines={'row1': '主 Δ ≥ +0.004 かつ CI 下端 > 0 かつ MM2-A の点 ≥ −0.006 かつ jnp_c1 の上端 ≥ 0 かつ MB32 の 1 分子抜きの全部で主 Δ ≥ +0.004',
               'row3': '(主 Δ ≤ −0.004 かつ上端 < 0 かつ MB32 の 1 分子抜きの全部で ≤ −0.004) または MM2-A の点 < −0.006',
               'row2': '行 1・3 のどちらでもない', 'reading': '点推定を線と比べ、CI は 0 を含むかの確認だけ。C1 の守りは点推定'},
        predictions={'P1 G_C1': '+0.002 (0〜+0.004)', 'P2 G_C2a': '0 (±0.02)', 'P3 G_C2b': 'alpha_d +0.003 (+0.001〜+0.005)、alpha_f +0.0012',
                     'P4 主 Δ': 'alpha_d +0.001 (−0.002〜+0.003)、alpha_f +0.001 (−0.002〜+0.002)', 'P5 jnp_c1': '≥ −0.005',
                     'P6 1 位の変化率': 'C1 ≤ 3%・C2b ≥ 5%', 'P7 alpha_keep − alpha_d': 'C1 で ≤ 0', 'P8 alpha_U − base': 'C1・C2a で ≈ 0〜負',
                     'P9 alpha_d − alpha_f': 'C2b で > 0、C1 で ≈ 0'},
        health={'H1': 'alpha_id の post の文字列 = base (v5 lane は submission.csv、MM2-A は base の再生) 全分子', 'H2a': '窓に居る v5 の list の候補の保存の key = a_out の key、e1 の正解の位置 = r_e1 (9 lane) 全件',
                'H2b': '窓の外の割合を源・層ごとに記録', 'H3a': '再実行の probe の上位 25 の SMILES・key・pc_fz・S・top_pop = v5 の pc_lists (浮動小数 |差| < 1e-6、fz_top < 1e-2) 全分子',
                'H3b': 'fz_top = a_out の pool 外 PC の fz の最大 (< 1e-2)、その候補が集合に居る', 'H4a': 'c12 の入力の段で各 list の中の正解の順位 ≤ base (配線の恒等) 全分子',
                'H4b': '下流の段で正解の順位が base より下がった分子を経路別に記録', 'H5': 'miss_c19・miss_gl2 の分子数の増え (腕 − base) ≤ 1% の分子 (越えたら足し直す)',
                'H6': 'c15 の後の list が 25 本未満・n_B の境の同点・_ag86 の新しい先頭が inj の外・e1 60 の外の pool の候補の数と正解の数・probe の missing'},
        stop=['H1・H3 が直らない (器の誤り) → 止めて司令へ (alpha_f だけの記述に切り替える前に)', 'H2 (a) の不一致 (key の版)'],
        estimate=dict(
            how='(A) proxy = 下流を通さない分子ごとの Δ の代理 (e1 単独・PC の枠) の塊 bootstrap SE、(B) p114-map の promote・frame・gate107 の層ごとの SE の中央値。登録値 = 大きい方',
            proxy_se={k: {c: round(v[c]['se'], 5) for c in list(W) + ['jnp_c1']} for k, v in (('alpha_d', se_d), ('alpha_f', se_f), ('e1_only', se_e1))},
            proxy_mean=proxy_mean, proxy_n_touched={c: int(((R.merge(M, on=['lane', 'molecule_id']).pipe(lambda X: X[X.layer == CELL[c][1]]).px_d) != 0).sum()) for c in W},
            map_se=se_map, s_proxy=round(s_px, 5), s_map=round(s_mp, 5), SE_C1_proxy=round(se1_px, 5), SE_C1_map=round(se1_mp, 5),
            s_registered=round(s_reg, 5), SE_C1_registered=round(se1_reg, 5)),
        error_table={'proxy': table(s_px, se1_px), 'map': table(s_mp, se1_mp), 'registered': table(s_reg, se1_reg)},
        note='行 1 の MB32 の 1 分子抜きの条件は表に入れていない (検出力をさらに下げる側)。α は閉じない (どの行でも β・δ の対照)')
    json.dump(rules, open(os.path.join(EV, 'rules.json'), 'w'), indent=1, ensure_ascii=False)
    print(json.dumps(dict(estimate=rules['estimate'], error_table=rules['error_table']), ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
