"""PROP-139 段 0 の残り (.venv・CPU 数秒、学習なし): 値の前の規則の凍結 (p139-rule) と見込みの登録し直し (p139-rule-fc)。

--stage rule : 段 2 の判定の規則 (主の腕・主の量・s の式・語彙・止める線・記述の層) を experiments/evidence/p139-rule/rule.json に凍結する。
               段 2 の judge は rule.json の sha を読んで照合する (書き換えたら止まる)。既にあれば止まる
--stage fc   : (c) p097-b3 の模擬 14 分子の対で取り返し率を出し直し (設計レビュー m1)、U の分子ごとの値から SE の見込み、
               g を規則の式 (0.54 × U / 0.086) と記述の値 (実の MH の GL の強さ 0.0997 で縮めた値) の併記で fc.json に
               (d) 付け替えの対象の数え (lane ごとの N1p と模擬の対象)・GPU の見積もり (e) GL の 4 列を読む下流 (grep の結果を書き写す)
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p139/stage0.py --stage rule|fc
"""
import argparse
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PR = os.path.realpath(os.path.join(ROOT, 'data/processed'))
EV = os.path.join(ROOT, 'experiments/evidence/p139-rule')
GU = os.path.join(ROOT, 'experiments/evidence/p139-gate-u/gate_u.json')

RULE = dict(
    prop='PROP-139', id='p139-rule', frozen_before='段 1 の GPU と段 2 の採点の前 (腕 I の値は誰も見ていない)',
    main_arm=dict(arm='I', why='p139-gate-u の規則: ICE 無しの N1p 158 で U が動かした分子 48 = 30% ≥ 20% → I。分岐 B は不発 (U × 0.54 = 0.00245 ≥ 0.0022)',
                  def_='C の重みは NPX の交差の 10 本 (p137-npx-r1〜r4・r6 × 半分 2) のまま、EV1 の N1p の行の GL の 4 列だけを proxy の GLACIER で埋める'),
    main_quantity='D_EV1^x の paired 差 = (腕 I+守り) − (NPX+守り)。分子ごとの RR は p137 fit_x と同じ (rr_agg → combine → 割り 5 通りの平均)。θ は p137-s1 の res.pkl の TH をそのまま読む',
    s_formula=dict(
        s='s = sqrt(se² + τ_seed² + SD_split² / 5)',
        se='分子ごとの差 (XB_I − XB_NPX) の塊の paired bootstrap の SE (p133 judge_arms.pair に同じ行を 2 本渡す = τ 0 の形、p137 fit_x._se_cells と同じ)',
        tau_seed='8 seed の C を 1 本ずつ (8 seed 平均の代わりに) 使って同じ式で出した D_EV1^x の差の 8 個の SD / √8 (θ は腕ごとの規則の値のまま)',
        sd_split='割り 5 通りごとの D_EV1^x の差 (8 seed 平均の C) の SD。/5 は p137-s1 の s の割りの項と同じ型',
        why='同じ重みの対なので judge_arms の既定 hypot(τ_a, τ_b) (2 腕を独立と見る) は使わない (設計レビュー B2)'),
    ci='lo / hi = 点 ∓ 1.96 s',
    verdict=dict(positive='lo > 0 かつ 点 ≥ 0.0022', rejected='hi < 0', tie='それ以外', reading='点推定で読む (CI の下端で読まない)。結果の後に替えない'),
    stops=[
        '段 1: proxy の点が付いた N1p が 0、または合成の N1 の Spearman 中央値 < 0.3 → invalid、止めて直す',
        '腕 I で N1p 以外の分子の RR が 1 分子でも変わる → 配線の誤り、止めて直す',
        '予算切れなどで半分だけ埋まった分子が 1 つでもある → 配線の誤り、止めて直す',
        'D_EV1^x の hi < 0 → LB に出さず閉じる (rejected)',
        'host 757307 が否 → 止めて閉じる (論点 4)'],
    lb='単独の LB には出さない (承認: 次に LB に出す δ の版に同乗)。LB へ進める門は正典 §4.2 の 4 つの線だけ',
    describe=dict(
        layers=['N1p 全体', 'C1・C2a・C2b', 'ICE 有り 18 / 無し 158', 'NH4 だけ 124 / WL を含む 52', '層 × ICE 無し'],
        others=['N1p 以外の分子の差 (= 0 を assert、配線の検査)', '守りの上書き数 (C の 1 位が正解 ∧ 発火) と発火率を両腕で (N1p・ICE 有り / 無し)',
                '守りなしの差', 'D_far (正典 §4.0.3、judge_arms.farband_block)', '守り 3 つ (MM2-A・MB32・E180) の層ごとの差',
                'I-sim の取り返し率 (EV1 の MH ∧ 付け替えのできる分子で [M+H]+ を抜く: proxy / 空 / 実の MH の GL)',
                'proxy の 4 列と MH の 4 列の分布 (欠けの率・分位)', 'R − I (実の N1p だけ埋めて学び直す、時間があれば)'],
        note='記述は採否を決めない。層の差の CI は p133 judge_arms.pair (τ 0) で'),
)


def stage_rule():
    os.makedirs(EV, exist_ok=True)
    p = os.path.join(EV, 'rule.json')
    assert not os.path.exists(p), ('凍結済み', p)
    json.dump(RULE, open(p, 'w'), indent=1, ensure_ascii=False)
    print('[p139 stage0] rule.json sha256', hashlib.sha256(open(p, 'rb').read()).hexdigest())


def boot_ratio(num_a, num_b, den_a, den_b, n=5000, seed=139):
    """(mean(num_a − num_b)) / (mean(den_a − den_b)) を分子ごとの復元抽出で"""
    rng = np.random.default_rng(seed)
    k = len(num_a); ix = rng.integers(0, k, (n, k))
    nu = (num_a - num_b)[ix].mean(1); de = (den_a - den_b)[ix].mean(1)
    r = nu / np.where(np.abs(de) > 1e-12, de, np.nan)
    return [round(float(np.nanquantile(r, .025)), 3), round(float(np.nanquantile(r, .975)), 3)]


def stage_fc():
    p = os.path.join(EV, 'fc.json')
    assert not os.path.exists(p), ('登録済み', p)
    assert os.path.exists(os.path.join(EV, 'rule.json')), 'rule を先に凍結する'
    G = json.load(open(GU))
    U = G['summary']['U_D_EV1x']['mean']; ratio_real = G['summary']['mh_real_over_ideal']['ratio']
    # ---- (c) 取り返し率を模擬 14 分子の対で (p097-b3 の per_molecule、set == sim_ice)
    R = pd.read_parquet(os.path.join(PR, 'p097/b3/per_molecule.parquet'))
    S = R[R.set == 'sim_ice']
    assert len(S) == 14, len(S)
    rec = {}
    for nm, (a, b, c, d) in dict(gl_alone=('rr_gl_proxy', 'rr_random', 'rr_gl_mh', 'rr_random'),
                                 with_ice=('rr_ice_gl_proxy', 'rr_ice', 'rr_ice_gl_mh', 'rr_ice')).items():
        num = float((S[a] - S[b]).mean()); den = float((S[c] - S[d]).mean())
        rec[nm] = dict(ratio=round(num / den, 4), num=round(num, 4), den=round(den, 4),
                       ci95=boot_ratio(S[a].values, S[b].values, S[c].values, S[d].values))
    rec['old_mixed_17_14'] = 0.544
    rec['note'] = ('gl_alone = (proxy GL − 無作為) / (実の MH の GL − 無作為)、同じ 14 分子の対。with_ice = ICE を基点にした同じ比 (記述)。'
                   '規則の 0.54 は値の前に固定したので替えず、出し直した値は併記')
    # ---- U の分子ごとの値から SE の見込み (塊なし、層ごとの分散から)
    P = pd.read_parquet(os.path.join(PR, 'p139/gate_u/per_mol.parquet'))
    W = dict(C1=0.2, C2a=0.3, C2b=0.3)
    nl = P.groupby('layer').size()
    d = (P.U_on - P.base_on).where(P.n1p, 0.0)
    se_U = float(np.sqrt(sum(W[c] ** 2 * nl[c] * d[P.layer == c].var(ddof=1) / nl[c] ** 2 for c in W)))
    sd_n1p = float(d[P.n1p].std(ddof=1))
    # ---- g と見込み (規則の式と記述の値)
    W086 = 0.2 * 72 / 491 + 0.3 * 68 / 593 + 0.3 * 36 / 487
    def pack(k):
        dev = k * U
        return dict(k=round(k, 4), D_EV1=round(dev, 5), g=round(dev / W086, 4), LB=[round(0.076 * dev / W086, 5), round(0.112 * dev / W086, 5)])
    fc = dict(prop='PROP-139', id='p139-rule-fc', U=U, w086=round(W086, 4),
              rule_value=dict(**pack(0.54), formula='g = 0.54 × U / 0.086 (値の前の規則、§3.1)'),
              rule_value_recomputed=dict(**pack(0.54 * rec['gl_alone']['ratio'] / 0.544), note='0.54 を 14 分子の対の取り返し率に替えた感度 (記述)'),
              described_value=dict(**pack(0.54 * ratio_real), formula='0.54 × U × (実の MH の GL / 理想の点、0.0997) / 0.086',
                                   note='実の GLACIER の強さで縮めた値 (p139-gate-u の mh_real_over_ideal)。見込みの中心として読むのはこちら (要確認、司令)'),
              recovery_14=rec,
              se_forecast=dict(se_D_EV1_if_U=round(se_U, 5), sd_dRR_n1p_U=round(sd_n1p, 4),
                               se_D_EV1_described=round(se_U * 0.54 * ratio_real, 6),
                               note='U の分子ごとの差 (5 通りの引きの平均) の層ごとの分散から、塊なし。記述の値の SE は U の SE を同じ比で縮めた目安'),
              verdict_forecast=('規則の値でも D_EV1 +0.0025 で tie の線 0.0022 をわずかに越すだけ、記述の値 +0.0002 は線の 1/9 → tie が最もありうる。'
                                'positive には点 ≥ 0.0022 と lo > 0 の両方が要る'))
    json.dump(fc, open(p, 'w'), indent=1, ensure_ascii=False)
    print(json.dumps(fc, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--stage', required=True, choices=['rule', 'fc'])
    a = ap.parse_args()
    dict(rule=stage_rule, fc=stage_fc)[a.stage]()
