"""PROP-113 段 0 (ix): 段 0 の値 (SE・a_req・分岐・λ・encoder の選択) を入れて、§3 の線と累積の「採用されない確率」を計算し規則に固定する (.venv、CPU)。
入力: experiments/evidence/p113-g0pre/{map.json, id.json, frag.json, qmem.json, pairs.json, events.json}
模型 (起案時の 4 万回と同じ形): 共通の panel の誤差 e ~ N(0, SE_A)、seed の揺れ s_k ~ N(0, σ_s)。d_k = Δ + e + s_k。
  S3a: d_0 + 1.96 SE_A < 0.002 → 止める。主: m = (d_0 + d_1)/2 ≥ max(|d_0 − d_1|, 0.004) かつ m − 1.96 SE_A > 0 → adopted。
  害: 真の害 0 で層ごとに片側 0.025 の誤発火 (触った分子 ≥ 10 の層だけ)、独立。S0・S0′ は真の acc ≥ a_req で ≤ 0.05 (足さない、注記)
緩めた線: (L1) CI の条件を外す (m ≥ max(|d|, 0.004) だけ)、(L2) 片側 80% (m − 0.84 SE_A > 0)、(L3) L2 と点の線 0.004 だけ (床を外す)
出力: experiments/evidence/p113-rule/rules.json (+ sha256 を ledger p113-rule に)
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p113_rule.py
"""
import hashlib, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import p113_common as CM  # noqa: E402

G0 = os.path.join(CM.EV, 'p113-g0pre')
OUT = os.path.join(CM.EV, 'p113-rule')
NSIM = 40000
DELTAS = [0.0, 0.005, 0.010, 0.015, 0.023]
SIGS = [0.002, 0.004, 0.006]


def sim(se, sig, delta, harm_p, rule, seed=113):
    rng = np.random.default_rng(seed)
    e = rng.normal(0, se, NSIM)
    d0 = delta + e + rng.normal(0, sig, NSIM)
    d1 = delta + e + rng.normal(0, sig, NSIM)
    stop3a = d0 + 1.96 * se < 0.002
    m = (d0 + d1) / 2
    line = np.maximum(np.abs(d0 - d1), 0.004)
    if rule == 'main':
        ok = (m >= line) & (m - 1.96 * se > 0)
    elif rule == 'L1':
        ok = m >= line
    elif rule == 'L2':
        ok = (m >= line) & (m - 0.84 * se > 0)
    elif rule == 'L3':
        ok = (m >= 0.004) & (m - 0.84 * se > 0)
    else:
        raise KeyError(rule)
    harm = rng.random(NSIM) < harm_p
    adopted = ~stop3a & ok & ~harm
    return dict(not_adopted=round(float(1 - adopted.mean()), 3), stop_s3a=round(float(stop3a.mean()), 3),
                main_fail=round(float((~stop3a & ~ok).mean()), 3), harm=round(float((~stop3a & ok & harm).mean()), 3))


def main():
    J = {k: json.load(open(os.path.join(G0, f'{k}.json'))) for k in ('map', 'id', 'frag', 'qmem', 'pairs', 'events') if os.path.exists(os.path.join(G0, f'{k}.json'))}
    mp = J['map']
    br, lam = mp['choice']['br'], mp['choice']['lam']
    cur = mp['curve']
    se_a = float(np.mean([c['se1_mm2a'] for c in cur if 0.7 <= c['a_g'] <= 0.9]))
    n_harm_layers = int(sum(1 for lay in ('mb32', 'e180_400', 'rest1172') if mp.get('touch75', {}).get(lay, 99) >= 10))
    harm_p = 1 - 0.975 ** n_harm_layers
    tab = {}
    for rule in ('main', 'L1', 'L2', 'L3'):
        tab[rule] = {f'sig{s}': {f'd{d}': sim(se_a, s, d, harm_p if d > 0 else harm_p, rule) for d in DELTAS} for s in SIGS}
    qm = J.get('qmem', {})
    seen, unseen = qm.get('jnp_c1', {}), qm.get('mm2a', {})
    gap = None
    if isinstance(seen, dict) and isinstance(unseen, dict) and seen.get('acc_top') is not None and unseen.get('acc_top') is not None:
        gap = round(seen['acc_top'] - unseen['acc_top'], 3)
    enc = 'end_to_end' if (gap is not None and gap > 0.2) else 'frozen_Q'
    rules = dict(
        prop='PROP-113', registered='2026-10-30 段 0 の後・段 1 の前 (A の XS を作る前)',
        c19=dict(branches=list(CM.BR_SETS[br]), br_set=br, lam=lam, z='群の中で ddof=1 (2 本の群は ±0.707)', xs_agg='spectrum ごとの点の平均 (m4)',
                 how='GL の分岐: rerank_multi の [ICE(N1 だけ), GL] に XS を足す / GL の無い ICE の分岐: rerank_multi([ICE, XS]) / fraggap: [FG, XS] / 点無し: [XS] (scripts/p113_replay.py の C19_*_NEW)'),
        encoder=dict(choice=enc, qmem_gap=gap, rule='Q の fz の異性体 acc (最上位の異性体との対) が Q の学習で見た panel (jnp_c1) − MM2-A > 0.2 → end-to-end'),
        a_req=mp['a_req'], se_A=round(se_a, 5), se_note='合成 XS (乱数 1 本) の Δpost_A の兄弟の塊の bootstrap SD を a 0.7〜0.9 で平均 (2 seed の平均の XS では小さくなりうる = 保守側)',
        lines=dict(
            S0='段 2、seed 0: acc_g (事象のうち両方 train 構造の層) の 95% CI の上端 < 0.70 → 閉じる',
            S0b='段 2: acc_g − acc_struct の 95% CI の上端 < 0.05 → 閉じる',
            S0p=f'段 2: 地図 (map_grid.csv の {br}・λ {lam} の (a_g, a_h) の格子を線形補間) で (acc_g, acc_h) の CI の上端を換算した Δ_A < +0.004 → 閉じる',
            S3a='段 3a、seed 0: Δpost_A の 95% CI の上端 < +0.002 → 閉じる (seed 1 を回さない)',
            main='段 4、seed 0・1 の XS の平均: Δpost_A (base) の点 ≥ max(2 × 床, 0.004) かつ 95% CI (兄弟の塊の bootstrap 2,000) の下端 > 0 → adopted。床 = |d0 − d1|/2 (下限 0.002)',
            harm='段 4: MB32・E180 400・rest1172 の Δpost で protocol §4.1 (触った分子 ≥ 10 かつ 95% CI の上端 < 0) → rejected',
            novel='構造が新しい正解の対の acc は記述 + D(f) = 0.2 Δ_A + 0.8 Δ_novel。D(f) ≤ 0 なら adopted でも束ねない',
            describe='New の run・tims300・両 seed の符号は記述 (線にしない)'),
        fixed_after_A='A を seed 0 で読んだ後は分岐・λ・集計・害の層・線を変えない (B4)。E4 (seed ≥ 5) からの逸脱: 2 seed の平均を出す (測った物 = 出す物)',
        stop=dict(a_req_gt_0p9='a_req (p50) > 0.9 → GPU の前に司令に返す', frag_theoretical='(iv) で理論値 → MM2-A を主から外す',
                  val='MM2-B の val acc が 3 epoch で 0.55 を超えない → 学習の不具合を疑う、3 回直して駄目なら止める'),
        harm_layers_counted=n_harm_layers, harm_p=round(harm_p, 3),
        cumulative_not_adopted=tab,
        model='e ~ N(0, SE_A) 共通、s_k ~ N(0, σ_s)、4 万回。S0・S0′ は真の acc ≥ a_req で ≤ 0.05 を別に足す (表に含まない)')
    os.makedirs(OUT, exist_ok=True)
    s = json.dumps(rules, ensure_ascii=False, indent=1, sort_keys=True)
    open(os.path.join(OUT, 'rules.json'), 'w').write(s)
    print('rules_sha256', hashlib.sha256(s.encode()).hexdigest())
    for rule in tab:
        print(rule, {k: [v[f'd{d}']['not_adopted'] for d in DELTAS] for k, v in tab[rule].items()})


if __name__ == '__main__':
    main()
