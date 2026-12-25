"""PROP-113 規則の改訂 (p113-rule-amend): 10-30 ユーザー承認 (承認メモ v2 の案 1) の主の採用の線を、A の XS を作る前に固定する (.venv、CPU)。
改訂の中身 (p113-rule の rules.json はそのまま、差分だけをここに):
  主 (段 4、seed 0・1 の XS の平均): m = (d0 + d1)/2 が
    (a) m ≥ max(|d0 − d1|, 0.004)   (= 点 ≥ max(2 × 床, 0.004)、床 = |d0 − d1|/2・下限 0.002 は p113-rule のまま)
    (b) 片側 80% の下端 m − z80 × W > 0、z80 = 0.8416、W = √(SE_A² + σ̂_s²/2)
        SE_A = 2 本平均の XS の腕の Δpost_A の兄弟の塊の paired bootstrap SD (2,000 回)、σ̂_s = |d0 − d1|/√2 (1 本の seed の揺れの推定)
        → W = √(SE_A² + (d0 − d1)²/4)
  止める線 S0・S0b・S0′・S3a・害・構造が新しい対・記述は p113-rule のまま (変えない)。S3a は seed 0 だけで σ_s が無いので SE_A の 95% のまま
累積の「採用されない確率」を同じ模型 (e ~ N(0, SE_A) 共通、s_k ~ N(0, σ_s)、4 万回、seed 113) で計算し直す
出力: experiments/evidence/p113-rule-amend/rules_amend.json (+ sha256 を ledger p113-rule-amend に)
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p113_rule_amend.py
"""
import hashlib, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import p113_common as CM  # noqa: E402
from p113_rule import NSIM, DELTAS, SIGS  # noqa: E402

RULE = os.path.join(CM.EV, 'p113-rule', 'rules.json')
OUT = os.path.join(CM.EV, 'p113-rule-amend')
Z80 = 0.8416


def sim(se, sig, delta, harm_p, rule, seed=113):
    rng = np.random.default_rng(seed)
    e = rng.normal(0, se, NSIM)
    d0 = delta + e + rng.normal(0, sig, NSIM)
    d1 = delta + e + rng.normal(0, sig, NSIM)
    stop3a = d0 + 1.96 * se < 0.002
    m = (d0 + d1) / 2
    line = np.maximum(np.abs(d0 - d1), 0.004)
    if rule == 'amend':          # 案 1: 片側 80%、幅に seed の揺れ (推定) を込める
        w = np.sqrt(se ** 2 + (d0 - d1) ** 2 / 4)
        ok = (m >= line) & (m - Z80 * w > 0)
    elif rule == 'L2':           # 承認メモの表の値 (幅 = SE_A だけ、参考)
        ok = (m >= line) & (m - 0.84 * se > 0)
    elif rule == 'main_old':     # p113-rule の主 (95% 両側、参考)
        ok = (m >= line) & (m - 1.96 * se > 0)
    else:
        raise KeyError(rule)
    harm = rng.random(NSIM) < harm_p
    adopted = ~stop3a & ok & ~harm
    return dict(not_adopted=round(float(1 - adopted.mean()), 3), stop_s3a=round(float(stop3a.mean()), 3),
                main_fail=round(float((~stop3a & ~ok).mean()), 3), harm=round(float((~stop3a & ok & harm).mean()), 3))


def main():
    raw = open(RULE).read()
    base = json.loads(raw)
    se_a, harm_p = float(base['se_A']), float(base['harm_p'])
    assert se_a > 0 and 0 < harm_p < 0.2, (se_a, harm_p)
    tab = {r: {f'sig{s}': {f'd{d}': sim(se_a, s, d, harm_p, r) for d in DELTAS} for s in SIGS} for r in ('amend', 'L2', 'main_old')}
    amend = dict(
        prop='PROP-113', amends='p113-rule', amends_sha256=hashlib.sha256(raw.encode()).hexdigest(),
        registered='2026-10-30 段 1 の最初 (A の XS を作る前・XEnc の学習の前)',
        approval='10-30 ユーザー「PROP-113 は案1で進めてください」(承認メモ v2 の案 1 = 片側 80%)。CI の幅に seed の揺れを込めるのは司令の判断',
        main=('段 4、seed 0・1 の XS の平均: Δpost_A (base) の点 m ≥ max(|d0 − d1|, 0.004) (= max(2 × 床, 0.004)) かつ '
              '片側 80% の下端 m − 0.8416 × √(SE_A² + (d0 − d1)²/4) > 0 → adopted。SE_A = 2 本平均の XS の腕の Δpost_A の兄弟の塊の paired bootstrap SD (2,000 回)、'
              '(d0 − d1)²/4 = σ̂_s²/2 (σ̂_s = |d0 − d1|/√2)。d0・d1 は seed 0・1 の XS を単独で入れた Δpost_A (同じ再生・同じ分岐・λ)'),
        tie='主の点 ≥ 0.004 だが (a) か (b) に届かない → tie (done-info)、束ねない (p113-rule の曖昧な終わり方のまま)',
        unchanged=['S0', 'S0b', 'S0p', 'S3a', 'harm', 'novel', 'describe', 'c19 (ALL・λ 1)', 'encoder (end-to-end)', 'xs_agg', 'stop', 'fixed_after_A'],
        stop_lines_note=('段ごとの止める線は p113-rule のまま: S0 (段 2、acc_g の 95% CI 上端 < 0.70)・S0b (acc_g − acc_struct の上端 < 0.05)・'
                         'S0′ (地図で換算した Δ_A の上端 < +0.004)・S3a (段 3a、seed 0 の Δpost_A の 95% CI 上端 < +0.002、σ_s は seed 0 だけでは推定できないので SE_A のまま)。'
                         '止める線は全部 CI の上端で読む (効くものを閉じる側に寄せない)'),
        se_A_reg=se_a, harm_p=harm_p, z80=Z80,
        cumulative_not_adopted=tab,
        model='p113-rule と同じ (e ~ N(0, SE_A) 共通、s_k ~ N(0, σ_s)、4 万回、seed 113)。S0・S0′ は真の acc ≥ a_req で ≤ 0.05 を別に足す (表に含まない)')
    os.makedirs(OUT, exist_ok=True)
    s = json.dumps(amend, ensure_ascii=False, indent=1, sort_keys=True)
    open(os.path.join(OUT, 'rules_amend.json'), 'w').write(s)
    print('rules_amend_sha256', hashlib.sha256(s.encode()).hexdigest())
    for r in tab:
        print(r, {k: [v[f'd{d}']['not_adopted'] for d in DELTAS] for k, v in tab[r].items()})


if __name__ == '__main__':
    main()
