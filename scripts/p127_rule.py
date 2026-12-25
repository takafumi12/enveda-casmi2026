"""PROP-127 段 0 (.venv、CPU 数秒、学び直しなし): 規則 `p127-rule` を値を見る前に凍結する。

書くもの: 腕・まとめ方 (並べ s̄ = 8 seed の確率の平均、差 r̄ = 8 seed の raw の平均)・守りの式・θ の確かめの規則・parity の線・
帯の仮登録 (band0.json の起案の値) と登録し直しの規則・中心の感度の表 (C1 の重み × C2a の重み × ρ)・予期せぬの定義・
第 2 段の読み (2026-11-03 ユーザー決定、eval-protocol §4.2)・起案とレビュー反映の値 (band0.json・r1.json) の sha256。
PROP-125 の LB がまだ出ていないことを ledger で確かめて記録する (B5)。

出力: experiments/evidence/p127-rule/rules.json
  scripts/run_limited.sh --cores 1 .venv/bin/python scripts/p127_rule.py
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EV = os.path.join(ROOT, 'experiments/evidence/p127-rule')
BAND0 = os.path.join(ROOT, 'experiments/evidence/p127-band0/band0.json')
R1 = os.path.join(ROOT, 'experiments/evidence/p127-r1/r1.json')
LEDGER = os.path.join(ROOT, 'experiments/ledger.jsonl')
THETA = [0, 0.25, 0.5, 1.0, 2.0, 4.0, 'inf']


def sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def p125_lb_state():
    """ledger に PROP-125 の LB の行 (submission-p125*-lb) があるか"""
    rows = [json.loads(x) for x in open(LEDGER) if x.strip()]
    lb = [r['id'] for r in rows if r.get('prop') == 'PROP-125' and str(r['id']).startswith('submission-') and r['id'].endswith('-lb')]
    return dict(checked_at=dt.datetime.now().astimezone().isoformat(timespec='seconds'), p125_lb_rows=lb, p125_lb_seen=bool(lb),
                ledger_rows=len(rows))


def sens_grid(b0):
    """中心の感度の表 (R5): 層の重み (C1・C2a を振り、C3 = 0.2 固定、C2b = 0.8 − C1 − C2a) × ρ。
    層の Δ = (C − α_d の全分子) + (守り − C の読む半分)、C1 は C1_np (J の 2 panel の平均、α_d′ − v5 を引いた値)"""
    ca, gr = b0['parts']['C_minus_alpha_all'], b0['parts']['guard_minus_C_read']
    d = {k: ca[k] + gr[k] for k in ('C1_np', 'C2a', 'C2b')}
    out = {}
    for w1 in (0.1, 0.2, 0.3, 0.5):
        for w2a in (0.1, 0.2, 0.3):
            w2b = round(0.8 - w1 - w2a, 3)
            raw = w1 * d['C1_np'] + w2a * d['C2a'] + w2b * d['C2b']
            for rho in (0.1, 0.35, 0.6, 1.0):
                out[f'C1={w1}|C2a={w2a}|C2b={w2b}|rho={rho}'] = round(rho * raw, 5)
    return dict(layer_delta=d, grid=out, note='起案の値 (8 seed の RR の平均)。p127-c0 でまとめた C + 守りの値に置き換える (式は同じ)')


def main():
    b0 = json.load(open(BAND0)); r1 = json.load(open(R1))
    bb = b0['band_vs_alpha_d']
    st = p125_lb_state()
    assert not st['p125_lb_seen'], ('PROP-125 の LB が既に ledger にある。事実と時刻を記録して読みは変えない (論点 1)', st)
    R = dict(
        prop='PROP-127', id='p127-rule',
        frozen=dict(when=st['checked_at'], before=['β″_abs の学び直し (S0)', 'まとめた C + 守りの再生', 'θ の確かめ', 'PROP-125 の LB'],
                    p125_lb=st, note='第 2 段の読みを PROP-125 の LB より前に commit する (B5)。PROP-125 の LB が先に出た場合はその事実と時刻を書き、読みは変えない'),
        arm=dict(name='b2_abs (β″_abs)', feats='p123_fit.F_ABS (28 列、== p122_fit.F_ALLOW)', train='p123_fit.train(T, F_ABS, seed, 193)、T = p123_fit.h_table() の base の行 (h ∪ h_c1″)',
                 n_trees=193, seeds=[7, 17, 27, 37, 47, 57, 67, 77], num_threads=16,
                 inputs_sha='h.parquet・h_c1.parquet (featc) の sha_table を p123-s1 の H9 (sha.h・sha_h_c1pp) と照合、e1h.pkl は sha256 を記録',
                 save='LightGBM の text (Booster.save_model、num_iteration 全部) を data/processed/p127/c0/models/b2_abs_s<seed>.txt に。sha256 を c0.json に'),
        aggregate=dict(order_score='s̄ = 8 seed の Booster.predict (確率、objective binary) の算術平均 (PROP-125 c125.feat.predict_agg と同じ)',
                       gap_score='r̄ = 8 seed の Booster.predict(raw_score=True) の算術平均 (float64)',
                       why='θ = 1 は PROP-126 で seed ごとの raw の差で選んだ値なので守りの差は raw で、並べは PROP-125 の器と同じ確率で (設計レビュー B1)'),
        guard=dict(
            steps=['(1) smiles の無い行を除き、分子ごとに s̄ の降順・同点は A_a_rank の昇順 (安定ソート) で並べる',
                   '(2) metric key (mkey、無い行は "#"+key) で重複除去 (先の行を残す) → 切る前の並べた表 (pos 1..)',
                   '(3) e = 残った行のうち e1_rank == 1 の行で pos が最小の行 (行の旗で決め、key では決めない)',
                   '(4) w = pos 1 の行。θ > 0 で、e が在り pos(e) ≥ 2 かつ gap = r̄(w) − r̄(e) < θ なら e を 1 位へ (残りの順は保つ)',
                   '(5) 25 本に切る (fill_short は守りの後)'],
            theta=1.0,
            theta_zero='θ = 0 は守りなし (定義)。s̄ と r̄ は別の点なので gap < 0 (r̄ では e が上) の分子がありうる → 不等式 gap < 0 では発火させず、θ = 0 = off の identity (G0) を定義で保つ。'
                       'θ > 0 では gap < 0 の分子も発火する (式どおり)。gap < 0 の分子の数は記述 (seed ごとの点 (G-p126) では確率と raw が単調なので gap ≥ 0、差は出ない)',
            inf='θ = inf は e1 の 1 位を常に 1 位へ',
            package='src/c127/guard.py の ranked_table・guard・cut (NB と手元の再生の両方から呼ぶ。段 2 で Dataset casmi26-p127-c に同梱)',
            p126_equiv='seed ごとの (確率, raw) に掛け smiles の無い行を残す作り = p126_s0.per_lane の g_θ・gp_θ (G-p126)'),
        theta_check=dict(
            grid=THETA, halves='zlib.crc32(molecule_id) % 2 = 0 を選ぶ半分、1 を読む半分 (9 lane・J-c1np・J-c1x で同じ)',
            objective='まとめた C (s̄ で並べ r̄ で差) の守り − まとめた C (守りなし) の D3_tt = 0.2·C1_np + 0.3·C2a + 0.3·C2b、C1_np = (J-c1np + J-c1x)/2 (PROP-126 d と同じ形、分子の RR は 1 本の list の値)',
            argmax='選ぶ半分で D3_tt が最大の θ (同点は小さい θ)。「最大が θ = 0」= どの θ > 0 も θ = 0 (= 0) を厳密に上回らない',
            b_stop='(b) 読む半分の θ = 1 の (守り − まとめた C) の D3_tt ≤ 0、または選ぶ半分の最大が θ = 0 → θ を替えず LB の前に司令へ (腕を替えるかはユーザー)',
            a_note='(a) 選ぶ半分の最大が θ = 1 以外の正の点 → (b) が通る限り θ = 1 のまま進め、最大の θ と θ = 1 の差を記述 (R1)',
            fire='発火の割合 (手元の seed ごと 0.070・J-c1np 0.130) は記述だけ'),
        parity=dict(
            S0='学び直した重みの seed ごとの順位 (25 で切った r_c) = data/processed/p123/pred/ranks.pkl の (b2_abs, seed) を 9 lane・J-c1np・J-c1x の全分子で (不一致 0)。外れたら学び直しを正にして再生し直し差を記述して司令へ',
            G_p126='c127.guard を seed ごとの (確率, raw) に掛け (smiles の無い行を残す = p126 の作り)、11 lane・8 seed・θ 格子の全点で rows.parquet の g_θ (正解の位置、25 で切る)・gp_θ (発火) とビット一致。'
                   '外れた行は原因 (smiles の無い行・同点・その他) で数え、その他が 1 つでもあれば司令へ。別に「smiles の無い行を除く」作りとの差の分子 (e か w が smiles の無い行) を数え、0 でなければ数と RR の差を記録して司令へ',
            G0='手元: c127.guard(θ=0) = 守りなし (全分子の list の文字列一致)。2 関数 (ranked_table → cut) を続けた結果 = c125.order の出力は main に入った c125 で段 2 に確かめる (NB の中でも guard(θ=0) = off を assert)',
            identity_f='守り off の list = β″_abs のまとめた C の list (守りなし) を全分子 (段 1 (f))',
            G1_G4='段 3 (smoke): NB の list = 手元で同じまとめた C に同じ guard(θ=1) を掛けた list (6 lane 全分子の文字列一致)・発火の集合のビット一致・発火した分子の 1 位 = e・守りの前後で (分子, key) の集合と本数が同じ。G4 = 層の MRR の差は記述 (予測 |ΔD3| ≤ 0.003 [仮])',
            G5_tol='θ の境の分子: |gap − 1| ≤ tol、tol = 8 × (ULP(r̄(w)) + ULP(r̄(e))) (float64、np.spacing)。記述の幅 1e-9・1e-6・1e-3 も数える (Kaggle の CPU で特徴が float32 の ULP で動く分の目安)。'
                   'R4 (Kaggle の CPU と手元の list の文字列一致) でこの分子だけが食い違ったら配線の誤りとしない',
            inherited='S1〜S5・T・予算・M・R4′・R4 は PROP-125 §3.1 の線を main に入った版で引き継ぐ (段 2 で登録)'),
        forecast=dict(P1='S0 一致', P2='|まとめた C − seed の RR の平均| の D3 ≤ 0.005 (守りなし)', P3='選ぶ半分の最大は θ = 1 か 2、読む半分の守り − まとめた C の D3_tt > 0',
                      P4='発火の割合 全 lane 0.07〜0.10 / J-c1np 0.13〜0.18', P5='Δ1 (対 α_d NB) +0.010、帯 ±0.036 (LB 0.367〜0.439)', P6='対 v5 +0.012 (LB 0.411) 記述',
                      P7='hidden の T = PROP-125 の T + ~0 s', P8='hidden の発火の割合 0.05〜0.13 (記述)', marks='すべて [仮] / [計算 + 仮]'),
        band=dict(
            pair='Δ1 = LB(C の NB の β″_abs + 守り) − LB(α_d NB 0.393)',
            center='ρ × [(まとめた C − α_d の全分子 D3_tt) + (守り − まとめた C の読む半分 D3_tt)]、C1_np は v5_J−′ 相手から α_d′ − v5 (−0.0015) を引く、ρ = 0.35 (0.1〜0.6)',
            se='分子ごとの Δrr (守り込み − α_d、全分子) を層の重み (C1 0.2 (J-c1np と J-c1x を合わせた分布)・C2a 0.3・C2b 0.3・C3 0.2 (差 0)) で混ぜた SD と GL の揺れ 0.026 の二乗和 ÷ √124',
            tau='√(0.010² + (0.25·D3_tt_raw)² + (ρ·SE_ctr)²)、SE_ctr = √((0.3·SE_C2a)² + (0.3·SE_C2b)²)',
            half_width='√((1.96·SE)² + τ²)',
            provisional=dict(src='experiments/evidence/p127-band0/band0.json (8 seed の RR の平均)', center=bb['center'], se=bb['se'], tau=bb['tau'],
                             half_width=bb['half_width'], delta1=bb['delta1'], lb=bb['lb'], vs_v5_center=b0['center_vs_v5_desc']['center']),
            reregister=['段 1 の後 (p127-c0): まとめた C + 守りの再生 (smiles の無い行を除く NB の作り) で同じ式。仮の値を置き換える',
                        'smoke の後・push の前 (submission-p127-rule): PROP-125 §3.3 の規則 (C2 は NB の値、C1_np はまとめた C + 守りの J の再生、σ_GL と σ_T4 を書き分け、ρ・τ の式は変えない)',
                        'G0〜G3・S0〜S5 のどれかが通らなければ帯を作らず push しない'],
            desc=['対 v5 (別の SE、δ′ の本線 v5 0.399 を置き換える相手)', '対 PROP-125 の β′ の LB (中心 = ρ × 手元の (β″_abs + 守り − β′) の D3_tt、PROP-125 の終端待ち)',
                  'C2a の感度 (C2a を除く)', 'C1 を MM2-A で読む中心', '守り単独の中心と public の分子数'],
            sensitivity=sens_grid(b0),
            power=b0['power']),
        unexpected=dict(
            U1='hidden の失敗 (採点エラー・時間切れ・例外) → PROP-125 §3.4 U1 と同じ順 + 守りの assert (G3 型) の発火か。配線の誤りなら直して 1 回だけ出し直す',
            U2='push の前の不一致 (S0・G0〜G3・PROP-125 から引き継ぐ線・R4) → 作りの誤りとして直す。手元 ≠ 本番は予測の前提に照らし submission-p127-rule を登録し直してから push。直らなければ司令へ',
            U3='LB が帯の外 (対 α_d NB) → (1) 配線 (R4・版の取り違え) (2) PROP-125 の 2 本の LB と同じ側か (同じ側でも p127 の中心・ρ は変えない、R6) (3) 中心の感度の表で説明できる組の面 (点として読まない) (4) 守りでは説明しない (0.18 分子)',
            U5='hidden の発火の割合が 0.05〜0.13 の外 → 配線 (raw の尺度・まとめ方・重複除去の位置) を先に疑う。正しければ test の C1 の割合の弱い手がかりとして記述',
            null_rate='何も起きていなくても U3 に当たる率 0.04 [計算]'),
        stop=['S0 が学び直しで直らない (→ 司令)', 'G-p126 で原因「その他」の不一致が残る (→ 司令)', 'θ の確かめ (b) が外れる・選ぶ半分の最大が θ = 0 (→ 司令、腕はユーザー)',
              'G0〜G3 が直らない', 'PROP-125 の線 (T・予算・M) を超える', 'PROP-125 が U1 で直らない (→ 司令)'],
        stage2=dict(
            decision='2026-11-03 ユーザー決定 (eval-protocol §4.2 改訂): 最終 2 枠は LB のスコアを基本に選び、public への合わせすぎ (選択の罰・試行の数) 等のリスクを定性で評価して決める。'
                     '手元の層による拒否 (§4.1) と final-selection-policy の機械の規則は自動で外さず、定性の評価の材料',
            record='この PROP は stage2 を adopt/drop で閉じない。LB の値と下の材料を記録し `stage2: candidate` (最終選定 (12 月初め) の候補の材料) とする。'
                   '配線の失敗 (U1 が直らない・U2 が残る) のときだけ `stage2: drop(wiring)`',
            must_write=['J-c1np の層 (§4.1 の拒否の条件に当たる): まとめた C + 守り − v5_J−′ の読む半分と全分子の Δ と 95% CI (起案の seed 平均 −0.083 [−0.123, −0.043])・触った分子の数 (Δrr ≠ 0 の分子 = list が公式 key で変わった分子の下限)',
                        'f* (2 層、読む半分・全分子) の CI と test の C1 の割合の上側 0.19 (= 0.17 / (1 − q)) の比較、f*_test の格子 (f3 × r) の下端。r = 0 (C2a の得が伝わらない) の組で線を外れること',
                        '中心の 82% が C2a (32 分子) であること・C2a を除く中心',
                        'C1 を MM2-A で読む中心 (模擬は効き目の推定に使わない §4.1 との緊張)',
                        '試行の数: 同じ土台の C の版の LB は PROP-125 の 2 本と合わせて 3 本 (k = 1・等級 低、PROP-125 の 2 本は最終の候補にしない)',
                        'β′ (PROP-125) と β″_abs + 守りの最終の 25 本の重なり (段 1 (g)、PROP-125 の重みが main に入ってから)'],
            not_do=['LB 1 回の値だけで採らない', '3 本 (PROP-125 の 2 本 + 本 PROP) の LB の最良を選ぶ形にしない (第 2 段の読みは β″_abs + 守りだけで閉じる)',
                    '守りの採否は LB で決めない (手元の読む半分の θ の確かめで LB の前に固定)', 'LB を見た後にこの読みを替えない'],
            m4='「C は採るが守りは外す」の版を採るなら、その前に守り off で hidden を 1 回完走する',
            submission_rule='submission-p127-rule はこの読みに帯の確定と記述の帯を足すだけで、読みは変えない'),
        a_out='β″_abs の学習の表 h は p118 の a_out の A の列 (論点 10)。判定した腕と同じ物を出すので直さず記録だけ',
        registered=dict(band0=dict(path='experiments/evidence/p127-band0/band0.json', script='scripts/p127_band0.py', sha256=sha(BAND0)),
                        r1=dict(path='experiments/evidence/p127-r1/r1.json', script='scripts/p127_r1.py', sha256=sha(R1),
                                fstar_read=r1['res']['read']['fstar_dg']['two_layer|c1np|c2b'], c1_frac_hi=r1['def_gap']['c1_frac_hi'],
                                line_B_strictest=r1['line_B']['strictest'])),
    )
    os.makedirs(EV, exist_ok=True)
    json.dump(R, open(os.path.join(EV, 'rules.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    print('rules.json を書いた', st)
    print('感度の表 (例)', {k: v for k, v in R['band']['sensitivity']['grid'].items() if k.endswith('rho=0.35')})


if __name__ == '__main__':
    main()
