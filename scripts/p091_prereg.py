"""PROP-091 p091-prereg: 規則 R0s・判定の線・LB の予測・段 1 の一致の線・commit の被覆の比べ方を、NB のコードより先に固定する。
再生の GL2 の被覆 (a ≠ b を条件にしない、c19 の上位 10 本のうち GL2 の点が有限な率) もここで数えて登録する (commit の比べる相手)。
出力: experiments/evidence/p091-prereg/rules.json (sha256 は ledger p091-prereg に)
"""
import json, math, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
NI = os.path.join(ROOT, 'data/processed/next-ideas')
FUN = os.path.join(ROOT, 'data/processed/arch_funnel/p086_rank')
OUT = os.path.join(ROOT, 'experiments/evidence/p091-prereg')
sys.path.insert(0, NI)
from ni_keys import load_gl1, load_gl2, PANELS  # noqa: E402
import pandas as pd  # noqa: E402

cov = {}
for p in PANELS:
    L = pd.read_parquet(os.path.join(FUN, p, 'lists.parquet'))
    c19 = {m: [x for x in s.split(';') if x and x != 'CCO'] for m, s in zip(L[L.variant == 'c19'].molecule_id.astype(str), L[L.variant == 'c19'].smiles)}
    per = pd.read_parquet(os.path.join(FUN, p, 'per.parquet'))
    G1, G2 = load_gl1(p), load_gl2(p)
    n = k = nm = 0
    for m, mh in zip(per.molecule_id.astype(str), per.has_mh):
        g1 = {c: v for c, v in (G1.get(m) or {}).items() if v is not None}
        if not (mh and g1 and len(c19[m]) >= 2):
            continue
        nm += 1
        g2 = G2.get(m) or {}
        for c in c19[m][:10]:
            n += 1
            v = g2.get(c)
            k += int(v is not None and math.isfinite(v))
    cov[p] = dict(n_mol=nm, n_cand=n, n_scored=k, rate=round(k / max(n, 1), 4))
R = {
    'prop': 'PROP-091', 'date': '2026-10-20', 'approved': 'ユーザー 2026-10-20 (承認メモ (非公開の文書)、推奨のまま)',
    'rule': {
        'name': 'R0s (= data/processed/next-ideas/ni_count.py の R0_sameform)',
        'a': '融合の前の 1 位 = cell 29 (fuse2) が v4 として読む submission.csv の各行の最初の SMILES (CCO を除く)',
        'b': '今の 1 位 = rank2 の健全性セルが書いた submission.csv の各行の最初の SMILES',
        'fire_if': 'key(a) is not None かつ key(a) != key(b) かつ a・b が parse でき中性化した分子式 (_neu62) が等しい かつ GL(a) > GL(b)',
        'gl': 'a・b 両方に GL2 (cell 35 の GL2_SCORES[mid]) の有限な点があれば GL2、無ければ両方に GL1 (gl_of(mid)) があれば GL1、どちらも無ければ発火しない。点は SMILES で引き、無ければ key が同じ最初の有限な点',
        'new_list': '[a] + [t for t in 今の list if key(t) != key(a)]、25 本で切る',
        'key': 'metric_identity (cell 29、公式 key + 重原子組成) = rank2 の _p68_key',
        'place': 'rank2 の健全性セル (submission.csv を書く) の後・stereo 除去の前。v4 の 1 位の記録セルは cell 29 の直前',
        'not_in_grid': 'R1・Q・w の格子は出さない (PROP §3.2・U1・U7)',
    },
    'lb': {
        'regime': 'attack-lb 型 (ii)、土台 casmi26-p086-src LB 0.456', 'delta1': 'LB(p091-src) − 0.456',
        'adopt': 'Δ1 ≥ +0.003 → 本線に採用', 'hold': '−0.003 < Δ1 < +0.003 → 採用しない、終盤の束の材料に残す',
        'reject': 'Δ1 ≤ −0.003 → 棄却', 'resubmit': 'なし',
        'forecast': dict(center=0.0046, band95=0.021, se=0.0034, tau=0.01, pass_prob_tau=0.56, pass_prob_se=0.68,
                         range_transfer_0p1_0p6=[0.0015, 0.0093], sibless_center=0.0034, pess_loss_center=0.0019, source='assumed',
                         basis='D 中心 (0.40) +0.0154 (G = e_adj 0.0557、L 対称・中心 −0.0114) × 伝わり 0.3 (根拠 PROP-086 予測 +0.0018 → 実測 +0.002)、ledger p091-prep-review'),
        'selection_risk': dict(grade='中', k=1, k_eff=4, public_pairs=0, kind='自前 (型 (ii))',
                               local_layers='E180 +0.0183 / E180 兄弟なし +0.015 [+0.010, +0.021] (触った 30) / MB116 −0.0043 (触った 1) / MB116 非ペプチド 0 (触った 0、損は構造上見えない) / J-np 測れない'),
    },
    'stage1': {
        'parity': 'NB の新 B のセルの文字列 (p91_arb) を再生の list (r2 = rank2 の後・stereo 除去の前、v4、GL1・GL2 の保存物) に当て、全 1,688 分子で ni_count の R0s と (i) 発火の有無 (ii) 発火した分子の正解の順位 (r_new) (iii) 発火しない分子の list 不変 が一致',
        'smoke': 'hidden の分岐 (IS_RERUN True、全 1,688) と commit の分岐 (IS_RERUN False、12 分子) で新 A・B・C を exec。health の assert (h1・h2・h5) が通り、submission.csv が書かれる',
        'fault': '(f1) p91_arb を壊す (発火で list を変えない) → h1 で落ち submission.csv が無い (f2) GL2・GL1 が空 → 発火 0 で health は通る (h3・h4 は記録だけ) (f3) v4 の 1 位の記録が空 → h2 で落ちる',
        'time': 'hidden の分岐の新 B・C の秒数を記録 (+0.1 h 以内)',
    },
    'health': {
        'assert_commit_and_hidden': ['h1 合成の陽性対照 (同式・GL が a を上 → 動く / b を上 → 動かない / 式違い → 動かない / GL2 が欠けて GL1 で動く)',
                                     'h2 数の会計 (行数 = 各理由の和、発火数 = 記録した list の数、key で引いた件数を含む、v4 の 1 位の記録 > 0)',
                                     'h5 出力 (25 本以下・行の key 重複なし・molecule_id の並びが入力と同じ・発火した行の 1 位が a)'],
        'record_only': ['h3 被覆 (a ≠ b・同式・GL が走った分子で a・b 両方に点がある率)', "h3' a ≠ b を条件にしない GL2 の被覆 (P62 n_scored / n_cand)", 'h4 発火率 (発火 ÷ GL1 の点がある分子)'],
    },
    'commit_check_R6ii': {
        'what': "commit (可視 12 分子) の h3' = P62['n_scored'] / P62['n_cand']",
        'compare_to': {'p086_commit_web (p086-u7-web、同じ可視 12 分子・同じ上流)': 1.0, 'replay_saved_gl2 (PCL の候補は欠け)': cov},
        'rule': "h3' ≥ 0.95 なら予測はそのまま。< 0.95 なら D の得と損を h3' 倍して予測 (中心・通過確率) を登録し直してから LB",
    },
}
os.makedirs(OUT, exist_ok=True)
json.dump(R, open(os.path.join(OUT, 'rules.json'), 'w'), indent=1, ensure_ascii=False)
print(json.dumps(cov))
