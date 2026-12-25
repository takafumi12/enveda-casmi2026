"""PROP-125 段 0 (.venv、CPU): 規則の凍結 → experiments/evidence/p125-rule/rules.json (上書き禁止)。
腕・まとめ方・NB の特徴の仕様・smoke の線・帯の仮登録 (起案の値を p122/p123 の分子ごとの表から計算し直す)・登録し直しの規則・
中心の感度の表 (C1 の重み 0.1〜0.5 × ρ 0.1〜1.0)・予期せぬの定義と調べる順・T・予算・M の線。LB・smoke・学び直しの値を見る前に書く。
usage: scripts/run_limited.sh --cores 1 .venv/bin/python scripts/p125_rule.py
"""
import json, os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
PR = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed')
EV = os.path.join(ROOT, 'experiments/evidence/p125-rule')
W_TT = {'C1': 0.2, 'C2a': 0.3, 'C2b': 0.3, 'C3': 0.2}
RHO, RHO_LO, RHO_HI = 0.35, 0.1, 0.6
N_LB = 124
SIG_GL = 0.026          # GLACIER の揺れの分子ごとの SD (PROP-121 と同じ)。登録し直しでは σ_T4 の上側の代理
TAU0 = 0.010            # 手元 → test の移り (PROP-121 と同じ)
TAU_PAIR = 0.005
ALPHA_D_PRIME_C1 = -0.0015   # jnp_c1 の α_d′ − v5 (p121-a0/alpha_prime.json)、対 α_d NB の C1 の補正
# np 型の C1 (腕 − v5_J−): (J-c1np d, J-c1x d, J-c1np の分子の SD, J-c1x の分子の SD)。β′ は β′_unw の代理 (p123-s0/pctl.json)、δ は p123-s1
J_DRAFT = {'c_rel': (-0.0897, -0.018, 0.0168 * np.sqrt(250), 0.0098 * np.sqrt(501)),
           'bp_allow': (-0.1239, -0.0204, 0.0184 * np.sqrt(250), 0.0098 * np.sqrt(501))}


def mix(ms, w=W_TT):
    """層ごとの (平均, SD) を層の重みで混ぜた分子の分布の (平均, SD)"""
    mu = sum(w[l] * ms[l][0] for l in w)
    v = sum(w[l] * (ms[l][1] ** 2 + ms[l][0] ** 2) for l in w) - mu ** 2
    return mu, float(np.sqrt(v))


def draft_band():
    a = pd.read_parquet(os.path.join(PR, 'p122/pred/per_mol.parquet'))
    b = pd.read_parquet(os.path.join(PR, 'p123/pred/per_mol.parquet'))[['lane', 'molecule_id', 'c_rel']]
    d = a.merge(b, on=['lane', 'molecule_id'])
    assert len(d) == len(a) == 3034
    d9 = d[d.lane != 'jnp_c1']
    out = {}
    for arm in ('bp_allow', 'c_rel'):
        x = d9.assign(dd=d9[arm] - d9['alpha_d'])
        g = x.groupby('layer').dd.agg(['mean', 'std', 'count'])
        j = J_DRAFT[arm]
        c1m = (j[0] + j[1]) / 2 - ALPHA_D_PRIME_C1
        c1s = float(np.sqrt((j[2] ** 2 + j[3] ** 2) / 2))
        ms = {'C1': (c1m, c1s), 'C2a': (g.loc['C2a', 'mean'], g.loc['C2a', 'std']), 'C2b': (g.loc['C2b', 'mean'], g.loc['C2b', 'std']), 'C3': (0.0, 0.0)}
        d3, sd = mix(ms)
        se = float(np.sqrt(sd ** 2 + SIG_GL ** 2) / np.sqrt(N_LB))
        se_l = {l: float(g.loc[l, 'std'] / np.sqrt(g.loc[l, 'count'])) for l in ('C2a', 'C2b')}
        se_ctr = float(np.sqrt((0.3 * se_l['C2a']) ** 2 + (0.3 * se_l['C2b']) ** 2))
        tau = float(np.sqrt(TAU0 ** 2 + ((RHO_HI - RHO_LO) / 2 * d3) ** 2 + (RHO * se_ctr) ** 2))
        hw = float(np.sqrt((1.96 * se) ** 2 + tau ** 2))
        ctr = RHO * d3
        out[arm] = dict(C1_np=c1m, C1_np_sd=c1s, G_C2a=float(g.loc['C2a', 'mean']), G_C2b=float(g.loc['C2b', 'mean']),
                        moved={l: float((x[x.layer == l].dd.abs() > 1e-9).mean()) for l in ('C1', 'C2a', 'C2b')},
                        D3_tt=float(d3), mix_sd=sd, SE=se, SE_C2=se_l, SE_ctr=se_ctr, tau=tau, center=float(ctr), halfwidth=hw,
                        band_delta=[float(ctr - hw), float(ctr + hw)], band_lb=[float(0.393 + ctr - hw), float(0.393 + ctr + hw)],
                        sens={f'C1w={w:.1f}': {f'rho={r:.2f}': round(r * (w * c1m + (0.8 - w) / 2 * (ms['C2a'][0] + ms['C2b'][0])), 4)
                                                 for r in (0.1, 0.2, 0.35, 0.5, 0.6, 0.8, 1.0)} for w in (0.1, 0.2, 0.3, 0.4, 0.5)})
    # 2 本の差 (δ − β′): 9 lane だけ (C1 は MM2-A 型) の分子ごとの差 + GL の揺れ (上側)。段 1 (b) で np 型の C1 を混ぜて登録し直す (R3)
    x = d9.assign(dd=d9.c_rel - d9.bp_allow)
    g = x.groupby('layer').dd.agg(['mean', 'std'])
    mu = sum(W_TT[l] * g.loc[l, 'mean'] for l in ('C1', 'C2a', 'C2b'))
    v = sum(W_TT[l] * (g.loc[l, 'std'] ** 2 + g.loc[l, 'mean'] ** 2) for l in ('C1', 'C2a', 'C2b')) - mu ** 2
    se_p = float(np.sqrt(v + SIG_GL ** 2) / np.sqrt(N_LB))
    ctr_p = RHO * (out['c_rel']['D3_tt'] - out['bp_allow']['D3_tt'])
    hw_p = float(np.sqrt((1.96 * se_p) ** 2 + TAU_PAIR ** 2))
    out['pair_d_minus_bp'] = dict(center=float(ctr_p), SE_pair=se_p, tau_pair=TAU_PAIR, halfwidth=hw_p, band=[float(ctr_p - hw_p), float(ctr_p + hw_p)],
                                  note='SE_pair は 9 lane (C1 = MM2-A 型) の起案の値。段 1 (b) で J-c1np・J-c1x の分子ごとの δ − β′ の SD を C1 に混ぜて登録し直す')
    return out


def main():
    os.makedirs(EV, exist_ok=True)
    p = os.path.join(EV, 'rules.json')
    assert not os.path.exists(p), 'rules.json は凍結済み (上書きしない)'
    band = draft_band()
    R = dict(
        prop='PROP-125', stage='p125-rule', frozen_before='学び直し (S0)・まとめた C の再生・K1〜K5・NB・smoke・LB の値を見る前',
        doc='docs/proposals/PROP-125-cblb.md §2〜3',
        arms=dict(
            bp_allow=dict(name='β′ (PROP-122 の主 β′_allow)', fit='scripts/p122_fit.py の h_table("h_c1p")・weights(r=0.5, wband=True)・train',
                          feats='F_ALLOW = A_FEATS(14) + F_HP(3) + F_GLICE(6) + F_PATH(5) = 28 列 (rel なし)', n_trees=195,
                          train_queries='h ∪ h_c1′ (C1 250・C2a 654・C2b 239)、行の重みは帯の重み (p122/gate0_w.parquet) つき',
                          ranks_saved='data/processed/p122/pred/ranks.pkl の (bp_allow, seed)'),
            c_rel=dict(name='δ (PROP-123 の主 C_rel)', fit='scripts/p123_fit.py の h_table()・weights・train (prm は mono に lib_r を足したもの)',
                       feats='F_REL 20 列 (p123_fit.rel で分子の中の相対を作る、fz_r は作らない)', n_trees=175,
                       train_queries='h ∪ h_c1″ (C1・C2a 654・C2b 239)、帯の重みなし',
                       ranks_saved='data/processed/p123/pred/ranks.pkl の (c_rel, seed)'),
            seeds=[7, 17, 27, 37, 47, 57, 67, 77],
            lgbm='p117-rule の lgbm (binary、deterministic・force_row_wise、num_threads = CASMI_MAX_WORKERS = 16 = 当時の p122-s1・p123-s1 の run_limited --cores 16)',
            save='lightgbm の text (Booster.save_model)、data/processed/p125/c0/models/<arm>_s<seed>.txt。sha256 を Dataset の MANIFEST と NB に固定',
        ),
        S0=dict(rule='学び直した重み (text から読み直したもの) の seed ごとの順位 = 保存の ranks.pkl (β′: 9 lane (a_out の表 = p120/feat) と j_c1np、'
                     'δ: 9 lane (A′ 差し替え) と j_c1np・j_c1x) の全分子・全 seed で一致。読み直した重みの点 = 学んだ直後の点 (|差| = 0)',
                inputs='学習の入力 (p120/feat/h.parquet・p122/featc/h_c1.parquet・p123/featc/h_c1.parquet・e1h の pkl・gate0_w.parquet・p118 a_out) の '
                       'mtime が当時の run (p122/pred/ranks.pkl・p123/pred/ranks.pkl) より前か、p122-s1・p123-s1 の H9 の sha と一致するかを記録',
                miss='一致しなければ学び直した重みを正にして判定の値を再生し直し、差を記述して司令へ (判定の読み替えはしない、論点 5)'),
        aggregate=dict(
            rule='まとめた C = 8 seed の重みの点 (Booster.predict の既定の出力 = 確率) の算術平均で並べる。並べ方は判定の再生と同じ p120_fit.ranks '
                 '(点の降順、同点は A_a_rank の昇順、次に表の順 (stable)、metric key (mkey、無ければ "#" + key) の重複除去、上位 25)',
            note='起案の「同点は表の順」は判定の器 (A_a_rank の昇順が先) に揃えると明記 (設計の言い換え、値を見る前)',
            replay='まとめた C を 9 lane (2 腕とも A′ 差し替え = p123_fit.aprime_swap、jnp_c1 は元から A′)・J-c1np・J-c1x (a_out、p123-s1 と同じ) で再生 → '
                   '層ごとの MRR・D3 (腕 − v5)・C1_np (J の腕 − v5_J−)。β′ の J − v5_J− を直接測る (起案は β′_unw の代理)。まとめた C − seed の RR 平均の D3 は記述 (P2)',
            short_set='集合の重複除去後が 25 本未満の分子 (6 lane で ≤ 0.5%): C の list の後ろに α_d NB の list を順に足し、metric key の重複を除いて 25 本まで。'
                      '集合の中の順位は変わらないので、判定の再生 (集合の中の正解の順位) と同じ値になる。再生の器 (S2) も同じ規則で埋める',
            cannot_build='A を作れない分子 (α_d NB が v5 の list のままにした分子) と C の表が空の分子は α_d NB の list のまま (数と理由を記録)',
        ),
        nb_features=dict(
            spec='p120_feat.build と同じ式 (A の 14 列・A_a・A_a_rank・A_a_gap / GL・ICE・frag は同じ分子式の群 (分子 × formula、集合の中) で有限 ≥ 2 本の z と降順の順位、'
                 'frag_gap = 点 − 分子の最大 / e1 = 窓の上位 60 の ranker の生の点・窓の順位・生の点 − 窓の最大 / PC = pass 2 の上位 25 の pc_z = S − 0.25·知名度・pc_rank)。'
                 'δ は p123_fit.rel を分子の中で掛ける。突き合わせは casmi.metric の metric_key (NB では α_d NB と同じ前計算の key 列)',
            glice_apply='適用分子 = α_d NB の c12・c19 で GL (ICE) の有限の点が 1 本以上付いた分子 (判定の 9 lane の lane_saved の app_gl・app_ice と同じ定義: v5 の run で点が付いた分子)。'
                        '適用分子の集合の全候補のうち点が無い (分子, key) にだけ足す。適用分子でない分子には足さない (判定の欠けの型をそのまま再現)。'
                        'K2 で 6 lane の判定の featc と適用分子・欠けの型が一致するかを数え、合わなければ実装せず司令へ',
            frag='GL も有限の ICE も無い分子だけ (NB cell 29 と同じ)、集合の全候補',
            K='K1 e1_raw / K2 GL/ICE の適用分子と欠けの型 / K3 frag / K4 pc_z・pc_rank / K5 A の 14 列・A_a。どれかが判定の特徴と違う形になるなら実装せず司令へ',
        ),
        smoke=dict(
            lanes6=['mb32', 'jnp_c1', 'e180_400', 'rest_0', 'rest_1', 'rest_2'],
            S1='NB の C の表と再生の特徴の表 (p120/feat・p122/p123 の featc、A′) の列ごとの差。行と (分子, key) が一致。A の列・e1・PC・順位の列は dtype の許容 '
               '(float32 ≤ 4 ULP・float64 相対 1e-12・int/bool はビット一致)。GL/ICE/frag の欠けの型 ((分子, key) ごとの GL の有無・有限の ICE の有無・frag の有無) と '
               '適用分子の集合はビット一致 (外れたら司令)。GL/ICE/frag の値の差は batch の揺れとして記述',
            S2='NB の C の表を再生の器 (scripts の c125 の手元の経路) に入れた最終 25 本 = NB の両腕の list (6 lane、全分子で文字列一致)',
            S3='NB − 再生 (保存の点) の層ごとの MRR の差 (記述、予測 |ΔD3| ≤ 0.003 [仮])。超えたら登録し直しに NB の値を使う',
            S4='P125_ARM=off の submission = α_d NB の submission (visible・mb32、全分子で文字列一致)',
            S5='fault: 重みの sha を壊した Dataset で assert が発火、LOADED に casmi26-p125-c',
            T='hidden の見込み = PROP-121 の式 (4.5 h × (T_nb − T_A) / T_v5 + T_A × k_cpu) + 新 cell の秒 (CPU 部分 × k_cpu 1.92、GPU 部分 × T4 比 3.15) ≤ 7.5 h。超えたら push しない',
            budget='GL/ICE/GL2 の経過 (足しを含む、e180_400 の nbrun) × T4 の比 ≤ 各予算の 0.5 (GL 4,000 s・ICE 5,400 s・GL2 1,200 s)',
            M='cgroup の peak: 新 cell の増え ≤ 6 GB かつ全体 ≤ 24 GB',
            R4_prime='CPU の src 版 1 (GPU の前): Kaggle の CPU の上で保存した C の表 (visible) に重み 16 本で推論 → 手元と比較 (点は dtype の許容、list は文字列一致)、同じ入力で 2 回走らせ run の間で同じ値か',
            R4='Web の各版: 重みの sha・lightgbm の版・visible の submission と C の表を Web の入力で手元の同じ子に入れた再計算と比較。2 kernel の照合: visible の上流 (z・A の集合・GL/ICE の点) と腕 b の list が '
               '2 kernel でビット一致か。一致しなければその差 (visible の分子ごとの差を n 124 に換算) を τ_pair に足して submission-p125-rule を LB の前に登録し直す',
        ),
        health_cell=dict(
            wiring='(定義で決まる、値で揺れない) 重みの sha 16 本と c125 の sha・hidden で P125_ARM ∈ {bp_allow, c_rel}・C の特徴の列に全欠け / 全ゼロが無い・最終の list が空の分子 0・本物の例外 0',
            distribution='(hidden の 400 分子で誤発火しうる) GL/ICE の足しの被覆・C の点が分子の中で全部同じ値の分子の割合・GL/ICE/GL2 の経過 / 予算。'
                         '線 = max(6 lane の nbrun の最大値, 6 lane の合算の割合 p の n = 400 の二項の 99.9% 上端 p + 3.29·√(p(1−p)/400)) (割合の型)、'
                         '経過 / 予算は 0.8 (PROP-121 と同じ)。値は smoke の 1 巡目 (6 lane) から p125-smoke に由来の表つきで書いて NB に焼き、'
                         '焼いた後の NB (= 提出物) で visible・e180_400・fault を回し直して S2・S4・S5 と線の誤発火なしを確かめる',
            order='記録してから assert',
        ),
        band_draft=dict(
            pair='Δ1 = LB(C の NB の腕) − LB(α_d NB 0.393)、同じ public 124 分子・同じ Web の T4・同じ上流',
            center='ρ × D3_tt、D3_tt = 0.2·C1_np + 0.3·G_C2a + 0.3·G_C2b (腕 − α_d)、C1_np = (J-c1np + J-c1x)/2 の腕 − v5_J− から α_d′ の −0.0015 を引く、ρ = 0.35 [仮]',
            SE='test 型の層の重みで混ぜた分子ごとの Δrr の SD と σ (0.026) の二乗和 ÷ √124',
            tau='√(0.010² + (0.25·D3_tt)² + (ρ·SE_ctr)²)、SE_ctr = √((0.3·SE_C2a)² + (0.3·SE_C2b)²)',
            band='中心 ± √((1.96·SE)² + τ²)',
            values=band,
            reference_v5='対 v5 (0.399) の帯は記述 (同じ式、相手だけ替える)。予期せぬの判定は主の相手 (α_d NB) だけ',
        ),
        band_reregister=dict(
            when='smoke の後・push の前 (submission-p125-rule)。S0〜S5 のどれかが通らなければ帯を作らず push しない',
            C2='まとめた C の NB の値: 6 lane の NB の両腕 − 同じ nbrun の α_d の list (NB は置き換えの前の α_d の submission も保存する。同じ run なので GL の揺れを含まない差)。'
               'C2a = mb32、C2b = 9 lane の C2b の分子 (rest_0〜2・e180_400 の層の列で)。MM2-A は NB が無いので記述',
            C1='まとめた C の J の再生 (β′ も直接、段 1 (b))',
            SE='同じ分子ごとの差で作り直す。揺れは σ_GL (手元の GPU の GLACIER の batch の揺れ = NB の分子ごとの差に含まれる → 足さない) と σ_T4 '
               '(Web の T4 の z の違い = 手元に無い → 0.026 [仮] を二乗和で足す) に書き分ける',
            pair='SE_pair を J-c1np・J-c1x の分子ごとの δ − β′ の SD を C1 に混ぜて作り直す (R3)。R4 の 2 kernel の照合で上流が一致しなければ τ_pair に足す (B1)',
            fixed='ρ・τ の式・層の重みは変えない',
        ),
        unexpected=dict(
            U1=dict(what='hidden の失敗 (採点エラー・時間切れ・例外)', judge='Kaggle の状態',
                    order=['エラーの型 (Notebook Threw Exception / Timeout)', 'hidden だけで効く assert (分布型) の一覧と e180_400 の nbrun での余裕', '時間の内訳 (k_cpu・新 cell の秒)',
                           '配線の誤りなら直して 1 回だけ出し直す (提出枠は司令とユーザー)']),
            U2=dict(what='push の前の不一致 (S0〜S5・T・予算・M・R4)', judge='smoke の線',
                    order=['作りの誤りとして直す', '手元 ≠ 本番の項目は予測の前提 (中心・SE・揺れ) に照らし、触るなら submission-p125-rule を登録し直してから push', '直らなければ push せず司令へ']),
            U3=dict(what='腕の LB が帯の外 (対 α_d NB)', judge='band (確定は submission-p125-rule)',
                    order=['配線: R4 の再確認 (Web の visible の C の表 = 手元の再計算、版の取り違え)',
                           '共通か腕だけか: 2 本とも同じ側で差が帯の内 → C に共通の原因、差も帯の外 → U4 へ',
                           '中心の感度の表で LB を説明できる (C1 の重み, ρ) の組の集合 (曲線) を示す。点として読まない (未知数 ≥ 2)',
                           'PROP-124 に渡すのは「C 全体の test への伝わりの印」まで。np の向きは U3 からは言わない']),
            U4=dict(what='2 本の差 (δ − β′) が帯の外', judge='pair band',
                    order=['配線 (U3 と同じ)', '向きを手元の 2 つの C1 と照らす: δ が上 = np 型の C1 の側、β′ が上 = MM2-A 型の C1 か C2b の側 (1 本の弱い印)',
                           '2 本で最終の 25 本が違う分子の割合 (6 lane) と差が何分子分か。記述だけで採否は変えない']),
            false_alarm='何も起きていなくても外れる率 [計算]: 各帯 0.04〜0.05、3 つのどれか ≤ 0.12',
            power='各腕: 真のずれ −0.016 → 0.12・−0.024 → 0.22・−0.040 → 0.53・−0.064 → 0.91。差: −0.008 → 0.19・−0.016 → 0.62・−0.024 → 0.94',
        ),
        verdict=dict(wiring='2 本とも hidden で完走し U2 が残らない → adopted-info (C のセルと casmi26-p125-c を以後の C の版の土台にする、LB の値に依らない)。U1 が直らない → info',
                     lb_value='U3・U4 の有無を記録 (verdict の語は変えない)。β′・δ の採否・最終の候補は変えない。帯の内でも C の支持の根拠に使い回さない',
                     final_selection='最終の候補にしない・final-selection-policy の k に数えない。再提出は配線の誤りと採点エラーのときだけ',
                     lb_exception='「LB は positive のみ」の例外は 11-03 のユーザー決定 (PROP-121 論点 10 と同じ扱い)'),
        stop=['S0 が学び直しで直らない (→ 司令)', 'K1〜K5 で判定の特徴と同じ形が作れない (→ 実装せず司令)', 'S1〜S5 が直らない', 'T > 7.5 h', '予算・M の線を超える'],
        predictions={'P1': 'S0 一致 [仮]', 'P2': '|まとめた C − seed の RR 平均 (D3)| ≤ 0.005 [仮]', 'P3': 'NB で足す GL ~3,700〜6,000・ICE ~4,200〜7,000 行 (400 分子) [仮]',
                     'P4': 'hidden の T 5.8〜6.2 h [推]', 'P5': f"Δ1 β′ {band['bp_allow']['center']:+.4f} ± {band['bp_allow']['halfwidth']:.4f} / δ {band['c_rel']['center']:+.4f} ± {band['c_rel']['halfwidth']:.4f} [計算 + 仮]",
                     'P6': '対 v5 (記述) β′ +0.009 / δ +0.010 [計算 + 仮]', 'P7': f"LB(δ) − LB(β′) {band['pair_d_minus_bp']['center']:+.4f} ± {band['pair_d_minus_bp']['halfwidth']:.4f} [計算 + 仮]"},
        kernels=dict(src=['casmi26-p125b-src (P125_ARM 既定 bp_allow)', 'casmi26-p125d-src (P125_ARM 既定 c_rel)'], dataset='casmi26-p125-c (共有、新)',
                     untouched='casmi26-p121-a・casmi26-p121-src・v5 の kernel と Dataset は版を上げない'),
        b2_note='学習の A は p118 a_out (24 問いは正解の骨格の PC entry 経由)、本番は A′。判定した C と同じ物を出すため学習は直さず記録だけ (論点 9)',
    )
    json.dump(R, open(p, 'w'), indent=1, ensure_ascii=False, default=float)
    print(json.dumps({k: (v['center'], v['halfwidth'], v.get('band_lb')) for k, v in band.items()}, ensure_ascii=False, default=float))


if __name__ == '__main__':
    main()
