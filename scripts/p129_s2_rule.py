"""PROP-129 段 4 の規則の凍結 (p129-rule2)。p129_s2.py --stage freeze から呼ぶ。D の panel の点 (9 lane・J・tims300) を見る前に書く。
中身は §3.7 (承認メモ 11-05 の段 4) と司令の中継 (11-06、lib_nspec の幅の層別) の固定。上書き禁止。"""
import json, os, time

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
EVR = os.path.join(ROOT, 'experiments', 'evidence', 'p129-rule2')


def stage_freeze():
    import p129_s2 as S
    from scipy.stats import norm
    p = os.path.join(EVR, 'rules.json')
    assert not os.path.exists(p), 'rules.json は書き済み (上書きしない)'
    TR = json.load(open(os.path.join(EVR, 'trees.json')))
    BU = json.load(open(os.path.join(S.EVS, 'build.json')))
    I0 = json.load(open(os.path.join(S.EVS, 'i0.json')))
    assert I0['pass'], 'i0 が通っていない'
    S1 = json.load(open(os.path.join(ROOT, 'experiments/evidence/p129-s1/s1.json')))
    ba = S1['contrasts']['deltaLR-delta']['D3']
    # 予測の登録し直し ([[reregister-forecast-between-stages]]): D − C ≈ B − A ± 0.015 (交互作用 0) [仮]
    mu, half = float(ba['d']), 0.015
    s_assumed = (0.010, 0.0093)

    def rowp(m, s):
        r1 = float(1 - norm.cdf((max(0.004, 1.96 * s) - m) / s)); r3 = float(norm.cdf((-1.96 * s - m) / s))
        return dict(row1=round(r1, 3), row2=round(1 - r1 - r3, 3), row3=round(r3, 3))
    R = dict(
        prop='PROP-129', id='p129-rule2', frozen_at=time.strftime('%Y-%m-%dT%H:%M:%S'),
        note='D (束_J) の panel の点を見る前に凍結。上書き禁止。H ∪ J の OOF (trees.json) と表の identity (i0.json) は見た',
        source=dict(p130=('130 の学習の問い・割り・除外は data/processed/p130/fit/oof.pkl の sel[delta_J]・sel[delta_Ja] と q/split.parquet '
                          '(p130-rule の d_handoff)。C (δ_J) と δ_Ja は 130 の保存の seed ごとの順位 (p130/pred/ranks.pkl の rk) を読む (学び直さない)。'
                          'C の model は p130/c0/models の sha256 を features.json と照合済み、組み直した表で δ_J の seed 7 を学び直すと 9 lane の raw の差 0.0 (i0)'),
                    p130_rule_read='p130-rule・p130-s1 の値は 130 の branch の台帳から読んだ (main に入るのは 130 を閉じた後)'),
        arms={a: dict(sel_130=c, feats='δ の 150 列 + RELX 主 10 列 (段 2 の束と同じ列・単調・ハイパラ・lambdarank の器)', obj='lambdarank',
                      n_trees=TR['arms'][a]['n_trees'], theta_grid=TR['arms'][a]['theta_grid'], queries=BU['sel'][a]['queries'],
                      by_src=BU['sel'][a]['by_src'], n_rows=BU['sel'][a]['n_rows']) for a, c in S.ARMS.items()},
        cells=dict(A='δ (段 2 の保存、p129/pred/delta)', B='束 = deltaLR (段 2 の保存、p129/pred/deltaLR)', C='δ_J (130 の rk[("delta_J", seed)])',
                   D='束_J = deltaLR_J (この段)', Da='束_Ja = deltaLR_Ja (記述)', Ca='δ_Ja (130 の rk[("delta_Ja", seed)]、記述)'),
        score=dict(
            same_as='p129-rule の score (seed ごとの RR を 8 seed 平均・並べは点の降順 → A_a_rank 昇順 → 行の順の安定ソート・(分子, metric key) の重複除去・25 位まで、'
                    'D3・SE_boot (層ごとの塊の paired bootstrap 2,000 回)・τ・s・CI・D3_x2a・MB32 の 1 分子抜き・J の分子の bootstrap)。'
                    '順位の目的の seed ごとの並べは raw の順 (分子の中の標準化は順を変えない)',
            identity=('C の順位は 130 の rk を使い、9 lane の RR の 8 seed 平均が p130/pred/s1_per_mol.parquet の delta_J と一致を assert。'
                      'A・B は段 2 の s1_per_mol と一致を assert。届かない分子は守りなしの 4 マスで RR 0 を assert'),
            D3_tt_prime='0.2·J-c1np + 0.3·G_C2a + 0.3·G_C2b (C1 = J-c1np だけ。J-c1x は C・D で学習内なので 4 マスの比較に使わない、2 巡目 B3)',
            H_oof=('H の OOF は H の割りが 4 マスで同じ (crc32(cid) % 5)。読むのは別の割りに J の兄弟 (Tc ≥ 0.7) が居ない H の問い '
                   '(split.parquet の jsib07 = False、H 1,143 のうち 1,015。§3.7 の「166」は p130-g0b の use の H 1,032 分子の数で、学習の問いの上では 128)。'
                   'D・C は H ∪ J の OOF (D = trees の oof、C = p130/fit/oof.pkl)、B・A は H だけの OOF (p129/oof・p128/fit/oof.pkl)。層ごとの MRR@25 の差、問いの bootstrap + τ'),
            I_dev='(D − C の tims300) − (D − C の MM2-A の同じ 300 分子)、分子の対の bootstrap + τ (130 と同じ定義)。tims300 と MM2-A の対は正解の metric key で結ぶ',
            lib_nspec=('司令の中継 (11-06、PROP-130 考察レビュー R6): 分子ごとに正解の行の e1__lib_nspec (log1p の参照の数) の幅 ≤ 2.40 / 2.40〜3.5 / > 3.5 '
                       '(表に正解の行が無い分子は「届かない」、NaN は「欠け」) で D − C・B − A・D − B (守りなし、seed 平均の RR の差) を '
                       'MM2-A の C1・jnp_c1・J-c1np・C2a・C2b ごとに分子の数と差と分子の bootstrap の CI で並べる。記述 (行を変えない)'),
            nvalid_src='有効な族の数 (0〜3) の分布を H / J-alt / J-e180 / J-c1x の学習の問いで (build.json の nvalid_by_src、値の前に記録済み)',
            K0a='jnp_c1 の P(C2) を H ∪ J の学習の問いの集約で 150 列と 150 + RELX 10 列で (pc2.json、層の重みあり・なし)。+0.03 以内なら「RELX は層の目印を増やしていない」(記述)'),
        verdict=dict(
            main='D − C の D3 (9 lane、8 seed、塊の paired bootstrap + τ)。この PROP の verdict (B − A、段 2) は書き換えない。p129-s2 の行として別に記録',
            rows={'1': '点 ≥ +0.004 かつ下端 > 0 → positive (local)', '3': '上端 < 0 → rejected (local)', '2': '他 → tie (local)'},
            next_candidate='D を次の候補にするのは D − C の CI の下端 > 0 のときだけ (PROP-130 論点 11 (ii))',
            selection_note='D − C には列を選ぶのに使っていない panel が無い (10 列は 9 lane で選んだ・J-c1x は C・D で学習内) → D − C の読みは選択の楽観を含みうる (論点 11 (iii))',
            beside='D3_x2a・MB32 の 1 分子抜き・層別 (MM2-A の C1 / jnp_c1 / C2a / C2b)・M9 の遷移 (C → D の正解の順位 {1,2,3,4〜25,外})・C の届く分子の MRR・lib_nspec の幅の層別'),
        contrasts=dict(
            main='D − C',
            interaction='I = (D − C) − (B − A)。I の CI で読む (s は単純効果の ~2 倍)。下端 > 0 → 「少ないデータがモデルの改善を縛っていた見込み」、0 を含めば「区別できない」と書く。B − A と D − C の行の違いからは読まない',
            D_minus_B='D − B (同じ束、学習の問いだけが違う = 束の上のデータの効き)。J の兄弟なしの層 (lane_jsib.parquet の jsib07 = False の分子) と全分子を並べる',
            D_minus_A='D − A (J の兄弟なしの層と全分子、記述)',
            j_stage='束_Ja − δ_Ja (J-e180 抜き、データの量と J-e180 の偏りを分ける、記述) を D − C の隣に。束_J − 束_Ja も',
            sub=['D3_tt′', 'J-c1np (= jnp_c1 と同じ 250 分子、1 つに数える)', 'H の OOF (兄弟なし)', 'I_dev', 'J-c1x (学習内、記述だけ)', 'J-np (c2、記述)']),
        guard=dict(grid='D は trees.json の θ の格子 (H ∪ J の OOF、0 を含む)。C の θ は 130 の選んだ q50 (1.88996、LB の実物)',
                   select='選ぶ半分 (p128 の half_of = 正解の metric key の crc32 % 2 = 0) の (D + 守り(θ) − D) の D3_tt′ が最大の θ (同点は小さい θ)',
                   read='読む半分で D + 守り − C + 守り の D3・D3_tt′・C1・jnp_c1・J-c1np。第 2 段の材料・LB の帯の中心はこの D3_tt′ の上 (2 巡目 B3)'),
        lb=dict(rule=('第 1 段の 4 つ: (1) 規約 (2) 配線 (i0・identity・健全性) (3) リーク (4) D (+守り) − 同じ土台の LB の腕 (+守り) の D3 の上端 < 0 で止める。'
                      '相手は同じ土台の LB の実物: 130 の LB (δ_J+守り、submission-p130-rule) があればそれ、無ければ δ 系。帯の中心は D3_tt′ の上 (ρ 0.35 (0.1〜0.6))、'
                      '幅 ± √(SE² + τ²) (SE は 25 本が変わる分子の割合から n 124)'),
                owner='D の LB はこの PROP が持つ (NB = 130 の NB + RELX のセル・D の重み、Web GPU 1 本・提出 1 枠)。出すかの判断と提出はユーザー・司令',
                not_auto='LB に進めるかは上の規則の結果を司令に返す。この段では NB を作らない (範囲は p129-s2 の記録まで)'),
        forecast=dict(
            D_minus_C=dict(d=round(mu, 4), lo=round(mu - half, 4), hi=round(mu + half, 4), basis='B − A の実測 (p129-s1: −0.009 [−0.027, +0.009]) ± 0.015 (交互作用 0) [仮]'),
            C_minus_A_130='p130-s1: −0.0028 [−0.0179, +0.0122] (δ_J − δ の D3、行 2)',
            B_minus_A_129=dict(d=ba['d'], lo=ba['lo'], hi=ba['hi']),
            rows_prob={f's{s}': rowp(mu, s) for s in s_assumed},
            layer_view=('段 2 の B − A の損は LRANK の C1 で e1 が構造を学習に含む panel (jnp_c1・MM2-A) だけ。J の問いを足しても lambdarank の C1 の損の機序 (e1 の点への寄りが弱まる) '
                        'は変わらない見込み → D − C の C1 (MM2-A・jnp_c1) は負、C2b は正、J-c1np ≈ 0 [仮]'),
            lambdarank_valid_q='D の lambdarank の有効な問い (群に正解と不正解が両方ある問い) は score で層別に数える (J の問いは全部 集合に正解あり、build.json の q_with_truth = n_q)'),
        not_in_scope='4 群・f*・NB・smoke・LB は p129-s2 の結果と司令の判断の後 (この段は判定の記録まで)',
    )
    FT = S.FT
    FT.jdump(p, R, overwrite=False)
