"""PROP-137 段 0 `p137-rule`: 値の前の登録 (どの腕の EV1・OOF・θ も見ない)。
規則・線・帯の条件・確率の表・θ の規則・切り替えの規則 S1〜S4・土台 (A′) と凍結の後に替えない決まり・sha の束を
experiments/evidence/p137-rule/rules.json に書く。確率の表は doc §3.1・§3.2・§3.6 の手計算を正規の式と Monte Carlo で作り直す。
Dataset を作る経路の数え上げ (論点 7 ②) も同じ evidence に置く。

起動: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p137/rule.py
"""
import hashlib
import json
import re
import subprocess
from pathlib import Path

import numpy as np
from scipy.stats import norm

WT = Path(__file__).resolve().parents[2]
EV = WT / 'experiments/evidence/p137-rule'
EV.mkdir(parents=True, exist_ok=True)
SEAL = WT / 'experiments/seal/p137_seal_registry.json'
KSEAL = json.loads((WT / 'experiments/evidence/p137-s0/k_seal.json').read_text())
KSPLIT = json.loads((WT / 'experiments/evidence/p137-s0/k_split.json').read_text())
KNOC = json.loads((WT / 'experiments/evidence/p137-gate0-pre/knoc_se_pre.json').read_text())


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def git(*a):
    return subprocess.check_output(['git', '-C', str(WT), *a], text=True).strip()


# ---------------------------------------------------------------- §3.2 帯の確率 (4 層を独立の正規、20 万回)
N_NP, N_UN = 241, 250
S_LAYER = dict(np=0.013, un=0.012, c2a=0.0075, c2b=0.006)  # [仮]、実測で p137-rule-s に
F_D = 0.10


def derived_s(s):
    c1 = np.hypot(N_NP * s['np'], N_UN * s['un']) / (N_NP + N_UN)
    dx = np.sqrt((0.2 * c1) ** 2 + (0.3 * s['c2a']) ** 2 + (0.3 * s['c2b']) ** 2)
    df = np.sqrt((F_D * s['np']) ** 2 + ((1 - F_D) / 2) ** 2 * (s['c2a'] ** 2 + s['c2b'] ** 2))
    return dict(dx=dx, df=df)


def band(est, s, ds):
    """est: dict of arrays (np・un・c2a・c2b)。上から順に当てる (§3.2)"""
    z = 1.96
    c1 = (N_NP * est['np'] + N_UN * est['un']) / (N_NP + N_UN)
    dx = 0.2 * c1 + 0.3 * est['c2a'] + 0.3 * est['c2b']
    df = F_D * est['np'] + (1 - F_D) * (est['c2a'] + est['c2b']) / 2
    out = np.full(len(dx), '区別できない', dtype=object)
    no = (est['np'] + z * s['np'] < 0) | (dx + z * ds['dx'] < 0) | (df + z * ds['df'] < 0)
    rev = (est['c2a'] + z * s['c2a'] < 0) | (est['c2b'] + z * s['c2b'] < 0) | (est['un'] + z * s['un'] < 0)
    yes = (est['np'] >= 0) & (df >= 0)
    out[yes] = '入れる向き'
    out[rev] = '見直し'
    out[no] = '入れない向き'
    return out, dx


SCEN = {  # 真の効き目 (np・un・c2a・c2b)
    'np +0.020、ほか 0': dict(np=0.020),
    'np +0.010、ほか 0 (期待)': dict(np=0.010),
    '全部 0': dict(),
    'np +0.010・C2b −0.010': dict(np=0.010, c2b=-0.010),
    'np +0.010・C2a と C2b −0.010': dict(np=0.010, c2a=-0.010, c2b=-0.010),
    'np −0.020、ほか 0': dict(np=-0.020),
    'np −0.050、ほか 0': dict(np=-0.050),
}
BANDS = ['入れる向き', '区別できない', '見直し', '入れない向き']


def band_table(s, n=200_000, seed=137, ds=None):
    rng = np.random.default_rng(seed)
    ds = derived_s(s) if ds is None else ds
    tab = {}
    for name, t in SCEN.items():
        est = {k: t.get(k, 0.0) + s[k] * rng.standard_normal(n) for k in s}
        b, _ = band(est, s, ds)
        tab[name] = {k: round(float((b == k).mean()), 3) for k in BANDS}
    return tab, {k: round(float(v), 5) for k, v in ds.items()}


# ---------------------------------------------------------------- §3.6 (2) LB の帯で見つけられる損 (手計算の形のまま、fc で作り直す)
LB_CENTER = 0.0004


def lb_detect(half):
    sd = half / 1.96
    lo = LB_CENTER - half
    return {f'{d:+.3f}': round(float(norm.cdf((lo - d) / sd)), 3) for d in (0, -0.010, -0.020, -0.030, -0.040, -0.050)}


# ---------------------------------------------------------------- §3.6 (3) 切り替えの規則が通る確率 (S1 × S2、S3 は入れない上側)
def switch_table(btab, half=0.027):
    sd = half / 1.96
    lo = LB_CENTER - half
    rows = {}
    for name, t in SCEN.items():
        if name == 'np +0.020、ほか 0':
            continue
        d_lb = F_D * t.get('np', 0) + (1 - F_D) * (t.get('c2a', 0) + t.get('c2b', 0)) / 2
        s2 = btab[name]['入れる向き'] + btab[name]['区別できない']
        s1 = 1 - norm.cdf((lo - d_lb) / sd)
        rows[name] = dict(S2=round(s2, 3), S1=round(float(s1), 3), switch_upper=round(float(s1 * s2), 3))
    for extra in (-0.020, -0.030, -0.050):
        s2 = btab['全部 0']['入れる向き'] + btab['全部 0']['区別できない']
        s1 = 1 - norm.cdf((lo - extra) / sd)
        rows[f'手元は全部 0・LB にだけ {extra:+.3f}'] = dict(S2=round(s2, 3), S1=round(float(s1), 3), switch_upper=round(float(s1 * s2), 3))
    return rows


# ---------------------------------------------------------------- 論点 7 ②: Dataset を作る経路の数え上げ
def dataset_paths():
    pat = r'kaggle datasets|dataset-metadata\.json|datasets (create|version)|lb_dataset'
    files = git('grep', '-l', '-E', pat, 'HEAD', '--', 'scripts', 'src').splitlines()
    rows = []
    for f in files:
        f = f.split(':', 1)[1]
        txt = (WT / f).read_text(errors='ignore')
        rows.append(dict(path=f, carries_lgbm_txt=bool(re.search(r'models/|_s\{|\.txt|lgb|lightgbm|booster', txt)),
                         calls_assert_exportable='assert_exportable' in txt))
    return rows


def main():
    btab, ds = band_table(S_LAYER)
    paths = dataset_paths()
    fork = git('merge-base', 'HEAD', 'prop/135-c2only')
    seal_sha = sha_file(SEAL)
    assert seal_sha == KSEAL['seal_registry_sha'], (seal_sha, KSEAL['seal_registry_sha'])
    assert KSEAL['excl_union']['n'] == 0 and not KSEAL['excl_union']['over_cap']
    assert all(v['any'] == 0 for v in KSEAL['guard_overlap'].values())
    assert KSEAL['h_np_key_overlap'] == {'h': 0, 'hx': 0}
    rules = dict(
        prop='PROP-137', id='p137-rule', stage='段 0 値の前の登録 (どの腕の EV1・OOF・θ・守りの値も見る前)',
        fork_sha_prop135=fork, branch_head_at_rule=git('rev-parse', 'HEAD'), main_infra_commit='703e36c3',
        seal=dict(seal_registry_sha=seal_sha, seal_registry_path=str(SEAL.relative_to(WT)),
                  np_keys_sha=KSPLIT['np_keys_sha'], split_sha=KSPLIT['split_sha'],
                  splits_used=KSPLIT['used_salts'], splits_rejected=KSPLIT['rejected_salts'],
                  excl_union=KSEAL['excl_union'], near_full=dict(n=KSEAL['near_full']['n'], sha=KSEAL['near_full']['sha'],
                                                                 by_layer0=KSEAL['near_full']['by_layer0'], recompute_s_needed=False),
                  guard_overlap=KSEAL['guard_overlap'], h_np_key_overlap=KSEAL['h_np_key_overlap'],
                  n_legacy_weights=KSEAL['n_legacy_weights'], weights_added_file='experiments/seal/p137_weights_added.jsonl',
                  negative_checks=9, tests='tests/test_casmi_roles_p137.py'),
        base=dict(
            frozen='A_prime', why='p137-rule の時点の δ の本線 = A′+守り (main の STATE で本線は C_a に替わっていない、133a・135 の LB 未着)',
            describe_other='NPX@C_a (記述。4 つの帯の条件と s の式は主と同じ、τ と確率の表は主の値を借りる [仮]、判定に使わない)',
            no_switch_after_freeze='凍結の後は段 1 の主の腕・線 (4a)・S2・帯の中心・LB の腕と相手を A′ のまま最後まで。submission-p137-rule の後はどんな理由でも替えない。'
                                   '凍結の後に 133a・135 の LB で本線が C_a に替わったら自動では切り替えず、両方の土台の帯で S2 と (4a) を満たすことを最低条件にユーザーへ諮る (論点 4 (c))',
            lb_partner=dict(A_prime='casmi26-p133a-src v2 (提出 ref 58180873)', C_a='casmi26-p135-src v2 (ref 58182634)',
                            not_partner='PROP-128 の δ+守り (旧の前段の δ)'),
        ),
        arms=dict(
            common='150 列・binary・単調制約・層の重み 0.25/0.375/0.375・seed 7,17,27,37,47,57,67,77・守りつきと守りなし。133 の fit_arms.py の器',
            A_prime='H 1,137 (133 とビット一致を K-agg で確かめる)',
            NPX='主。H + np の学習側の半分。割り r1,r2,r3,r4,r6 × 2 本 = C を 10 回 (r5 は K-split の assert で落ちた)',
            descriptive=['NPX_glp', 'NPX@nA′', 'NPX@C_a', 'R7', 'E180C1', 'CAP'],
            np_weight='np の 1 問いの重み = H の C1 の 1 問いと同じ、C1 の層の合計は 0.25 のまま。重みの値は探さない',
            trees_fold="早期停止は 133 の器 (5 割りの OOF)。np の行は sha256(salt 'p137-npx-fold' + 群の id) で群の単位に 5 割りへ。止める側 = その割りの H の問いと np の問いの両方。木の数は腕・C ごとに記録",
            np_rows='data/processed/p134/feat/ev1.parquet (up1、問いだけ外した型) の np の分子の行。正解の旗は casmi.metric の key で付け直す。候補 0 件・正解の行なしの問いを assert で数え、正解の行なし > 5% で止める',
            scoring='np は自分の半分を学んでいない側の C で。np 以外の EV1 は 2 本の RR の平均 (near は片側だけ)。外す集合 (両側に近い分子) は空 (sha 上)。割り 5 通りの平均を腕の値。まとめた C (8 seed の確率の平均で並べる) が主、seed の平均を併記',
            cross_only='交差の C は提出しない (保存名 *_crossonly_*・添え書き・sha を weights_added に。書き出しの入口が拒む)',
        ),
        theta_rule=dict(
            rule="133 の judge_arms.stage_guard: その C 自身の H の OOF (8 seed の確率と raw の平均) で engine 1 の元の 1 位が C の 2 位以下の問いの gap の分位から格子 0・q25・q50・q75・q90・∞、選ぶ半分の D_H 最大 (同点は小さい θ)、読む半分の D_H > 0 を確かめる",
            fallback='0 か ∞ が選ばれた・読む半分の D_H ≤ 0 → 土台の腕の θ (A′ 2.0115132073416913) を使い theta_fallback: true',
            np_rows='np の問いは θ の計算に入れない (OOF を H の行に絞って stage_guard に渡し、除いた np の行の数を assert で記録)。入れた θ は併記',
            judged_with='判定 (4 つの帯・線 (4a)(4b)・S2・S3・LB の帯の中心と SE) はこの規則の θ の値だけ。q50 固定の値は併記。規則が q50 以外を選んだ C の数を記録',
            theta_A_prime=2.0115132073416913,
        ),
        stage0=dict(
            K_agg='既定 = まとめた C で採点、seed の平均を併記。A′ を作り直して 133 の値と全桁一致。τ = A′ と NPX_r1 (2 本) を 16 seed (7..157 の 10 刻み) で学び、8/8 に 200 回分け、両側の対の差 (NPX_r1 − A′、まとめた C) の差の RMS / √2 (層・np のセル・D_EV1^x)',
            K_floor='A′ を H の問いの無作為な半分 (塊の単位、seed 乱数 5 通り) で作る対 × 5 → 差の RMS (D_EV1・C1・C2a・C2b・np・未使用・test 型のマス)。併記だけ、s にも門にも入れない',
            K_axis='EV1.C1 を test 型のマス 314 / それ以外 177 に分けて基準と全腕で併記。主の量は替えない',
            gate0=['(i) p137-gate0-pre の 4 つの数 (0/347/6/827) の再現', '(ii) 記録: 150 列のどれかが相対差 > 1e-6 で変わった分子の割合・C なしの並びと C の 1 位が替わった分子の割合 (層ごと)',
                   '(iii) 必須: 提出用の特徴の表の作り (頭の版・Q の net 数と step・照合の参照に問いの写し)。候補の集合が両側で違えば d は「複合の差」として記録し行を当てない',
                   '(iv) 写しの層 (c2) と写しの無い層 (c3+c4) の構成の表', '(v) 層ごとの塊の数'],
            K_skew=dict(quantity='d = G_sub − G_up1、G = C+守り − C なしの並び の MRR の差 (MM2-A の C1、A′、守りつきが主・守りなし併記)。主 = 写しの無い層 d_n (833)、d_w (347)・全体の d・対比 d_w − d_n を併記。CI = 塊の bootstrap ±1.96 s (τ は入れない)',
                        rows=[['測れない', '列が互換でない・候補の集合が対の両側で違う (gate 0 (iii))'], ['版の差が食う', 'd_n の上端 < 0'],
                              ['版の差は小さい', 'd_n の下端 > −0.010'], ['区別できない', '上のどれでもない']],
                        small_line=-0.010, h1='行なし。h1 と読む確率 0、h1 が真でも見つける確率 0。どの行でも 136 へ「h1 は手元で未検査」',
                        mb32='d を併記するだけ (SE ~0.035)', e180='読まない', prob=KNOC['kskew_version']),
            K_noc=dict(cond='論点 5 の 3 条件 ((i) 前段の学び直しなし (ii) GPU ≤ 8 h (iii) 再生の部品が EV1 の C2 を学んでいない) を満たすときだけ回す',
                       quantity='Δ_noc = δ+守り@up1 − α_d@EV1 (層と D_EV1、まとめた C、hi_s)',
                       rows=[['測れない', '3 条件を満たさない・identity が取れない'], ['再現する', 'D_EV1 の上端 < 0'], ['手元では C が得のまま', '下端 > 0'], ['区別できない', 'CI が 0 を含む']],
                       origin_line=0.020, origin_rule='136 の起点から C の手元の得を外すのは行に依らず Δ_noc の上端 < +0.020 のときだけ',
                       identity=['旧の組 (D3 の再生の値)', 'up1 の基準点 (EV1 の engine 1 の順・頭の順の保存の値)'],
                       s_prior=dict(s=0.010, s_upper=0.015), prob=KNOC['knoc_prob']),
        ),
        stage1=dict(
            main='NPX+守り − A′+守り の np のセル (割り 5 通りの平均、まとめた C)',
            s='√(SE_boot² + τ² + SD_split² / 5)。SE_boot = 塊の bootstrap、τ = K-agg、SD_split = 割り 5 通りの点の SD。K-floor は入れない。層の s も同じ式',
            ci='点 ± 1.96 s',
            bands=[['入れない向き', 'np のセルの上端 < 0、または D_EV1^x の上端 < 0、または D(f=0.10) の上端 < 0'],
                   ['見直し', 'C2a・C2b・未使用のセルのどれかの上端 < 0'],
                   ['入れる向き', 'np のセルの点 ≥ 0 かつ D(f=0.10) の点 ≥ 0。「推す」と書くのは np のセルの下端 > 0 のときだけ'],
                   ['区別できない', '上のどれでもない']],
            order='上から順に当てる',
            Df='D(f) = f × ΔC1 + (1 − f) × (ΔC2a + ΔC2b)/2、f ∈ {0.08,0.10,0.14,0.17,0.19}、ΔC1 = np のセル (主)・C1 全体 (併記)。倍率 1.3 は掛けない。f* を出す',
            verdict='NPX+守り − A′+守り の D_EV1^x を正典 §4.0 の語彙 (positive = CI が 0 を含まず点 ≥ tie 0.0022)。(m-out) の D_EV1 を併記',
            tie_line=0.0022,
            must_show=['層 C1・C2a・C2b', '源 (np/未使用、J-alt/補い)', 'C2 の in_msg 内外', 'test 型のマス', '参照の本数の帯', '守り 3 つ', '守りの上書きの数',
                       '木の数', '知名度の列の利得', '割りごとの値', 'K-floor の床', 'θ の規則が q50 以外を選んだ C の数'],
            descriptive_arms='帯にも verdict にも入れない。NPX@C_a だけは同じ 4 つの帯の条件で p137-base-switch に並べる',
            stage2_use='入れる向き・区別できない → LB へ、S2 を満たす / 見直しと D_EV1^x 以外の理由の入れない向き → 論点 11 (NP_full の学習と手元の線まで回し、Web GPU・提出は使わず諮る)、S2 を満たさない / D_EV1^x の上端 < 0 → 線 (4a) で LB に出さない',
            s_prior=S_LAYER, s_derived=ds, band_prob=btab,
        ),
        stage2=dict(
            NP_full='A′ の H 1,137 + np の 241 構造の問い全部。列・単調制約・層の重み・seed・木の数の決め方は NPX と同じ。np の 1 問いの重み = H の C1 の 1 問いと同じ (H の C1 は ~0.51 倍)。final=FinalTrain。OOF の np の行は oof_es_only (np のセルとして読まない)。決定性 = 2 回学んで木が一致',
            local_layers='NP_full+守り − A′+守り を np 以外の層 (未使用 250・C2a・C2b、near_full を両腕から外す) と (m-out) の D_EV1 で、まとめた C・hi_s。np のセルは採点しない (器が拒む)',
            tau='2-3 で NP_full を 16 seed で学び K-agg と同じ手順で NP_full − A′ の τ を層ごとに。測れなければ K-agg の NPX r1 − A′ の値を借りる',
            lines=[['1 規約', '外部資産の追加なし・internet off・≤ 9 h は smoke・作るコードは 133 の器 + 137 の包み'],
                   ['2 配線', 'NP_full の作り直しの決定性・text の重みを読み直した予測の一致・NB の byte の差が腕の文字列だけ・smoke の health と identity・候補 0 件や列の全ゼロ・np の問いで正解の行なし ≤ 5%・書き出しの入口の負の検査'],
                   ['3 リーク', 'NP_full の学習の問いと FC1 の重なり 0・np 以外の EV1 の構造を学んでいない・NP_full で np のセルと near_full を採点した値がどこにも無い'],
                   ['4 主の量がはっきり負', '(4a) 段 1 の A′ の腕の NPX+守り − A′+守り の D_EV1^x の上端 < 0、または (4b) NP_full+守り − A′+守り の (m-out) の D_EV1 (near_full を外す、s = √(SE_boot² + τ²)) の上端 < 0。層の個別の悪化・f*・tie では止めない']],
            lb_band=dict(script='scripts/p128_band.py の band(..., "main")', S1_variant='bands.<相手>.main.delta[0] (main の delta の下端)。併記の 3 変種は記録だけ',
                         pair='LB(NP_full+守り) − LB(A′+守り = casmi26-p133a-src v2)', material='lb_mix.py の 1 枚の表 (np と near_full の分子は交差の割り 5 通りの平均、ほかは NP_full − A′)。中心も SE もこの表から。NPX だけの表の中心は併記',
                         center_prior=LB_CENTER, half_prior=0.027, rho=0.35, order='段 1 の後に p137-rule-fc で置き直し、smoke の後に submission-p137-rule で固定してから push',
                         reading='帯の内か上 = 大きな損は LB に見えない (得とは読まない)。帯の下 = smoke と NB の identity を疑い司令へ、切り替えない',
                         detect_prob={'half_0.027': lb_detect(0.027), 'half_0.024': lb_detect(0.024)}),
            switch_rule=[['S1', 'lb_stage1: go かつ LB の対の差 ≥ 帯の下端 (main.delta[0])'],
                         ['S2', '段 1 の A′ の腕の帯が「入れる向き」か「区別できない」'],
                         ['S3', 'NP_full+守り − A′+守り の未使用・C2a・C2b (near_full を外す) のどれも上端 < 0 でない'],
                         ['S4', '正典 v3.1・封印の器の例外 2 つ・書き出しの共通の入口・負の検査 9 つが main に入り、交差の基準が main の正典 §4.0 の基準の表に載っている']],
            switch_prob=switch_table(btab),
            switch_record='p137-base-switch (司令が main の STATE に記録)',
        ),
        forecast_s33=dict(
            npx_np_guard=[0.010, -0.010, 0.030, 'assumed'], npx_np_noguard=[0.020, 0.0, 0.050, 'assumed'], npx_dx_guard=[0.001, -0.004, 0.006, 'calc'],
            npx_c2=[0.0, -0.010, 0.010, 'assumed'], dnoc=[0.03, -0.02, 0.08, 'assumed'], kskew_dn=[0.0, -0.010, 0.005, 'assumed'],
            kskew_contrast=[0.0, -0.020, 0.020, 'assumed'], np_full_layers=[0.0, -0.010, 0.010, 'assumed'], np_full_mout=[0.0, -0.006, 0.006, 'assumed'],
            p_stop_line4=0.05, lb_center=LB_CENTER, lb_band=[-0.027, 0.027],
        ),
        later_rows=['p137-rule-s-skew (gate 0 の後、K-skew の d を読む前。SE と確率の表だけ、塊の数から)', 'p137-rule-s-noc (K-noc を回すと決めた後)',
                    'p137-rule-s (段 1 の帯を当てる前。τ と割りの SD)', 'p137-rule-fc (133・135 の LB の後と段 1 の後)'],
        dataset_paths=dict(n=len(paths), n_lgbm=sum(r['carries_lgbm_txt'] for r in paths), n_via_entry=sum(r['calls_assert_exportable'] for r in paths),
                           file='dataset_paths.json',
                           reading='既存の経路は全部 p137 以前の物で入口 assert_exportable を通らない。重みは各 PROP の固定の dir (p128/c0・p133 c0 の arms 等) からだけ読み、p137 の dir は読まない。137 の段 2 の包み (135 の lb_dataset の写し) は各 txt で assert_exportable を呼ぶ形にする。136 の LB の器は未作成 (branch なし)'),
    )
    (EV / 'dataset_paths.json').write_text(json.dumps(paths, ensure_ascii=False, indent=1))
    (EV / 'rules.json').write_text(json.dumps(rules, ensure_ascii=False, indent=1))
    print(json.dumps(dict(seal=seal_sha[:12], fork=fork[:8], band=btab, ds=ds, switch=rules['stage2']['switch_prob'],
                          detect=rules['stage2']['lb_band']['detect_prob'], paths=rules['dataset_paths']), ensure_ascii=False, indent=1))
    print('rules.json sha', sha_file(EV / 'rules.json'))


def main_rule_s():
    """p137-rule-s: 段 1 の帯を当てる前に、実測の s (s1_s.json、点は無い) で帯の確率の表を作り直す。帯の条件・線は p137-rule のまま"""
    out = WT / 'experiments/evidence/p137-rule-s'
    out.mkdir(parents=True, exist_ok=True)
    pj = out / 'rule_s.json'
    assert not pj.exists(), pj
    sp = WT / 'experiments/evidence/p137-s0/s1_s.json'
    S = json.loads(sp.read_text())
    assert 'pt' not in json.dumps(S['s']).replace('"pt_', ''), 's1_s.json に点が入っている'
    sb = S['s_for_band']
    s = {k: sb[k] for k in ('np', 'un', 'c2a', 'c2b')}
    ds = dict(dx=sb['dx'], df=sb['df'])
    tab_m, _ = band_table(s, ds=ds)
    tab_d, ds_d = band_table(s)
    tab_p, ds_p = band_table(S_LAYER)
    res = dict(prop='PROP-137', id='p137-rule-s', stage='段 1 の帯を当てる前 (実測の s で確率の表を作り直す。帯の条件・線・s の式は p137-rule のまま)',
               s1_s_sha=sha_file(sp), rules_sha=sha_file(WT / 'experiments/evidence/p137-rule/rules.json'),
               s_measured=s, ds_measured=ds, ds_derived_indep=ds_d, s_prior=S_LAYER, ds_prior=ds_p,
               band_prob=tab_m, band_prob_derived_ds=tab_d, band_prob_prior=tab_p,
               reading='band_prob = 実測の層の s と、D_EV1^x・D(f=0.10) の実測の s (層を独立と置かない) で 4 層を独立の正規 20 万回。'
                       'band_prob_derived_ds は D_EV1^x・D(f) の s を層の s から独立と置いて作った版 (p137-rule と同じ作り)、band_prob_prior は p137-rule の表',
               theta_not_q50=S['theta_not_q50'])
    pj.write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(dict(s=s, ds=ds, ds_derived=ds_d, band=tab_m), ensure_ascii=False, indent=1))
    print('rule_s.json sha', sha_file(pj))


if __name__ == '__main__':
    import sys
    if '--rule-s' in sys.argv:
        main_rule_s()
    else:
        main()
