"""PROP-146 段 1-1 `p146-rule`: 値の前の登録 (NPX5・NPUX5 のどの腕の EV1・OOF・θ も見ない)。
土台 (143・145 の採否の後に δ_R(NPf)+守り のままと決まった、11-14)・K5-split の salt と fold の sha・封印の台帳の sha・
土台の C の作りの sha (列と単調制約、測る C = fit_k の FA.feats_mono = NB の features.json を assert)・読む規則 §3.1〜§3.2・
θ の規則・採点の規則 §2.3・予言 (i)〜(iv)・見込み §3.4・確率の表 §3.3 (正規の式で作り直す) を
experiments/evidence/p146-rule/rules.json に書く。

起動: PYTHONPATH=<wt>/src scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p146/rule.py
"""
import hashlib, json, os, subprocess, sys
from pathlib import Path

import numpy as np
from scipy.stats import norm

WT = Path(__file__).resolve().parents[2]
MAIN = Path(os.path.realpath(WT / 'data'))
EV = WT / 'experiments/evidence/p146-rule'
OUTJ = EV / 'rules.json'
assert not OUTJ.exists(), f'{OUTJ} は書き済み (上書きしない)'
sys.path.insert(0, str(WT / 'src'))
from casmi import roles as R  # noqa: E402

assert R._ledger_row(R.SEAL_RULE_ID_P146) is None, 'p146-rule は登録済み'
assert os.environ.get('CASMI_P146_PRE_RULE') != '1'


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def sha_obj(o):
    return hashlib.sha256(json.dumps(o, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def git(*a):
    return subprocess.check_output(['git', '-C', str(WT), *a], text=True).strip()


# ---------------------------------------------------------------- 土台の C の作り
COLS = json.loads((WT / 'experiments/evidence/p136-rule-s3/columns.json').read_text())
NBF = json.loads((MAIN / 'processed/kaggle_assets/casmi26-p136d-c/casmi26-p136d-c/features.json').read_text())
assert NBF['feats'] == COLS['features'] and len(COLS['features']) == 155, '土台の NB の列が columns.json と違う'
sys.path.insert(0, str(WT / 'scripts/p136')); os.environ['P136XR_VAR'] = 'R'
import fit_xr as XR  # noqa: E402
feats, mv = XR.FX.FA.feats_mono()
assert list(feats) == COLS['features'], '測る C (fit_k → fit_xr R) の列が土台の columns.json と違う'
mono = [int(x) for x in mv]
recipe = dict(features=list(feats), mono=mono)
RECIPE_SHA = sha_obj(recipe)
base = dict(name='δ_R(NPf)+守り (PROP-136 S3-6)', nb='casmi26-p136d-src v2', lb=0.401, dataset='casmi26-p136d-c',
            nb_arm=NBF['arm'], nb_n_trees=NBF['n_trees'], nb_seeds=NBF['seeds'], theta=NBF['theta'], theta_label=NBF['theta_label'],
            columns_json_sha=sha_file(WT / 'experiments/evidence/p136-rule-s3/columns.json'), recipe_sha=RECIPE_SHA,
            recipe_def='sha256(json.dumps({features: 155 列の順, mono: 単調制約}, sort_keys)) — 測る C と NB の C の両方で同じ式',
            nb_feats_equal=True, fit_k_feats_equal=True,
            decided='11-14: PROP-143・145 とも done-info、本番の C の作りは δ_R (R) のまま (fit_k の BASE=R、追加なし)')

# ---------------------------------------------------------------- 割りと台帳
REG = WT / 'experiments/seal/p146_seal_registry.json'
reg = json.loads(REG.read_text())
K5P = MAIN / 'processed/p146/k5_split.parquet'
K5S = MAIN / 'processed/p146/k5_seal_sets.json'
k5ev = json.loads((WT / 'experiments/evidence/p146-s0/k5_split.json').read_text())
split = dict(salts=['p146-u5-r1', 'p146-u5-r2'], k=5, fold_sha=reg['fold_sha'], cross_splits=reg['cross_splits'],
             final_trains=reg['final_trains'], universe='p146-491', universe_sha=reg['universe_sha'],
             seal_registry_sha=sha_file(REG), k5_split_parquet_sha=sha_file(K5P), k5_seal_sets_sha=sha_file(K5S),
             es_fold_rule=reg['es_fold_rule'], rejected_salts=reg['salt_table']['rejected'])
assert split['seal_registry_sha'].startswith('ac997196')

# ---------------------------------------------------------------- 腕・採点・θ・読み
arms = dict(
    NPX5='H 1,137 + np の fold k 以外 (相手)', NPUX5='H 1,137 + np の fold k 以外 + 未使用の fold k 以外 (主)',
    names=[f'{a}_r{r}_f{f}' for a in ('NPX5', 'NPUX5') for r in (1, 2) for f in range(5)], seeds='SEEDS8 (7..77)、まとめた C (8 本の確率・raw の平均)',
    oof='H の OOF (5 割りの早期停止の割り、θ 用)。np・未使用の OOF は oof_es_only の印 (採点に渡さない)',
    trial_moved='段 1-0 の試し NPX5_r1_f0 (CASMI_P146_PRE_RULE=1、台帳に無い重み) の出力は pre_rule/ へ退避し、作り直す')
scoring = dict(
    c1_491='その分子を採点側に持つ fold の C (割りごとに 1 本) の RR を 2 割りで平均。near (台帳の割りの学習側全部で数えた k5_seal_sets) の分子はその C で採点しない',
    c2_guards='C2a・C2b・守り 3 つは各割りの 5 本の RR の平均を 2 割りで平均',
    pair='両腕で同じ fold・同じ分子・同じ C の位置で対にする', near_full='j_alt 3 (137 と同じ、採点から外す)',
    weights='登録の後の重みは register_weight_p146 (cross_only) で 146 の追記の台帳に')
theta = dict(rule='137 の stage_guard の規則: H の OOF の gap の格子 0・q25・q50・q75・q90・∞ から選ぶ半分で選び読む半分で読む (fit_x.theta_of)。腕・本ごと',
             partner='土台の engine 1 (R_m の窓、s3_guard_rm.set_partner(E1W_R))',
             align='選んだ分位が両腕で違ったら、そろえた変種 (q50 固定) を併記 (guard-overwrite-count-per-arm)')
read = dict(
    main='D_EV1^x = 0.2·C1 + 0.3·C2a + 0.3·C2b の paired 差 (NPUX5+守り − NPX5+守り)、C1 = 491 の交差の値',
    s='√(se² + τ² + SD_rep²/2)', se='bootstrap 2,000 回、層ごとに独立に引いて足す (C1 は K5 の群、C2 は roles の塊)',
    tau='137 の kagg (p137-s0/kagg.json の tau.on、16 seed を 8/8 に 200 回) を借り、床 0.0011 を下限に',
    sd_rep='2 割りの差の SD (自由度 1)、下限 0.0011 (p136-s3-4 の割りの SD)', tie_line=0.0022,
    verdict='positive = hi_s の 95% CI が 0 を含まず点 ≥ 0.0022 / tie / rejected (上端 < 0) / invalid (配線の破綻)',
    describe=['層 (np・未使用・C2a・C2b)', '未使用の test 型 73 / test でない側 177', 'test 型 314', '参照の本数の帯 (≤10 / 11〜100 / >100)', 'D_C2',
              '遠い帯 D_far と specificity', '守り 3 つ', '上書きの数 (両腕)', '割りごとの値', 'まとめた C と seed の平均の差', '予言 (i)〜(iv)'],
    no_effect_wording='|点| < 0.0022 は「判別できない」と書く (「効かない」と書かない)')
rules = dict(
    invalid='配線の破綻 (identity・封印の器・候補 0 件・特徴の全ゼロ) → invalid、直して測り直す',
    lb_stage1=dict(stop='D_EV1^x の hi_s の上端 < 0 (正典 §4.2 の (4)) → LB に出さず done (rejected)', go='それ以外は LB へ進む (段 2 は別の承認)'),
    switch=dict(
        S1='LB の対 (NPU_full 版 − 土台の版) が帯の下端以上 (3 桁の丸めの全部で)',
        S2='D_EV1^x の点 ≥ 0 ∧ np のセルの hi_s の上端 ≥ 0 ∧ test 型 314 の点 ≥ 0 (論点 4 の (a)、ユーザー承認 11-13) ∧ 測った C の作りの sha = 土台の C の作りの sha = NB の C の作りの sha',
        S3='NPU_full+守り − 土台の C+守り の C2a・C2b の hi_s の上端 ≥ 0 (p146-s2)',
        S4='正典 v3.2・Data Registry・roles の器と正と負の検査が main に入る (wt_merge の後に司令が確かめる)'),
    remeasure='測った後に土台の C の作りが替わったら段 1-1 を新しい土台で測り直す (諮らずに、12-01 まで)')
predictions = {
    '(i) 得の出どころ': '未使用のセルの点 > 0、参照 11〜100 の帯と test でない側 177 で大きい',
    '(ii) test への経路': '参照 ≤ 10 の帯と未使用の test 型 73 の点 ≥ 0 (外れたら「得は test に無い型の分」と書き、LB の見込みは test 型の側から)',
    '(iii) 配線と副作用': 'np のセルの差は ±床の内、C2a・C2b も ±床の内、守りの上書きの数 (C の 1 位が正解 ∧ 発火) は両腕で ±3 の内',
    '(iv) 水準': 'NPX5 の np のセルの水準 ≥ 137 の NPX@R の水準 − 床 (外れたら k 割りの配線を疑う)'}
forecast = {
    'unused': dict(pt=0.020, lo=0.0, hi=0.032, cap=0.064), 'unused_test73': dict(pt=0.005, lo=-0.010, hi=0.015, cap=0.032),
    'unused_nontest177': dict(pt=0.026, cap=0.077), 'np': dict(pt=0.0, lo=-0.010, hi=0.010), 'test314': dict(pt=0.001, lo=-0.008, hi=0.008),
    'C2a': dict(pt=0.0, note='±床'), 'C2b': dict(pt=0.0, note='±床'), 'D_EV1x': dict(pt=0.002, lo=-0.002, hi=0.004, cap=0.0065),
    'lb_pair': dict(pt=0.0003, lo=0.0, hi=0.001, band='~±0.02 (LB では読めない)'), 'hidden_time': '+0 (C の重みだけ)', 'source': '仮 (doc §3.4)'}


# ---------------------------------------------------------------- §3.3 確率の表 (正規近似で作り直す)
def p_ge0(mu, s):
    return float(norm.sf(-mu / s))


single = {}
for mu in (-0.002, 0.0, 0.002, 0.004):
    single[f'{mu:+.3f}'] = dict(pt_ge0={str(s): round(p_ge0(mu, s), 3) for s in (0.0025, 0.003, 0.0035)},
                                stop={str(s): round(float(norm.cdf((-1.96 * s - mu) / s)), 3) for s in (0.0025, 0.003, 0.0035)},
                                positive={str(s): round(float(norm.sf((max(1.96 * s, 0.0022) - mu) / s)), 3) for s in (0.0025, 0.003, 0.0035)})
S_D, S_NP, S_T = 0.003, 0.013, 0.010
PASS13 = 0.975 * 0.95
scen = {'(i) 型の目印': (0.0016, -0.012, -0.015), '(ii) 全部 0': (0.0, 0.0, 0.0), '(iii) 見込みどおり': (0.0015, 0.001, 0.0)}
scen_tab = {}
for nm, (d, t, n) in scen.items():
    base_ = p_ge0(d, S_D) * float(norm.sf((-n - 1.96 * S_NP) / S_NP))  # 点 ≥ 0 ∧ np の上端 ≥ 0
    scen_tab[nm] = dict(D=d, test314=t, np=n, now=round(base_ * PASS13, 2), a=round(base_ * p_ge0(t, S_T) * PASS13, 2),
                        b=round(base_ * float(norm.sf((-t - 1.96 * S_T) / S_T)) * PASS13, 2))

out = dict(prop='PROP-146', id='p146-rule', stage='段 1-1 の値の前の登録', fork_sha=git('rev-parse', 'HEAD'), base=base, split=split,
           arms=arms, scoring=scoring, theta=theta, read=read, rules=rules, predictions=predictions, forecast=forecast,
           prob=dict(single=single, scenarios=scen_tab, s=dict(D=S_D, np=S_NP, test314=S_T), s1_s3_pass=PASS13,
                     note='doc §3.3 の手計算 (独立の近似) を作り直した。D と test 型は np を通じて正に相関するので結合は近似'),
           ledger_row_preexisting=False)
EV.mkdir(parents=True, exist_ok=True)
OUTJ.write_text(json.dumps(out, indent=1, ensure_ascii=False))
print(json.dumps(dict(rules_sha=sha_file(OUTJ), recipe_sha=RECIPE_SHA, seal=split['seal_registry_sha'], scen=scen_tab,
                      single={k: v['pt_ge0'] for k, v in single.items()}), ensure_ascii=False))
