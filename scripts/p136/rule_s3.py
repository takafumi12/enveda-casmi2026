"""PROP-136 S3-0: 段 3 の規則 p136-rule-s3 を値の前に凍結する (§2.6・§3.1・論点 5 の「切り替えたとき」の列)。
p136-rule の規則は変えず、段 3 の数 (対の s・誤って止まる確率・相手の版・列の一覧・e1_version の sha・m14) を置き直す。
読むのは 137 の保存の評価 (p137-s0/s1_s.json の θ・p137-s1/s1.json の割りごとの値) と部品の sha だけ。R_m の窓・列は 1 つも開かない。
  scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p136/rule_s3.py
"""
import hashlib, json, math, os
from statistics import pstdev, stdev

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PR = os.path.realpath(os.path.join(ROOT, 'data/processed'))
P = os.path.join(PR, 'p136')
EV = os.path.join(ROOT, 'experiments/evidence/p136-rule-s3')
os.makedirs(EV, exist_ok=True)


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def phi(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


# ---- 列 155 の凍結 (δ_O の 150 + 元素 5、元素の名は R の engine.py の列 el_* に e1__ を付けた物)
fr = json.load(open(os.path.join(ROOT, 'experiments/evidence/p134-base/fit_rule.json')))
f150 = list(fr['features'])
assert len(f150) == 150 and len(set(f150)) == 150
EL = ['e1__el_c', 'e1__el_n', 'e1__el_o', 'e1__el_sum', 'e1__el_rank']
eng = open(os.path.join(ROOT, 'scripts/p136/ahmed/v1fe_code_casmi/engine.py')).read()
for c in EL:
    assert f"'{c[4:]}'" in eng, ('R の engine に元素の列が無い', c)
    assert c not in f150, ('元素の列が既に 150 に在る', c)
cols = f150 + EL
mono150 = dict(zip(f150, fr['mono']))
json.dump(dict(prop='PROP-136', id='p136-rule-s3', n=len(cols), features=cols, element_cols=EL,
               mono={**mono150, **{c: 0 for c in EL}}, mono_note='150 列は p134-base/fit_rule.json の mono のまま、元素 5 列は制約なし (0) [仮]',
               src='experiments/evidence/p134-base/fit_rule.json の features + R の engine.py の el_*'),
          open(os.path.join(EV, 'columns.json'), 'w'), ensure_ascii=False, indent=1)

# ---- e1_version の sha の集合
RM = {'bank_A_m': 'fpnet/fpnet_m_a_lastema.pt', 'view_B_m': 'fpnet/fpnet_m_b_lastema.pt', 'view_D_m': 'dreams/dreams_d_m.pt',
      'ranker_m': 'ranker/ranker_m.pkl', **{f'ranker_m_f{k}': f'ranker/oof_m/ranker_m_f{k}.pkl' for k in range(5)},
      'fragnet_stageA': 'tab_m/work/analysis/fe_v4/res/fragnet/stageA.npz', 'fragnet_stageB': 'tab_m/work/analysis/fe_v4/res/fragnet/stageB.txt',
      'deriv_tables': 'tab_m/work/analysis/fe_v4/res/derivation/prior_tables.pkl'}
e1v = {'R_m': {k: sha(os.path.join(P, v)) for k, v in RM.items()}}
man = json.load(open(os.path.join(PR, 'kaggle_assets/casmi26-p136-rs/casmi26-p136-rs/MANIFEST.json')))
e1v['R_s_alpha_d'] = dict(man['sha256'])
e1v['R_s_alpha_d_manifest_sha'] = sha(os.path.join(PR, 'kaggle_assets/casmi26-p136-rs/casmi26-p136-rs/MANIFEST.json'))
e1v['R_s_delta_views'] = {k: sha(os.path.join(P, v)) for k, v in
                          {'view_A_f': 'fpnet/fpnet_a_f.pt', 'view_B_f': 'fpnet/fpnet_b_f.pt', 'view_D_f': 'dreams/dreams_d_f.pt'}.items()}
e1v['note'] = ('R_m の bank は A_m (最後の EMA)。δ の NB (S3-6) の R_s は bank fpnet_s_full・view は全 train の A_f・B_f・D_f (論点 11、ユーザー決定)。'
               'α_d の土台の腕の Dataset は view s_a・s_b・d_s (R_s_alpha_d)。表 (frag2・analog_struct の res) は tab_m・tab_s の木のまま、注入の器が読む dir を印に残す')

# ---- 137 の θ の分位と割りごとの値 (対の s の置き直し)
s1s = json.load(open(os.path.join(ROOT, 'experiments/evidence/p137-s0/s1_s.json')))
th137 = {k: dict(sel=v['sel'], value=v['value'], q50=v['q50']) for k, v in s1s['theta'].items()}
s1 = json.load(open(os.path.join(ROOT, 'experiments/evidence/p137-s1/s1.json')))
bys = s1['main']['by_split']
dx = [bys[r]['D_EV1x'] for r in sorted(bys)]
sd_split_137 = stdev(dx)
s137 = s1['main']['cells']['D_EV1x']['s']
# 本命の対 NPX@R − NPX は両腕が同じ割りを持つ。SE_boot は列を替えた対の実測 0.0026〜0.0038 (p136-stack-gate0、1 列) と
# 並びの違う C の版の対 0.0074〜0.0095 (PROP-137) の間に置く (121 列を替える)。τ 0.0009〜0.0011 (stack-gate0・δ_O の床)。
S = {}
for nm, se, tau, sds in (('low', 0.003, 0.0009, sd_split_137), ('mid', 0.0035, 0.001, 2 * sd_split_137), ('high', 0.005, 0.0011, 2 * sd_split_137)):
    S[nm] = math.sqrt(se ** 2 + tau ** 2 + sds ** 2 / 5)
s_c = S['mid']
prob = {}
for nm, s in S.items():
    prob[nm] = dict(s=round(s, 5),
                    p_positive={f'{d:+.3f}': round(phi((d - 1.96 * s) / s), 3) for d in (0.0, 0.004, 0.008, 0.012)},
                    p_false_stop_gate4={f'{d:+.3f}': round(phi(-d / s - 1.96), 3) for d in (-0.004, 0.0, 0.004, 0.008)})

rule = dict(
    id='p136-rule-s3', prop='PROP-136', parent='p136-rule (規則は変えない、段 3 の数だけ置き直す)',
    frozen_at='2026-11-11 (S3-0。R_m の engine 1 の窓・列・C は 1 つも作っていない。開いたのは 137 の保存の評価と部品の sha だけ)',
    form=dict(switched=True, why='main の ledger に p137-base-switch (2026-11-11、S1〜S4 を満たし NP_full+守り へ)。p136-rule の base_switch の規則どおり「切り替えたとき」の列',
              main='NPX@R+守り − 137 の NPX+守り の D_EV1^x の paired 差。割りは 137 と同じ r1・r2・r3・r4・r6 (r5 は 137 に無い、PROP の「r1〜r5」は 5 通りの意) × 半分 h0・h1 = C 10 本、まとめた C (8 seed)、守りつき (規則の θ)。s = sqrt(SE_boot^2 + τ^2 + SD_split^2/5)',
              positive='CI が 0 を含まず点 ≥ 0.0022 (正典 §4.0)',
              descriptive=['(m-out)', 'δ_R+守り − δ_O+守り の D_EV1 (今の形、8 seed)', 'δ_R+守り(相手 O)', 'δ_R−el+守り', 'δ_R+stack 2 形 (+守り)',
                           'δ_R の 16 seed の床 (8/8 × 200)', 'S3-2: 137 の NPX の C 10 本 + NP_full の C に相手 R_m (C の学び直しなし)・δ_O の C + 相手 R_m',
                           '守りなし・q50 固定 (fit_x の VARS on/q50/off)'],
              baseline='137 の保存の NPX+守り (data/processed/p137/fit/arms/NPX_r*_h*、O の特徴、θ は 137 の s1_s のまま)',
              identity_first='交差の経路に O の特徴を通し、137 の保存の NPX+守り と全分子で list 一致 (論点 5 の表 3)。一致しなければ R の腕を回さず配線を直す'),
    gates_to_lb=['(1) 規約・9 h (T4 換算の見込み ≤ 8.5 h、論点 7)',
                 '(2) 配線: identity (上)・θ=0 で守りなしと全分子一致・155 列の一覧が columns.json と一致・全ゼロ列が設計どおり 0 本・元素 5 列の分散 > 0・候補 0 件なし・np-examples の行の engine 1 の列が R_m (論点 4 の assert を C の学習の入口・守りの量の表・stack の列・採点の入口の 4 か所)',
                 '(3) リーク: 封印の器 2 つ + 交差と final_train の例外の器 (main の src/casmi/roles.py) が通る',
                 '(4) D_EV1^x の差の hi_s の上端 < 0 で止める'],
    s_pair=dict(sd_split_137_npx_minus_aprime=round(sd_split_137, 5), by_split_137=dict(zip(sorted(bys), dx)), s_137_D_EV1x=s137,
                placements={k: round(v, 5) for k, v in S.items()}, center=round(s_c, 5),
                why='137 の NPX − A′ の割りごとの D_EV1^x の SD は ~0.0008 で、交差の s の実測は 0.0025 (PROP の見込み 0.013 は割りの項の置きすぎだった)。'
                    '本命の対は 121 列を替えるので SE_boot を 0.003〜0.005 に置く [仮]。SD_split は 137 の値と、その 2 倍 (同じ割りの打ち消しが弱いとき) の 2 通り',
                probabilities=prob,
                reading='どの置きでも、見込みの中心 +0.008 で positive になる確率は ~0.5、+0.004 なら 0.1〜0.2 = 手元はほぼ tie の見込みのまま (tie は「効かない」の証拠にしない)'),
    theta=dict(rule='C ごとに H の OOF の gap の格子 [0, q25, q50, q75, q90, ∞] から、選ぶ半分・読む半分で選ぶ (fit_x.theta_of の規則のまま、格子に 0 を入れる)',
               compare='同じ割り・半分の 137 の NPX の分位 (下の partner_sel) と並べる。分位が違えば「θ を相手の分位にそろえた変種」(自分の格子の相手の分位の値) を併記し、主は規則の θ のまま',
               partner_sel=th137, note_137='137 でも NPX_r2_h0 だけ q75 に跳んでいる (相手側の跳び)'),
    overwrite=dict(define='層 (C1・C2a・C2b) ごとに、上書き = C の 1 位が正解 ∧ 守りが発火、救い = C の 1 位が不正解 ∧ 発火 ∧ 相手の 1 位が正解、発火の数',
                   arms='NPX@R+守り と 137 の NPX+守り、δ_R+守り と δ_O+守り、S3-2 の 2 つを並べる。止めない'),
    columns=dict(n=155, file='experiments/evidence/p136-rule-s3/columns.json', element_cols=EL, mono_elements='制約なし [仮]',
                 asserts='C の学習の入口で列の集合と順が columns.json と一致・元素 5 列の分散 > 0'),
    e1_version=e1v,
    stack=dict(col='R_m の ranker の点の順位 (問いの中、塊の OOF。lanes と EV1 は ranker_m)', forms=['0 埋め (窓の外の行は 0)', '欠け (窓の外の行は NaN、LightGBM の欠けの扱い)'],
               lb='記述の腕。LB は既定で使わない (論点 8)'),
    partner=dict(local='守りの相手 = R_m の ranker の 1 位 (lanes・EV1 は ranker_m、H と h_c1 は ranker_m_f{k} の塊の OOF)',
                 lb='NP_full+守り (casmi26-p137-src v2、LB 0.377、submission-p137-lb)', lb_arm='δ_R(NPf)+守り (np の 241 構造を全部学んだ C、np の行の列は R_m)'),
    tie_default='4 つの線を通り、LB(δ_R(NPf)+守り) − 0.377 ≥ −0.010 なら R を δ の土台の engine 1 に採る。割れば O のまま。手元が tie でも「判別できない」と書く',
    forecast=dict(D_EV1x=0.008, D_EV1x_range=[-0.008, 0.02], LB=0.004, LB_true_range=[-0.004, 0.01], LB_obs_band=[-0.016, 0.024],
                  source='[仮] p136-rule の forecast を交差の形にそのまま移す (np を全部学んだ C の上での engine 1 の差には測りが無い)。S3-2 の実測で守りの経路を、S3-4 で列の経路を置き直す',
                  lb_context='検査 3 (+0.003)・土台の腕 (+0.014) は C なしの土台の値なので式では替えない'),
    s3_2_stop='S3-2 (C の学び直しなし、相手だけ R_m) の D_EV1^x の差の hi_s の上端 < 0 なら S3-3 の前に司令へ',
    excluded=['学ぶ守り c1104-CONF (ユーザー保留、解けたら足す)', 'PROP-138 の遠い帯 (138 が決まってから記述で足す、論点 14)'],
    m14={'1': '済み: hinj に c1 で戻す本数の上限は無い (p117 の 10 本は旧の H′) → R_m の模擬の問いも上限なし (sim_m_queries.json、8 人目)',
         '2': '済み (要確認つき): 5,350 の NP と合成の比は Ahmed の fold の名 (np・nplib・plusk 対 syn = 72:28) で合わせた。Ahmed の 4 fold 自身の NP_Score > 0 は 40% で NP_Score の割合では合わない (sim_m_queries.json)',
         '3': 'p128-web-check: e1 の Web/手元の visible の実測比 r 1.714、ICE の規則の上側 k_e1 3.222。δ の NB の T4 の見込みは R_s の smoke の engine の秒に両方を掛けて併記し、8.5 h を超えたら NB を作らず司令へ',
         '4': '済み (§2.6): 段 3 の GPU ~20〜24 h (p134-e1w 7.4 + p134-hinj 7.5 GPU h × 秒の比 0.9〜1.2)'},
)
json.dump(rule, open(os.path.join(EV, 'rules_s3.json'), 'w'), ensure_ascii=False, indent=1)
print('[p136 rule-s3] cols', len(cols), 'sd_split_137', round(sd_split_137, 5), 's', {k: round(v, 5) for k, v in S.items()})
print('[p136 rule-s3] DONE', os.path.join(EV, 'rules_s3.json'))
