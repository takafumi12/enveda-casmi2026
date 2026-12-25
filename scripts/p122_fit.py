"""PROP-122 段 1d・1e (.venv、CPU): β′ (h ∪ h_c1′ で C を学び直す) の規則の凍結・木の数・学習・判定。p120_fit の器を流用する。
  --stage freeze : 腕・学習の問い・重み・線・予測・誤り率・gate 0 の表を experiments/evidence/p122-rule/rules.json に固定する
                   (panel の β′ の点を見る前、h_c1′ の特徴の器 (1b) の前。木の数は「規則」だけを固定し、値は --stage rule で H だけから決める)
  --stage rule   : rules.json の規則どおり H (h ∪ h_c1′) の 5 割りの内側の早期停止で腕ごとの木の数を決め、H の OOF とともに
                   experiments/evidence/p122-rule/trees.json に書く (panel の点は見ない)
  --stage run    : rules.json + trees.json の通りに腕 × 8 seed を H 全体で学び、9 lane と j_c1np を採点 → experiments/evidence/p122-s1/s1.json
学習の問い: h は p120_fit.h_table と同じ (h の use ∧ 集合に正解 ∧ e1 の群あり − gen51)、C1 = h_c1′ (p122/featc/h_c1 の use ∧ 集合に正解 ∧ e1 あり)。
  D165 だけ C1 = 旧 h_c1 (p120/feat/h_c1) の lib の最大 < 0.99 の問い。
行の重み: 層の重み (C1 0.25・C2a 0.75r・C2b 0.75(1−r)) を層の中で問いに配り、問いの行数で割る。帯の重みを使う腕は C1 の問いに
  w_band (p122/gate0_w.parquet) を掛け、C1 の層の中で和が 0.25 になるよう配り直す (層の重みは固定)。
usage: CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p122_fit.py --stage freeze|rule|run
"""
import argparse, json, os, pickle, sys, zlib

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import p120_fit as FT  # noqa: E402
from p120_feat import A_FEATS, F_HP, F_GLICE, F_PATH, LANES9  # noqa: E402

PR = FT.PR
EVR = os.path.join(ROOT, 'experiments/evidence/p122-rule')
EVS = os.path.join(ROOT, 'experiments/evidence/p122-s1')
EV0 = os.path.join(ROOT, 'experiments/evidence/p122-s0')
FEAT120 = os.path.join(PR, 'p120/feat')            # h・9 lane・旧 h_c1 (D165)
FEATC = os.path.join(PR, 'p122/featc')             # h_c1′ (1b) と j_c1np (e1_J− の点つき、1c)
E1H122 = os.path.join(PR, 'p122/e1h/e1h.pkl')
E1H120 = os.path.join(PR, 'p120/e1h/e1h.pkl')
WBAND = os.path.join(PR, 'p122/gate0_w.parquet')
PRED = os.path.join(PR, 'p122/pred')
SEEDS8 = FT.SEEDS8
BASE_W = FT.BASE_W
LINE, GUARD_C1, L_J, DROP_MAX = 0.004, -0.006, -0.030, 5
INA = FT.INA
F_DENY = A_FEATS + F_HP + F_GLICE
F_ALLOW = F_DENY + F_PATH
ARMS = {
    'bp_allow': dict(feats=F_ALLOW, r=0.5, c1='h_c1p', wband=True, role='主 (β′_allow)'),
    'bp_allow_r02': dict(feats=F_ALLOW, r=0.2, c1='h_c1p', wband=True, role='記述 (r の曲線、選ばない、論点 5)'),
    'bp_allow_r08': dict(feats=F_ALLOW, r=0.8, c1='h_c1p', wband=True, role='記述 (r の曲線、選ばない、論点 5)'),
    'bp_deny': dict(feats=F_DENY, r=0.5, c1='h_c1p', wband=True, role='記述 (尺度を揃えた後の β′_allow − β′_deny、論点 13)'),
    'bp_allow_pop': dict(feats=F_ALLOW + ['pop'], r=0.5, c1='h_c1p', wband=True, role='判別の腕 (記述、論点 7)'),
    'bp_allow_unw': dict(feats=F_ALLOW, r=0.5, c1='h_c1p', wband=False,
                         role='記述 (感度): 帯の重みなし = 判定の lane の情報を使わない対照 (司令の追加指示 11-02)、行は変えない'),
    'd165': dict(feats=F_ALLOW, r=0.5, c1='h_c1_lt099', wband=False,
                 role='記述 (R1): 旧 h_c1 の lib の最大 < 0.99 の問いだけ (写しの問いを丸ごと外す)、PROP-120 の保存の特徴のまま'),
}
J_ARMS_E1 = ['bp_allow', 'bp_allow_unw', 'bp_allow_r02', 'bp_allow_r08', 'bp_allow_pop', 'd165']   # e1_J− が要る (無ければ未測)
J_ARMS_NOE1 = ['bp_deny']


def log(*a):
    print('[p122 fit]', *a, flush=True)


# ---------------------------------------------------------------- freeze (規則の凍結)
def stage_freeze():
    g0 = json.load(open(os.path.join(EV0, 'gate0.json')))
    hp, ho, ts = g0['h_c1p'], g0['h_c1_old'], g0['target_shape']

    def row(s, extra):
        return dict(n=s['n'], n_eff=round(s['n_eff'], 1), q25=round(s['q25'], 3), q50=round(s['q50'], 3), q75=round(s['q75'], 3),
                    f_095_099=round(s['f_095_099'], 3), f_lt05=round(s['f_lt05'], 3)) | extra
    gate0_tab = {
        'h_c1p_weighted (読み)': row(hp['shape_w'], dict(lib_rank1=round(hp['lib_rank1_w'], 3), cover=round(hp['cover'], 3), G0a=hp['G0a_w']['pass_'])),
        'h_c1p_unweighted (記述)': row(hp['shape_unw'], dict(lib_rank1=round(hp['lib_rank1_unw'], 3), cover=round(hp['cover'], 3), G0a=hp['G0a_unw']['pass_'])),
        'h_c1_old_unweighted (記述)': row(ho['shape_unw'], dict(lib_rank1=round(ho['lib_rank1_unw'], 3), cover=round(ho['cover'], 3), G0a=ho['G0a_unw']['pass_'])),
        'target_lanes (重みを決めた lane = 判定の C1)': {k: {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in v.items()} for k, v in ts.items()},
        'band_target': g0['band_target'], 'band_target_from': g0['band_target_from'], 'w_by_band': hp['w_by_band'],
        'reading': 'G0b の lib 1 位率を重みつきで読むのは司令の判断 (1) = 重みつき・重みなしの両方を見た後の決定 (事後の解釈)。重みなしなら 0.744 で閉じていた',
    }
    R = dict(
        prop='PROP-122', stage='p122-rule', frozen_before='β′ の panel の点 (9 lane・j_c1np) を見る前、かつ h_c1′ の C の特徴の器 (1b) と e1_J− (1c) の前',
        train=dict(
            queries=dict(h='p120_fit.h_table と同じ (h の use ∧ 集合に正解 ∧ e1 の群あり − gen51)。p120-rule の主 C2a 654・C2b 239 と一致を assert',
                         h_c1p='h_c1′ (p122/featc/h_c1) の use (旧の H の問いの表) ∧ 集合に正解 ∧ e1 の群あり (p122/e1h) = gate 0 の 250 問いと一致を assert',
                         d165='旧 h_c1 (p120/feat/h_c1) の主の学習の問い (p120-rule の C1 336) のうち、問いの lib の最大 (集合の全候補の lib の最大) < 0.99'),
            lgbm='p117-rule の lgbm (binary、H′ と同じ単調制約)、p120 と同じ', seeds=SEEDS8,
            layer_weights=BASE_W, r_corner='C1 0.25・C2a 0.75r・C2b 0.75(1−r)',
            row_weight='w = 層の重み × (問いの重み / 層の中の問いの重みの和) / 問いの行数、平均 1 に正規化。問いの重み = C1 で帯の重みを使う腕は w_band、他は 1',
            w_band='data/processed/p122/gate0_w.parquet (gate 0 で固定、目標 = MM2-A C1 と jnp_c1 の正解の lib の帯の割合の平均、上限 5)',
            n_trees_rule='H (h ∪ その腕の C1) の兄弟の塊 crc32(cid) % 5 の 5 割りの内側で、seed 7・logloss の早期停止 (p117-rule の early_stopping_rounds)、'
                         '検証の重みも同じ重みの関数。本数 = 5 割りの best_iteration の中央値 (割りのばらつきは記録だけ)。値は --stage rule が trees.json に書く (panel を見ない)',
        ),
        features=dict(A=A_FEATS, Hp=F_HP, glice=F_GLICE, path=F_PATH, pop=['pop'], flags_excluded=True,
                      same_as='PROP-120 §2.2 (p120_feat)。h_c1′ は a_out・smi・e1h・glice・frag を p122 から作り直す (1a・1b)。9 lane・h は p120/feat をそのまま (H9 で hash 一致)'),
        arms=ARMS,
        reference=dict(beta_allow='p120-s1 の保存物 (data/processed/p120/pred/ranks.pkl)。同じ器で読んで p120-s1 の D3・G_C1 と一致を H1 で確かめる',
                       tau_diff='β′ − β_allow の τ = √(τ_β′² + τ_β²) (R6)'),
        unw_reading=('β′_allow_unw は記述 (感度)、判定の行は変えない。結果で主 Δ・MM2-A の G_C1・J-c1np・jnp_c1 を β′_allow と並べる。'
                     'β′_allow が MM2-A の守り (G_C1 の点 ≥ −0.006) と J-c1np の守りを通り、β′_allow_unw が MM2-A の守りで発火したら '
                     '(G_C1 の点 < −0.006) 「守りの通過はパネルに合わせた重みに依る」と §7 と段 2 の推奨の根拠に明記する'),
        d165_reading='β′ − β_allow = (D165 − β_allow: 写しの問いを外す効き) + (β′ − D165: 写しを除いて残す・帯の重みの効き)。結果の後に選ばない',
        score=dict(final='C の点の降順 (同点は A_a の順位)、metric key の重複除去、上位 25 (p120_fit.ranks)', point='8 seed の RR の平均',
                   main='再生の 9 lane の D3 中心の β′_allow − v5 (s1_per_mol_final の base)。p119_score.contrast (層ごとの塊の paired bootstrap 2,000 回)',
                   tau='SD(seed ごとの D3 の主 Δ) / √8', s='√(SE_boot² + τ²)', ci='点 ± 1.96 s',
                   g_c1='MM2-A (C1 のセル) の G_C1、s_C1 = √(SE_boot² + τ_C1²)、上端 = 点 + 1.96 s_C1',
                   j_c1np='β′ − lib の順 (lib 降順・同点は fz 降順)、250 分子、塊 = 分子の bootstrap 2,000 回、τ を足す。落とした数 = lib の順で上位 3 かつ β′ の 25 本の外 (8 seed 平均)',
                   identity='H1: s1_per_mol_final の base = rr(r_post_base) 全分子・集合の正解の在否が truth_in_set と全分子一致・α_d − v5 の D3 を再現・β_allow の保存物から p120-s1 の D3 と G_C1 を再現'),
        lines=dict(row1=f'主 Δ ≥ {LINE} かつ CI 下端 > 0、MM2-A の G_C1 の点 ≥ {GUARD_C1}、J-c1np の守りの点 ≥ L_J ({L_J}) かつ落とした数 ≤ {DROP_MAX} '
                        f'(J-c1np が未測なら行 1 に入らない)、MB32 の 1 分子抜きの全部と INA 抜きで主 Δ ≥ {LINE}',
                   row3=f'主 Δ の CI 上端 < 0、または MM2-A の G_C1 の上端 < 0 かつ点 < {GUARD_C1}、または J-c1np の守りの上端 < L_J ({L_J})',
                   row2='それ以外。主 Δ の点 ≥ 0 かつ C1 の守り 2 つの点を通るなら段 2 を推奨。J-c1np 未測なら段 2 は推奨せず「J-c1np を作ってから再判定 / δ へ」。点 < 0 なら δ へ',
                   L_J=f'{L_J} (線 b、ユーザー承認 11-02、MM2-A の v5 − lib の順 −0.032 から)',
                   verdict='行 1 = adopted-info・行 2 = info・行 3 = rejected',
                   e1_jminus='e1_J− は上限 1 日。超えたら β′ 系の J-c1np は未測 (行 1 に入らない、J の列は "未測" と書く)'),
        predictions={
            'P0': 'gate 0 (済み、p122-s0): R_copy で外れ・帯の重みまで進む・外れる問い 92・主の学習の問い 250 (Kish 176)',
            'P1': '主 Δ β′_allow − v5: +0.032 (+0.020〜+0.045) [仮]',
            'P2': 'G_C1 (MM2-A): +0.005 (−0.010〜+0.030) [仮]',
            'P3': 'G_C2b: +0.028 (+0.007〜+0.040) [仮]',
            'P4': 'G_C2a (MB32): +0.087 (0〜+0.11) [仮]',
            'P5': 'jnp_c1 (記述): −0.08 (−0.15〜0) [仮]',
            'P6': 'β′_allow − β_allow の D3: −0.005 (−0.015〜+0.005) [仮]',
            'P7': 'J-c1np β′_allow − lib の順: −0.027 (−0.06〜+0.01) / 落とした数 ≤ 5 [仮]',
            'P8': 'β′_allow+pop − β′_allow: jnp_c1 で ±0.03、C2b で ≈ 0 [仮]',
            'P9_unw': 'β′_allow_unw − β′_allow (記述、11-02 の追加の腕、結果の前に): G_C1 (MM2-A) −0.010 (−0.025〜+0.005)、D3 ±0.005 [仮] '
                      '(重みなしは lib < 0.5 の C1 の正解が 19% (重みつき 4%) で、C が「C1 でも lib の 1 位は外れる」を学びやすい側)',
        },
        error_rates=dict(note='PROP doc §3.3 の表 (モンテカルロ 40 万回、s 0.013・SE_C1 0.0056・SE_J 0.022、主と守りの相関は無視)。セル = 行 1 / 行 3 / 行 2 で段 2 推奨、線 b',
                         table={'予測の中心 (+0.035・+0.005・−0.027)': [0.42, 0.02, 0.12], 'J が良い (+0.035・+0.005・−0.010)': [0.61, 0.00, 0.18],
                                '楽観 (+0.035・+0.030・0)': [0.70, 0.00, 0.21], 'P1 の下端 (+0.020・+0.005・−0.027)': [0.18, 0.02, 0.33],
                                'C1 が線の外 (+0.035・−0.010・−0.027)': [0.10, 0.44, 0.03], 'J が大きく負 (+0.035・+0.005・−0.060)': [0.06, 0.28, 0.02],
                                '効かない (0・0・−0.027)': [0.01, 0.07, 0.23], 'β 型 (+0.035・−0.016・−0.048)': [0.01, 0.84, 0.00]},
                         false_stop_mm2a='真の主 Δ +0.035・s 0.013: 真の G_C1 +0.010 → 0.000、0 → 0.025、−0.006 → 0.19、−0.010 → 0.43、−0.016 → 0.82',
                         j_missing='J-c1np 未測なら行 1・段 2 推奨とも 0 (行 3 は MM2-A か主で)'),
        gate0=gate0_tab,
        health=dict(H1='identity (上の score.identity)', H2='e1 は窓の上位 60・PC は上位 25 だけ、C2b 型の正解に e1 の点 0 件、h_c1′ の e1 の窓は写しを除いた c1 行',
                    H9='h と 9 lane の特徴の表が p120/feat と一致 (行・列の hash)。j_c1np は e1_J− の列だけが違う (他の列は一致)',
                    H3_H5_H6='特徴の全ゼロ・全欠けの列なし・候補 0 件の分子なし / GL/ICE の欠け ≤ 1% / 由来の旗が列に無い',
                    stop='H1・H9 が直らない、H2 (b)(c) を通らないまま回した値は invalid'),
        describe='β′ − β_allow を D165 で 2 つに分けた値、r の曲線、β′_deny・β′_allow+pop・β′_allow_unw、27 マス、MB32 抜きの D3、MM2-A の lib の帯ごとの ΔRR、jnp_c1、木の数',
    )
    os.makedirs(EVR, exist_ok=True)
    p = os.path.join(EVR, 'rules.json')
    assert not os.path.exists(p), 'rules.json は凍結済み (上書きしない)'
    json.dump(R, open(p, 'w'), indent=1, ensure_ascii=False, default=float)
    log('rules.json を書いた')


# ---------------------------------------------------------------- 学習の表
def qfeat_lmax(F):
    return F.groupby('molecule_id').lib.max()


def h_table(c1):
    """c1 = 'h_c1p' (h_c1′、p122/featc・p122/e1h) / 'h_c1_lt099' (D165: 旧 h_c1 の lib の最大 < 0.99、p120/feat・p120/e1h)"""
    import p117_score as S
    Q, _ = S.h_queries()
    Q['molecule_id'] = Q.molecule_id.astype(str)
    e = pickle.load(open(E1H122 if c1 == 'h_c1p' else E1H120, 'rb'))['res']
    Th = pd.read_parquet(os.path.join(FEAT120, 'h.parquet')); Th['lane'] = 'h'
    Tc = pd.read_parquet(os.path.join(FEATC if c1 == 'h_c1p' else FEAT120, 'h_c1.parquet')); Tc['lane'] = 'h_c1'
    X = pd.concat([Th, Tc], ignore_index=True)
    X['qid'] = X.lane + ':' + X.molecule_id
    q = Q.set_index(['lane', 'molecule_id'])
    ix = pd.MultiIndex.from_arrays([X.lane, X.molecule_id])
    X['layer'] = q.layer.reindex(ix).values; X['cid'] = q.cid.reindex(ix).values; X['use'] = q.use.reindex(ix).fillna(False).values.astype(bool)
    assert X.layer.notna().all() and X.cid.notna().all(), '問いの表に居ない行'
    pos_q = set(X.qid[X.y])
    gen51 = {f'h:{m}' for (l, m), r in e.items() if l == 'h' and r.get('has') and r.get('layer') == 'C2b' and bool(np.asarray(r['y'])[r['top_idx']].any())}
    noe1 = {f'{l}:{m}' for l in ('h', 'h_c1') for m in set(X.molecule_id[X.lane == l]) if not (e.get((l, m)) or {}).get('has')}
    X['in_pos'] = X.qid.isin(pos_q); X['gen51'] = X.qid.isin(gen51); X['noe1'] = X.qid.isin(noe1)
    X['f'] = X.cid.map(lambda c: zlib.crc32(str(c).encode()) % 5)
    base = X.use & X.in_pos & ~X.noe1 & ~X.gen51
    if c1 == 'h_c1_lt099':
        lm = qfeat_lmax(Tc)
        hi = set('h_c1:' + lm.index[lm >= 0.99].astype(str))
        X['lmax_ge099'] = X.qid.isin(hi)
        base = base & ~X.lmax_ge099
    cnt = {ly: int(n) for ly, n in X[base].groupby('layer').qid.nunique().items()}
    assert X.groupby('molecule_id').f.nunique().max() == 1, '同じ構造の class 1・2 が別の割り'
    # 問いの重み (帯の重み)
    w = pd.read_parquet(WBAND); w['molecule_id'] = w.molecule_id.astype(str)
    wm = dict(zip('h_c1:' + w.molecule_id, w.w_band))
    X['w_band'] = X.qid.map(wm)
    return X, base, cnt


def weights(T, r, wband):
    lw = {'C1': BASE_W['C1'], 'C2a': (1 - BASE_W['C1']) * r, 'C2b': (1 - BASE_W['C1']) * (1 - r)}
    qw = np.where((T.layer == 'C1') & wband, T.w_band.values, 1.0) if wband else np.ones(len(T))
    assert np.isfinite(qw).all(), '帯の重みの欠け (C1 の問いに w_band が無い)'
    T = T.assign(_qw=qw)
    uq = T.drop_duplicates('qid')
    sw = uq.groupby('layer')._qw.sum().to_dict()
    nrow = T.groupby('qid').qid.transform('size').values
    w = np.array([lw[ly] for ly in T.layer]) * T._qw.values / np.array([sw[ly] for ly in T.layer]) / nrow
    return w / w.mean()


def train(T, cfg, seed, n, V=None):
    import lightgbm as lgb
    feats = cfg['feats']
    dtr = lgb.Dataset(T[feats], T.y.astype(int), weight=weights(T, cfg['r'], cfg['wband']), free_raw_data=False)
    if V is None:
        return lgb.train(FT.prm(feats, seed), dtr, num_boost_round=n)
    dva = lgb.Dataset(V[feats], V.y.astype(int), weight=weights(V, cfg['r'], cfg['wband']), reference=dtr)
    L = FT.lgbm_rules()
    return lgb.train(FT.prm(feats, seed), dtr, num_boost_round=L['num_boost_round_max'], valid_sets=[dva],
                     callbacks=[lgb.early_stopping(L['early_stopping_rounds'], verbose=False)])


def tables():
    R = json.load(open(os.path.join(EVR, 'rules.json')))
    XT = {c1: h_table(c1) for c1 in sorted({cfg['c1'] for cfg in R['arms'].values()})}
    X, base, cnt = XT['h_c1p']
    r120 = json.load(open(os.path.join(ROOT, 'experiments/evidence/p120-rule/rules.json')))['train']['queries']['main']
    assert cnt['C2a'] == r120['C2a'] and cnt['C2b'] == r120['C2b'], ('h の学習の問いが p120-rule と違う', cnt, r120)
    g0 = json.load(open(os.path.join(EV0, 'gate0.json')))['h_c1p']['n_train']
    assert cnt['C1'] == g0, ('h_c1′ の学習の問いが gate 0 と違う', cnt['C1'], g0)
    Xd, based, cntd = XT['h_c1_lt099']
    assert cntd['C2a'] == r120['C2a'] and cntd['C2b'] == r120['C2b']
    return R, XT


# ---------------------------------------------------------------- rule (木の数、H だけ)
def stage_rule():
    R, XT = tables()
    p = os.path.join(EVR, 'trees.json')
    assert not os.path.exists(p), 'trees.json は書き済み (上書きしない)'
    arms = {}
    for a, cfg in R['arms'].items():
        X, base, cnt = XT[cfg['c1']]
        T = X[base].reset_index(drop=True)
        nb, oof = [], np.full(len(X), np.nan)
        for k in range(5):
            tr, va = T[T.f != k], T[T.f == k]
            assert not (set(tr.cid) & set(va.cid))
            bst = train(tr, cfg, SEEDS8[0], None, V=va)
            nb.append(int(bst.best_iteration))
            ev = X.index[base & (X.f == k)]
            oof[ev] = bst.predict(X.loc[ev, cfg['feats']], num_iteration=bst.best_iteration)
        n = int(np.median(nb))
        arms[a] = dict(n_trees=n, n_trees_by_fold=nb, spread=float(max(nb) / max(min(nb), 1)), queries=cnt,
                       h_oof=FT.h_oof_mrr(X, pd.Series(oof, index=X.index), base & X.use))
        log(a, 'n_trees', n, nb, cnt, arms[a]['h_oof'])
    X, base, _ = XT['h_c1p']
    hp = FT.h_oof_mrr(X, pd.Series(X.A_a.values, index=X.index), base & X.use)
    out = dict(prop='PROP-122', stage='p122-rule (木の数、rules.json の規則どおり H だけから)', frozen_before='β′ の panel の点を見る前',
               arms=arms, h_prime_oof=hp, beta_allow_n_trees_p120=173)
    json.dump(out, open(p, 'w'), indent=1, ensure_ascii=False, default=float)
    log('trees.json を書いた')


# ---------------------------------------------------------------- run
def sha_table(p):
    import hashlib
    T = pd.read_parquet(p)
    return hashlib.sha256(pd.util.hash_pandas_object(T, index=False).values.tobytes() + ','.join(T.columns).encode()).hexdigest()[:16]


def stage_run():
    import p119_score as PS
    R, XT = tables()
    TR_ = json.load(open(os.path.join(EVR, 'trees.json')))
    FL = {l: pd.read_parquet(os.path.join(FEAT120, f'{l}.parquet')) for l in LANES9}
    jc = os.path.join(FEATC, 'j_c1np.parquet')
    j_e1 = os.path.exists(jc)
    FL['j_c1np'] = pd.read_parquet(jc if j_e1 else os.path.join(FEAT120, 'j_c1np.parquet'))
    # H9: 9 lane と h は p120/feat を直に読む (この PROP で書いていないことを mtime で)、j_c1np は e1 の列以外が p120 と一致
    t_start = os.path.getmtime(os.path.join(PR, 'p120/pred/ranks.pkl'))     # p120-s1 の学習の時点 (特徴はそれより前に書かれ、以後変わっていない)
    H9 = dict(lanes_mtime_before_p122={l: bool(os.path.getmtime(os.path.join(FEAT120, f'{l}.parquet')) < t_start) for l in LANES9 + ['h']},
              sha={l: sha_table(os.path.join(FEAT120, f'{l}.parquet')) for l in LANES9 + ['h']}, j_c1np_e1=j_e1)
    if j_e1:
        J0 = pd.read_parquet(os.path.join(FEAT120, 'j_c1np.parquet'))
        Jn = FL['j_c1np']
        cols = [c for c in J0.columns if c not in ('e1_raw', 'e1_rank', 'e1_gap')]
        H9['j_c1np_non_e1_equal'] = bool(len(J0) == len(Jn) and J0[cols].reset_index(drop=True).equals(Jn[cols].reset_index(drop=True)))
        H9['j_c1np_e1_frac_cand'] = float(Jn.e1_raw.notna().mean())
        assert H9['j_c1np_non_e1_equal'], 'H9: j_c1np の e1 以外の列が p120 と違う'
    assert all(H9['lanes_mtime_before_p122'].values()), ('H9', H9)
    os.makedirs(PRED, exist_ok=True)
    J_ARMS = J_ARMS_NOE1 + (J_ARMS_E1 if j_e1 else [])
    rk = {}
    for a, cfg in R['arms'].items():
        X, base, cnt = XT[cfg['c1']]
        T = X[base].reset_index(drop=True)
        n = TR_['arms'][a]['n_trees']
        for sd in SEEDS8:
            bst = train(T, cfg, sd, n)
            assert bst.current_iteration() == n
            d = {}
            for l, F in FL.items():
                if l == 'j_c1np' and a not in J_ARMS:
                    continue
                t = FT.ranks(F, bst.predict(F[cfg['feats']]))
                d.update({(l, m): int(v) for m, v in t.items()})
            rk[(a, sd)] = d
        log(a, '8 seed 済み', 'n_trees', n)
    # β_allow (p120-s1 の保存物)
    rk120 = pickle.load(open(os.path.join(PR, 'p120/pred/ranks.pkl'), 'rb'))
    for sd in SEEDS8:
        rk[('beta_allow', sd)] = rk120[('beta_allow', sd)]
    pickle.dump(rk, open(os.path.join(PRED, 'ranks.pkl'), 'wb'))
    arms = list(R['arms']) + ['beta_allow']
    # 床・基準
    flo = {}
    for l, F in FL.items():
        flo.update({('hp', l, m): int(v) for m, v in FT.ranks(F, F.A_a.values).items()})
    F = FL['j_c1np']
    o = F.lib.values * 1e6 + F.fz.values.clip(-1e5, 1e5) / 1e5
    t3 = FT.ranks(F, o)
    flo.update({('lib', 'j_c1np', m): int(v) for m, v in t3.items()})
    lib_top3 = {m for m, v in t3.items() if v <= 3}
    # ---- 9 lane の表
    S1 = pd.read_parquet(os.path.join(PR, 'p119/s1_per_mol_final.parquet'))
    tin = {(l, m) for l in LANES9 for m in set(FL[l].molecule_id[FL[l].y])}
    H1 = dict(base_eq_rr=bool(np.allclose(S1.base, FT.rr(S1.r_post_base))),
              truth_in_set_mismatch=int(sum(((l, m) in tin) != bool(t) for l, m, t in zip(S1.lane, S1.molecule_id, S1.truth_in_set))))
    key = list(zip(S1.lane, S1.molecule_id))
    S1['hp'] = FT.rr([flo.get(('hp',) + k, 0) for k in key])
    S1['r_post_hp'] = [flo.get(('hp',) + k, 0) for k in key]
    for a in arms:
        per = np.array([FT.rr([rk[(a, sd)].get(k, 0) for k in key]) for sd in SEEDS8])
        S1[a] = per.mean(0)
        for i, sd in enumerate(SEEDS8):
            S1[f'{a}_s{sd}'] = per[i]
        S1['r_post_' + a] = np.round(np.array([[rk[(a, sd)].get(k, 0) for k in key] for sd in SEEDS8]).mean(0), 3)
    H1['alpha_d_D3'] = PS.contrast(S1, 'alpha_d', 'base')['D3']['d']
    s120 = json.load(open(os.path.join(ROOT, 'experiments/evidence/p120-s1/s1.json')))
    cb = PS.contrast(S1, 'beta_allow', 'base')
    H1['beta_allow_D3'] = cb['D3']['d']; H1['beta_allow_D3_p120'] = s120['contrasts']['beta_allow']['D3']['d']
    H1['beta_allow_C1'] = cb['C1']['d']; H1['beta_allow_C1_p120'] = s120['contrasts']['beta_allow']['C1']['d']
    assert H1['base_eq_rr'] and H1['truth_in_set_mismatch'] == 0, ('H1', H1)
    assert abs(H1['beta_allow_D3'] - H1['beta_allow_D3_p120']) < 1e-9 and abs(H1['beta_allow_C1'] - H1['beta_allow_C1_p120']) < 1e-9, ('H1 β_allow', H1)

    def cellpt(col, c, ref='base', X=None):
        X = S1 if X is None else X
        mk = PS.cell_mask(X, c)
        return float((X.loc[mk, col] - X.loc[mk, ref]).mean())

    def d3pt(col, ref='base'):
        return sum(PS.W[c] * cellpt(col, c, ref) for c in PS.W)
    res = dict(H1=H1, H9=H9, contrasts={}, vs_beta_allow={}, layers={}, rows={}, n_trees={a: TR_['arms'][a]['n_trees'] for a in R['arms']})
    mbm = PS.cell_mask(S1, 'C2a')
    taus = {}
    for a in arms + ['hp']:
        c = PS.contrast(S1, a, 'base')
        if a != 'hp':
            ps = np.array([d3pt(f'{a}_s{sd}') for sd in SEEDS8]); tau = float(ps.std(ddof=1) / np.sqrt(8))
            pc1 = np.array([cellpt(f'{a}_s{sd}', 'C1') for sd in SEEDS8]); tau1 = float(pc1.std(ddof=1) / np.sqrt(8))
        else:
            tau = tau1 = 0.0
        taus[a] = (tau, tau1)
        s = float(np.sqrt(c['D3']['s'] ** 2 + tau ** 2)); s1 = float(np.sqrt(c['C1']['se'] ** 2 + tau1 ** 2))
        X2 = S1[~(mbm & (S1.molecule_id == INA))]
        ina = sum(PS.W[cc] * cellpt(a, cc, X=X2) for cc in PS.W)
        c['D3'].update(tau=tau, s_total=s, lo_n=c['D3']['d'] - 1.96 * s, hi_n=c['D3']['d'] + 1.96 * s, ina_out=float(ina),
                       moved_mb32=int(((S1.loc[mbm, a] - S1.loc[mbm, 'base']).abs() > 1e-9).sum()),
                       no_mb32=float(PS.W['C1'] * c['C1']['d'] + PS.W['C2b'] * c['C2b']['d']))
        c['C1'].update(tau=tau1, s_total=s1, lo_n=c['C1']['d'] - 1.96 * s1, hi_n=c['C1']['d'] + 1.96 * s1)
        res['contrasts'][a] = c
        res['layers'][a] = {cc: PS.split_mrr(S1, a, cc) for cc in PS.CELLS}
    res['layers']['base'] = {cc: PS.split_mrr(S1, 'base', cc) for cc in PS.CELLS}
    for a in [x for x in arms if x != 'beta_allow']:
        c = PS.contrast(S1, a, 'beta_allow')
        t = float(np.sqrt(taus[a][0] ** 2 + taus['beta_allow'][0] ** 2)); s = float(np.sqrt(c['D3']['s'] ** 2 + t ** 2))
        res['vs_beta_allow'][a] = dict(D3=c['D3']['d'], s=s, lo=c['D3']['d'] - 1.96 * s, hi=c['D3']['d'] + 1.96 * s,
                                       C1=c['C1']['d'], C2a=c['C2a']['d'], C2b=c['C2b']['d'], jnp_c1=c['jnp_c1']['d'] if 'jnp_c1' in c else None)
    # MM2-A の lib の帯ごとの ΔRR (β′_allow・β′_allow_unw・β_allow − v5)
    BINS = [-0.01, 0.5, 0.7, 0.8, 0.9, 0.95, 1.01]; LBL = ['<0.5', '0.5-0.7', '0.7-0.8', '0.8-0.9', '0.9-0.95', '>=0.95']
    lm = {}
    for l in LANES9:
        g = FL[l].groupby('molecule_id').lib.max()
        lm.update({(l, m): v for m, v in g.items()})
    S1['lmax'] = [lm.get(k, np.nan) for k in key]
    mk = PS.cell_mask(S1, 'C1')
    M = S1[mk].copy(); M['bin'] = pd.cut(M.lmax.fillna(0), BINS, labels=LBL)
    band = {}
    for b, g in M.groupby('bin', observed=True):
        band[str(b)] = dict(n=int(len(g)), v5=float(g.base.mean()), **{a: float((g[a] - g.base).mean()) for a in ('bp_allow', 'bp_allow_unw', 'beta_allow', 'd165')},
                            dropped_bp_allow=int(((g.base > 0) & (g.bp_allow == 0)).sum()))
    res['mm2a_band'] = band
    res['mm2a_dropped'] = {a: int(((M.base > 0) & (M[a] < M.base - 1e-9)).sum()) for a in ('bp_allow', 'bp_allow_unw', 'beta_allow')}
    # ---- J-c1np
    F = FL['j_c1np']; mids = sorted(F.molecule_id.unique())
    lib = FT.rr([flo.get(('lib', 'j_c1np', m), 0) for m in mids])
    J = dict(n=len(mids), lib_mrr=float(lib.mean()), e1_jminus=j_e1, missing_arms=[a for a in J_ARMS_E1 if a not in J_ARMS])
    rng = np.random.default_rng(20261103)
    bi = rng.integers(0, len(mids), size=(2000, len(mids)))
    for a in J_ARMS + ['hp']:
        if a == 'hp':
            v = FT.rr([flo.get(('hp', 'j_c1np', m), 0) for m in mids]); per = None
        else:
            per = np.array([FT.rr([rk[(a, sd)].get(('j_c1np', m), 0) for m in mids]) for sd in SEEDS8]); v = per.mean(0)
        d = v - lib; b = d[bi].mean(1)
        tau = float((per - lib).mean(1).std(ddof=1) / np.sqrt(8)) if per is not None else 0.0
        s = float(np.sqrt(b.std() ** 2 + tau ** 2))
        drop = int(sum(1 for i, m in enumerate(mids) if m in lib_top3 and v[i] == 0)) if per is None else \
            float(np.mean([sum(1 for m in lib_top3 if rk[(a, sd)].get(('j_c1np', m), 0) == 0) for sd in SEEDS8]))
        J[a] = dict(mrr=float(v.mean()), d=float(d.mean()), se=float(b.std()), tau=tau, lo=float(d.mean() - 1.96 * s), hi=float(d.mean() + 1.96 * s), dropped=drop)
    res['j_c1np'] = J
    # ---- 行 (主 = bp_allow)。β′_allow_unw・D165 も同じ式で記述 (行は主だけが判定)
    for a in ('bp_allow', 'bp_allow_unw', 'd165'):
        c = res['contrasts'][a]; D = c['D3']
        jm = a not in J
        jd = None if jm else J[a]
        r3 = D['hi_n'] < 0 or (c['C1']['hi_n'] < 0 and c['C1']['d'] < GUARD_C1) or (jd is not None and jd['hi'] < L_J)
        r1_parts = dict(d=D['d'] >= LINE, lo=D['lo_n'] > 0, c1=c['C1']['d'] >= GUARD_C1,
                        jc1np=(not jm) and jd['d'] >= L_J and jd['dropped'] <= DROP_MAX, loo=c['mb32_loo']['min'] >= LINE, ina=D['ina_out'] >= LINE)
        row = 3 if r3 else (1 if all(r1_parts.values()) else 2)
        rec = None
        if row == 2:
            if jm:
                rec = '段 2 は推奨しない: J-c1np 未測 → J-c1np を作ってから再判定 / δ へ'
            elif D['d'] >= 0 and c['C1']['d'] >= GUARD_C1 and jd['d'] >= L_J:
                rec = '段 2 を推奨 (ユーザー判断)'
            else:
                rec = 'δ へ'
        res['rows'][a] = dict(row=row, r1_parts=r1_parts, r3=r3, recommend=rec, j_c1np='未測' if jm else 'あり',
                              role='判定' if a == 'bp_allow' else '記述 (同じ式、行は変えない)')
    m, u = res['contrasts']['bp_allow'], res['contrasts']['bp_allow_unw']
    guard_m = m['C1']['d'] >= GUARD_C1 and ('bp_allow' in J and J['bp_allow']['d'] >= L_J)
    res['unw_reading'] = dict(bp_allow_passes_guards=bool(guard_m), unw_c1=u['C1']['d'], unw_fires_mm2a=bool(u['C1']['d'] < GUARD_C1),
                              statement=('守りの通過はパネルに合わせた重みに依る' if (guard_m and u['C1']['d'] < GUARD_C1) else '該当しない (rules.json の unw_reading の条件を満たさない)'))
    os.makedirs(EVS, exist_ok=True)
    json.dump(res, open(os.path.join(EVS, 's1.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    keep = ['lane', 'molecule_id', 'panel', 'layer', 'base', 'alpha_d', 'hp', 'lmax'] + arms
    S1[keep].to_parquet(os.path.join(PRED, 'per_mol.parquet'), index=False)
    log('s1.json を書いた', json.dumps(dict(row=res['rows']['bp_allow'], D3=res['contrasts']['bp_allow']['D3'], C1=res['contrasts']['bp_allow']['C1']['d']),
                                       ensure_ascii=False, default=float))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['freeze', 'rule', 'run'])
    a = ap.parse_args()
    {'freeze': stage_freeze, 'rule': stage_rule, 'run': stage_run}[a.stage]()
