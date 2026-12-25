"""PROP-120 段 1c・1d (.venv、CPU): C (集合の全候補を 1 本の LightGBM で並べる) の規則の凍結・学習・判定。
  --stage rule : H だけで腕ごとの木の数 (H の 5 割りの内側の早期停止の中央値) を決め、腕・特徴・学習の問い・重み・線・予測・k ごとの s を
                 experiments/evidence/p120-rule/rules.json に固定する (panel の β の点は見ない)
  --stage run  : rules.json の通りに腕 × 8 seed を H 全体で学び、9 lane と j_c1np を採点 → experiments/evidence/p120-s1/s1.json
学習の問い (論点 1・§10 の司令の判断): H (h・h_c1) の use かつ集合に正解が居る問い − H の C2b で e1 の上位 60 に正解が入る 51 問い (主、
  β_allow_keep51 だけ残す) − e1 の群が無い問い。目的 binary、行の重み = 層の重み (C1 0.25・C2a 0.375・C2b 0.375、R7) / 層の問いの数 / 問いの行数。
採点: 分子ごとに C の点の降順 (同点は A_a の順) に metric key で重複を除き上位 25、正解の順位 → RR。主の点 = 8 seed の RR の平均。
  層・D3・塊の bootstrap・27 マス・MB32 の 1 分子抜きは p119_score.contrast (s1_per_mol_final の base = v5 の RR)。
usage: CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p120_fit.py --stage rule|run
"""
import argparse, json, os, pickle, sys, zlib

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import p114_spec as SP  # noqa: E402
from p120_feat import A_FEATS, F_HP, F_GLICE, F_PATH, LANES9  # noqa: E402

PR = SP.PR
EVR = os.path.join(ROOT, 'experiments/evidence/p120-rule')
EVS = os.path.join(ROOT, 'experiments/evidence/p120-s1')
FEAT = os.path.join(PR, 'p120/feat')
PRED = os.path.join(PR, 'p120/pred')
SEEDS8 = [7, 17, 27, 37, 47, 57, 67, 77]
BASE_W = {'C1': 0.25, 'C2a': 0.375, 'C2b': 0.375}
LINE, GUARD_C1, GUARD_J, DROP_MAX = 0.004, -0.006, -0.010, 5
INA = 'mb_INABAPMPVSMLAQ'
F_DENY = A_FEATS + F_HP + F_GLICE
F_ALLOW = F_DENY + F_PATH
ARMS = {
    'beta_allow': dict(feats=F_ALLOW, r=0.5, keep51=False, role='主'),
    'beta_deny': dict(feats=F_DENY, r=0.5, keep51=False, role='記述 + 欠けの判断の材料'),
    'beta_allow_pop': dict(feats=F_ALLOW + ['pop'], r=0.5, keep51=False, role='判別の腕 (記述)'),
    'beta_allow_keep51': dict(feats=F_ALLOW, r=0.5, keep51=True, role='記述 (51 問いを残す、§10 司令の判断)'),
    'beta_allow_r02': dict(feats=F_ALLOW, r=0.2, keep51=False, role='記述 (R7、混ぜ方の角)'),
    'beta_allow_r08': dict(feats=F_ALLOW, r=0.8, keep51=False, role='記述 (R7、混ぜ方の角)'),
}
J_ARMS = ['beta_deny']          # J-c1np を測る腕 (β_allow 系は e1 が無い = K4 で未測)


def log(*a):
    print('[p120 fit]', *a, flush=True)


def lgbm_rules():
    return json.load(open(os.path.join(ROOT, 'experiments/evidence/p117-rule/rules.json')))['train']['lgbm']


def mono(f):
    return [1 if x in ('fz', 'fz_z', 'fz_gap', 'lib') else (-1 if x == 'rank_fz' else 0) for x in f]   # H′ と同じ (p117_score.mono)


def prm(feats, seed):
    L = lgbm_rules()
    return dict(objective='binary', num_leaves=L['num_leaves'], learning_rate=L['learning_rate'], min_data_in_leaf=L['min_data_in_leaf'],
                feature_fraction=L['feature_fraction'], bagging_fraction=L['bagging_fraction'], bagging_freq=L['bagging_freq'],
                deterministic=True, force_row_wise=True, seed=seed, num_threads=int(os.environ.get('CASMI_MAX_WORKERS', L['num_threads'])),
                verbose=-1, monotone_constraints=mono(feats), metric='binary_logloss')


# ---------------------------------------------------------------- 学習の表
def h_table():
    import p117_score as S
    Q, _ = S.h_queries()
    Q['molecule_id'] = Q.molecule_id.astype(str)
    e = pickle.load(open(os.path.join(PR, 'p120/e1h/e1h.pkl'), 'rb'))['res']
    parts = []
    for l in ('h', 'h_c1'):
        T = pd.read_parquet(os.path.join(FEAT, f'{l}.parquet')); T['lane'] = l
        parts.append(T)
    X = pd.concat(parts, ignore_index=True)
    X['qid'] = X.lane + ':' + X.molecule_id
    q = Q.set_index(['lane', 'molecule_id'])
    ix = pd.MultiIndex.from_arrays([X.lane, X.molecule_id])
    X['layer'] = q.layer.reindex(ix).values; X['cid'] = q.cid.reindex(ix).values; X['use'] = q.use.reindex(ix).fillna(False).values.astype(bool)
    pos_q = set(X.qid[X.y])
    gen51 = {f'h:{m}' for (l, m), r in e.items() if l == 'h' and r.get('has') and r.get('layer') == 'C2b' and bool(np.asarray(r['y'])[r['top_idx']].any())}
    noe1 = {f'{l}:{m}' for l in ('h', 'h_c1') for m in set(X.molecule_id[X.lane == l]) if not (e.get((l, m)) or {}).get('has')}
    X['in_pos'] = X.qid.isin(pos_q); X['gen51'] = X.qid.isin(gen51); X['noe1'] = X.qid.isin(noe1)
    X['f'] = X.cid.map(lambda c: zlib.crc32(str(c).encode()) % 5)
    base = X.use & X.in_pos & ~X.noe1
    cnt = dict(use_pos=X[X.use & X.in_pos].groupby('layer').qid.nunique().to_dict(), gen51=len(gen51 & set(X.qid[X.use & X.in_pos])),
               noe1_dropped=X[X.use & X.in_pos & X.noe1].groupby('layer').qid.nunique().to_dict(),
               main=X[base & ~X.gen51].groupby('layer').qid.nunique().to_dict(), keep51=X[base].groupby('layer').qid.nunique().to_dict())
    assert X.groupby('molecule_id').f.nunique().max() == 1, '同じ構造の class 1・2 が別の割り'
    return X, base, cnt


def weights(T, r):
    lw = {'C1': BASE_W['C1'], 'C2a': (1 - BASE_W['C1']) * r, 'C2b': (1 - BASE_W['C1']) * (1 - r)}
    nrow = T.groupby('qid').qid.transform('size').values
    nq = T.groupby('layer').qid.nunique().to_dict()
    w = T.layer.map(lambda ly: lw[ly] / nq[ly]).values / nrow
    return w / w.mean(), lw


def train(T, feats, seed, n, valid=None):
    import lightgbm as lgb
    w, _ = weights(T, valid['r'] if valid else T.attrs['r'])
    dtr = lgb.Dataset(T[feats], T.y.astype(int), weight=w, free_raw_data=False)
    if valid is None:
        return lgb.train(prm(feats, seed), dtr, num_boost_round=n)
    V = valid['V']; wv, _ = weights(V, valid['r'])
    dva = lgb.Dataset(V[feats], V.y.astype(int), weight=wv, reference=dtr)
    L = lgbm_rules()
    bst = lgb.train(prm(feats, seed), dtr, num_boost_round=L['num_boost_round_max'], valid_sets=[dva],
                    callbacks=[lgb.early_stopping(L['early_stopping_rounds'], verbose=False)])
    return bst


# ---------------------------------------------------------------- 採点
def ranks(F, score):
    """分子ごとに点の降順 (同点は A_a の順位)、metric key の重複を除いて上位 25 → 正解の順位 (0 = 外)"""
    D = pd.DataFrame(dict(m=F.molecule_id.values, s=score, a=F.A_a_rank.values, k=F.mkey.fillna('#' + F.key).values, y=F.y.values))
    D = D.sort_values(['m', 's', 'a'], ascending=[True, False, True], kind='stable')
    D = D.drop_duplicates(['m', 'k'], keep='first')
    D['pos'] = D.groupby('m').cumcount() + 1
    t = D[D.y & (D.pos <= 25)].groupby('m').pos.min()
    return t


def rr(r):
    r = np.asarray(r, float)
    return np.where(r > 0, 1.0 / np.maximum(r, 1), 0.0)


def h_oof_mrr(X, sc, rows):
    out = {}
    for ly in ('C1', 'C2a', 'C2b'):
        F = X[rows & (X.layer == ly)]
        t = ranks(F, sc[F.index])
        m = F.molecule_id.unique()
        out[ly] = dict(n=int(len(m)), mrr=float(rr(pd.Series(t).reindex(m).fillna(0).values).mean()))
    return out


# ---------------------------------------------------------------- rule
def k_s_table():
    """MB32 で動く分子の数 k ごとの s (動く分子の ΔRR を H′ 順 − v5 の分布から引く)。C1・C2b の SE は H′ 順 − v5 の bootstrap"""
    import p119_score as PS
    X = pd.read_parquet(os.path.join(PR, 'p119/s1_per_mol_final.parquet'))
    hp = {}
    for l in LANES9:
        F = pd.read_parquet(os.path.join(FEAT, f'{l}.parquet'))
        t = ranks(F, F.A_a.values)
        hp.update({(l, m): v for m, v in t.items()})
    X['hp'] = rr([hp.get((l, m), 0) for l, m in zip(X.lane, X.molecule_id)])
    c = PS.contrast(X, 'hp', 'base')
    mb = X[PS.cell_mask(X, 'C2a')]
    dd = (mb.hp - mb.base).values; mv = dd[dd != 0]
    rng = np.random.default_rng(20261102)
    tab = {}
    for k in (2, 4, 8, 12, 16, 20, 27, 32):
        se = [np.std(rng.choice(mv, size=(400, k), replace=True).sum(1) / 32) for _ in range(1)][0] if len(mv) else 0.0
        se_c2a = float(np.sqrt(np.mean(mv ** 2) * k) / 32) if len(mv) else 0.0
        s = float(np.sqrt((0.2 * c['C1']['se']) ** 2 + (0.3 * se_c2a) ** 2 + (0.3 * c['C2b']['se']) ** 2))
        tab[k] = dict(se_C2a=se_c2a, s=s, se_C2a_sim=float(se))
    return dict(hp_minus_v5={kk: (dict(d=v['d'], lo=v['lo'], hi=v['hi'], se=v['se'], n=v['n']) if isinstance(v, dict) and 'se' in v else None)
                             for kk, v in c.items() if kk in ('C1', 'C2a', 'C2b', 'C3', 'jnp_c1')} | dict(D3=c['D3']),
                mb32_moved=int(len(mv)), k_s=tab)


def stage_rule():
    X, base, cnt = h_table()
    log('学習の問い', cnt)
    arms = {}
    for a, cfg in ARMS.items():
        rows = base if cfg['keep51'] else (base & ~X.gen51)
        T = X[rows].reset_index(drop=True); T.attrs['r'] = cfg['r']
        nb, oof = [], np.full(len(X), np.nan)
        for k in range(5):
            tr, va = T[T.f != k], T[T.f == k]
            assert not (set(tr.cid) & set(va.cid))
            bst = train(tr, cfg['feats'], SEEDS8[0], None, valid=dict(V=va, r=cfg['r']))
            nb.append(int(bst.best_iteration))
            ev = X.index[rows & (X.f == k)]
            oof[ev] = bst.predict(X.loc[ev, cfg['feats']], num_iteration=bst.best_iteration)
        n = int(np.median(nb))
        arms[a] = dict(cfg, n_trees=n, n_trees_by_fold=nb, spread=float(max(nb) / max(min(nb), 1)),
                       h_oof=h_oof_mrr(X, pd.Series(oof, index=X.index), rows & ~X.gen51 & X.use))
        log(a, 'n_trees', n, nb, arms[a]['h_oof'])
    # H′ 順の H の OOF (床、同じ問い)
    hp_oof = h_oof_mrr(X, pd.Series(X.A_a.values, index=X.index), base & ~X.gen51 & X.use)
    ks = k_s_table()
    R = dict(prop='PROP-120', stage='p120-rule', frozen_before='β の panel の点 (9 lane・j_c1np) を見る前',
             train=dict(queries=cnt, lgbm={k: v for k, v in lgbm_rules().items() if k not in ('seeds',)}, seeds=SEEDS8, monotone='H′ と同じ (fz・fz_z・fz_gap・lib +1、rank_fz −1)',
                        layer_weights=BASE_W, r_corner='C1 0.25・C2a 0.75r・C2b 0.75(1−r)', inner_cv='H の兄弟の塊 crc32 % 5、seed 7、logloss の早期停止 100、本数 = 5 割りの中央値 (m1: ばらついても中央値)',
                        excluded='H の C2b で e1 の上位 60 に正解 (全部生成物) 51 問い (主)・e1 の群が無い問い・集合に正解が居ない問い'),
             features=dict(A=A_FEATS, Hp=F_HP, glice=F_GLICE, path=F_PATH, pop=['pop'], flags_excluded=True,
                           notes=['GL/ICE/frag の z は同じ分子式の群 (集合の中) で有限が 2 本以上のときだけ、欠けは NaN (c19 は 0 と置く)',
                                  'e2 の順位・e1/e2 の一致は入れない (K3 分岐 c)',
                                  'e1 (9 lane) = capture の M に v5 の ranker、(H) = p120/e1h の 5 割り × 4 seed の OOF (z の版は同じ Q の z の行)',
                                  'PC (9 lane) = p119/pc_deep の v5 の 25 本、(H・j_c1np) = p117/feat の jsonl の上位 25、pc_z = S − 0.25·知名度',
                                  '知名度: 9 lane・j_c1np = p117/feat の parquet、jnp_c1 = p121 A′、H = p120 a_out (同じ作り)。PubChem の entry が無い候補は NaN',
                                  'H の spectrum は collision_energy_orig 列が無い (ICE の入力が lane と少し違う)',
                                  'jnp_c1 は p121 A′ (lane の library で作り直した A の表、司令の追記) を使う']),
             arms=arms, h_prime_oof=hp_oof,
             arms_not_run=dict(beta_allow_c19='未測: v5 の再生器の c19 の入力に C の上位 80 を直に入れる改造が要る (記述の腕、範囲の費用を超える)。P7 は未検証',
                               beta_allow_jc1np='未測 (K4): J-c1np の e1_J− が作れない → 行 1 に入らない'),
             score=dict(final='C の点の降順 (同点は A_a の順位)、metric key の重複除去、上位 25', point='8 seed の RR の平均',
                        tau='SD(seed ごとの D3 の主 Δ) / √8', s='√(SE_boot² + τ²)', ci='点 ± 1.96 s',
                        cells='p119_score.CELLS (C1 = mm2a、C2a = mb32、C2b = e180_400 + rest1172) と D3 = 0.2·C1 + 0.3·C2a + 0.3·C2b',
                        j_c1np='β − lib の順 (lib 降順・同点は fz 降順)、250 分子、塊 = 分子 (j_np の塊の表を引かない、記述)、落とした数 = lib の順で上位 3 かつ β の 25 本の外',
                        identity='H1: s1_per_mol_final の base = rr(r_post_base) が全分子・集合の正解の在否が truth_in_set と全分子一致・α_d − v5 の D3 を再現'),
             lines=dict(row1=f'主 Δ ≥ {LINE} かつ CI 下端 > 0、MM2-A の G_C1 の点 ≥ {GUARD_C1}、J-c1np の守りの点 ≥ {GUARD_J} かつ落とした数 ≤ {DROP_MAX} (J-c1np が未測なら行 1 に入らない)、MB32 の 1 分子抜きの全部と INA 抜きで主 Δ ≥ {LINE}',
                        row3=f'主 Δ の CI 上端 < 0、または G_C1 の上端 < 0 かつ点 < {GUARD_C1}、または J-c1np の守りの上端 < 0 かつ点 < {GUARD_J}',
                        row2='それ以外。点 ≥ 0 かつ C1 の守りの点を通るなら段 2 を推奨、点 < 0 なら δ。J-c1np 未測を推奨文に書く',
                        beta_allow_note='β_allow の J-c1np は未測 → β_allow は行 1 に入らない (最大で行 2)'),
             predictions={'P1': '+0.006 (−0.004〜+0.015)', 'P2': 'G_C2b +0.015 (0〜+0.034)', 'P3': 'G_C1 0 (±0.010)', 'P4': 'G_C2a 0 (±0.04)',
                          'P5': 'β_deny − v5 −0.01〜−0.08 (C1・C2a で負)', 'P6': 'β_allow+pop − β_allow: 有名な正解の panel で +、C2b で ≈0〜−',
                          'P7': '(未測)', 'P8': '(β_allow 未測)、β_deny の J-c1np − lib は記述'},
             error_rates='§3.4 の表 (PROP doc) をそのまま使う。実測の MB32 で動く分子の数 k の列で読む', k_s=ks)
    os.makedirs(EVR, exist_ok=True)
    json.dump(R, open(os.path.join(EVR, 'rules.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    log('rules.json を書いた')


# ---------------------------------------------------------------- run
def stage_run():
    import p119_score as PS
    R = json.load(open(os.path.join(EVR, 'rules.json')))
    X, base, cnt = h_table()
    assert cnt['main'] == R['train']['queries']['main'], '学習の問いが rule と違う'
    lanes = LANES9 + ['j_c1np']
    FL = {l: pd.read_parquet(os.path.join(FEAT, f'{l}.parquet')) for l in lanes}
    os.makedirs(PRED, exist_ok=True)
    rk = {}       # (arm, seed) → {(lane, mid): r}
    for a, cfg in R['arms'].items():
        rows = base if cfg['keep51'] else (base & ~X.gen51)
        T = X[rows].reset_index(drop=True); T.attrs['r'] = cfg['r']
        for sd in SEEDS8:
            bst = train(T, cfg['feats'], sd, cfg['n_trees'])
            assert bst.current_iteration() == cfg['n_trees']
            d = {}
            for l in lanes:
                if l == 'j_c1np' and a not in J_ARMS:
                    continue
                F = FL[l]
                t = ranks(F, bst.predict(F[cfg['feats']]))
                d.update({(l, m): int(v) for m, v in t.items()})
            rk[(a, sd)] = d
        log(a, '8 seed 済み')
    pickle.dump(rk, open(os.path.join(PRED, 'ranks.pkl'), 'wb'))
    # 床・基準
    flo = {}
    for l in lanes:
        F = FL[l]
        flo.update({('hp', l, m): int(v) for m, v in ranks(F, F.A_a.values).items()})
        if l == 'j_c1np':
            o = F.lib.values * 1e6 + F.fz.values.clip(-1e5, 1e5) / 1e5   # lib 降順・同点は fz 降順
            flo.update({('lib', l, m): int(v) for m, v in ranks(F, o).items()})
            # lib の順で上位 3 の正解
            t3 = ranks(F, o)
            flo['lib_top3'] = {m for m, v in t3.items() if v <= 3}
    # ---- 9 lane の表
    S1 = pd.read_parquet(os.path.join(PR, 'p119/s1_per_mol_final.parquet'))
    tin = {(l, m) for l in LANES9 for m in set(FL[l].molecule_id[FL[l].y])}
    H1 = dict(base_eq_rr=bool(np.allclose(S1.base, rr(S1.r_post_base))),
              truth_in_set_mismatch=int(sum(((l, m) in tin) != bool(t) for l, m, t in zip(S1.lane, S1.molecule_id, S1.truth_in_set))))
    key = list(zip(S1.lane, S1.molecule_id))
    S1['hp'] = rr([flo.get(('hp',) + k, 0) for k in key])
    for a in R['arms']:
        per = np.array([rr([rk[(a, sd)].get(k, 0) for k in key]) for sd in SEEDS8])
        S1[a] = per.mean(0)
        for i, sd in enumerate(SEEDS8):
            S1[f'{a}_s{sd}'] = per[i]
        S1['r_post_' + a] = np.round(np.array([[rk[(a, sd)].get(k, 0) for k in key] for sd in SEEDS8]).mean(0), 3)
    ad = PS.contrast(S1, 'alpha_d', 'base')
    H1['alpha_d_D3'] = ad['D3']['d']
    H1['alpha_d_D3_p119'] = 0.0056
    assert H1['base_eq_rr'] and H1['truth_in_set_mismatch'] == 0, ('H1', H1)

    def d3pt(col):
        return sum(PS.W[c] * float((S1.loc[PS.cell_mask(S1, c), col] - S1.loc[PS.cell_mask(S1, c), 'base']).mean()) for c in PS.W)

    def c1pt(col):
        mk = PS.cell_mask(S1, 'C1')
        return float((S1.loc[mk, col] - S1.loc[mk, 'base']).mean())
    res = dict(H1=H1, contrasts={}, vs_alpha_d={}, layers={}, rows={})
    mbm = PS.cell_mask(S1, 'C2a')
    for a in list(R['arms']) + ['hp']:
        c = PS.contrast(S1, a, 'base')
        if a in R['arms']:
            ps = np.array([d3pt(f'{a}_s{sd}') for sd in SEEDS8]); tau = float(ps.std(ddof=1) / np.sqrt(8))
            pc1 = np.array([c1pt(f'{a}_s{sd}') for sd in SEEDS8]); tau1 = float(pc1.std(ddof=1) / np.sqrt(8))
        else:
            tau = tau1 = 0.0
        s = float(np.sqrt(c['D3']['s'] ** 2 + tau ** 2)); s1 = float(np.sqrt(c['C1']['se'] ** 2 + tau1 ** 2))
        X2 = S1[~(mbm & (S1.molecule_id == INA))]
        ina = sum(PS.W[cc] * float((X2.loc[PS.cell_mask(X2, cc), a] - X2.loc[PS.cell_mask(X2, cc), 'base']).mean()) for cc in PS.W)
        c['D3'].update(tau=tau, s_total=s, lo_n=c['D3']['d'] - 1.96 * s, hi_n=c['D3']['d'] + 1.96 * s, ina_out=float(ina),
                       moved_mb32=int(((S1.loc[mbm, a] - S1.loc[mbm, 'base']).abs() > 1e-9).sum()))
        c['C1'].update(tau=tau1, s_total=s1, hi_n=c['C1']['d'] + 1.96 * s1)
        res['contrasts'][a] = c
        res['vs_alpha_d'][a] = PS.contrast(S1, a, 'alpha_d')['D3']
        S1['r_post_hp'] = [flo.get(('hp',) + k, 0) for k in key]
        res['layers'][a] = {cc: PS.split_mrr(S1, a if a != 'hp' else 'hp', cc) if ('r_post_' + a) in S1 else None for cc in PS.CELLS}
    res['layers']['base'] = {cc: PS.split_mrr(S1, 'base', cc) for cc in PS.CELLS}
    # ---- J-c1np (β_deny・H′ 順 − lib の順)
    F = FL['j_c1np']; mids = sorted(F.molecule_id.unique())
    lib = rr([flo.get(('lib', 'j_c1np', m), 0) for m in mids])
    J = dict(n=len(mids), lib_mrr=float(lib.mean()))
    rng = np.random.default_rng(20261103)
    bi = rng.integers(0, len(mids), size=(2000, len(mids)))
    for a in J_ARMS + ['hp']:
        if a == 'hp':
            v = rr([flo.get(('hp', 'j_c1np', m), 0) for m in mids]); per = None
        else:
            per = np.array([rr([rk[(a, sd)].get(('j_c1np', m), 0) for m in mids]) for sd in SEEDS8]); v = per.mean(0)
        d = v - lib; b = d[bi].mean(1)
        tau = float((per - lib).mean(1).std(ddof=1) / np.sqrt(8)) if per is not None else 0.0
        s = float(np.sqrt(b.std() ** 2 + tau ** 2))
        drop = int(sum(1 for i, m in enumerate(mids) if m in flo['lib_top3'] and v[i] == 0)) if per is None else \
            float(np.mean([sum(1 for m in flo['lib_top3'] if rk[(a, sd)].get(('j_c1np', m), 0) == 0) for sd in SEEDS8]))
        J[a] = dict(mrr=float(v.mean()), d=float(d.mean()), se=float(b.std()), tau=tau, lo=float(d.mean() - 1.96 * s), hi=float(d.mean() + 1.96 * s), dropped=drop)
    res['j_c1np'] = J
    # ---- 行 (β_allow)
    c = res['contrasts']['beta_allow']; D = c['D3']
    r3 = D['hi_n'] < 0 or (c['C1']['hi_n'] < 0 and c['C1']['d'] < GUARD_C1)
    r1_parts = dict(d=D['d'] >= LINE, lo=D['lo_n'] > 0, c1=c['C1']['d'] >= GUARD_C1, jc1np=False, loo=c['mb32_loo']['min'] >= LINE, ina=D['ina_out'] >= LINE)
    row = 3 if r3 else (1 if all(r1_parts.values()) else 2)
    rec = None
    if row == 2:
        rec = '段 2 を推奨 (J-c1np 未測)' if (D['d'] >= 0 and c['C1']['d'] >= GUARD_C1) else 'δ へ (J-c1np 未測)'
    res['rows']['beta_allow'] = dict(row=row, r1_parts=r1_parts, r3=r3, recommend=rec, note='β_allow の J-c1np は未測 (K4) → 行 1 に入らない')
    os.makedirs(EVS, exist_ok=True)
    json.dump(res, open(os.path.join(EVS, 's1.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    keep = ['lane', 'molecule_id', 'panel', 'layer', 'base', 'alpha_d', 'hp'] + list(R['arms'])
    S1[keep].to_parquet(os.path.join(PRED, 'per_mol.parquet'), index=False)
    log('s1.json を書いた', json.dumps(dict(row=res['rows']['beta_allow'], D3=D, C1=c['C1']['d']), ensure_ascii=False, default=float))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['rule', 'run'])
    a = ap.parse_args()
    stage_rule() if a.stage == 'rule' else stage_run()
