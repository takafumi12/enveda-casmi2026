"""PROP-114 段 2b の集計 (.venv、CPU)。p114_replay の rows (腕 × 分子の正解の順位) を読み、規則 (rules.json・rules_amend.json) どおりに:
--stage id    : p114-id (identity・ID 腕・base_end・被覆) を全 spec で集める
--stage map   : p114-map = 段の量 Δ_s,c (真の層ごと、塊の paired bootstrap 10,000)・触った分子・床 (tie20)・§3.1 の分類と予言の照らし・D(f) と r*・
                連鎖 (e1→c15→c19→XF→post)・§3.4 の 2/3・§3.7 不変性・損の分解 (rules_amend loss_decomp)
--stage thr   : p114-thr = §3.2 (半分 A/B、較正 = e180+rest の base − 腕の符号、読むのは較正を通った promote_rel・gl_lam だけ)
--stage calib : p114-calib = §3.6 (経路ごとの確度の 5 bin、engine 2 は順位の量 = rules_amend calib36_engine2) と §3.7 の較正の並べ
腕の行は data/processed/p114/replay/<spec>/map/rows.parquet。GL2 の add の後に再生した腕は <spec>/map_add/rows.parquet で置き換える (§3.4 の 6)。
塊: MM2-A = mm2_split_v1 の cluster (key = tk)、E180 400 + rest1172 = 合わせて Tc ≥ 0.85 の union-find (p114_proxy と同じ、auc_per_molecule の cluster)、
    MB32・jnp_c1 = 各 panel の中で同じ規則 (p110_panel.clusters)。
出力: experiments/evidence/p114-{id,map,thr,calib}/*.json (集計だけ。分子ごとの表は data/processed/p114/ に)
usage: scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p114_map.py --stage map
"""
import argparse, json, os, pickle, sys
from collections import Counter

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import p114_spec as SP  # noqa: E402
from srcload import load as _p132_load, guard as _p132_guard  # noqa: E402  (PROP-132 R1)
_J = _p132_load('judge')   # 判定の統計 (src/casmi/judge.py、_v114)

EVR = os.path.join(ROOT, 'experiments/evidence')
RULES = json.load(open(os.path.join(EVR, 'p114-rule/rules.json')))
AMEND = json.load(open(os.path.join(EVR, 'p114-rule/rules_amend.json')))
NB = int(os.environ.get('P114_NB', '10000'))
SPECS = os.environ['P114_SPECS'].split(',') if os.environ.get('P114_SPECS') else SP.SPECS   # 試験用に絞る (本走は全 spec)
SEED = 20261031
DMIN = {'C1': 0.0125, 'C2a': 0.031, 'C2b': 0.0083, 'C3': 0.022, 'C2': 0.005}
# 段の量: (名前, A の腕, B の腕) で Δ = RR(A) − RR(B)。I は別に
STAGES = [('frame_promote', 'base', 'noframe'), ('promote', 'base', 'nopromo'), ('frame', 'nopromo', 'noframe'), ('rrf', 'base', 'norrf'),
          ('engine2', 'base', 'noe2'), ('c19', 'base', 'noc19'), ('xf', 'base', 'noxf'), ('r2', 'base', 'nor2'), ('gate107', 'gate107', 'base'),
          ('promote_rrf2', 'base', 'nopromo_norrf')]
JUDGE = {r['stage']: r['judge'] for r in RULES['roles']}
PRED = {r['stage']: r['pred'] for r in RULES['roles']}
# 層ごとに読める panel (rules.json usable、C3 は記述、jnp_c1 は害の符号だけ)
CELL_PANELS = {'C1': ['mm2a'], 'C2a': ['mb32'], 'C2b': ['e180_400', 'rest1172'], 'C2': ['mb32', 'e180_400', 'rest1172'], 'C3': ['e180_400', 'rest1172']}
LAYER_OF = {'C1': ['C1'], 'C2a': ['C2a'], 'C2b': ['C2b'], 'C2': ['C2a', 'C2b'], 'C3': ['C3']}
USABLE = {'frame': 'frame_promote', 'promote': 'frame_promote', 'rrf': 'rrf_engine2_r2', 'engine2': 'rrf_engine2_r2', 'r2': 'rrf_engine2_r2',
          'c19': 'c19_xf', 'xf': 'c19_xf'}


rr = _J.rr


# ------------------------------------------------------------------ 読み込み
def load_rows(tag='map'):
    out = []
    for s in SPECS:
        f = os.path.join(SP.OUT, 'replay', s, tag, 'rows.parquet')
        assert os.path.exists(f), f'{s}: rows が無い ({f})'
        R = pd.read_parquet(f)
        fa = os.path.join(SP.OUT, 'replay', s, tag + '_add', 'rows.parquet')
        if os.path.exists(fa):
            A = pd.read_parquet(fa)
            A = A[A.arm != 'base']
            R = pd.concat([R[~R.arm.isin(set(A.arm))], A], ignore_index=True)
        R['lane'] = s
        R['panel'] = SP.LAYER[s]
        out.append(R)
    R = pd.concat(out, ignore_index=True)
    R['rr'] = rr(R.r_post)
    return R


def load_mol():
    M = pd.read_parquet(os.path.join(SP.OUT, 'member.parquet'))
    M['molecule_id'] = M.molecule_id.astype(str)
    A = pd.read_parquet(os.path.join(SP.OUT, 'auc_per_molecule.parquet'))[['lane', 'molecule_id', 'cluster']]
    A['molecule_id'] = A.molecule_id.astype(str)
    M = M.merge(A, on=['lane', 'molecule_id'], how='left')
    M['cl'] = None
    er = M.panel.isin(['e180_400', 'rest1172'])
    assert M.loc[er, 'cluster'].notna().all(), 'e180・rest の塊が欠ける'
    M.loc[er, 'cl'] = 'er_' + M.loc[er, 'cluster'].astype(int).astype(str)
    S = pd.read_parquet(os.path.join(SP.PR, 'p110/mm2_split_v1.parquet'))
    cm = dict(zip(S.key, S.cluster))
    mm = M.panel == 'mm2a'
    assert M.loc[mm, 'tk'].map(cm).notna().all(), 'MM2-A の塊が欠ける'
    M.loc[mm, 'cl'] = 'mm_' + M.loc[mm, 'tk'].map(cm).astype(int).astype(str)
    from p110_panel import clusters
    for p in ('mb32', 'jnp_c1'):
        ix = M.index[M.panel == p]
        root, _ = clusters(M.loc[ix, 'tk'].tolist(), M.loc[ix, 'smiles'].tolist(), M.loc[ix, 'tk'].tolist())
        M.loc[ix, 'cl'] = [f'{p}_{r}' for r in root]
    assert M.cl.notna().all()
    return M[['panel', 'lane', 'molecule_id', 'tk', 'smiles', 'layer', 'ctype', 'has_mh', 'cl']]


def wide(R, M, col='rr'):
    W = R.pivot_table(index=['lane', 'molecule_id'], columns='arm', values=col, aggfunc='first')
    W = W.reset_index().merge(M, on=['lane', 'molecule_id'], how='left')
    assert W.layer.notna().all(), 'rows の分子が member に無い'
    return W


# ------------------------------------------------------------------ bootstrap
class Boot(_J.BootV114):
    """塊の bootstrap (塊ごとの和と数で、同じ index を腕の間で共有 = paired)。class path は p114_map.Boot のまま (pickle)"""
    def __init__(self, groups, n=NB, seed=SEED):
        super().__init__(groups, n, seed)


def summ(d, groups, seed=SEED):
    return _J.summ_v114(d, groups, seed, Boot)


def cell_mask(W, c):
    return _J.cell_mask_v114(W, c, CELL_PANELS, LAYER_OF)


# ------------------------------------------------------------------ id
def stage_id():
    res = {}
    for s in SPECS:
        for tag in ('map', 'map_add'):
            f = os.path.join(SP.OUT, 'replay', s, tag, 'meta.json')
            if not os.path.exists(f):
                continue
            m = json.load(open(f))
            b = [x for x in m['metas'] if x['arm'] == 'base'][0]
            cov = {x['arm']: dict(miss_c19=x['n_miss_mol'], gl2=x['n_gl2_miss'], d_c19=x['n_miss_mol'] - b['n_miss_mol'], d_gl2=x['n_gl2_miss'] - b['n_gl2_miss'])
                   for x in m['metas']}
            over = sorted(a for a, v in cov.items() if v['d_c19'] > 5 or v['d_gl2'] > 5)
            mb = b['miss']
            res[f'{s}/{tag}'] = dict(n_mol=m['n_mol'], identity=m['identity'], check=m['check'], n_arms=m['n_arms'], base_miss=mb,
                                     base_cov_ice=1 - mb['ice_missing'] / max(mb['ice_cand'], 1), base_cov_gl=1 - mb['gl_missing'] / max(mb['gl_cand'], 1),
                                     over_arms=over, cov=cov, info=m['info'], secs_total=m['secs_total'])
    od = os.path.join(EVR, 'p114-id'); os.makedirs(od, exist_ok=True)
    json.dump(res, open(os.path.join(od, 'id.json'), 'w'), indent=1, ensure_ascii=False)
    for k, v in res.items():
        print(k, 'identity', v['identity'] and v['identity']['n_diff'], 'check_bad', [a for a, c in v['check'].items() if c['n_diff_post'] or c['n_diff_kseq']],
              'cov_ice %.3f gl %.3f' % (v['base_cov_ice'], v['base_cov_gl']), 'over', v['over_arms'])


# ------------------------------------------------------------------ map
def stage_quantities(W, K):
    """段の量 Δ (分子ごと) と触った (kseq の違い)"""
    Q, T = {}, {}
    for nm, a, b in STAGES:
        Q[nm] = W[a].values - W[b].values
        T[nm] = K[a].values != K[b].values
    Q['I'] = Q['promote'] + Q['rrf'] - Q['promote_rrf2']
    T['I'] = T['promote'] | T['rrf'] | T['promote_rrf2']
    return Q, T


def floor_rms(W, mask):
    ties = [c for c in W.columns if str(c).startswith('tie')]
    v = []
    for i in range(len(ties)):
        for j in range(i + 1, len(ties)):
            v.append((W.loc[mask, ties[i]] - W.loc[mask, ties[j]]).mean())
    return float(np.sqrt(np.mean(np.square(v)))) if v else None


def classify(st, cells):
    """§3.1: cells[c] = summ + touched。使えないマス (C3・枠/昇格の C1) は分類に使わない"""
    j = JUDGE[st]
    use = [c for c in ('C1', 'C2a', 'C2b', 'C3', 'C2') if c != 'C3' and not (USABLE.get(st) == 'frame_promote' and c == 'C1')]
    others = [c for c in use if c != j and not (j == 'C2' and c in ('C2a', 'C2b')) and not (c == 'C2' and j != 'C2')]   # C2 は C2a ∪ C2b の和なので重ねない
    J = cells[j]
    mark = [c for c in others if cells[c].get('n', 0) and cells[c]['touched'] >= 10 and cells[c]['hi'] < 0]
    pos = lambda c: cells[c].get('n', 0) and cells[c]['d'] >= DMIN[c] and cells[c]['lo'] > 0
    if not J.get('n'):
        cls = '判別できない'
    elif pos(j):
        cls = '役割どおり'
    elif J['d'] <= 0 and any(pos(c) for c in others):
        cls = '役割違い'
    elif J['touched'] / J['n'] < 0.05 or (J['lo'] > -DMIN[j] and J['hi'] < DMIN[j]):
        cls = '働かない'
    else:
        cls = '判別できない'
    return dict(judge=j, cls=cls, mark_out_of_role_loss=mark, other_pos=[c for c in others if pos(c)])


def pred_tally(st, cells):
    p = PRED.get(st) or {}
    out = {}
    for c, s in p.items():
        if c not in cells or not cells[c].get('n') or s == '?':
            continue
        x = cells[c]
        if s == '+':
            out[c] = dict(pred=s, agree=bool(x['d'] > 0), reverse_ci=bool(x['hi'] < 0))
        elif s == '-':
            out[c] = dict(pred=s, agree=bool(x['d'] < 0), reverse_ci=bool(x['lo'] > 0))
        else:
            out[c] = dict(pred=s, agree=bool(abs(x['d']) < DMIN[c]), reverse_ci=bool((x['lo'] > 0 or x['hi'] < 0) and abs(x['d']) >= DMIN[c]))
    return out


def dof(cells):
    """D(f) = f1 Δ_C1 + f2 (r Δ_C2a + (1−r) Δ_C2b) + f3 Δ_C3。r* = 符号が変わる r"""
    d = {c: cells[c].get('d') for c in ('C1', 'C2a', 'C2b', 'C3')}
    if any(v is None for v in d.values()):
        return dict(note='0 分子の層があり仮定で埋めない', d=d)
    out = []
    for f1 in (0.1, 0.2, 0.3):
        for f3 in (0.1, 0.2, 0.3):
            f2 = 1 - f1 - f3
            Dr = {r: f1 * d['C1'] + f2 * (r * d['C2a'] + (1 - r) * d['C2b']) + f3 * d['C3'] for r in (0.2, 0.5, 0.8)}
            den = f2 * (d['C2a'] - d['C2b'])
            rs = -(f1 * d['C1'] + f3 * d['C3'] + f2 * d['C2b']) / den if den else None
            out.append(dict(f1=f1, f3=f3, D=Dr, r_star=rs, r_star_in=bool(rs is not None and 0.2 <= rs <= 0.8)))
    return dict(grid=out, center=[o for o in out if o['f1'] == 0.2 and o['f3'] == 0.2][0])


def loss_states(lane, keys, base, pc, eng, W_r, W_top, arm, tau):
    """分子ごとの状態 (hit・pool_out・isomer・formula)。rules_amend loss_decomp + loss_decomp_detail"""
    st = []
    for m, r, top in zip(W_r.index, W_r.values, W_top.values):
        kk = keys[m]
        if r == 1:
            st.append('hit'); continue
        if r == 0:
            U = list(base[m][0])
            if arm != 'noframe' and base[m][2] < tau:
                U += (pc.get(m) or {}).get('pc') or []
            e = (eng.get(m) or {}).get('smiles') or []
            U += e[:1] if arm in ('norrf', 'nopromo_norrf') else [] if arm == 'noe2' else e
            if not any(kk['C'].get(s) == kk['tc'] and kk['K'].get(s) == kk['tk'] for s in U if s):
                st.append('pool_out'); continue
        st.append('isomer' if top and kk['C'].get(top) == kk['tc'] else 'formula')
    return st


def stage_map():
    R = load_rows(); M = load_mol()
    W = wide(R, M, 'rr'); K = wide(R, M, 'kseq')
    _bad = cov_bad(); _st = {x for _, a, b in STAGES for x in (a, b)}
    assert not any(_st & v for v in _bad.values()), f'段の腕に被覆を通らない腕がある (§3.4 の 6): {_bad}'
    assert (K.lane.values == W.lane.values).all() and (K.molecule_id.values == W.molecule_id.values).all()
    for c in ('r_e1', 'r_v4', 'r_c19', 'r_xf', 'r_post'):
        b = R[R.arm == 'base'].set_index(['lane', 'molecule_id'])[c]
        W['base_' + c] = b.reindex(pd.MultiIndex.from_frame(W[['lane', 'molecule_id']])).values
    Q, T = stage_quantities(W, K)
    res = dict(n=W.groupby(['panel', 'layer']).size().astype(int).reset_index().values.tolist(), stages={}, health={})
    # §3.4 の 3: 抜いた腕で触った分子 > 0 (spec ごと)
    h3 = {}
    for nm in ('frame_promote', 'promote', 'rrf', 'engine2', 'c19', 'xf', 'r2'):
        h3[nm] = {s: int(T[nm][W.lane.values == s].sum()) for s in SPECS}
    res['health']['3_touched_by_spec'] = h3
    res['health']['3_zero'] = [(nm, s) for nm, d in h3.items() for s, v in d.items() if v == 0]
    # §3.4 の 2: 連鎖の増分の和 = post − e1 (恒等式、分子ごと)
    ch = [rr(W['base_r_' + c]) for c in ('e1', 'v4', 'c19', 'xf', 'post')]
    inc = [ch[i + 1] - ch[i] for i in range(4)]
    assert np.abs(sum(inc) - (ch[-1] - ch[0])).max() < 1e-12
    res['health']['2_chain_identity'] = 'ok (分子ごとに |和 − (post − e1)| < 1e-12)'
    # 段 × 層
    cellnames = ['C1', 'C2a', 'C2b', 'C3', 'C2', 'jnp_c1']
    masks = {c: cell_mask(W, c) for c in cellnames if c != 'jnp_c1'}
    masks['jnp_c1'] = (W.panel == 'jnp_c1').values
    res['floor'] = {c: floor_rms(W, masks[c]) for c in masks}
    for nm in list(Q):
        cells = {}
        for c, mk in masks.items():
            mk = np.asarray(mk)
            x = summ(Q[nm][mk], W.cl.values[mk], seed=SEED + cellnames.index(c))
            if x['n']:
                x['touched'] = int(T[nm][mk].sum()); x['touched_frac'] = x['touched'] / x['n']
            cells[c] = x
        # panel ごと (記述)
        per_panel = {}
        for (p, l), ix in W.groupby(['panel', 'layer']).groups.items():
            ix = np.asarray(list(ix))
            x = summ(Q[nm][ix], W.cl.values[ix], seed=SEED + 7)
            x['touched'] = int(T[nm][ix].sum())
            per_panel[f'{p}|{l}'] = x
        d = dict(cells=cells, per_panel=per_panel)
        if nm in JUDGE:
            d['classify'] = classify(nm, cells)
            d['pred'] = pred_tally(nm, cells)
            d['dof'] = dof(cells)
        res['stages'][nm] = d
    # 連鎖 (base の段の境目の平均 RR と増分、層ごと)
    res['chain'] = {}
    for c, mk in masks.items():
        mk = np.asarray(mk)
        lv = {s: float(ch[i][mk].mean()) for i, s in enumerate(('e1', 'c15', 'c19', 'xf', 'post'))}
        incs = {f'{a}->{b}': summ(inc[i][mk], W.cl.values[mk]) for i, (a, b) in enumerate((('e1', 'c15'), ('c15', 'c19'), ('c19', 'xf'), ('xf', 'post')))}
        res['chain'][c] = dict(level=lv, inc=incs)
    # 予言の照らしの集計
    tal = [(st, c, v) for st, d in res['stages'].items() if 'pred' in d for c, v in d['pred'].items()]
    res['pred_tally'] = dict(n=len(tal), agree=sum(v['agree'] for _, _, v in tal), reverse_ci=sum(v['reverse_ci'] for _, _, v in tal),
                             reverse_list=[(s, c) for s, c, v in tal if v['reverse_ci']])
    # §3.3 (i) の C2b ↔ C3 (3H は閉じたので記述: 層ごとに独立の bootstrap の差)
    res['contrast_C2b_C3'] = {}
    for nm in Q:
        a, b = np.asarray(masks['C2b']), np.asarray(masks['C3'])
        ba = Boot(W.cl.values[a], seed=1).mean(Q[nm][a]); bb = Boot(W.cl.values[b], seed=2).mean(Q[nm][b])
        df = ba - bb
        res['contrast_C2b_C3'][nm] = dict(d=float(Q[nm][a].mean() - Q[nm][b].mean()), lo=float(np.percentile(df, 2.5)), hi=float(np.percentile(df, 97.5)))
    # 損の分解
    res['loss_decomp'] = loss_decomp(R, W, Q)
    # §3.7 不変性
    res['invariance'] = invariance(W, Q)
    od = os.path.join(EVR, 'p114-map'); os.makedirs(od, exist_ok=True)
    json.dump(res, open(os.path.join(od, 'map.json'), 'w'), indent=1, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
    pd.DataFrame({'lane': W.lane, 'molecule_id': W.molecule_id, **{f'd_{k}': v for k, v in Q.items()}}).to_parquet(os.path.join(SP.OUT, 'map_per_molecule.parquet'))
    for nm, d in res['stages'].items():
        cs = d['cells']
        if not all(k in cs[c] for c in cs if cs[c].get('n') for k in ('d',)):
            continue
        line = ' '.join(f"{c}:{cs[c]['d']:+.4f}[{cs[c]['lo']:+.4f},{cs[c]['hi']:+.4f}]t{cs[c]['touched']}" for c in ('C1', 'C2a', 'C2b', 'C3', 'jnp_c1') if cs[c].get('n'))
        print(f"{nm:14s} {d.get('classify', {}).get('cls', '')} {d.get('classify', {}).get('mark_out_of_role_loss', '')} {line}")
    print('floor', res['floor']); print('pred', res['pred_tally']); print('health3 zero', res['health']['3_zero'])


def loss_decomp(R, W, Q):
    out = {}
    tops = R.pivot_table(index=['lane', 'molecule_id'], columns='arm', values='top1', aggfunc='first')
    rk = R.pivot_table(index=['lane', 'molecule_id'], columns='arm', values='r_post', aggfunc='first')
    states = {}
    for s in SPECS:
        sp = SP.spec(s)
        keys = pickle.load(open(os.path.join(SP.OUT, 'keys', f'{s}.pkl'), 'rb'))
        base = pickle.load(open(os.path.join(SP.OUT, 'base_v5', f'{s}.pkl'), 'rb'))
        pc = json.load(open(os.path.join(sp['kw'], 'pc_lists.json')))
        eng = json.load(open(os.path.join(sp['kw'], 'eng_lists.json')))
        for arm in ('base', 'noframe', 'nopromo', 'norrf', 'noe2', 'nopromo_norrf', 'noc19', 'noxf', 'nor2', 'gate107'):
            r = rk.loc[s][arm]; t = tops.loc[s][arm]
            states.setdefault(arm, {}).update({(s, m): v for m, v in zip(r.index, loss_states(s, keys, base, pc, eng, r, t, arm, 0.9))})
    idx = list(zip(W.lane, W.molecule_id))
    for nm, a, b in STAGES:
        if a not in states or b not in states:
            continue
        SA = np.array([states[a][i] for i in idx]); SB = np.array([states[b][i] for i in idx])
        d = Q[nm]
        cell = {}
        for c in ('C1', 'C2a', 'C2b', 'C3', 'jnp_c1'):
            mk = np.asarray(cell_mask(W, c)) if c != 'jnp_c1' else (W.panel == 'jnp_c1').values
            n = int(mk.sum())
            if not n:
                continue
            tr = Counter(zip(SA[mk], SB[mk]))
            contrib = {f'{x}<-{y}': float(d[mk][(SA[mk] == x) & (SB[mk] == y)].sum() / n) for (x, y) in tr}
            assert abs(sum(contrib.values()) - d[mk].mean()) < 1e-9
            byB = {}; byA = {}
            for k, v in contrib.items():
                x, y = k.split('<-'); byB[y] = byB.get(y, 0) + v; byA[x] = byA.get(x, 0) + v
            cell[c] = dict(n=n, delta=float(d[mk].mean()), by_B_state=byB, by_A_state=byA, transitions={f'{x}<-{y}': int(v) for (x, y), v in tr.items()},
                           contrib=contrib, states_A=dict(Counter(SA[mk])), states_B=dict(Counter(SB[mk])))
        out[nm] = cell
    return out


def invariance(W, Q):
    groups = {'C1': (['mm2a', 'jnp_c1'], ['C1']), 'C2': (['mb32', 'e180_400', 'rest1172'], ['C2a', 'C2b']), 'C2b': (['e180_400', 'rest1172'], ['C2b'])}
    res = {}; tally = Counter(); nexp = 0.0
    for nm in ('frame_promote', 'promote', 'frame', 'rrf', 'engine2', 'c19', 'xf', 'r2', 'gate107'):
        rows = []
        for g, (pans, lays) in groups.items():
            for ct in ('peptide', 'lipid', 'np', 'other'):
                for mh in (True, False):
                    per = {}
                    for p in pans:
                        mk = ((W.panel == p) & W.layer.isin(lays) & (W.ctype == ct) & (W.has_mh == mh)).values
                        per[p] = summ(Q[nm][mk], W.cl.values[mk], seed=11) if mk.sum() else dict(n=0)
                    if all(per[p]['n'] == 0 for p in pans):
                        continue
                    if any(per[p]['n'] < 10 for p in pans):
                        rd = '判別できない'
                    else:
                        sg = [np.sign(per[p]['d']) for p in pans]
                        sig = [(per[p]['lo'] > 0) - (per[p]['hi'] < 0) for p in pans]
                        if len({s for s in sig if s}) == 2:
                            rd = '逆向き'
                        elif all(s == sg[0] and s != 0 for s in sg) and any(x == sg[0] for x in sig):
                            rd = '揃う'
                        else:
                            rd = '判別できない'
                        k = len(pans)
                        nexp += 2 * (0.5 ** k - 0.475 ** k)
                    tally[rd] += 1
                    rows.append(dict(group=g, ctype=ct, mh=mh, read=rd, per={p: {kk: per[p].get(kk) for kk in ('n', 'd', 'lo', 'hi')} for p in pans}))
        res[nm] = rows
    return dict(cells=res, tally=dict(tally), expected_false_aligned=round(nexp, 2),
                note='「揃う」の偽の期待 = 判定できたマスごとに 2(0.5^k − 0.475^k) の和 (点の符号が独立で CI の片側 2.5%)')


# ------------------------------------------------------------------ thr (§3.2)
KNOBS = {   # knob: [(腕, 値)] 今の値 = base
    'promote_rel_x': [('promote_rel_x0.5', 0.5), ('base', 1.0), ('promote_rel_x2.0', 2.0), ('promote_rel_xinf', 'inf')],
    'gl_lam': [('gl_lam0.0', 0.0), ('gl_lam0.5', 0.5), ('base', 1.0), ('gl_lam1.5', 1.5)],
    'rrf_k': [('rrf_k1.0', 1.0), ('base', 3.0), ('rrf_k10.0', 10.0), ('rrf_k30.0', 30.0)],
    'rrf_w2': [('norrf', 0.0), ('rrf_w20.3', 0.3), ('base', 0.6), ('rrf_w21.0', 1.0)],
    'agg_rel_x': [('agg_rel_x0.5', 0.5), ('base', 1.0), ('agg_rel_x2.0', 2.0), ('agg_rel_xinf', 'inf')],
    'lib_tau': [('lib_tau0.8', 0.8), ('base', 0.9), ('lib_tau0.95', 0.95), ('lib_tau1.0', 1.0)],
    'fraggap': [('fraggap0.0', 0.0), ('base', 0.5), ('fraggap1.0', 1.0)],
    'xf_z': [('xf_z0.5', 0.5), ('base', 1.0), ('xf_z1.5', 1.5), ('xf_zinf', 'inf')],
}
READ = ('promote_rel_x', 'gl_lam')   # 較正を通ったら読む (rules_amend calib_rule_32)


def cov_bad():
    """§3.4 の 6: add の後も被覆を通らない (spec, 腕) → panel ごとの読まない腕 (p114-id の id.json、map_add があればそちら)"""
    I = json.load(open(os.path.join(EVR, 'p114-id', 'id.json')))
    bad = {}
    for s in SPECS:
        k = f'{s}/map_add' if f'{s}/map_add' in I else f'{s}/map'
        assert k in I, f'{s}: id.json に無い (先に --stage id)'
        bad.setdefault(SP.LAYER[s], set()).update(I[k]['over_arms'])
    return bad


def stage_thr():
    R = load_rows(); M = load_mol(); W = wide(R, M, 'rr')
    BAD = cov_bad()
    excluded = {}
    er = W.panel.isin(['e180_400', 'rest1172']).values
    calib = {}
    for arm, lb in (('promote_rel_x1.6667', 0.004), ('gl_lam1.3', 0.014), ('nor2', 0.002)):
        x = summ(W.loc[er, 'base'].values - W.loc[er, arm].values, W.cl.values[er], seed=3)
        calib[arm] = dict(base_minus_arm=x, lb_dir=lb, same_dir=bool(x['d'] > 0))
    ok = {'promote_rel_x': calib['promote_rel_x1.6667']['same_dir'], 'gl_lam': calib['gl_lam1.3']['same_dir']}
    # 半分 A/B (塊を seed 0 で)
    cl = np.unique(W.cl.values)
    half = dict(zip(cl, np.random.default_rng(0).integers(0, 2, len(cl))))
    H = W.cl.map(half).values
    layers = {'C1': (W.panel == 'mm2a').values, 'C2b': (W.panel.isin(['e180_400', 'rest1172']) & (W.layer == 'C2b')).values}
    out = {}
    for kn, arms in KNOBS.items():
        lay = {}
        for c, mk in layers.items():
            if not mk.sum():
                continue
            pans = set(W.panel.values[mk])
            drop = sorted({a for a, _ in arms if any(a in BAD.get(pn, ()) for pn in pans)})
            if drop:
                excluded[f'{kn}|{c}'] = drop
            arms_c = [x for x in arms if x[0] not in drop]

            def pick(h, arms=arms_c):
                mm = mk & (H == h)
                return max(arms, key=lambda a: W.loc[mm, a[0]].mean())
            r = {}
            for hs, hr in ((0, 1), (1, 0)):
                best = pick(hs)
                mm = mk & (H == hr)
                r[f'choose{hs}_read{hr}'] = dict(best=best[1], **summ(W.loc[mm, best[0]].values - W.loc[mm, 'base'].values, W.cl.values[mm], seed=5))
            a, b = r['choose0_read1'], r['choose1_read0']
            if np.sign(a['d']) != np.sign(b['d']) and a['d'] != 0 and b['d'] != 0:
                best = max(arms_c, key=lambda x: W.loc[mk, x[0]].mean())
                r['main'] = dict(how='両半分で符号が逆 → 合算', best=best[1], **summ(W.loc[mk, best[0]].values - W.loc[mk, 'base'].values, W.cl.values[mk], seed=6))
            else:
                r['main'] = dict(how='半分 A で選び B で読む', **a)
            r['all'] = {str(v): float(W.loc[mk, a_].mean() - W.loc[mk, 'base'].mean()) for a_, v in arms_c}
            r['excluded_cov'] = drop
            lay[c] = r
        pos = [c for c in lay if lay[c]['main']['d'] >= DMIN[c] and lay[c]['main']['lo'] > 0]
        mism = len(pos) >= 2 and len({np.sign(_num(lay[c]['main']['best']) - CUR_V(kn)) for c in pos}) == 1
        flat = all(lay[c]['main']['lo'] > -DMIN[c] and lay[c]['main']['hi'] < DMIN[c] for c in lay)
        dirs = {c: np.sign(_num(lay[c]['main']['best']) - CUR_V(kn)) for c in lay}
        cdep = bool(len(dirs) == 2 and dirs['C1'] * dirs['C2b'] < 0)
        read = kn in READ and ok.get(kn, False)
        k = max(len(lay[c]['all']) for c in lay) if lay else len(arms)
        out[kn] = dict(layers=lay, read=read, calib_ok=ok.get(kn), mismatch=bool(mism) if read else None, flat=flat, class_dep=cdep if read else None,
                       optimism=float(0.007 * np.sqrt(2 * np.log(k))), note=('較正を通った型' if read else '較正なし/逆 → 記述'))
        print(kn, 'read' if read else 'desc', {c: (lay[c]['main']['best'], round(lay[c]['main']['d'], 4), round(lay[c]['main']['lo'], 4), round(lay[c]['main']['hi'], 4)) for c in lay},
              'flat' if flat else '', 'mismatch' if (read and mism) else '')
    od = os.path.join(EVR, 'p114-thr'); os.makedirs(od, exist_ok=True)
    json.dump(dict(calib=calib, knobs=out, excluded_cov=excluded, split='塊を seed 0 で 2 分割 (rng.integers(0,2))、C2a は外す'), open(os.path.join(od, 'thr.json'), 'w'), indent=1,
              ensure_ascii=False, default=float)
    print('calib', {k: (round(v['base_minus_arm']['d'], 4), v['same_dir']) for k, v in calib.items()})
    print('excluded_cov', excluded)


def _num(v):
    return 1e18 if v == 'inf' else float(v)


def CUR_V(kn):
    return {'promote_rel_x': 1.0, 'gl_lam': 1.0, 'rrf_k': 3.0, 'rrf_w2': 0.6, 'agg_rel_x': 1.0, 'lib_tau': 0.9, 'fraggap': 0.5, 'xf_z': 1.0}[kn]


# ------------------------------------------------------------------ calib (§3.6)
def bins5(conf, y, groups, seed=17):
    conf = np.asarray(conf, float); y = np.asarray(y, float)
    q = pd.qcut(pd.Series(conf).rank(method='first'), 5, labels=False).values
    rows = []
    for b in range(5):
        mk = q == b
        x = summ(y[mk], np.asarray(groups)[mk], seed=seed + b)
        rows.append(dict(bin=b, conf_lo=float(conf[mk].min()), conf_hi=float(conf[mk].max()), conf_mean=float(conf[mk].mean()), **x))
    from scipy.stats import spearmanr
    rho = spearmanr(conf, y).correlation if len(set(y)) > 1 else None
    ece = float(np.sum([r['n'] / len(y) * abs(r['d'] - r['conf_mean']) for r in rows])) if conf.min() >= 0 and conf.max() <= 1 else None
    return dict(bins=rows, spearman=None if rho is None or np.isnan(rho) else float(rho), ece=ece,
                monotone=bool(all(rows[i + 1]['d'] >= rows[i]['d'] for i in range(4))))


def stage_calib():
    M = load_mol()
    feat = []
    for s in SPECS:
        sp = SP.spec(s)
        keys = pickle.load(open(os.path.join(SP.OUT, 'keys', f'{s}.pkl'), 'rb'))
        base = pickle.load(open(os.path.join(SP.OUT, 'base_v5', f'{s}.pkl'), 'rb'))
        pc = json.load(open(os.path.join(sp['kw'], 'pc_lists.json')))
        eng = json.load(open(os.path.join(sp['kw'], 'eng_lists.json')))
        for m, kk in keys.items():
            sm, ks, lib, scs, _ = base[m]
            hitk = lambda x: bool(x) and kk['C'].get(x) == kk['tc'] and kk['K'].get(x) == kk['tk']
            e = (eng.get(m) or {}).get('smiles') or []
            p = pc.get(m) or {}
            e1top = sm[0] if sm else None
            e1k = kk['K'].get(e1top) if e1top else None
            erank = next((i + 1 for i, x in enumerate(e) if e1k and kk['K'].get(x) == e1k), 0)
            feat.append(dict(lane=s, molecule_id=str(m), lib_max=lib, e1_top=scs[0] if scs else np.nan, e1_gap=(scs[0] - scs[1]) if len(scs) > 1 else np.nan,
                             e1_ok=hitk(e1top), e2_ok=hitk(e[0]) if e else False, has_e2=bool(e), agree=bool(e and e1k and kk['K'].get(e[0]) == e1k),
                             e1_in_e2=erank, pc_S=p.get('S', np.nan), pc_ok=hitk((p.get('pc') or [None])[0]), has_pc=bool(p.get('pc')),
                             pc_rel=((p['fz_top'] if p.get('fz_top') is not None else (p.get('pc_fz') or [np.nan])[0]) - p['best_pool_fz'])
                             if p.get('pc') and p.get('best_pool_fz') is not None and np.isfinite(p['best_pool_fz']) else np.nan,
                             pc_gap=(p['pc_fz'][0] - p['pc_fz'][1]) if len(p.get('pc_fz') or []) > 1 else np.nan))
    F = pd.DataFrame(feat).merge(M, on=['lane', 'molecule_id'], how='left')
    assert F.layer.notna().all(), 'keys の分子が member に無い'
    res = {}
    paths = {
        'library_lib_max': ('lib_max', 'e1_ok', {'C1': F.panel == 'mm2a', 'jnp_c1': F.panel == 'jnp_c1'}),
        'fp_e1_top': ('e1_top', 'e1_ok', {'C2_er': F.panel.isin(['e180_400', 'rest1172']) & F.layer.isin(['C2a', 'C2b']), 'mb32': F.panel == 'mb32'}),
        'fp_e1_gap': ('e1_gap', 'e1_ok', {'C2_er': F.panel.isin(['e180_400', 'rest1172']) & F.layer.isin(['C2a', 'C2b']), 'mb32': F.panel == 'mb32'}),
        'pubchem_S': ('pc_S', 'pc_ok', {'C2b_er': F.panel.isin(['e180_400', 'rest1172']) & (F.layer == 'C2b') & F.has_pc}),
        'pubchem_rel': ('pc_rel', 'pc_ok', {'C2b_er': F.panel.isin(['e180_400', 'rest1172']) & (F.layer == 'C2b') & F.has_pc}),
        'pubchem_gap': ('pc_gap', 'pc_ok', {'C2b_er': F.panel.isin(['e180_400', 'rest1172']) & (F.layer == 'C2b') & F.has_pc}),
    }
    for nm, (cf, yc, cells) in paths.items():
        res[nm] = {}
        for c, mk in cells.items():
            X = F[mk & F[cf].notna()]
            res[nm][c] = bins5(X[cf].values, X[yc].values, X.cl.values) if len(X) >= 25 else dict(n=len(X))
    # engine 2 (順位の量、rules_amend calib36_engine2)
    e2 = {}
    for c, mk in {'C1': F.panel == 'mm2a', 'jnp_c1': F.panel == 'jnp_c1', 'C2_er': F.panel.isin(['e180_400', 'rest1172']), 'mb32': F.panel == 'mb32'}.items():
        X = F[mk & F.has_e2]
        a = {str(g): summ(X.loc[X.agree == g, 'e2_ok'].values, X.loc[X.agree == g, 'cl'].values, seed=21) for g in (True, False)}
        bn = pd.cut(X.e1_in_e2.replace(0, 999), [0, 1, 3, 10, 40, 1e9], labels=['1', '2-3', '4-10', '11-40', '外'])
        b = {str(g): summ(X.loc[bn == g, 'e1_ok'].values, X.loc[bn == g, 'cl'].values, seed=22) for g in bn.cat.categories}
        # 決定の対: e1 の 1 位 ≠ engine 2 の 1 位の分子で、どちらが正解か
        dd = X[~X.agree]
        e2[c] = dict(e2_ok_by_agree=a, e1_ok_by_e1rank_in_e2=b, decisive=dict(n=len(dd), e1_ok=int(dd.e1_ok.sum()), e2_ok=int(dd.e2_ok.sum())))
    res['engine2_rank'] = e2
    # 決定の対 (e1 vs PubChem): 1 位が違う分子で、確度 (panel の中の分位) の大きい方が正解だった割合
    dp = {}
    for c, mk in {'C2b_er': F.panel.isin(['e180_400', 'rest1172']) & (F.layer == 'C2b')}.items():
        X = F[mk & F.has_pc & F.e1_top.notna() & F.pc_S.notna()].copy()
        X = X[(X.e1_ok != X.pc_ok)]
        if len(X):
            q1 = X.e1_top.rank(pct=True); q2 = X.pc_S.rank(pct=True)
            pick_e1 = q1 >= q2
            right = np.where(pick_e1, X.e1_ok, X.pc_ok)
            dp[c] = dict(n=len(X), frac_right=float(right.mean()), e1_ok=int(X.e1_ok.sum()), pc_ok=int(X.pc_ok.sum()))
    res['decisive_e1_vs_pc'] = dp
    # §3.7 の較正の並べ (panel ごと、絶対値と相対差の 2 形の Spearman の符号)
    inv = {}
    for nm, (ab, gp, yc) in {'e1': ('e1_top', 'e1_gap', 'e1_ok'), 'pubchem': ('pc_S', 'pc_gap', 'pc_ok')}.items():
        inv[nm] = {}
        for p in ('mm2a', 'jnp_c1', 'mb32', 'e180_400', 'rest1172'):
            X = F[(F.panel == p)]
            if yc == 'pc_ok':
                X = X[X.has_pc]
            inv[nm][p] = {f: (bins5(X[col].dropna().values, X.loc[X[col].notna(), yc].values, X.loc[X[col].notna(), 'cl'].values)['spearman']
                              if X[col].notna().sum() >= 25 and X[yc].nunique() > 1 else None) for f, col in (('abs', ab), ('gap', gp))}
    res['invariance_calib'] = inv
    od = os.path.join(EVR, 'p114-calib'); os.makedirs(od, exist_ok=True)
    json.dump(res, open(os.path.join(od, 'calib.json'), 'w'), indent=1, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
    for nm, d in res.items():
        if nm in ('engine2_rank', 'decisive_e1_vs_pc', 'invariance_calib'):
            print(nm, json.dumps(d, default=str)[:900]); continue
        for c, x in d.items():
            if 'bins' in x:
                print(nm, c, 'rho %.3f' % (x['spearman'] or 0), 'mono', x['monotone'], [round(b['d'], 3) for b in x['bins']], 'n', sum(b['n'] for b in x['bins']))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['id', 'map', 'thr', 'calib'])
    a = ap.parse_args()
    dict(id=stage_id, map=stage_map, thr=stage_thr, calib=stage_calib)[a.stage]()


_p132_guard(__name__, {'rr', 'Boot', 'summ', 'cell_mask'})   # load_mol は SP.OUT (外から書かれる) を読むので元に残す

if __name__ == '__main__':
    main()
