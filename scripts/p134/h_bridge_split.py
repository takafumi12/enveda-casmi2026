"""PROP-134 考察の前の確かめ (3): H の OOF の橋 (δ@up1 − 旧 δ) の A の外の分を、e1__ 列と木の数に分ける (記述、.venv、CPU)。
腕 (どれも p128 freeze と同じ 5 割り・8 seed・150 列・単調・重み、H の base の共通の問いで読む):
  new_es      = p134/feat の表、割りごとの早期停止 (= fit.py の oof.pkl を作り直して一致を assert)
  new_e1old   = p134/feat の表の e1__ 列 (121 列) だけを旧 (p128/feat) の値に替えた表、早期停止
  new_restold = 逆に e1__ 列だけ新、他の 29 列 (A・GL/ICE・frag 等) を旧の値に替えた表、早期停止
  new_T / old_T = 新・旧の表で木の数を固定 (T = 旧の全体の木の数 251、早期停止なし)
  old_es      = p128/fit/oof.pkl の δ (保存済み)
置き換えは (qid, key) で行を合わせ、合わない行は新の値のまま (数を記す)。
usage: CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p134/h_bridge_split.py
       → experiments/evidence/p134-close/h_bridge_split.json"""
import json, os, pickle, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [HERE, os.path.join(ROOT, 'scripts'), os.path.join(ROOT, 'src')]
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import fit as F  # noqa: E402

P, D = F.P, F.D
OUTJ = os.path.join(ROOT, 'experiments/evidence/p134-close/h_bridge_split.json')
T0 = time.time()


def log(*a):
    print(f'[p134 hsplit {time.time()-T0:.0f}s]', *a, flush=True)


def oof(X, base, feats, mv, n=None):
    T = X[base].reset_index(drop=True)
    out = {}
    for sd in F.OOF_SEEDS:
        pr_ = np.full(len(X), np.nan)
        for k in range(5):
            if n is None:
                bst = D.train(T[T.f != k], feats, mv, sd, None, V=T[T.f == k]); it = bst.best_iteration
            else:
                bst = D.train(T[T.f != k], feats, mv, sd, n); it = n
            ev = X.index[base & (X.f == k)]
            pr_[ev] = bst.predict(X.loc[ev, feats], num_iteration=it)
        out[sd] = P.qrr(X, pd.Series(pr_, index=X.index), base)
    return out


def main():
    os.makedirs(os.path.dirname(OUTJ), exist_ok=True)
    Xn, bn, _ = F.h_table(F.FEAT); Xo, bo, _ = F.h_table(F.FEAT_OLD)
    R128 = json.load(open(os.path.join(ROOT, 'experiments/evidence/p128-rule/rules.json')))
    feats = R128['arms']['delta']['feats']; mv = R128['arms']['delta']['mono']; T_old = int(R128['arms']['delta']['n_trees'])
    E1 = [c for c in feats if c.startswith('e1__')]; REST = [c for c in feats if c not in E1]
    log('列', len(feats), 'e1__', len(E1), '他', len(REST), '旧の木', T_old)
    # 行を (qid, key) で合わせる
    o = Xo[['qid', 'key'] + feats].drop_duplicates(['qid', 'key']).set_index(['qid', 'key'])
    ix = pd.MultiIndex.from_arrays([Xn.qid, Xn.key])
    hit = ix.isin(o.index)
    match = dict(rows_new=int(len(Xn)), rows_matched=int(hit.sum()), rows_base_unmatched=int((bn.values & ~hit).sum()))
    log('行の対応', match)

    def swap(cols):
        X = Xn.copy()
        v = o.reindex(ix[hit])[cols].values
        X.loc[hit, cols] = v
        return X
    ln = Xn[bn].drop_duplicates('qid').set_index('qid').layer
    oo = pickle.load(open(os.path.join(F.PR, 'p128/fit/oof.pkl'), 'rb'))
    Qold = {sd: P.qrr(Xo, pd.Series(oo['oof']['delta'][sd][0], index=Xo.index), bo) for sd in P.SEEDS8}
    on = pickle.load(open(os.path.join(F.OUT, 'oof.pkl'), 'rb'))
    Qnew_saved = {sd: P.qrr(Xn, pd.Series(on['oof'][sd][0], index=Xn.index), bn) for sd in F.OOF_SEEDS}
    arms = {}
    arms['new_es'] = oof(Xn, bn, feats, mv)
    dmax = max(float((arms['new_es'][sd] - Qnew_saved[sd]).abs().max()) for sd in F.OOF_SEEDS)
    log('new_es と oof.pkl の max |ΔRR|', dmax)
    assert dmax < 1e-9, '作り直した OOF が fit.py の oof.pkl と合わない'
    arms['new_e1old'] = oof(swap(E1), bn, feats, mv); log('new_e1old 済み')
    arms['new_restold'] = oof(swap(REST), bn, feats, mv); log('new_restold 済み')
    arms['new_T'] = oof(Xn, bn, feats, mv, n=T_old); log('new_T 済み')
    arms['old_T'] = oof(Xo, bo, feats, mv, n=T_old); log('old_T 済み')
    arms['old_es'] = Qold
    com = ln.index.intersection(Qold[P.SEEDS8[0]].index)
    res = dict(prop='PROP-134', what='H の OOF の橋の分解 (記述)', T_old=T_old, match=match, n_common=int(len(com)),
               identity_new_es_vs_saved=dmax, layers={})
    for ly in ('C1', 'C2a', 'C2b'):
        qs = com[ln[com] == ly]
        lv = {a: float(np.mean([arms[a][sd][qs].mean() for sd in arms[a]])) for a in arms}
        r = dict(n=int(len(qs)), level=lv)
        for nm, (a, b) in dict(bridge=('new_es', 'old_es'), e1_effect=('new_es', 'new_e1old'), rest_effect=('new_es', 'new_restold'),
                              trees_new=('new_T', 'new_es'), trees_old=('old_T', 'old_es'), bridge_fixedT=('new_T', 'old_T')).items():
            sa = list(arms[a]); sb = list(arms[b])
            dd = np.stack([(arms[a][x][qs] - arms[b][y][qs]).values for x, y in zip(sa, sb)])
            r[nm] = P.boot_ci(dd, seed=1)
        res['layers'][ly] = r
        log(ly, {k: round(v, 4) for k, v in lv.items()}, {k: round(r[k]['d'], 4) for k in r if isinstance(r[k], dict) and 'd' in r[k]})
    json.dump(res, open(OUTJ, 'w'), ensure_ascii=False, indent=1)
    log('書いた', OUTJ)


if __name__ == '__main__':
    main()
