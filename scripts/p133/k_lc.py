"""PROP-133 段 0 の K-LC (.venv、CPU): δ@up1 の学習曲線を H の OOF で (§1.2・§3.2 P2、量の分の向きを値の前に登録し直す材料)。

学習の表 = p134/feat の H (scripts/p134/fit.py の h_table = δ@up1 と同じ base・150 列・単調・重み・lgbm の規則)。
割り = H の 5 割り (X.f = crc32(cid) % 5)。学習の割りの問いを割合 r ∈ {0.50, 0.71, 1.00} に間引く
  (問いの単位、u = crc32(f'{seed}:{qid}') / 2^32 < r、seed ごとに入れ子 = 0.50 ⊂ 0.71 ⊂ 1.00)。評価の割りは間引かない (全部の H の問いで同じ OOF)。
木 = p134 freeze の OOF と同じ (割りごとに評価の割りで早期停止 100、best_iteration で予測)。seed 8 本 (7〜77)。
出力: 層 (C1・C2a・C2b) ごとの OOF の RR の平均 (seed の平均と SD)、r 1.00 − 0.50・1.00 − 0.71 の差 (問いの対の差の seed 平均、問いの bootstrap の SE)、
  log2 の傾き (= 倍の量あたりの差)。H の層の重みつき (D_H = 0.2·C1 + 0.3·C2a + 0.3·C2b を 0.8 で割った形でなく、正典の重み 0.2/0.3/0.3 の和)
  r = 1.00 の OOF が p134/fit/oof.pkl の 8 seed の OOF と一致するか (identity、層ごとの平均の差 < 1e-9) を assert
→ experiments/evidence/p133-s0/klc.json
試し: P133_KLC_SMOKE=1 P133_KLC_EV=<scratchpad> … (seed 7 だけ)
usage: CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p133/k_lc.py
"""
import json, os, pickle, sys, time, zlib

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'scripts')); sys.path.insert(0, os.path.join(ROOT, 'scripts/p134')); sys.path.insert(0, os.path.join(ROOT, 'src'))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import fit as F4  # noqa: E402  (scripts/p134/fit.py)

D, P = F4.D, F4.P
EV = os.environ.get('P133_KLC_EV', os.path.join(ROOT, 'experiments/evidence/p133-s0'))
SMOKE = os.environ.get('P133_KLC_SMOKE') == '1'          # 試し: seed 7 だけ (15 fit)、P133_KLC_EV を scratchpad に
SEEDS = F4.OOF_SEEDS[:1] if SMOKE else F4.OOF_SEEDS
RS = (0.50, 0.71, 1.00)
W = {'C1': 0.2, 'C2a': 0.3, 'C2b': 0.3}
T0 = time.time()


def log(*a):
    print(f'[p133 klc {time.time() - T0:.0f}s]', *a, flush=True)


def main():
    X, base, cnt = F4.h_table(F4.FEAT)
    R = json.load(open(os.path.join(ROOT, 'experiments/evidence/p134-base/fit_rule.json')))
    E1 = D.e1cols(X.columns)
    F_D = D.COMMON + E1 + D.M6
    assert F_D == R['features']
    mv = D.mono_vec(F_D); assert mv == R['mono']
    T = X[base].reset_index(drop=True)
    lay = X[base].drop_duplicates('qid').set_index('qid').layer
    ref = pickle.load(open(os.path.join(F4.OUT, 'oof.pkl'), 'rb'))
    assert (ref['qid'] == X.qid.values).all() and (ref['base'] == base.values).all(), 'oof.pkl の行が今の表と違う'
    res = {r: {} for r in RS}
    for sd in SEEDS:
        u = T.qid.map(lambda q: zlib.crc32(f'{sd}:{q}'.encode()) / 2 ** 32).values
        for r in RS:
            pr_ = np.full(len(X), np.nan)
            ntr = []
            for k in range(5):
                tr = (T.f != k).values & (u < r)
                bst = D.train(T[tr], F_D, mv, sd, None, V=T[T.f == k])
                ev = X.index[base & (X.f == k)]
                pr_[ev] = bst.predict(X.loc[ev, F_D], num_iteration=bst.best_iteration)
                ntr.append(int(bst.best_iteration))
            q = P.qrr(X, pd.Series(pr_, index=X.index), base)
            res[r][sd] = q
            log('seed', sd, 'r', r, {ly: round(float(q[lay.index[lay == ly]].mean()), 4) for ly in W}, 'trees', ntr)
            if r == 1.00:
                q0 = P.qrr(X, pd.Series(ref['oof'][sd][0], index=X.index), base)
                dd = max(abs(float(q[lay.index[lay == ly]].mean()) - float(q0[lay.index[lay == ly]].mean())) for ly in W)
                assert dd < 1e-9, ('r 1.00 の OOF が p134/fit/oof.pkl と違う', sd, dd)
    qids = lay.index
    M = {r: pd.DataFrame({sd: res[r][sd].reindex(qids) for sd in SEEDS}).mean(1) for r in RS}   # 問いごとの seed 平均
    assert SMOKE or 'scratchpad' not in EV
    rng = np.random.default_rng(20261109)
    out = dict(prop='PROP-133', stage='段 0 K-LC (H の OOF の学習曲線)', n_q=int(len(qids)), n_by_layer=lay.value_counts().to_dict(),
               fractions=list(RS), seeds=list(SEEDS), smoke=SMOKE, identity_r100_vs_p134_oof='一致 (assert)', by_r={}, diff={})
    for r in RS:
        o = {}
        for ly in W:
            per_seed = [float(res[r][sd][qids[lay == ly]].mean()) for sd in SEEDS]
            o[ly] = dict(mean=float(np.mean(per_seed)), sd_seed=float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else None)
        o['D_H'] = sum(W[ly] * o[ly]['mean'] for ly in W)
        out['by_r'][str(r)] = o
    for a, b in ((1.00, 0.50), (1.00, 0.71), (0.71, 0.50)):
        o = {}
        for ly in list(W) + ['D_H']:
            if ly == 'D_H':
                d = sum(W[l_] * (M[a][qids[lay == l_]] - M[b][qids[lay == l_]]).mean() for l_ in W)
                bs = [sum(W[l_] * float(rng.choice((M[a] - M[b])[qids[lay == l_]].values, (lay == l_).sum()).mean()) for l_ in W) for _ in range(2000)]
            else:
                x = (M[a] - M[b])[qids[lay == ly]].values
                d = float(x.mean())
                bs = [float(rng.choice(x, len(x)).mean()) for _ in range(2000)]
            se = float(np.std(bs, ddof=1))
            o[ly] = dict(diff=float(d), se=se, per_doubling=float(d) / np.log2(a / b))
        out['diff'][f'{a:.2f}-{b:.2f}'] = o
    json.dump(out, open(os.path.join(EV, 'klc.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    log(json.dumps(out['diff'], default=float))
    return 0


if __name__ == '__main__':
    sys.exit(main())
