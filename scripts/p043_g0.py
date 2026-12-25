"""PROP-043 gate 0: 「正解が pool の外らしい」分子を、攻め系統 (A+p4) が推論時に持っている量だけで見分けられるか。

PROP-033 の部品解析の出力 (routes・pc_lists・eng_lists・gl_out・ranks) から分子ごとの特徴を作り、
pool 外 (E180 1,572、label 1) と pool 内 (MB116 116、label 0) を分ける判別と、p4 の昇格をその判別で絞ったときの損益を数える。
p033 のスクリプト・出力は読むだけ (共有ファイルは編集しない)。読み方・線は PROP-043 §0 と ledger p043-g0-prereg で固定。

  stage features: 特徴表 → data/processed/p043/g0_features.parquet (結果は見ない。配線の assert だけ)
  stage gate    : 事前登録の判定 → experiments/evidence/p043-g0/g0.json (+ θ の掃引・特徴表の写し)
usage: scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p043_g0.py --stage features|gate
"""
import argparse, json, os, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'src'))
from casmi.metric import metric_key, rdkit_version_ok

P = os.path.join(ROOT, 'data/processed/p033')
EV = os.path.join(ROOT, 'experiments/evidence')
OUT_D = os.path.join(ROOT, 'data/processed/p043')
OUT_E = os.path.join(EV, 'p043-g0')
W = lambda d: os.path.join(P, 'local', d, 'kroot/kaggle/working')
# panel → (work dir 群, A 側の GL の出所, ranks, label)。MB116 は予算を実走に合わせた版 (端点で確定、p033-parts-endpoint-redo)。
# A の cell 19 が使う GL は b421 の実走の点 (p033_parts.py の GL_BY_P1[False])
PANELS = {
    'mb116': ([('mb116', W('parts_mb116_bud'))], {'mb116': W('real_b421_mb116')},
              os.path.join(EV, 'p033-parts-bud/ranks_mb116.parquet'), 0),
    'e180': ([('e180_400', W('parts_e180_400')), ('e180_rest1172', W('parts_e180_rest1172'))], {},
             os.path.join(EV, 'p033-parts/ranks_e180_all1572.parquet'), 1),
}
LIB_TAU, S_TAU, POP_TAU, P4_REL = 0.9, 6.0, 5.0, 250.0      # b421 cell 0 / v180 cell 17 の定数

# ---- 事前登録 (PROP-043 §0、ledger p043-g0-prereg) ----
FEAT_MAIN = ['rel', 'fz_top', 'best_pool_fz', 'S', 'log_pop', 'lib_max', 'consensus', 'base0_in_pc', 'pc0_in_base',
             'pc0_form_in_pool', 'n_base', 'n_eng']   # n_pc は D で常に 25 (定数) なので外す
FEAT_GL = FEAT_MAIN + ['gl_gap', 'gl_top_is_pc', 'gl_top_eq_eng0']     # 副: GL のある分子だけ (E180 26% / MB116 84% で欠け方が panel の癖)
CONTROLS = ['target', 'n_spec']                                         # 交絡の対照 (モデルに入れない)
N_REP, N_FOLD, THETA, N_BOOT = 20, 2, 0.5, 2000
LINE_AUC, LINE_KEEP, LINE_HARM, LINE_HARM_N = 0.75, 0.80, 0.50, 3
F_TEST = (0.52, 0.40, 0.60)


def _mk1(x):
    return x, metric_key(x)


def _gl_keys():
    """GL の候補 SMILES の metric key を並列で先に作る (tautomer canonical が重い: 単発で ~40k 件 30 分)"""
    from multiprocessing import Pool
    ss = set()
    for dirs, glsrc, _, _ in PANELS.values():
        for sub, wd in dirs:
            g = json.load(open(os.path.join(glsrc.get(sub, wd), 'gl_work/gl_out.json')))
            ss |= {s for v in g.values() for s in (v or {})}
    with Pool(int(os.environ.get('CASMI_MAX_WORKERS', '4'))) as pool:
        return dict(pool.map(_mk1, sorted(ss), chunksize=64))


def features():
    import pyarrow  # noqa: F401  (parquet の依存を先に確かめる)
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    def form(s):
        try:
            return CalcMolFormula(Chem.MolFromSmiles(s))
        except Exception:
            return None
    pm = pd.read_parquet(os.path.join(W('parts_mb116_bud'), 'work/pool_meta.parquet'), columns=['key', 'formula'])
    pool_form = dict(zip(pm.key, pm.formula))
    pool_forms = set(pm.formula)
    rows = []
    kcache = _gl_keys()
    def mk(s):
        if s not in kcache:
            kcache[s] = metric_key(s)
        return kcache[s]
    for panel, (dirs, glsrc, rpath, label) in PANELS.items():
        nspec_all = {}
        for sub, wd in dirs:
            te = pd.read_parquet(os.path.join(P, 'panels', sub, 'test.parquet'), columns=['molecule_id'])
            nspec_all.update(te.molecule_id.value_counts().to_dict())
            tr = pd.read_parquet(os.path.join(P, 'panels', sub, 'truth.parquet'))
            tk = dict(zip(tr.molecule_id, tr.key))
            rt = pd.read_parquet(os.path.join(wd, 'p033_routes.parquet'))
            rt = rt[rt.variant == 'A'].set_index('molecule_id')
            pcl = json.load(open(os.path.join(wd, 'pc_lists.json')))
            gl = json.load(open(os.path.join(glsrc.get(sub, wd), 'gl_work/gl_out.json')))
            assert len(rt) == len(tk), (sub, len(rt), len(tk))
            for m, r in rt.iterrows():
                base, eng, pck = list(r.base), list(r.eng), list(r.pc)
                p = pcl.get(m) or {}
                has_pc = bool(p.get('pc'))
                d = dict(panel=panel, label=label, molecule_id=m, lib_max=float(r.lib_max), has_pc=has_pc,
                         n_base=len(base), n_eng=len(eng), n_pc=len(pck), n_spec=int(nspec_all[m]),
                         target=float(p['target']) if p.get('target') is not None else np.nan,
                         consensus=float(bool(base and eng and base[0] == eng[0])))
                if has_pc:
                    fz = p['fz_top'] if p.get('fz_top') is not None else p['pc_fz'][0]
                    bp = p['best_pool_fz']
                    rel = fz - bp if np.isfinite(bp) else 1e9            # cell 17 と同じ定義
                    S = p.get('S'); pop = float(p.get('top_pop') or 0.0)
                    old = S is not None and float(S) > S_TAU and pop >= POP_TAU
                    k2s = dict(zip(p['pc_keys'], p['pc']))
                    pc0k = pck[0] if pck else p['pc_keys'][0]                # cell 15 の GL 並べ替えの後の 1 位 (= 昇格される候補)
                    pc0s = k2s.get(pc0k)
                    assert pc0s is not None, (m, 'pc の 1 位の key が pc_lists に無い')
                    bforms = {pool_form.get(k) for k in base} - {None}
                    d.update(rel=float(np.clip(rel, -3000, 3000)), rel_raw=float(rel), fz_top=float(fz),
                             best_pool_fz=float(bp) if np.isfinite(bp) else np.nan,
                             S=float(S) if S is not None else np.nan, log_pop=float(np.log1p(pop)), old_rule=bool(old),
                             base0_in_pc=float(bool(base) and base[0] in set(p['pc_keys'])),
                             pc0_in_base=float(pc0k in set(base)), pc0_form_in_base=float(form(pc0s) in bforms), pc0_form_in_pool=float(form(pc0s) in pool_forms),
                             base_form_cov=float(np.mean([k in pool_form for k in base])) if base else np.nan,
                             pc0_is_truth=bool(mk(pc0s) == tk[m]))
                    # GL (副): GL の候補を metric key に直し、pc 側 / pool 側 (base ∪ engine 2) の最良の点を比べる
                    g = gl.get(m) or {}
                    if g:
                        pool_set, pc_set = set(base) | set(eng), set(p['pc_keys'])
                        sc = [(mk(s), v) for s, v in g.items() if v is not None]
                        pcv = [v for k, v in sc if k in pc_set and k not in pool_set]
                        plv = [v for k, v in sc if k in pool_set]
                        if sc:
                            ktop = max(sc, key=lambda x: x[1])[0]
                            d.update(gl_n=len(sc), gl_gap=(max(pcv) - max(plv)) if (pcv and plv) else np.nan,
                                     gl_top_is_pc=float(ktop in pc_set and ktop not in pool_set),
                                     gl_top_eq_eng0=float(bool(eng) and ktop == eng[0]))
                d['in_D'] = bool(has_pc and d['lib_max'] < LIB_TAU)
                d['fired'] = bool(d['in_D'] and d.get('rel_raw', -1e18) > P4_REL and not d.get('old_rule', False))
                rows.append(d)
    df = pd.DataFrame(rows)
    # 配線の assert: A と A+p4 の順位が違う分子は、すべて p4 の発火集合に入る (cell 17 の条件の写しが合っているか)
    for panel, (_, _, rpath, _) in PANELS.items():
        rk = pd.read_parquet(rpath).set_index('molecule_id')
        sub = df[df.panel == panel].set_index('molecule_id')
        assert set(rk.index) == set(sub.index), panel
        moved = set(rk.index[rk['A'] != rk['A+p4']])
        bad = moved - set(sub.index[sub.fired])
        assert not bad, (panel, '発火集合の外で順位が動いた', sorted(bad)[:5])
        print(f'[p043 g0] {panel}: n={len(sub)} in_D={int(sub.in_D.sum())} fired={int(sub.fired.sum())} moved={len(moved)} '
              f'GL={int(sub.gl_n.notna().sum()) if "gl_n" in sub else 0} base_form_cov={sub.base_form_cov.mean():.3f}', flush=True)
    for c in FEAT_MAIN:
        v = df.loc[df.in_D, c]
        assert v.notna().mean() > 0.9 and v.nunique() > 1, (c, '特徴が欠けている/定数 (配線切れの疑い)')
    os.makedirs(OUT_D, exist_ok=True)
    df.to_parquet(os.path.join(OUT_D, 'g0_features.parquet'), index=False)
    print('[p043 g0] features', df.shape, flush=True)


def auc(y, s):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s))


def boot_auc(y, s, n=N_BOOT, seed=0):
    rng = np.random.default_rng(seed)
    i1, i0 = np.where(y == 1)[0], np.where(y == 0)[0]
    v = [auc(np.r_[np.ones(len(i1)), np.zeros(len(i0))], np.r_[s[rng.choice(i1, len(i1))], s[rng.choice(i0, len(i0))]])
         for _ in range(n)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def oof_scores(X, y):
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import QuantileTransformer
    S = np.zeros((N_REP, len(y)))
    coefs = []
    for rep in range(N_REP):
        for tr, va in StratifiedKFold(N_FOLD, shuffle=True, random_state=rep).split(X, y):
            mdl = make_pipeline(SimpleImputer(strategy='median'),
                                QuantileTransformer(n_quantiles=min(200, len(tr)), output_distribution='normal', random_state=0),
                                LogisticRegression(C=1.0, class_weight='balanced', max_iter=2000))
            mdl.fit(X[tr], y[tr])
            S[rep, va] = mdl.predict_proba(X[va])[:, 1]
            coefs.append(mdl[-1].coef_[0])
    return S.mean(0), np.mean(coefs, 0)


def gate():
    from scipy.stats import binom
    df = pd.read_parquet(os.path.join(OUT_D, 'g0_features.parquet'))
    rk = pd.concat([pd.read_parquet(r) for _, _, r, _ in PANELS.values()]).set_index('molecule_id')
    df = df.join(rk[['A', 'A+p4']], on='molecule_id')
    D = df[df.in_D].reset_index(drop=True)
    y = D.label.values
    res = dict(n_D={p: int((D.panel == p).sum()) for p in PANELS}, n_fired={p: int(D[D.panel == p].fired.sum()) for p in PANELS})
    # 主: 12 特徴の LR、2-fold × 20 反復の OOF (同じ分子で学習して読まない)
    s, coef = oof_scores(D[FEAT_MAIN].values.astype(float), y)
    D['score'] = s
    res['auc_main'] = auc(y, s); res['auc_main_ci'] = boot_auc(y, s)
    res['coef_main'] = dict(zip(FEAT_MAIN, map(float, coef)))
    # 単独特徴の AUC (向きは事前に決めない → max(AUC, 1−AUC) と向き)・対照
    single = {}
    for c in FEAT_MAIN + CONTROLS:
        v = D[c].astype(float).fillna(D[c].median()).values
        a = auc(y, v); single[c] = dict(auc=max(a, 1 - a), dir='+' if a >= 0.5 else '-')
    res['auc_single'] = single
    # 交絡の確かめ: 質量の 5 分位の内側だけで対を作った AUC (層ごとの AUC を正負の対の数で重み付け)
    q = pd.qcut(D.target, 5, labels=False, duplicates='drop')
    num = den = 0.0
    for b in sorted(q.dropna().unique()):
        mm = (q == b).values
        n1, n0 = int((y[mm] == 1).sum()), int((y[mm] == 0).sum())
        if n1 and n0:
            num += auc(y[mm], s[mm]) * n1 * n0; den += n1 * n0
    res['auc_main_mass_stratified'] = float(num / den) if den else None
    # 副: GL のある分子だけで GL 特徴を足した LR
    G = D[D.gl_n.notna()].reset_index(drop=True)
    if G.label.nunique() == 2 and min(np.bincount(G.label)) >= 10:
        sg, cg = oof_scores(G[FEAT_GL].values.astype(float), G.label.values)
        sm = D.loc[D.gl_n.notna(), 'score'].values
        res['gl_subset'] = dict(n={p: int((G.panel == p).sum()) for p in PANELS}, auc_gl=auc(G.label.values, sg),
                                auc_main_same_rows=auc(G.label.values, sm), coef=dict(zip(FEAT_GL, map(float, cg))))
    # 損益: p4 の発火集合のうち score ≥ θ だけ昇格を残す。それ以外は A の順位
    rr = lambda r: np.where(r <= 25, 1.0 / r, 0.0)
    def pnl(theta, frame):
        out = {}
        for p in PANELS:
            f = frame[frame.panel == p]
            full = df[df.panel == p]
            keep = f.fired & (f.score >= theta)
            r_rule = full['A'].copy()
            r_rule.loc[f.index[keep.values]] = f.loc[keep, 'A+p4']
            a, p4 = full['A'].values, full['A+p4'].values
            n = len(full)
            d_p4 = float(rr(p4).mean() - rr(a).mean()); d_rule = float(rr(r_rule.values).mean() - rr(a).mean())
            out[p] = dict(n=n, d_p4=d_p4, d_rule=d_rule, ratio=d_rule / d_p4 if d_p4 else None,
                          fired=int(f.fired.sum()), kept=int(keep.sum()),
                          up_p4=int((p4 < a).sum()), down_p4=int((p4 > a).sum()),
                          up_rule=int((r_rule.values < a).sum()), down_rule=int((r_rule.values > a).sum()))
        return out
    D.index = df.index[df.in_D.values]                 # df と同じ index に戻す (r_rule の代入用)
    pl = pnl(THETA, D)
    res['pnl_theta'] = THETA; res['pnl'] = pl
    e, m = pl['e180'], pl['mb116']
    # 件数で読めるか: 帰無 (score が pool の内外と無関係) で、MB116 の発火分子を E180 と同じ割合 q で残すとき、害 6 分子のうち ≥ k 分子が外れる確率
    q_keep = e['kept'] / e['fired'] if e['fired'] else 1.0
    n_harm, removed = m['down_p4'], m['down_p4'] - m['down_rule']
    res['harm_count'] = dict(n_harm_p4=n_harm, removed=removed, q_keep_e180=q_keep,
                             p_null_removed_ge=float(binom.sf(removed - 1, n_harm, 1 - q_keep)) if n_harm else None)
    L1 = res['auc_main'] >= LINE_AUC
    L2a = e['ratio'] is not None and e['ratio'] >= LINE_KEEP
    L2b = (m['ratio'] is not None and m['ratio'] <= LINE_HARM) and m['down_rule'] <= LINE_HARM_N
    res['lines'] = dict(L1_auc=bool(L1), L2a_keep_e180=bool(L2a), L2b_harm_mb116=bool(L2b))
    weak = L2b and res['harm_count']['p_null_removed_ge'] is not None and res['harm_count']['p_null_removed_ge'] > 0.05
    res['verdict'] = ('pass-weak-count' if weak else 'pass') if (L1 and L2a and L2b) else 'fail'
    # 記述 (判定に使わない): D(f) と θ の掃引、昇格を広げる余地 (rel ≤ 250 で score が高い分子)
    res['D_f'] = {str(f): dict(p4=f * e['d_p4'] + (1 - f) * m['d_p4'], rule=f * e['d_rule'] + (1 - f) * m['d_rule']) for f in F_TEST}
    sweep = []
    for th in np.round(np.arange(0.05, 1.0, 0.05), 2):
        x = pnl(th, D)
        sweep.append(dict(theta=float(th), keep_e180=x['e180']['ratio'], harm_mb116=x['mb116']['ratio'],
                          down_mb116=x['mb116']['down_rule'], up_e180=x['e180']['up_rule'],
                          D052=0.52 * x['e180']['d_rule'] + 0.48 * x['mb116']['d_rule']))
    res['sweep'] = sweep
    ext = {}
    nf = D[~D.fired & ~D.old_rule.astype(bool)]
    for p in PANELS:
        z = nf[nf.panel == p]
        hi = z[z.score >= THETA]
        ext[p] = dict(n_unfired=len(z), n_hi=len(hi), hi_pc0_truth=int(hi.pc0_is_truth.sum()),
                      hi_A_rank1=int((hi['A'] == 1).sum()), hi_A_rank1_pc0_not_truth=int(((hi['A'] == 1) & ~hi.pc0_is_truth).sum()))
    res['extension_headroom'] = ext
    os.makedirs(OUT_E, exist_ok=True)
    json.dump(res, open(os.path.join(OUT_E, 'g0.json'), 'w'), indent=1, ensure_ascii=False)
    D[['panel', 'molecule_id', 'label', 'fired', 'score', 'A', 'A+p4', 'pc0_is_truth'] + FEAT_MAIN].to_csv(
        os.path.join(OUT_E, 'g0_scores.csv'), index=False)
    print(json.dumps({k: res[k] for k in ('n_D', 'n_fired', 'auc_main', 'auc_main_ci', 'auc_main_mass_stratified', 'pnl',
                                          'harm_count', 'lines', 'verdict')}, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['features', 'gate'], required=True)
    a = ap.parse_args()
    assert rdkit_version_ok()
    features() if a.stage == 'features' else gate()
