"""PROP-044 gate 0: PubChem list を 100 本に広げたとき、仕組みで届く分子 (n_G2) と天井、runner の時間の倍率 ρ を数える。

prep (.venv、軽い): b421 の NB の code 3 から runner (RUNNER) と probe (CORE + V17_PATCH) の文字列を取り出し、
  K = 25 / K = 100 の 2 版を data/processed/p044/g0/k{25,100}/ に書く (K の置き換えは出現数 1 を assert)。
  runner は分子ごとの diag (secs・n_keyed など) も json に残すように 1 行だけ置き換える (採点経路は同じ)。
  ρ 用の E180 の 200 分子 (seed 44、1,572 から抽出) の test.parquet も書く。
analyze (.venv、rdkit 2026.3.3): runner の出力を casmi.metric の key で正解と突き合わせ、§2.2 の n_G2・天井・前提の検査・ρ を出す。
  E180-MH の届く分子 = [M+H]+ のある分子のうち lib_max < 0.9 (lib_max は PROP-033 の routes の A)。
  n_G2 = 正解が K = 100 の list の 26-100 位、上位 100 本に同じ式の相手、その式の群に上位 5 本の候補がある分子。
  s = 昇格する分子で群が 1 位を含めば 1、それ以外は A+p4 の最終 list でその群の最上の枠 (1-5 位) の候補がいる順位 (無ければ 26)。
  天井 = Σ max(0, 1/s − 1/r_now) ÷ 届く分子数 (25 位の外の 1/順位 は 0)。規則: 天井 ≥ 0.04 で gate 1 へ (PROP-044 §2.2)。
  昇格 = lib_max < 0.9 かつ list 非空 かつ ((S > 6 かつ top_pop ≥ 5) または rel > 250) (A+p4 の cell 17 と同じ式)。
usage:
  scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p044_g0.py prep
  (runner は scripts/p044_g0_chain.sh が回す)
  scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p044_g0.py analyze --out experiments/evidence/p044-g0/
"""
import argparse, json, os, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
B421 = os.path.join(ROOT, 'data/external/pub420/casmi26-b421/casmi26-b421.ipynb')
WORK = os.path.join(ROOT, 'data/processed/p044/g0')
PAN = os.path.join(ROOT, 'data/processed/p033/panels')
EV33 = os.path.join(ROOT, 'experiments/evidence/p033-parts')
LOC33 = os.path.join(ROOT, 'data/processed/p033/local')
E180 = ['e180_400', 'e180_rest1172']
LIB_TAU, S_TAU, POP_TAU, REL4 = 0.9, 6.0, 5.0, 250.0
CEIL_TH = 0.04


def code_strings():
    nb = json.load(open(B421))
    cells = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
    src = cells[3]
    ns = {}
    exec(src.split("\nopen('/kaggle/working/probe_core2.py'")[0], ns)     # 文字列の代入だけを実行 (CORE・V17_PATCH・RUNNER)
    return ns['CORE'], ns['V17_PATCH'], ns['RUNNER']


def sub1(s, old, new):
    assert s.count(old) == 1, (old[:60], s.count(old))
    return s.replace(old, new)


def prep():
    core, v17, runner = code_strings()
    runner = sub1(runner, "top_pop=d.get('top_pop', 0.0), **extra[mid])",
                  "top_pop=d.get('top_pop', 0.0), diag=d, **extra[mid])")
    for k in (25, 100):
        d = os.path.join(WORK, f'k{k}')
        os.makedirs(d, exist_ok=True)
        c = core if k == 25 else sub1(core, '\nK = 25\n', '\nK = 100\n')
        open(os.path.join(d, 'probe_core2.py'), 'w').write(c + v17)
        open(os.path.join(d, 'pc_runner.py'), 'w').write(runner)
    # ρ 用: E180 1,572 から seed 44 で 200 分子
    te = pd.concat([pd.read_parquet(os.path.join(PAN, p, 'test.parquet')) for p in E180], ignore_index=True)
    mids = sorted(te.molecule_id.unique())
    assert len(mids) == 1572, len(mids)
    pick = set(np.random.default_rng(44).choice(mids, 200, replace=False).tolist())
    sub = te[te.molecule_id.isin(pick)]
    os.makedirs(os.path.join(WORK, 'rho_e180'), exist_ok=True)
    sub.to_parquet(os.path.join(WORK, 'rho_e180', 'test.parquet'), index=False)
    print('prep done', WORK, 'rho_e180 mols', sub.molecule_id.nunique())


def _keys(smis, workers):
    sys.path.insert(0, os.path.join(ROOT, 'src'))
    from casmi.metric import metric_key
    from multiprocessing import Pool
    uniq = sorted(set(smis))
    with Pool(workers) as P:
        ks = P.map(metric_key, uniq, chunksize=64)
    return dict(zip(uniq, ks))


def _forms(smis):
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    out = {}
    for s in set(smis):
        m = Chem.MolFromSmiles(s)
        out[s] = CalcMolFormula(m) if m is not None else s
    return out


def rr(x):
    return 1.0 / x if x is not None and x <= 25 else 0.0


def analyze(out):
    sys.path.insert(0, os.path.join(ROOT, 'src'))
    from casmi.metric import dedupe_candidates, rdkit_version_ok
    assert rdkit_version_ok()
    workers = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
    os.makedirs(out, exist_ok=True)
    R = {}
    # ---- runner の出力
    k100 = {}
    for p in E180:
        k100.update(json.load(open(os.path.join(WORK, 'out', f'k100_{p}.json'))))
    rho_runs = {n: json.load(open(os.path.join(WORK, 'out', f'{n}.json')))
                for n in ('rho_e180_k25', 'rho_e180_k100', 'rho_mb116_k25', 'rho_mb116_k100')}
    old25 = {}
    for p in E180:
        old25.update(json.load(open(os.path.join(LOC33, f'parts_{p}', 'kroot/kaggle/working/pc_lists.json'))))
    assert len(k100) == 1572, len(k100)
    for v in k100.values():
        assert len(v['pc']) <= 100
    # ---- 前提の検査: 先頭 25 本の一致 (主 = 同じ job の K = 25 vs K = 100、参考 = PROP-033 の既存 K = 25 vs 今回の K = 100)
    def prefix(a, b):
        ids = sorted(set(a) & set(b))
        bad = [m for m in ids if a[m]['pc'][:25] != b[m]['pc'][:25] or a[m].get('S') != b[m].get('S')
               or a[m].get('top_pop') != b[m].get('top_pop') or a[m].get('fz_top') != b[m].get('fz_top')]
        return dict(n=len(ids), n_mismatch=len(bad), examples=bad[:5])
    R['prefix_same_job'] = {pn: prefix(rho_runs[f'rho_{pn}_k25'], rho_runs[f'rho_{pn}_k100']) for pn in ('e180', 'mb116')}
    R['prefix_vs_p033_k25'] = prefix(old25, k100)
    # ---- ρ: 分子ごとの walk の秒の合計の比 (K = 100 / K = 25)
    rho = {}
    for pn in ('e180', 'mb116'):
        a, b = rho_runs[f'rho_{pn}_k25'], rho_runs[f'rho_{pn}_k100']
        ids = sorted(set(a) & set(b))
        sa = sum(a[m]['diag']['secs'] for m in ids); sb = sum(b[m]['diag']['secs'] for m in ids)
        ka = sum(a[m]['diag']['n_keyed'] for m in ids); kb = sum(b[m]['diag']['n_keyed'] for m in ids)
        len100 = [len(b[m]['pc']) for m in ids]
        rho[pn] = dict(n=len(ids), secs_k25=round(sa, 1), secs_k100=round(sb, 1), rho=round(sb / sa, 3),
                       keyed_k25=ka, keyed_k100=kb, len100_median=float(np.median(len100)),
                       len100_lt100=int(sum(x < 100 for x in len100)))
    rho['rho_max'] = max(rho['e180']['rho'], rho['mb116']['rho'])
    T = 19730 + 3200 * (rho['rho_max'] - 1)
    rho['T_upper_s'] = round(T); rho['T_upper_h'] = round(T / 3600, 2)
    rho['kaggle_runner_s'] = round(3200 * rho['rho_max'])
    rho['rule_K100'] = bool(rho['rho_max'] <= 3.0)
    R['rho'] = rho
    # ---- MB116: 正解は pool 内 → PubChem list に正解は 0 のはず (pool の key を除く list の検査)
    tmb = pd.read_parquet(os.path.join(PAN, 'mb116', 'truth.parquet'))
    mb = rho_runs['rho_mb116_k100']
    smis_mb = [s for v in mb.values() for s in v['pc']]
    kmb = _keys(smis_mb, workers)
    tk_mb = dict(zip(tmb.molecule_id, tmb.key))
    R['mb116_truth_in_pc100'] = int(sum(tk_mb.get(m) in {kmb[s] for s in v['pc']} for m, v in mb.items()))
    # ---- E180: 正解・MH・lib_max・A+p4 の最終 list・最終順位
    truth = pd.concat([pd.read_parquet(os.path.join(PAN, p, 'truth.parquet')) for p in E180])
    tk = dict(zip(truth.molecule_id, truth.key))
    te = pd.concat([pd.read_parquet(os.path.join(PAN, p, 'test.parquet'), columns=['molecule_id', 'adduct']) for p in E180])
    mh = set(te[te.adduct == '[M+H]+'].molecule_id)
    routes = pd.concat([pd.read_parquet(os.path.join(EV33, f'routes_{p}.parquet')) for p in E180])
    lib = routes[routes.variant == 'A'].set_index('molecule_id').lib_max.to_dict()
    ranks = pd.concat([pd.read_parquet(os.path.join(EV33, f'ranks_{p}.parquet')) for p in E180]).set_index('molecule_id')['A+p4'].to_dict()
    var = pd.concat([pd.read_parquet(os.path.join(LOC33, f'parts_{p}', 'kroot/kaggle/working/p033_variants.parquet')) for p in E180])
    var = var[var.variant == 'A+p4'].set_index('molecule_id').smiles.to_dict()
    assert len(var) == 1572 and len(ranks) == 1572 and len(lib) == 1572
    fin_smis = {m: dedupe_candidates([x for x in s.split(';') if x and x != 'CCO'], 25) for m, s in var.items()}
    all_smis = [s for v in k100.values() for s in v['pc']] + [s for v in fin_smis.values() for s in v]
    KEY = _keys(all_smis, workers)
    FORM = _forms([s for v in k100.values() for s in v['pc']])
    # 検算: 最終 list の metric key で数えた正解の順位が ranks の A+p4 と一致
    n_rank_bad = 0
    for m in var:
        fk = [KEY[s] for s in fin_smis[m]]
        r_ = fk.index(tk[m]) + 1 if tk[m] in fk else 26
        n_rank_bad += int(r_ != ranks[m])
    R['check_final_rank_vs_p033'] = n_rank_bad
    assert n_rank_bad == 0, n_rank_bad
    rows = []
    for m, v in k100.items():
        pc = v['pc']; ks = [KEY[s] for s in pc]; fs = [FORM[s] for s in pc]
        t = ks.index(tk[m]) + 1 if tk[m] in ks else None
        lm = float(lib[m])
        rel = ((v['fz_top'] if v.get('fz_top') is not None else (v['pc_fz'][0] if v['pc_fz'] else np.nan)) - v['best_pool_fz']) \
            if np.isfinite(v['best_pool_fz']) else 1e9
        S = v.get('S'); tp = float(v.get('top_pop') or 0.0)
        promo = bool(lm < LIB_TAU and pc and ((S is not None and float(S) > S_TAU and tp >= POP_TAU) or rel > REL4))
        reach, s, jstar = False, None, None
        if t is not None and 26 <= t <= 100:
            cnt = fs.count(fs[t - 1])
            js = [j for j in range(1, min(5, len(pc)) + 1) if fs[j - 1] == fs[t - 1]]
            if cnt >= 2 and js:
                reach = True; jstar = js[0]
                if promo and jstar == 1:
                    s = 1
                else:
                    fk = [KEY[x] for x in fin_smis[m]]
                    kj = ks[jstar - 1]
                    s = fk.index(kj) + 1 if kj in fk else 26
        rn = int(ranks[m])
        gain = max(0.0, rr(s) - rr(rn)) if reach else 0.0
        rows.append(dict(molecule_id=m, mh=m in mh, lib_max=lm, reach_set=(m in mh and lm < LIB_TAU), t_pc100=t,
                         promoted=promo, reach=reach, jstar=jstar, s=s, r_now=rn, gain=gain, len_pc=len(pc)))
    df = pd.DataFrame(rows)
    df.to_parquet(os.path.join(out, 'per_molecule.parquet'), index=False)
    R['promoted_e180_400'] = int(df[df.molecule_id.isin(json.load(open(os.path.join(LOC33, 'parts_e180_400', 'kroot/kaggle/working/pc_lists.json'))).keys())].promoted.sum())
    def band(t):
        return 'none' if t is None or (isinstance(t, float) and np.isnan(t)) else ('1' if t == 1 else '2-5' if t <= 5 else '6-25' if t <= 25 else '26-100')
    for name, d in (('reach_set', df[df.reach_set]), ('e180_mh', df[df.mh]), ('e180_all', df)):
        d2 = d.copy(); d2['band'] = d2.t_pc100.map(band)
        g = d[d.reach]
        R[name] = dict(n=len(d), truth_band_pc100=d2.band.value_counts().to_dict(),
                       n_G2=int(d.reach.sum()), n_G2_promoted=int(g.promoted.sum()),
                       n_G2_s1=int((g.s == 1).sum()), n_G2_gain_pos=int((g.gain > 0).sum()),
                       ceiling=round(float(d.gain.sum() / len(d)), 4), mrr_now=round(float(d.r_now.map(rr).mean()), 4))
    assert R['reach_set']['n'] == 379, R['reach_set']['n']
    R['rule'] = dict(threshold=CEIL_TH, ceiling=R['reach_set']['ceiling'], pass_gate0=bool(R['reach_set']['ceiling'] >= CEIL_TH),
                     prefix_ok=bool(all(x['n_mismatch'] == 0 for x in R['prefix_same_job'].values())))
    json.dump(R, open(os.path.join(out, 'g0.json'), 'w'), indent=1, ensure_ascii=False, default=str)
    print(json.dumps(R, indent=1, ensure_ascii=False, default=str))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['prep', 'analyze'])
    ap.add_argument('--out', default=os.path.join(ROOT, 'experiments/evidence/p044-g0'))
    a = ap.parse_args()
    prep() if a.mode == 'prep' else analyze(a.out)
