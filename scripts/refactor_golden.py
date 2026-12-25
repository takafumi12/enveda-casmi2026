"""PROP-132 照合の器 (golden): 整理の前に旧コードを今走らせ直した出力を固定し (record)、整理の後の出力と比べる (check)。

  record --stage R1 --run run1|run2 [--gpu]   旧コード (R0 の commit) で対象を走らせ data/processed/p132/<stage>/<run>/ に保存
  ident  --stage R1                            run1 ↔ run2 (旧どうしの identity control、新より先)
  check  --stage R1 [--gpu] [--neg <name>]     新コードを coverage の下で走らせ run1 と比べる。--neg は陽性対照 (わざと壊す) の名前
線 (PROP §3.1、rules は ledger p132-golden): 文字列・整数・bool は完全一致、float は保存の dtype の 8 ULP (8·np.spacing(|x|))、NaN の位置は一致。
全段: data/processed/ と experiments/evidence/ (p132 を除く) の (path・size・mtime) の前後の一覧で差 0。版 (rdkit・lightgbm・numpy・pandas・scipy) と
入力の sha を golden.json の値と assert。出力先は data/processed/p132/ の下だけ (assert)。
evidence: experiments/evidence/p132-golden/{golden.json, check_<stage>.json, coverage_<stage>.txt}
usage: CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/refactor_golden.py record --stage R1 --run run1
       (GPU の対象は CUDA_VISIBLE_DEVICES=$(scripts/gpu_pick.sh) CASMI_MEM_GB=0 で --gpu)
"""
import argparse, hashlib, json, os, pickle, re, shutil, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
PR = os.path.realpath(os.path.join(ROOT, 'data')) + '/processed'
P132 = os.path.join(PR, 'p132')
EVD = os.path.join(ROOT, 'experiments/evidence/p132-golden')
GOLD = os.path.join(EVD, 'golden.json')
VENV = os.path.join(ROOT, '.venv/bin/python'); VFWD = os.path.join(ROOT, '.venv_fwd/bin/python')
ULP = 8
MKEY_PKL = ['p100/mkey_cache.pkl', 'p120/mkey.pkl', 'p122/mkey.pkl', 'p123/mkey.pkl', 'p125/mkey_local.pkl', 'p125/c0/mkey_ver.pkl']
ENVF = {'none': None, 'p122': 'scripts/p122_redirect.env', 'p123': 'scripts/p123_redirect.env', 'p123_jc1x': 'scripts/p123_jc1x_redirect.env'}
INPUTS = ['p119/s1_per_mol_final.parquet', 'p128/s1b/per_mol9.parquet', 'p126/s0/rows.parquet', 'p120/feat/mb32.parquet',
          'p120/glice/mb32/gl_out.json', 'p120/glice/mb32/ice_out.json', 'p120/smi/mb32.parquet'] + MKEY_PKL + \
         [f'p127/c0/models/b2_abs_s{s}.txt' for s in (7, 17, 27, 37, 47, 57, 67, 77)]
SRC_MOVED = ['src/casmi/lanes.py', 'src/casmi/fwdmods.py', 'src/casmi/mkeys.py', 'src/casmi/judge.py', 'scripts/srcload.py']
# 対象: name → (venv, gpu?, 説明)
TARGETS = {
    'k2_lanes_none': (VENV, False, 'spec()・rp()・truth() (REDIRECT 無し) + p123_v5j_spec・p124_v5jp_spec を import した後'),
    'k2_lanes_p122': (VENV, False, '同 (p122_redirect.env)'),
    'k2_lanes_p123': (VENV, False, '同 (p123_redirect.env)'),
    'k2_lanes_p123_jc1x': (VENV, False, '同 (p123_jc1x_redirect.env)'),
    'k2_fwd': (VFWD, False, '.venv_fwd で shim を import した後に casmi が sys.modules に無いこと + _mods() の module の __file__'),
    'k3_mkeys': (VENV, False, '6 個の key cache から 1 万本ずつ計算し直し + p120_feat.mkeys の cache の経路 (一時 cache)'),
    'k4_judge': (VENV, False, 'p119_score・p114_map・p117_score・p126_s0 の統計の関数を分子ごとの表で'),
    'k4_p127': (VENV, False, 'p127_r1・p127_band0 の main (EV を p132 に差し替え)'),
    'r1_term': (VENV, False, 'p120_feat.build(mb32) を作り直し (一時の出力先) → p127 b2_abs 8 seed で予測 → 25 本'),
    'k1_glice': (VFWD, True, 'p120_glice.do_lane(mb32) を一時の出力先に (GPU)'),
}
STAGE_T = {'R1': list(TARGETS)}


# ------------------------------------------------------------------ 共通
def sha_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def versions():
    import numpy, pandas, scipy, lightgbm, rdkit
    return dict(rdkit=rdkit.__version__, lightgbm=lightgbm.__version__, numpy=numpy.__version__, pandas=pandas.__version__, scipy=scipy.__version__)


def snapshot():
    """data/processed と experiments/evidence (p132 を除く) の (path・size・mtime)"""
    out = {}
    for base, skip in ((PR, ('p132',)), (os.path.join(ROOT, 'experiments/evidence'), ('p132-golden', 'p132-lint', 'p132-read0', 'p132-read1'))):
        for dp, dn, fn in os.walk(base, followlinks=False):
            rel = os.path.relpath(dp, base)
            if rel.split(os.sep)[0] in skip:
                dn[:] = []; continue
            for f in fn:
                p = os.path.join(dp, f)
                try:
                    st = os.lstat(p)
                except FileNotFoundError:
                    continue
                out[os.path.relpath(p, ROOT if base != PR else PR)] = (st.st_size, st.st_mtime_ns)
    return out


def snap_diff(a, b):
    ks = set(a) | set(b)
    return sorted(k for k in ks if a.get(k) != b.get(k))


def outdir(stage, run):
    d = os.path.join(P132, stage, run)
    assert os.path.realpath(d).startswith(os.path.realpath(P132) + '/'), d
    return d


# ------------------------------------------------------------------ 比べる
def cmp(a, b, path='', bad=None, lim=50):
    """a (旧) と b (新) を線で比べ、違いを bad に (path, 説明)"""
    import numpy as np, pandas as pd
    bad = [] if bad is None else bad
    if len(bad) >= lim:
        return bad
    if isinstance(a, pd.DataFrame):
        if not isinstance(b, pd.DataFrame):
            bad.append((path, 'type')); return bad
        if list(a.columns) != list(b.columns) or len(a) != len(b):
            bad.append((path, f'shape/cols {a.shape} {b.shape}')); return bad
        if not a.index.equals(b.index):
            bad.append((path, 'index'))
        for c in a.columns:
            if str(a[c].dtype) != str(b[c].dtype):
                bad.append((f'{path}.{c}', f'dtype {a[c].dtype} {b[c].dtype}')); continue
            cmp(a[c].to_numpy(), b[c].to_numpy(), f'{path}.{c}', bad, lim)
        return bad
    if isinstance(a, pd.Series):
        return cmp(a.to_frame(), b.to_frame() if isinstance(b, pd.Series) else b, path, bad, lim)
    if isinstance(a, np.ndarray):
        if not isinstance(b, np.ndarray) or a.shape != b.shape or a.dtype != b.dtype:
            bad.append((path, f'array {getattr(a, "shape", None)} {getattr(b, "shape", None)} {getattr(a, "dtype", None)} {getattr(b, "dtype", None)}'))
            return bad
        if a.dtype.kind == 'f':
            na, nb = np.isnan(a), np.isnan(b)
            if (na != nb).any():
                bad.append((path, f'NaN の位置 {int((na != nb).sum())}')); return bad
            ok = ~na
            tol = ULP * np.spacing(np.abs(a[ok]).astype(a.dtype))
            d = np.abs(a[ok].astype(np.float64) - b[ok].astype(np.float64))
            if (d > tol).any():
                i = int(np.argmax(d - tol))
                bad.append((path, f'float {int((d > tol).sum())} 個が {ULP} ULP 超 (最大 {float(d.max()):.3g}、例 {a[ok][i]!r} {b[ok][i]!r})'))
        elif a.dtype.kind == 'O':
            for i, (x, y) in enumerate(zip(a.ravel(), b.ravel())):
                cmp(x, y, f'{path}[{i}]', bad, lim)
                if len(bad) >= lim:
                    break
        elif not np.array_equal(a, b):
            bad.append((path, f'{int((a != b).sum())} 個が不一致'))
        return bad
    if isinstance(a, dict):
        if not isinstance(b, dict) or list(a.keys()) != list(b.keys()):
            ka, kb = (set(a), set(b)) if isinstance(b, dict) else (set(a), set())
            bad.append((path, f'dict の key (順込み) 欠け {sorted(map(str, ka - kb))[:5]} 余り {sorted(map(str, kb - ka))[:5]}'))
            return bad
        for k in a:
            cmp(a[k], b[k], f'{path}/{k}', bad, lim)
        return bad
    if isinstance(a, (list, tuple)):
        if type(a) is not type(b) or len(a) != len(b):
            bad.append((path, f'{type(a).__name__} 長さ {len(a)} {len(b) if hasattr(b, "__len__") else "-"}')); return bad
        for i, (x, y) in enumerate(zip(a, b)):
            cmp(x, y, f'{path}[{i}]', bad, lim)
        return bad
    if isinstance(a, float) or isinstance(a, np.floating):
        if not isinstance(b, (float, np.floating)):
            bad.append((path, f'type {type(a)} {type(b)}')); return bad
        if np.isnan(a) or np.isnan(b):
            if not (np.isnan(a) and np.isnan(b)):
                bad.append((path, f'{a!r} {b!r}'))
        elif abs(float(a) - float(b)) > ULP * np.spacing(abs(np.asarray(a))):
            bad.append((path, f'{a!r} {b!r}'))
        return bad
    if type(a) is not type(b) or a != b:
        bad.append((path, f'{str(a)[:80]!r} {str(b)[:80]!r}'))
    return bad


# ------------------------------------------------------------------ 対象 (子の process の中で走る)
def _src_env(name):
    """env ファイルの export 行を読み、os.environ に (子の中だけ)"""
    f = ENVF[name]
    if f is None:
        os.environ.pop('P120_REDIRECT', None); return {}
    out = {}
    for ln in open(os.path.join(ROOT, f)):
        m = re.match(r'\s*export\s+([A-Z0-9_]+)="?([^"\n]*)"?', ln)
        if m:
            os.environ[m.group(1)] = m.group(2); out[m.group(1)] = m.group(2)
    return out


def t_k2_lanes(envname):
    env = _src_env(envname)
    sys.path.insert(0, HERE)
    import p114_spec as SP
    rels = ['p120/feat/mb32.parquet', 'p120/feat', 'p120/featx/a.parquet', 'p120/mkey.pkl', 'p120/mkey.pkl.tmp', 'p119/add/mb32',
            'p120/glice/h_c1/c00', 'p120/glice/h_c1x/c00', 'p120/e1j/e1j.pkl', 'p120/smi/meta.json', 'x/y']
    for v in env.values():
        for kv in v.split(','):
            if '=' in kv:
                s = kv.split('=', 1)[0]; rels += [s, s + '/sub/x.parquet', s + 'X']
    out = dict(env=env, PR=SP.PR, MAIN=SP.MAIN, OUT=SP.OUT, V5=SP.V5, MM2A=SP.MM2A, SPECS=SP.SPECS, LAYER=SP.LAYER, RD=list(map(list, SP._RD)),
               NB_V5=SP.NB_V5, RANKER_9C=SP.RANKER_9C, FEATS_MM2A=SP.FEATS_MM2A, wk=SP._wk('/a/b'),
               spec={n: SP.spec(n) for n in SP.SPECS}, rp={r: SP.rp(r) for r in rels})
    out['truth_mb32'] = sorted(SP.truth('mb32').items())
    try:
        SP.spec('nope')
    except KeyError as e:
        out['spec_keyerror'] = str(e)
    import p123_v5j_spec as VS
    names = [f'{p}{l}' for p in ('v5j_', 'v5jm_') for l in VS.J_LANES + VS.MM2A]
    out['after_v5j'] = dict(OUT=SP.OUT, spec={n: SP.spec(n) for n in names + ['mb32']}, rp={r: SP.rp(r) for r in rels})
    import p124_v5jp_spec as VP
    pn = [n for n in dir(VP) if n.isupper()]
    out['after_v5jp'] = dict(OUT=SP.OUT, consts={n: getattr(VP, n) for n in pn if isinstance(getattr(VP, n), (str, list, dict, int, float))},
                             spec={n: SP.spec(n) for n in names + ['mb32']}, rp={r: SP.rp(r) for r in rels})
    try:
        out['truth_v5j'] = sorted(SP.truth('v5j_j_c1np').items())[:50]
    except Exception as e:
        out['truth_v5j'] = f'{type(e).__name__}: {e}'
    return out


def t_k2_fwd():
    sys.path.insert(0, HERE)
    import p114_spec, p070_gate0 as G, p071_replay as R, p119_add  # noqa: F401  (fwd の process が import する shim)
    out = dict(casmi_before=('casmi' in sys.modules), ASSET=G.ASSET, WK=G.WK, R_WK=R.WK)
    chem, ice, gl = R._mods()
    chem2, _, _ = R._mods()
    out.update(chem=chem.__file__, ice=ice.__file__, gl=gl.__file__, memo=hasattr(chem.score_key, 'cache_info'), memo_once=chem2.score_key is chem.score_key,
               sys_path_engine=[p for p in sys.path if 'kaggle_assets' in p])
    return out


def t_k3_mkeys(od):
    import numpy as np
    sys.path.insert(0, HERE)
    tmp = os.path.join(od, 'k3_mkey_tmp.pkl')
    if os.path.exists(tmp):
        os.remove(tmp)
    os.environ['P120_REDIRECT'] = f'p120/mkey.pkl={os.path.relpath(tmp, PR)}'
    import p120_feat as FE
    assert FE.MKF == tmp, FE.MKF
    import multiprocessing as mp
    out, rng = {}, np.random.default_rng(132)
    for f in MKEY_PKL:
        p = os.path.join(PR, f)
        sh0 = sha_file(p)
        D = pickle.load(open(p, 'rb'))
        ks = sorted(k for k in D if isinstance(k, str))
        smis = [ks[i] for i in sorted(rng.choice(len(ks), size=min(10000, len(ks)), replace=False))]
        with mp.get_context('fork').Pool(int(os.environ.get('CASMI_MAX_WORKERS', '8'))) as P:
            got = P.map(FE._mk1, smis, chunksize=256)
        keys = [k for _, k in got]
        cached = [D[s] if not isinstance(D[s], tuple) else list(D[s]) for s in smis]
        out[f] = dict(n=len(smis), keys=keys, cached=cached, n_none=sum(k is None for k in keys), sha_before=sh0, sha_after=sha_file(p),
                      n_eq_cache=sum(str(a) == str(b) for a, b in zip(keys, cached)))
    # p120_feat.mkeys の cache の経路 (一時の cache: 空 → 計算して書く → 2 回目は読むだけ)
    sm = out['p120/mkey.pkl']
    s2 = [s for s in pickle.load(open(os.path.join(PR, 'p120/mkey.pkl'), 'rb')) if isinstance(s, str)][:3000]
    s2 = s2 + [None, '', 'not_a_smiles((', s2[0]]
    k1 = FE.mkeys(s2)
    n1 = len(FE._MK)
    FE._MK.clear()
    k2 = FE.mkeys(s2)
    out['mkeys_path'] = dict(k1=k1, k2=k2, n_cache=n1, tmp_written=os.path.exists(tmp), n_tmp=len(pickle.load(open(tmp, 'rb'))))
    del sm
    return out


def t_k4_judge():
    import numpy as np, pandas as pd, zlib
    sys.path.insert(0, HERE)
    import p119_score as PS, p114_map as MP, p117_score as P7, p126_s0 as S26
    S1 = pd.read_parquet(os.path.join(PR, 'p119/s1_per_mol_final.parquet'))
    P9 = pd.read_parquet(os.path.join(PR, 'p128/s1b/per_mol9.parquet'))
    arms = [c for c in S1.columns if c.startswith('alpha_')]
    out = dict(arms=arms)
    out['contrast'] = {a: PS.contrast(S1, a) for a in arms}
    out['contrast_rev'] = PS.contrast(S1, 'base', 'alpha_d')
    out['contrast_p9'] = {a: PS.contrast(P9, a) for a in ('d', 'dg', 'b', 'dA', 'bA')}
    nomb = S1[S1.panel != 'mb32'].reset_index(drop=True)
    out['contrast_nomb'] = PS.contrast(nomb, 'alpha_d')            # MB32 が無い枝 (loo 空・boot_cell の 0 件)
    out['boot_cell_empty'] = [x.tolist() if hasattr(x, 'tolist') else x for x in PS.boot_cell(nomb, 'C2a', 'base')]
    out['split_mrr'] = {f'{a}|{c}': PS.split_mrr(S1, a, c) for a in ['base'] + arms for c in PS.CELLS}
    out['split_mrr_empty'] = PS.split_mrr(nomb, 'base', 'C2a')
    out['cell_mask'] = {c: PS.cell_mask(S1, c).to_numpy() for c in PS.CELLS}
    out['d3'] = PS.d3({c: float(i + 1) for i, c in enumerate(PS.W)})
    out['rr'] = PS.rr(np.array([-1, 0, 1, 2, 25, 26, 1000, np.nan]))
    out['mp_rr'] = MP.rr(np.array([-1, 0, 1, 2, 25, 26, 1000]))
    g = S1.cl.astype(str).values; d = (S1.alpha_d - S1.base).values
    b = MP.Boot(g)
    out['mp_boot'] = dict(u=b.u, idx_sum=int(b.idx.sum()), c=b.c, mean=b.mean(d))
    out['mp_boot_n'] = MP.Boot(g, n=500, seed=7).mean(d)
    out['mp_summ'] = MP.summ(d, g); out['mp_summ_seed'] = MP.summ(d, g, seed=3); out['mp_summ_empty'] = MP.summ([], [])
    W = S1.assign(ctype='x')
    out['mp_cell_mask'] = {c: MP.cell_mask(W, c).to_numpy() for c in MP.CELL_PANELS}
    lay = np.where(np.array([zlib.crc32(str(m).encode()) % 8 for m in S1.molecule_id]) == 0, 'neg', 'MH')
    bt = P7.Boot(g, lay, 20261031, nb=2000)
    out['p7_boot_M'] = bt.M.sum(0)
    G0 = bt.G(d); G1 = bt.G(d, mask=(S1.panel == 'mm2a').values); G2 = bt.G(d, mask=(lay == 'MH'))
    out['p7_G'] = [G0, G1, G2]
    out['p7_boot_default'] = P7.Boot(g[:300], lay[:300], 5).G(d[:300])
    out['p7_summ'] = [P7.summ(*G0), P7.summ(*G0, tau=0.01)]
    out['p7_d3'] = [P7.d3(G0, G1, G2), P7.d3(G0, G1, G2, fC1=0.3, fC3=0.1, r=0.8)]
    out['cap_rr'] = S26.cap_rr(np.array([-1, 0, 0.5, 1, 2, 25, 25.5, 26, np.nan]))
    return out


def t_k4_p127(od):
    sys.path.insert(0, HERE)
    import contextlib, io
    import p127_r1 as R1, p127_band0 as B0
    out = {}
    for nm, M, fn in (('r1', R1, 'r1.json'), ('band0', B0, 'band0.json')):
        M.EV = os.path.join(od, f'k4_{nm}')
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            M.main()
        out[nm] = json.load(open(os.path.join(M.EV, fn)))
        out[nm + '_stdout'] = buf.getvalue()
    return out


def t_r1_term(od):
    import numpy as np, pandas as pd
    sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, 'src'))
    fd = os.path.join(od, 'r1_term'); os.makedirs(fd, exist_ok=True)
    tmpk = os.path.join(fd, 'mkey_tmp.pkl')
    if os.path.exists(tmpk):
        os.remove(tmpk)
    os.environ['P120_REDIRECT'] = (f'p120/feat/mb32.parquet={os.path.relpath(fd, PR)}/mb32.parquet,'
                                   f'p120/mkey.pkl={os.path.relpath(tmpk, PR)}')
    import contextlib, io
    import p120_feat as FE
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        st = FE.build('mb32')
    F = pd.read_parquet(os.path.join(fd, 'mb32.parquet'))
    saved = pd.read_parquet(os.path.join(PR, 'p120/feat/mb32.parquet'))
    out = dict(stats=st, feat=F, saved_equal=bool(cmp(saved, F) == []))
    import p123_fit as P, p126_s0 as S26
    import lightgbm as lgb
    F['molecule_id'] = F.molecule_id.astype(str)
    F, _ = P.aprime_swap(F, 'mb32')
    F = P.rel(F, 'molecule_id').reset_index(drop=True)
    lists = {}
    for sd in (7, 17, 27, 37, 47, 57, 67, 77):
        b = lgb.Booster(model_file=os.path.join(PR, f'p127/c0/models/b2_abs_s{sd}.txt'))
        pr, rw = b.predict(F[P.F_ABS]), b.predict(F[P.F_ABS], raw_score=True)
        D = S26.ranked(F, pr, rw)
        D = D[D.pos <= 25]
        sm = F.smiles.values
        lists[sd] = {m: dict(smiles=[str(sm[i]) for i in g.i.values], s=g.s.values, pos=g.pos.values) for m, g in D.groupby('m', sort=True)}
    out['lists'] = lists
    return out


def t_k1_glice(od):
    sys.path.insert(0, HERE)
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    import p120_glice as G, p071_replay as R
    G.OUT = os.path.join(od, 'k1_glice')
    lane = os.path.join(G.OUT, 'mb32')
    if os.path.exists(lane):
        shutil.rmtree(lane)
    G.do_lane('mb32', R, 10)
    out = {f: json.load(open(os.path.join(lane, f))) for f in ('gl_out.json', 'ice_out.json', 'control.json')}
    chem, _, _ = R._mods()
    out['chem_file'] = chem.__file__
    return out


def run_target(name, od):
    t0 = time.time()
    if name.startswith('k2_lanes_'):
        r = t_k2_lanes(name[len('k2_lanes_'):])
    elif name == 'k2_fwd':
        r = t_k2_fwd()
    elif name == 'k3_mkeys':
        r = t_k3_mkeys(od)
    elif name == 'k4_judge':
        r = t_k4_judge()
    elif name == 'k4_p127':
        r = t_k4_p127(od)
    elif name == 'r1_term':
        r = t_r1_term(od)
    elif name == 'k1_glice':
        r = t_k1_glice(od)
    else:
        raise KeyError(name)
    pickle.dump(r, open(os.path.join(od, f'{name}.pkl'), 'wb'))
    print(f'[golden] {name} {time.time() - t0:.0f}s', flush=True)


# ------------------------------------------------------------------ 親
def spawn(name, od, cov=None, neg=None):
    py = TARGETS[name][0]
    env = dict(os.environ, PYTHONHASHSEED='0', CASMI_MAX_WORKERS=os.environ.get('CASMI_MAX_WORKERS', '16'))
    if neg:
        env['P132_NEG'] = neg
    rc = None
    if cov:
        rc = os.path.join(os.path.dirname(cov), 'coveragerc')
        open(rc, 'w').write('[run]\nbranch = True\nparallel = True\nconcurrency = multiprocessing,thread\n'
                            f'data_file = {cov}\nsource =\n    {os.path.join(ROOT, "src/casmi")}\n    {os.path.join(ROOT, "scripts")}\n')
    cmd = [py] + (['-m', 'coverage', 'run', f'--rcfile={rc}'] if cov else []) + [os.path.abspath(__file__), '_target', name, od]
    r = subprocess.run(cmd, env=env, cwd=ROOT, capture_output=True, text=True)
    log = os.path.join(od, f'{name}.log')
    open(log, 'w').write(r.stdout + '\n--- stderr\n' + r.stderr)
    return r.returncode


def gold():
    return json.load(open(GOLD)) if os.path.exists(GOLD) else {}


def cmd_record(a):
    od = outdir(a.stage, a.run); os.makedirs(od, exist_ok=True)
    ts = [t for t in STAGE_T[a.stage] if TARGETS[t][1] == a.gpu or a.only] if not a.only else a.only.split(',')
    g = gold()
    g.setdefault('versions', versions())
    assert g['versions'] == versions(), ('venv の版が R0 と違う', g['versions'], versions())
    ins = {f: sha_file(os.path.join(PR, f)) for f in INPUTS}
    g.setdefault('inputs_sha', ins)
    assert g['inputs_sha'] == ins, ('入力の sha が R0 と違う', {k for k in ins if ins[k] != g['inputs_sha'].get(k)})
    s0 = snapshot()
    res = {}
    for t in ts:
        rc = spawn(t, od)
        res[t] = dict(rc=rc, sha=sha_file(os.path.join(od, f'{t}.pkl')) if rc == 0 else None)
        print('[golden record]', a.stage, a.run, t, res[t], flush=True)
    s1 = snapshot(); wd = snap_diff(s0, s1)
    g.setdefault('runs', {}).setdefault(a.stage, {}).setdefault(a.run, {}).update(res)
    g['runs'][a.stage][a.run]['_writes_outside_p132'] = wd[:50]
    g['runs'][a.stage][a.run]['_git'] = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    os.makedirs(EVD, exist_ok=True)
    json.dump(g, open(GOLD, 'w'), indent=1, ensure_ascii=False)
    print('[golden record] 書き込み (p132 の外)', len(wd), wd[:5])
    return 0 if all(v['rc'] == 0 for v in res.values()) and not wd else 1


def summ_cmp(t, A, B):
    bad = cmp(A, B, t)
    return dict(ok=not bad, n_bad=len(bad), bad=[f'{p}: {m}' for p, m in bad[:20]])


def cmd_ident(a):
    o1, o2 = outdir(a.stage, 'run1'), outdir(a.stage, 'run2')
    g = gold(); res = {}
    for t in STAGE_T[a.stage]:
        f1, f2 = os.path.join(o1, f'{t}.pkl'), os.path.join(o2, f'{t}.pkl')
        if not (os.path.exists(f1) and os.path.exists(f2)):
            res[t] = dict(ok=None, note='run が無い'); continue
        res[t] = summ_cmp(t, pickle.load(open(f1, 'rb')), pickle.load(open(f2, 'rb')))
        print('[golden ident]', t, res[t]['ok'], res[t]['bad'][:3], flush=True)
    g.setdefault('identity', {})[a.stage] = res
    json.dump(g, open(GOLD, 'w'), indent=1, ensure_ascii=False)
    return 0


def coverage_report(cov_dir, py):
    files = [os.path.join(ROOT, s) for s in SRC_MOVED if os.path.exists(os.path.join(ROOT, s))]
    subprocess.run([py, '-m', 'coverage', 'combine', '--keep', f'--rcfile={cov_dir}/coveragerc', f'--data-file={cov_dir}/.coverage'] + sorted(
        os.path.join(cov_dir, f) for f in os.listdir(cov_dir) if f.startswith('.coverage.')), cwd=ROOT, capture_output=True)
    r = subprocess.run([py, '-m', 'coverage', 'report', '-m', '--show-missing', f'--rcfile={cov_dir}/coveragerc', f'--data-file={cov_dir}/.coverage', '--include=' + ','.join(files)],
                       cwd=ROOT, capture_output=True, text=True)
    return r.stdout + r.stderr


def cmd_check(a):
    tag = 'new' if not a.neg else f'neg_{a.neg}'
    od = outdir(a.stage, tag); os.makedirs(od, exist_ok=True)
    o1 = outdir(a.stage, 'run1')
    cov = os.path.join(od, 'cov'); os.makedirs(cov, exist_ok=True)
    g = gold()
    assert g['versions'] == versions(), ('venv の版が R0 と違う → R0 からやり直す', g['versions'], versions())
    ins = {f: sha_file(os.path.join(PR, f)) for f in INPUTS}
    assert g['inputs_sha'] == ins, ('入力の sha が R0 と違う', {k for k in ins if ins[k] != g['inputs_sha'].get(k)})
    ts = a.only.split(',') if a.only else [t for t in STAGE_T[a.stage] if TARGETS[t][1] == a.gpu]
    s0 = snapshot(); res = {}
    for t in ts:
        rc = spawn(t, od, cov=os.path.join(cov, '.coverage'), neg=a.neg)
        if rc != 0:
            res[t] = dict(ok=False, rc=rc, bad=[open(os.path.join(od, f'{t}.log')).read()[-600:]]); continue
        res[t] = summ_cmp(t, pickle.load(open(os.path.join(o1, f'{t}.pkl'), 'rb')), pickle.load(open(os.path.join(od, f'{t}.pkl'), 'rb')))
        print('[golden check]', tag, t, res[t]['ok'], res[t]['bad'][:3], flush=True)
    if not a.gpu and not a.only and not a.neg:   # 新しく足した部品の単体の検査 (旧に対応物が無い枝: guard の raise・例外の数え・新しい形式の cache)
        r = subprocess.run([VENV, '-m', 'coverage', 'run', f'--rcfile={os.path.join(cov, "coveragerc")}', '-m', 'pytest', '-q',
                            'tests/test_p132_refactor.py'], cwd=ROOT, capture_output=True, text=True)
        res['unit'] = dict(ok=r.returncode == 0, bad=[] if r.returncode == 0 else [r.stdout[-600:]])
        print('[golden check]', tag, 'unit', res['unit']['ok'], flush=True)
    s1 = snapshot(); wd = snap_diff(s0, s1)
    ext = [w for w in wd if any(w == x for x in a.ignore.split(',') if x)]   # 他の PROP の走行中のジョブが書く物 (名指しで、記録は残す)
    wd = [w for w in wd if w not in ext]
    if a.neg == 'write_p120':   # 陽性対照: 器の中で p120 の下に書いた 1 件が出るはず → 数えた後に消す
        probe = os.path.join(PR, 'p120/_p132_neg_probe')
        if os.path.exists(probe):
            os.remove(probe)
    rep = coverage_report(cov, VENV)
    os.makedirs(EVD, exist_ok=True)
    open(os.path.join(EVD, f'coverage_{a.stage}_{tag}{"_gpu" if a.gpu else ""}.txt'), 'w').write(rep)
    out = dict(stage=a.stage, tag=tag, gpu=a.gpu, targets=res, writes_outside_p132=wd[:50], n_writes=len(wd), writes_external_ignored=ext, ignore=a.ignore,
               git=subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True).stdout.strip(),
               pass_=bool(all(v.get('ok') for v in res.values()) and not wd))
    json.dump(out, open(os.path.join(EVD, f'check_{a.stage}_{tag}{"_gpu" if a.gpu else ""}.json'), 'w'), indent=1, ensure_ascii=False)
    print('[golden check]', tag, 'pass' if out['pass_'] else 'FAIL', '書き込み', len(wd), wd[:3], flush=True)
    return 0 if out['pass_'] else 1


def main():
    if len(sys.argv) > 1 and sys.argv[1] == '_target':
        neg = os.environ.get('P132_NEG')
        if neg:
            import refactor_neg  # noqa: F401  (陽性対照: import 時にわざと壊す)
        run_target(sys.argv[2], sys.argv[3]); return 0
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['record', 'ident', 'check'])
    ap.add_argument('--stage', default='R1', choices=list(STAGE_T))
    ap.add_argument('--run', default='run1')
    ap.add_argument('--gpu', action='store_true')
    ap.add_argument('--only', default='')
    ap.add_argument('--neg', default='')
    ap.add_argument('--ignore', default='', help='他の PROP の走行中のジョブが書く path (PR からの相対、カンマ区切り)。差から除き json に残す')
    a = ap.parse_args()
    return dict(record=cmd_record, ident=cmd_ident, check=cmd_check)[a.cmd](a)


if __name__ == '__main__':
    sys.exit(main())
