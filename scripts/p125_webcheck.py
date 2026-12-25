"""PROP-125 p125-web-check (R4): Web の GPU 版 (casmi26-p125b-src・casmi26-p125d-src) の visible の出力を手元と照合し、Web の秒で T・予算を組み直す。
線は experiments/evidence/p125-rule/rules_add10.json (Web の出力を取る前に固定、2026-11-04)。PROP-121 の p121_webcheck.py の型。
  W0 版 (NB のセル一致) / W1 重み (MANIFEST) / W2 lightgbm / W3a A の子の再計算 / W3b C の表の作り直し / W3c 推論と 25 本 / W3d submission /
  W4 T / W5 予算 / W6 健全性 / W7 2 kernel の照合 (pair)
入力: data/processed/p125/web/<b|d>/{kroot,pull,kernel_list.csv,status.txt} (kg.sh kernels output・pull、git 外)
出力: data/processed/p125/webcheck/<b|d>/ (A の再計算、git 外) / experiments/evidence/p125-web-check/webcheck_<b|d>.json・pair.json (数だけ)
usage: CASMI_MAX_WORKERS=4 scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p125_webcheck.py {b|d|pair}
       (.venv_fwd の部分は子プロセスで呼ぶ: --achild <cfg> / --s2p <working> <arm>)
"""
import argparse, hashlib, json, math, os, re, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
WT = HERE.parent
P = (WT / 'data').resolve() / 'processed'
WEB = P / 'p125/web'
LOC = P / 'p125/final/visible/kroot/kaggle/working'   # 焼いた NB b (97635858) の手元の visible の nbrun
SM = P / 'p125/smoke'
EV = WT / 'experiments/evidence/p125-web-check'
RULES = json.load(open(WT / 'experiments/evidence/p125-rule/rules_add10.json'))
KID = {'b': 'kanekotakafumi/casmi26-p125b-src', 'd': 'kanekotakafumi/casmi26-p125d-src'}
NB_LOCAL = {'b': P / 'kaggle_push/casmi26-p125b-src/casmi26-p125b.ipynb', 'd': P / 'kaggle_push/casmi26-p125d-src/casmi26-p125d.ipynb'}
ARM = {'b': 'bp_allow', 'd': 'c_rel'}
MAN_SHA16 = '11915e14c23fdb04'
LGB_OK = '4.6.0'
C125_VER = '125.2'
N_HID = 400
BUDGET = dict(ICE=5400.0, GL=4000.0, GL2=1200.0)
T_LANES = ['e180_400', 'jnp_c1', 'rest_0', 'rest_1', 'rest_2']
TAU_PAIR0, N_LB, M2 = 0.005, 124, 0.25


def jl(p):
    return json.load(open(p))


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def wroot(k):
    """kernels output の木で working に当たる dir (p125_health.json のある dir)"""
    hits = sorted(Path(WEB / k / 'kroot').rglob('p125_health.json'))
    assert len(hits) == 1, ('Web の p125_health.json が 1 つでない', k, hits)
    return hits[0].parent


# ---------------------------------------------------------------- .venv_fwd の子 (NB と同じ rdkit 2025.03.6)
def achild(cfg_path):
    sys.path.insert(0, str(HERE))
    from a121 import nb
    nb.cli(cfg_path)


def s2p(w, arm):
    sys.path.insert(0, str(HERE))
    import p125_s2p as S
    sub = S.sub_lists(os.path.join(w, 'submission.csv'))
    src = jl(os.path.join(w, 'p125/lists.json'))[arm]
    bad = [m for m in sub if sub[m] != S.destereo_list(src.get(m) or [])]
    print(json.dumps(dict(rdkit=S.RDV, n_mol=len(sub), n_src=len(src), same_mols=set(sub) == set(src), mismatch=len(bad), ex=bad[:5],
                          pass_=bool(set(sub) == set(src) and not bad))))


def fwd(args):
    r = subprocess.run([str(WT / '.venv_fwd/bin/python'), __file__] + args, capture_output=True, text=True,
                       env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1', NUMBA_NUM_THREADS='1', OMP_NUM_THREADS='1', CUDA_VISIBLE_DEVICES=''))
    return r


# ---------------------------------------------------------------- 各 kernel
def w0(k, w):
    o = dict(kernel=KID[k], kernel_list=(WEB / k / 'kernel_list.csv').read_text().strip() if (WEB / k / 'kernel_list.csv').is_file() else None,
             status=(WEB / k / 'status.txt').read_text().strip() if (WEB / k / 'status.txt').is_file() else None,
             version='版 2 の見込み (v1 = CPU push の GPU ガードで ERROR、版の番号は API で取れない、要確認)')
    pulled = sorted((WEB / k / 'pull').glob('*.ipynb'))
    assert pulled, ('kernels pull の NB が無い', k)
    a, b = jl(pulled[0])['cells'], jl(NB_LOCAL[k])['cells']
    src = lambda c: ''.join(c['source']) if isinstance(c['source'], list) else c['source']   # noqa: E731
    ne = [i for i, (x, y) in enumerate(zip(a, b)) if src(x) != src(y) or x['cell_type'] != y['cell_type']]
    o.update(n_cells_web=len(a), n_cells_local=len(b), cells_differ=ne[:10], local_nb_sha=sha256(NB_LOCAL[k])[:8])
    meta = jl(WEB / k / 'pull/kernel-metadata.json')
    o['meta'] = {kk: meta.get(kk) for kk in ('enable_gpu', 'enable_internet', 'dataset_sources', 'competition_sources')}
    o['pass_'] = bool(len(a) == len(b) and not ne and 'COMPLETE' in (o['status'] or ''))
    return o


def w1(h, w):
    man = jl(P / 'kaggle_assets/casmi26-p125-c/casmi26-p125-c/MANIFEST.json')
    loaded = (w / 'p102p_loaded.json').read_text() if (w / 'p102p_loaded.json').is_file() else ''
    # 手元の重み 16 本の sha256 も MANIFEST と一致 (R4′・S0 と同じ重み)
    mods = man['models']
    loc_bad = []
    for name, v in (mods.items() if isinstance(mods, dict) else [(m, None) for m in mods]):
        want = v if isinstance(v, str) else (v or {}).get('sha256')
        f = P / 'p125/c0/models' / Path(name).name
        if want is None or not f.is_file() or sha256(f) != want:
            loc_bad.append(name)
    o = dict(man_sha=h.get('man_sha'), n_models=h.get('n_models'), c125=h.get('c125'), loaded_has_p125c='casmi26-p125-c' in loaded,
             manifest_models=len(mods), local_models_bad=loc_bad)
    o['pass_'] = bool(h.get('man_sha') == MAN_SHA16 and h.get('n_models') == 16 and h.get('c125') == C125_VER and o['loaded_has_p125c']
                      and not loc_bad and len(mods) == 16)
    return o


def w2(h, h121):
    child = (h121.get('child') or {})
    o = dict(web_p125=h.get('lightgbm'), web_a_child=child.get('lightgbm'), rdkit_child=child.get('rdkit'))
    o['pass_'] = bool(o['web_p125'] == LGB_OK and o['web_a_child'] == LGB_OK)
    return o


def cmp_A(a, b):
    """W3a の線 (rules_add10): 行と順・int/bool/str 完全一致 (lib_rank は両方の lib < 1e-9 の行を許す)、float32 ≤ 8 ULP・float64 |差| ≤ 1e-6"""
    import numpy as np
    import pandas as pd
    out = dict(rows_a=len(a), rows_b=len(b), cols_same=list(a.columns) == list(b.columns))
    if not out['cols_same'] or len(a) != len(b):
        ka = set(zip(a.molecule_id, a.key)); kb = set(zip(b.molecule_id, b.key))
        out.update(only_a=len(ka - kb), only_b=len(kb - ka), pass_=False)
        return out
    out['order_same'] = bool((a.molecule_id.values == b.molecule_id.values).all() and (a.key.values == b.key.values).all())
    bad, diag = {}, {}
    lr_ne = a.lib_rank.values != b.lib_rank.values
    lr_noise = lr_ne & (a.lib.values.astype(np.float64) < 1e-9) & (b.lib.values.astype(np.float64) < 1e-9)
    out['lib_rank_noise_rows'] = int(lr_noise.sum())
    if (lr_ne & ~lr_noise).any():
        bad['lib_rank'] = dict(n=int((lr_ne & ~lr_noise).sum()))
    for c in a.columns:
        if c == 'lib_rank':
            continue
        x, y = a[c], b[c]
        if pd.api.types.is_float_dtype(x):
            xv, yv = x.values, y.values
            nn = np.isnan(xv.astype(float)) & np.isnan(yv.astype(float))
            neq = ~((xv == yv) | nn)
            row = dict(n_ne=int(neq.sum()))
            if x.dtype == np.float32 and y.dtype == np.float32:
                ulp = np.abs(xv.view(np.int32).astype(np.int64) - yv.view(np.int32).astype(np.int64))
                ulp = np.where(nn, 0, ulp)
                row['max_ulp'] = int(ulp.max()) if len(ulp) else 0
                # rules_add10 W3a_amend_control: ≤ 8 ULP または |差| ≤ 1e-9 (0 付近の雑音)
                d = np.where(nn, 0.0, np.abs(xv.astype(float) - yv.astype(float)))
                row['n_bad'] = int(((ulp > 8) & (d > 1e-9)).sum()); row['max_abs'] = float(d.max()) if len(d) else 0.0
                if row['n_bad']:
                    bad[c] = row
            else:
                d = np.where(nn, 0.0, np.abs(xv.astype(float) - yv.astype(float)))
                d = np.where(np.isnan(d), np.inf, d)
                row['max_abs'] = float(d.max()) if len(d) else 0.0
                if row['max_abs'] > 1e-6:
                    bad[c] = row
            diag[c] = row
        else:
            ne = ~((x.values == y.values) | (pd.isna(x).values & pd.isna(y).values))
            if ne.any():
                bad[c] = dict(n=int(ne.sum()))
    out['bad_cols'] = bad
    out['float_diag'] = diag
    out['pass_'] = bool(out['order_same'] and not bad)
    return out


def w3a(k, w):
    import pandas as pd
    cfg = jl(LOC / 'p121/cfg.json')
    od = P / 'p125/webcheck' / k
    od.mkdir(parents=True, exist_ok=True)
    cfg.update(test=str(w / 'smoke_comp/test.parquet'), z=str(w / 'p096_qz.npz'), base_keys=str(w / 'p121/base_keys.pkl'),
               eng=str(w / 'eng_lists_v5.json'), out_dir=str(od), workers=int(os.environ.get('CASMI_MAX_WORKERS', '4')))
    for kk in ('test', 'z', 'base_keys', 'eng'):
        assert Path(cfg[kk]).is_file(), ('Web の入力が無い', cfg[kk])
    json.dump(cfg, open(od / 'cfg.json', 'w'), indent=1)
    t0 = time.time()
    r = fwd(['--achild', str(od / 'cfg.json')])
    (od / 'child.log').write_text(r.stdout + '\n--- stderr\n' + r.stderr)
    assert r.returncode == 0, ('A の子が落ちた', r.stderr[-2000:])
    A, Aw = pd.read_parquet(od / 'A.parquet'), pd.read_parquet(w / 'p121/A.parquet')
    o = dict(cmp=cmp_A(A, Aw), secs=round(time.time() - t0, 1), n_mol_web=int(Aw.molecule_id.nunique()))
    sys.path.insert(0, str(HERE))
    from a121 import alpha as AL
    o['alpha_cols_bit_identical'] = {c: bool(((A[c].values == Aw[c].values) | (pd.isna(A[c]).values & pd.isna(Aw[c]).values)).all()) for c in AL.COLS}
    o['pass_'] = o['cmp']['pass_']
    # 記述: Web の A vs 手元の final/visible の A (z の GPU の違いの分)
    Al = pd.read_parquet(LOC / 'p121/A.parquet')
    kw, kl = set(zip(Aw.molecule_id, Aw.key)), set(zip(Al.molecule_id, Al.key))
    o['desc_vs_local'] = dict(rows_web=len(Aw), rows_local=len(Al), only_web=len(kw - kl), only_local=len(kl - kw),
                              inB_web=int(Aw.A_a_inB.sum()), inB_local=int(Al.A_a_inB.sum()))
    return o


def w3bc(k, w, h):
    import numpy as np
    import pandas as pd
    import lightgbm as lgb
    sys.path.insert(0, str(HERE))
    import p125_identity as I
    from c125 import feat as CF
    T = pd.read_parquet(w / 'p125/ctab.parquet')
    # p125_identity.s1prime と同じ作り直し (Web の木に input が無いので入力の Dataset は手元の final の木から)。
    # 合否は S1 の dtype の許容 (rules_add10 W3b)、ビット一致は記述
    MN = jl(w / 'p125/mk_nb.json')
    miss = set()

    def mkn(s):
        if s not in MN:
            miss.add(s); return None
        return MN[s]
    A = pd.read_parquet(w / 'p121/A.parquet')
    from c125 import nbio as CN
    GLd, ICEd = jl(w / 'gl_work/gl_out.json'), jl(w / 'ice_work/ice_out.json')
    AD = jl(w / 'p125/adds.json')
    E1 = {m: (v[0], v[1]) for m, v in jl(w / 'p125/e1raw.json').items()}
    PC5 = jl(w / 'pc_lists_v5.json')
    in_ = LOC.parent / 'input'   # 入力の Dataset (pctier・知名度) は Web と同じ版を手元の final の木から
    pop = CN.PcPop(str(in_ / 'casmi26-p103-pctier'), str(in_ / 'casmi26-p103-assets/casmi26-pubchem-popularity-prior'))
    S = CF.load_set(A, mkn)
    Pp, pmiss = CF.pc_long(PC5, pop, mkn)
    F = CF.build(S, CF.long_scores(CF.merge_first(GLd, AD['gl']), 'gl', mkn), CF.long_scores(CF.merge_first(ICEd, AD['ice']), 'ice', mkn),
                 CF.long_scores(AD['frag'], 'frag', mkn), CF.e1_long(E1, mkn), Pp)
    same_order = len(T) == len(F) and bool((T.molecule_id.astype(str).values == F.molecule_id.astype(str).values).all()) and \
        bool((T.key.values == F.key.values).all())
    tol, bit = {}, {}
    if same_order:
        for c in [c for c in T.columns if not c.startswith('p_')]:
            x, y = T[c].values, F[c].values
            if x.dtype.kind in 'fc' or y.dtype.kind in 'fc':
                nb_ = int((~((np.isnan(x.astype(float)) & np.isnan(y.astype(float))) | (x.astype(float) == y.astype(float)))).sum())
                if nb_:
                    bit[c] = nb_
            if x.dtype.kind == 'f' or y.dtype.kind == 'f':
                dt = 'float32' if (x.dtype == np.float32 and y.dtype == np.float32) else 'float64'
                ok = I.ulp_ok(x, y, dt)
                if (~ok).any():
                    tol[c] = dict(dtype=dt, bad=int((~ok).sum()))
            else:
                n = int(sum(1 for a, b in zip(x, y) if not (a == b or (a is None and b is None) or (a != a and b != b))))
                if n:
                    tol[c] = dict(dtype=str(x.dtype), bad=n)
    w3b = dict(rows_web=len(T), rows_re=len(F), same_order=same_order, mk_missing=len(miss), bit_bad_cols=bit, bit_identical=bool(same_order and not bit and not tol),
               tol_bad_cols=tol, pc_window_miss=pmiss)
    w3b['pass_'] = bool(same_order and not miss and not tol)
    # W3c: 手元の重みで推論 → 点と 25 本
    B = {arm: [lgb.Booster(model_file=str(P / 'p125/c0/models' / f'{arm}_s{sd}.txt')) for sd in CF.SEEDS] for arm in CF.ARMS}
    CF.check_boosters(B)
    L = jl(w / 'p125/lists.json')
    AL = I.sub_lists(w / 'p125/submission_alpha_d.csv')
    capm = set().union(*map(set, jl(w / 'p125/capped.json').values()))

    def mkl(s):
        return MN[s] if s in MN else ('#miss#' + s)
    w3c = dict(lightgbm_local=lgb.__version__, capped_mols=len(capm), arms={})
    for arm, feats in CF.ARMS.items():
        p = CF.predict_agg(B[arm], T, feats)
        q = T['p_' + arm].values.astype(float)
        rel = np.abs(p - q) <= 1e-12 * np.maximum(np.maximum(np.abs(p), np.abs(q)), 1e-300)
        Lc = CF.order(T, p)
        bad = []
        for m, al in AL.items():
            exp = al if (m in capm or not Lc.get(m)) else CF.fill_short(Lc[m], al, mkl)[0]
            if exp != L[arm].get(m):
                bad.append(m)
        w3c['arms'][arm] = dict(n_rows=int(len(p)), pred_bad=int((~rel).sum()), pred_bit_identical=bool((p == q).all()), pred_max_abs=float(np.abs(p - q).max()),
                                n_mol=len(AL), list_mismatch=len(bad), ex=bad[:5], lists_mols_same=set(L[arm]) == set(AL))
    w3c['pass_'] = bool(all(v['pred_bad'] == 0 and v['list_mismatch'] == 0 and v['lists_mols_same'] for v in w3c['arms'].values()))
    return w3b, w3c


def w3d(k, w, h):
    r = fwd(['--s2p', str(w), h['arm']])
    assert r.returncode == 0, ('s2p の子が落ちた', r.stderr[-2000:])
    eq = json.loads(r.stdout.strip().splitlines()[-1])
    sys.path.insert(0, str(HERE))
    import p121_webcheck as W121
    form = W121.check_sub(str(w / 'submission.csv'))
    return dict(eq=eq, form=form, pass_=bool(eq['pass_'] and form['pass_']))


def w4w5(h, h121, k):
    te = jl(WT / 'experiments/evidence/p125-c0/time/t_est.json')
    tpl = jl(P / 'p121/tp_local/meta.json')
    hl = jl(LOC / 'p125_health.json')
    tp = h121.get('time_pass') or {}
    k_tp = (tp['probe_secs'] / tp['n_mol']) / (tpl['probe_secs'] / tpl['n_tasks'])

    def cpu_s(x):
        a = x['add']
        return max(0.0, float(x['secs_add']) - sum(float(a['secs'][kk]) for kk in ('ice', 'gl', 'frag'))) + float(x['secs_c'])
    k_c = cpu_s(h) / cpu_s(hl)
    k2 = max(k_tp, k_c)
    sw, sl = h['sim_secs'], hl['sim_secs']
    t4 = {kk: sw[kk] / sl[kk] for kk in ('ICE', 'GL', 'GL2', 'ICE_add', 'GL_add')}
    lanes = {}
    for L in T_LANES:
        x = jl(SM / L / 'kroot/kaggle/working/p125_health.json')
        n = int(x['n_te']); sc = N_HID / n
        tl = te['lanes'][L]
        alpha = 4.5 * tl['ratio'] + tl['T_A'] * (N_HID / tl['n_mol']) * k_tp / 3600   # t_est の式 (ratio = (T_nb − T_A) / T_v5、rest は e180 の比を借りる)
        a = x['add']
        rest = max(0.0, float(x['secs_add']) - sum(float(a['secs'][kk]) for kk in ('ice', 'gl', 'frag')))
        new = dict(GL_add=x['sim_secs']['GL_add'] * sc * t4['GL_add'], ICE_add=x['sim_secs']['ICE_add'] * sc * t4['ICE_add'],
                   cpu=(rest + a['secs']['frag'] + x['secs_c'] + x.get('secs_dup', 0) + x.get('secs_health', 0)) * sc * k2)
        lanes[L] = dict(alpha_h=round(alpha, 3), new_h=round(sum(new.values()) / 3600, 3), T_h=round(alpha + sum(new.values()) / 3600, 3),
                        new_s=new, smoke_T_h=jl(WT / 'experiments/evidence/p125-smoke/agg.json')['T']['per_lane'][L])
    Tm = max(v['T_h'] for v in lanes.values())
    w4 = dict(k_tp=round(k_tp, 3), k_c=round(k_c, 3), k_cpu_used=round(k2, 3), k_cpu_smoke=te['k_cpu'], t4_web=t4,
              t4_smoke=te['t4_ratio'], web_tp=tp, web_p125_secs=dict(secs_add=h['secs_add'], secs_c=h['secs_c'], secs_total=h.get('secs_total'), add_secs=h['add']['secs']),
              local_p125_secs=dict(secs_add=hl['secs_add'], secs_c=hl['secs_c'], secs_total=hl.get('secs_total'), add_secs=hl['add']['secs']),
              lanes=lanes, max_h=Tm, jnp_c1_margin_to_9h=round(9 - lanes['jnp_c1']['T_h'], 3), line_h=7.5, report_h=8.5,
              reading='pass' if Tm <= 7.5 else ('report' if Tm <= 8.5 else 'fail'))
    w4['pass_'] = Tm <= 7.5
    e = jl(SM / 'e180_400/kroot/kaggle/working/p125_health.json')['sim_secs']
    j = jl(SM / 'jnp_c1/kroot/kaggle/working/p125_health.json')
    w5 = {}
    for kk in BUDGET:
        v = e[kk] * t4[kk] + (e.get(kk + '_add', 0.0) * t4.get(kk + '_add', 0.0))
        vj = (j['sim_secs'][kk] * t4[kk] + j['sim_secs'].get(kk + '_add', 0.0) * t4.get(kk + '_add', 0.0)) * N_HID / int(j['n_te'])
        w5[kk] = dict(e180_400_s=round(v, 1), frac=round(v / BUDGET[kk], 3), jnp_c1_400_frac=round(vj / BUDGET[kk], 3))
    w5 = dict(per=w5, line=0.5, pass_=all(v['frac'] <= 0.5 for v in w5.values()))
    return w4, w5


def w6(k, w, h, h121):
    ch = jl(w / 'casmi_health.json')
    logs = [p for p in Path(WEB / k / 'kroot').rglob('*.log')]
    txt = ''
    for p in logs:
        try:
            txt += ''.join(x.get('data', '') for x in json.load(open(p)))
        except Exception:
            txt += p.read_text(errors='replace')
    o = dict(arm=h.get('arm'), hidden=h.get('hidden'), wiring=h.get('wiring'), fallback_n=(h.get('fallback') or {}).get('n'), capped_n=h['add'].get('capped_n'),
             empty_lists=h.get('empty_lists'), replaced=h.get('replaced'), n_errors=ch.get('n_errors'), gpu=ch.get('gpu'), mode=h121.get('mode'),
             n_exception=h121.get('n_exception'), tp_rc=(h121.get('time_pass') or {}).get('rc'), health_ok_in_log='[p125] HEALTH_OK' in txt,
             n_traceback=txt.count('Traceback'), log_files=[str(p.name) for p in logs], visible_secs=ch.get('secs'), mem_gb=h.get('mem_gb'),
             add_status=h['add'].get('status'), cov_miss_frac=h.get('cov_miss_frac'), pc_window_miss_frac=h.get('pc_window_miss_frac'), flat_frac=h.get('flat_frac'),
             arms_differ_mols=h.get('arms_differ_mols'), n_te=h.get('n_te'))
    o['pass_'] = bool(o['arm'] == ARM[k] and o['hidden'] is False and o['wiring'] == [] and o['fallback_n'] == 0 and o['capped_n'] == 0
                      and o['empty_lists'] == 0 and o['replaced'] is True and o['n_errors'] == 0 and o['gpu'] == 'Tesla T4'
                      and o['mode'] == 'alpha_d' and o['n_exception'] == 0 and o['tp_rc'] == 0 and o['health_ok_in_log'])
    return o


def one(k):
    w = wroot(k)
    h, h121 = jl(w / 'p125_health.json'), jl(w / 'p121_health.json')
    res = dict(prop='PROP-125', kernel=KID[k], rules='experiments/evidence/p125-rule/rules_add10.json', working=str(w.relative_to(P)))
    res['W0'] = w0(k, w)
    res['W1'] = w1(h, w)
    res['W2'] = w2(h, h121)
    res['W6'] = w6(k, w, h, h121)
    res['W3b'], res['W3c'] = w3bc(k, w, h)
    res['W3d'] = w3d(k, w, h)
    res['W3a'] = w3a(k, w)
    res['W4'], res['W5'] = w4w5(h, h121, k)
    res['pass'] = {kk: bool(res[kk]['pass_']) for kk in ('W0', 'W1', 'W2', 'W3a', 'W3b', 'W3c', 'W3d', 'W4', 'W5', 'W6')}
    res['all_pass'] = all(res['pass'].values())
    return res


# ---------------------------------------------------------------- 2 kernel の照合
def pair():
    import numpy as np
    import pandas as pd
    wb, wd = wroot('b'), wroot('d')
    o = {}
    zb, zd = np.load(wb / 'p096_qz.npz', allow_pickle=True), np.load(wd / 'p096_qz.npz', allow_pickle=True)
    o['z'] = dict(keys_same=sorted(zb.files) == sorted(zd.files),
                  arrays_equal={f: bool(np.array_equal(zb[f], zd[f])) for f in zb.files if f in zd.files})
    o['z']['bit'] = bool(o['z']['keys_same'] and all(o['z']['arrays_equal'].values()))
    if 'z' in zb.files and 'z' in zd.files and zb['z'].shape == zd['z'].shape:
        o['z']['max_abs'] = float(np.nanmax(np.abs(zb['z'].astype(float) - zd['z'].astype(float))))
    Ab, Ad = pd.read_parquet(wb / 'p121/A.parquet'), pd.read_parquet(wd / 'p121/A.parquet')
    kb, kd = set(zip(Ab.molecule_id, Ab.key)), set(zip(Ad.molecule_id, Ad.key))
    o['A'] = dict(bit=bool(Ab.equals(Ad)), rows=[len(Ab), len(Ad)], only_b=len(kb - kd), only_d=len(kd - kb),
                  inB_set_same=set(zip(Ab.molecule_id[Ab.A_a_inB], Ab.key[Ab.A_a_inB])) == set(zip(Ad.molecule_id[Ad.A_a_inB], Ad.key[Ad.A_a_inB])))
    for nm, rel in (('gl_out', 'gl_work/gl_out.json'), ('ice_out', 'ice_work/ice_out.json'), ('adds', 'p125/adds.json'), ('e1raw', 'p125/e1raw.json'),
                    ('pc_lists_v5', 'pc_lists_v5.json'), ('submission_alpha_d', 'p125/submission_alpha_d.csv')):
        o[nm] = dict(bit=sha256(wb / rel) == sha256(wd / rel))
        if not o[nm]['bit'] and rel.endswith('.json'):
            o[nm]['json_equal'] = jl(wb / rel) == jl(wd / rel)
    Tb, Td = pd.read_parquet(wb / 'p125/ctab.parquet'), pd.read_parquet(wd / 'p125/ctab.parquet')
    cols = [c for c in Tb.columns if not c.startswith('p_')]
    o['ctab_non_p'] = dict(bit=bool(list(Tb.columns) == list(Td.columns) and Tb[cols].equals(Td[cols])), rows=[len(Tb), len(Td)])
    o['ctab_p'] = {c: bool(np.array_equal(Tb[c].values, Td[c].values)) for c in Tb.columns if c.startswith('p_') and c in Td.columns and len(Tb) == len(Td)}
    Lb, Ld = jl(wb / 'p125/lists.json'), jl(wd / 'p125/lists.json')
    o['lists'] = {arm: dict(n_mol=len(Lb[arm]), n_diff=sum(Lb[arm].get(m) != Ld[arm].get(m) for m in set(Lb[arm]) | set(Ld[arm]))) for arm in Lb}
    n_vis = len(Lb['bp_allow']); nd = o['lists']['bp_allow']['n_diff']
    tau_add = math.sqrt((nd / n_vis) * M2 / N_LB) if nd else 0.0
    tau_new = math.sqrt(TAU_PAIR0 ** 2 + tau_add ** 2)
    band = jl(WT / 'experiments/evidence/p125-smoke/band.json')['pair_d_minus_bp']
    hw_new = math.sqrt((1.96 * band['SE_pair']) ** 2 + tau_new ** 2)
    o['tau'] = dict(n_vis=n_vis, n_diff_bp_allow=nd, tau_add=tau_add, tau_pair_old=TAU_PAIR0, tau_pair_new=tau_new, halfwidth_old=band['halfwidth'],
                    halfwidth_new=hw_new, center=band['center'], reregister=bool(nd > 0))
    o['upstream_bit'] = bool(o['z']['bit'] and o['A']['bit'] and o['gl_out']['bit'] and o['ice_out']['bit'] and o['adds']['bit'])
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('which', nargs='?', choices=['b', 'd', 'pair'])
    ap.add_argument('--achild')
    ap.add_argument('--s2p', nargs=2)
    a = ap.parse_args()
    if a.achild:
        return achild(a.achild)
    if a.s2p:
        return s2p(*a.s2p)
    EV.mkdir(parents=True, exist_ok=True)
    if a.which is None:   # --control: 計器の identity control (手元の final/visible の出力を Web の代わりに入れる。W3a〜W3d がビット一致で通るか)
        h = jl(LOC / 'p125_health.json')
        b_, c_ = w3bc('b', LOC, h)
        r = dict(control=True, working=str(LOC.relative_to(P)), W3b=b_, W3c=c_, W3d=w3d('b', LOC, h), W3a=w3a('ctl', LOC))
        r['pass'] = {kk: bool(r[kk]['pass_']) for kk in ('W3a', 'W3b', 'W3c', 'W3d')}
        r['all_pass'] = all(r['pass'].values())
        (EV / 'webcheck_control.json').write_text(json.dumps(r, ensure_ascii=False, indent=1, default=str))
        print(json.dumps({k: r[k] for k in ('pass', 'all_pass')}, ensure_ascii=False))
        return
    r = pair() if a.which == 'pair' else one(a.which)
    out = EV / ('pair.json' if a.which == 'pair' else f'webcheck_{a.which}.json')
    out.write_text(json.dumps(r, ensure_ascii=False, indent=1, default=str))
    keep = ('pass', 'all_pass', 'tau', 'upstream_bit', 'lists')
    print(json.dumps({k: v for k, v in r.items() if k in keep}, ensure_ascii=False, default=str))


if __name__ == '__main__':
    main()
