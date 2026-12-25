"""PROP-100: engine 1 (本線 p097 の v1 engine + fe_v4) を手元で回し、候補・特徴を保存する (.venv_fwd = rdkit 2025.3.6、GPU)。

本線 NB の engine 1 のセル (設定 '# CASMI26 v4n'・'# SMOKE switch'・'# v1 engine code'・'# v1 engine exactly') を exec して E (v1 engine)・V (V1FE)・
RK (ranker_v4b) を作り (p092_probe の stage engine と同じ置き換え)、そのあと cell 17 ('# all molecules -> base lists') の代わりに自前の loop で
query ごとに V.run を呼ぶ。FP の構成 (--fp):
  ahmed : NB のまま (bank = fpnet_full1、V.banks = fe_A・fe_B・fe_D) = base と repro の特徴
  own   : bank = Q (PROP-096 の自前 FPNet、seed 7・17 の平均、single は spectrum ごと・merged は極性ごと)、V.banks = [Q s7, Q s17, fe_D]、
          el の 5 特徴 (Q に要素数の頭が無い) は 0。own-noD の model_views 4 本 (fzABD_gap/rank・rank_spread/worst を A・B の 2 本で) も同時に計算
--mode rows : query = data/processed/p100/queries.parquet (p100_prep.py) の残した分子、class c1・c2・c3 を作る
               c1 = query の library の正解構造の spectrum を隠す / c2 = 正解構造の spectrum を全部隠す / c3 = c2 + 正解の pool の行を外す (drop_pid)
--mode eval : 読む panel (e180_400・mb116: library = 全 train / jnp_c1: library = train から np-examples の行を除く comp) を模擬なしで
出力: data/processed/p100/{rows,eval}/<fp>/<panel>/c<k>of<n>.pkl (git 外)。1 group = dict(M (n, len(cols)) float32, key, smiles, pid, formula,
      lib_max, secs, base_score (ahmed の構成のときだけ ranker_v4b の点)) と meta (cols・数え)
usage:
  CUDA_VISIBLE_DEVICES=$(scripts/gpu_pick.sh) CASMI_MEM_GB=0 scripts/run_limited.sh --cores 2 .venv_fwd/bin/python scripts/p100_rows.py \
     --mode rows --fp own --chunk 0/16
"""
import argparse, json, os, pickle, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
WT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(WT, 'data'))
sys.path.insert(0, os.path.join(WT, 'src'))
NB = os.path.join(MAIN, 'processed/kaggle_push/casmi26-p097-src/casmi26-p097.ipynb')
OUT = os.path.join(MAIN, 'processed/p100')
ASSETS = {'casmi26-p071-assets': os.path.join(MAIN, 'processed/kaggle_assets/casmi26-p071-assets'),
          'casmi26-p026-pctier': os.path.join(MAIN, 'processed/kaggle_assets/casmi26-p026-pctier')}
COMP_NAME = 'enveda-CASMI26-molecule-id-mass-spectra'
SPEC_FULL = os.path.join(MAIN, 'processed/p042/local/mb116/kroot/kaggle/working/work')
SPEC_JNP = os.path.join(OUT, 'spec_jnp_c1')
# PROP-103 段 2: 資産の木 (scripts/p103_s2_assets.py) と出力の根を env で替える (既定は不変)。spec cache は train_structs (自前の表と全行一致、
# gate 0-b) だけに依るので元のまま使う
if os.environ.get('P103_ASSET_ROOT'):
    ASSETS['casmi26-p071-assets'] = os.path.realpath(os.environ['P103_ASSET_ROOT'])
    assert os.path.isdir(os.path.join(ASSETS['casmi26-p071-assets'], 'casmi26-v2-pool')), ASSETS
if os.environ.get('P103_OUT'):
    OUT = os.path.realpath(os.environ['P103_OUT'])
SPEC_FILES = ('spec_it.npy', 'spec_meta.parquet', 'spec_mz.npy', 'spec_off.npy')
POOL_FILES = ('pool_meta.parquet', 'pool_fp.npy', 'pool_frag_off.npy', 'pool_frag_mass.npy', 'fp_bits.npy', 'train_structs.parquet', 'train_fp_sel.npy')
COMPS = {'e180_400': os.path.join(MAIN, 'processed/p033/panels/e180_400'), 'mb116': os.path.join(MAIN, 'processed/p033/panels/mb116'),
         'jnp_c1': os.path.join(MAIN, 'processed/p093/diag/jnp_c1/comp')}
QPANELS = {'h': os.path.join(MAIN, 'processed/p096/panels/h'), 'j_e180': os.path.join(MAIN, 'processed/p096/panels/j_e180'),
           'j_np': os.path.join(MAIN, 'processed/p096/panels/j_np'),   # j_np = PROP-122 の J-c1np (--jc1 のときだけ問いに入る)
           'j_alt': os.path.join(MAIN, 'processed/p096/panels/j_alt')}  # j_alt = PROP-123 の J-c1x (--jc1 のときだけ問いに入る)
QNETS = {7: ('fp_single_all_q_s7_last.pt', 'fp_merged_all_q_s7_last.pt'), 17: ('fp_single_all_q_s17_last.pt', 'fp_merged_all_q_s17_last.pt')}
QDIR = os.path.join(MAIN, 'processed/p096/fpnet')
NB_Q = 10226
EL = ['el_c', 'el_n', 'el_o', 'el_sum', 'el_rank']
AB6 = ['model_views__fzA_gap', 'model_views__fzA_rank', 'model_views__fzA_z', 'model_views__fzB_gap', 'model_views__fzB_rank', 'model_views__fzB_z']
NOD4 = ['model_views__fzABD_gap', 'model_views__fzABD_rank', 'model_views__rank_spread', 'model_views__rank_worst']

C3_PIP = "r = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-index', '--no-deps', whl[0]], capture_output=True, text=True)"
C3_PIP_NEW = "r = subprocess.CompletedProcess([], 0, '[p100] 主 rdkit の pip install は飛ばす (.venv_fwd は元から 2025.03.6)', '')"
C14_BUILD = "build_spec_cache(os.path.join(COMP, 'train.parquet'), 'work')"
C14_BUILD_NEW = "assert all(os.path.exists(f'work/{_f}') for _f in P100_SPEC), '[p100] 共有 spec cache が無い'"


def sub(src, old, new, n=1):
    assert src.count(old) == n, (old[:70], src.count(old))
    return src.replace(old, new)


def cells():
    nb = json.load(open(NB))
    cs = [''.join(c['source']) if isinstance(c['source'], list) else c['source'] for c in nb['cells'] if c['cell_type'] == 'code']
    def one(h):
        i = [k for k, c in enumerate(cs) if c.startswith(h)]
        assert len(i) == 1, (h, i)
        return cs[i[0]]
    return [one(h) for h in ('# CASMI26 v4n', '# SMOKE switch', '# v1 engine code', '# v1 engine exactly')]


def build_jnp_spec():
    """jnp_c1 の comp (train から np-examples の行を除く) の spec cache を 1 回だけ作る (cell 14 の build_spec_cache と同じ関数)。"""
    if all(os.path.exists(os.path.join(SPEC_JNP, f)) for f in SPEC_FILES):
        return
    os.makedirs(SPEC_JNP, exist_ok=True)
    pool = os.path.join(ASSETS['casmi26-p071-assets'], 'casmi26-v2-pool')
    for f in POOL_FILES:
        d = os.path.join(SPEC_JNP, f)
        if not os.path.islink(d):
            os.symlink(os.path.join(pool, f), d)
    sys.path.insert(0, os.path.join(ASSETS['casmi26-p071-assets'], 'casmi26-v4b-models/code'))
    from casmi.build import build_spec_cache
    tmp = SPEC_JNP + '.tmp'
    os.makedirs(tmp, exist_ok=True)
    for f in POOL_FILES:
        d = os.path.join(tmp, f)
        if not os.path.islink(d):
            os.symlink(os.path.join(pool, f), d)
    build_spec_cache(os.path.join(COMPS['jnp_c1'], 'train.parquet'), tmp)
    for f in SPEC_FILES:
        os.replace(os.path.join(tmp, f), os.path.join(SPEC_JNP, f))


def setup(kroot, comp, spec):
    inp = os.path.join(kroot, 'kaggle', 'input'); wk = os.path.join(kroot, 'kaggle', 'working')
    os.makedirs(inp, exist_ok=True); os.makedirs(os.path.join(wk, 'work'), exist_ok=True)
    for name, src in list(ASSETS.items()) + [(COMP_NAME, comp)]:
        dst = os.path.join(inp, name)
        if os.path.islink(dst):
            assert os.readlink(dst) == src, (dst, os.readlink(dst), src)
        else:
            os.symlink(src, dst)
    for f in SPEC_FILES:
        dst = os.path.join(wk, 'work', f)
        if os.path.islink(dst):
            assert os.readlink(dst) == os.path.join(spec, f), dst
        else:
            os.symlink(os.path.join(spec, f), dst)
    return wk


# ---------------------------------------------------------------- Q の adapter (PROP-096 の自前 FPNet)
class QCtx:
    """1 query の Q の logits を、生の spectrum の行 (Q の前処理 = pubfp.prep_peaks) から作って持つ。
    single = spectrum ごと (先頭 16 本、engine と同じ)、merged = 極性ごと (engine の items_m と同じ (1, −1) の順)。"""

    def __init__(self, device):
        import importlib.util          # Ahmed の casmi が sys.path の先頭にあり名前が衝突するので、自前の pubfp はファイルから読む
        spec = importlib.util.spec_from_file_location('p100_pubfp', os.path.join(WT, 'src/casmi/channels/pubfp.py'))
        pubfp = importlib.util.module_from_spec(spec); spec.loader.exec_module(pubfp)
        self.pf = pubfp
        self.nets = {s: pubfp.load_pair(os.path.join(QDIR, a), os.path.join(QDIR, b), device=device, nbits=NB_Q) for s, (a, b) in QNETS.items()}
        self.device = device
        self.S, self.M, self.modes, self.n = None, None, None, 0
        self.stats = dict(queries=0, empty_single=0, empty_merged=0, no_input=0)

    def set_query(self, rows):
        """rows: 先頭 16 行の DataFrame (列 ms2_mzs・ms2_normalized_intensities・precursor_mz・adduct・instrument_type・collision_energy_ev・ionization_mode)"""
        import numpy as np
        pf = self.pf
        rows = list(rows.itertuples(index=False))
        n = len(rows); self.n = n
        mode = [1.0 if r.ionization_mode == 'positive' else -1.0 for r in rows]
        sp, owner, meta = [], [], []
        for j, r in enumerate(rows):
            a, b = pf.prep_peaks(r.ms2_mzs, r.ms2_normalized_intensities, float(r.precursor_mz))
            if len(a):
                sp.append((a, b)); owner.append(j)
                meta.append((float(r.precursor_mz), pf.ADDUCT_IX.get(r.adduct, pf.ADDUCT_IX['<unk>']), pf.instr_family(r.instrument_type),
                             pf.ce_value(r.collision_energy_ev), mode[j]))
        mp, mmeta, mmode = [], [], []
        for md in (1, -1):
            g = [r for r, m in zip(rows, mode) if m == md]
            if not g:
                continue
            mzm, itm = pf.merge_peaks([r.ms2_mzs for r in g], [r.ms2_normalized_intensities for r in g])
            prec = float(np.median([r.precursor_mz for r in g]))
            a, b = pf.prep_peaks(mzm, itm, prec)
            mmode.append(md)
            mp.append((a, b) if len(a) else None)
            mmeta.append((prec, pf.ADDUCT_IX.get(g[0].adduct, pf.ADDUCT_IX['<unk>']), pf.instr_family(g[0].instrument_type), 25.0, float(md)))
        self.S, self.M = {}, {}
        for s, (single, merged) in self.nets.items():
            S = np.full((n, NB_Q), np.nan, np.float32)
            if sp:
                S[np.asarray(owner)] = pf._forward(single, sp, *[[x[i] for x in meta] for i in range(5)], self.device)
            ok = [i for i, p in enumerate(mp) if p is not None]
            M = np.full((len(mp), NB_Q), np.nan, np.float32)
            if ok:
                M[np.asarray(ok)] = pf._forward(merged, [mp[i] for i in ok], *[[mmeta[i][k] for i in ok] for k in range(5)], self.device)
            good = ~np.isnan(S[:, 0])
            for i in range(len(mp)):                    # 極性の merged が空 → その極性の single の平均 → 全 single の平均 → 0
                if np.isnan(M[i, 0]):
                    sel = good & (np.asarray(mode) == mmode[i])
                    M[i] = S[sel].mean(0) if sel.any() else (S[good].mean(0) if good.any() else 0.0)
            if not good.all():                          # 空の single → 同じ極性の merged → 全 single の平均 → 0
                for j in np.flatnonzero(~good):
                    k = mmode.index(mode[j]) if mode[j] in mmode else None
                    S[j] = M[k] if k is not None else (S[good].mean(0) if good.any() else 0.0)
            S[np.isnan(S)] = 0.0; M[np.isnan(M)] = 0.0
            self.S[s], self.M[s] = S, M
        self.modes = mmode
        self.stats['queries'] += 1
        self.stats['empty_single'] += int(n - len(sp))
        self.stats['empty_merged'] += int(sum(p is None for p in mp))
        self.stats['no_input'] += int(len(sp) == 0)

    def pick(self, seeds, items, call):
        import numpy as np
        if call == 0:
            assert len(items) == self.n, ('single の本数', len(items), self.n)
            return np.stack([self.S[s] for s in seeds])
        assert call == 1, call
        md = [int(it['mode']) for it in items]
        assert md == self.modes, ('merged の極性', md, self.modes)
        return np.stack([self.M[s] for s in seeds])


class QBank:
    """engine の bank の代わり (Engine.run が logits_el を single → merged の順に 2 回呼ぶ)。seed の平均、要素数の頭は 0 (el 特徴は後で 0 に)。"""

    def __init__(self, ctx, seeds=(7, 17)):
        self.ctx, self.seeds, self.call = ctx, seeds, 0
        self.nbits = NB_Q

    def logits_el(self, items, bs=64):
        import numpy as np
        z = self.ctx.pick(self.seeds, items, self.call).mean(0)
        self.call += 1
        return z.astype(np.float32), np.zeros((len(items), 10), np.float32)


class QView:
    """V1FE の bank (model_views が logits_el_each を single → merged の順に呼ぶ)。1 seed = 1 model。"""

    def __init__(self, ctx, seed):
        self.ctx, self.seed, self.call = ctx, seed, 0

    def logits_el_each(self, items, bs=64):
        import numpy as np
        z = self.ctx.pick((self.seed,), items, self.call)
        self.call += 1
        return z.astype(np.float32), np.zeros((1, len(items), 10), np.float32)


# ---------------------------------------------------------------- 本体
def spectra_of(sub, chem, np):
    """cell 17 と同じ spectrum の dict (行の順)"""
    out = []
    for r in sub.itertuples():
        ce = r.collision_energy_ev
        ce_arr = np.atleast_1d(np.asarray(ce, dtype=float)) if ce is not None else np.zeros(0)
        out.append(dict(mz=np.asarray(r.ms2_mzs, np.float64), it=np.asarray(r.ms2_normalized_intensities, np.float64),
                        mode=1 if r.ionization_mode == 'positive' else -1, adduct=r.adduct,
                        prec=float(r.precursor_mz), ce=float(ce_arr.mean()) if len(ce_arr) else np.nan,
                        ce_n=int(len(ce_arr)) if len(ce_arr) else 1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', required=True, choices=['rows', 'eval', 'jnpspec'])
    ap.add_argument('--fp', choices=['ahmed', 'own'])
    ap.add_argument('--panel', default='', help='eval: e180_400 / mb116 / jnp_c1')
    ap.add_argument('--chunk', default='0/1')
    ap.add_argument('--limit', type=int, default=0, help='先頭の n query だけ (試し)')
    ap.add_argument('--tag', default='')
    # PROP-122 (司令の判断 (2)): h_c1′ の e1 の c1 行の作り直し。既定 (空) では経路は不変
    ap.add_argument('--mids', default='', help='rows: この file の molecule_id だけ (1 行 1 id)')
    ap.add_argument('--classes', default='c1,c2,c3', help='rows: 作る class (カンマ区切り)')
    ap.add_argument('--c1-extra', default='', help='rows: c1 の exclude に足す library の行 (parquet: molecule_id・row・lib、K1 の R95)')
    ap.add_argument('--jc1', default='', help='rows: J-c1np の模擬 (p122_jc1_prep の dir: queries・jmask・readd)。c1 = J の構造を全部隠し cap10 の行だけ戻す・'
                    'train だけの J の pool の行を外す (正解は残す)')
    a = ap.parse_args()
    if a.mode == 'jnpspec':
        build_jnp_spec(); print('[p100] jnp_c1 spec cache ok', flush=True); return
    import numpy as np, pandas as pd, rdkit
    assert rdkit.__version__ == '2025.03.6', rdkit.__version__
    k, n = map(int, a.chunk.split('/'))
    panel = a.panel if a.mode == 'eval' else 'rows'
    od = os.path.join(OUT, a.mode + (('_' + a.tag) if a.tag else ''), a.fp, panel)
    os.makedirs(od, exist_ok=True)
    outp = os.path.join(od, f'c{k}of{n}.pkl')
    assert not os.path.exists(outp), f'{outp} が既にある'
    comp = COMPS[a.panel] if a.mode == 'eval' else COMPS['mb116']
    spec = SPEC_JNP if a.panel == 'jnp_c1' else SPEC_FULL
    assert all(os.path.exists(os.path.join(spec, f)) for f in SPEC_FILES), spec
    wk = setup(os.path.join(od, f'kroot_c{k}of{n}'), comp, spec)
    c3, c6, c14, c15 = cells()
    c3 = sub(c3, C3_PIP, C3_PIP_NEW); c14 = sub(c14, C14_BUILD, C14_BUILD_NEW)
    kp = os.path.dirname(wk) + '/'
    c3, c6, c14, c15 = [c.replace('/kaggle/', kp) for c in (c3, c6, c14, c15)]
    os.environ['KAGGLE_IS_COMPETITION_RERUN'] = '1'
    os.chdir(wk)
    ns = {'__name__': '__main__', 'P100_SPEC': SPEC_FILES}
    t0 = time.time()
    for nm, s in (('c3', c3), ('c6', c6), ('c14', c14), ('c15', c15)):
        exec(compile(s, f'p100:{nm}', 'exec'), ns)
    assert ns['IS_RERUN'] is True and str(ns['dev']) == 'cuda', (ns['IS_RERUN'], ns['dev'])
    E, V, L, P, chem = ns['E'], ns['V'], ns['L'], ns['P'], ns['chem']
    from casmi.engine import FEATURES as F1
    import v1engine
    RK_FEATS = list(ns['RK_FEATS'])
    assert len(RK_FEATS) == 160 and [m['file'] for m in ns['MAN']['fe_models']] == ['fe_A.pt', 'fe_B.pt', 'fe_D.pt']
    mv = V.mods['model_views']
    cols = RK_FEATS + AB6 + (NOD4 if a.fp == 'own' else [])
    colpos = {c: i for i, c in enumerate(cols)}
    el_idx = [list(F1).index(e) for e in EL]
    qctx = None
    if a.fp == 'own':
        qctx = QCtx('cuda')
        E.bank = QBank(qctx)
        V.banks = [QView(qctx, 7), QView(qctx, 17), V.banks[2]]
    # ---- query の一覧
    jobs = []
    if a.mode == 'rows':
        # PROP-103 段 2 (I11): P103_QUERIES = pid・drop_pids を pool_v1 に付け直した queries (p103_s2_i11.py)。既定は PROP-100 のもの
        Q = pd.read_parquet(os.environ.get('P103_QUERIES') or os.path.join(MAIN, 'processed/p100', 'queries.parquet'))
        Q = Q[Q['drop'] == ''].reset_index(drop=True)
        assert bool(a.jc1) == bool(Q.panel.isin(['j_np', 'j_alt']).any()), '--jc1 と問いの表 (panel j_np・j_alt) の食い違い'
        tes = {p: pd.read_parquet(os.path.join(d, 'test.parquet')) for p, d in QPANELS.items()}
        for p in tes:
            tes[p]['molecule_id'] = tes[p].molecule_id.astype(str)
        groups = {p: dict(list(t.groupby('molecule_id', sort=False))) for p, t in tes.items()}
        for r in (Q.itertuples() if not a.jc1 else ()):
            jobs.append((r.molecule_id, groups[r.panel][r.molecule_id], dict(sid=int(r.sid), pid=int(r.pid), libs=list(r.libs),
                                                                              hide_sids=[int(x) for x in r.hide_sids], drop_pids=[int(x) for x in r.drop_pids])))
    else:
        te = pd.read_parquet(os.path.join(comp, 'test.parquet'))
        te['molecule_id'] = te.molecule_id.astype(str)
        jobs = [(m, s, None) for m, s in te.groupby('molecule_id', sort=False)]
    C1X, JC1 = {}, None
    if a.mode == 'rows' and a.jc1:                    # PROP-122 段 1c: J-c1np の 250 問い (c1 だけ)
        _z = np.load(os.path.join(a.jc1, 'jmask.npz'))
        _rd = pd.read_parquet(os.path.join(a.jc1, 'readd.parquet'))
        _pm = pd.read_parquet(os.path.join(ASSETS['casmi26-p071-assets'], 'casmi26-v2-pool/pool_meta.parquet'), columns=['key', 'src'])
        JC1 = dict(jrows=_z['jrows'], jlib=_z['jlib'], drop=_z['drop_pids'],
                   readd={m: (g.row.values.astype(np.int64), g.lib.values.astype(np.int64)) for m, g in _rd.groupby(_rd.molecule_id.astype(str))},
                   tk=dict(zip(Q.molecule_id.astype(str), Q.truth_keys)), pkey=_pm.key.values, psrc=_pm.src.values)
        assert (L.lib[JC1['jrows']] == JC1['jlib']).all(), 'J の行と Library の食い違い'
        jobs = [(m, groups[pp][m], dict(jc1=True)) for m, pp in zip(Q.molecule_id.astype(str), Q.panel)]   # PROP-123: j_alt (J-c1x) も
    if a.mode == 'rows' and a.mids:
        want = set(open(a.mids).read().split())
        jobs = [j for j in jobs if j[0] in want]
        assert len(jobs) == len(want), ('--mids の問いが queries に無い', len(want) - len(jobs))
    if a.mode == 'rows' and a.c1_extra:
        _x = pd.read_parquet(a.c1_extra)
        if 'nc' not in _x.columns:                    # PROP-123 (R95x): nc = 正解でない候補の写しの行 (問いの library にあってよい)
            _x['nc'] = False
        C1X = {m: (g.row.values.astype(np.int64), g.lib.values.astype(np.int64), g.nc.values.astype(bool)) for m, g in _x.groupby(_x.molecule_id.astype(str))}
    CLS = a.classes.split(',')
    jobs = jobs[k::n]
    if a.limit:
        jobs = jobs[:a.limit]
    # 正解の構造の library の行 (c1・c2 の隠し)
    sid_rows = None
    if a.mode == 'rows':
        o = np.argsort(L.sid, kind='stable'); ss = L.sid[o]
        sid_rows = lambda s: o[np.searchsorted(ss, s, 'left'):np.searchsorted(ss, s, 'right')]
    # [設計レビュー B2] c3 は正解と同じ metric key の pool の行を全部外す: engine の窓 (生成の除外の集合と候補の両方が P.window を通る) から抜く
    _win0 = P.window
    DROP = {'pids': None}
    def _win(target, ppm):
        w = _win0(target, ppm)
        return w if DROP['pids'] is None else w[~np.isin(w, DROP['pids'])]
    P.window = _win
    assert E.pool is P
    REC, cnt = {}, dict(groups=0, empty=0, errors=0, c1_left_spectra0=0, analog_leak=0)
    t1 = time.time()
    for qi, (mid, g, tr) in enumerate(jobs):
        g = g.reset_index(drop=True)
        nm = chem.neutral_mass(g.precursor_mz.values.astype(np.float64), g.adduct.values)
        nms = nm[np.isfinite(nm)]
        if not len(nms):
            cnt['empty'] += 1; continue
        target = float(np.median(nms))
        spectra = spectra_of(g, chem, np)
        sims = [('q', {})]
        if a.mode == 'rows' and JC1 is not None:      # PROP-122: J-c1 の模擬 (p117_feat の j_c1 と同じ library・pool)
            m1 = np.zeros(len(L.sid), bool); m1[JC1['jrows']] = True
            xr, xl = JC1['readd'].get(mid, (np.zeros(0, np.int64), np.zeros(0, np.int64)))
            assert (L.lib[xr] == xl).all(), (mid, 'cap10 の行と Library の食い違い')
            m1[xr] = False
            assert m1[g.spectrum_id.values.astype(np.int64)].all(), (mid, '問いの spectrum が隠れていない')
            tk = set(JC1['tk'][mid])
            dp = JC1['drop'][~np.isin(JC1['pkey'][JC1['drop']], list(tk))]
            tr = dict(drop_pids=dp.tolist(), hide_sids=[])
            cnt['jc1_readd_rows'] = cnt.get('jc1_readd_rows', 0) + int(len(xr))
            sims = [('c1', dict(exclude=m1))]
        elif a.mode == 'rows':
            assert tr['sid'] in tr['hide_sids'] and tr['pid'] in tr['drop_pids'], mid
            rr = np.concatenate([sid_rows(x) for x in tr['hide_sids']])
            assert len(rr) and set(g.spectrum_id.astype(np.int64)) <= set(rr.tolist()), (mid, 'query の行が正解の構造の行に無い')
            m1 = np.zeros(len(L.sid), bool); m1[rr[np.isin(L.lib[rr], tr['libs'])]] = True
            m2 = np.zeros(len(L.sid), bool); m2[rr] = True
            if int(m2.sum() - m1.sum()) == 0:
                cnt['c1_left_spectra0'] += 1          # [R8] 他の library に正解の spectrum が無い = この query の c1 は c2 と同じ
            if mid in C1X:                            # PROP-122: K1 の写し (R95) の行も c1 で隠す (行の番号は同じ spec cache の Library)
                xr, xl, xn = C1X[mid]
                assert (L.lib[xr] == xl).all() and not np.isin(L.lib[xr[~xn]], tr['libs']).any(), (mid, 'K1 の行と Library の食い違い')
                m1[xr] = True
                cnt['c1_extra_rows'] = cnt.get('c1_extra_rows', 0) + int(len(xr))
            sims = [s_ for s_ in [('c1', dict(exclude=m1)), ('c2', dict(exclude=m2)), ('c3', dict(exclude=m2))] if s_[0] in CLS]
        for cl, sim in sims:
            ts = time.time()
            try:
                if qctx is not None:
                    qctx.set_query(g.iloc[:16])
                    E.bank.call = 0; V.banks[0].call = 0; V.banks[1].call = 0
                v1engine.hooks_v1.reset(E)
                DROP['pids'] = np.asarray(tr['drop_pids'], np.int64) if (cl == 'c3' or JC1 is not None) else None
                try:
                    C, X, info = E.run(spectra, target, **sim)
                finally:
                    DROP['pids'] = None
                if cl in ('c2', 'c3') and set(int(x[0]) for x in (E._last_an or [])) & set(tr['hide_sids']):
                    cnt['analog_leak'] += 1           # [B2] 隠した構造が類縁に出たら行の漏れ (0 を assert)
                if len(C.pid) == 0:
                    cnt['empty'] += 1; continue
                if a.fp == 'own':
                    assert E.bank.call == 2 and V.banks[0].call == 0, (E.bank.call, V.banks[0].call)
                    X[:, el_idx] = 0.0
                rec, prep = V.context(spectra, target, C, X)
                if a.fp == 'own':
                    assert V.banks[0].call == 2 and V.banks[1].call == 2, 'Q の view の呼び順'
                vw = V.view(rec, prep, target, C, X, list(F1))
                Fm, names = V.features(vw)
                XF = np.concatenate([X, Fm], 1); pos = {c: i for i, c in enumerate(list(F1) + list(names))}
                M = np.zeros((len(C.pid), len(cols)), np.float32)
                for c in RK_FEATS + AB6:
                    M[:, colpos[c]] = XF[:, pos[c]]
                if a.fp == 'own':
                    rec2 = dict(rec, z_s=rec['z_s'][:2], el_s=rec['el_s'][:2], z_m=rec['z_m'][:2], el_m=rec['el_m'][:2])
                    d2 = mv.compute(V.view(rec2, prep, target, C, X, list(F1)))
                    for c in NOD4:
                        M[:, colpos[c]] = np.asarray(d2[c.split('__')[1]], np.float32)
                bs = None
                if a.fp == 'ahmed':
                    bs = np.asarray(ns['rank_score'](XF, list(F1) + list(names)), np.float64)
                REC[(mid, cl)] = dict(M=M, key=list(C.key), smiles=list(C.smiles), pid=np.asarray(C.pid, np.int64), formula=list(C.formula),
                                      lib_max=float(info.get('lib_max', 0.0)), secs=round(time.time() - ts, 2), base_score=bs)
                cnt['groups'] += 1
            except Exception as e:
                cnt['errors'] += 1
                print('ERROR', mid, cl, repr(e), flush=True)
                if cnt['errors'] > 20:
                    raise
        if (qi + 1) % 25 == 0:
            print(f'  {qi + 1}/{len(jobs)} {time.time() - t1:.0f}s groups {cnt["groups"]}', flush=True)
    assert cnt['groups'] > 0 and cnt['errors'] <= max(2, 0.01 * len(jobs)), cnt
    assert cnt['analog_leak'] == 0, cnt
    meta = dict(mode=a.mode, fp=a.fp, panel=panel, chunk=a.chunk, n_jobs=len(jobs), cnt=cnt, cols=cols, setup_s=round(t1 - t0, 1),
                run_s=round(time.time() - t1, 1), q_stats=(qctx.stats if qctx else None))
    pickle.dump(dict(rec=REC, meta=meta), open(outp + '.tmp', 'wb'))
    os.replace(outp + '.tmp', outp)
    print(f"[p100 rows] DONE {json.dumps({k_: v for k_, v in meta.items() if k_ != 'cols'})}", flush=True)


if __name__ == '__main__':
    main()
