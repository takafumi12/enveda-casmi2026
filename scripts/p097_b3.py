"""PROP-097 設計レビュー B3 の判別の検査 (記述、採否は変えない): N1-ice の分子で、同じ式の群の中の正解の順位を
ICE だけ / ICE + proxy GL で比べ、1 分子あたりの得 g を出す (+0.008 に要る test の N1-ice の率 = 0.008 / g の材料)。

対象 (np-examples = J-np の 250 構造、train の全行。GLACIER・ICEBERG は MassSpecGym 学習で np-examples を含まない):
  real_ice : 実の N1-ice (実の [M+H]+ が無く、[M+Na]+ と [M+NH4]+ / [M-H2O+H]+ を持つ)            (3)
  sim_ice  : 模擬の N1-ice ([M+H]+・[M+Na]+・[M+NH4]+ / [M-H2O+H]+ を全部持つ分子から [M+H]+ を抜く) (14)
  n1_0     : 実の N1-0 ([M+Na]+ が無い N1、記述だけ: proxy GL だけの判別力 = complement の部分の材料)      (16)
候補 = 正解 + 同じ分子式の PubChem (自前索引 pubchem_idx、正解の中性質量 ±10 ppm) のうち ECFP4 で正解に近い順の 30 本
  (FPNet の枠に似た「似た異性体」= 難しい側。metric key で重複除去、正解の key は除く)。群の中の基点の点 (FP の z) は
  使わない (forward の点だけの判別)。並べ方は gl_fuse.rerank_multi と同じ算術 (群の中の z の和、点の無い候補は z 0、
  点の付いた候補が 2 未満の点は寄与しない)。同点は期待順位 (正解を先に置かない)。
proxy は公開 ahmed v22-n1 に埋め込みの N1A core (sha256 f7a3b8cd…) の n1_proxy をそのまま使い、GL は本番の gl_runner
  (平均 CE、公開の N1A_D の merged CE ではない — 作者の bench で merged vs 平均 +0.0026、近似)。

  --stage prep  (.venv、rdkit 2026.3.3)  対象・候補・spectrum を data/processed/p097/b3/inputs.json に
  --stage fwd   (.venv_fwd、GPU)          ICE ([M+Na]+ だけ)・GL (proxy)・GL (実の [M+H]+、sim_ice の参照) を出す
  --stage frag  (.venv)                   [R1] n1_0 に本線の fraggap (MetFrag-lite) の点 (complement の部分の比較相手)
  --stage sim   (.venv)                   [B4] ΔRR の復元抽出で public 400 分子が +0.008 に届く確率 (score の後)
  --stage score (.venv)                   順位・RR・要約を experiments/evidence/p097-b3/summary.json に (分子ごとの表は data/ に)
usage:
  CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p097_b3.py --stage prep
  CUDA_VISIBLE_DEVICES=$(scripts/gpu_pick.sh) CASMI_MEM_GB=0 scripts/run_limited.sh --cores 4 .venv_fwd/bin/python scripts/p097_b3.py --stage fwd
  scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p097_b3.py --stage score
"""
import argparse, hashlib, json, math, os, sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
OUT = os.path.join(MAIN, 'processed/p097/b3')
EV = os.path.join(ROOT, 'experiments/evidence/p097-b3')
H, NA, NH4, WL = '[M+H]+', '[M+Na]+', '[M+NH4]+', '[M-H2O+H]+'
N_DECOY, N_PRE = 30, 80
AHMED_NB = os.path.join(MAIN, 'external/pub_weekly/ahmedberatozer__casmi26-v22-n1-challenger/v1.ipynb')
N1_CORE_SHA256 = 'f7a3b8cd8802a7ba3b69a297603241784a63c069044cf7bd6efda7d68cc8fdfa'
GL_RUNNER_SHA256 = '5c4f74313ac54263d05d987c39d012d81ec57c5f35e1095ecd49a5bcb6440fca'
ASSET = os.path.join(MAIN, 'processed/kaggle_assets/casmi26-p026-b420-assets')
SITE = os.path.join(MAIN, 'processed/p042/local/e180_400_ref/kroot/kaggle/working/ice_site')
COLS = ['ms2_mzs', 'ms2_normalized_intensities', 'precursor_mz', 'adduct', 'ionization_mode', 'instrument_type',
        'collision_energy_ev', 'collision_energy_orig', 'collision_energy_orig_units']


def read_train_rows(rows):
    import pyarrow.parquet as pq
    f = pq.ParquetFile(os.path.join(MAIN, 'raw/train.parquet'))
    want = np.sort(np.unique(rows)); out = []; start = 0
    for i in range(f.metadata.num_row_groups):
        n = f.metadata.row_group(i).num_rows
        sel = want[(want >= start) & (want < start + n)]
        if len(sel):
            t = f.read_row_group(i, columns=COLS).take(sel - start).to_pandas()
            t['row'] = sel; out.append(t)
        start += n
    df = pd.concat(out, ignore_index=True)
    assert len(df) == len(want), (len(df), len(want))
    return df


def _tolist(v):
    if v is None:
        return None
    if isinstance(v, float) and math.isnan(v):
        return None
    if hasattr(v, 'tolist'):
        return v.tolist()
    return v


def stage_prep():
    sys.path.insert(0, os.path.join(ROOT, 'src'))
    from casmi.metric import metric_key, rdkit_version_ok
    from casmi.pubchem import PubChemIndex, heavy_formula, hform_hash, process_smiles
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import AllChem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    RDLogger.DisableLog('rdApp.*')
    assert rdkit_version_ok()
    sp = os.path.join(MAIN, 'processed/splits/split_v2')
    meta = pd.read_parquet(os.path.join(MAIN, 'processed/train_meta.parquet'), columns=['row', 'ingest_lib', 'adduct'])
    rows = pd.read_parquet(os.path.join(sp, 'rows.parquet'), columns=['row', 'group_id'])
    pan = pd.read_parquet(os.path.join(sp, 'panels.parquet'))
    pan = pan[pan.panel == 'J-np'].set_index('group_id')
    npx = meta[meta.ingest_lib == 'enveda-np-examples'].merge(rows, on='row').sort_values('row')
    ad = npx.groupby('group_id').adduct.agg(lambda x: set(map(str, x)))
    assert len(ad) == 250 and set(ad.index) == set(pan.index)
    px = ad.map(lambda s: NH4 in s or WL in s)
    sets = {'real_ice': ad[px & ad.map(lambda s: H not in s and NA in s)].index,
            'sim_ice': ad[px & ad.map(lambda s: H in s and NA in s)].index,
            'n1_0': ad[px & ad.map(lambda s: H not in s and NA not in s)].index}
    print({k: len(v) for k, v in sets.items()}, flush=True)
    assert len(sets['real_ice']) == 3 and len(sets['sim_ice']) == 14, {k: len(v) for k, v in sets.items()}
    want = npx[npx.group_id.isin(set().union(*[set(v) for v in sets.values()]))]
    S = read_train_rows(want.row.values).merge(want[['row', 'group_id']], on='row')
    idx = PubChemIndex()
    fpg = lambda m: AllChem.GetMorganFingerprintAsBitVect(m, 2, 2048)
    items = []
    for name, gids in sets.items():
        for g in gids:
            tsmi = pan.at[g, 'truth_smiles']
            why, tstd, tmass, _, thf = process_smiles(tsmi)
            assert why == 'ok', (g, why)
            tmol = Chem.MolFromSmiles(tstd); tform = CalcMolFormula(tmol); tkey = metric_key(tstd)
            assert tkey
            win = idx.window([tmass], 10.0)
            win = win[np.asarray(idx.hform[win]) == thf]
            cand = []
            tfp = fpg(tmol)
            for s in idx.smiles(win):
                m = Chem.MolFromSmiles(s)
                if m is None or CalcMolFormula(m) != tform:
                    continue
                cand.append((DataStructs.TanimotoSimilarity(tfp, fpg(m)), s))
            cand.sort(key=lambda x: (-x[0], x[1]))
            seen, dec = {tkey}, []
            for sim, s in cand[:N_PRE]:
                k = metric_key(s)
                if k is None or k in seen:
                    continue
                seen.add(k); dec.append(s)
                if len(dec) >= N_DECOY:
                    break
            sub = S[S.group_id == g].sort_values('row')
            spec = [{c: _tolist(r[c]) for c in COLS} for _, r in sub.iterrows()]   # [M+H]+ は fwd で抜く (sim_ice)
            items.append(dict(mid=f'np{int(g)}', set=name, truth=tstd, formula=tform, n_window_sameform=len(cand),
                              cands=[tstd] + dec, spectra=spec))
            print(name, g, tform, 'same-formula', len(cand), 'decoys', len(dec), flush=True)
    os.makedirs(OUT, exist_ok=True)
    json.dump(items, open(os.path.join(OUT, 'inputs.json'), 'w'))
    print('inputs', len(items), flush=True)


def load_n1_core():
    nb = json.load(open(AHMED_NB))
    src = '\n'.join(''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code')
    ns = {}
    i = src.index("N1_CORE_SRC = ''.join([")
    j = src.index('\n])', i)               # 文字列の中の '])' でなく、行頭の閉じ
    exec(src[i:j + 3], ns)
    core = ns['N1_CORE_SRC']
    assert hashlib.sha256(core.encode()).hexdigest() == N1_CORE_SHA256, 'N1 core の sha256 が違う'
    mod = {}
    exec(compile(core, 'glb_core.py', 'exec'), mod)
    return mod


def stage_fwd():
    sys.path.append(os.path.join(ASSET, 'casmi26-iceberg'))
    sys.path.append(os.path.join(ASSET, 'casmi26-glacier'))
    import fuse as ice_fuse
    import gl_fuse
    gl_pkg = os.path.join(ASSET, 'casmi26-glacier')
    assert hashlib.sha256(open(os.path.join(gl_pkg, 'gl_runner.py'), 'rb').read()).hexdigest() == GL_RUNNER_SHA256
    core = load_n1_core()
    items = json.load(open(os.path.join(OUT, 'inputs.json')))
    rows = []
    for it in items:
        for sp in it['spectra']:
            if it['set'] == 'sim_ice' and sp['adduct'] == H:
                sp = dict(sp, adduct='__MH_REMOVED__')   # 模擬: [M+H]+ を抜く (参照の GL にだけ別に使う)
            rows.append(dict(sp, molecule_id=it['mid']))
    df = pd.DataFrame(rows)
    cands = {it['mid']: it['cands'] for it in items}
    allsp = {x['mid']: x['spectra'] for x in ice_fuse.build_ice_input(df, cands, covered_only=False)}
    ice_items, gl_items, mh_items, stat = [], [], [], dict(proxy=0, proxy_none=0)
    for it in items:
        m = it['mid']; sps = allsp[m]
        na = [s for s in sps if s['mode'] == 'positive' and s['adduct'] == NA]
        if na:
            ice_items.append(dict(mid=m, spectra=na, cands=cands[m]))
        prox = []
        for s in sps:
            p = core['n1_proxy'](s)
            if s.get('adduct') in (NH4, WL):
                stat['proxy' if p else 'proxy_none'] += 1
            if p:
                prox.append(p)
        if prox:
            gl_items.append(dict(mid=m, spectra=prox, cands=cands[m]))
    # 参照: 模擬の分子の実の [M+H]+ で GL (本線の H1 と同じ入力)
    rows_mh = [dict(sp, molecule_id=it['mid']) for it in items if it['set'] == 'sim_ice' for sp in it['spectra'] if sp['adduct'] == H]
    if rows_mh:
        mh = ice_fuse.build_ice_input(pd.DataFrame(rows_mh), {it['mid']: it['cands'] for it in items if it['set'] == 'sim_ice'})
        mh_items = [x for x in mh if x['spectra']]
    print('ICE items', len(ice_items), 'GL proxy items', len(gl_items), 'GL MH items', len(mh_items), stat, flush=True)
    assert len(ice_items) == 17 and len(gl_items) >= 30, (len(ice_items), len(gl_items))
    wheels = os.path.join(ASSET, 'casmi26-iceberg', 'wheels')
    ice = ice_fuse.run_ice(os.path.join(ASSET, 'casmi26-iceberg'), ice_items, workdir=os.path.join(OUT, 'ice_work'), device='cuda',
                           budget_s=3000, site=SITE)
    glp = gl_fuse.run_gl(gl_pkg, gl_items, workdir=os.path.join(OUT, 'gl_proxy'), device='cuda', budget_s=3000, site=SITE, wheels=wheels)
    glm = gl_fuse.run_gl(gl_pkg, mh_items, workdir=os.path.join(OUT, 'gl_mh'), device='cuda', budget_s=3000, site=SITE, wheels=wheels)
    for name, d, n in (('ice', ice, len(ice_items)), ('gl_proxy', glp, len(gl_items)), ('gl_mh', glm, len(mh_items))):
        ok = sum(1 for v in d.values() if any(x is not None for x in v.values()))
        print(name, 'scored molecules', ok, '/', n, flush=True)
        assert ok >= n - 1, (name, ok, n)
    json.dump(dict(ice=ice, gl_proxy=glp, gl_mh=glm, proxy_stat=stat), open(os.path.join(OUT, 'fwd.json'), 'w'))


def stage_frag():
    """[R1] N1-0 の分子で本線の fraggap (PROP-060、MetFrag-lite、公開 v7c の frag_rescore.py) の点を同じ候補に付ける
    (cell 28 と同じ: 分子の先頭 16 本の spectrum、負イオンも含む)。complement の部分の比較相手"""
    import importlib.util
    src = os.path.join(MAIN, 'processed/p086/replay_p084/e180_400/frag_rescore.py')
    spec = importlib.util.spec_from_file_location('frag_rescore', src)
    fr = importlib.util.module_from_spec(spec); spec.loader.exec_module(fr)
    fr.warmup()
    items = json.load(open(os.path.join(OUT, 'inputs.json')))
    out, cache = {}, {}
    for it in items:
        if it['set'] != 'n1_0':
            continue
        sp = [dict(mz=np.asarray(x['ms2_mzs'], np.float64), it=np.asarray(x['ms2_normalized_intensities'], np.float64),
                   adduct=x['adduct'], prec=float(x['precursor_mz']), mode=1 if x['ionization_mode'] == 'positive' else -1)
              for x in it['spectra']][:16]
        sc = fr.score_molecule(sp, it['cands'], cache=cache)
        out[it['mid']] = {c: float(v) for c, v in zip(it['cands'], sc) if v is not None}
    assert len(out) == 16 and all(len(v) >= 2 for v in out.values()), {k: len(v) for k, v in out.items()}
    json.dump(out, open(os.path.join(OUT, 'frag.json'), 'w'))
    print('frag molecules', len(out), flush=True)


def stage_sim():
    """[設計レビュー 2 巡目 B4] B3 の N1-ice 17 分子の ΔRR (ICE + proxy GL − ICE) を復元抽出し、public ~400 分子で
    合計が 3.2 RR (= +0.008) 以上になる確率を、test の N1-ice の率 f と届く割合 (正解が同式群とともに list に入る) ごとに出す。
    1 回の模擬: N1-ice の数 ~ Binomial(400, f)、そのうち届く数 ~ Binomial(n, reach)、届いた分子の ΔRR を 17 個から復元抽出して和"""
    R = pd.read_parquet(os.path.join(OUT, 'per_molecule.parquet'))
    d = (R.loc[R.set.isin(['real_ice', 'sim_ice']), 'rr_ice_gl_proxy'] - R.loc[R.set.isin(['real_ice', 'sim_ice']), 'rr_ice']).values
    assert len(d) == 17, len(d)
    rng = np.random.default_rng(97)
    n_sim, n_pub, need = 100_000, int(os.environ.get('P097_NPUB', '400')), 0.008 * int(os.environ.get('P097_NPUB', '400'))
    tab = {}
    for reach in (1.0, 0.3):
        for f in (0.008, 0.012, 0.02, 0.03, 0.05, 0.09):
            k = rng.binomial(rng.binomial(n_pub, f, n_sim), reach)
            tot = np.array([d[rng.integers(0, len(d), kk)].sum() if kk else 0.0 for kk in k])
            tab[f'reach_{reach}_f_{f}'] = float((tot >= need - 1e-12).mean())
    S = json.load(open(os.path.join(EV, 'summary.json')))
    key = 'b4_p_reach_0p008' if n_pub == 400 else f'b4_p_reach_0p008_npub{n_pub}'   # [考察レビュー 5a] n_pub 100 / 200
    S[key] = dict(table=tab, n_sim=n_sim, n_pub=n_pub, need_rr=need, d_mean=round(float(d.mean()), 4),
                                 model='N1-ice ~ Bin(400, f)、届く ~ Bin(n, reach)、ΔRR は B3 の 17 個から復元抽出の和 ≥ 3.2 RR')
    json.dump(S, open(os.path.join(EV, 'summary.json'), 'w'), indent=1, ensure_ascii=False)
    print(json.dumps(S[key], indent=1, ensure_ascii=False))


def _z(vals):
    """= gl_fuse._z"""
    ok = [v is not None and isinstance(v, (int, float)) and math.isfinite(v) for v in vals]
    xs = [float(v) for v, o in zip(vals, ok) if o]
    n = len(xs)
    if n < 2:
        return [0.0] * len(vals)
    mu = sum(xs) / n
    sd = math.sqrt(sum((x - mu) ** 2 for x in xs) / (n - 1))
    if not sd > 0:
        return [0.0] * len(vals)
    return [((float(v) - mu) / sd) if o else 0.0 for v, o in zip(vals, ok)]


def fused(cands, dicts):
    """rerank_multi の群の中の算術 (基点の点は一定 = z 0、lam 1)。寄与する点の無い群は None (並べ替えなし)"""
    tot = [0.0] * len(cands); act = 0
    for d in dicts:
        v = [(d or {}).get(c) for c in cands]
        v = [float(x) if x is not None and math.isfinite(float(x)) else None for x in v]
        if sum(x is not None for x in v) >= 2:
            tot = [a + b for a, b in zip(tot, _z(v))]; act += 1
    if act == 0:
        return None
    return [round(x / 1e-9) for x in tot] if act >= 2 else tot


def exp_rank(f, n):
    """正解 (index 0) の期待順位。並べ替えが無い群は無作為の期待 (n+1)/2 (正解を先に置かない)"""
    if f is None:
        return (n + 1) / 2, 1 / n * sum(1 / r for r in range(1, n + 1))
    t = f[0]
    above = sum(1 for x in f[1:] if x > t); ties = sum(1 for x in f[1:] if x == t)
    rr = sum(1 / (above + 1 + k) for k in range(ties + 1)) / (ties + 1)
    return above + 1 + ties / 2, rr


def stage_score():
    items = json.load(open(os.path.join(OUT, 'inputs.json')))
    F = json.load(open(os.path.join(OUT, 'fwd.json')))
    FR = json.load(open(os.path.join(OUT, 'frag.json')))
    rows = []
    for it in items:
        m, c = it['mid'], it['cands']; n = len(c)
        ice, glp, glm = F['ice'].get(m), F['gl_proxy'].get(m), F['gl_mh'].get(m)
        rec = dict(set=it['set'], n_cand=n, n_sameform=it['n_window_sameform'],
                   ice_cov=sum(v is not None for v in (ice or {}).values()), glp_cov=sum(v is not None for v in (glp or {}).values()))
        for arm, ds in (('random', []), ('ice', [ice]), ('gl_proxy', [glp]), ('ice_gl_proxy', [ice, glp]),
                        ('gl_mh', [glm]), ('ice_gl_mh', [ice, glm]), ('frag', [FR.get(m)])):
            f = fused(c, ds) if ds else None
            r, rr = exp_rank(f, n)
            rec[f'rank_{arm}'], rec[f'rr_{arm}'] = r, rr
            if arm in ('ice', 'ice_gl_proxy'):
                rec[f'top1_{arm}'] = None if f is None else int(np.argmax(f))
        rec['top1_changed'] = rec.get('top1_ice') != rec.get('top1_ice_gl_proxy')
        rows.append(rec)
    R = pd.DataFrame(rows)
    os.makedirs(EV, exist_ok=True)
    R.to_parquet(os.path.join(OUT, 'per_molecule.parquet'))

    def boot(d, n=2000, seed=0):
        d = np.asarray(d, float)
        if len(d) < 2:
            return [float('nan'), float('nan')]
        rng = np.random.default_rng(seed)
        b = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
        return [round(float(np.quantile(b, .025)), 4), round(float(np.quantile(b, .975)), 4)]
    out = dict(design=dict(n_decoy=N_DECOY, decoys='同じ分子式の PubChem (正解の中性質量 ±10 ppm) で ECFP4 が正解に近い順、metric key で重複除去',
                           arith='gl_fuse.rerank_multi の群の中の z の和 (基点 z 0、lam 1)、同点は期待順位',
                           proxy='ahmed v22-n1 埋め込みの N1A core の n1_proxy (sha256 f7a3b8cd…)、GL は本番 gl_runner の平均 CE (merged CE でない)'),
               proxy_stat=F['proxy_stat'])
    for name, g in list(R.groupby('set')) + [('ice_all', R[R.set.isin(['real_ice', 'sim_ice'])])]:
        o = dict(n=len(g), n_cand_median=float(g.n_cand.median()), ice_cov_median=float(g.ice_cov.median()), glp_cov_median=float(g.glp_cov.median()))
        for arm in ('random', 'ice', 'gl_proxy', 'ice_gl_proxy', 'gl_mh', 'ice_gl_mh', 'frag'):
            o[f'mrr_{arm}'] = round(float(g[f'rr_{arm}'].mean()), 4)
            o[f'top1_{arm}'] = int((g[f'rank_{arm}'] == 1).sum())
        if name != 'n1_0':
            d = (g.rr_ice_gl_proxy - g.rr_ice).values
            o['g_ice_gl_proxy_minus_ice'] = dict(mean=round(float(d.mean()), 4), ci95=boot(d), up=int((d > 1e-9).sum()), down=int((d < -1e-9).sum()))
            o['top1_changed_ice_to_joint'] = int(g.top1_changed.sum())
        else:
            d = (g.rr_gl_proxy - g.rr_random).values
            o['gl_proxy_minus_random'] = dict(mean=round(float(d.mean()), 4), ci95=boot(d))
            d = (g.rr_gl_proxy - g.rr_frag).values
            o['gl_proxy_minus_frag'] = dict(mean=round(float(d.mean()), 4), ci95=boot(d), up=int((d > 1e-9).sum()), down=int((d < -1e-9).sum()))
        out[name] = o
    # 群の大きさの感度 (記述): 正解 + ECFP4 で近い順の k 本 (本番の枠の同式の小群に近い大きさ)。n1_0 は proxy GL − fraggap
    sens = {}
    for k in (4, 9, 30):
        d_ice, d_n10 = [], []
        for it in items:
            m, c = it['mid'], it['cands'][:k + 1]; n = len(c)
            ice, glp = F['ice'].get(m), F['gl_proxy'].get(m)
            if it['set'] in ('real_ice', 'sim_ice'):
                d_ice.append(exp_rank(fused(c, [ice, glp]), n)[1] - exp_rank(fused(c, [ice]), n)[1])
            else:
                d_n10.append(exp_rank(fused(c, [glp]), n)[1] - exp_rank(fused(c, [FR.get(m)]), n)[1])
        sens[f'group_{k + 1}'] = dict(g_ice=round(float(np.mean(d_ice)), 4), g_ice_ci95=boot(d_ice),
                                      required_frac_reach1=round(0.008 / float(np.mean(d_ice)), 4) if np.mean(d_ice) > 0 else None,
                                      n1_0_gl_minus_frag=round(float(np.mean(d_n10)), 4), n1_0_ci95=boot(d_n10))
    out['group_size_sensitivity'] = sens
    g = out['ice_all']['g_ice_gl_proxy_minus_ice']['mean']
    out['required_test_n1_ice_frac'] = {f'reach_{r}': (round(0.008 / (g * r), 4) if g > 0 else None) for r in (1.0, 0.8, 0.5)}
    out['note'] = ('required = 0.008 / (g × reach)。reach = test の N1-ice のうち正解が同じ式の群とともに枠か最終の list に入る割合 (未測)。'
                   'g は forward の点だけの判別 (基点の FP の z なし・難しい異性体 30 本) → 本番の群の大きさ・基点で変わる (目安)')
    json.dump(out, open(os.path.join(EV, 'summary.json'), 'w'), indent=1, ensure_ascii=False)
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['prep', 'fwd', 'frag', 'score', 'sim'])
    a = ap.parse_args()
    dict(prep=stage_prep, fwd=stage_fwd, frag=stage_frag, score=stage_score, sim=stage_sim)[a.stage]()
