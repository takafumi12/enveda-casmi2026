"""PROP-121 p121-web-check (R4): Web の GPU 版 (casmi26-p121-src) の visible の出力を手元と照合し、Web の秒で T・予算を組み直す。
線は rules.json の amend_web_check (Web の出力を見る前に固定、2026-11-02)。
  W1 頭の sha / W2 lightgbm の版 / W3 A の表の CPU の決定性 (Web の入力を手元の同じ子プロセスに入れて Web の A と一致) /
  W4 T (k_cpu) / W5 予算 (T4 の比) / W6 submission の形 / W7 健全性
--control: W3 の計器の identity control (手元の smoke の visible の入力で回して手元の A と一致するか) だけを走らせる。
出力: data/processed/p121/webcheck/<web|control>/ (A.parquet 等、git 外) / experiments/evidence/p121-web-check/webcheck.json (数だけ)
usage: CASMI_MAX_WORKERS=4 scripts/run_limited.sh --cores 4 .venv_fwd/bin/python scripts/p121_webcheck.py [--control]
"""
import argparse, json, os, re, subprocess, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
WT = HERE.parent
sys.path.insert(0, str(WT / 'src'))
P = (WT / 'data').resolve() / 'processed'
SMV = P / 'p121/smoke/visible/kroot/kaggle'
WEB = P / 'p121/web'
WK = WEB / 'kroot'
EV = WT / 'experiments/evidence/p121-web-check'
RULES = json.load(open(WT / 'experiments/evidence/p121-rule/rules.json'))['amend_web_check']
T_NB, T_A, T_V5, HID_V5_H = 6432.2, 2105.3, 4401.0, 4.5
TP_LOCAL = json.load(open(P / 'p121/tp_local/meta.json'))
SIM_LOCAL_VIS = dict(ICE=17.7, GL=14.92, GL2=10.41)
SIM_LOCAL_E180 = dict(ICE=166.74, GL=95.74, GL2=24.6)
BUDGET = dict(ICE=5400.0, GL=4000.0, GL2=1200.0)
LGB_OK = '4.6.0'


def find1(root, name):
    hits = sorted(p for p in Path(root).rglob(name) if p.is_file())
    assert hits, (name, root)
    return hits


def run_child(cfg, od):
    od.mkdir(parents=True, exist_ok=True)
    cfg = dict(cfg, out_dir=str(od), workers=int(os.environ.get('CASMI_MAX_WORKERS', '4')))
    json.dump(cfg, open(od / 'cfg.json', 'w'), indent=1)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', NUMBA_NUM_THREADS='1', OMP_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='')
    cmd = [sys.executable, '-c', f'import sys; sys.path.insert(0, {str(HERE)!r}); from a121 import nb; nb.cli({str(od / "cfg.json")!r})']
    t0 = time.time()
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    (od / 'child.log').write_text(r.stdout + '\n--- stderr\n' + r.stderr)
    assert r.returncode == 0, ('子プロセスが落ちた', r.returncode, r.stderr[-2000:])
    return pd.read_parquet(od / 'A.parquet'), json.load(open(od / 'meta.json')), round(time.time() - t0, 1)


def cmp_A(a, b):
    """W3 の線: 行の集合と順・int/bool/str の完全一致・float の |差| ≤ 1e-6"""
    out = dict(rows_a=len(a), rows_b=len(b), cols_same=list(a.columns) == list(b.columns))
    if not out['cols_same'] or len(a) != len(b):
        ka = set(zip(a.molecule_id, a.key)); kb = set(zip(b.molecule_id, b.key))
        out.update(only_a=len(ka - kb), only_b=len(kb - ka), pass_=False)
        return out
    out['order_same'] = bool((a.molecule_id.values == b.molecule_id.values).all() and (a.key.values == b.key.values).all())
    bad = {}
    # rules amend_web_check.W3_amend_control: lib_rank は lib が両方 < 1e-9 (数値の雑音の 0 付近) の行の差を許す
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
            xv, yv = x.values.astype(np.float64), y.values.astype(np.float64)
            both_nan = np.isnan(xv) & np.isnan(yv)
            d = np.where(both_nan, 0.0, np.abs(xv - yv))
            d = np.where(np.isnan(d), np.inf, d)
            if d.max() > 1e-6:
                bad[c] = dict(n=int((d > 1e-6).sum()), max=float(d.max()))
        else:
            ne = ~((x.values == y.values) | (pd.isna(x).values & pd.isna(y).values))
            if ne.any():
                bad[c] = dict(n=int(ne.sum()))
    out['bad_cols'] = bad
    out['pass_'] = bool(out['order_same'] and not bad)
    return out


def control():
    cfg = json.load(open(SMV / 'working/p121/cfg.json'))
    cfg['eng'] = str(SMV / 'working/eng_lists_v5.json')   # A のセルは書き直しの前の eng を読む
    A, meta, secs = run_child(cfg, P / 'p121/webcheck/control')
    ref = pd.read_parquet(SMV / 'working/p121/A.parquet')
    return dict(cmp=cmp_A(A, ref), secs=secs, n_built=meta['n_built'], lightgbm=meta['lightgbm'])


def log_text(f):
    try:
        L = json.load(open(f))
        return ''.join(x.get('data', '') for x in L)
    except Exception:
        return Path(f).read_text(errors='replace')


def check_sub(f):
    from casmi.metric import metric_key, rdkit_version_ok
    assert rdkit_version_ok()
    s = pd.read_csv(f, dtype=str)
    o = dict(cols=list(s.columns), rows=len(s))
    o['mid_unique'] = bool(s.molecule_id.is_unique)
    lens, stereo, dup, nokey, empty = [], 0, 0, 0, 0
    for smi in s.smiles.fillna(''):
        xs = [x for x in smi.split(';') if x]
        if not xs:
            empty += 1
        lens.append(len(xs))
        stereo += sum(bool(re.search(r'[@/\\]', x)) for x in xs)
        ks = [metric_key(x) for x in xs]
        nokey += sum(k is None for k in ks)
        kk = [k for k in ks if k is not None]
        dup += len(kk) - len(set(kk))
    o.update(n_min=min(lens), n_max=max(lens), n_lt25=sum(n < 25 for n in lens), empty=empty, stereo=stereo, key_dup=dup, no_key=nokey)
    o['pass_'] = bool(o['cols'] == ['molecule_id', 'smiles'] and o['rows'] == 400 and o['mid_unique'] and o['n_min'] >= 1
                      and o['n_max'] <= 25 and empty == 0 and stereo == 0 and dup == 0 and nokey == 0)
    return o


def web():
    res = dict(prop='PROP-121', rules='experiments/evidence/p121-rule/rules.json#amend_web_check')
    res['kernel_list'] = (WEB / 'kernel_list.csv').read_text().strip() if (WEB / 'kernel_list.csv').is_file() else None
    hw = json.load(open(find1(WK, 'p121_health.json')[0]))
    ch = json.load(open(find1(WK, 'casmi_health.json')[0]))
    manifest = json.load(open(SMV / 'input/casmi26-p121-a/MANIFEST.json'))
    heads_m = {str(k): (v['sha256'] if isinstance(v, dict) else v) for k, v in manifest['heads'].items()}
    hl = json.load(open(SMV / 'working/p121_health.json'))
    res['W1'] = dict(web=hw['head_sha'], manifest=heads_m, pass_=hw['head_sha'] == heads_m == hl['head_sha'])
    lgb = (hw.get('child') or {}).get('lightgbm')
    res['W2'] = dict(web=lgb, rdkit_child=(hw.get('child') or {}).get('rdkit'), pass_=lgb == LGB_OK)
    # W3: Web の入力を手元の子へ
    wkdir = find1(WK, 'p121_health.json')[0].parent
    cfg = json.load(open(SMV / 'working/p121/cfg.json'))
    comp_test = wkdir / 'smoke_comp/test.parquet'   # A のセルが実際に読んだ test (NB の c3 が競技の visible から作る 12 分子、手元の smoke と中身が同じ)
    cfg.update(test=str(comp_test), z=str(wkdir / 'p096_qz.npz'), base_keys=str(wkdir / 'p121/base_keys.pkl'),
               eng=str(wkdir / 'eng_lists_v5.json'))
    for k in ('z', 'base_keys', 'eng'):
        assert Path(cfg[k]).is_file(), ('Web の入力が無い', cfg[k])
    A, meta, secs = run_child(cfg, P / 'p121/webcheck/web')
    Aw = pd.read_parquet(wkdir / 'p121/A.parquet')
    res['W3'] = dict(cmp=cmp_A(A, Aw), secs=secs, n_built_local=meta['n_built'], n_mol_web=hw['n_mol'])
    res['W3']['pass_'] = res['W3']['cmp']['pass_']
    # 診断 (記述、線ではない): float の列ごとの最大差と float32 の ULP、alpha の変換が読む列 (a121.alpha.COLS) のビット一致
    diag = {}
    for c in A.columns:
        if pd.api.types.is_float_dtype(A[c]):
            u, v = A[c].values, Aw[c].values
            dd = np.abs(u.astype(np.float64) - v.astype(np.float64))
            row = dict(n_ne=int((~((u == v) | (pd.isna(u) & pd.isna(v)))).sum()), max=float(np.nanmax(dd)))
            if A[c].dtype == np.float32:
                row['max_ulp'] = int(np.abs(u.view(np.int32).astype(np.int64) - v.view(np.int32).astype(np.int64)).max())
            diag[c] = row
    sys.path.insert(0, str(HERE))
    from a121 import alpha as AL
    diag['alpha_cols_bit_identical'] = {c: bool(((A[c].values == Aw[c].values) | (pd.isna(A[c]).values & pd.isna(Aw[c]).values)).all())
                                        for c in AL.COLS}
    res['W3_diag'] = diag
    ctl = EV / 'control.json'
    res['W3']['control'] = json.load(open(ctl)) if ctl.is_file() else None
    # W3 記述: Web の A vs 手元の smoke の A
    Al = pd.read_parquet(SMV / 'working/p121/A.parquet')
    kw, kl = set(zip(Aw.molecule_id, Aw.key)), set(zip(Al.molecule_id, Al.key))
    nbw = Aw.groupby('molecule_id').n_B.first(); nbl = Al.groupby('molecule_id').n_B.first()
    common = nbw.index.intersection(nbl.index)
    res['W3_desc'] = dict(rows_web=len(Aw), rows_local=len(Al), only_web=len(kw - kl), only_local=len(kl - kw),
                          n_B_diff_mols=int((nbw[common] != nbl[common]).sum()), n_common_mols=len(common),
                          inB_web=int(Aw.A_a_inB.sum()), inB_local=int(Al.A_a_inB.sum()))
    # W4 T
    tp = hw.get('time_pass') or {}
    s_web = tp['probe_secs'] / tp['n_mol']
    s_loc = TP_LOCAL['probe_secs'] / TP_LOCAL['n_tasks']
    k = s_web / s_loc
    init_w = float(((hw.get('child') or {}).get('init') or {}).get('secs') or 0.0)
    T = HID_V5_H * (T_NB - T_A) / T_V5 + (init_w + T_A * k) / 3600
    res['W4'] = dict(web_tp=tp, web_s_per_mol=round(s_web, 3), local_s_per_mol=round(s_loc, 3), k_cpu=round(k, 3), init_web_s=init_w,
                     hidden_h=round(T, 2), line_h=7.5, pass_=T <= 7.5, web_child=hw.get('child'), web_secs_A=hw.get('secs_A'),
                     web_visible_secs=ch.get('secs'))
    # W5 予算
    sw = hw.get('sim_secs') or {}
    res['W5'] = {kk: dict(web_vis=sw.get(kk), local_vis=SIM_LOCAL_VIS[kk], t4_ratio=round(sw[kk] / SIM_LOCAL_VIS[kk], 2),
                          frac=round(SIM_LOCAL_E180[kk] * sw[kk] / SIM_LOCAL_VIS[kk] / BUDGET[kk], 3)) for kk in BUDGET}
    res['W5_pass'] = all(v['frac'] <= 0.5 for v in res['W5'].values())
    # W6 submission
    # metric の rdkit (2026.3.3) は .venv、子の A は .venv_fwd (rdkit 2025.03.6) → W6 は .venv の別プロセスで
    r6 = subprocess.run([str(WT / '.venv/bin/python'), __file__, '--sub', str(find1(WK, 'submission.csv')[0])], capture_output=True, text=True)
    assert r6.returncode == 0, r6.stderr[-2000:]
    res['W6'] = json.loads(r6.stdout.strip().splitlines()[-1])
    st = res['kernel_list'] or ''
    # W7 健全性
    w7 = dict(mode=hw.get('mode'), hidden=hw.get('hidden'), n_cannot=hw.get('n_cannot'), n_exception=hw.get('n_exception'),
              n_unk=hw.get('n_unk'), tp_rc=tp.get('rc'), n_errors=ch.get('n_errors'), gpu=ch.get('gpu'), sub_rows=ch.get('sub_rows'),
              sub_with_stereo=ch.get('sub_with_stereo'), short_lists=hw.get('short_lists'), n_B_median=hw.get('n_B_median'))
    w7['pass_'] = (w7['mode'] == 'alpha_d' and w7['hidden'] is False and w7['n_cannot'] == 0 and w7['n_exception'] == 0
                   and w7['n_unk'] == 0 and w7['tp_rc'] == 0 and w7['n_errors'] == 0 and w7['gpu'] == 'Tesla T4')
    res['W7'] = w7
    # 記述: 手元の smoke の visible との health の差
    res['desc_local_health'] = {kk: dict(web=hw.get(kk), local=hl.get(kk)) for kk in ('n_B_median', 'rows', 'n_b_changed', 'n_pc_top_changed', 'secs_A', 'sim_secs', 'mem_gb')}
    lt = WEB / 'kernel_log.txt'
    if lt.is_file():
        t = lt.read_text(errors='replace')
        res['log'] = dict(chars=len(t), n_traceback=t.count('Traceback'), health_ok=len(re.findall(r'HEALTH_OK', t)),
                          p121_lines=re.findall(r'\[p121[^\]]*\][^\n"]{0,200}', t)[:20])
    res['pass'] = dict(W1=res['W1']['pass_'], W2=res['W2']['pass_'], W3=res['W3']['pass_'], W4=res['W4']['pass_'], W5=res['W5_pass'],
                       W6=res['W6']['pass_'], W7=res['W7']['pass_'])
    res['all_pass'] = all(res['pass'].values())
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--control', action='store_true')
    ap.add_argument('--sub')
    a = ap.parse_args()
    if a.sub:
        print(json.dumps(check_sub(a.sub)))
        return
    EV.mkdir(parents=True, exist_ok=True)
    if a.control:
        r = control()
        (EV / 'control.json').write_text(json.dumps(r, ensure_ascii=False, indent=1))
    else:
        r = web()
        (EV / 'webcheck.json').write_text(json.dumps(r, ensure_ascii=False, indent=1, default=str))
    print(json.dumps(r, ensure_ascii=False, indent=1, default=str))


if __name__ == '__main__':
    main()
