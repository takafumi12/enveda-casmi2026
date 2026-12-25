"""PROP-127 p127-web-check (R4): Web の GPU 版 (casmi26-p127-src 版 2) の visible の出力を手元と照合し、Web の秒で T・予算を組み直す。
線は experiments/evidence/p127-web-check/rules_r4.json (Web の出力を取る前に固定、d7869d4)。PROP-125 の p125_webcheck.py の W0〜W6 を
p127 の手元 (焼いた NB 6614b1c5 の smoke) に向けて使い、p127 の段 (W3e = G0〜G3) と submission (W3d) を足す。
入力: data/processed/p127/web/{kroot,pull,kernel_list.csv,status.txt} (git 外)
出力: data/processed/p127/webcheck/ (A の再計算、git 外) / experiments/evidence/p127-web-check/webcheck.json (数だけ)
usage: CASMI_MAX_WORKERS=4 scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p127_webcheck.py
       (.venv_fwd の部分は子プロセス: --achild <cfg> (p125_webcheck) / --sub <working>)
"""
import argparse, json, os, re, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
WT = HERE.parent
sys.path[:0] = [str(HERE), str(WT / 'src')]
P = (WT / 'data').resolve() / 'processed'
WEB = P / 'p127/web'
LOC = P / 'p127/smoke/visible/kroot/kaggle/working'
SM7 = P / 'p127/smoke'
OD = P / 'p127/webcheck'
EV = WT / 'experiments/evidence/p127-web-check'
KID = 'kanekotakafumi/casmi26-p127-src'
NB_LOCAL = P / 'kaggle_push/casmi26-p127-src/casmi26-p127.ipynb'
NB_SHA8 = '6614b1c5'
MAN7 = '3bcac186c7706541'
C127_VER = '127.1'
DS_WANT = sorted('kanekotakafumi/' + x for x in 'casmi26-p103-own casmi26-p103-pcl casmi26-p103-pctier casmi26-p103-assets casmi26-p121-a casmi26-p125-c casmi26-p127-c'.split())
REL = 1e-12


def jl(p):
    return json.load(open(p))


def wroot():
    hits = sorted(Path(WEB / 'kroot').rglob('p127_health.json'))
    assert len(hits) == 1, ('Web の p127_health.json が 1 つでない', hits)
    return hits[0].parent


# ---------------------------------------------------------------- .venv_fwd の子: submission = destereo(on の list) (cell 51 の式)
def sub_child(w):
    import pandas as pd
    from rdkit import Chem
    st = re.compile(r'[@/\\]')

    def destereo(s):
        m = Chem.MolFromSmiles(s)
        if m is None:
            return None if st.search(s) else s
        Chem.RemoveStereochemistry(m)
        return Chem.MolToSmiles(m)
    L = jl(os.path.join(w, 'p127/lists.json'))['on']
    fs = pd.read_csv(os.path.join(w, 'submission.csv'))
    bad = []
    for mid, s in zip(fs.molecule_id, fs.smiles.fillna('')):
        seen, lst = set(), []
        for x in L[str(mid)]:
            y = destereo(x)
            if y is None or y in seen:
                continue
            seen.add(y); lst.append(y)
        if ';'.join(lst[:25]) != s:
            bad.append(str(mid))
    o = dict(n_mol=int(len(fs)), mols_eq=sorted(map(str, fs.molecule_id)) == sorted(L), mismatch=len(bad), ex=bad[:5], rdkit=Chem.rdBase.rdkitVersion)
    o['pass_'] = bool(o['mismatch'] == 0 and o['mols_eq'])
    print(json.dumps(o))


def fwd(args):
    return subprocess.run([str(WT / '.venv_fwd/bin/python'), __file__] + args, capture_output=True, text=True,
                          env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1', NUMBA_NUM_THREADS='1', OMP_NUM_THREADS='1', CUDA_VISIBLE_DEVICES=''))


# ---------------------------------------------------------------- 各項目
def w0():
    import hashlib
    o = dict(kernel=KID, kernel_list=(WEB / 'kernel_list.csv').read_text().strip(), status=(WEB / 'status.txt').read_text().strip(),
             version='版 2 の見込み (v1 = CPU push の GPU ガードで ERROR、版の番号は API で取れない)')
    pulled = sorted((WEB / 'pull').glob('*.ipynb'))
    assert pulled, 'kernels pull の NB が無い'
    a, b = jl(pulled[0])['cells'], jl(NB_LOCAL)['cells']
    src = lambda c: ''.join(c['source']) if isinstance(c['source'], list) else c['source']   # noqa: E731
    ne = [i for i, (x, y) in enumerate(zip(a, b)) if src(x) != src(y) or x['cell_type'] != y['cell_type']]
    loc_sha = hashlib.sha256(open(NB_LOCAL, 'rb').read()).hexdigest()[:8]
    meta = jl(WEB / 'pull/kernel-metadata.json')
    o.update(n_cells_web=len(a), n_cells_local=len(b), cells_differ=ne[:10], local_nb_sha=loc_sha,
             meta={k: meta.get(k) for k in ('enable_gpu', 'enable_internet', 'dataset_sources', 'competition_sources')})
    o['pass_'] = bool(len(a) == len(b) and not ne and 'COMPLETE' in o['status'] and loc_sha == NB_SHA8 and sorted(meta.get('dataset_sources') or []) == DS_WANT)
    return o


def w1(W5, h, h7, w, m4):
    o5 = W5.w1(h, w)
    loaded = (w / 'p102p_loaded.json').read_text() if (w / 'p102p_loaded.json').is_file() else ''
    o = dict(p125=o5, p127=dict(man_sha=h7.get('man_sha'), n_models=h7.get('n_models'), c127=h7.get('c127'), loaded_has_p127c='casmi26-p127-c' in loaded,
                                local_b2_abs_sha_ok=True, m4=m4))
    o['p127']['pass_'] = bool(h7.get('man_sha') == MAN7 and h7.get('n_models') == 8 and h7.get('c127') == C127_VER and o['p127']['loaded_has_p127c'])
    o['pass_'] = bool(o5['pass_'] and o['p127']['pass_'])
    return o


def w3a(W5, w):
    import pandas as pd
    cfg = jl(LOC / 'p121/cfg.json')
    od = OD / 'a'
    od.mkdir(parents=True, exist_ok=True)
    # work: 手元の smoke の work は nbrun が消している → Web の work の spec_* (Kaggle の output、link は落ちる) + 入力の Dataset の pool の link
    wd = od / 'work'
    wd.mkdir(parents=True, exist_ok=True)
    pool = Path(cfg['paths']['pool'])
    for f in sorted((w / 'work').glob('spec_*')):
        if not (wd / f.name).exists():
            (wd / f.name).symlink_to(f.resolve())
    for f in ('fp_bits.npy', 'pool_fp.npy', 'pool_frag_mass.npy', 'pool_frag_off.npy', 'pool_meta.parquet', 'train_fp_sel.npy', 'train_structs.parquet'):
        if not (wd / f).exists():
            (wd / f).symlink_to((pool / f).resolve())
    assert len(list(wd.iterdir())) == 11, sorted(x.name for x in wd.iterdir())
    cfg['paths']['work'] = str(wd)
    cfg.update(test=str(w / 'smoke_comp/test.parquet'), z=str(w / 'p096_qz.npz'), base_keys=str(w / 'p121/base_keys.pkl'),
               eng=str(w / 'eng_lists_v5.json'), out_dir=str(od), workers=int(os.environ.get('CASMI_MAX_WORKERS', '4')))
    for kk in ('test', 'z', 'base_keys', 'eng'):
        assert Path(cfg[kk]).is_file(), ('Web の入力が無い', cfg[kk])
    json.dump(cfg, open(od / 'cfg.json', 'w'), indent=1)
    t0 = time.time()
    r = subprocess.run([str(WT / '.venv_fwd/bin/python'), str(HERE / 'p125_webcheck.py'), '--achild', str(od / 'cfg.json')], capture_output=True, text=True,
                       env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1', NUMBA_NUM_THREADS='1', OMP_NUM_THREADS='1', CUDA_VISIBLE_DEVICES=''))
    (od / 'child.log').write_text(r.stdout + '\n--- stderr\n' + r.stderr)
    assert r.returncode == 0, ('A の子が落ちた', r.stderr[-2000:])
    A, Aw = pd.read_parquet(od / 'A.parquet'), pd.read_parquet(w / 'p121/A.parquet')
    o = dict(cmp=W5.cmp_A(A, Aw), secs=round(time.time() - t0, 1), n_mol_web=int(Aw.molecule_id.nunique()))
    o['pass_'] = o['cmp']['pass_']
    Al = pd.read_parquet(LOC / 'p121/A.parquet')
    kw, kl = set(zip(Aw.molecule_id, Aw.key)), set(zip(Al.molecule_id, Al.key))
    o['desc_vs_local_smoke'] = dict(rows_web=len(Aw), rows_local=len(Al), only_web=len(kw - kl), only_local=len(kl - kw),
                                    inB_web=int(Aw.A_a_inB.sum()), inB_local=int(Al.A_a_inB.sum()))
    return o


def rel_line(a, b):
    import numpy as np
    a = np.asarray(a, float); b = np.asarray(b, float)
    d = np.abs(a - b)
    ok = d <= REL * np.maximum(np.maximum(np.abs(a), np.abs(b)), 1e-300)
    return dict(max_abs=float(d.max()), n_bad=int((~ok).sum()), bit=bool((a == b).all()), n=int(len(d)))


def w3e(I7, B, w):
    """p127 の段: 手元の 8 本で s̄・r̄ → c127 → off/on の list・発火の集合を Web と照合 (p127_identity.nb_run を Web の木に当てる)"""
    import numpy as np
    import pandas as pd
    from c125 import feat as CF
    # nb_run は SM/<run>/kroot/kaggle/working と SM/<run>/run.json を読む → Web の working を指す仮の木
    sm = OD / 'sm'
    (sm / 'web/kroot/kaggle').mkdir(parents=True, exist_ok=True)
    lk = sm / 'web/kroot/kaggle/working'
    if lk.is_symlink() or lk.exists():
        lk.unlink()
    lk.symlink_to(w.resolve())
    (sm / 'web/run.json').write_text(json.dumps(dict(ok=True, note='Web の版 (p127_webcheck の仮の木)')))
    I7.SM = str(sm)
    I7.np, I7.pd = np, pd
    r, loc = I7.nb_run('web', B)
    # 予測の線を PROP-125 W3c の相対 1e-12 で (8 ULP の判定は記述として r['pred'] に残る)
    T7 = pd.read_parquet(w / 'p127/ctab.parquet')
    T5 = pd.read_parquet(w / 'p125/ctab.parquet')
    X = T5[CF.F_ALLOW]
    pr = np.vstack([b.predict(X) for b in B]); rw = np.vstack([b.predict(X, raw_score=True) for b in B])
    rl = dict(s=rel_line(T7.s.values, pr.mean(0)), r=rel_line(T7.r.values, rw.mean(0)),
              seeds={sd: dict(p=rel_line(T7[f'p_{sd}'].values, pr[i]), raw=rel_line(T7[f'raw_{sd}'].values, rw[i])) for i, sd in enumerate(CF.SEEDS)})
    rl['pass_'] = bool(rl['s']['n_bad'] == 0 and rl['r']['n_bad'] == 0 and all(v['p']['n_bad'] == 0 and v['raw']['n_bad'] == 0 for v in rl['seeds'].values()))
    rl['bit_all'] = bool(rl['s']['bit'] and rl['r']['bit'] and all(v['p']['bit'] and v['raw']['bit'] for v in rl['seeds'].values()))
    r['pred_rel'] = rl
    # 不一致が G5 の境の分子だけか (rules.json の例外)
    bnd = set(r['G5']['mols'])
    mis = set(r['list_on']['ex']) | set(r['list_off']['ex'])
    r['mismatch_only_boundary'] = bool(mis and mis <= bnd)
    g0 = r['list_off']['mismatch'] == 0 and r['list_off']['mols_eq'] and r['g0']['guard0_eq_order'] and r['health']['g0']['order_eq']
    g1 = r['list_on']['mismatch'] == 0 and r['list_on']['mols_eq'] and rl['pass_'] and r['pred']['scale_pass']
    r['G0_pass_web'], r['G1_pass_web'] = bool(g0), bool(g1)
    r['pass_'] = bool((g0 and g1 and r['G2_pass'] and r['G3_pass']) or (r['mismatch_only_boundary'] and r['G2_pass'] and r['G3_pass']))
    del loc
    return r


def w3d(w, h7):
    import p121_webcheck as W121
    r = fwd(['--sub', str(w)])
    assert r.returncode == 0, ('sub の子が落ちた', r.stderr[-2000:])
    eq = json.loads(r.stdout.strip().splitlines()[-1])
    form = W121.check_sub(str(w / 'submission.csv'))
    return dict(eq=eq, form=form, health_sub=h7.get('sub'), pass_=bool(eq['pass_'] and form['pass_'] and h7.get('sub') == 'on'))


def w4w5(W5, h, h121, h7):
    w4, w5 = W5.w4w5(h, h121, 'p127')
    # C127 の秒を足す (lane の secs_c127 × 400/n × k_cpu′)
    for L, v in w4['lanes'].items():
        x7 = jl(SM7 / L / 'kroot/kaggle/working/p127_health.json')
        n = int(jl(SM7 / L / 'kroot/kaggle/working/p125_health.json')['n_te'])
        add = float(x7.get('secs_c127') or 0.0) * (W5.N_HID / n) * w4['k_cpu_used']
        v['c127_s'] = round(add, 1)
        v['T_h_p127'] = round(v['T_h'] + add / 3600, 3)
    Tm = max(v['T_h_p127'] for v in w4['lanes'].values())
    w4.update(max_h=Tm, jnp_c1_margin_to_9h=round(9 - w4['lanes']['jnp_c1']['T_h_p127'], 3), web_secs_c127=h7.get('secs_c127'),
              reading='pass' if Tm <= 7.5 else ('report' if Tm <= 8.5 else 'fail'),
              note='smoke_T_h は PROP-125 の smoke の値 (記述)。lane の health は p127 の smoke')
    w4['pass_'] = Tm <= 7.5
    return w4, w5


def w6(W5, w, h, h121, h7):
    W5.WEB = WEB.parent   # p125 の w6 は WEB/k/kroot の log を読む → k = 'web'
    W5.ARM['web'] = 'bp_allow'
    o5 = W5.w6('web', w, h, h121)
    logs = [p for p in Path(WEB / 'kroot').rglob('*.log')]
    txt = ''
    for p in logs:
        try:
            txt += ''.join(x.get('data', '') for x in json.load(open(p)))
        except Exception:
            txt += p.read_text(errors='replace')
    fr = (h7.get('fire') or {})
    o7 = dict(arm=h7.get('arm'), guard=h7.get('guard'), theta_on=h7.get('theta_on'), hidden=h7.get('hidden'), sub=h7.get('sub'), bad=h7.get('bad'),
              g0=h7.get('g0'), g3=h7.get('g3'), used=h7.get('used'), fire=fr, no_e=h7.get('no_e'), boundary=h7.get('boundary'), secs_c127=h7.get('secs_c127'),
              health_ok_in_log='[p127] HEALTH_OK' in txt, health_fail_in_log='[p127] HEALTH_FAIL' in txt, n_traceback=txt.count('Traceback'))
    o7['pass_'] = bool(o7['arm'] == 'b2_abs' and o7['guard'] is True and o7['theta_on'] == 1.0 and o7['hidden'] is False and o7['sub'] == 'on'
                       and o7['bad'] == [] and (o7['g0'] or {}).get('order_eq') is True and all((o7['g3'] or {}).values()) and (fr.get('frac') or 0) <= 0.5
                       and o7['health_ok_in_log'] and not o7['health_fail_in_log'] and o7['n_traceback'] == 0)
    return dict(p125=o5, p127=o7, pass_=bool(o5['pass_'] and o7['pass_']))


def desc(w, r3e):
    o = {}
    L7 = jl(w / 'p125/lists.json')
    pb = sorted((P / 'p125/web/b/kroot').rglob('p125_health.json'))
    if len(pb) == 1:
        Lb = jl(pb[0].parent / 'p125/lists.json')
        o['vs_p125b_web_bp_allow'] = dict(n_mol=len(L7['bp_allow']), n_diff=sum(L7['bp_allow'].get(m) != Lb['bp_allow'].get(m) for m in set(L7['bp_allow']) | set(Lb['bp_allow'])))
    Ll, Lw = jl(LOC / 'p127/lists.json'), jl(w / 'p127/lists.json')
    o['vs_local_smoke_visible'] = {nm: sum(Ll[nm].get(m) != Lw[nm].get(m) for m in set(Ll[nm]) | set(Lw[nm])) for nm in ('off', 'on')}
    hl, hw = jl(LOC / 'p127_health.json'), jl(w / 'p127_health.json')
    o['fire_local_smoke'] = (hl.get('fire') or {}).get('mols'); o['fire_web'] = (hw.get('fire') or {}).get('mols')
    o['G5_web'] = r3e.get('G5')
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--achild')
    ap.add_argument('--sub')
    a = ap.parse_args()
    if a.sub:
        return sub_child(a.sub)
    import p125_webcheck as W5
    import p127_identity as I7
    W5.LOC = LOC          # 手元の参照を p127 の smoke visible (焼いた NB 6614b1c5) に
    W5.SM = SM7
    EV.mkdir(parents=True, exist_ok=True)
    OD.mkdir(parents=True, exist_ok=True)
    w = wroot()
    h, h121, h7 = jl(w / 'p125_health.json'), jl(w / 'p121_health.json'), jl(w / 'p127_health.json')
    res = dict(prop='PROP-127', kernel=KID, rules='experiments/evidence/p127-web-check/rules_r4.json', working=str(w.relative_to(P)))
    res['W0'] = w0()
    B, m4 = I7.boosters()
    res['W1'] = w1(W5, h, h7, w, m4)
    res['W2'] = W5.w2(h, h121)
    res['W6'] = w6(W5, w, h, h121, h7)
    res['W3b'], res['W3c'] = W5.w3bc('web', w, h)
    res['W3e'] = w3e(I7, B, w)
    res['W3d'] = w3d(w, h7)
    res['W3a'] = w3a(W5, w)
    res['W4'], res['W5'] = w4w5(W5, h, h121, h7)
    res['desc'] = desc(w, res['W3e'])
    ks = ('W0', 'W1', 'W2', 'W3a', 'W3b', 'W3c', 'W3e', 'W3d', 'W4', 'W5', 'W6')
    res['pass'] = {k: bool(res[k]['pass_']) for k in ks}
    res['all_pass'] = all(res['pass'].values())
    (EV / 'webcheck.json').write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str))
    print(json.dumps(dict(pass_=res['pass'], all_pass=res['all_pass'], T=res['W4']['max_h'], fire=res['W6']['p127']['fire'], desc=res['desc']), ensure_ascii=False, default=str))


if __name__ == '__main__':
    main()
