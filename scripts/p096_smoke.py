"""PROP-096 段 2: 提出物そのもの (data/processed/kaggle_push/casmi26-p096-src/casmi26-p096.ipynb) の smoke。§8 (c) の 8 項目のうち手元で回せるもの。

前提: scripts/p096_nbrun.py で提出物を可視 test の commit の分岐で通した work dir (--work、既定 data/processed/p096/smoke/commit_p096) と、
同じ comp で本線 p097 を通した work dir (--ref、既定 data/processed/p096/nbtest/p097_commit)。
  --stage local (.venv_fwd、GPU 1 枚):
    ⑥' commit の分岐が最後まで通り、健全性の行 ([p070]・[p086]・[p097]・[p096]・[casmi]) が全部 HEALTH_OK
    ③ NB の中の Q の z (p096_qz.npz) = repo の pubfp で p096_qlogits と同じ作り方 (先頭 16 行・256 分子 batch) で出した z (最大差 ≤ 1e-4)。
       NB に埋めた pubfp の文字列の sha256 = repo の pubfp.py
    ④ Q の 4 net の sha256・nbits・c・τ′: 健全性の値を記録し、故障注入 (重みを 1 byte 壊した dir) で cell 8 の Q の前置きが AssertionError で止まる
    ⑤ Q の z が空の分子: 健全性の値を記録し、故障注入 (合成の meta で 12 分子中 1 分子が空 = 1% 超) で [p096] 健全性が HEALTH_FAIL で止まる
    配線: 本線 p097 と比べて PubChem の枠 (25 本) が動いた分子 ≥ 1、AB の部分 (best_pool_fz の元) が Q で変わること
  --stage t4 (.venv): Web の GPU T4 の commit の版の出力 (kaggle kernels output) を手元の --work と比べる
    ① Q の z: 分子ごとの最大差・上位 200 bit の Jaccard  ② 枠の 25 本の一致率・rel の差 (τ_env)・旗の一致  ⑦ 時間  ⑧ 版の行 (rdkit・GPU)
出力: experiments/evidence/p096-smoke/{local,t4}.json
usage:
  CUDA_VISIBLE_DEVICES=$(scripts/gpu_pick.sh) CASMI_MEM_GB=0 scripts/run_limited.sh --cores 4 .venv_fwd/bin/python scripts/p096_smoke.py --stage local
  scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p096_smoke.py --stage t4 --t4 data/processed/p096/smoke/t4_out
"""
import argparse, contextlib, hashlib, io, json, os, shutil, sys, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
sys.path.insert(0, HERE)
NB = os.path.join(MAIN, 'processed/kaggle_push/casmi26-p096-src/casmi26-p096.ipynb')
QDIR = os.path.join(MAIN, 'processed/kaggle_assets/casmi26-p096-q')
EV = os.path.join(ROOT, 'experiments/evidence/p096-smoke')
HEALTH_TAGS = ('[p070] HEALTH_OK', '[p086] HEALTH_OK', '[p097] HEALTH_OK', '[p096] HEALTH_OK', '[casmi] HEALTH_OK')


def cells():
    nb = json.load(open(NB))
    return [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']


def wk(work):
    return os.path.join(work, 'kroot/kaggle/working')


def ref_qz(test_parquet):
    """p096_qlogits と同じ作り方 (repo の pubfp、GPU)"""
    import pandas as pd
    sys.path.insert(0, os.path.join(ROOT, 'src'))
    from casmi.channels import pubfp
    te = pd.read_parquet(test_parquet)
    groups, mids = [], []
    for mid, sub in te.groupby('molecule_id', sort=False):
        groups.append(sub.iloc[:16].reset_index(drop=True)); mids.append(str(mid))
    Zs = []
    for s in (7, 17):
        nets = pubfp.load_pair(os.path.join(QDIR, f'fp_single_all_q_s{s}_last.pt'), os.path.join(QDIR, f'fp_merged_all_q_s{s}_last.pt'),
                               device='cuda', nbits=10226)
        Z = np.zeros((len(groups), 10226), np.float32)
        for b in range(0, len(groups), 256):
            g = groups[b:b + 256]
            out, _ = pubfp.pair_logits(g, nets, device='cuda', nbits=10226)
            off = np.cumsum([0] + [len(x) for x in g])
            for i in range(len(g)):
                Z[b + i] = out[off[i]:off[i + 1]].mean(0)
        Zs.append(Z)
    return mids, (0.5 * (Zs[0] + Zs[1])).astype(np.float32)


def stage_local(work, ref):
    import pandas as pd
    cs = cells()
    out = dict(nb=NB, nb_sha256=hashlib.sha256(open(NB, 'rb').read()).hexdigest(), work=work, ref=ref, checks={})
    ck = out['checks']
    run = json.load(open(os.path.join(work, 'run.json')))
    L = open(os.path.join(work, 'run.log')).read()
    ck['commit_ok'] = dict(ok=bool(run['ok']) and all(t in L for t in HEALTH_TAGS), run_ok=run['ok'], secs=run['secs'],
                           health={t: t in L for t in HEALTH_TAGS}, fail_lines=[l[:200] for l in L.splitlines() if 'HEALTH_FAIL' in l][:5])
    h96 = json.load(open(os.path.join(wk(work), 'p096_health.json')))
    qm = json.load(open(os.path.join(wk(work), 'p096_q_meta.json')))
    # ③ NB の Q の z = repo の pubfp の z
    pub = open(os.path.join(ROOT, 'src/casmi/channels/pubfp.py')).read()
    emb = open(os.path.join(wk(work), 'pubfp_q.py')).read()
    d = np.load(os.path.join(wk(work), 'p096_qz.npz'))
    mids_nb, Znb = [str(x) for x in d['molecule_id']], d['z']
    mids_r, Zr = ref_qz(os.path.join(wk(work), 'smoke_comp/test.parquet'))
    assert mids_nb == mids_r, (mids_nb[:3], mids_r[:3])
    dz = float(np.abs(Znb - Zr).max())
    ck['3_prep_parity'] = dict(ok=(emb == pub) and dz <= 1e-4, pubfp_same=emb == pub, n=len(mids_nb), max_abs_dz=dz,
                               q_stats=qm['q_stats'])
    # ④ sha256・nbits・c・τ′ と故障注入
    c8 = [c for c in cs if c.startswith('V17_PATCH = ')][0]
    pre = c8[c8.index('# [PROP-096 追加]'):c8.index("open('/kaggle/working/pc_runner.py', 'w').write(RUNNER)")]
    fdir = os.path.join(MAIN, 'processed/p096/smoke/fault_q')
    shutil.rmtree(fdir, ignore_errors=True); os.makedirs(fdir)
    for f in os.listdir(QDIR):
        if f.endswith('.pt'):
            shutil.copyfile(os.path.join(QDIR, f), os.path.join(fdir, f))
    p = os.path.join(fdir, 'fp_merged_all_q_s17_last.pt')
    b = bytearray(open(p, 'rb').read()); b[len(b) // 2] ^= 0xFF; open(p, 'wb').write(bytes(b))

    def _sha(path, n=1 << 22):
        h = hashlib.sha256()
        with open(path, 'rb') as fh:
            for blk in iter(lambda: fh.read(n), b''):
                h.update(blk)
        return h.hexdigest()
    ns = dict(os=os, hashlib=hashlib, RUNNER='x', find=lambda pat: os.path.join(fdir, pat), sha256=_sha)
    err = None
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            exec(compile(pre.replace('/kaggle/working/pubfp_q.py', os.path.join(fdir, 'pubfp_q.py')), 'c8pre', 'exec'), ns)
    except AssertionError as e:
        err = repr(e)[:300]
    shutil.rmtree(fdir, ignore_errors=True)
    ck['4_sha_nbits_c_tau'] = dict(ok=err is not None and 'sha256' in err and h96['c'] == 0.975471 and h96['nbits'] == 10226
                                   and h96['rel_th'] == 609.5675 and h96['rel70_new'] == 146.4936,
                                   fault_error=err, health=dict(c=h96['c'], nbits=h96['nbits'], rel_th=h96['rel_th'], rel70_new=h96['rel70_new']))
    # ⑤ Q が空の分子の数え・故障注入
    hc = [c for c in cs if c.startswith('# [PROP-096 追加] Q の健全性')][0]
    res5 = {}
    for name, n_empty in (('none_empty', 0), ('one_of_12_empty', 1)):
        tmp = os.path.join(MAIN, 'processed/p096/smoke/fault_meta', name)
        os.makedirs(tmp, exist_ok=True)
        m = dict(qm, q_empty=[f'm{i}' for i in range(n_empty)], n_mix=qm['n_tasks'] - n_empty)
        json.dump(m, open(os.path.join(tmp, 'p096_q_meta.json'), 'w'))
        g = dict(os=os, json=json, IS_RERUN=False, P096_C=0.975471, REL_TH=609.5675, _REL70_NEW=146.4936, PC={'a': {'pc': ['C']}})
        e = None
        cwd = os.getcwd(); os.chdir(tmp)
        try:
            with contextlib.redirect_stdout(io.StringIO()) as so:
                exec(compile(hc.replace('/kaggle/working/p096_q_meta.json', os.path.join(tmp, 'p096_q_meta.json')), 'h96', 'exec'), g)
        except AssertionError as ex:
            e = repr(ex)[:300]
        finally:
            os.chdir(cwd)
        res5[name] = dict(error=e, log=so.getvalue()[-300:])
    ck['5_q_empty'] = dict(ok=res5['none_empty']['error'] is None and res5['one_of_12_empty']['error'] is not None,
                           health=dict(n_tasks=h96.get('n_tasks'), n_mix=h96.get('n_mix'), n_q_empty=h96.get('n_q_empty')), fault=res5)
    # 配線: p097 と比べて枠が動いた分子
    P6 = json.load(open(os.path.join(wk(work), 'pc_lists.json')))
    P7 = json.load(open(os.path.join(wk(ref), 'pc_lists.json')))
    assert set(P6) == set(P7)
    mv = [m for m in P6 if P6[m]['pc'] != P7[m]['pc']]
    dfz = [abs(P6[m]['best_pool_fz'] - P7[m]['best_pool_fz']) for m in P6 if np.isfinite(P6[m]['best_pool_fz'])]
    ck['wiring_vs_p097'] = dict(ok=len(mv) >= 1 and max(dfz) > 0, n=len(P6), pc_list_changed=len(mv), max_best_pool_fz_diff=max(dfz))
    # inject の identity: 可視 12 は全分子が library 一致 (lib_max ≥ 0.9) で PubChem の merge に入らないので、cell 17 を inject した p096 の
    # 最終の submission は、cell 17 を exec した p097 と全分子一致するはず (inject が BASE を正しく戻し、Q が gate の外を動かさない)
    s6 = pd.read_csv(os.path.join(wk(work), 'submission.csv')); s7 = pd.read_csv(os.path.join(wk(ref), 'submission.csv'))
    m6 = json.load(open(os.path.join(wk(work), 'run_manifest.json')))['merge']
    ck['inject_identity'] = dict(ok=s6.equals(s7) and m6.get('promoted') == 0 and m6.get('gentle') == 0 and m6.get('aggressive') == 0, n=len(s6), merge=m6,
                                 diff=int((s6.smiles != s7.smiles).sum()) if len(s6) == len(s7) else None)
    out['ok'] = all(v['ok'] for v in ck.values())
    os.makedirs(EV, exist_ok=True)
    json.dump(out, open(os.path.join(EV, 'local.json'), 'w'), indent=1, ensure_ascii=False, default=str)
    print(json.dumps(out, ensure_ascii=False, default=str)[:3000], flush=True)
    assert out['ok'], {k: v['ok'] for k, v in ck.items()}


def stage_t4(work, t4):
    """t4 = kaggle kernels output の dir (p096_qz.npz・pc_lists.json・p096_health.json・casmi_health.json・*.log)"""
    out = dict(work=work, t4=t4, checks={})
    ck = out['checks']
    a = np.load(os.path.join(wk(work), 'p096_qz.npz')); b = np.load(os.path.join(t4, 'p096_qz.npz'))
    ma, mb = [str(x) for x in a['molecule_id']], [str(x) for x in b['molecule_id']]
    assert ma == mb, 'Q の z の分子の並びが違う'
    za, zb = a['z'].astype(np.float64), b['z'].astype(np.float64)
    jac = []
    for i in range(len(ma)):
        ta, tb = set(np.argsort(-za[i])[:200]), set(np.argsort(-zb[i])[:200])
        jac.append(len(ta & tb) / len(ta | tb))
    ck['1_qz_t4_vs_local'] = dict(n=len(ma), max_abs_dz=float(np.abs(za - zb).max()), median_max_dz=float(np.median(np.abs(za - zb).max(1))),
                                  jaccard_top200_min=float(min(jac)), jaccard_top200_mean=float(np.mean(jac)))
    ck['1_qz_t4_vs_local']['ok'] = ck['1_qz_t4_vs_local']['jaccard_top200_min'] >= 0.9
    P = json.load(open(os.path.join(wk(work), 'pc_lists.json'))); T = json.load(open(os.path.join(t4, 'pc_lists.json')))
    assert set(P) == set(T)

    def rel(p):
        return (p['fz_top'] if p.get('fz_top') is not None else p['pc_fz'][0]) - p['best_pool_fz'] if np.isfinite(p['best_pool_fz']) else 1e9
    same = [P[m]['pc'] == T[m]['pc'] for m in P]
    drel = [abs(rel(P[m]) - rel(T[m])) for m in P]
    fl = [(rel(P[m]) > 146.4936) == (rel(T[m]) > 146.4936) for m in P]
    ck['2_frame_t4_vs_local'] = dict(n=len(P), list25_identical=int(sum(same)), top1_identical=int(sum(P[m]['pc'][:1] == T[m]['pc'][:1] for m in P)),
                                     rel_absdiff_max=float(max(drel)), rel_absdiff_median=float(np.median(drel)), rel_flag_agree=int(sum(fl)),
                                     ok=sum(fl) == len(P))
    H = json.load(open(os.path.join(t4, 'casmi_health.json')))
    h96 = json.load(open(os.path.join(t4, 'p096_health.json')))
    ck['7_time'] = dict(secs_commit_t4=H.get('secs'), secs_q=h96.get('secs_q'))
    ck['8_versions'] = dict(rdkit_main=H.get('rdkit_main'), gpu=H.get('gpu'), q_dev=h96.get('dev'), ok=str(H.get('rdkit_main')).startswith('2025.03.6')
                            and h96.get('dev') == 'cuda' and h96.get('n_q_empty') == 0)
    out['ok'] = all(v.get('ok', True) for v in ck.values())
    os.makedirs(EV, exist_ok=True)
    json.dump(out, open(os.path.join(EV, 't4.json'), 'w'), indent=1, ensure_ascii=False, default=str)
    print(json.dumps(out, ensure_ascii=False, default=str), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['local', 't4'], required=True)
    ap.add_argument('--work', default=os.path.join(MAIN, 'processed/p096/smoke/commit_p096'))
    ap.add_argument('--ref', default=os.path.join(MAIN, 'processed/p096/nbtest/p097_commit'))
    ap.add_argument('--t4', default=os.path.join(MAIN, 'processed/p096/smoke/t4_out'))
    a = ap.parse_args()
    if a.stage == 'local':
        stage_local(a.work, a.ref)
    else:
        stage_t4(a.work, a.t4)
