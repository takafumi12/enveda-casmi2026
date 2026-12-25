"""PROP-129 p129d-web-check (R4): Web の GPU 版 casmi26-p129d-src (版 2、visible 12 分子、D+守り) の出力に W0・W2・W3・W6・W8・W9・W10・T を掛ける。
線は experiments/evidence/p129d-web-check/rules_r4.json (Web の kroot を取る前に固定、974163c7)。p129_webcheck.py の関数を D の path・sha に束縛し直して使う。
  W3 : scripts/p129d_identity.py を P129D_ID_SM・P129D_ID_OUT で Web に向けて run 名 web で回す (I1・I2・I3・I4・arm)。I2 は rules の線
       (raw 8 ULP ∧ list 全分子一致 ∧ s の 8 ULP の外れの行は |差| ≤ 4e-15) で読み、文字どおりの I2 も併記
  W8 : p131_webcheck.w8(cells=) に 129 の版 2 と同じ cell 名
  W9 : smoke_answer_match.py (main、W′) で Web の p130g vs Web の p129d
入力: data/processed/p129/web_d/{kroot,pull,status.txt} (git 外)、手元 NB・p129/smoke_d/visible、Web の相手 data/processed/p130/web/g/kroot
出力: experiments/evidence/p129d-web-check/webcheck.json・identity/{identity.json,sub.json,s_over.json}・w9_web_pair.json・w10_local_pair.json (数だけ)
usage: scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p129d_webcheck.py
"""
import json, os, subprocess, sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
WT = HERE.parent
sys.path[:0] = [str(HERE), str(WT / 'src')]
import p129_webcheck as B  # noqa: E402

P = B.P
B.WEB = P / 'p129/web_d'
B.KROOT = B.WEB / 'kroot'
B.LOC = P / 'p129/smoke_d/visible/kroot/kaggle/working'
B.OLD_WEB = P / 'p130/web/g/kroot'
B.IDSM = P / 'p129/web_id_d'
B.EV = WT / 'experiments/evidence/p129d-web-check'
B.KID = 'kanekotakafumi/casmi26-p129d-src'
B.NB_LOCAL = P / 'kaggle_push/casmi26-p129d-src/casmi26-p129d.ipynb'
B.NB_SHA8 = '34d71e83'
B.MAN8 = '71a76c1b'
B.OLD_WEB_SECS = 2422                    # p130g の Web の visible (casmi_health.secs)
B.T_SMOKE_V2 = 6.358                     # p129d-smoke の t_smoke.json の T_max v2
EV = B.EV
THETA_D, THETA_C = 0.8506554176272814, 1.8899601718792158
S_ABS = 4e-15                            # 答えの file の線 W′ の abs (rules の I2)
SEEDS = [7, 17, 27, 37, 47, 57, 67, 77]


def prep():
    w = B.wroot()
    d = B.IDSM / 'web' / 'kroot' / 'kaggle'
    d.mkdir(parents=True, exist_ok=True)
    ln = d / 'working'
    if ln.is_symlink() or ln.exists():
        assert ln.resolve() == w.resolve(), ('web_id_d のリンク先が違う', ln.resolve(), w)
    else:
        ln.symlink_to(w.resolve())
    ch = B.jl(w / 'casmi_health.json')
    (B.IDSM / 'web' / 'run.json').write_text(json.dumps(dict(ok=True, error='', secs=ch.get('secs'), soft_fail=[], note='Web casmi26-p129d-src 版 2 (kernels output)'), ensure_ascii=False))
    return w


def w0():
    """p129_webcheck.w0 の Dataset の名だけ D に (casmi26-p129d-c と δ_J の casmi26-p130-c)"""
    import p129_webcheck
    src = Path(p129_webcheck.__file__).read_text()
    assert "'kanekotakafumi/casmi26-p129-c' in (meta.get('dataset_sources') or [])" in src
    o = dict(kernel=B.KID, status=(B.WEB / 'status.txt').read_text().strip())
    pulled = sorted((B.WEB / 'pull').glob('*.ipynb'))
    assert pulled, 'kernels pull の NB が無い'
    a, b = B.jl(pulled[0])['cells'], B.jl(B.NB_LOCAL)['cells']
    s_ = lambda c: ''.join(c['source']) if isinstance(c['source'], list) else c['source']   # noqa: E731
    ne = [i for i, (x, y) in enumerate(zip(a, b)) if s_(x) != s_(y) or x['cell_type'] != y['cell_type']]
    o.update(n_cells_web=len(a), n_cells_local=len(b), cells_differ=ne[:10], local_nb_sha=B.sha256(B.NB_LOCAL)[:8])
    meta = B.jl(B.WEB / 'pull/kernel-metadata.json')
    o['meta'] = {k: meta.get(k) for k in ('enable_gpu', 'enable_internet', 'dataset_sources', 'competition_sources', 'is_private')}
    ds = meta.get('dataset_sources') or []
    o['pass_'] = bool(len(a) == len(b) and not ne and 'COMPLETE' in o['status'] and o['local_nb_sha'] == B.NB_SHA8
                      and meta.get('enable_internet') in (False, 'false') and 'kanekotakafumi/casmi26-p129d-c' in ds and 'kanekotakafumi/casmi26-p130-c' in ds)
    return o


def w6(w):
    o = B.w6(w)
    h9 = B.jl(w / 'p129_health.json')
    o['p129_d'] = {k: h9.get(k) for k in ('prop', 'd_arm', 'theta_on', 'c129')}
    o['pass_'] = bool(o['pass_'] and h9.get('d_arm') == 'deltaLR_J')
    return o


def s_over(w):
    import numpy as np
    import pandas as pd
    from c129 import agg
    T = pd.read_parquet(w / 'p129/ctab.parquet')
    mcol = 'molecule_id' if 'molecule_id' in T else 'm'
    Pm = np.array([T[f'raw_{s}'].values for s in SEEDS])
    s, _ = agg.agg_scores('lambdarank', T[mcol].astype(str).values, Pm)
    d = np.abs(s - T.s.values)
    u = np.spacing(np.maximum(np.abs(s), np.abs(T.s.values)))
    ov = d > 8 * u
    o = dict(n=int(len(T)), n_over=int(ov.sum()), max_abs=float(d.max()), over_abs_s=[float(abs(x)) for x in T.s.values[ov]],
             over_diff=[float(x) for x in d[ov]], over_diff_max=float(d[ov].max()) if ov.any() else 0.0, line_abs=S_ABS)
    o['pass_'] = bool(o['over_diff_max'] <= S_ABS)
    return o


def w3(w):
    out = EV / 'identity'
    out.mkdir(parents=True, exist_ok=True)
    r = subprocess.run([sys.executable, str(HERE / 'p129d_identity.py'), '--runs', 'web'], capture_output=True, text=True,
                       env=dict(os.environ, P129D_ID_SM=str(B.IDSM), P129D_ID_OUT=str(out)))
    tail = (r.stdout + r.stderr).strip().splitlines()[-4:]
    idj = B.jl(out / 'identity.json')
    x = idj['runs']['web']
    so = s_over(w)
    (out / 's_over.json').write_text(json.dumps(so, indent=1))
    raw_ok = all(v['n_over'] == 0 for v in x['pred']['seeds'].values())
    lists_ok = all(x[f'list_{nm}']['mismatch'] == 0 and x[f'list_{nm}']['mols_eq'] for nm in ('off', 'on'))
    o = dict(rc=r.returncode, tail=tail, I1=x['I1']['pass_'], I2_letter=x['I2_pass'], I2=bool(raw_ok and lists_ok and so['pass_']),
             I2_detail=dict(raw_n_over=sum(v['n_over'] for v in x['pred']['seeds'].values()), raw_max_abs=max(v['max_abs'] for v in x['pred']['seeds'].values()),
                            s=x['pred']['s'], s_over=so, list_off=x['list_off'], list_on=x['list_on']),
             I3=x['I3_pass'], I4=(idj['I4'].get('web') or {}).get('pass_'), arm=bool(x['d_arm_ok'] and x['base_c_ok']),
             health_d=x['health_d'], base_c=x['base_c'], fire=x['health'].get('fire'), T=x['T'])
    o['pass_'] = bool(all(o[k] for k in ('I1', 'I2', 'I3', 'I4', 'arm')))
    return o


def main():
    w = prep()
    res = dict(prop='PROP-129', kernel=B.KID, rules='experiments/evidence/p129d-web-check/rules_r4.json', working=str(w.relative_to(P)))
    res['W0'], res['W2'], res['W6'] = w0(), B.W8.w2(w), w6(w)
    res['W8'] = B.W131.w8(w, cells=B.w8_names())
    res['W8']['cells'] = B.w8_names()
    res['W9'], res['W10'], res['T'] = B.w9(w), B.w10(w), B.tsec(w)
    res['W9']['ref'] = 'p130g の Web (data/processed/p130/web/g/kroot)'
    res['T']['ref_secs_name'] = 'p130g の Web の visible (2422)'
    res['W3'] = w3(w)
    res['pass'] = {k: res[k]['pass_'] for k in ('W0', 'W2', 'W3', 'W6', 'W8', 'W9')}
    (EV / 'webcheck.json').write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str))
    print('[p129d webcheck]', json.dumps(res['pass']), 'I2_letter', res['W3']['I2_letter'], 'W10 sub_eq', res['W10']['sub_eq'],
          json.dumps(res['W10']['p129_lists_on']), 'T', json.dumps(res['T']), flush=True)
    return 0 if all(res['pass'].values()) else 1


if __name__ == '__main__':
    sys.exit(main())
