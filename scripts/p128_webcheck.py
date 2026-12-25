"""PROP-128 p128-web-check (R4) の W0・W2・W4・W6 (B2・G0・G3・E1・m5・kernel は p128_identity.py --web)。
線は experiments/evidence/p128-web-check/rules_r4.json (Web の出力を取る前に固定、5e52565)。
  W0 版 (pull の NB のセル = 手元の NB) / W2 lightgbm / W4 T (PROP-125 W4 の式を p128 の手元の lane で + e1 の注入 + C128) / W6 健全性と log
入力: data/processed/p128/web/<d|g>/{kroot,pull,status.txt} (git 外)
出力: experiments/evidence/p128-web-check/webcheck_<d|g>.json (数だけ)
usage: scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p128_webcheck.py {d|g}
"""
import argparse, hashlib, json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WT = HERE.parent
P = (WT / 'data').resolve() / 'processed'
WEB = P / 'p128/web'
SM = P / 'p128/smoke'
LOC = SM / 'visible_d/kroot/kaggle/working'
EV = WT / 'experiments/evidence/p128-web-check'
KID = {'d': 'kanekotakafumi/casmi26-p128d-src', 'g': 'kanekotakafumi/casmi26-p128g-src'}
NB_LOCAL = {k: P / f'kaggle_push/casmi26-p128{k}-src/casmi26-p128{k}.ipynb' for k in KID}
NB_SHA8 = {'d': '4c826495', 'g': 'f5b423ec'}
SUB = {'d': 'off', 'g': 'on'}
LGB_OK = '4.6.0'
N_HID = 400
T_LANES = ['e180_400', 'jnp_c1', 'rest_0', 'rest_1', 'rest_2']


def jl(p):
    return json.load(open(p))


def sha256(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def wroot(k):
    hits = sorted(Path(WEB / k / 'kroot').rglob('p128_health.json'))
    assert len(hits) == 1, ('Web の p128_health.json が 1 つでない', k, hits)
    return hits[0].parent


def w0(k):
    o = dict(kernel=KID[k], status=(WEB / k / 'status.txt').read_text().strip() if (WEB / k / 'status.txt').is_file() else None,
             version='版 2 の見込み (v1 = CPU push の GPU ガードで ERROR、版の番号は API で取れない、要確認)')
    pulled = sorted((WEB / k / 'pull').glob('*.ipynb'))
    assert pulled, ('kernels pull の NB が無い', k)
    a, b = jl(pulled[0])['cells'], jl(NB_LOCAL[k])['cells']
    src = lambda c: ''.join(c['source']) if isinstance(c['source'], list) else c['source']   # noqa: E731
    ne = [i for i, (x, y) in enumerate(zip(a, b)) if src(x) != src(y) or x['cell_type'] != y['cell_type']]
    o.update(n_cells_web=len(a), n_cells_local=len(b), cells_differ=ne[:10], local_nb_sha=sha256(NB_LOCAL[k])[:8])
    meta = jl(WEB / k / 'pull/kernel-metadata.json')
    o['meta'] = {kk: meta.get(kk) for kk in ('enable_gpu', 'enable_internet', 'dataset_sources', 'competition_sources', 'is_private')}
    o['pass_'] = bool(len(a) == len(b) and not ne and 'COMPLETE' in (o['status'] or '') and o['local_nb_sha'] == NB_SHA8[k]
                      and meta.get('enable_internet') in (False, 'false') and len(meta.get('dataset_sources') or []) == 7)
    return o


def w2(w):
    h, h121 = jl(w / 'p125_health.json'), jl(w / 'p121_health.json')
    child = h121.get('child') or {}
    o = dict(web_p125=h.get('lightgbm'), web_a_child=child.get('lightgbm'), rdkit_child=child.get('rdkit'))
    o['pass_'] = bool(o['web_p125'] == LGB_OK and o['web_a_child'] == LGB_OK)
    return o


def w4(k, w):
    sys.path.insert(0, str(HERE))
    import p125_webcheck as W125
    W125.SM, W125.LOC = SM, LOC   # 式は PROP-125 W4 のまま、手元の lane を p128 の smoke に
    h, h121 = jl(w / 'p125_health.json'), jl(w / 'p121_health.json')
    b, _ = W125.w4w5(h, h121, k)
    h8w, h8l = jl(w / 'p128_health.json'), jl(LOC / 'p128_health.json')
    r_e1 = float(h8w['secs_e1']) / float(h8l['secs_e1'])
    k2 = float(b['k_cpu_used'])
    k_e1 = max(r_e1, max(b['t4_web'].values()), k2)
    lanes = {}
    for L in T_LANES:
        x = SM / L / 'kroot/kaggle/working'
        h8, h5 = jl(x / 'p128_health.json'), jl(x / 'p125_health.json')
        sc = N_HID / int(h5['n_te'])
        e1_s = float(h8['secs_e1']) * sc * k_e1
        c_s = float(h8['secs_c128']) * sc * k2
        t125 = b['lanes'][L]['T_h']
        lanes[L] = dict(T125_h=t125, e1_h=round(e1_s / 3600, 3), c128_h=round(c_s / 3600, 4), T_h=round(t125 + (e1_s + c_s) / 3600, 3),
                        local_secs_e1=h8['secs_e1'], n_te=int(h5['n_te']))
    Tm = max(v['T_h'] for v in lanes.values())
    o = dict(k_e1=round(k_e1, 3), r_e1_web_over_local=round(r_e1, 3), web_secs_e1=h8w['secs_e1'], local_visible_d_secs_e1=h8l['secs_e1'],
             web_secs_c128=h8w.get('secs_c128'), k_cpu_used=k2, t4_web=b['t4_web'], k_tp=b['k_tp'], k_c=b['k_c'], web_tp=b['web_tp'],
             web_p125_secs=b['web_p125_secs'], lanes=lanes, max_h=Tm, argmax=max(lanes, key=lambda L: lanes[L]['T_h']),
             margin_to_9h=round(9 - Tm, 3), line_h=7.5, report_h=8.5,
             reading='pass' if Tm <= 7.5 else ('report' if Tm <= 8.5 else 'fail'))
    o['pass_'] = Tm <= 7.5
    return o


def w6(k, w):
    h = jl(w / 'p128_health.json')
    logs = [p for p in Path(WEB / k / 'kroot').rglob('*.log')]
    txt = ''
    for p in logs:
        try:
            txt += ''.join(x.get('data', '') for x in json.load(open(p)))
        except Exception:
            txt += p.read_text(errors='replace')
    ch = jl(w / 'casmi_health.json') if (w / 'casmi_health.json').is_file() else {}
    o = dict(bad=h.get('bad'), hidden=h.get('hidden'), sub=h.get('sub'), guard=h.get('guard'), theta_on=h.get('theta_on'),
             e1_mols=h['e1']['mols'], e1_ok=h['e1']['ok_mols'], e1_err=h['e1']['err'], log_files=[p.name for p in logs],
             health_ok_in_log='[p128] HEALTH_OK' in txt if logs else None, n_traceback=txt.count('Traceback') if logs else None,
             gpu=ch.get('gpu'), n_errors=ch.get('n_errors'), visible_secs=ch.get('secs'))
    o['pass_'] = bool(o['bad'] == [] and o['hidden'] is False and o['sub'] == SUB[k] and o['e1_ok'] > 0
                      and (not logs or (o['health_ok_in_log'] and o['n_traceback'] == 0)))
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('which', choices=['d', 'g'])
    k = ap.parse_args().which
    w = wroot(k)
    res = dict(prop='PROP-128', kernel=KID[k], rules='experiments/evidence/p128-web-check/rules_r4.json', working=str(w.relative_to(P)))
    res['W0'], res['W2'], res['W6'], res['W4'] = w0(k), w2(w), w6(k, w), w4(k, w)
    res['pass'] = {kk: bool(res[kk]['pass_']) for kk in ('W0', 'W2', 'W4', 'W6')}
    EV.mkdir(parents=True, exist_ok=True)
    (EV / f'webcheck_{k}.json').write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str))
    print('[p128 webcheck]', k, json.dumps(res['pass']), 'T', res['W4']['max_h'], res['W4']['argmax'], res['W4']['reading'], flush=True)


if __name__ == '__main__':
    main()
