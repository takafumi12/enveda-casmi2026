"""PROP-131 p131-web-check (R4): Web の GPU 版 casmi26-p131g-src の visible の出力に W0〜W6・W8 (p131_health)・W9 (Web の旧 p128g との答えの file) と
T (strict・v2) を掛ける。線は experiments/evidence/p131-web-check/rules_r4.json (Web の出力の値を読む前に固定、24c76769)。
W0・W2・W4 (strict)・W6 は p128_webcheck の関数を p131 の path に向けて呼ぶ。W1・W3 (B2・G0・G3・E1・m5) は p128_identity --web を
環境変数 P128_ID_WEB・P128_ID_EVW で p131 に向けて別に回す (この script の後に --identity で結果を読む)。
入力: data/processed/p131/web/g/{kroot,pull,status.txt} (git 外)、手元 p131/smoke/<lane>、Web の旧 data/processed/p128/web/g/kroot
出力: experiments/evidence/p131-web-check/webcheck_g.json (数だけ)
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p131_webcheck.py
"""
import json, os, re, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WT = HERE.parent
sys.path.insert(0, str(HERE))
import p128_webcheck as W8  # noqa: E402
import p125_webcheck as W125  # noqa: E402
import p131_i1 as I1  # noqa: E402
from p131_i1_cond import is_ans  # noqa: E402

P = W8.P
EV = WT / 'experiments/evidence/p131-web-check'
SM = P / 'p131/smoke'
LOC = SM / 'visible_g/kroot/kaggle/working'
T_LANES = ['jnp_c1', 'e180_400']
W8.WEB, W8.SM, W8.LOC, W8.EV = P / 'p131/web', SM, LOC, EV
W8.KID = {'g': 'kanekotakafumi/casmi26-p131g-src'}
W8.NB_LOCAL = {'g': P / 'kaggle_push/casmi26-p131g-src/casmi26-p131g.ipynb'}
W8.NB_SHA8 = {'g': '6c7e9d30'}
W8.T_LANES = T_LANES
W125.T_LANES = T_LANES
OLD_WEB = P / 'p128/web/g/kroot'
NB17_HEAD = '# all molecules -> base lists'


def jl(p):
    return json.load(open(p))


W8_CELLS = dict(nb22='nb22', nb35='nb35', nb37='nb37', nb49='nb49')   # p131g の cell 名。NB の cell がずれた施策は cells= で渡す (11-06、p129 で名が 1 つずれた)


def w8(w, cells=None):
    """cells: {p131g の名: その施策の NB の名}。既定は p131g そのまま。名がずれると呼び出し数 0 で不通過になる (配線切れと区別できないので読み替えは明示で)"""
    c_ = {**W8_CELLS, **(cells or {})}
    h = jl(w / 'p131_health.json')
    pf, st = h['prefetch'], h['stats']
    calls = lambda f, c: (st.get(f, {}).get(c_[c]) or {}).get('calls', 0)   # noqa: E731
    need = dict(sk_nb22=calls('score_key', 'nb22'), sk_nb35=calls('score_key', 'nb35'), sk_nb37=calls('score_key', 'nb37'),
                cn_nb35=calls('canonicalize_smiles_to_ik14', 'nb35'), cn_nb49=calls('canonicalize_smiles_to_ik14', 'nb49'),
                nb37_hit=(st['score_key'].get(c_['nb37']) or {}).get('hit', 0))
    o = dict(mode=h['mode'], prefetch_mode=pf['mode'], reason=pf.get('reason'), n_serial=pf['n_serial'], n_tasks=pf['n_tasks'], recheck=h['recheck'],
             bad=h['bad'], rc=pf['rc'], n_heads=pf['n_heads'], eff=pf['eff'], secs_pool=pf['secs_pool'], secs_serial=pf['secs_serial'],
             deadline_s=pf['deadline_s'], canon_sha_eq=h['canon_sha'] == pf['canon_sha'], keys_sha=h['keys_sha'], need=need,
             memo_hit={f: {c: round(v['hit'] / v['calls'], 3) for c, v in d.items() if v['calls']} for f, d in st.items()},
             dict_n=h.get('dict_n'), secs_h=h.get('secs_h'), secs_prefetch=h.get('secs_prefetch'))
    o['pass_'] = bool(o['mode'] == 'pool' and o['prefetch_mode'] == 'pool' and o['n_serial'] == 0 and h['recheck']['n'] == 200
                      and h['recheck']['mis'] == 0 and o['bad'] == [] and all(r == 0 for r in o['rc']) and o['n_heads'] == 4
                      and o['canon_sha_eq'] and all(v > 0 for v in need.values()))
    return o


def v2(w, w4):
    """rules_r4 W4_T.v2: e1 を先回しと loop に分けて Web の比で、v5 の項から p131_smoke_t の v5_save_h を引く"""
    hw, hl = jl(w / 'p131_health.json')['prefetch'], jl(LOC / 'p131_health.json')['prefetch']
    ew, el = float(jl(w / 'p128_health.json')['secs_e1']), float(jl(LOC / 'p128_health.json')['secs_e1'])
    pw, pl = float(hw['secs_pool']) + float(hw['secs_serial']), float(hl['secs_pool']) + float(hl['secs_serial'])
    assert 0 < pw < ew and 0 < pl < el, ('先回しの秒が e1 の秒の外', pw, ew, pl, el)
    r_pool, r_loop = pw / pl, (ew - pw) / (el - pl)
    k_tp2 = max(r_pool, float(w4['k_tp']))
    k_e12 = max(r_loop, max(w4['t4_web'].values()), float(w4['k_cpu_used']))
    ts = jl(WT / 'experiments/evidence/p131-smoke/t_smoke.json')
    lanes = {}
    for L in T_LANES:
        s = w4['lanes'][L]
        x = SM / L / 'kroot/kaggle/working'
        h5 = jl(x / 'p125_health.json'); sc = W8.N_HID / int(h5['n_te'])
        e = ts['lanes'][L]['e1_local']
        e1v2 = (e['pool'] * k_tp2 + (e['cell'] - e['pool']) * k_e12) * sc / 3600
        sv = sum(ts['lanes'][L]['v5_save_h'].values())
        T = s['T_h'] - s['e1_h'] + e1v2 - sv
        lanes[L] = dict(T_strict=s['T_h'], e1_strict_h=s['e1_h'], e1_v2_h=round(e1v2, 3), v5_save_h=round(sv, 3), T_v2=round(T, 3),
                        T_v2_smoke=ts['lanes'][L]['T_v2'], T_strict_smoke=ts['lanes'][L]['T_strict'])
    Tm = max(v['T_v2'] for v in lanes.values())
    rd = 'pass_target' if Tm <= 7.0 else 'pass_line' if Tm <= 7.5 else 'report' if Tm <= 8.5 else 'commander'
    return dict(r_pool=round(r_pool, 3), r_loop=round(r_loop, 3), k_tp2=round(k_tp2, 3), k_e12=round(k_e12, 3), web=dict(pool=pw, e1=ew),
                local_visible_g=dict(pool=pl, e1=el), lanes=lanes, max_h=Tm, argmax=max(lanes, key=lambda L: lanes[L]['T_v2']),
                max_strict_h=max(v['T_strict'] for v in lanes.values()), margin_to_9h=round(9 - Tm, 3), reading=rd, pass_=Tm <= 7.5)


def w9(wn):
    roots = [str(OLD_WEB), str(wn), os.path.realpath(OLD_WEB), os.path.realpath(wn)]
    r = I1.pair(OLD_WEB, wn, roots, 'web_g')
    ans_diff = [d for d in r['diff'] if is_ans(d['f'])]
    o = dict(n_files=r['n_files'], same=r['same'], n_diff=r['n_diff'], diff=[{k: d.get(k) for k in ('f', 'why', 'decoded_same', 'how')} for d in r['diff']],
             ans_diff=[d['f'] for d in ans_diff], p059=r['p059'], p059_ok=r['p059_ok'], pass_strict=r['pass_'], pass_v2=r['pass_v2'])
    o['pass_'] = bool(not ans_diff and r['pass_v2'])
    return o


def log_events(kroot):
    out = []
    for p in sorted(Path(kroot).glob('*.log')):
        try:
            ev = json.load(open(p))
        except Exception:
            continue
        out += [(float(x.get('time', 0)), x.get('data', '')) for x in ev if isinstance(x, dict)]
    return sorted(out)


def nb17(kroot):
    """記述: nb17 (engine 1 の base list) の Web の秒を log の時刻で: 前のセルの末尾の行 'engine ready; ranker features' から
    nb17 の末尾の行 'N/N molecules Ms' まで (log の flush の時刻、行の中の経過秒 M も並べる)。区切れなければ None"""
    ev = log_events(kroot)
    a = next((i for i, (_, d) in enumerate(ev) if 'engine ready; ranker features' in d), None)
    if a is None:
        return dict(n_events=len(ev), nb17_s=None)
    rx = re.compile(r'(\d+)/(\d+) molecules (\d+)s')
    b = next((i for i in range(a + 1, len(ev)) if rx.search(ev[i][1])), None)
    if b is None:
        return dict(n_events=len(ev), nb17_s=None)
    m0 = re.search(r'boosters \d+ (\d+)s', ev[a][1]); m1 = rx.search(ev[b][1])
    return dict(n_events=len(ev), nb17_s=round(ev[b][0] - ev[a][0], 1), t_ready=ev[a][0], t_done=ev[b][0],
                inner_s=(int(m1.group(3)) - int(m0.group(1))) if m0 else None, n_mol=int(m1.group(2)), t_last=ev[-1][0])


def main():
    k = 'g'
    w = W8.wroot(k)
    res = dict(prop='PROP-131', kernel=W8.KID[k], rules='experiments/evidence/p131-web-check/rules_r4.json', working=str(w.relative_to(P)))
    res['W0'], res['W2'], res['W6'], res['W4'] = W8.w0(k), W8.w2(w), W8.w6(k, w), W8.w4(k, w)
    res['W4']['local_visible_g_secs_e1'] = res['W4'].pop('local_visible_d_secs_e1')   # p128 の名前のまま値は p131 の visible_g (LOC)
    txt = ''.join(d for _, d in log_events(W8.WEB / k / 'kroot'))
    res['W6']['p131_health_ok_in_log'] = '[p131] HEALTH_OK' in txt
    res['W6']['pass_'] = bool(res['W6']['pass_'] and res['W6']['p131_health_ok_in_log'] and res['W6']['n_traceback'] == 0)
    res['W8'] = w8(w)
    res['W4v2'] = v2(w, res['W4'])
    res['W9'] = w9(w)
    res['describe'] = dict(log_new=nb17(W8.WEB / k / 'kroot'), log_old=nb17(OLD_WEB))
    idp = EV / 'identity/identity_web_summary.json'
    res['W1_W3'] = jl(idp)['pass_'] if idp.is_file() else None
    res['pass'] = {kk: bool(res[kk]['pass_']) for kk in ('W0', 'W2', 'W4', 'W4v2', 'W6', 'W8', 'W9')}
    EV.mkdir(parents=True, exist_ok=True)
    (EV / f'webcheck_{k}.json').write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str))
    print('[p131 webcheck]', json.dumps(res['pass']), 'W1_W3', json.dumps(res['W1_W3']), 'T strict', res['W4']['max_h'], 'v2', res['W4v2']['max_h'],
          res['W4v2']['argmax'], res['W4v2']['reading'], flush=True)


if __name__ == '__main__':
    main()
