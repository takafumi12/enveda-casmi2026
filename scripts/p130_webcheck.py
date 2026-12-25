"""PROP-130 p130-web-check: Web の GPU 版 casmi26-p130g-src (版 2) の visible の出力に W0〜W9・T を掛ける。
線は experiments/evidence/p130-web-check/rules_r4.json (Web の出力の値を読む前に固定、e60766f3)。
  W0・W2・W4 (strict)・W6 : p128_webcheck の関数を p130 の path に向けて呼ぶ (p131_webcheck と同じ束縛し直し)
  W4v2・W8               : p131_webcheck.v2・w8 (手元の lane = p130/smoke、e1 の先回し / loop の手元の秒は p131-smoke の t_smoke.json)
  W1・W3                 : p128_identity.web_main を p130_identity の重み (δ_J の 8 本) と MANIFEST の sha に束縛し直して回す
  W9                     : smoke_answer_match.py で (main) 手元の smoke の p130 visible_g vs Web の p130g、(pair_web) Web の p131g vs Web の p130g
                           (重みの列・list・submission を外す)。既定の線 W′
入力: data/processed/p130/web/g/{kroot,pull,status.txt} (git 外)、p130/smoke/<lane>、Web の δ+守り data/processed/p131/web/g/kroot
出力: experiments/evidence/p130-web-check/webcheck_g.json・identity/identity_web_summary.json・match_main.json・match_pair_web.json (数だけ)
usage: CASMI_MAX_WORKERS=4 scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p130_webcheck.py
"""
import json, os, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WT = HERE.parent
sys.path[:0] = [str(HERE), str(WT / 'src')]
P = (WT / 'data').resolve() / 'processed'
EV = WT / 'experiments/evidence/p130-web-check'
os.environ['P128_ID_WEB'] = str(P / 'p130/web')          # p128_identity の import の前に (sub_check の子も同じ env を継ぐ)
os.environ['P128_ID_EVW'] = str(EV / 'identity')

import p131_webcheck as W131  # noqa: E402
import p128_webcheck as W8  # noqa: E402
import p125_webcheck as W125  # noqa: E402
import p130_identity as I130  # noqa: E402

SM = P / 'p130/smoke'
LOC = SM / 'visible_g/kroot/kaggle/working'
T_LANES = ['jnp_c1', 'e180_400']
W8.WEB, W8.SM, W8.LOC, W8.EV = P / 'p130/web', SM, LOC, EV
W8.KID = {'g': 'kanekotakafumi/casmi26-p130g-src'}
W8.NB_LOCAL = {'g': P / 'kaggle_push/casmi26-p130g-src/casmi26-p130g.ipynb'}
W8.NB_SHA8 = {'g': '19cb8a76'}
W8.T_LANES = T_LANES
W125.T_LANES = T_LANES
W131.SM, W131.LOC, W131.EV, W131.T_LANES = SM, LOC, EV, T_LANES
WEB_OLD = P / 'p131/web/g/kroot'   # Web の δ+守り (p131g)
WEIGHT_COLS = r'^(s|r|p_\d+|raw_\d+)$'


def jl(p):
    return json.load(open(p))


def identity():
    """W1・W3: p128_identity.web_main を δ_J の重み・casmi26-p130-c の MANIFEST に束縛し直して web_g だけ回す"""
    I = I130.I
    I.WEB = str(P / 'p130/web'); I.EVW = str(EV / 'identity')
    I.WEB_RUNS = {'web_d': 'd', 'web_g': 'g'}   # 既定のまま。web_g だけ回すので d と g の照合 (pair) の分岐には入らない (web_d は無い)
    I.MAN_SHA16 = jl(WT / 'experiments/evidence/p130-smoke/dataset.json')['manifest_sha'][:16]
    I.web_main(['web_g'])
    return jl(EV / 'identity/identity_web_summary.json')


def match(name, ref, new, extra):
    out = EV / f'match_{name}.json'
    cmd = [str(WT / '.venv/bin/python'), str(HERE / 'smoke_answer_match.py'), '--pair', name, str(ref), str(new), '--require', 'jitter', '--out', str(out), *extra]
    rc = subprocess.run(cmd).returncode
    assert rc in (0, 1), (name, '読み込みの失敗か比べる file 0 件', rc)
    o = jl(out)
    p = o['pairs'][name]
    fk = lambda kd: sorted(f for f, v in p.get('files', {}).items() if v['kind'] == kd)   # noqa: E731
    return dict(rc=rc, pass_=bool(o['pass_']), verdict=o['verdict'], n=p.get('n'), jitter_files=fk('jitter'), mismatch_files=fk('mismatch'),
                out=str(out.relative_to(WT)))


def main():
    k = 'g'
    w = W8.wroot(k)
    res = dict(prop='PROP-130', kernel=W8.KID[k], rules='experiments/evidence/p130-web-check/rules_r4.json', working=str(w.relative_to(P)))
    res['W0'], res['W2'], res['W6'], res['W4'] = W8.w0(k), W8.w2(w), W8.w6(k, w), W8.w4(k, w)
    res['W4']['local_visible_g_secs_e1'] = res['W4'].pop('local_visible_d_secs_e1')
    txt = ''.join(d for _, d in W131.log_events(W8.WEB / k / 'kroot'))
    res['W6']['p131_health_ok_in_log'] = '[p131] HEALTH_OK' in txt
    res['W6']['pass_'] = bool(res['W6']['pass_'] and res['W6']['p131_health_ok_in_log'] and res['W6']['n_traceback'] == 0)
    res['W8'] = W131.w8(w)
    res['W4v2'] = W131.v2(w, res['W4'])
    cw, co = jl(w / 'casmi_health.json'), jl(WEB_OLD / 'casmi_health.json')
    res['W4v2']['describe_visible_secs'] = dict(p130g=cw.get('secs'), p131g=co.get('secs'), ratio=round(cw['secs'] / co['secs'], 3))
    res['W9'] = dict(main=match('main', LOC, w, []),
                     pair_web=match('pair_web', WEB_OLD, w, ['--ignore-cols', WEIGHT_COLS, '--exclude', 'p128/lists.json', '--exclude', 'submission*.csv']))
    Ln, Lo = jl(w / 'p128/lists.json'), jl(WEB_OLD / 'p128/lists.json')
    res['W9']['describe_changed'] = {nm: dict(n_mol=len(Ln[nm]), changed=sum(1 for m in Ln[nm] if Ln[nm][m] != Lo[nm].get(m)),
                                              changed_top1=sum(1 for m in Ln[nm] if Ln[nm][m][:1] != (Lo[nm].get(m) or [])[:1])) for nm in ('on', 'off')}
    res['W9']['pass_'] = bool(res['W9']['main']['pass_'] and res['W9']['pair_web']['pass_'])
    idn = identity()
    res['W1_W3'] = idn['pass_']
    res['pass'] = {kk: bool(res[kk]['pass_']) for kk in ('W0', 'W2', 'W4', 'W4v2', 'W6', 'W8', 'W9')}
    res['pass']['W1_W3'] = bool(all(idn['pass_'].values()))
    EV.mkdir(parents=True, exist_ok=True)
    (EV / f'webcheck_{k}.json').write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str))
    print('[p130 webcheck]', json.dumps(res['pass']), 'T strict', res['W4']['max_h'], 'v2', res['W4v2']['max_h'], res['W4v2']['argmax'],
          res['W4v2']['reading'], 'visible', json.dumps(res['W4v2']['describe_visible_secs']), flush=True)


if __name__ == '__main__':
    main()
