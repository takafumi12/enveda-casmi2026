"""PROP-129 p129-web-check (R4): Web の GPU 版 casmi26-p129-src (版 2、visible 12 分子) の出力に W0・W2・W6・W8・W9・W10・T を掛ける。
線は experiments/evidence/p129-web-check/rules_r4.json (Web の kroot を取る前に固定、13a3d499)。W3 (I1〜I5) は p129_identity.py を
環境変数 P129_ID_SM・P129_ID_OUT で Web に向けて別に回し (--prep が run 名 web の dir を作る)、この script の後段で結果を読む。
W2・W8 は p128_webcheck.w2・p131_webcheck.w8 をそのまま呼ぶ。W9・W10 は main の scripts/smoke_answer_match.py (W′) を subprocess で。
入力: data/processed/p129/web/{kroot,pull,status.txt} (git 外)、手元 NB・p129/smoke/visible、Web の旧 data/processed/p131/web/g/kroot
出力: experiments/evidence/p129-web-check/webcheck.json (数だけ、分子 id は書かない)
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p129_webcheck.py [--prep]
"""
import argparse, hashlib, json, os, subprocess, sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
WT = HERE.parent
sys.path.insert(0, str(HERE))
import p128_webcheck as W8  # noqa: E402
import p131_webcheck as W131  # noqa: E402  (import で W8 の path を p131 に向けるが、w2・w8 は引数の w しか見ない)

P = (WT / 'data').resolve() / 'processed'
WEB = P / 'p129/web'
KROOT = WEB / 'kroot'
LOC = P / 'p129/smoke/visible/kroot/kaggle/working'
OLD_WEB = P / 'p131/web/g/kroot'
IDSM = P / 'p129/web_id'
EV = WT / 'experiments/evidence/p129-web-check'
KID = 'kanekotakafumi/casmi26-p129-src'
NB_LOCAL = P / 'kaggle_push/casmi26-p129-src/casmi26-p129.ipynb'
NB_SHA8 = '36653ad8'
MAN8 = '6f691fb5'
MATCH = Path('/path/to/enveda/scripts/smoke_answer_match.py')   # main の共通の器 (e96e08d8 の W′)
OLD_WEB_SECS = 2474    # p131g の Web の visible (casmi_health.secs)
T_SMOKE_V2, WEB_GAP_H, LINE_H = 6.325, 0.223, 8.5


def jl(p):
    return json.load(open(p))


def sha256(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def wroot():
    hits = sorted(KROOT.rglob('p129_health.json'))
    assert len(hits) == 1, ('Web の p129_health.json が 1 つでない', hits)
    return hits[0].parent


def prep():
    """p129_identity が読む形 (SM/web/kroot/kaggle/working と run.json) を Web の working へのリンクで作る"""
    w = wroot()
    d = IDSM / 'web' / 'kroot' / 'kaggle'
    d.mkdir(parents=True, exist_ok=True)
    ln = d / 'working'
    if ln.is_symlink() or ln.exists():
        assert ln.resolve() == w.resolve(), ('web_id のリンク先が違う', ln.resolve(), w)
    else:
        ln.symlink_to(w.resolve())
    ch = jl(w / 'casmi_health.json')
    (IDSM / 'web' / 'run.json').write_text(json.dumps(dict(ok=True, error='', secs=ch.get('secs'), soft_fail=[], note='Web casmi26-p129-src 版 2 (kernels output)'), ensure_ascii=False))
    print('[p129 webcheck prep]', ln, '->', w, flush=True)


def w0():
    o = dict(kernel=KID, status=(WEB / 'status.txt').read_text().strip() if (WEB / 'status.txt').is_file() else None)
    pulled = sorted((WEB / 'pull').glob('*.ipynb'))
    assert pulled, 'kernels pull の NB が無い'
    a, b = jl(pulled[0])['cells'], jl(NB_LOCAL)['cells']
    src = lambda c: ''.join(c['source']) if isinstance(c['source'], list) else c['source']   # noqa: E731
    ne = [i for i, (x, y) in enumerate(zip(a, b)) if src(x) != src(y) or x['cell_type'] != y['cell_type']]
    o.update(n_cells_web=len(a), n_cells_local=len(b), cells_differ=ne[:10], local_nb_sha=sha256(NB_LOCAL)[:8])
    meta = jl(WEB / 'pull/kernel-metadata.json')
    o['meta'] = {kk: meta.get(kk) for kk in ('enable_gpu', 'enable_internet', 'dataset_sources', 'competition_sources', 'is_private')}
    o['pass_'] = bool(len(a) == len(b) and not ne and 'COMPLETE' in (o['status'] or '') and o['local_nb_sha'] == NB_SHA8
                      and meta.get('enable_internet') in (False, 'false') and 'kanekotakafumi/casmi26-p129-c' in (meta.get('dataset_sources') or []))
    return o


def w6(w):
    h9, h8 = jl(w / 'p129_health.json'), jl(w / 'p128_health.json')
    txt = ''
    logs = list(KROOT.rglob('*.log'))
    for p in logs:
        try:
            txt += ''.join(x.get('data', '') for x in json.load(open(p)))
        except Exception:
            txt += p.read_text(errors='replace')
    o = dict(p129={k: h9.get(k) for k in ('bad', 'hidden', 'arm', 'sub', 'man_sha', 'n_models', 'n_feats', 'secs_c129', 'used', 'fire', 'vs_p128_on', 'theta_on')},
             p128={k: h8.get(k) for k in ('bad', 'hidden', 'sub', 'guard')}, log_files=[p.name for p in logs],
             ok_in_log={t: f'[{t}] HEALTH_OK' in txt for t in ('p128', 'p129', 'p131')}, n_traceback=txt.count('Traceback'))
    o['pass_'] = bool(h9.get('bad') == [] and h9.get('hidden') is False and h9.get('arm') == 'lr' and h9.get('sub') == 'on'
                      and str(h9.get('man_sha', '')).startswith(MAN8) and h9.get('n_models') == 8 and h9.get('n_feats') == 160
                      and h9.get('secs_c129') is not None and float(h9['secs_c129']) <= 60 and h8.get('bad') == [] and h8.get('hidden') is False
                      and logs and all(o['ok_in_log'].values()) and o['n_traceback'] == 0)
    return o


def w8_names():
    """W8 の呼び出し数の cell 名: p131_webcheck.w8 は p131g の名 (nb22・nb35・nb37・nb49) を固定で持つ。p129 の NB は P129 の load のセルが
    1 つ前に入るので 1 ずつずれる。名は NB を作るときに記録した make_nb.json の p131.names (Web の値を見る前の物) から取る"""
    nm = jl(WT / 'experiments/evidence/p129-smoke/make_nb.json')
    nm = next(v['names'] for v in nm.values() if isinstance(v, dict) and 'names' in v and 'e1' in v.get('names', {}))
    return {'nb22': nm['e1'], 'nb35': nm['m35'], 'nb37': nm['m37'], 'nb49': nm['add']}


def w8p(w):
    """p131_webcheck.w8 を p129 の cell 名で (health の stats の key を p131g の名に読み替えて同じ関数に渡す)"""
    import tempfile, shutil
    mp = w8_names()
    inv = {v: k for k, v in mp.items()}
    h = jl(w / 'p131_health.json')
    h['stats'] = {f: {inv.get(c, c + '_p129'): v for c, v in d.items()} for f, d in h['stats'].items()}
    td = Path(tempfile.mkdtemp())
    try:
        (td / 'p131_health.json').write_text(json.dumps(h))
        o = W131.w8(td)
    finally:
        shutil.rmtree(td)
    o['name_map'] = mp
    return o


def match(name, ref, new, extra, out):
    cmd = [sys.executable, str(MATCH), '--pair', name, str(ref), str(new), '--out', str(out), *extra]
    r = subprocess.run(cmd, capture_output=True, text=True)
    j = jl(out) if out.is_file() else None
    return dict(rc=r.returncode, cmd_extra=extra, stdout_tail=r.stdout.strip().splitlines()[-3:], result=j)


def w9(w):
    out = EV / 'w9_web_pair.json'
    r = match('web_p129_vs_p131g', OLD_WEB, w, ['--exclude', 'submission*.csv', '--exclude', 'p125/gl_add/*.meta.json', '--exclude', 'p125/ice_add/*.meta.json'], out)
    r['pass_'] = r['rc'] == 0
    r.pop('result', None)
    return r


def lists_cmp(a, b):
    A, B = jl(a), jl(b)
    A = A.get('on', A) if isinstance(A, dict) and 'on' in A else A
    B = B.get('on', B) if isinstance(B, dict) and 'on' in B else B
    ks = set(A) | set(B)
    return dict(n=len(ks), same=sum(1 for k in ks if A.get(k) == B.get(k)), top1_same=sum(1 for k in ks if (A.get(k) or [None])[0] == (B.get(k) or [None])[0]),
                keys_eq=set(A) == set(B))


def w10(w):
    import pandas as pd
    sa, sb = pd.read_csv(LOC / 'submission.csv'), pd.read_csv(w / 'submission.csv')
    o = dict(sub_rows=(len(sa), len(sb)), sub_eq=bool(sa.equals(sb)), p129_lists_on=lists_cmp(LOC / 'p129/lists.json', w / 'p129/lists.json'))
    o['upstream_ulp4'] = match('local_visible_vs_web', LOC, w, ['--ulp', '4', '--pat', 'p129/*'], EV / 'w10_local_pair.json')
    o['upstream_ulp4'].pop('result', None)
    return o


def tsec(w):
    ch = jl(w / 'casmi_health.json')
    d = float(ch['secs']) - OLD_WEB_SECS
    T = T_SMOKE_V2 + WEB_GAP_H + max(d, 0.0) * 400 / 12 / 3600
    return dict(web_visible_secs=ch['secs'], p131g_web_visible_secs=OLD_WEB_SECS, diff_secs=d, T_est_h=round(T, 3), line_h=LINE_H, within=T <= LINE_H)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--prep', action='store_true')
    a = ap.parse_args()
    if a.prep:
        return prep()
    w = wroot()
    res = dict(prop='PROP-129', kernel=KID, rules='experiments/evidence/p129-web-check/rules_r4.json', working=str(w.relative_to(P)))
    res['W0'], res['W2'], res['W6'] = w0(), W8.w2(w), w6(w)
    res['W8_p131names'] = W131.w8(w)          # 線の文字どおり (p131g の cell 名) = 名のずれで 0 が出る、記述
    res['W8'] = w8p(w)
    res['W9'], res['W10'], res['T'] = w9(w), w10(w), tsec(w)
    idp = EV / 'identity/identity.json'
    if idp.is_file():
        idj = jl(idp)
        r = idj['runs']['web']
        res['W3'] = dict(I1=r['I1']['pass_'], I2=r['I2_pass'], I3=r['I3_pass'], I4=(idj['I4'].get('web') or {}).get('pass_'), I5=r['I5']['pass_'],
                         T=r['T'], health=r.get('health', {}).get('fire'))
        res['W3']['pass_'] = bool(all(res['W3'][k] for k in ('I1', 'I2', 'I3', 'I4', 'I5')))
    else:
        res['W3'] = dict(pass_=None, note='identity/identity.json が無い (p129_identity を先に回す)')
    res['pass'] = {k: res[k]['pass_'] for k in ('W0', 'W2', 'W3', 'W6', 'W8', 'W9')}
    EV.mkdir(parents=True, exist_ok=True)
    (EV / 'webcheck.json').write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str))
    print('[p129 webcheck]', json.dumps(res['pass']), 'W10 sub_eq', res['W10']['sub_eq'], json.dumps(res['W10']['p129_lists_on']), 'T', json.dumps(res['T']), flush=True)


if __name__ == '__main__':
    main()
