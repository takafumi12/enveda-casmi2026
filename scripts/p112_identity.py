"""PROP-112 段 3 の identity の判定 (§2 段 3・§3.3): v5 の NB × own v2・assets v3 の smoke の出力が「v4 NB + 9c′」の本走 (段 1) と一致するか。
  (a) identity: mb32・e180_400・jnp_c1 の submission.csv が段 1 の data/processed/p112/runs/9c/<lane> と全分子で文字列一致
      (一致しない分子があれば casmi.metric の key の 25 本の列で比べ直す)。run は usable (cell 31・32 まで + submission.csv) で、
      止まった assert の文言が参照の run と同じ (cell 33 の ICE の被覆の assert は panel の性質で、段 1 と同じ扱い)
  (b) LOADED (jnp_c1・visible): p102p_loaded.json の bad = []、ranker の path の sha = 9c′、外した第三者の重み 9 本の名前が 0、
      I4 の記録あり、log に 9c′ の sha と [p104c] の「removed weights left []」・V3MOD True・v4b MANIFEST files 59
  (c) 故障注入 (fault): cell 9 の定数が v4 のままの NB × 新しい own で code cell 9 の [p102p] assert が発火して止まる
  (d) visible: 全セル ok、時間を記録 (記述: v4 の可視の出力 p103/s3/psmoke/visible との差の分子数)
出力: experiments/evidence/p112-smoke/identity.json
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p112_identity.py
"""
import json, re, sys
from pathlib import Path

import pandas as pd

WT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WT / 'src'))
from casmi.metric import metric_key, rdkit_version_ok  # noqa: E402

P = (WT / 'data').resolve() / 'processed'
SM = P / 'p112/smoke'
REF = {l: P / 'p112/runs/9c' / l for l in ('mb32', 'e180_400', 'jnp_c1')}
SHA9C = '87fcb3e39e7d6585854e75cb629f4623ddd889d38e190d5b030b35d96c78ee4f'
REMOVED_NAMES = ('fpnet_full1.pt', 'fe_A.pt', 'fe_B.pt', 'fe_D.pt', 'ranker_v4b.pkl', 'casmi26-v3-models/fpnet_0.pt',
                 'casmi26-v3-models/fpnet_1.pt', 'casmi26-v3-models/ranker_0.pkl', 'casmi26-v4b-models/fpnet_0.pt')
EV = WT / 'experiments/evidence/p112-smoke'


def sub(d):
    f = d / 'kroot/kaggle/working/submission.csv'
    assert f.is_file() and f.stat().st_size > 0, f
    s = pd.read_csv(f, dtype=str)
    assert list(s.columns) == ['molecule_id', 'smiles'] and len(s) > 0 and s.molecule_id.is_unique, f
    return dict(zip(s.molecule_id, s.smiles))


def keys(smi):
    return [metric_key(x) for x in str(smi).split(';')]


def usable(run, d):
    return {31, 32} <= {c['i'] for c in run['cells']} and (d / 'kroot/kaggle/working/submission.csv').is_file()


def loaded(d, log):
    L = json.load(open(d / 'kroot/kaggle/working/p102p_loaded.json'))
    paths = list(L.get('main', {})) + list(L.get('runner', {}))
    rk = {p: h for p, h in L.get('main', {}).items() if p.endswith('casmi26-p103-own/p103_p2nodv_s11.pkl')}
    m = re.findall(r"\[p104c\] removed weights left (\[.*?\]) \| V3MOD (\S+) (True|False) \| v4b MANIFEST files (\d+)", log)
    r = dict(bad=L.get('bad'), n_main=L.get('n_main'), n_runner=L.get('n_runner'), ranker=rk, i4=bool(L.get('p103_i4')),
             removed=[x for x in paths if any(x.endswith(n) for n in REMOVED_NAMES)], sha9c_in_log=log.count(SHA9C),
             p104c_line=m[-1] if m else None)
    r['pass'] = (r['bad'] == [] and r['i4'] and not r['removed'] and r['sha9c_in_log'] > 0 and bool(m)
                 and m[-1][0] == '[]' and m[-1][2] == 'True' and m[-1][3] == '59'
                 and (not rk or all(str(h).startswith(SHA9C[:16]) for h in rk.values())))
    return r


def main():
    assert rdkit_version_ok()
    res, ok = {}, True
    for p, ref in REF.items():
        d = SM / p
        run, rr = json.load(open(d / 'run.json')), json.load(open(ref / 'run.json'))
        log = (d / 'run.log').read_text(errors='replace') if (d / 'run.log').is_file() else ''
        r = dict(secs=round(run.get('secs', 0)), usable=usable(run, d), error=(run.get('error') or '')[:300],
                 same_error_as_ref=(run.get('error') or '') == (rr.get('error') or ''), soft_fail=[x['i'] for x in run.get('soft_fail', [])])
        a, b = sub(d), sub(ref)
        r['n_mol'], r['n_ref'], r['same_ids'] = len(a), len(b), sorted(a) == sorted(b)
        diff = [m for m in b if a.get(m) != b[m]]
        r['str_diff'] = len(diff)
        r['key_diff'] = sum(keys(a.get(m, '')) != keys(b[m]) for m in diff)
        r['key_top1_diff'] = sum(keys(a.get(m, ''))[:1] != keys(b[m])[:1] for m in diff)
        good = r['usable'] and r['same_error_as_ref'] and r['same_ids'] and r['str_diff'] == 0
        if p == 'jnp_c1':
            r['loaded'] = loaded(d, log)
            good = good and r['loaded']['pass']
        r['pass'] = bool(good)
        ok = ok and good
        res[p] = r
        print(p, json.dumps(r, ensure_ascii=False, default=str)[:900], flush=True)
    d = SM / 'visible'
    run = json.load(open(d / 'run.json'))
    log = (d / 'run.log').read_text(errors='replace') if (d / 'run.log').is_file() else ''
    a, b = sub(d), sub(P / 'p103/s3/psmoke/visible')
    v = dict(ok=run['ok'], secs=round(run.get('secs', 0)), n_mol=len(a), error=(run.get('error') or '')[:300],
             desc_str_diff_vs_v4_visible=sum(a.get(m) != b[m] for m in b), desc_top1_diff_vs_v4=sum(keys(a.get(m, ''))[:1] != keys(b[m])[:1] for m in b),
             loaded=loaded(d, log))
    v['pass'] = bool(run['ok'] and v['loaded']['pass'] and len(a) == len(b))
    res['visible'] = v
    print('visible', json.dumps(v, ensure_ascii=False, default=str)[:900], flush=True)
    ok = ok and v['pass']
    f = json.load(open(SM / 'fault/run.json'))
    err = f.get('error') or ''
    fired = f['ok'] is False and '[p102p]' in err and max([c['i'] for c in f.get('cells', [])] or [0]) <= 15
    res['fault'] = dict(fired=bool(fired), error=err[:300], n_cells=len(f.get('cells', [])))
    print('fault', res['fault'], flush=True)
    ok = ok and fired
    res['verdict'] = 'pass' if ok else 'fail'
    EV.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(EV / 'identity.json', 'w'), indent=1, ensure_ascii=False, default=str)
    print('[p112 identity] verdict', res['verdict'], flush=True)
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
