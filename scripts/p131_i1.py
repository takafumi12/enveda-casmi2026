"""PROP-131 段 1 の I1: 新 NB (casmi26-p131{d,g}) の smoke の /kaggle/working の出力 vs p128-smoke の保存物 (rules.json I1)。

比べる (線): eng_lists*.json・pc_lists*.json・p121/・p125/・p128/・submission*.csv・p085_inj.pkl・p086_*.json・p096_qz.npz を byte の hash で。
  .json は除く field (secs*・T・cache_info・metric_identity_cache・mem_gb・gpu) を再帰で外し、work の path の文字列を揃えてから比べる
  p059_health.json は assert 3 つの値 (n_fuse_mol・n_mol_fused_empty・n_cand・n_cand_key_none) だけ比べる (比較の件数は抜き取りで変わる)
記述 (線にしない): 他の *_health.json を同じ除き方で比べた差の key
出力: experiments/evidence/p131-smoke/i1.json (hash と差の key だけ、分子ごとの表は書かない)
補足 2 (rules_amend2.json、visible の 1 回目の I1 の結果を見た後): hash が違う file を解読して比べ直す (strict の pass_ も残す)
  .json は秒の別名 (TIME_RE) も外す / .jsonl は行の多重集合 / .pkl は読み込んだ object の等しさ (np・pd は値で、dict の key の順は問わない =
  分子の並列の完了順、list の順は問う) / .log は数字を伏せた行
  pass_v2 = 解読して全部同じ かつ p059 の assert 3 つ。終了コードは pass_v2 (strict は記述)
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p131_i1.py [lane ...]
"""
import glob, hashlib, json, os, pickle, re, sys
from pathlib import Path

WT = Path(__file__).resolve().parent.parent
P = (WT / 'data').resolve() / 'processed'
OLD, NEW = P / 'p128/smoke', P / 'p131/smoke'
EV = WT / 'experiments/evidence/p131-smoke'
LANES = ['visible_d', 'visible_g', 'jnp_c1', 'e180_400', 'mb32']
PATS = ['eng_lists*.json', 'pc_lists*.json', 'p121/**/*', 'p125/**/*', 'p128/**/*', 'submission*.csv', 'p085_inj.pkl', 'p086_*.json', 'p096_qz.npz']
P59_KEYS = ['n_fuse_mol', 'n_mol_fused_empty', 'n_cand', 'n_cand_key_none']


def drop(o, roots):
    if isinstance(o, dict):
        return {k: drop(v, roots) for k, v in o.items()
                if not (str(k).startswith('secs') or k == 'T' or 'cache_info' in str(k) or k in ('metric_identity_cache', 'mem_gb', 'gpu'))}
    if isinstance(o, list):
        return [drop(v, roots) for v in o]
    if isinstance(o, str):
        for r in roots:
            o = o.replace(r, '<WORK>')
        return o
    return o


TIME_RE = re.compile(r'secs|seconds|^t_(load|pred)$|_per_s$|^log_tail$')   # rules_amend2: 秒の別名 (p121 の meta・p125 の gl/ice の meta)


def drop2(o, roots):
    o = drop(o, roots)
    if isinstance(o, dict):
        return {k: drop2(v, roots) for k, v in o.items() if not TIME_RE.search(str(k))}
    if isinstance(o, list):
        return [drop2(v, roots) for v in o]
    return o


def deq(a, b, ordered=True):   # ordered=False: dict の key の順だけ問わない (list・tuple の順は問う = 候補の順位)
    import numpy as np, pandas as pd
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return (list(a) == list(b) if ordered else set(a) == set(b)) and all(deq(a[k], b[k], ordered) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(deq(x, y, ordered) for x, y in zip(a, b))
    if isinstance(a, np.ndarray):
        return a.shape == b.shape and a.dtype == b.dtype and np.array_equal(a, b, equal_nan=a.dtype.kind == 'f')
    if isinstance(a, (pd.DataFrame, pd.Series)):
        return a.equals(b)
    if isinstance(a, float) and a != a:
        return b != b
    return a == b


def decoded_same(po, pn, roots):
    """hash が違う file を解読して比べる (rules_amend2)。戻り値 (同じか, 読み方)"""
    if po.endswith('.json'):
        return deq(drop2(json.load(open(po)), roots), drop2(json.load(open(pn)), roots)), 'json-time2'
    if po.endswith('.jsonl'):
        f = lambda p: sorted(json.dumps(drop2(json.loads(l), roots), sort_keys=True, default=str) for l in open(p) if l.strip())
        return f(po) == f(pn), 'jsonl-multiset'
    if po.endswith('.pkl'):
        return deq(pickle.load(open(po, 'rb')), pickle.load(open(pn, 'rb')), ordered=False), 'pkl-object-dictorder-free'
    if po.endswith('.log'):
        f = lambda p: [re.sub(r'\d+(\.\d+)?', '#', l) for l in open(p, errors='replace').read().replace(*roots[:2]).splitlines()]
        return f(po) == f(pn), 'log-digits-masked'
    return False, 'bytes'


def fhash(p, roots):
    b = open(p, 'rb').read()
    if p.endswith('.json'):
        try:
            return hashlib.sha256(json.dumps(drop(json.loads(b), roots), sort_keys=True, default=str).encode()).hexdigest(), 'json'
        except ValueError:
            pass
    return hashlib.sha256(b).hexdigest(), 'bytes'


def files(w):
    out = set()
    for pat in PATS:
        for p in glob.glob(str(w / pat), recursive=True):
            if os.path.isfile(p):
                out.add(os.path.relpath(p, w))
    return out


def lane(L):
    wo, wn = OLD / L / 'kroot/kaggle/working', NEW / L / 'kroot/kaggle/working'
    roots = [str(OLD / L), str(NEW / L), os.path.realpath(OLD / L), os.path.realpath(NEW / L)]
    return pair(wo, wn, roots, L)


def pair(wo, wn, roots, L=''):
    """wo (旧) と wn (新) の /kaggle/working の出力を比べる (lane の本体。R4 では Web の旧 p128g と新 p131g に使う)"""
    assert wo.is_dir() and wn.is_dir(), (L, wo, wn)
    fo, fn = files(wo), files(wn)
    assert len(fo) >= 5, ('比べる file が少ない (読み込みの失敗)', L, len(fo))
    diff, same, kinds = [], 0, {}
    for f in sorted(fo | fn):
        if f not in fo or f not in fn:
            diff.append(dict(f=f, why='片方に無い', old=f in fo, new=f in fn)); continue
        ho, k = fhash(str(wo / f), roots); hn, _ = fhash(str(wn / f), roots)
        kinds[k] = kinds.get(k, 0) + 1
        if ho == hn:
            same += 1
        else:
            ok2, how = decoded_same(str(wo / f), str(wn / f), roots)
            diff.append(dict(f=f, why='hash', old=ho[:12], new=hn[:12], decoded_same=ok2, how=how))
    po, pn = json.load(open(wo / 'p059_health.json')), json.load(open(wn / 'p059_health.json'))
    p59 = {k: (po.get(k), pn.get(k)) for k in P59_KEYS}
    p59_ok = all(a == b for a, b in p59.values()) and pn.get('sampled') is not None
    desc = {}
    for p in sorted(glob.glob(str(wo / '*_health.json'))):
        b = os.path.basename(p)
        if b in ('p059_health.json', 'p131_health.json') or not (wn / b).exists():
            continue
        a, c = drop(json.load(open(p)), roots), drop(json.load(open(wn / b)), roots)
        if a != c:
            desc[b] = sorted(k for k in set(a) | set(c) if a.get(k) != c.get(k))[:20] if isinstance(a, dict) and isinstance(c, dict) else 'type'
    h131 = json.load(open(wn / 'p131_health.json')) if (wn / 'p131_health.json').exists() else {}
    return dict(n_files=len(fo | fn), same=same, kinds=kinds, diff=diff[:30], n_diff=len(diff), p059=p59, p059_ok=p59_ok,
                pass_=len(diff) == 0 and p59_ok, pass_v2=all(d.get('decoded_same') for d in diff) and p59_ok, health_diff_desc=desc,
                p131=dict(mode=h131.get('mode'), bad=h131.get('bad'), recheck=h131.get('recheck'), prefetch={k: (h131.get('prefetch') or {}).get(k)
                          for k in ('mode', 'reason', 'n_tasks', 'n_serial', 'secs_pool', 'secs_serial', 'eff', 'maxrss_kb')}))


def main():
    lanes = sys.argv[1:] or LANES
    res = {L: lane(L) for L in lanes}
    out = dict(lanes=res, I1_pass=all(v['pass_'] for v in res.values()), I1_pass_v2=all(v['pass_v2'] for v in res.values()), n_lanes=len(res))
    EV.mkdir(parents=True, exist_ok=True)
    prev = json.load(open(EV / 'i1.json')) if (EV / 'i1.json').exists() and sys.argv[1:] else {'lanes': {}}
    prev['lanes'].update(res)
    prev.update(I1_pass=all(v['pass_'] for v in prev['lanes'].values()), I1_pass_v2=all(v.get('pass_v2') for v in prev['lanes'].values()),
                n_lanes=len(prev['lanes']))
    json.dump(prev, open(EV / 'i1.json', 'w'), indent=1, ensure_ascii=False)
    for L, v in res.items():
        print(L, 'strict', 'pass' if v['pass_'] else 'FAIL', 'v2', 'pass' if v['pass_v2'] else 'FAIL', v['same'], '/', v['n_files'],
              [(d['f'], d.get('how'), d.get('decoded_same')) for d in v['diff']][:8], v['p059'], v['p131']['mode'])
    print('I1_pass (strict)', out['I1_pass'], 'I1_pass_v2', out['I1_pass_v2'])
    return 0 if out['I1_pass_v2'] else 1


if __name__ == '__main__':
    sys.exit(main())
