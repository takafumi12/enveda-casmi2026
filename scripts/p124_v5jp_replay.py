"""PROP-124 (C) v5_J−′: p114_replay をそのまま走らせる薄い wrapper (.venv_fwd = rdkit 2025.3.6)。先に p124_v5jp_spec を import する。
metric_identity の memo (prefill_mi) は lane の全腕で同じ universe (keys の表は lane で 1 枚) なので、lane ごとに 1 回だけ計算して
data/processed/p124/v5jp/mi_cache/<lane>.pkl に置き、他の腕はそれを読む (lane ごとの flock、値は p114_replay.prefill_mi と同じ式)。
usage: CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p124_v5jp_replay.py --spec v5jp_j_c1np_xf --arms promote_rel_x1.0 --tag t0
"""
import fcntl, os, pickle, sys, types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import p124_v5jp_spec as JP  # noqa: E402
import p114_replay as R  # noqa: E402

_orig = R.prefill_mi


def prefill_cached(C, NS0, keys, workers):
    import multiprocessing as mp
    spec = sys.argv[sys.argv.index('--spec') + 1]
    ln, _ = JP.parse(spec)
    d = os.path.join(JP.P124, 'v5jp', 'mi_cache'); os.makedirs(d, exist_ok=True)
    cp = os.path.join(d, f'{ln}.pkl')
    with open(cp + '.lock', 'w') as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        strs = sorted({s for m in keys for s in keys[m]['C']} - set(NS0['_MI104']))
        if os.path.exists(cp):
            MI, SK = pickle.load(open(cp, 'rb'))
            assert set(strs) <= set(MI), (ln, 'cache に無い文字列', len(set(strs) - set(MI)))
            print(f'[p124 replay] {ln} の memo を cache から ({len(MI)} 本)', flush=True)
        else:
            R._PRE.clear(); R._PRE['_MI104'] = {}
            exec(R.G7.mi_prelude(C['c19'], R.P.MI_NEW), R._PRE)
            R._PRE['chem'] = NS0['chem']
            with mp.get_context('fork').Pool(workers) as pool:
                vals = pool.map(R._mi_one, strs, chunksize=64)
            MI = dict(zip(strs, [v[0] for v in vals])); SK = dict(zip(strs, [v[1] for v in vals]))
            pickle.dump((MI, SK), open(cp + '.tmp', 'wb')); os.replace(cp + '.tmp', cp)
    NS0['_MI104'].update({s: MI[s] for s in strs})
    chem = NS0['chem']
    c2 = types.SimpleNamespace(**{k: getattr(chem, k) for k in dir(chem) if not k.startswith('__')})
    c2.score_key = lambda x: SK[x] if x in SK else chem.score_key(x)
    NS0['chem'] = c2
    return len(strs)


R.prefill_mi = prefill_cached

if __name__ == '__main__':
    R.main()
