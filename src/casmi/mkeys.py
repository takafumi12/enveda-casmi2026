"""metric key のまとめ計算と cache (PROP-132 R1 K3、元 = p120_feat._mk1・mkeys、p100_train._mk・mkeys)。.venv だけ (rdkit 2026.3.3)。

- key1(s) → (s, key, err)。key = casmi.metric.metric_key(s)、例外は key=None・err=True (元の _mk1 は例外を黙って None にした → err で数える)
- rdkit の版の assert は**呼んだ時** (import 時ではない、m2): 2026.03.3 でなければ AssertionError
- 既存の pickle 6 個 (LEGACY) は読むだけ。新しい形式 (rdkit の版を刻む) は新しいファイル名だけに書く (save_v2 は LEGACY の名前を拒む、B4)
- cached_legacy(...) は p120_feat.mkeys の経路そのまま (呼ぶ側の dict と path、元の形式の pickle を書く = 今の答えを変えない)
"""
import os, pickle

RDKIT = '2026.03.3'
LEGACY = ('p100/mkey_cache.pkl', 'p120/mkey.pkl', 'p122/mkey.pkl', 'p123/mkey.pkl', 'p125/mkey_local.pkl', 'p125/c0/mkey_ver.pkl')
_CHECKED = []


def check_rdkit():
    if not _CHECKED:
        import rdkit
        assert rdkit.__version__ == RDKIT, f'metric key は rdkit {RDKIT} で (今 {rdkit.__version__})。venv の取り違え (危険 #8)'
        _CHECKED.append(True)


def key1(s):
    check_rdkit()
    from casmi.metric import metric_key
    try:
        return s, metric_key(s), False
    except Exception:
        return s, None, True


def _key2(s):
    s, k, _ = key1(s)
    return s, k


def cached_legacy(smis, store, path, fn, workers, log=None):
    """p120_feat.mkeys の本体。store (呼ぶ側の dict) が空で path が在れば読み、無い SMILES を fork の Pool で fn に通して store に足し、
    path へ元の形式 (dict の pickle) で書く。fn は呼ぶ側の module の関数 (fork の子へ名前で渡す、元の _mk1)"""
    if not store and os.path.exists(path):
        store.update(pickle.load(open(path, 'rb')))
    need = sorted({s for s in smis if isinstance(s, str) and s and s not in store})
    if need:
        import multiprocessing as mp
        with mp.get_context('fork').Pool(workers) as P:
            for s, k in P.imap_unordered(fn, need, chunksize=256):
                store[s] = k
        pickle.dump(store, open(path + '.tmp', 'wb')); os.replace(path + '.tmp', path)
        if log is not None:
            log('metric_key', len(need), '本を計算 (cache', len(store), ')')
    return [store.get(s) if isinstance(s, str) else None for s in smis]


def save_v2(path, keys, n_err):
    """新しい形式: dict(rdkit=版, keys={SMILES: key}, n_err=例外の数)。LEGACY の名前には書かない"""
    assert not any(path.endswith(f) for f in LEGACY), f'既存の key cache ({path}) は読むだけ (PROP-132 B4)'
    check_rdkit()
    import rdkit
    pickle.dump(dict(rdkit=rdkit.__version__, keys=dict(keys), n_err=int(n_err)), open(path + '.tmp', 'wb')); os.replace(path + '.tmp', path)


def load_v2(path):
    D = pickle.load(open(path, 'rb'))
    check_rdkit()
    assert D.get('rdkit') == RDKIT, (path, D.get('rdkit'))
    return D['keys']
