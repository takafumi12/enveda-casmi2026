"""PROP-033: ICE/GL の runner を分子単位で K 個の subprocess に分けて並走させる (手元の部品解析の高速化。採点の中身は変えない)。

fuse.run_ice / gl_fuse.run_gl を包む: items を分子の round-robin で K 分割し、元の関数を chunk ごとの workdir で並走、
出力の dict を合わせ、meta を合算して元の workdir に書く (cell 15 が読む path)。分子ごとに独立・決定的であることは
experiments/evidence/p033-parts/icepar_check.py で 1 worker と比べて確かめる。
使い方: cell 15 を exec する前に install(ice_pkg, gl_pkg, k) を呼ぶ (cell の `import fuse as ice_fuse` が包んだ module を拾う)。
"""
import json, os, sys
from concurrent.futures import ThreadPoolExecutor

SUM = ('n_mols', 'n_mols_covered', 'n_mols_scored', 'n_cands', 'n_scored', 'n_pred', 'n_pred_fail', 'n_bad_smiles', 'n_feat_fail')


def _wrap(orig, kind, k):
    def run(pkg_dir, items, workdir, **kw):
        if k <= 1 or len(items) < 2:
            return orig(pkg_dir, items, workdir=workdir, **kw)
        chunks = [items[i::k] for i in range(k)]
        chunks = [c for c in chunks if c]
        dirs = [os.path.join(workdir, f'chunk{i}') for i in range(len(chunks))]
        with ThreadPoolExecutor(len(chunks)) as ex:
            outs = list(ex.map(lambda a: orig(pkg_dir, a[0], workdir=a[1], **kw), zip(chunks, dirs)))
        merged = {}
        for o in outs:
            assert not (set(o) & set(merged)), '分子が chunk をまたいだ'
            merged.update(o)
        metas = []
        for d in dirs:
            f = os.path.join(d, f'{kind}_out.json.meta.json')
            metas.append(json.load(open(f)) if os.path.exists(f) else dict(status='missing'))
        meta = dict(metas[0])
        for kk in SUM:
            if any(kk in m for m in metas):
                meta[kk] = sum(int(m.get(kk) or 0) for m in metas)
        meta['status'] = 'ok' if all(m.get('status') == 'ok' for m in metas) else 'error'
        meta['seconds'] = max(float(m.get('seconds') or 0) for m in metas)
        meta['p033_parallel_chunks'] = len(chunks)
        meta['errors'] = sum((list(m.get('errors') or []) for m in metas), [])
        os.makedirs(workdir, exist_ok=True)
        json.dump(merged, open(os.path.join(workdir, f'{kind}_out.json'), 'w'))
        json.dump(meta, open(os.path.join(workdir, f'{kind}_out.json.meta.json'), 'w'))
        return merged
    return run


def install(ice_pkg, gl_pkg, k):
    for p in (ice_pkg, gl_pkg):
        if p not in sys.path:
            sys.path.append(p)
    import fuse, gl_fuse
    if not getattr(fuse, '_p033_par', False):
        fuse.run_ice = _wrap(fuse.run_ice, 'ice', k); fuse._p033_par = True
    if not getattr(gl_fuse, '_p033_par', False):
        gl_fuse.run_gl = _wrap(gl_fuse.run_gl, 'gl', k); gl_fuse._p033_par = True
    return fuse, gl_fuse
