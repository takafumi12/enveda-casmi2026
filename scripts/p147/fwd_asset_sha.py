"""PROP-147 段 3: engine・GL/ICE の asset の dir (引数) が MANIFEST_p026 (b420) の file を同じ sha で持つかを数える。
usage: scripts/run_limited.sh --cores 1 .venv/bin/python scripts/p147/fwd_asset_sha.py data/processed/kaggle_assets/casmi26-p071-assets > experiments/evidence/p147-s3/fwd_asset_sha.json
"""
import hashlib, json, os, sys
A = sys.argv[1]
m = json.load(open(os.path.join(A, 'MANIFEST_p026.json')))['files']
def sha(f):
    h = hashlib.sha256()
    with open(f, 'rb') as fo:
        for b in iter(lambda: fo.read(1 << 22), b''): h.update(b)
    return h.hexdigest()
ok = bad = miss = 0; badl = []; missl = []
for k, v in m.items():
    p = os.path.join(A, k)
    if not os.path.exists(p): miss += 1; missl.append(k); continue
    if sha(p) == v['sha256']: ok += 1
    else: bad += 1; badl.append(k)
print(json.dumps(dict(asset=A, ok=ok, bad=bad, miss=miss, badl=badl, missl=missl), ensure_ascii=False))
