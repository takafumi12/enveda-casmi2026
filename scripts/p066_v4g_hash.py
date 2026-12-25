"""PROP-066: casmi26-attributed-v4g-reproduction-assets の MANIFEST (134 ファイル) を、手元の b420 資産の sha256
(experiments/evidence/p026-s1/assets_sha256.json) と突き合わせる。新しい中身があるかだけを見る。
  scripts/run_limited.sh --cores 1 .venv/bin/python scripts/p066_v4g_hash.py
"""
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
man = json.load(open(ROOT / "data/external/v4g-repro/MANIFEST.json"))["files"]
ours = json.load(open(ROOT / "experiments/evidence/p026-s1/assets_sha256.json"))
# 手元の json の形に依らず sha256 の集合を作る
def walk(x):
    if isinstance(x, dict):
        for k, v in x.items():
            if isinstance(v, str) and len(v) == 64:
                yield v
            else:
                yield from walk(v)
    elif isinstance(x, list):
        for v in x:
            yield from walk(v)
own = set(walk(ours))
assert len(own) > 50, len(own)
st = Counter()
miss = []
for path, f in man.items():
    hit = f["sha256"] in own
    st[(f["upstream_dataset"], hit)] += 1
    if not hit:
        miss.append((path, f["bytes"]))
res = {"n_manifest": len(man), "n_own_hashes": len(own),
       "by_upstream": {f"{k[0]}|{'一致' if k[1] else '不一致'}": v for k, v in sorted(st.items())},
       "not_in_own": sorted(miss)[:60]}
json.dump(res, open(ROOT / "experiments/evidence/p066/v4g_hash.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps(res, ensure_ascii=False, indent=1))
