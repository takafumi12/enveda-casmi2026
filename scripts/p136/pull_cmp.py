"""PROP-136: push した NB を pull した物と手元の NB をセルの中身で照らす (push_chain.sh の最後の検査と同じ式)。
  python3 scripts/p136/pull_cmp.py <手元の NB> <pull した NB> <pull した kernel-metadata.json>
"""
import json
import sys

a, b = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
ca = ["".join(c["source"]) for c in a["cells"]]
cb = ["".join(c["source"]) if isinstance(c["source"], list) else c["source"] for c in b["cells"]]
assert ca == cb, [i for i, (x, y) in enumerate(zip(ca, cb)) if x != y][:5] or (len(ca), len(cb))
m = json.load(open(sys.argv[3]))
print("pull: セル", len(cb), "が手元と一致。Input", m.get("dataset_sources"))
