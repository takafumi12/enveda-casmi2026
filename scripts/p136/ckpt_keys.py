"""PROP-136: 2 つの ckpt の上の階層の key と state_dict の key・shape が同じかを CPU で比べる (模擬の問いに R_m の最後の EMA を入れる前の確かめ)。
  scripts/run_limited.sh --cores 2 .venv_p136/bin/python scripts/p136/ckpt_keys.py <a.pt> <b.pt>
"""
import sys
import torch


def sd(o):
    for k in ("model", "state_dict", "ema", "model_state"):
        if isinstance(o, dict) and k in o and isinstance(o[k], dict):
            return k, o[k]
    return None, o


a, b = (torch.load(p, map_location="cpu", weights_only=False) for p in sys.argv[1:3])
print("top a", sorted(a.keys()) if isinstance(a, dict) else type(a))
print("top b", sorted(b.keys()) if isinstance(b, dict) else type(b))
ka, sa = sd(a); kb, sb = sd(b)
print("sd key", ka, kb, len(sa), len(sb))
diff = [k for k in set(sa) | set(sb) if k not in sa or k not in sb or getattr(sa[k], "shape", None) != getattr(sb[k], "shape", None)]
print("diff", len(diff), diff[:10])
for k in set(a) & set(b):
    if k != ka and not isinstance(a[k], dict):
        print(k, a[k] if not hasattr(a[k], "shape") else a[k].shape, "|", b[k] if not hasattr(b[k], "shape") else b[k].shape)
