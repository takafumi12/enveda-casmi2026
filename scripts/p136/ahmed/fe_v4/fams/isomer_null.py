"""CONTROL ONLY (never deploy): label-free pseudo-random noise columns for calibrating evalfe (isomer family analysis).
  noise00..15  hashed from the candidate key       -> constant per STRUCTURE across queries (a structure-ID proxy)
  iid00..15    hashed from (key, v.ug)             -> independent per query row (plain noise; uses the offline ug,
                                                      which is exactly why this module must never be deployed)"""
import hashlib

import numpy as np

K = 16
NAMES = [f'noise{j:02d}' for j in range(K)] + [f'iid{j:02d}' for j in range(K)]


def _h(s):
    return np.frombuffer(hashlib.blake2b(s.encode(), digest_size=2 * K).digest(), dtype=np.uint16) / 65535.0


def compute(v):
    out = np.zeros((v.n, 2 * K))
    for i, k in enumerate(v.key):
        out[i, :K] = _h(str(k)); out[i, K:] = _h(f'{k}|{v.ug}')
    return {nm: out[:, j].astype(np.float32) for j, nm in enumerate(NAMES)}
