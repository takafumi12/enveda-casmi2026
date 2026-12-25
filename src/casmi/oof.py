"""OOF の half 割り当て (PROP-008)。salt = 0 は A と同じ group_id の偶奇、それ以外は salt を seed にした乱択の 0/1。"""
from __future__ import annotations

import numpy as np


def oof_half(group_id, salt: int = 0):
    """group_id (int または配列) → half (0/1)。同じ (group_id, salt) には常に同じ値を返す。"""
    g = np.asarray(group_id, np.int64)
    if salt == 0:
        return g % 2
    # group_id → 64 bit の混ぜ合わせ (splitmix64) の最下位 bit。group_id の範囲に依存しない
    with np.errstate(over="ignore"):
        x = g.astype(np.uint64) + np.uint64(salt) * np.uint64(0x9E3779B97F4A7C15)
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        x = x ^ (x >> np.uint64(31))
    return (x & np.uint64(1)).astype(np.int64)
