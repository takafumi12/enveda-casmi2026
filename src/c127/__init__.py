"""PROP-127: C (β″_abs) の最終の 25 本に e1 の 1 位の守りを掛ける部品 (NB と手元の再生の両方から呼ぶ)。規則は experiments/evidence/p127-rule/rules.json"""
from .guard import ranked_table, guard, cut, gap_tol  # noqa: F401

VERSION = '127.1'   # Dataset casmi26-p127-c の MANIFEST の c127_version と NB で照合する
