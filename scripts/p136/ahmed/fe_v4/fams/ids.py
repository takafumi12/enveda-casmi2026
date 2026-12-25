"""Diagnostics only (NEVER a ranker feature): pool id per candidate (-1 = generated) for evalfe's provenance check."""
import numpy as np


def compute(v):
    return {'pid': v.pid.astype(np.float32)}
