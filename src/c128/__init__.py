"""PROP-128: δ (厚い 1 本の C) の NB の部品。inject = engine 1 の注入の器 (H・9 lane・J と同じ版)、nb = 注入の出力を C の表に付ける・M6・特徴の行列。
規則は experiments/evidence/p128-rule/rules.json。NB と手元の再生 (scripts/p128_c0.py) の両方から呼ぶ"""
from .inject import Injector  # noqa: F401
from . import nb  # noqa: F401

VERSION = '128.1'   # Dataset casmi26-p128-c の MANIFEST の c128_version と NB で照合する
