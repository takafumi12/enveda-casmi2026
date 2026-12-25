"""PROP-121 の A の部品 (NB と手元の両方から呼ぶ。規則 experiments/evidence/p121-rule/rules.json の A_part・boundary)。

  a121.feat  : 分子ごとに A の窓の候補 (metric key 単位) の特徴の素と U の PC ≤ 50 を作る (p117_feat.probe の isJ = False・own なし・
               readd なし・正解なしの経路)。.venv_fwd / NB の主プロセス (rdkit 2025.03.6・v5 の casmi package) で動く
  a121.head  : 派生の特徴 (p117_score.load_lane の式)・頭 4 本 (text) の確率の平均・分子の中の順位・NB の n_B・集合の旗 = A の表
  a121.alpha : (α だけ) A の表で BASE・PC・ENG・_ag86 の rank を変換する (p119-rule の list_rule)

A の表の列・n_B の定義を変えるときは VERSION を上げ、β・δ の PROP と同時に (MANIFEST に版)。
"""
VERSION = '1'
