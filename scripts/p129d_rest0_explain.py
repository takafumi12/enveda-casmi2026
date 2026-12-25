"""PROP-129 段 4 の D の smoke: rest_0 の p125/ctab.parquet の p_c_rel の 1 行の差を切り分ける (2026-11-07)。

答えの一致 (smoke_answer_match.py、線 W′) が rest_0 だけ「列の差」で不通過になった。相手は PROP-130 の smoke の rest_0。
p125 の C の表 (ctab) は D・δ_J のどちらにも共通の上流 (casmi26-p125-c の重み 16 本、p125 の腕 c_rel) で、D の設計による差は
入らないはず。ここでは次の 4 つを機械で確かめ、どれか 1 つでも崩れれば配線の誤りとして扱う (読みは結果を見る前に固定):

  E1 不一致の列は p_c_rel だけ・行は 1 行だけで、その行の入力の列の差は答えの一致の線 W′ で揺れの列 (lib・lib_r・lib_rank) だけ
  E2 その行で、新しい側の入力の揺れの列 (lib・lib_r・lib_rank) を相手の値に戻して c_rel の重み 8 本で予測し直すと、
     相手の p_c_rel と一致する (|差| <= 1e-12)。新しい側の入力のままなら新しい側の p_c_rel と一致する (同じく)
     → 差は揺れの列から木の分岐 1 つを通って来た物で、重み・他の列・配線は同じ
  E3 その分岐を特定する: c_rel の木のうち、lib_r の閾値が 2 つの値の間にある分岐を数え、閾値を記す (記述)
  E4 下流の答え (p125/lists.json・p128 の表と list・submission*.csv) は答えの一致で byte 一致か揺れ (answer_match_all.json の rest_0)

E1〜E4 が全部通れば、rest_0 の不一致は「揺れの列が木の閾値をまたいだ 1 行」で D の設計にも配線にも由来しない、と読む。
そのとき答えの一致は線を緩めず、この file の判定 (explain.json の pass_) を添えて smoke の後段 (identity・T・帯) に進む。
"""
import json
import os
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd

MAIN = '/path/to/enveda'
REF = f'{MAIN}/data/processed/p130/smoke/rest_0/kroot/kaggle/working'
NEW = f'{MAIN}/data/processed/p129/smoke_d/rest_0/kroot/kaggle/working'
C125 = f'{MAIN}/data/processed/kaggle_assets/casmi26-p125-c/casmi26-p125-c'
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'experiments', 'evidence', 'p129d-smoke', 'rest0_explain.json')
JIT_COLS = ['lib', 'lib_r', 'lib_rank']   # W′ が rest_0 で揺れと読んだ列 (answer_match_all.json)

sys.path.insert(0, C125)
from c125 import feat as CF  # noqa: E402

a = pd.read_parquet(f'{REF}/p125/ctab.parquet')
b = pd.read_parquet(f'{NEW}/p125/ctab.parquet')
assert a.shape == b.shape and list(a.columns) == list(b.columns), '[explain] 表の形が違う'
assert (a.molecule_id.values == b.molecule_id.values).all() and (a.key.values == b.key.values).all(), '[explain] 行の順が違う'


def diff_rows(c):
    x, y = a[c], b[c]
    if x.dtype.kind == 'f':
        return np.where(~((x == y) | (x.isna() & y.isna())))[0]
    return np.where(~((x == y) | (x.isna() & y.isna())).values)[0]


dcols = {c: diff_rows(c).tolist() for c in a.columns}
dcols = {c: v for c, v in dcols.items() if v}
pred_cols = ['p_' + k for k in CF.ARMS]
bad_pred = {c: v for c, v in dcols.items() if c in pred_cols}
rows = sorted({i for v in bad_pred.values() for i in v})
e1_in = {}
for i in rows:
    feats = CF.ARMS['c_rel']
    e1_in[i] = [c for c in feats if i in dcols.get(c, [])]
E1 = (list(bad_pred) == ['p_c_rel'] and len(rows) == 1 and all(set(v) <= set(JIT_COLS) for v in e1_in.values())
      and set(dcols) - set(pred_cols) <= set(JIT_COLS))

bs = [lgb.Booster(model_file=os.path.join(C125, 'models', f'c_rel_s{s}.txt')) for s in CF.SEEDS]
feats = CF.ARMS['c_rel']
r = rows[0]
Fa, Fb = a.iloc[[r]].copy(), b.iloc[[r]].copy()
Fbx = Fb.copy()
for c in JIT_COLS:
    Fbx[c] = Fa[c].values
p_new_re = float(CF.predict_agg(bs, Fb, feats)[0])
p_swap = float(CF.predict_agg(bs, Fbx, feats)[0])
p_ref_re = float(CF.predict_agg(bs, Fa, feats)[0])
E2 = dict(p_ref_saved=float(a.p_c_rel.iloc[r]), p_new_saved=float(b.p_c_rel.iloc[r]), p_ref_re=p_ref_re, p_new_re=p_new_re,
          p_new_with_ref_jitter_cols=p_swap)
E2_ok = (abs(p_swap - E2['p_ref_saved']) <= 1e-12 and abs(p_new_re - E2['p_new_saved']) <= 1e-12
         and abs(p_ref_re - E2['p_ref_saved']) <= 1e-12)

# E3: lib_r の閾値が 2 つの値の間にある分岐 (記述)
lo, hi = sorted([float(a.lib_r.iloc[r]), float(b.lib_r.iloc[r])])
fi = feats.index('lib_r')
cross = []
for s, bst in zip(CF.SEEDS, bs):
    td = bst.dump_model()['tree_info']
    for t in td:
        st = [t['tree_structure']]
        while st:
            n = st.pop()
            if 'split_feature' in n:
                if n['split_feature'] == fi and lo <= float(n['threshold']) < hi:
                    cross.append(dict(seed=s, tree=t['tree_index'], threshold=float(n['threshold'])))
                st += [n['left_child'], n['right_child']]
E3 = dict(lib_r_ref=float(a.lib_r.iloc[r]), lib_r_new=float(b.lib_r.iloc[r]), n_split_between=len(cross), splits=cross[:20])

am = json.load(open(os.path.join(os.path.dirname(OUT), 'answer_match_all.json')))
fr = am['pairs']['rest_0']['files']
down = {k: v['kind'] for k, v in fr.items() if k != 'p125/ctab.parquet'}
lanes_other = {k: v['verdict'] for k, v in am['pairs'].items() if k != 'rest_0'}
ct = fr.get('p125/ctab.parquet', {})
mis_files = sorted(k for k, v in fr.items() if v['kind'] == 'mismatch')
E4 = (all(k in ('strict', 'jitter') for k in down.values()) and fr.get('p125/lists.json', {}).get('kind') == 'strict'
      and all(v == 'jitter' for v in lanes_other.values()) and mis_files == ['p125/ctab.parquet']
      and sorted(ct.get('bad', {})) == ['p_c_rel'] and ct['bad']['p_c_rel']['rows'] == 1
      and am['params']['abs'] == 4e-15 and am['params']['near0'] == 1e-9 and am['params']['require'] == 'jitter')

res = dict(
    what='rest_0 の p125/ctab.parquet の p_c_rel 1 行の差の切り分け (PROP-129 段 4 の D の smoke)',
    rule='E1〜E4 は結果を見る前に固定 (この file の docstring)。全部通れば揺れの列が木の閾値をまたいだ 1 行と読み、答えの一致の線は緩めない',
    ref=REF, new=NEW,
    E1=dict(pass_=bool(E1), diff_cols={c: len(v) for c, v in dcols.items()}, pred_rows=rows, row_molecule=str(a.molecule_id.iloc[r]),
            row_key=str(a.key.iloc[r]), input_diff_cols_in_row=e1_in, jit_cols=JIT_COLS),
    E2=dict(pass_=bool(E2_ok), **E2),
    E3=E3,
    E4=dict(pass_=bool(E4), downstream=down, other_lanes=lanes_other),
)
res['pass_'] = bool(E1 and E2_ok and E4 and E3['n_split_between'] > 0)
res['W'] = dict(
    verdict='pass (rest_0 の 1 行は E1〜E4 で説明)' if res['pass_'] else 'fail',
    pass_=res['pass_'],
    note=('answer_match_all.json (線 W′、緩めない) は mismatch のまま残す。W は「W′ で jitter」か「W′ の不一致が下流の答えに届かない '
          '揺れの列の閾値またぎだと反実仮想 (E2) で示せた」で通る、と 11-07 に足した (不一致を見た後・E2 を回す前に E1〜E3 と E4 の下流の一致を固定。E4 の「他の区画が全部 jitter・不一致は p_c_rel の 1 行だけ・線の値が既定」は 1 回目の実行の後に厳しくする向きだけ足した)'),
)
json.dump(res, open(OUT, 'w'), indent=1, ensure_ascii=False, default=str)
print(json.dumps(res, ensure_ascii=False, default=str)[:3000])
sys.exit(0 if res['pass_'] else 1)
