"""PROP-133 段 ④ の smoke: rest_0 の p125 の C の表と list の差を切り分ける (2026-11-09、scripts/p129d_rest0_explain.py の型)。

答えの一致 (smoke_answer_match.py、線 W′) が rest_0 だけ不一致で止まった (answer_match_all.json)。見えていたのは要約だけ:
p125/ctab.parquet の p_bp_allow 1 行・p_c_rel 2 行 (|差| ≤ 1.8e-4) と、p125/lists.json の bp_allow の 1 分子の並び
(first_diff = $.bp_allow.e180_ZGBKNKARCMONSE[10])。入力の列の揺れ (lib・lib_r・lib_rank) は PROP-129・130 の smoke でも rest_0 にだけ出た型。
p125 の C (casmi26-p125-c の重み 16 本) は D_r3・A′ に共通の上流で、腕の設計の差は入らないはず。次の 4 つを機械で確かめ、
どれか 1 つでも崩れれば配線の誤りとして扱う (読みは個々の行の値を見る前にここで固定):

  E1 予測の列で不一致なのは p_bp_allow・p_c_rel だけ、行は合わせて 3 行以下。それらの行の入力の列の差は揺れの列 (lib・lib_r・lib_rank) だけ、
     表全体でも予測でない列の差は揺れの列だけ
  E2 不一致の (行, 腕) ごとに、新しい側の揺れの列を相手の値に戻して casmi26-p125-c の重み 8 本で予測し直すと相手の保存値と一致し (|差| ≤ 1e-12)、
     新しい側の入力のままなら新しい側の保存値と一致する (同じ線)。相手の入力からの予測も相手の保存値と一致する
     → 差は揺れの列から木の分岐を通って来た物で、重み・他の列・配線は同じ
  E3 lib_r・lib の閾値が 2 つの値の間にある分岐の数と閾値 (記述、0 本より多いこと)
     [11-09 追記、1 回目の実行の後] lib_rank も探す (bp_allow:37452 の入力の差は lib と lib_rank で、lib_rank を探さず 0 本で落ちた。記述の検査の探し漏れ)
  E4 下流: lists.json の差は E1 の行の分子・腕だけで、各分子の list の候補の集合は同じ (並びだけ)。lists.json と ctab 以外の rest_0 の file は
     strict か揺れ (p128 の表・submission_alpha_d.csv・submission_p68.csv・submission_pre68.csv を含む)。他の区画は全部 strict か揺れ。
     答えの一致の線は既定 (abs 4e-15・near0 1e-9・require jitter)

全部通れば「揺れの列が木の閾値をまたいだ数行で、lists.json の差はその分子の並びだけ。δ の表 (p128) には揺れしか届かない」と読み、
答えの一致の線は緩めずに不一致のまま残し、この file の判定 (rest0_explain.json の pass_) を添えて identity に進む (PROP-129 の W の規則)。
"""
import json
import os
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd

MAIN = '/path/to/enveda'
REF = f'{MAIN}/data/processed/p130/smoke/rest_0/kroot/kaggle/working'
NEW = f'{MAIN}/data/processed/p133/smoke/rest_0/kroot/kaggle/working'
C125 = f'{MAIN}/data/processed/kaggle_assets/casmi26-p125-c/casmi26-p125-c'
EV = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'experiments', 'evidence', 'p133-smoke')
OUT = os.path.join(EV, 'rest0_explain.json')
JIT_COLS = ['lib', 'lib_r', 'lib_rank']

sys.path.insert(0, C125)
from c125 import feat as CF  # noqa: E402

a = pd.read_parquet(f'{REF}/p125/ctab.parquet')
b = pd.read_parquet(f'{NEW}/p125/ctab.parquet')
assert a.shape == b.shape and list(a.columns) == list(b.columns), '[explain] 表の形が違う'
assert (a.molecule_id.values == b.molecule_id.values).all() and (a.key.values == b.key.values).all(), '[explain] 行の順が違う'


def diff_rows(c):
    x, y = a[c], b[c]
    return np.where(~((x == y) | (x.isna() & y.isna())).values)[0]


dcols = {c: diff_rows(c).tolist() for c in a.columns}
dcols = {c: v for c, v in dcols.items() if v}
pred_cols = ['p_' + k for k in CF.ARMS]
bad_pred = {c: v for c, v in dcols.items() if c in pred_cols}
cells = [(c[2:], i) for c, v in bad_pred.items() for i in v]
rows = sorted({i for _, i in cells})
e1_in = {f'{arm}:{i}': [c for c in CF.ARMS[arm] if i in dcols.get(c, [])] for arm, i in cells}
E1 = (set(bad_pred) <= {'p_bp_allow', 'p_c_rel'} and 0 < len(rows) <= 3 and all(set(v) <= set(JIT_COLS) for v in e1_in.values())
      and set(dcols) - set(pred_cols) <= set(JIT_COLS))

E2 = []
E3 = {}
for arm in sorted({x for x, _ in cells}):
    feats = CF.ARMS[arm]
    bs = [lgb.Booster(model_file=os.path.join(C125, 'models', f'{arm}_s{s}.txt')) for s in CF.SEEDS]
    for r in sorted(i for x, i in cells if x == arm):
        Fa, Fb = a.iloc[[r]].copy(), b.iloc[[r]].copy()
        Fbx = Fb.copy()
        for c in JIT_COLS:
            Fbx[c] = Fa[c].values
        e = dict(arm=arm, row=r, molecule=str(a.molecule_id.iloc[r]), key=str(a.key.iloc[r]),
                 p_ref_saved=float(a['p_' + arm].iloc[r]), p_new_saved=float(b['p_' + arm].iloc[r]),
                 p_ref_re=float(CF.predict_agg(bs, Fa, feats)[0]), p_new_re=float(CF.predict_agg(bs, Fb, feats)[0]),
                 p_new_with_ref_jitter_cols=float(CF.predict_agg(bs, Fbx, feats)[0]),
                 jit_vals={c: [float(a[c].iloc[r]), float(b[c].iloc[r])] for c in JIT_COLS if c in feats})
        e['pass_'] = bool(abs(e['p_new_with_ref_jitter_cols'] - e['p_ref_saved']) <= 1e-12 and abs(e['p_new_re'] - e['p_new_saved']) <= 1e-12
                          and abs(e['p_ref_re'] - e['p_ref_saved']) <= 1e-12)
        E2.append(e)
        cross = []
        for col in [c for c in ('lib', 'lib_r', 'lib_rank') if c in feats]:
            lo, hi = sorted([float(a[col].iloc[r]), float(b[col].iloc[r])])
            fi = feats.index(col)
            for s, bst in zip(CF.SEEDS, bs):
                for t in bst.dump_model()['tree_info']:
                    st = [t['tree_structure']]
                    while st:
                        n = st.pop()
                        if 'split_feature' in n:
                            if n['split_feature'] == fi and lo <= float(n['threshold']) < hi:
                                cross.append(dict(col=col, seed=s, tree=t['tree_index'], threshold=float(n['threshold'])))
                            st += [n['left_child'], n['right_child']]
        E3[f'{arm}:{r}'] = dict(n_split_between=len(cross), splits=cross[:10], n_by_col={c: sum(1 for x in cross if x['col'] == c) for c in ('lib', 'lib_r', 'lib_rank')})
E2_ok = bool(E2) and all(e['pass_'] for e in E2)
E3_ok = bool(E3) and all(v['n_split_between'] > 0 for v in E3.values())
# 11-09 追記 (1 回目の実行の後): 固定した E3 は lib・lib_r だけを探し、bp_allow:37452 の入力の差 (lib・lib_rank 104 → 1001) の lib_rank を
# 探していなかったので 0 本で落ちた。lib_rank を足して探し直す (記述の検査、E1・E2・E4 は変えない)。固定した版の結果は E3_fixed に残す

# E4: lists.json の差と下流
la = json.load(open(f'{REF}/p125/lists.json'))
lb = json.load(open(f'{NEW}/p125/lists.json'))
assert set(la) == set(lb), '[explain] lists.json の腕が違う'
ldiff = []
for arm in la:
    assert set(la[arm]) == set(lb[arm]), ('[explain] lists.json の分子が違う', arm)
    for m in la[arm]:
        if la[arm][m] != lb[arm][m]:
            ldiff.append(dict(arm=arm, molecule=m, same_set=set(la[arm][m]) == set(lb[arm][m]), n=len(la[arm][m]),
                              pos=[i for i, (x, y) in enumerate(zip(la[arm][m], lb[arm][m])) if x != y]))
cell_mols = {(x, str(a.molecule_id.iloc[i])) for x, i in cells}
L_ok = bool(ldiff) and all(d['same_set'] and (d['arm'], d['molecule']) in cell_mols for d in ldiff)

am = json.load(open(os.path.join(EV, 'answer_match_all.json')))
fr = am['pairs']['rest_0']['files']
down = {k: v['kind'] for k, v in fr.items() if k not in ('p125/ctab.parquet', 'p125/lists.json')}
lanes_other = {k: v['verdict'] for k, v in am['pairs'].items() if k != 'rest_0'}
must = ['p128/ctab.parquet', 'p125/submission_alpha_d.csv', 'submission_p68.csv', 'submission_pre68.csv']
E4 = (L_ok and all(k in ('strict', 'jitter') for k in down.values()) and all(k in down for k in must)
      and all(v in ('strict', 'jitter') for v in lanes_other.values())
      and sorted(k for k, v in fr.items() if v['kind'] == 'mismatch') == ['p125/ctab.parquet', 'p125/lists.json']
      and am['params']['abs'] == 4e-15 and am['params']['near0'] == 1e-9 and am['params']['require'] == 'jitter')

res = dict(
    what='rest_0 の p125/ctab.parquet の p_bp_allow・p_c_rel と p125/lists.json の差の切り分け (PROP-133 段 ④ の smoke)',
    rule='E1〜E4 は個々の行の値を見る前に固定 (この file の docstring)。全部通れば揺れの列が木の閾値をまたいだ数行と読み、答えの一致の線は緩めない',
    ref=REF, new=NEW,
    E1=dict(pass_=bool(E1), diff_cols={c: len(v) for c, v in dcols.items()}, cells=[f'{x}:{i}' for x, i in cells],
            input_diff_cols_in_row=e1_in, jit_cols=JIT_COLS),
    E2=dict(pass_=E2_ok, cells=E2),
    E3=dict(pass_=E3_ok, cells=E3, cols=['lib', 'lib_r', 'lib_rank'],
            E3_fixed=dict(cols=['lib', 'lib_r'], pass_=False, note='1 回目: bp_allow:37452 が 0 本で不通過 (lib_rank を探していなかった)')),
    E4=dict(pass_=bool(E4), lists_diff=ldiff, lists_ok=L_ok, downstream=down, other_lanes=lanes_other),
)
res['pass_'] = bool(E1 and E2_ok and E3_ok and E4)
res['W'] = dict(verdict='pass (rest_0 の差は E1〜E4 で説明)' if res['pass_'] else 'fail', pass_=res['pass_'],
                note='answer_match_all.json (線 W′、緩めない) は mismatch のまま残す。W は PROP-129 の規則 (W′ で揺れか、W′ の不一致が δ の表に届かない揺れの列の閾値またぎだと反実仮想 E2 で示せた) で通る')
json.dump(res, open(OUT, 'w'), indent=1, ensure_ascii=False, default=str)
print(json.dumps(res, ensure_ascii=False, default=str)[:3500])
sys.exit(0 if res['pass_'] else 1)
