"""a121.head: a121.feat の表から A の表を作る (派生の特徴 = p117_score.load_lane の式・頭 4 本 = p121_head の text・順位・NB の n_B)。

rdkit を import しない (.venv でも .venv_fwd / NB でも動く)。lightgbm は予測だけ。
A の表の列 = rules.json A_part.table_columns (+ 付録 smiles・pop・deep_smi・deep_S・deep_pop)。
"""
import hashlib, os

import numpy as np
import pandas as pd

KEY_CAP = 1000
SEEDS = (7, 17, 27, 37)
FEATS = ['fz_z', 'fz_gap', 'rank_fz', 'fz', 'lib', 'lib_rank', 'lib_gap', 'nq03', 'nq07', 'nref', 'f_coco', 'f_train', 'f_lib', 'f_e2',
         'f_pconly', 'ctx_logwin', 'ctx_lay', 'ctx_nq', 'ctx_libmax']
LAYCODE = {'MH': 0, 'neg': 1}
COLS = ['molecule_id', 'key', 'n_B', 'A_a', 'A_a_rank', 'A_a_inB', 'fz', 'fz_z', 'fz_gap', 'rank_fz', 'lib', 'lib_rank', 'lib_gap', 'nq03',
        'nq07', 'nref', 'ctx_logwin', 'ctx_lay', 'ctx_nq', 'ctx_libmax', 'f_coco', 'f_train', 'f_lib', 'f_e2', 'f_pconly', 'f_pool', 'from_pc']
EXTRA = ['smiles', 'pop', 'deep_smi', 'deep_S', 'deep_pop']


def layer_of(adducts, modes):
    """p115_s0.layer_of と同じ"""
    a, m = set(adducts), set(modes)
    if '[M+H]+' in a:
        return 'MH'
    if m == {'negative'}:
        return 'neg'
    if '[M-H2O+H]+' in a:
        return 'H2O'
    return 'pos_other'


def lay_code(adducts, modes):
    return LAYCODE.get(layer_of(adducts, modes), 2)


def load_heads(model_dir, shas=None):
    """頭 4 本を text から読む。shas = {seed: sha256} を渡すと照合して違えば落とす (N4 の fault はここで発火)"""
    import lightgbm as lgb
    B, got = {}, {}
    for sd in SEEDS:
        fn = os.path.join(model_dir, f'head_s{sd}.txt')
        txt = open(fn).read()
        h = hashlib.sha256(txt.encode()).hexdigest(); got[sd] = h
        if shas is not None:
            assert h == shas[str(sd)] if str(sd) in shas else h == shas[sd], f'a121.head: 頭 seed {sd} の sha256 が MANIFEST と違う ({h[:12]})'
        b = lgb.Booster(model_str=txt)
        assert sorted(b.feature_name()) == sorted(FEATS), ('a121.head: 頭の特徴が規則と違う', b.feature_name())
        B[sd] = b
    return B, got


def tables_to_frame(parts):
    """[(molecule_id, table dict)] → 分子ごとに連続の DataFrame"""
    dfs = []
    for mid, tab in parts:
        df = pd.DataFrame(tab); df.insert(0, 'molecule_id', str(mid)); dfs.append(df)
    assert dfs, 'a121.head: 表が 0 分子'
    return pd.concat(dfs, ignore_index=True)


def derive(T, M):
    """p117_score.load_lane の派生の式 (正解の行の除きは無い)。M = 分子の表 (molecule_id・n_pc_window・n_query_used・lib_max・lay)"""
    T = T.copy()
    T['molecule_id'] = T.molecule_id.astype(str); T['key'] = T.key.astype(str)
    first = T.molecule_id.ne(T.molecule_id.shift()).cumsum()
    assert first.max() == T.molecule_id.nunique(), 'a121.head: 表が分子ごとに連続でない'
    g = T.groupby('molecule_id', sort=False)
    T['rank_fz'] = np.minimum(T.rank_fz.values, KEY_CAP + 1).astype(np.int32)
    mu = g.fz.transform('mean'); sd = g.fz.transform(lambda x: x.std(ddof=0))
    T['fz_z'] = ((T.fz - mu) / (sd + 1e-9)).astype(np.float32)
    T['fz_gap'] = (T.fz - g.fz.transform('max')).astype(np.float32)
    pos = T.lib > 0
    lr = T.lib.where(pos).groupby(T.molecule_id, sort=False).rank(method='min', ascending=False)
    T['lib_rank'] = lr.fillna(KEY_CAP + 1).astype(np.int32)
    m1 = g.lib.transform('max'); is1 = T.lib == m1
    c1 = is1.groupby(T.molecule_id, sort=False).transform('sum')
    m2 = T.lib.where(~is1).groupby(T.molecule_id, sort=False).transform('max').fillna(0.0)
    other = np.where(is1 & (c1 == 1), m2, m1)
    T['lib_gap'] = (T.lib - other).astype(np.float32)
    T['f_pconly'] = T.from_pc & ~T.f_pool & ~T.f_e2 & ~T.f_lib
    mi = M.assign(molecule_id=M.molecule_id.astype(str)).set_index('molecule_id')
    T['ctx_logwin'] = np.log1p(T.molecule_id.map(mi.n_pc_window).astype(float)).astype(np.float32)
    T['ctx_lay'] = T.molecule_id.map(mi.lay).astype(np.int8)
    T['ctx_nq'] = T.molecule_id.map(mi.n_query_used).astype(np.int16)
    T['ctx_libmax'] = T.molecule_id.map(mi.lib_max).astype(np.float32)
    for c in ('f_coco', 'f_train', 'f_lib', 'f_e2', 'f_pconly', 'f_pool', 'from_pc'):
        T[c] = T[c].astype(bool)
    return T


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def score(T, boosters):
    """4 本の確率の平均 (p121_head の N0b と同じ式: seed ごとに float32 → 平均)"""
    ps = []
    for sd in SEEDS:
        b = boosters[sd]
        ps.append(sigmoid(b.predict(T[b.feature_name()], raw_score=True)).astype(np.float32))
    return np.mean(ps, 0)


def bounds(mid):
    mid = np.asarray(mid)
    return np.r_[0, np.where(mid[1:] != mid[:-1])[0] + 1, len(mid)]


def rank_within(v, br):
    """分子の中の順位 (点の降順、同点は表の順)"""
    v = np.asarray(v, float)
    rk = np.empty(len(v), np.int32)
    for s0, e0 in zip(br[:-1], br[1:]):
        o = np.argsort(-v[s0:e0], kind='stable'); rr = np.empty(e0 - s0, np.int32); rr[o] = np.arange(1, e0 - s0 + 1); rk[s0:e0] = rr
    return rk


def n_B_of(base_keys, pc_keys, eng_keys):
    """NB の n_B = |e1 の先頭から異なる key 20 個 ∪ U の PC ≤ 50 ∪ e2 40 の key| (key = NB の chem.score_key、None は数えない)"""
    e1 = [k for k in dict.fromkeys(base_keys or []) if k is not None][:20]
    return len(set(e1) | set(k for k in (pc_keys or []) if k is not None) | set(k for k in (eng_keys or []) if k is not None))


def build(T, M, boosters, nB):
    """A の表。T = derive 済み、nB = {molecule_id: n_B}"""
    a = score(T, boosters)
    br = bounds(T.molecule_id.values)
    T = T.copy()
    T['A_a'] = a.astype(np.float32)
    T['A_a_rank'] = rank_within(T.A_a.values, br)
    miss = set(T.molecule_id.unique()) - set(nB)
    assert not miss, ('a121.head: n_B の無い分子', sorted(miss)[:5])
    T['n_B'] = T.molecule_id.map(nB).astype(np.int64)
    T['A_a_inB'] = T.A_a_rank.values <= T.n_B.values
    return T[COLS + [c for c in EXTRA if c in T.columns]].reset_index(drop=True)
