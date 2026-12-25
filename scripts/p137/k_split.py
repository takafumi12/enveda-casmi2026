"""PROP-137 段 0 K-split: np-examples の 241 構造 (EV1.C1 の半分) を 2 つに割る器 (§2.2)。正解の順位・点は読まない。

単位 = 群: 241 構造を roles_v2 の塊 (cluster) と ECFP4 Tc >= 0.85 の直接の近傍の union-find でまとめた物 (200 を超える成分でも
近い np どうしを両側に分けない)。群の id = 群の中の最小の key。半分 = sha256(salt + '#' + 群の id) の上位 1 ビット。
salt は p137-npx-r1〜r5 を値の前に固定。assert で落ちた salt は記録して r6… に替える (値を見て替えない)。

assert (割る対象の 241 の中で):
  (a) 半分の構造数がどちらも 105〜136
  (b) 両側の構造の間の Tc の最大 < 0.85 (群の作りで成り立つはず、実測で確かめる)
  (c) 既存の割りとの連関 |φ| < 0.2 (群の単位): HOLDX の側 crc(f'{c}#p134h') % 2・H の 5 割り crc(f'{c}#p133f') % 5 (Cramér の V)・
      133 の K-set sha_bit(f'{c}#p133k2')。c = 群の代表の塊 (群の中の最小の cluster)
  (d) 参照の本数の帯 (<=10 / 11〜100 / >100、up1 の学習に残る行 = spectra.excl == '')・問いの主な adduct ([M+H]+ / [M-H]- / ほか)・
      ctx (問いのイオンの向き 0 = 正だけ・1 = 負だけ・2 = 両方) の構成の差 (割合の差の最大) <= 0.15
  (e) crc32 の割りの連動 (memory crc32-parity-split-collides-same-length-suffix) は sha256 なので起きないが、salt どうしの φ も記録する

出力: data/processed/p137/k_split.parquet (構造ごとの群・半分、git 外) と evidence の k_split.json (数と sha だけ)。
起動: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p137/k_split.py
"""
import hashlib
import json
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import DataStructs

from casmi import roles as RO

D = Path('/path/to/enveda/data/processed').resolve()
OUT = D / 'p137'
EV = Path(__file__).resolve().parents[2] / 'experiments/evidence/p137-s0'
TC = RO.TC_SIB
SALTS0 = [f'p137-npx-r{i}' for i in range(1, 6)]
N_NEED = 5


def crc(s):
    return zlib.crc32(str(s).encode())


def sha_bit(s):
    return int.from_bytes(hashlib.sha256(str(s).encode()).digest()[:8], 'big') >> 63


def phi(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    if a.std() == 0 or b.std() == 0:
        return float('nan')
    return float(np.corrcoef(a, b)[0, 1])


def cramers_v(a, b):
    ct = pd.crosstab(np.asarray(a), np.asarray(b)).values.astype(float)
    n = ct.sum(); e = ct.sum(1, keepdims=True) * ct.sum(0, keepdims=True) / n
    chi2 = ((ct - e) ** 2 / e).sum()
    k = min(ct.shape) - 1
    return float(np.sqrt(chi2 / (n * k))) if k > 0 else float('nan')


def load():
    S = pd.read_parquet(RO.RV / 'structs.parquet', columns=['group_id', 'key', 'smiles_orig', 'cluster', 'role', 'source'])
    np_ = S[S.source == 'np_examples'].reset_index(drop=True)
    assert len(np_) == 241 and np_.key.is_unique and (np_.role == 'dev').all(), len(np_)
    SP = pd.read_parquet(RO.RV / 'spectra.parquet', columns=['row', 'group_id', 'excl'])
    SP = SP[SP.group_id.isin(set(np_.group_id))]
    nref = SP[SP.excl == ''].groupby('group_id').size()
    q = SP[SP.excl == 'query']
    M = pd.read_parquet(D / 'train_meta.parquet', columns=['row', 'adduct', 'ionization_mode'])
    q = q.merge(M, on='row', how='left')
    assert q.adduct.notna().all() and len(q) > 1000, len(q)
    np_['nref'] = np_.group_id.map(nref).fillna(0).astype(int)
    ad = q.groupby('group_id').adduct.agg(lambda x: x.value_counts().index[0])
    np_['adduct'] = np_.group_id.map(ad).map(lambda a: a if a in ('[M+H]+', '[M-H]-') else 'other')
    io = q.groupby('group_id').ionization_mode.agg(lambda x: tuple(sorted(set(x))))
    np_['ctx'] = np_.group_id.map(io).map(lambda t: 2 if len(t) == 2 else (0 if t == ('positive',) else 1))
    assert np_.adduct.notna().all() and np_.ctx.notna().all(), '問いの行の無い構造'
    np_['ref_band'] = pd.cut(np_.nref, [-1, 10, 100, 10 ** 9], labels=['<=10', '11-100', '>100']).astype(str)
    return np_


def groups(np_):
    fps = RO._fps(np_.smiles_orig.tolist())
    n = len(np_)
    par = list(range(n))

    def f(i):
        while par[i] != i:
            par[i] = par[par[i]]; i = par[i]
        return i

    def u(i, j):
        a, b = f(i), f(j)
        if a != b:
            par[a] = b
    sim = np.array([DataStructs.BulkTanimotoSimilarity(fps[i], fps) for i in range(n)])
    cl = np_.cluster.tolist()
    n_tc = 0
    for i in range(n):
        for j in range(i + 1, n):
            if isinstance(cl[i], str) and cl[i] == cl[j]:
                u(i, j)
            if sim[i, j] >= TC:
                u(i, j); n_tc += 1
    root = [f(i) for i in range(n)]
    gid = {}
    for i, r in enumerate(root):
        gid.setdefault(r, []).append(np_.key[i])
    gname = {r: min(v) for r, v in gid.items()}
    np_['grp'] = [gname[r] for r in root]
    rep_cl = np_.groupby('grp').cluster.agg(lambda x: min(str(c) for c in x))
    np_['grp_cluster'] = np_.grp.map(rep_cl)
    return np_, sim, n_tc


def comp_diff(np_, half, col):
    a = np_[half == 0][col].value_counts(normalize=True)
    b = np_[half == 1][col].value_counts(normalize=True)
    idx = a.index.union(b.index)
    return float((a.reindex(idx, fill_value=0) - b.reindex(idx, fill_value=0)).abs().max())


def check(np_, sim, salt):
    g = np_.drop_duplicates('grp')
    gh = {k: sha_bit(f'{salt}#{k}') for k in g.grp}
    half = np_.grp.map(gh).values
    n0, n1 = int((half == 0).sum()), int((half == 1).sum())
    cross = float(sim[np.ix_(half == 0, half == 1)].max())
    gb = g.grp.map(gh).values
    c = g.grp_cluster
    assoc = dict(holdx_p134h=phi(gb, c.map(lambda x: crc(f'{x}#p134h') % 2)),
                 h5_p133f_cramer=cramers_v(gb, c.map(lambda x: crc(f'{x}#p133f') % 5)),
                 kset_p133k2=phi(gb, c.map(lambda x: sha_bit(f'{x}#p133k2'))))
    comp = {col: comp_diff(np_, half, col) for col in ('ref_band', 'adduct', 'ctx')}
    fails = []
    if not (105 <= n0 <= 136 and 105 <= n1 <= 136):
        fails.append(f'(a) 半分の数 {n0}/{n1}')
    if cross >= TC:
        fails.append(f'(b) 両側の Tc の最大 {cross:.3f}')
    for k, v in assoc.items():
        if not np.isfinite(v) or abs(v) >= 0.2:
            fails.append(f'(c) {k} {v:.3f}')
    for k, v in comp.items():
        if v > 0.15:
            fails.append(f'(d) {k} {v:.3f}')
    return half, dict(salt=salt, n_half=[n0, n1], n_grp_half=[int((gb == 0).sum()), int((gb == 1).sum())],
                      cross_tc_max=cross, assoc=assoc, comp_diff=comp, fails=fails, ok=not fails)


def main():
    np_ = load()
    np_, sim, n_tc = groups(np_)
    rep = dict(prop='PROP-137', stage='段 0 K-split', n_struct=len(np_), n_grp=int(np_.grp.nunique()),
               grp_size=np_.grp.value_counts().value_counts().sort_index().to_dict(), n_tc_pairs=n_tc,
               n_cluster=int(np_.cluster.nunique()), ref_band=np_.ref_band.value_counts().to_dict(),
               adduct=np_.adduct.value_counts().to_dict(), ctx=np_.ctx.value_counts().to_dict(),
               rule="half = sha256(f'{salt}#{grp}') の上位 1 ビット、grp = 塊 ∪ Tc>=0.85 の union-find の最小 key", salts=[])
    halves = {}
    i = 0
    while len(halves) < N_NEED:
        i += 1
        assert i <= 20, '20 個の salt で 5 つ揃わない (司令へ)'
        salt = f'p137-npx-r{i}'
        h, r = check(np_, sim, salt)
        rep['salts'].append(r)
        if r['ok']:
            halves[salt] = h
    rep['used_salts'] = list(halves)
    rep['rejected_salts'] = [r['salt'] for r in rep['salts'] if not r['ok']]
    ks = list(halves)
    rep['salt_pair_phi'] = {f'{a}|{b}': phi(halves[a], halves[b]) for j, a in enumerate(ks) for b in ks[j + 1:]}
    for s, h in halves.items():
        np_[s] = h
    OUT.mkdir(parents=True, exist_ok=True)
    tab = np_[['group_id', 'key', 'grp', 'grp_cluster', 'nref', 'ref_band', 'adduct', 'ctx'] + ks]
    tab.to_parquet(OUT / 'k_split.parquet', index=False)
    # 割りの sha (器が受ける CrossSplit の照合に使う): salt ごとに (半分 0 の key の並び, 半分 1 の key の並び)
    rep['split_sha'] = {s: hashlib.sha256(json.dumps([sorted(tab.key[tab[s] == 0]), sorted(tab.key[tab[s] == 1])]).encode()).hexdigest()
                        for s in ks}
    rep['np_keys_sha'] = hashlib.sha256(json.dumps(sorted(tab.key)).encode()).hexdigest()
    rep['table_path'] = str(OUT / 'k_split.parquet')
    EV.mkdir(parents=True, exist_ok=True)
    json.dump(rep, open(EV / 'k_split.json', 'w'), ensure_ascii=False, indent=1, default=str)
    print(json.dumps({k: rep[k] for k in ('n_struct', 'n_grp', 'grp_size', 'n_tc_pairs', 'ref_band', 'adduct', 'ctx',
                                          'used_salts', 'rejected_salts')}, ensure_ascii=False, default=str))
    for r in rep['salts']:
        print(r['salt'], r['n_half'], round(r['cross_tc_max'], 3), {k: round(v, 3) for k, v in r['assoc'].items()},
              {k: round(v, 3) for k, v in r['comp_diff'].items()}, r['fails'])


if __name__ == '__main__':
    sys.exit(main())
