"""PROP-133 段 0: HOLDX の試す問いの計画 (どの構造のどの行で問いを作るか) と K-prov・K2 (数)・K3 (封印) (CPU、数分)。

規則 (PROP §2.1・論点 1・3・4、値の前に固定。改訂 10 の設計のまま):
  対象 = roles_v2 (casmi.roles.ROLES_VERSION) の role == 'sim' で source が holdx_* かつ q_excl == '' (兄弟の旗の 1 構造を落とす)
  C1 (問いだけ = D・B の側 / 構造ごと = C・B_s・K-set の側): roles_alloc の r95 (pool holdx) の C1 の候補のうち、
      K6 の表 (p134/k56/k6_up1、分母 2,333) に居て、h_c1 で C1 になる (n_nc_other > 0) かつ s_lib (問いの library に qrows と
      copy_rows 以外の行が無い) を満たす構造。問い = r95 の qrows の先頭 16 本 (K6 と同じ)、1 構造 1 問い。器 = h_c1 (問いの library を
      丸ごと隠し、別の library の写しでない参照を残す。cap なし)。数は p133-g7 の 549 / 517 と照らす (assert)
  C2 (構造ごとの側の全部、C1 の構造も含む): in_coco → C2a、COCONUT に居なければ C2b。
      PubChem に居ない構造も C2b の試す問いに入れる (使えるかは特徴の段)。pool から外す C2b (論点 4 (pr-0)) は作らない。行 = split_v2 の除外・label_conflict・num_peaks 0 を除き、adduct は test の 10 種、
      印 (gnps の ToF) の行は窓の内 (|ppm| < 10) だけ。問いの単位 = (構造, library)、1 構造 2 単位まで: 1 つ目 = 行の多い library、
      2 つ目 = 1 つ目と ctx (0 = [M+H]+ あり・1 = 負イオンだけ・2 = その他) の違う library を先に、同じなら行の多い library。
      k = J-alt の k_target (1〜16) から seed(gid) で、その library の行から seed(gid) で k 本 (ev1_panel・roles.unit_h と同じ種)
  enveda-180 (source holdx_e180、全部が構造ごとの側): enveda-180 の行 (上と同じ絞り) の単位 1 つから同じ行で C1 (h_c1) と C2b (h) の
      2 問い。C1 は別の library に写しでない参照が要る (無ければ使えない問い = 特徴の段で落ちる、K2 で数える)
K-prov (止める線、1 行でも外れたら SystemExit): (a) 問いの行 ⊆ spectra.excl (問いだけ = query/copy、構造ごと = struct)
  (b) 構造ごとの側の key ⊆ excl_keys (c) 前段の学習の入口の封印の記録 (up1_chain.sh の --exclude-rows・3 つの入口の
  assert_upstream_sealed の行・up1 の log の起動行・up1_outputs.json の重みの sha = 今の重み)
K3: 全部の学習の問いの key で assert_sealed_queries (FC1・EV1 の塊と Tc ≥ 0.85)、守り 3 つ (MM2-A・MB32・E180、p114/member) の正解との
  key 一致・Tc ≥ 0.85 (当たった構造は値の前に外す = 計画から落とし、数を記す)
出力: data/processed/p133/hx/plan.parquet (git 外、問いごとの行)・experiments/evidence/p133-s0/{kprov,k2,k3}.json (数だけ)
usage: scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p133/q_hx_plan.py
"""
import hashlib, json, os, re, sys, zlib

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'src')); sys.path.insert(0, os.path.join(ROOT, 'scripts/p134'))
import casmi.roles as CR  # noqa: E402
from casmi import metric  # noqa: E402
from casmi.pool import ADDUCT_SHIFT, neutral_mass  # noqa: E402
from roles import WK  # noqa: E402

PR = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed')
SPLIT = os.path.join(PR, 'splits/split_v2'); RV = str(CR.RV)
# 司令の判断 2026-11-09 (ii): 印の行だけでなく全 library で |ppm| < 10 の行だけから問いの単位を選び直す (P133_RESEL=1、出力は p133/hx2・evidence は p133-s0/resel)。
#   既定 (env 無し) は 11-08 の規則のまま (p133/hx の計画を作り直す用)
RESEL = os.environ.get('P133_RESEL') == '1'
OUT = os.path.join(PR, 'p133/hx2' if RESEL else 'p133/hx'); EV = os.path.join(ROOT, 'experiments/evidence/p133-s0' + ('/resel' if RESEL else ''))
NP_SRC = ('holdx_np1', 'holdx_np2', 'holdx_np1_c2a_sup', 'holdx_np1_ht_coco')
QCAP = 16


def seed(gid):   # roles.py・ev1_panel の seed と同じ
    return np.random.default_rng(zlib.crc32(f'{gid}#p134'.encode()) & 0xffffffff)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def rows_table(gids):
    r = pd.read_parquet(os.path.join(SPLIT, 'rows.parquet'), columns=['row', 'group_id', 'ingest_lib', 'label_conflict'])
    ex = set(pd.read_parquet(os.path.join(SPLIT, 'excluded_rows.parquet'))['row'])
    meta = pd.read_parquet(os.path.join(PR, 'train_meta.parquet'),
                           columns=['row', 'num_peaks', 'adduct', 'ionization_mode', 'instrument_type', 'precursor_mz'])
    r = r[r.group_id.isin(gids)]
    rc = r[~r.label_conflict.fillna(False).astype(bool) & ~r.row.isin(ex)].merge(meta, on='row')
    rc = rc[rc.num_peaks > 0].copy()
    g = pd.read_parquet(os.path.join(SPLIT, 'groups.parquet'), columns=['group_id', 'mono_mass']).drop_duplicates('group_id').set_index('group_id')
    nm = neutral_mass(rc.precursor_mz.values.astype(np.float64), rc.adduct.values)
    rc['ppm'] = (g.mono_mass.reindex(rc.group_id).values - nm) / nm * 1e6
    rc['ht'] = (rc.ingest_lib == 'gnps') & (rc.instrument_type == 'ToF')
    win = np.abs(rc.ppm) < 10
    rc['ok'] = rc.adduct.isin(set(ADDUCT_SHIFT)) & (win if RESEL else (~rc.ht | win))
    return rc


def ctx_of(d):
    return 0 if (d.adduct == '[M+H]+').any() else (1 if (d.ionization_mode != 'positive').all() else 2)


def c2_units(gid, d, ks, nmax=2):
    """(library, rows) を 1 構造 2 つまで"""
    d = d[d.ok.values]
    if not len(d):
        return []
    libs = [(lib, len(x), ctx_of(x), x) for lib, x in d.groupby('ingest_lib')]
    libs.sort(key=lambda t: (-t[1], t[0]))
    pick = [libs[0]]
    rest = libs[1:]
    if rest and nmax >= 2:
        diff = [t for t in rest if t[2] != libs[0][2]]
        pick.append((diff or rest)[0])
    rng = seed(gid); out = []
    for lib, n, cx, x in pick:
        kk = int(min(n, rng.choice(ks)))
        rr = np.sort(x.row.values)
        out.append((lib, cx, np.sort(rr[rng.choice(n, kk, replace=False)])))
    return out


def kprov_c():
    """(c) 前段の学習の入口の封印の記録"""
    rec, ok = {}, True
    ch = open(os.path.join(ROOT, 'scripts/p134/up1_chain.sh')).read()
    rec['up1_chain_exclude_rows'] = '--exclude-rows' in ch and '--exclude-keys' in ch and '--no-j-filter' in ch
    ent = {'scripts/p008_fpnet.py': 'assert_upstream_sealed(rows=self.row', 'scripts/p102_dft.py': 'R.assert_upstream_sealed(rows=wtr[D.tr]',
           'scripts/p102_s1_fragnet.py': "R.assert_upstream_sealed(rows=[x['spec'] for x in sets]"}
    for f, pat in ent.items():
        L = open(os.path.join(ROOT, f)).read().split('\n')
        hit = [i + 1 for i, l in enumerate(L) if pat in l]
        rec[f'entry:{f}'] = hit; ok &= bool(hit)
    lg = os.path.join(PR, 'p134/logs')
    logs = {}
    for f in ('up1_q_s7_single.log', 'up1_q_s7_merged.log', 'up1_q_s17_single.log', 'up1_q_s17_merged.log', 'up1_dft_s11.log', 'up1_fn.log'):
        p = os.path.join(lg, f)
        t = open(p, errors='replace').read() if os.path.exists(p) else ''
        logs[f] = dict(exists=bool(t), exclude_rows=('exclude-rows' in t or 'exclude_rows' in t or 'roles_v1' in t), sealed_error=('SealedError' in t))
    rec['up1_logs'] = logs
    W = json.load(open(os.path.join(ROOT, 'experiments/evidence/p134-up/up1_outputs.json')))
    wsha = {}
    for rel, h in W.items():
        p = os.path.join(PR, rel)
        cur = sha(open(p, 'rb').read()) if os.path.exists(p) else None
        wsha[rel] = dict(recorded=h[:16], now=(cur or '')[:16], match=(cur == h))
        ok &= cur == h
    rec['weights_sha'] = wsha
    ok &= rec['up1_chain_exclude_rows'] and not any(v['sealed_error'] for v in logs.values())
    rec['ok'] = bool(ok)
    return rec


def main():
    assert metric.rdkit_version_ok()
    assert CR.ROLES_VERSION == 'roles_v2', CR.ROLES_VERSION
    S = pd.read_parquet(os.path.join(RV, 'structs.parquet'))
    sp = pd.read_parquet(os.path.join(RV, 'spectra.parquet'), columns=['row', 'group_id', 'library', 'excl', 'q_unit', 'copy_grp'])
    assert (sp.row.values == np.arange(len(sp))).all()
    EK = set(pd.read_parquet(os.path.join(RV, 'excl_keys.parquet')).key)
    X = S[(S.role == 'sim') & S.source.astype(str).str.startswith('holdx_')].copy()
    assert len(X) == 9180, len(X)
    n_flag = int((X.q_excl != '').sum()); X = X[X.q_excl == '']
    assert n_flag == 1 and len(X) == 9179, (n_flag, len(X))
    assert set(X.source) == set(NP_SRC) | {'holdx_e180'}, set(X.source)
    pan = pd.read_parquet(os.path.join(SPLIT, 'panels.parquet'))
    ks = pan[pan.panel == 'J-alt'].k_target.dropna().astype(int).clip(1, 16).values
    rc = rows_table(set(X.group_id))
    byg = {int(g): d for g, d in rc.groupby('group_id')}
    lib = sp.library.values; excl = sp.excl.values
    gid_rows = sp.groupby('group_id').indices
    P = []   # 計画の行
    # ---------------- C1
    r95 = pd.read_parquet(os.path.join(WK, 'r95.parquet'))
    rh = r95[r95.pool == 'holdx'].drop_duplicates('group_id')[['group_id', 'n_nc_other', 'n_nc_same', 'qrows', 'copy_rows']]
    k6 = pd.read_parquet(os.path.join(PR, 'p134/k56/k6_up1.parquet'))
    k6g = set((k6.group_id if 'group_id' in k6 else k6.index).astype(int))
    assert len(k6g) == 2333, len(k6g)
    c = X[X.source.isin(NP_SRC)].merge(rh, on='group_id', how='inner')
    c = c[((c.n_nc_other + c.n_nc_same) > 0) & c.group_id.isin(k6g)].copy()
    def other_in_qlib(x):
        qr = np.asarray(x.qrows, np.int64); cp = set(int(v) for v in x.copy_rows)
        ql = set(lib[qr].tolist()); qs = set(qr.tolist())
        rows = gid_rows.get(x.group_id, np.zeros(0, np.int64))
        return int(sum(1 for v in rows if lib[v] in ql and int(v) not in qs and int(v) not in cp))
    c['n_other_qlib'] = [other_in_qlib(x) for x in c.itertuples()]
    c['hc1_ok'] = c.n_nc_other > 0; c['sel'] = c.n_other_qlib == 0
    cnt_c1 = {f'{h}|hc1={a}|sel={b}': int(v) for (h, a, b), v in c.groupby(['holdout', 'hc1_ok', 'sel']).size().items()}
    C1 = c[c.hc1_ok & c.sel]
    nq, ns = int((C1.holdout == 'query').sum()), int((C1.holdout == 'struct').sum())
    assert (nq, ns) == (549, 517), ('p133-g7 の 549 / 517 と食い違う', nq, ns)
    for x in C1.itertuples():
        q = np.asarray(list(x.qrows)[:QCAP], np.int64)
        P.append(dict(group_id=int(x.group_id), kind='c1q' if x.holdout == 'query' else 'c1s', side=x.holdout, layer='C1',
                      library=str(lib[q[0]]), n_libs_q=len(set(lib[q].tolist())), rows=q.tolist(), hide='h_c1',
                      n_nc_other=int(x.n_nc_other)))
    # ---------------- C2 (構造ごとの側の天然物型)
    s2 = X[X.source.isin(NP_SRC) & (X.holdout == 'struct')]
    # COCONUT に居なければ C2b の試す問い (PubChem に居ない構造も作る = 設計の試す ~3,900。正解が A の集合に居ない問いは特徴の段で外れる)
    s2 = s2.assign(lay2=np.where(s2.in_coco == True, 'C2a', 'C2b'))  # noqa: E712
    n_c3 = int(((s2.lay2 == 'C2b') & (s2.in_pubchem != True)).sum()); n_nounit = 0  # noqa: E712
    for x in s2.itertuples():
        us = c2_units(int(x.group_id), byg.get(int(x.group_id), rc.iloc[:0]), ks)
        n_nounit += not us
        for j, (lb, cx, rr) in enumerate(us):
            P.append(dict(group_id=int(x.group_id), kind=x.lay2.lower(), side='struct', layer=x.lay2, library=lb, ctx=cx, unit=j,
                          rows=rr.tolist(), hide='h'))
    # ---------------- enveda-180
    e = X[X.source == 'holdx_e180']
    assert (e.holdout == 'struct').all()
    n_e_nounit = 0
    for x in e.itertuples():
        d = byg.get(int(x.group_id), rc.iloc[:0]); d = d[d.ingest_lib.values == 'enveda-180']
        us = c2_units(int(x.group_id), d, ks, nmax=1)
        if not us:
            n_e_nounit += 1; continue
        lb, cx, rr = us[0]
        for kd, ly, hd in (('e180c1', 'C1', 'h_c1'), ('e180c2b', 'C2b', 'h')):
            P.append(dict(group_id=int(x.group_id), kind=kd, side='struct', layer=ly, library=lb, ctx=cx, unit=0, rows=rr.tolist(), hide=hd))
    PL = pd.DataFrame(P)
    PL = PL.merge(X[['group_id', 'key', 'smiles_orig', 'source', 'cluster', 'fold', 'np_score', 'nlib', 'in_coco', 'in_pubchem',
                     'in_msg', 'e1_learned', 'e1_sib']], on='group_id', how='left')
    assert PL.key.notna().all() and (PL.rows.map(len) > 0).all()
    # ---------------- K-prov
    kp = {'n_queries': int(len(PL))}
    allrows = np.concatenate([np.asarray(a, np.int64) for a in PL.rows])
    side_of = np.repeat(PL.side.values, PL.rows.map(len).values)
    ex_rows = excl[allrows]
    a_q = np.isin(ex_rows[side_of == 'query'], ['query', 'copy'])
    a_s = ex_rows[side_of == 'struct'] == 'struct'
    kp['a_query_rows'] = dict(n=int(len(a_q)), bad=int((~a_q).sum()))
    kp['a_struct_rows'] = dict(n=int(len(a_s)), bad=int((~a_s).sum()))
    gid_of_row = sp.group_id.values[allrows]
    kp['a_row_gid_mismatch'] = int((gid_of_row != np.repeat(PL.group_id.values, PL.rows.map(len).values)).sum())
    sk = set(PL.key[PL.side == 'struct'])
    kp['b_struct_keys'] = dict(n=len(sk), not_in_excl_keys=len(sk - EK))
    qk = set(PL.key[PL.side == 'query'])
    kp['query_keys_in_excl_keys'] = len(qk & EK)   # 問いだけの側は excl_keys に居ない (前段が学んでよい)
    kp['c_upstream'] = kprov_c()
    # 記録の列: 前段 (up1) が学んだ行 (spectra.excl == '') の数 = 規則の上限 (train − excl)、問いの library / 別の library
    learned = excl == ''
    def lrec(x):
        rr = gid_rows.get(x.group_id, np.zeros(0, np.int64)); lr = rr[learned[rr]]
        ql = set(lib[np.asarray(x.rows, np.int64)].tolist())
        same = int(sum(1 for v in lr if lib[v] in ql))
        return len(lr), same, len(lr) - same
    L3 = np.array([lrec(x) for x in PL.itertuples()])
    PL['up_learned'], PL['up_learned_samelib'], PL['up_learned_otherlib'] = L3[:, 0], L3[:, 1], L3[:, 2]
    PL['up_count_basis'] = 'rule_upper (train − spectra.excl)'
    kp['record_by_side'] = {s: dict(n=int(len(d)), share_any_learned=float((d.up_learned > 0).mean()),
                                    share_samelib_learned=float((d.up_learned_samelib > 0).mean()),
                                    share_otherlib_learned=float((d.up_learned_otherlib > 0).mean()),
                                    q50_otherlib=float(d.up_learned_otherlib.median()))
                            for s, d in PL.groupby('kind')}
    stop = []
    if kp['a_query_rows']['bad'] or kp['a_struct_rows']['bad'] or kp['a_row_gid_mismatch']:
        stop.append('(a) 問いの行 ⊆ spectra.excl')
    if kp['b_struct_keys']['not_in_excl_keys']:
        stop.append('(b) 構造ごとの側の key ⊆ excl_keys')
    if not kp['c_upstream']['ok']:
        stop.append('(c) 前段の封印の記録')
    if (PL[PL.side == 'struct'].up_learned > 0).any():
        stop.append('(a′) 構造ごとの側の構造の行を前段が学んでいる')
    kp['stop'] = stop
    os.makedirs(EV, exist_ok=True)
    json.dump(kp, open(os.path.join(EV, 'kprov.json'), 'w'), ensure_ascii=False, indent=1)
    print('[K-prov]', json.dumps({k: v for k, v in kp.items() if k != 'c_upstream'}, ensure_ascii=False)[:1500], flush=True)
    print('[K-prov c]', json.dumps(kp['c_upstream'], ensure_ascii=False)[:1500], flush=True)
    if stop:
        raise SystemExit(f'K-prov の止める線: {stop}')
    # ---------------- K3 封印
    k3 = {}
    keys = sorted(set(PL.key)); smi = dict(zip(PL.key, PL.smiles_orig))
    k3['sealed'] = CR.assert_sealed_queries(keys, where='p133 HOLDX の試す問い', smiles=smi)
    M = pd.read_parquet(os.path.join(PR, 'p114/member.parquet'))
    G = M[M.lane.isin(['mm2a_0', 'mm2a_1', 'mm2a_2', 'mb32', 'e180_400', 'rest_0', 'rest_1', 'rest_2'])]
    gk = {}
    for s_, ln in zip(G.smiles, G.lane):
        k = metric.metric_key(s_)
        if k:
            gk.setdefault(k, set()).add('MM2-A' if ln.startswith('mm2a') else 'MB32' if ln == 'mb32' else 'E180')
    from rdkit import DataStructs
    gfp = [f for f in CR._fps(list(G.smiles.astype(str))) if f is not None]
    gl = [('MM2-A' if ln.startswith('mm2a') else 'MB32' if ln == 'mb32' else 'E180') for ln, f in zip(G.lane, CR._fps(list(G.smiles.astype(str)))) if f is not None]
    hitk = {k: sorted(gk[k]) for k in keys if k in gk}
    hitt = {}
    for k, f in zip(keys, CR._fps([smi[k] for k in keys])):
        if f is None:
            continue
        sim = np.asarray(DataStructs.BulkTanimotoSimilarity(f, gfp))
        if (sim >= CR.TC_SIB).any():
            hitt[k] = sorted(set(gl[i] for i in np.where(sim >= CR.TC_SIB)[0]))
    k3['guard_key_hits'] = {g: sum(1 for v in hitk.values() if g in v) for g in ('MM2-A', 'MB32', 'E180')}
    k3['guard_tc_hits'] = {g: sum(1 for v in hitt.values() if g in v) for g in ('MM2-A', 'MB32', 'E180')}
    drop = set(hitk) | set(hitt)
    k3['guard_drop_structs'] = len(drop)
    k3['guard_drop_queries_by_kind'] = PL[PL.key.isin(drop)].kind.value_counts().to_dict()
    k3['e1_sib_structs'] = int(PL.drop_duplicates('group_id').e1_sib.fillna(False).astype(bool).sum())
    PL = PL[~PL.key.isin(drop)].reset_index(drop=True)
    json.dump(k3, open(os.path.join(EV, 'k3.json'), 'w'), ensure_ascii=False, indent=1, default=str)
    print('[K3]', json.dumps(k3, ensure_ascii=False, default=str)[:1200], flush=True)
    # ---------------- K2 数 (試す問い。使える問い = 正解が A の集合に入る物は特徴の段で数える)
    k2 = dict(n_queries=int(len(PL)), by_kind=PL.kind.value_counts().to_dict(),
              structs_by_kind=PL.drop_duplicates(['group_id', 'kind']).kind.value_counts().to_dict(),
              c1_candidates=cnt_c1, n_c2b_structs_not_in_pubchem=n_c3,
              c2b_queries_in_pubchem=int((PL.kind.eq('c2b') & PL.in_pubchem.eq(True)).sum()), n_c2_struct_no_unit=n_nounit, n_e180_no_unit=n_e_nounit,
              units_per_struct={k: float(len(d) / d.group_id.nunique()) for k, d in PL.groupby('kind')},
              ctx_by_kind={k: d.ctx.value_counts().sort_index().to_dict() for k, d in PL[PL.ctx.notna()].groupby('kind')},
              n_spec_q50={k: float(d.rows.map(len).median()) for k, d in PL.groupby('kind')})
    # C1 の 2 集合の偏りの表 (値の前、NP・nlib・参照の本数・前段の写しでない学習の行・問いの本数・adduct の [M+H]+)
    mh = dict(zip(rc.row, rc.adduct == '[M+H]+'))
    def bias(d):
        qd = lambda s: dict(q25=float(s.quantile(.25)), q50=float(s.median()), q75=float(s.quantile(.75)))  # noqa: E731
        return dict(n=int(len(d)), np_score=qd(d.np_score), nlib=qd(d.nlib), n_nc_other=qd(d.n_nc_other), n_q=qd(d.rows.map(len)),
                    up_learned_otherlib=qd(d.up_learned_otherlib), share_mh=float(np.mean([any(mh.get(v, False) for v in r) for r in d.rows])),
                    share_e1_sib=float(d.e1_sib.fillna(False).astype(bool).mean()))
    k2['c1_bias'] = {k: bias(PL[PL.kind == k]) for k in ('c1q', 'c1s')}
    k2['c1_n_N'] = int(min((PL.kind == 'c1q').sum(), (PL.kind == 'c1s').sum()))
    # C⁻・D⁻ で抜く C2 の問い = C の C1 の構造の C2
    c1s_g = set(PL.group_id[PL.kind == 'c1s'])
    k2['c2_of_c1s_structs'] = PL[PL.kind.isin(['c2a', 'c2b']) & PL.group_id.isin(c1s_g)].kind.value_counts().to_dict()
    json.dump(k2, open(os.path.join(EV, 'k2.json'), 'w'), ensure_ascii=False, indent=1, default=str)
    print('[K2]', json.dumps(k2, ensure_ascii=False, default=str)[:2500], flush=True)
    os.makedirs(OUT, exist_ok=True)
    PL['qid'] = [f'X{k}_{g}_{u}' for k, g, u in zip(PL.kind, PL.group_id, PL.get('unit', pd.Series(0, index=PL.index)).fillna(0).astype(int))]
    assert not PL.qid.duplicated().any()
    PL.drop(columns=['smiles_orig']).to_parquet(os.path.join(OUT, 'plan.parquet'), index=False)
    print('[plan]', len(PL), sha(open(os.path.join(OUT, 'plan.parquet'), 'rb').read())[:16], flush=True)


if __name__ == '__main__':
    main()
