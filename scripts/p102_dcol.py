"""PROP-102 段 2: PROP-100 の own 経路の保存物 (行・MB116・E180・jnp_c1) の D の列を、自前の D (p102-s2 の dft_ema.pt) で作り直す (.venv_fwd、GPU)。

engine 1 の候補 (C) は D に依存しない (own 経路の engine bank は Q、fe_v4 の D は model_views でしか使われない) ので、engine を回し直さず、
保存物の候補 (pid・smiles) と query の spectrum から model_views の D 依存の 7 列だけを計算し直す:
  D7 = fzD_gap・fzD_rank・fzD_z・rank_spread・rank_worst・fzABD_gap・fzABD_rank (fams/model_views.compute と同じ式)
A・B = Q s7・Q s17 (p100_rows.QCtx、pubfp の前処理)、D = fpnet6.ModelBank (NB の V1FE と同じ読み方・同じ v6_items)。
候補の FP = pool の行は P.fps、生成物は chem.raw_fingerprint(smiles)[P.bits] (Engine.generate と同じ)。

[I5] 同じ経路で fe_D (Ahmed) の列と AB6・NOD4 を計算し直し、保存物の M と一致することを確かめてから差し替える。
     一致しなければ (|差| > TOL の要素が 1 つでもある) その file は書かずに落とす。
[配線の欠け、10-24 に見つけた] PROP-100 の own 経路の保存物は、D7 のうち A・B・D の合成の 4 列 (ENS4 = fzABD_gap・fzABD_rank・
     rank_spread・rank_worst) が RK の位置で全部 0。p100_rows の cols = RK + AB6 + NOD4 で NOD4 が同じ名前のため、colpos (名前 → 最後の位置)
     が RK の値を NOD4 の位置に書き、それを NOD4 (A・B だけ) が上書きした。own-D の ranker (PROP-100・p102-s0) はこの 4 列を定数 0 で学び・採点した。
     I5 はこの 4 列が 0 であることを確かめる (再計算と比べない)。出力は 3 通り (腕は段 3 が選ぶ):
       own3d     : fzD の 3 列だけ自前の D に (ENS4 は 0 のまま = PROP-100 own-D と D だけが違う、isolation の腕)
       own3d_fix : 7 列とも自前の D の A・B・D で (ENS4 を埋める)
       feD_fix   : fzD の 3 列は fe_D のまま、ENS4 を fe_D の A・B・D で埋める (欠けを直すだけの対照)
[I4] D の logits が全ゼロの query の数・D の列が定数の group の数を数える。

出力: data/processed/p102/dcol/<variant>/{rows/rows,eval/<panel>}/<同じ file 名>.pkl (rec の M の D7 だけを差し替え、meta に dcol の記録)、
      data/processed/p102/dcol/check/<set>_<file>.json (I5・I4 の数え)
usage:
  CUDA_VISIBLE_DEVICES=$(scripts/gpu_pick.sh) CASMI_MEM_GB=0 scripts/run_limited.sh --cores 2 .venv_fwd/bin/python scripts/p102_dcol.py \
     --set mb116 [--files c0of4.pkl,...] [--limit 3]
"""
import argparse, glob, json, os, pickle, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
WT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(WT, 'data'))
AH = os.path.join(MAIN, 'processed/kaggle_assets/casmi26-p071-assets/casmi26-v4b-models')
sys.path.insert(0, os.path.join(AH, 'code'))
sys.path.insert(1, os.path.join(AH, 'code', 'fe_v4'))
import numpy as np, pandas as pd  # noqa: E402
import casmi  # noqa: E402  (Ahmed の casmi を先に読む: p100_rows が自前の src を sys.path に足しても衝突しない)
from casmi import chem, fpnet6  # noqa: E402
from casmi.pool import Pool  # noqa: E402
import ctxlib  # noqa: E402
from ctxlib import _rank_norm, _z  # noqa: E402
from v1engine import v6_items  # noqa: E402
sys.path.insert(0, HERE)
import p100_rows as R  # noqa: E402
assert os.path.dirname(casmi.__file__).startswith(os.path.join(AH, 'code')), casmi.__file__

P100 = os.path.join(MAIN, 'processed/p100')
OWN_D = os.path.join(MAIN, 'processed/p102/dft/own_d_s11/dft_ema.pt')
OWN_D_SHA = '4b638b82a6fca35723b7cd73de5a90c14732ed87dc5dbfd82677555d9e294a4e'
FE_D = os.path.join(AH, 'fe_D.pt')
OUT = os.path.join(MAIN, 'processed/p102/dcol')
VARIANTS = ('own3d', 'own3d_fix', 'feD_fix')
D7 = ['model_views__fzD_gap', 'model_views__fzD_rank', 'model_views__fzD_z', 'model_views__rank_spread', 'model_views__rank_worst',
      'model_views__fzABD_gap', 'model_views__fzABD_rank']
FZD3 = D7[:3]
ENS4 = D7[3:]
TOL = 2e-5
SETS = {'rows': os.path.join(P100, 'rows/own/rows'), 'mb116': os.path.join(P100, 'eval/own/mb116'),
        'e180_400': os.path.join(P100, 'eval/own/e180_400'), 'jnp_c1': os.path.join(P100, 'eval/own/jnp_c1')}
# PROP-103 段 2 (P1): engine 1 の出力の根・pool・出力の根を env で替える (既定は不変)。
#   P103_DCOL_SRC = eval/own/<panel> を持つ根 (例 data/processed/p103/s2/e1/p1)。pool は engine が使った work dir
#   (<SRC>/eval/own/<panel>/kroot_c0of*/kaggle/working/work = 資産の木の pool への link) をそのまま読む。P103_DCOL_OUT = 出力の根
WORKDIR = {}
if os.environ.get('P103_DCOL_SRC'):
    _s = os.path.realpath(os.environ['P103_DCOL_SRC'])
    SETS = {p: os.path.join(_s, 'eval/own', p) for p in ('mb116', 'e180_400', 'jnp_c1')}
    for p, d in SETS.items():
        w = sorted(glob.glob(os.path.join(d, 'kroot_c0of*/kaggle/working/work')))
        assert len(w) == 1 and os.path.exists(os.path.join(w[0], 'pool_fp.npy')), (p, w)
        WORKDIR[p] = w[0]
    # P2 (I11): <SRC>/rows/own/rows があれば行も (pool は行の work dir = 資産の木 assets_v1d の pool)
    _r = os.path.join(_s, 'rows/own/rows')
    if os.path.isdir(_r):
        SETS['rows'] = _r
        w = sorted(glob.glob(os.path.join(_r, 'kroot_c0of*/kaggle/working/work')))
        assert len(w) == 1 and os.path.exists(os.path.join(w[0], 'pool_fp.npy')), ('rows', w)
        WORKDIR['rows'] = w[0]
    OUT = os.path.realpath(os.environ['P103_DCOL_OUT'])
# PROP-103 段 2 (P2・I13): P103_OWN_D = 学び直した D の ckpt (decoy = pool_v1)、P103_OWN_D_SHA = その sha256 (起動側で固定して渡す)
if os.environ.get('P103_OWN_D'):
    OWN_D = os.path.realpath(os.environ['P103_OWN_D'])
    OWN_D_SHA = os.environ['P103_OWN_D_SHA']
# PROP-103 段 2 (P2): P103_DCOL_VARIANTS = 書く腕 (カンマ区切り、既定は 3 腕とも)。disk が足りないので P2 は own3d_fix だけ
if os.environ.get('P103_DCOL_VARIANTS'):
    VARIANTS = tuple(os.environ['P103_DCOL_VARIANTS'].split(','))
    assert set(VARIANTS) <= {'own3d', 'own3d_fix', 'feD_fix'} and VARIANTS, VARIANTS


def sha256(p):
    import hashlib
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def query_groups(st):
    """mid -> query の spectrum の DataFrame (p100_rows と同じ源)"""
    if st == 'rows':
        Q = pd.read_parquet(os.environ.get('P103_QUERIES') or os.path.join(P100, 'queries.parquet'))   # P2: queries_v1 (mid・drop は同じ)
        Q = Q[Q['drop'] == '']
        assert Q.molecule_id.is_unique
        out = {}
        for p, d in R.QPANELS.items():
            te = pd.read_parquet(os.path.join(d, 'test.parquet')); te['molecule_id'] = te.molecule_id.astype(str)
            want = set(Q.molecule_id[Q.panel == p])
            out.update({m: g for m, g in te.groupby('molecule_id', sort=False) if m in want})
        return out
    te = pd.read_parquet(os.path.join(R.COMPS[st], 'test.parquet')); te['molecule_id'] = te.molecule_id.astype(str)
    return dict(list(te.groupby('molecule_id', sort=False)))


def views(zs_list, zm_list, fp):
    """model_views.compute の D 依存の 7 列 + AB6 + NOD4 (A・B だけ)。zs_list[m] (n_s, nb)、zm_list[m] (n_m, nb)、m = A・B・D。"""
    c64 = fp.astype(np.float64)
    fz = []
    for zs, zm in zip(zs_list, zm_list):
        a = zs.astype(np.float64).mean(0) if zs.shape[0] else np.zeros(fp.shape[1])
        b = zm.astype(np.float64).mean(0) if zm.shape[0] else np.zeros(fp.shape[1])
        fz.append((c64 @ (0.5 * (a + b))).astype(np.float32).astype(np.float64))
    out = {}
    ranks = []
    for f, nm in zip(fz, 'ABD'):
        out[f'fz{nm}_gap'] = ((f - f.max()) / 100.0).astype(np.float32)
        r = _rank_norm(f); out[f'fz{nm}_rank'] = r.astype(np.float32); ranks.append(r)
        out[f'fz{nm}_z'] = _z(f)
    def ens(k):
        Rk = np.stack(ranks[:k]); fe = np.mean(fz[:k], 0)
        return dict(rank_spread=(Rk.max(0) - Rk.min(0)).astype(np.float32), rank_worst=Rk.max(0).astype(np.float32),
                    fzABD_gap=((fe - fe.max()) / 100.0).astype(np.float32), fzABD_rank=_rank_norm(fe).astype(np.float32))
    out.update(ens(3))
    nod = ens(2)
    return out, nod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', required=True, choices=list(SETS))
    ap.add_argument('--files', default='', help='カンマ区切り (既定 = 全部)')
    ap.add_argument('--limit', type=int, default=0, help='各 file の先頭 n query だけ (試し、出力は書かない)')
    a = ap.parse_args()
    import rdkit, torch
    assert rdkit.__version__ == '2025.03.6', rdkit.__version__
    assert torch.cuda.is_available()
    assert sha256(OWN_D) == OWN_D_SHA, '自前の D の sha が p102-s2 と違う'
    src = SETS[a.set]
    files = a.files.split(',') if a.files else sorted(os.path.basename(p) for p in glob.glob(os.path.join(src, 'c*of*.pkl')))
    assert files
    sub_ = 'rows/rows' if a.set == 'rows' else f'eval/{a.set}'
    ods = {v: os.path.join(OUT, v, sub_) for v in VARIANTS}
    for v in ods.values():
        os.makedirs(v, exist_ok=True)
    os.makedirs(os.path.join(OUT, 'check'), exist_ok=True)
    spec = WORKDIR.get(a.set) or (R.SPEC_JNP if a.set == 'jnp_c1' else R.SPEC_FULL)
    print('[dcol] pool の dir', spec, '→', os.path.realpath(os.path.join(spec, 'pool_meta.parquet')), flush=True)
    P = Pool(spec, load_frag=False, verbose=True)
    bits = np.asarray(P.bits)
    banks = {'feD': fpnet6.ModelBank([FE_D], device='cuda'), 'own': fpnet6.ModelBank([OWN_D], device='cuda')}
    for k, b in banks.items():
        assert int(b.nbits) == P.nbits == R.NB_Q, (k, b.nbits, P.nbits)
        print('[dcol] bank', k, json.dumps(b.describe()[0]), flush=True)
    res = type('Res', (), {})()
    res.cfg = type('Cfg', (), dict(max_query_spectra=16))()
    prep_fn = lambda sp: ctxlib.Resources.prepare(res, sp)
    qctx = R.QCtx('cuda')
    G = query_groups(a.set)
    fpc = {}
    for fn in files:
        outps = {v: os.path.join(ods[v], fn) for v in VARIANTS}
        if all(os.path.exists(o) for o in outps.values()) and not a.limit:
            print('[dcol] skip (既にある)', fn, flush=True); continue
        d = pickle.load(open(os.path.join(src, fn), 'rb'))
        REC, meta = d['rec'], d['meta']
        cols = meta['cols']
        # cols = RK_FEATS (160) + AB6 + NOD4 で、NOD4 (A・B だけ) は D7 の 4 本と同じ名前 → 位置で分ける (名前の dict にしない)
        nrk = len(cols) - len(R.AB6) - len(R.NOD4)
        assert nrk == 160 and cols[nrk:] == R.AB6 + R.NOD4, cols[nrk:]
        rkpos = {c: i for i, c in enumerate(cols[:nrk])}
        assert len(rkpos) == nrk and all(c in rkpos for c in D7), [c for c in D7 if c not in rkpos]
        CHK = [(c, rkpos[c], 'ref') for c in FZD3] + [(c, rkpos[c], 'zero') for c in ENS4] + [(c, nrk + i, 'ref') for i, c in enumerate(R.AB6)] + \
              [(c + '__nod', nrk + len(R.AB6) + i, 'nod') for i, c in enumerate(R.NOD4)]
        chk = [c for c, _, _ in CHK]
        mids = list(dict.fromkeys(m for m, _ in REC))
        if a.limit:
            mids = mids[:a.limit]
        st = dict(groups=0, queries=0, cand=0, gen=0, gen_fp_none=0, d_zero_own=0, d_zero_feD=0, const_own=0, const_feD=0,
                  maxdiff={c: 0.0 for c in chk}, nbad={c: 0 for c in chk}, own_minus_feD_mean_abs={c: 0.0 for c in D7})
        t0 = time.time()
        NEW = {v: {} for v in VARIANTS}
        for qi, mid in enumerate(mids):
            g = G[mid].reset_index(drop=True)
            spectra = R.spectra_of(g, chem, np)
            prep = prep_fn(spectra)
            items_s, items_m = v6_items(prep)
            qctx.set_query(g.iloc[:16])
            assert len(items_s) == qctx.n and [int(it['mode']) for it in items_m] == qctx.modes, mid
            zD = {}
            for k, b in banks.items():
                s, _ = b.logits_el_each(items_s); m, _ = b.logits_el_each(items_m)
                zD[k] = (s[0], m[0])
                if not (np.abs(s).sum() > 0 or np.abs(m).sum() > 0):
                    st[f'd_zero_{k}'] += 1
            st['queries'] += 1
            for key in [k for k in REC if k[0] == mid]:
                r = REC[key]
                pid = np.asarray(r['pid'], np.int64)
                fp = np.zeros((len(pid), P.nbits), np.float32)
                pi = np.flatnonzero(pid >= 0)
                if len(pi):
                    fp[pi] = P.fps(pid[pi])
                for j in np.flatnonzero(pid < 0):
                    smi = r['smiles'][j]
                    if smi not in fpc:
                        f = chem.raw_fingerprint(smi)
                        fpc[smi] = None if f is None else f[bits].astype(np.float32)
                    if fpc[smi] is None:
                        st['gen_fp_none'] += 1
                    else:
                        fp[j] = fpc[smi]
                    st['gen'] += 1
                zs_ab = [qctx.S[7], qctx.S[17]]; zm_ab = [qctx.M[7], qctx.M[17]]
                ref, nod = views(zs_ab + [zD['feD'][0]], zm_ab + [zD['feD'][1]], fp)
                own, _ = views(zs_ab + [zD['own'][0]], zm_ab + [zD['own'][1]], fp)
                M = r['M']
                for c, j, src_ in CHK:
                    nm = c.split('__')[1]
                    v = nod[nm] if src_ == 'nod' else (np.zeros(len(pid)) if src_ == 'zero' else ref[nm])
                    dd = float(np.max(np.abs(M[:, j].astype(np.float64) - v.astype(np.float64)))) if len(v) else 0.0
                    st['maxdiff'][c] = max(st['maxdiff'][c], dd)
                    st['nbad'][c] += int(dd > TOL)
                if len(pid) > 1:
                    st['const_own'] += int(np.ptp(own['fzD_gap']) == 0)
                    st['const_feD'] += int(np.ptp(ref['fzD_gap']) == 0)
                for c in D7:
                    nm = c.split('__')[1]
                    st['own_minus_feD_mean_abs'][c] += float(np.mean(np.abs(own[nm].astype(np.float64) - ref[nm]))) if len(pid) else 0.0
                keep = np.ones(len(cols), bool); keep[[rkpos[c] for c in D7]] = False
                for var, plan in (('own3d', [(c, own) for c in FZD3]), ('own3d_fix', [(c, own) for c in D7]),
                                  ('feD_fix', [(c, ref) for c in ENS4])):
                    M2 = M.copy()
                    for c, srcd in plan:
                        M2[:, rkpos[c]] = srcd[c.split('__')[1]]
                    assert np.array_equal(M2[:, keep], M[:, keep])
                    if var in NEW:
                        NEW[var][key] = dict(r, M=M2)
                st['groups'] += 1; st['cand'] += len(pid)
            if (qi + 1) % 25 == 0:
                print(f'  {fn} {qi + 1}/{len(mids)} {time.time() - t0:.0f}s groups {st["groups"]} bad {sum(st["nbad"].values())}', flush=True)
        for c in D7:
            st['own_minus_feD_mean_abs'][c] /= max(1, st['groups'])
        st['secs'] = round(time.time() - t0, 1)
        ok = sum(st['nbad'].values()) == 0 and st['gen_fp_none'] == 0 and st['groups'] > 0
        st['i5_ok'] = ok
        print(f'[dcol] {a.set} {fn} {json.dumps(st)}', flush=True)
        if a.limit:
            continue
        json.dump(st, open(os.path.join(OUT, 'check', f'{a.set}_{fn[:-4]}.json'), 'w'), indent=1)
        assert ok, f'[I5] fe_D の再計算が保存物と一致しない ({fn})'
        for var in VARIANTS:
            assert len(NEW[var]) == len(REC), (var, len(NEW[var]), len(REC))
            meta2 = dict(meta, dcol=dict(variant=var, src=os.path.join(src, fn), own_d=OWN_D, own_d_sha=OWN_D_SHA, i5=st))
            pickle.dump(dict(rec=NEW[var], meta=meta2), open(outps[var] + '.tmp', 'wb'))
            os.replace(outps[var] + '.tmp', outps[var])
    print(f'[dcol] DONE {a.set} {len(files)} files', flush=True)


if __name__ == '__main__':
    main()
