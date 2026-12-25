"""PROP-123 段 0b (G0c の前半、m2、.venv_fwd・CPU): J-c1x (J-alt の C1 版) の作りを数え直し、戻す参照の抽出を固定する。

J-alt (split_v2 の 1,500 構造) の各問いで、戻す参照の候補 = 正解の構造 (own の key) の library の行のうち、問いの library と別・
同じ極性・library の窓 (target ± ppm_win) の中 (p117_feat.lane_tasks の h_c1 分岐と同じ規則)。候補の行ごとに p122_k1 と同じ照合
(score = 問いの spectrum との照合の点の最大、peak = 両向きの peak の一致の割合) で写しを決める:
  R95 = copy_pk (peak ≥ 0.90 かつ |前駆体の差| ≤ 0.01) ∪ score ≥ 0.95 (K1 型、正解の参照だけ。J-c1np と同じ作り)
写しでない候補から ≤ 10 本 (種 = crc32(molecule_id + '#p123x')) を戻す。写しでない候補が 0 本の問いは J-c1x から外す。
数える量 (G0c の前半): n (写しの前・後)、同じ極性、問いの装置 (instrument_type)、正解の lib (戻した行の score の最大) の分位と帯、
化合物クラスの構成 (np_score の分位・ペプチド・脂質の目安) を J-c1np (J-c1 の J-np 250) と並べる。
正解の e1_raw < 1 の割合は e1_J− の点が要るので chain の後に数える (この script では数えない)。
出力: data/processed/p123/jc1x/{draws.pkl, rows.parquet} (git 外)、experiments/evidence/p123-s0/jc1x_count.json
usage: scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p123_jc1x_count.py
"""
import json, os, pickle, sys, time, zlib

os.environ.setdefault('NUMBA_NUM_THREADS', '8')
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import p116_r0 as R  # noqa: E402
import p117_feat as F  # noqa: E402
from p122_k1 import peak_frac, shape  # noqa: E402

PR = R.PR
OUT = os.path.join(PR, 'p123/jc1x')
EV = os.path.join(ROOT, 'experiments/evidence/p123-s0')
CAP = 10
T0 = time.time()


def log(*a):
    print(f'[p123 jc1x {time.time()-T0:.0f}s]', *a, flush=True)


def comp(smiles):
    """化合物クラスの目安 (記述だけ): ペプチド = ペプチド結合の型 ≥ 2、脂質 = 環 ≤ 1 かつ直鎖の脂肪族 C ≥ 10"""
    from rdkit import Chem
    pep = Chem.MolFromSmarts('[NX3][CX4][CX3](=O)[NX3][CX4][CX3]=O')
    chain = Chem.MolFromSmarts('[CH2X4;!R][CH2X4;!R][CH2X4;!R][CH2X4;!R][CH2X4;!R][CH2X4;!R][CH2X4;!R][CH2X4;!R][CX4;!R][CX4;!R]')
    m = Chem.MolFromSmiles(smiles.split(',')[0])
    if m is None:
        return None, None
    return (len(m.GetSubstructMatches(pep)) >= 2, m.GetRingInfo().NumRings() <= 1 and m.HasSubstructMatch(chain))


def main():
    sys.path.insert(0, R.V3CODE)
    from casmi.library import Library, SearchCfg
    from casmi import spectra as spmod, chem
    assert os.path.realpath(chem.__file__).startswith(os.path.realpath(R.V3CODE)), chem.__file__
    L = Library(R.WORK, verbose=False)
    c = SearchCfg()
    lk = pd.Series(L.struct_key[L.sid])
    rows_of = {k: np.asarray(ix) for k, ix in lk.groupby(lk.values).indices.items()}
    libc = L.lib; modes = L.mode
    pn = pd.read_parquet(os.path.join(PR, 'splits/split_v2/panels.parquet'))
    p = pn[pn.panel == 'J-alt'].copy(); p['molecule_id'] = p.molecule_id.astype(str)
    assert len(p) == 1500 and p.molecule_id.is_unique
    te = pd.read_parquet(os.path.join(PR, 'p096/panels/j_alt/test.parquet')); te['molecule_id'] = te.molecule_id.astype(str)
    assert te.molecule_id.nunique() == 1500
    ql = p.set_index('molecule_id').query_lib
    rows_out, draws, mol = [], {}, []
    for mid, sub in te.groupby('molecule_id', sort=False):
        ts = str(p.set_index('molecule_id').truth_smiles[mid])
        own = set(k for k in (chem.score_key(s) for s in ts.split(',')) if k)
        qrows = sub.spectrum_id.values.astype(np.int64)
        qlibs = set(libc[qrows].tolist())
        qmodes = set(1 if x == 'positive' else -1 for x in sub.ionization_mode)
        rows = np.unique(np.concatenate([rows_of[k] for k in own if k in rows_of] or [np.zeros(0, np.int64)]))
        oth = rows[~np.isin(libc[rows], list(qlibs))]
        cand = oth[np.isin(modes[oth], list(qmodes))]
        nms_ = chem.neutral_mass(sub.precursor_mz.values.astype(np.float64), sub.adduct.values)
        nms_ = nms_[np.isfinite(nms_)]
        r = dict(molecule_id=mid, query_lib=str(ql[mid]), n_lib_rows_own=int(len(rows)), n_other_lib=int(len(oth)),
                 n_other_lib_same_mode=int(len(cand)), instr=str(sub.instrument_type.iloc[0]),
                 mode='pos' if 1 in qmodes else 'neg', n_spec=int(len(sub)),
                 qkey_own=bool(set(L.struct_key[L.sid[qrows]].tolist()) & own))
        if not len(nms_) or not len(cand):
            r.update(n_inwin=0, n_nc=0); mol.append(r); continue
        tgt = float(np.median(nms_)); tol = tgt * c.ppm_win * 1e-6
        cand = cand[np.abs(L.smass[cand] - tgt) <= tol]
        r['n_inwin'] = int(len(cand))
        if not len(cand):
            r['n_nc'] = 0; mol.append(r); continue
        qs = []
        for rr in sub.itertuples():
            mz = np.asarray(rr.ms2_mzs, np.float64); it = np.asarray(rr.ms2_normalized_intensities, np.float64)
            qm, qp = L.prep(mz, it, c)
            qs.append((qm, qp, 1 if rr.ionization_mode == 'positive' else -1, np.sort(mz), float(rr.precursor_mz)))
        qs = qs[:16]
        sc = np.zeros(len(cand), np.float32); pk = np.zeros(len(cand)); cpk = np.zeros(len(cand), bool)
        for qm, qp, mode, qmz_raw, qprec in qs:
            mm = modes[cand] == mode
            if not mm.any():
                continue
            cc = cand[mm]
            if len(qm):
                s_ = spmod.search(qm, qp, cc, L.off, L.mz, L.it, c.tol, c.ppm_tol, c.floor, c.topk, c.power, c.ent_weight, 0)
                sc[mm] = np.maximum(sc[mm], s_)
            for j, rw in zip(np.where(mm)[0], cc):
                rm = np.sort(np.asarray(L.mz[L.off[rw]:L.off[rw + 1]], np.float64))
                f = min(peak_frac(qmz_raw, rm), peak_frac(rm, qmz_raw))
                pk[j] = max(pk[j], f)
                if f >= 0.90 and abs(qprec - float(L.prec[rw])) <= 0.01:
                    cpk[j] = True
        r95 = cpk | (sc >= 0.95)
        nc = cand[~r95]
        rng = np.random.default_rng(zlib.crc32((mid + '#p123x').encode()) & 0xffffffff)
        keep = np.sort(rng.choice(nc, min(CAP, len(nc)), replace=False)) if len(nc) else np.zeros(0, np.int64)
        for j, rw in enumerate(cand):
            rows_out.append(dict(molecule_id=mid, row=int(rw), lib=int(libc[rw]), mode=int(modes[rw]), score=float(sc[j]),
                                 peak=float(pk[j]), copy_pk=bool(cpk[j]), r95=bool(r95[j]), keep=bool(rw in set(keep.tolist()))))
        r.update(n_r95=int(r95.sum()), n_nc=int(len(nc)), n_keep=int(len(keep)),
                 t_lib_before=float(sc.max()), t_lib=float(sc[np.isin(cand, keep)].max()) if len(keep) else None)
        draws[mid] = dict(cand=cand, keep=keep)
        mol.append(r)
    M = pd.DataFrame(mol)
    D = pd.DataFrame(rows_out)
    os.makedirs(OUT, exist_ok=True)
    D.to_parquet(os.path.join(OUT, 'rows.parquet'), index=False)
    M.to_parquet(os.path.join(OUT, 'mols.parquet'), index=False)
    pickle.dump(draws, open(os.path.join(OUT, 'draws.pkl'), 'wb'))
    assert M.qkey_own.mean() > 0.95, ('spectrum_id が library の行でない?', float(M.qkey_own.mean()))
    ok = M[M.n_nc > 0]
    out = dict(prop='PROP-123', stage='p123-s0 G0c 前半 (J-c1x の数え、m2)', script='scripts/p123_jc1x_count.py',
               rule='候補 = own の key の行 ∧ 問いの library と別 ∧ 同じ極性 ∧ library の窓、R95 = copy_pk ∪ score ≥ 0.95、≤ 10 本 (種 crc32(mid#p123x))',
               qkey_own_frac=float(M.qkey_own.mean()), n_j_alt=int(len(M)), n_other_lib=int((M.n_other_lib > 0).sum()), n_other_lib_same_mode=int((M.n_other_lib_same_mode > 0).sum()),
               n_inwin=int((M.n_inwin > 0).sum()), n_after_r95=int(len(ok)), line_n=200, pass_n=bool(len(ok) >= 200),
               instr_after_r95=ok.instr.value_counts().to_dict(), mode_after_r95=ok['mode'].value_counts().to_dict(),
               query_lib_after_r95=ok.query_lib.value_counts().to_dict(),
               n_mols_all_r95=int(((M.n_inwin > 0) & (M.n_nc == 0)).sum()), rows_cand=int(len(D)), rows_r95=int(D.r95.sum()) if len(D) else 0,
               truth_lib_after=shape(ok.t_lib.values), truth_lib_before_on_kept=shape(ok.t_lib_before.values),
               e1raw_lt1='未測 (e1_J− の点が要る、chain の後)')
    # 化合物クラスの構成 (J-c1x と J-c1np)
    jnp_te = pd.read_parquet(os.path.join(PR, 'p096/panels/j_np/test.parquet'), columns=['molecule_id'])
    pj = pn[(pn.panel == 'J-c1') & pn.molecule_id.astype(str).isin(set(jnp_te.molecule_id.astype(str)))]
    px = p[p.molecule_id.isin(set(ok.molecule_id))]
    cmp = {}
    for nm, d in (('j_c1x', px), ('j_c1np', pj)):
        cc = [comp(str(s)) for s in d.truth_smiles]
        pep = np.array([x[0] for x in cc if x[0] is not None]); lip = np.array([x[1] for x in cc if x[1] is not None])
        cmp[nm] = dict(n=int(len(d)), np_score_q=[round(float(x), 3) for x in np.nanpercentile(d.np_score.astype(float), [25, 50, 75])],
                       mono_mass_q=[round(float(x), 1) for x in np.nanpercentile(d.mono_mass.astype(float), [25, 50, 75])],
                       f_peptide=float(pep.mean()), f_lipid=float(lip.mean()))
    out['composition'] = cmp
    json.dump(out, open(os.path.join(EV, 'jc1x_count.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    log(json.dumps({k: out[k] for k in ('n_j_alt', 'n_other_lib', 'n_other_lib_same_mode', 'n_inwin', 'n_after_r95', 'instr_after_r95')}, ensure_ascii=False))
    log(json.dumps(cmp, ensure_ascii=False))


if __name__ == '__main__':
    main()
