"""PROP-085 gate 0 段 1: 本線 p071 の engine 2 (b421 cell 6 = 本線 cell 8 と同じ casmi_engine.py、新 BIO) に、分子ごとの PubChem の 25 本
(本線 cell 11 の生の出力 = data/processed/p042/local/<panel>/kroot/kaggle/working/pc_lists.json の 'pc') を足して採点させる (arm e2k25)。

置き方は p071_e2.run と同じ (kroot/input に E2 の資産 + 新 BIO)。engine のソースは文字列置換で 3 か所だけ変える (各 1 回を assert):
  (1) build_pool の最後 (k2i を作った後・return の前) で POOL["n0"] = 元の行数を記録し、注入の行を末尾に足す
      (POOL を組み直さない → k2i と library の row_p は元のまま。設計レビュー R5 (d))
  (2) pool_window の searchsorted を POOL["mass"][:n0] に限る (注入の行は質量窓の検索に入らない = 他の分子の窓に混ざらない)
  (3) compute_channels で fallback の判定の後に、その分子の注入の行だけを cand の末尾に足す (R5 (b)。窓の ppm によらず全部、R5 (a))
注入する行 (分子ごと): PubChem の 25 本の各 SMILES を engine 自身の fp_and_mass (train 構造と同じ関数 = 同じ 6,930 bit) で作る。
  除くもの: fp_and_mass が None / POOL の key (IK14、k2i) に素の IK14 か canon_key が既にある / 25 本の中の canon_key の重複 (R5 (c))。
  同じ SMILES が複数の分子の 25 本にあれば行は分子ごとに別に作る (分子ごとの mask を key で確かめるため)。
構造の assert (identity (3)、設計レビュー R6 の実装): POOL[:n0] の fp・mass の sha256 と k2i の長さが注入の前後で同じ・library の row_p < n0・
  注入の行の lib 系の特徴 = 0 (library に spectrum が無い)・cand の元の部分 = pool_window の結果・どの分子の cand にも他の分子の注入の行が無い。
--arm id は注入 0 本 (同じ置換を通した engine で、保存物 data/processed/p071/e2/new/<panel>/eng_lists.json と全分子で一致を確かめる identity)。
出力: <work>/eng_lists.json (本線と同じ形)・p085_inj.pkl (分子ごとの注入の記録・blend の点の順位・x1 の lib・窓の候補の SMILES と lib)・
  eng_runner.log・meta.json
usage:
  CUDA_VISIBLE_DEVICES=$(scripts/gpu_pick.sh) CASMI_MEM_GB=0 NUMBA_NUM_THREADS=12 scripts/run_limited.sh --cores 12 .venv_fwd/bin/python \
      scripts/p085_e2.py --arm e2k25 --panel e180_400
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import p035_e2 as E2  # noqa: E402
import p071_e2 as E71  # noqa: E402

OUT = os.path.join(ROOT, "data/processed/p085/e2")
PCW = {"mb116": "data/processed/p042/local/mb116", "e180_400": "data/processed/p042/local/e180_400_ref",
       "e180_rest1172": "data/processed/p042/local/e180_rest1172_ref"}
K = 25

PATCH_POOL_OLD = '    log(f"pool {len(o):,} structures")\n    return P\n'
PATCH_POOL_NEW = '    log(f"pool {len(o):,} structures")\n    P = _p85_pool(P)\n    return P\n'
PATCH_WIN_OLD = 'np.searchsorted(POOL["mass"], t'
PATCH_WIN_NEW = 'np.searchsorted(POOL["mass"][:POOL["n0"]], t'
PATCH_CAND_OLD = '            if len(cand) == 0: cand = pool_window(target, CFG.PPM_FALLBACK)\n'
PATCH_CAND_NEW = PATCH_CAND_OLD + '            cand = _p85_cand(mid, cand, target)\n'
PATCH_REC_OLD = '                v = np.zeros(len(cand), np.float32); v[has] = arr[ci[has]]; rec[nm_] = v\n'
PATCH_REC_NEW = PATCH_REC_OLD + '            _p85_check_rec(mid, rec)\n'

INJECT_SRC = r'''

# ---- [PROP-085 追加] 分子ごとの PubChem の 25 本の注入 (scripts/p085_e2.py) ----
import hashlib as _p85_h
import json
_P85 = dict(inj={}, rows={}, log={}, n0=None, sha0=None, k2i_n=None)


def _p85_pool(P):
    from rdkit import Chem
    n0 = len(P["mass"])
    P["n0"] = n0
    _P85["n0"] = n0
    _P85["sha0"] = _p85_h.sha256(np.ascontiguousarray(P["fp"]).tobytes() + np.ascontiguousarray(P["mass"]).tobytes()).hexdigest()
    _P85["k2i_n"] = len(P["k2i"])
    src = json.load(open(os.environ["P085_INJ"]))
    kset = set(P["k2i"].index)
    fps, ms, ks, ss = [], [], [], []
    for mid in sorted(src):
        rows, lg, seen = [], dict(n_pc=len(src[mid]), none=0, in_pool=0, dup=0, added=0), set()
        for r, smi in enumerate(src[mid], 1):
            fm = fp_and_mass(smi)
            if fm is None:
                lg["none"] += 1; continue
            m = Chem.MolFromSmiles(smi)
            ik = Chem.MolToInchiKey(m)[:14] if m is not None else None
            ck = canon_key(smi)
            if (ik and ik in kset) or (ck and ck in kset):
                lg["in_pool"] += 1; continue
            if ck in seen:
                lg["dup"] += 1; continue
            seen.add(ck)
            rows.append((n0 + len(ms), r))
            fps.append(fm[0]); ms.append(fm[1]); ks.append(ck or ik or smi); ss.append(smi)
            lg["added"] += 1
        _P85["rows"][str(mid)] = rows
        _P85["log"][str(mid)] = lg
    if ms:
        P["fp"] = np.vstack([P["fp"], np.stack(fps)]); P["mass"] = np.concatenate([P["mass"], np.asarray(ms, float)])
        P["keys"] = np.concatenate([P["keys"], np.asarray(ks, dtype=object)]); P["smiles"] = np.concatenate([P["smiles"], np.asarray(ss, dtype=object)])
    tot = sum(v["added"] for v in _P85["log"].values())
    log(f"[p085] injected {tot:,} rows for {len(src):,} molecules (n0 {n0:,})")
    return P


def _p85_cand(mid, cand, target):
    rows = _P85["rows"].get(str(mid), [])
    assert np.all(cand < POOL["n0"]), "元の cand に注入の行がある"
    idx = np.asarray([i for i, _ in rows], np.int64)
    _P85["inj"][str(mid)] = dict(n_orig=int(len(cand)), idx=idx.tolist(), pc_rank=[r for _, r in rows],
                                  ppm=((POOL["mass"][idx] - target) / target * 1e6).tolist() if len(idx) else [])
    return np.concatenate([cand, idx]) if len(idx) else cand


def _p85_check_rec(mid, rec):
    d = _P85["inj"].get(str(mid))
    if not d or not d["idx"]:
        return
    n = d["n_orig"]
    for nm_ in ("lib", "lib_mean", "libsh", "lib_cnt"):
        assert not np.any(rec[nm_][n:]), f"注入の行に library の特徴がある {mid} {nm_}"
'''

RUNNER = r'''"""[PROP-085] engine 2 の runner (本線 eng_runner.py + 注入の記録の書き出し)。設定は本線と同じ。"""
import os, sys, json, time, pickle, hashlib
import numpy as np
if __name__ == '__main__':
    here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)
    test, train, sample, out = sys.argv[1:5]
    import casmi_engine as E
    _orig_find = E.find
    def _find(n):
        if n == 'fp_bits.npy':
            return os.path.join(os.path.dirname(_orig_find('coco_fp.npy')), 'fp_bits.npy')
        return _orig_find(n)
    E.find = _find
    E.RANK.W_A = (0.35, 0.55); E.RANK.SEEDS = (0, 1); E.CFG.N_ANALOG = 200
    import glob
    fp_models = sorted(p for p in glob.glob('/kaggle/input/**/fp_*.pt', recursive=True) if 'casmi26-fp-models-v2' in p)
    print('engine fp models', fp_models, flush=True)
    T0 = time.time()
    subs, recs, S = E.main(test, train, sample, E.find('sim_rank_rows_nofp.npz'), E.find('rank_train.npz'), fp_models,
                           workers=__WORKERS__, w_pv=0.88)
    P = E.POOL; n0 = P['n0']; X = E._P85
    sha = hashlib.sha256(np.ascontiguousarray(P['fp'][:n0]).tobytes() + np.ascontiguousarray(P['mass'][:n0]).tobytes()).hexdigest()
    assert sha == X['sha0'] and len(P['k2i']) == X['k2i_n'], 'POOL[:n0] か k2i が注入で変わった'
    bl = E.blend_scores(S['pv'], S['ours'], 0.88)
    res, rec_out = {}, {}
    for r in recs:
        mid = r['mid']
        if mid not in bl:
            continue
        cand = r['cand']; d = X['inj'].get(str(mid), dict(n_orig=len(cand), idx=[], pc_rank=[], ppm=[]))
        assert len(cand) == d['n_orig'] + len(d['idx']) and list(cand[d['n_orig']:]) == d['idx'], mid
        assert np.all(cand[:d['n_orig']] < n0), f'他の分子の注入の行が cand にある {mid}'   # 注入の行は n0 以上・自分の分は末尾と一致 (上の assert)
        order = np.argsort(-bl[mid], kind='mergesort')
        rank = np.empty(len(order), np.int64); rank[order] = np.arange(1, len(order) + 1)
        smis, keys, seen = [], [], set()
        for c in cand[order[:80]]:
            s = P['smiles'][c]; k = E.canon_key(s)
            if k is None or k in seen:
                continue
            seen.add(k); smis.append(s); keys.append(k)
            if len(smis) >= 40:
                break
        res[str(mid)] = dict(smiles=smis, keys=keys)
        n = d['n_orig']
        rec_out[str(mid)] = dict(n_orig=n, inj_smiles=[P['smiles'][i] for i in d['idx']], inj_pc_rank=d['pc_rank'], inj_ppm=d['ppm'],
                                 inj_blend_rank=rank[n:].tolist(), n_cand=int(len(cand)),
                                 orig_smiles=[P['smiles'][c] for c in cand[:n]], orig_lib=np.asarray(r['lib'][:n], float).round(5).tolist(),
                                 orig_blend_rank=rank[:n].tolist())
    json.dump(res, open(out, 'w'))
    pickle.dump(dict(rec=rec_out, log=X['log'], n0=n0, n_pool=len(P['mass'])), open(os.path.join(os.path.dirname(out), 'p085_inj.pkl'), 'wb'))
    print('engine lists', len(res), f'{time.time()-T0:.0f}s', flush=True)
'''


def sources(ncpu: int) -> dict:
    src = E2.sources()  # b421 cell 6 の sha256 を assert (本線 p071 cell 8 と同じ engine)
    ce = src["casmi_engine.py"]
    for old, new, n in ((PATCH_POOL_OLD, PATCH_POOL_NEW, 1), (PATCH_WIN_OLD, PATCH_WIN_NEW, 2), (PATCH_CAND_OLD, PATCH_CAND_NEW, 1),
                        (PATCH_REC_OLD, PATCH_REC_NEW, 1)):
        assert ce.count(old) == n, (old, ce.count(old))
        ce = ce.replace(old, new)
    src["casmi_engine.py"] = ce + INJECT_SRC
    assert "workers=os.cpu_count()" in src["eng_runner.py"]
    src["eng_runner.py"] = RUNNER.replace("__WORKERS__", str(ncpu))
    return src


def inj_lists(panel: str, arm: str, comp: str) -> dict:
    import pandas as pd
    pc = json.load(open(os.path.join(ROOT, PCW[panel], "kroot/kaggle/working/pc_lists.json")))
    mids = sorted(set(pd.read_parquet(os.path.join(comp, "test.parquet")).molecule_id.astype(str)))
    assert sum(m in pc for m in mids) > 0.9 * len(mids), (panel, len(pc), len(mids))
    if arm == "id":
        return {m: [] for m in mids}
    out = {m: list(pc[m]["pc"])[:K] if m in pc else [] for m in mids}
    assert sum(map(len, out.values())) > 0
    return out


def run(arm: str, panel: str, comp: str | None = None, tag: str = "") -> dict:
    comp = os.path.abspath(comp) if comp else os.path.join(ROOT, "data/processed/p033/panels", panel)
    work = os.path.join(OUT, arm + tag, panel)
    out = os.path.join(work, "eng_lists.json")
    assert not os.path.exists(out), f"{out} が既にある (やり直すなら別の名前で)"
    inp, eng = os.path.join(work, "kroot", "input"), os.path.join(work, "eng")
    os.makedirs(inp, exist_ok=True); os.makedirs(eng, exist_ok=True)
    name, bdir = E71.BIO["new"]
    for d in E2.E2_DIRS:
        if d == "chebi-lipidmaps-casmi26":
            continue
        dst = os.path.join(inp, d)
        if not os.path.islink(dst):
            os.symlink(os.path.join(E2.P026_ASSETS, d), dst)
    dst = os.path.join(inp, name)
    if not os.path.islink(dst):
        os.symlink(bdir, dst)
    assert len(glob.glob(os.path.join(inp, "**", "bio_fp.npy"), recursive=True)) == 1
    injp = os.path.join(work, "inj_src.json")
    inj = inj_lists(panel, arm, comp)
    json.dump(inj, open(injp, "w"))
    ncpu = len(os.sched_getaffinity(0))
    for k, v in sources(ncpu).items():
        open(os.path.join(eng, k), "w").write(v.replace("/kaggle/input", inp))
    t0 = time.time()
    cmd = [sys.executable, os.path.join(eng, "eng_runner.py"), os.path.join(comp, "test.parquet"),
           os.path.join(comp, "train.parquet"), os.path.join(comp, "sample_submission.csv"), out]
    r = subprocess.run(cmd, cwd=eng, env=dict(os.environ, P085_INJ=injp), capture_output=True, text=True)
    open(os.path.join(work, "eng_runner.log"), "w").write(r.stdout + "\n--- stderr ---\n" + r.stderr)
    assert r.returncode == 0, r.stderr[-3000:]
    res = json.load(open(out))
    assert res and all(v["smiles"] for v in res.values()), "engine 2 の list が空"
    import pickle
    X = pickle.load(open(os.path.join(work, "p085_inj.pkl"), "rb"))
    n_inj = sum(len(v["inj_smiles"]) for v in X["rec"].values())
    lg = {k: sum(v[k] for v in X["log"].values()) for k in ("n_pc", "none", "in_pool", "dup", "added")}
    # 健全性の式: 注入した本数 = 25 本 − None − pool と同じ key − 25 本の中の重複 (分子ごと)
    for m, v in X["log"].items():
        assert v["added"] == v["n_pc"] - v["none"] - v["in_pool"] - v["dup"], m
    if arm == "id":
        assert n_inj == 0
        ref = json.load(open(os.path.join(ROOT, "data/processed/p071/e2/new", panel, "eng_lists.json")))
        bad = [m for m in res if res[m] != ref.get(m)]
        idc = dict(n=len(res), n_mismatch=len(bad), examples=bad[:5])
        assert not bad, f"identity (1): 注入 0 本の engine 2 が保存物と違う {idc}"
    else:
        assert n_inj > 0 and n_inj == lg["added"], (n_inj, lg)
        idc = None
    meta = dict(arm=arm, panel=panel, secs=round(time.time() - t0), workers=ncpu, n=len(res), inj=lg, n_inj_in_cand=n_inj,
                n0=X["n0"], n_pool=X["n_pool"], identity_vs_p071=idc,
                log_times=[l for l in r.stdout.splitlines() if l.startswith("[")][:40])
    json.dump(meta, open(os.path.join(work, "meta.json"), "w"), indent=1)
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["id", "e2k25"], required=True)
    ap.add_argument("--panel", choices=sorted(PCW), required=True)
    ap.add_argument("--comp", default=None, help="smoke 用の部分の comp dir")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    print(json.dumps(run(a.arm, a.panel, a.comp, a.tag), ensure_ascii=False), flush=True)
