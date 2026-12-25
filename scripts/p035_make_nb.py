#!/usr/bin/env python3
"""PROP-035 段 1: C1 / C2 の提出 NB と push 用 dir を作る。

元 = notebooks/submit_p035_base.ipynb (`scripts/p002_make_nb.py --variant p035`、自前 F100+R1 と同じセル)。これに次を足す:
  - 先頭: GPU ガード (scripts/p032_guard.py。API で置く CPU の v1 を即終了、Web の GPU 版・hidden rerun は素通り)
  - rdkit の後: 公開 engine 2 を subprocess で先に回すセル (ENG_FILES・eng_runner は b421 cell 6 の文字列を sha256 で固定して埋め込む。
    資産 Dataset のファイルと開くパスを assert — レビュー B4)
  - 推論の前: `_kw` に engine2 / e2_mode を足す
  - 推論の後: E2 の検査 (FP モデル 2 本・list 非空・融合の件数・可視 test では p026 fullsmoke の E2 list との一致率)
usage: .venv/bin/python scripts/p035_make_nb.py --mode {c1,c2} --slug casmi26-p035-c1-src
出力: data/processed/kaggle_push/<slug>/{<slug>.ipynb, kernel-metadata.json}
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import sys
import zlib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import p032_guard  # noqa: E402
import p035_e2  # noqa: E402

BASE = os.path.join(ROOT, "notebooks/submit_p035_base.ipynb")
E2_ASSETS = os.path.join(ROOT, "data/processed/kaggle_assets/casmi26-p035-e2-assets")
P026_ENG = os.path.join(ROOT, "data/processed/p026/fullsmoke_out/eng_lists.json")
IMAGE = "gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461"  # = casmi26-p020-f100r1
DATASETS = ["kanekotakafumi/casmi26-p035-assets", "kanekotakafumi/casmi26-p035-e2-assets",
            "kanekotakafumi/casmi26-pubchem-idx", "kanekotakafumi/rdkit-2026-3-3-wheel-casmi26"]
VISIBLE_SIG = "654e030e4173780e945252b4a5adf70b"   # 可視 test の spectrum_id の md5 (b421 cell 4 と同じ定義)
# 段 2 (C4 = C1 + popularity + GLACIER)
BASE_S2 = os.path.join(ROOT, "notebooks/submit_p035s2_base.ipynb")
FWD = os.path.join(ROOT, "data/processed/kaggle_assets/casmi26-p035-fwd2")   # site は 1 ファイルの tar (casmi26-p035-fwd は Kaggle 側で作成されなかった)
POPD = os.path.join(ROOT, "data/processed/kaggle_assets/casmi26-p035-pop")
GL_REF = os.path.join(ROOT, "data/processed/p035/gl_test/ref_out.json")   # 手元 (.venv + fwd site) の GLACIER 点、可視 test 58 分子
DATASETS_S2 = ["kanekotakafumi/casmi26-p035s2-assets", "kanekotakafumi/casmi26-p035-e2-assets", "kanekotakafumi/casmi26-p035-fwd2",
               "kanekotakafumi/casmi26-p035-pop", "kanekotakafumi/casmi26-pubchem-idx", "kanekotakafumi/rdkit-2026-3-3-wheel-casmi26"]

CELL_E2 = r'''# [PROP-035] 公開 engine 2 (prvsiyan → megayak → seyit、b421 cell 6 の ENG_FILES と eng_runner を無改変) を subprocess で先に回す
import base64 as _b64, hashlib as _hl, zlib as _zl  # noqa: E402

E2_MODE = "__MODE__"
E2_SRC = json.loads(_zl.decompress(_b64.b64decode("__SRC__")).decode())
E2_SRC_SHA = __SRC_SHA__
for _n, _s in E2_SRC.items():
    assert _hl.sha256(_s.encode()).hexdigest() == E2_SRC_SHA[_n], f"E2 のコードの版が違う: {_n}"
E2_ROOT = os.path.dirname(os.path.dirname(find_one("casmi26-fp-models-v2/fp_single_s2.pt")))
E2_ASSET_SHA = __ASSET_SHA__


def _sha256f(p):
    h = _hl.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


_bad = [r for r, s in E2_ASSET_SHA.items() if not os.path.exists(os.path.join(E2_ROOT, r)) or _sha256f(os.path.join(E2_ROOT, r)) != s]
assert not _bad, f"E2 の資産が期待と違う: {_bad}"
# E2 が開くファイル (casmi_engine.find = 全 input の再帰 glob の最短パス / eng_runner の FP = パスに casmi26-fp-models-v2 を含む fp_*.pt) が
# この Dataset の下に解決されることを、同じ規則で先に確かめる (自前 Dataset の同名ファイルを掴まない — レビュー B4)
for _n in ("sim_rank_rows_nofp.npz", "rank_train.npz", "bio_fp.npy", "coco_fp.npy"):
    _hit = sorted(glob.glob(os.path.join(INPUT, "**", _n), recursive=True), key=len)[0]
    assert _hit.startswith(E2_ROOT + os.sep), f"E2 の {_n} が別の Dataset に解決される: {_hit}"
_fps = sorted(p for p in glob.glob(os.path.join(INPUT, "**", "fp_*.pt"), recursive=True) if "casmi26-fp-models-v2" in p)
assert len(_fps) == 2 and all(p.startswith(E2_ROOT + os.sep) for p in _fps), f"E2 の FP モデル: {_fps}"
ENG_DIR = os.path.join(WORK, "eng")
os.makedirs(ENG_DIR, exist_ok=True)
for _n, _s in E2_SRC.items():   # 手元 smoke (INPUT ≠ /kaggle/input) のときだけ探索の根を置き換える。Kaggle では無変更
    open(os.path.join(ENG_DIR, _n), "w").write(_s if INPUT == "/kaggle/input" else _s.replace("/kaggle/input", INPUT))
_t0 = time.time()
_rr = subprocess.run([sys.executable, os.path.join(ENG_DIR, "eng_runner.py"), os.path.join(COMP_DIR, "test.parquet"), TRAIN_PATH,
                      os.path.join(COMP_DIR, "sample_submission.csv"), os.path.join(WORK, "eng_lists.json")],
                     capture_output=True, text=True, timeout=4 * 3600, cwd=ENG_DIR)
open(os.path.join(WORK, "eng_runner.log"), "w").write(_rr.stdout + "\n--- stderr ---\n" + _rr.stderr)
print(_rr.stdout[-2500:])
assert _rr.returncode == 0, f"E2 が落ちた: {_rr.stderr[-2500:]}"
assert "fp models: 1 single + 1 merged" in _rr.stdout, "E2 が FP モデル 2 本を読んでいない"
ENG = json.load(open(os.path.join(WORK, "eng_lists.json")))
import pandas as _pd  # noqa: E402

_te = _pd.read_parquet(os.path.join(COMP_DIR, "test.parquet"), columns=["molecule_id", "spectrum_id"])
_nm = _te["molecule_id"].nunique()
_ne = sum(1 for v in ENG.values() if v.get("smiles"))
STATS["e2"] = {"secs": round(time.time() - _t0), "molecules": _nm, "nonempty": _ne, "mode": E2_MODE,
               "list_len_mean": round(sum(len(v.get("smiles", [])) for v in ENG.values()) / max(len(ENG), 1), 2)}
print("E2", STATS["e2"], flush=True)
assert _ne >= 0.9 * _nm, f"E2 の list が空の分子が多すぎる: {_ne}/{_nm}"
# 可視 test では p026 fullsmoke (b420 = b421 の E2、Kaggle、rdkit 2025.3.6) の E2 list と比べる (一致率 < 0.90 は invalid — レビュー B4)
_sig = _hl.md5(",".join(sorted(_te.spectrum_id.astype(str))).encode()).hexdigest()
if _sig == "__VISIBLE_SIG__":
    _ref = json.loads(_zl.decompress(_b64.b64decode("__REF__")).decode())
    _j, _t1 = [], 0
    for _m, _rk in _ref.items():
        _ok = (ENG.get(_m) or {}).get("keys") or []
        _a, _b = set(_ok), set(_rk)
        _j.append(len(_a & _b) / max(len(_a | _b), 1))
        _t1 += int(bool(_ok) and bool(_rk) and _ok[0] == _rk[0])
    STATS["e2"]["visible_vs_p026"] = {"jaccard_mean": round(sum(_j) / len(_j), 4), "top1_match": round(_t1 / len(_ref), 4), "n": len(_ref)}
    print("E2 vs p026 fullsmoke", STATS["e2"]["visible_vs_p026"], flush=True)
    assert STATS["e2"]["visible_vs_p026"]["jaccard_mean"] >= 0.90 and STATS["e2"]["visible_vs_p026"]["top1_match"] >= 0.90, \
        "E2 の出力が p026 の公開 E2 と一致しない (一致率 < 0.90)"
'''

CELL_MODE = '''# [PROP-035] 自前の推論に E2 の list を渡す (C1 = E2 だけ / C2 = E2 主 + 自前 α 0.6 の RRF → R1 を固定枠へ)
_kw = dict(_kw, engine2=ENG, e2_mode=E2_MODE)
print("E2_MODE", E2_MODE)
'''

CELL_CHECK = '''# [PROP-035] 融合の検査 (hidden の rerun のログは見られないので、外れたら止める)
_nmol = sub["molecule_id"].nunique()
STATS["e2"].update({k: st.get(k, 0) for k in ("e2_missing", "e2_top1_changed", "e2_list_len_sum", "e2_pc_dup_removed")})
print("E2_FUSE", STATS["e2"], flush=True)
assert st.get("e2_missing", 0) <= 0.1 * _nmol, f"E2 の list が無い分子: {st.get('e2_missing')}/{_nmol}"
assert st.get("e2_list_len_sum", 0) >= 25 * 0.9 * _nmol, "融合 list が短すぎる"
if E2_MODE == "c2":
    assert st.get("e2_top1_changed", 0) > 0, "C2 なのに 1 位が 1 分子も変わっていない (融合が素通り)"
'''

CELL_GL = r'''# [PROP-035 段 2] 公式 GLACIER (ms-pred 708148c + 公式 ckpt、自前 runner casmi.fwd_glacier) を subprocess で。E2 の上位 40 の [M+H]+ だけ
import base64 as _b64, zlib as _zl  # noqa: E402

FWD_DIR = os.path.dirname(os.path.dirname(find_one("ckpt/glacier_best.ckpt")))
_fm = __FWD_SHA__
for _r, _s in _fm.items():
    assert _sha256(os.path.join(FWD_DIR, _r)) == _s, f"GLACIER の資産が期待と違う: {_r}"
from casmi.fwd_glacier import make_items  # noqa: E402

GL_ITEMS = make_items(test, {m: a_infer.fuse_e2(v.get("smiles") or [], [], "c1", depth=40) for m, v in ENG.items()})
json.dump(GL_ITEMS, open(os.path.join(WORK, "gl_in.json"), "w"))
FWD_SITE = os.path.join("/tmp", "p035_fwd_site")   # site.tar.bin (torch 2.6 + dgl ほか) を展開して subprocess の PYTHONPATH に
if not os.path.isdir(os.path.join(FWD_SITE, "site", "torch")):
    os.makedirs(FWD_SITE, exist_ok=True)
    _tr = subprocess.run(["tar", "-xf", os.path.join(FWD_DIR, "site.tar.bin"), "-C", FWD_SITE], capture_output=True, text=True)
    assert _tr.returncode == 0, f"site の展開に失敗: {_tr.stderr[-1000:]}"
print("FWD site", FWD_SITE, f"{time.time() - T0:.0f}s", flush=True)
_env = dict(os.environ, PYTHONPATH=os.path.join(FWD_SITE, "site") + os.pathsep + ASSET_DIR, DGLBACKEND="pytorch")
_t0 = time.time()
_rr = subprocess.run([sys.executable, "-m", "casmi.fwd_glacier", os.path.join(WORK, "gl_in.json"), os.path.join(WORK, "gl_out.json"),
                      "--ckpt", os.path.join(FWD_DIR, "ckpt/glacier_best.ckpt"), "--msp", os.path.join(FWD_DIR, "ms_pred_src"),
                      "--budget", "4000"], env=_env, capture_output=True, text=True, timeout=6000)
open(os.path.join(WORK, "gl_runner.log"), "w").write(_rr.stdout + "\n--- stderr ---\n" + _rr.stderr)
print(_rr.stdout[-1500:])
assert _rr.returncode == 0, f"GLACIER が落ちた: {_rr.stderr[-2500:]}"
GL_SCORES = json.load(open(os.path.join(WORK, "gl_out.json")))
_gm = json.load(open(os.path.join(WORK, "gl_out.json.meta.json")))
STATS["gl"] = dict(_gm, items=len(GL_ITEMS), wall=round(time.time() - _t0))
print("GL", STATS["gl"], flush=True)
assert _gm["status"] == "ok" and _gm["rdkit"].startswith("2025.03.6") and _gm["torch"].startswith("2.6.0"), _gm
assert _gm["n_mols_scored"] >= (1 if _gm["budget_stop"] else 0.9 * len(GL_ITEMS)), "GLACIER の採点分子が少なすぎる"
# 可視 test では手元 (同じ site・同じ runner) の点と比べる: 共通の (分子, 候補) で分子内 Spearman と同式群の 1 位の一致 (レビュー R5)
if _sig == "__VISIBLE_SIG__":
    from casmi.e2_post import _formula  # noqa: E402
    from scipy.stats import spearmanr  # noqa: E402

    _ref = json.loads(_zl.decompress(_b64.b64decode("__GLREF__")).decode())
    _rho, _g1, _gn = [], 0, 0
    for _m, _d in _ref.items():
        _o = GL_SCORES.get(_m) or {}
        _cm = [s for s, v in _d.items() if v is not None and _o.get(s) is not None]
        if len(_cm) >= 3:
            _rho.append(spearmanr([_d[s] for s in _cm], [_o[s] for s in _cm]).correlation)
        _grp = {}
        for s in _cm:
            _grp.setdefault(_formula(s), []).append(s)
        for _gs in _grp.values():
            if len(_gs) >= 2:
                _gn += 1
                _g1 += int(max(_gs, key=lambda s: _d[s]) == max(_gs, key=lambda s: _o[s]))
    STATS["gl"]["visible_vs_local"] = {"spearman_mean": round(float(np.nanmean(_rho)), 5), "group_top1": round(_g1 / max(_gn, 1), 4),
                                       "n_mol": len(_rho), "n_group": _gn}
    print("GL vs local", STATS["gl"]["visible_vs_local"], flush=True)
    # 閾値 (2026-10-11 置き直し、ledger p035-s2gl-gate): ハードの床 = 手元 CPU 対 GPU・Kaggle T4 対 手元で Spearman 0.996-0.998・群内 1 位 0.968-0.975、
    # 入力の誤りの対照 = spectrum を分子間でずらす 0.11 / 0.26、CE を 60 eV 固定 0.82 / 0.72 (experiments/evidence/p035-s2/gl_gate_floor.json)
    assert STATS["gl"]["visible_vs_local"]["spearman_mean"] >= 0.98 and STATS["gl"]["visible_vs_local"]["group_top1"] >= 0.90, \
        "Kaggle の GLACIER 点が手元の公式経路と一致しない"
'''

CELL_POP = '''# [PROP-035 段 2] popularity (NCBI から自前で作った log1p(#SID) + log1p(#PMID)、pubchem_idx の行順) と後段の設定
from casmi.e2_post import E2Post  # noqa: E402
from casmi.popularity import PopLookup  # noqa: E402
from casmi.pubchem import PubChemIndex  # noqa: E402

_pop_path = find_one("casmi26-p035-pop/pop.npy") if glob.glob(os.path.join(INPUT, "**", "casmi26-p035-pop", "pop.npy"), recursive=True) else find_one("pop.npy")
assert _sha256(_pop_path) == "__POP_SHA__", "popularity の配列の版が違う"
POP_LOOKUP = PopLookup(PubChemIndex(PC_DIR), np.load(_pop_path, mmap_mode="r"))
S2_PARTS = "__PARTS__"   # gl / pop / both
E2_POST = E2Post(gl_scores=GL_SCORES if S2_PARTS in ("gl", "both") else None,
                 pop=POP_LOOKUP if S2_PARTS in ("pop", "both") else None, mu=0.25, lam=1.0)
_kw = dict(_kw, e2_post=E2_POST, **({"pc_pop": (POP_LOOKUP, 0.25, 200)} if S2_PARTS in ("pop", "both") else {}))
print("S2_PARTS", S2_PARTS, "| E2 の list: pop mu 0.25 / GL lam 1.0 | R1: pop lam 0.25 union 200", flush=True)
'''

CELL_CHECK_S2 = '''# [PROP-035 段 2] 後段の検査
STATS["e2_post"] = dict(E2_POST.stats, pop_query=POP_LOOKUP.n_query, pop_hit=POP_LOOKUP.n_hit,
                        pc_pop_union_added=st.get("pc_pop_union_added", 0), pubchem_inserted=st.get("pubchem_inserted", 0))
print("E2_POST_STATS", STATS["e2_post"], flush=True)
assert E2_POST.stats["post_molecules"] >= 0.9 * _nmol, "後段を通った分子が少なすぎる"
assert st.get("pubchem_inserted", 0) >= 0.5 * _nmol, "PubChem の差し込みが少なすぎる"
if S2_PARTS in ("pop", "both"):
    assert POP_LOOKUP.n_query > 0 and POP_LOOKUP.n_hit >= 0.5 * POP_LOOKUP.n_query, "popularity が引けた候補が半分未満"
    assert E2_POST.stats["pop_reordered"] > 0, "popularity で 1 分子も並びが変わっていない"
    assert st.get("pc_pop_union_added", 0) > 0, "R1 の pop union が 1 行も足されていない"
else:
    assert E2_POST.stats["pop_reordered"] == 0 and st.get("pc_pop_union_added", 0) == 0, "popularity を使わない版で popularity が動いた"
if S2_PARTS in ("gl", "both"):
    assert E2_POST.stats["gl_molecules"] >= 0.5 * len(GL_ITEMS), "GLACIER の点で並べ替えに入った分子が少なすぎる"
else:
    assert E2_POST.stats["gl_molecules"] == 0, "GLACIER を使わない版で GLACIER が動いた"
'''

CELL_PROMOTE = '''# [PROP-035 段 3] PubChem の昇格 (R1 の 1 位を 1 位へ)。条件 = (S > τ_S かつ pop ≥ 5) or rel > τ_rel、lib_max < 0.9。閾値は T-alt で事前固定
PROMOTE = dict(pop=POP_LOOKUP, lam=0.25, tau_s=__TAU_S__, tau_rel=__TAU_REL__, pop_min=5.0, lib_tau=0.9)
_kw = dict(_kw, promote=PROMOTE)
print("PROMOTE", {k: v for k, v in PROMOTE.items() if k != "pop"}, flush=True)
'''

CELL_CHECK_S3 = '''# [PROP-035 段 3] 昇格の検査
STATS["promote"] = {k: st.get(k, 0) for k in ("promoted", "promoted_by_rel", "promote_eligible")}
print("PROMOTE_STATS", STATS["promote"], flush=True)
if _sig != "__VISIBLE_SIG__":   # 可視 test は library 一致 (lib_max ≥ 0.9) で対象 0 が正常。hidden では対象と昇格がある
    assert st.get("promote_eligible", 0) > 0 and st.get("promoted", 0) > 0, "昇格の対象・昇格が 0 (配線切れ)"
'''


def lit(x: float) -> str:
    return 'float("inf")' if x == float("inf") else repr(float(x))


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.splitlines(True)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["c1", "c2"])
    ap.add_argument("--slug", required=True)
    ap.add_argument("--gpu", action="store_true", help="API から GPU T4 で直接走らせる版 (enable_gpu、ガードは素通り)")
    ap.add_argument("--stage3", default=None, help="段 3 の昇格の閾値 json (experiments/evidence/p035-s3/tau.json)。段 2 の部品は --stage2 (none 可)")
    ap.add_argument("--assets-variant", default="p035s3", help="自前資産の版 (段 3 は p035s3)")
    ap.add_argument("--stage2", choices=["gl", "pop", "both", "none"], default=None,
                    help="段 2 (C1 の上): gl = GLACIER だけ / pop = popularity だけ / both = 束 (司令 10-10: 2 本に分けて出し、両方 positive なら束)")
    a = ap.parse_args()
    assert not a.stage2 or a.mode == "c1", "段 2 は C1 の上"
    assert not a.stage3 or a.stage2, "段 3 は --stage2 (none 可) と一緒に"
    base_nb = BASE if not a.stage2 else os.path.join(ROOT, f"notebooks/submit_{a.assets_variant}_base.ipynb")
    nb = json.load(open(base_nb))
    cells = nb["cells"]
    src = ["".join(c["source"]) for c in cells]
    assert "rdkit" in src[2] and "a_infer.predict" in src[7] and "PROP-016 配線の検査" in src[8] and "submission.csv" in src[9], \
        "元 NB のセル並びが想定と違う"
    srcs = p035_e2.sources()
    blob = base64.b64encode(zlib.compress(json.dumps(srcs).encode(), 9)).decode()
    ref = {m: v["keys"] for m, v in json.load(open(P026_ENG)).items()}
    refb = base64.b64encode(zlib.compress(json.dumps(ref).encode(), 9)).decode()
    asha = json.load(open(os.path.join(E2_ASSETS, "manifest.json")))["sha256"]
    assert asha == p035_e2.asset_sha256()
    e2 = (CELL_E2.replace("__MODE__", a.mode).replace("__SRC__", blob)
          .replace("__SRC_SHA__", json.dumps({k: hashlib.sha256(v.encode()).hexdigest() for k, v in srcs.items()}, indent=1))
          .replace("__ASSET_SHA__", json.dumps(asha, indent=1)).replace("__VISIBLE_SIG__", VISIBLE_SIG).replace("__REF__", refb))
    md = dict(cells[0])
    tagv = a.mode.upper() + (f" + 段 2 {a.stage2}" if a.stage2 else "") + (" + 段 3 昇格" if a.stage3 else "")
    md["source"] = ("".join(cells[0]["source"]) + f"\n**この版: {tagv}** (`{a.slug}`)\n").splitlines(True)
    new = [md, code(p032_guard.GUARD_CELL), cells[1], cells[2], code(e2), cells[3], cells[4], cells[5], cells[6],
           code(CELL_MODE), cells[7], cells[8], code(CELL_CHECK), cells[9]]
    if a.stage2:
        fsha = {r: hashlib.sha256(open(os.path.join(FWD, r), "rb").read()).hexdigest()
                for r in ("ckpt/glacier_best.ckpt", "ms_pred_src/ms_pred/glacier/joint_model.py", "site.tar.bin")}
        fman = json.load(open(os.path.join(FWD, "manifest.json")))["sha256"]
        assert fsha == fman, "fwd 資産の sha256 が manifest と違う"
        gref = base64.b64encode(zlib.compress(json.dumps(json.load(open(GL_REF))).encode(), 9)).decode()
        psha = json.load(open(os.path.join(POPD, "manifest.json")))["sha256"]["pop.npy"]
        gl = (CELL_GL.replace("__FWD_SHA__", json.dumps(fsha, indent=1)).replace("__VISIBLE_SIG__", VISIBLE_SIG)
              .replace("__GLREF__", gref))
        # GLACIER は資産の読み込み (cells[4]) の後・参照の構築 (cells[5]) の前 (GPU が空いているうちに)。popularity は PubChem の設定 (cells[6]) の後
        if a.stage2 in ("pop", "none"):   # GLACIER を回さない (資産も付けない)
            gl = "# [PROP-035 段 2] この版は popularity だけ (GLACIER は回さない)\nGL_SCORES, GL_ITEMS = {}, []\n"
        pop = CELL_POP.replace("__POP_SHA__", psha).replace("__PARTS__", a.stage2)
        s3, c3 = [], []
        if a.stage3:
            tj = json.load(open(a.stage3))["summary"]
            ts = tj["tau_S"] if tj["tau_S"] is not None else float("inf")
            tr = tj["tau_rel"] if tj["tau_rel"] is not None else float("inf")
            s3 = [code(CELL_PROMOTE.replace("__TAU_S__", lit(ts)).replace("__TAU_REL__", lit(tr)))]
            c3 = [code(CELL_CHECK_S3.replace("__VISIBLE_SIG__", VISIBLE_SIG))]
        new = [md, code(p032_guard.GUARD_CELL), cells[1], cells[2], code(e2), cells[3], cells[4], code(gl), cells[5], cells[6],
               code(pop), *s3, code(CELL_MODE), cells[7], cells[8], code(CELL_CHECK), code(CELL_CHECK_S2), *c3, cells[9]]
    for c in new:
        if c["cell_type"] == "code":
            c["outputs"], c["execution_count"] = [], None
    nb["cells"] = new
    nb.get("metadata", {}).pop("language_info", None)   # codebase-map §11: language_info があると起動直後に ERROR になった前例
    out = os.path.join(ROOT, "data/processed/kaggle_push", a.slug)
    os.makedirs(out, exist_ok=True)
    json.dump(nb, open(os.path.join(out, f"{a.slug}.ipynb"), "w"), ensure_ascii=False, indent=1)
    md_ = {"id": f"kanekotakafumi/{a.slug}", "title": a.slug, "code_file": f"{a.slug}.ipynb", "language": "python",
           "kernel_type": "notebook", "is_private": True, "enable_gpu": bool(a.gpu), "enable_tpu": False, "enable_internet": False,
           "keywords": [], "dataset_sources": ([d.replace("casmi26-p035s2-assets", f"casmi26-{a.assets_variant}-assets") for d in DATASETS_S2
                                          if not (a.stage2 in ("pop", "none") and d.endswith("p035-fwd2"))]
                                         if a.stage2 else DATASETS), "kernel_sources": [],
           "competition_sources": ["enveda-CASMI26-molecule-id-mass-spectra"], "model_sources": [], "docker_image": IMAGE,
           **({"machine_shape": "NvidiaTeslaT4"} if a.gpu else {})}
    json.dump(md_, open(os.path.join(out, "kernel-metadata.json"), "w"), indent=1)
    print(out, len(new), "cells")


if __name__ == "__main__":
    main()
