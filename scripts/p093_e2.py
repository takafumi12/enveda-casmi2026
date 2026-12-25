"""PROP-093: engine 2 (本線 p086 = p084 の engine + 085 の注入の記録 + 086 の 2 回採点) に p093 の近傍の差し替えを入れて手元で回す。

engine のソースの作り方は scripts/p086_e2.py の --base p084 と同じ (P5.sources ← p084_parts.engine_sources)。その上に patch_sources() で:
  - casmi_engine.py: `import p093 as _p93`、molecule_channels の ana・anapol を _p93.analogs / _p93.analogs_pol に、
    main の build_index の直後に _p93.attach、compute_channels の後に SUMMARY の log
  - ENG_FILES に p093.py (= scripts/p093_lib.py) を足す
P093_DIR が無ければ p093 は何もしない = 本線と同じ。提出 NB の生成も patch_sources() を使う (唯一の場所)。

モード (--mode):
  base  : P093_DIR なし (同じ環境で本線を回し直す、M3)。eng_lists = p084 の保存物と全分子一致を assert
  g0    : P093_DIR あり・P093_FORCE_G0=1 (全部の計算をして g ≡ 0) → eng_lists = p084 の保存物と全分子一致を assert (C3)
  live  : P093_DIR あり (本当の g)。smoke の assert: g > 0 の分子 > 0・近傍が変わった分子 > 0・list が変わった分子 > 0 (C9)
--stub: MS2DS・Evaluator を乱数射影の代用に (取得前の配線の検査、資産は data/processed/p093/assets_stub)
出力: data/processed/p093/e2/<mode>[_stub]/e2k25/<panel>/{eng_lists.json, eng_runner.log, p093_check.json}
usage:
  CUDA_VISIBLE_DEVICES=$(scripts/gpu_pick.sh) CASMI_MEM_GB=0 NUMBA_NUM_THREADS=12 scripts/run_limited.sh --cores 12 .venv_fwd/bin/python \\
      scripts/p093_e2.py --panel e180_400 --mode g0 --stub
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

PATCHES = [
    ("import pv\nfrom pv import CFG\n", "import pv\nfrom pv import CFG\nimport p093 as _p93\n"),
    ("    Q = [Q[i] for i in keep]; precs = np.asarray(precs)[keep]; pols = np.asarray(pols)[keep]\n",
     "    Q = [Q[i] for i in keep]; precs = np.asarray(precs)[keep]; pols = np.asarray(pols)[keep]\n"
     "    _qi = _p93.qinfo(specs, keep, precs, pols, target)\n"),
    ("    p, s = analog_search(I[\"all\"], Q, target)\n    ana = top_analogs(p, s)\n",
     "    ana = _p93.analogs(analog_search, top_analogs, I[\"all\"], Q, target, _qi)\n"),
    ("    ps, ss = [], []\n    for sign, name in ((1, \"pos\"), (-1, \"neg\")):\n        QQ = [q for q, pl in zip(Q, pols) if pl == sign]\n"
     "        if QQ:\n            p, s = analog_search(I[name], QQ, target); ps.append(p); ss.append(s)\n"
     "    anapol = top_analogs(np.concatenate(ps), np.concatenate(ss)) if ps else []\n",
     "    anapol = _p93.analogs_pol(analog_search, top_analogs, I, Q, pols, target, _qi)\n"),
    ("    I = build_index(L)\n", "    I = build_index(L)\n    _p93.attach(L, I, train_path)\n"),
    ("    mols, recs = compute_channels(L, I, (single, merged, dev), te)\n",
     "    mols, recs = compute_channels(L, I, (single, merged, dev), te)\n"
     "    print('[p093] SUMMARY', __import__('json').dumps(_p93.summary()), flush=True)\n"),
]


def patch_sources(src: dict) -> dict:
    """engine 2 の ENG_FILES (+ eng_runner.py) → p093 を入れた版。各パッチの元の文字列が 1 回だけあることを assert"""
    out = dict(src)
    ce = out["casmi_engine.py"]
    for old, new in PATCHES:
        assert ce.count(old) == 1, ("p093 のパッチの元が 1 回でない", old[:60], ce.count(old))
        ce = ce.replace(old, new)
    out["casmi_engine.py"] = ce
    out["p093.py"] = open(os.path.join(HERE, "p093_lib.py")).read()
    return out


def setup():
    """P5 (085 の run) を本線 p086 の engine (p084 の engine + 注入 + 2 回採点) + p093 のパッチに向ける。(P5, P6, Q) を返す"""
    import p085_e2 as P5
    import p086_e2 as P6
    import importlib
    if P6.P84_SCRIPTS not in sys.path:
        sys.path.insert(0, P6.P84_SCRIPTS)
    Q = importlib.import_module("p084_parts")
    import p035_e2 as E2
    if not getattr(P5, "_p093", False):
        _src84 = Q.engine_sources()
        E2.sources = lambda: dict(_src84)
        _sources85 = P5.sources
        P5.sources = lambda ncpu: patch_sources(_sources85(ncpu))
        P5.RUNNER = P6.RUNNER86
        P5._p093 = True
    return P5, P6, Q


def engine_dir(dst: str, ncpu: int = 8) -> str:
    """手元の学習 (pairs) で engine の関数を import するため、本線 + p093 のソースを dst に書く。/kaggle/input は使わない関数だけ呼ぶこと"""
    P5, _, _ = setup()
    os.makedirs(dst, exist_ok=True)
    for k, v in P5.sources(ncpu).items():
        open(os.path.join(dst, k), "w").write(v)
    return dst


def run(panel: str, mode: str, stub: bool) -> dict:
    P5, P6, Q = setup()
    import p071_e2 as E71
    out_root = os.path.join(os.path.realpath(os.path.join(ROOT, "data")), "processed/p093/e2", mode + ("_stub" if stub else ""))
    P5.OUT = out_root
    work = os.path.join(out_root, "e2k25", panel)
    inp = os.path.join(work, "kroot", "input")
    os.makedirs(inp, exist_ok=True)
    dst, tgt = os.path.join(inp, Q.PCL_DS_NAME), str(Path(Q.PCL_LOCAL).resolve())
    if os.path.islink(dst) and os.readlink(dst) != tgt:
        os.remove(dst)
    if not os.path.islink(dst):
        os.symlink(tgt, dst)
    P6.links_resolved(inp)
    sha = {f: E71._sha_file(os.path.join(Q.PCL_LOCAL, f)) for f in Q.PCL_SHA}
    assert sha == Q.PCL_SHA, sha
    env_keys = ("P093_DIR", "P093_FORCE_G0", "P093_STUB")
    for k in env_keys:
        os.environ.pop(k, None)
    if mode != "base":
        adir = os.path.join(os.path.realpath(os.path.join(ROOT, "data")), "processed/p093", "assets_stub" if stub else "assets")
        assert os.path.exists(os.path.join(adir, "p093_meta.json")), f"資産が無い {adir}"
        os.environ["P093_DIR"] = str(Path(adir).resolve())
        if stub:
            os.environ["P093_STUB"] = "1"
        if mode == "g0":
            os.environ["P093_FORCE_G0"] = "1"
    meta = P5.run("e2k25", panel, None)            # subprocess は os.environ を引き継ぐ
    lg = open(os.path.join(work, "eng_runner.log")).read()
    res = json.load(open(os.path.join(work, "eng_lists.json")))
    ref = json.load(open(os.path.join(ROOT, "data/processed/p084/e2/pcl", panel, "eng_lists.json")))
    n_pcl = re.findall(r"\+ PubChemLite CC0 ([0-9,]+) new structures", lg)
    assert "PubChemLite CC0 skipped" not in lg and len(n_pcl) == 1 and int(n_pcl[0].replace(",", "")) == Q.N_PCNEW, n_pcl
    changed = [m for m in res if res[m] != ref.get(m)]
    summ = re.findall(r"\[p093\] SUMMARY (\{.*\})", lg)
    loaded = "[p093] LOADED ok" in lg
    out = dict(panel=panel, mode=mode, stub=stub, secs=meta["secs"], n=len(res), n_ref=len(ref), list_changed=len(changed),
               changed_ex=changed[:5], loaded=loaded, summary=json.loads(summ[-1]) if summ else None, code_commit=P6.code_commit())
    s = out["summary"] or {}
    if mode == "base":
        out["ok"] = bool(not changed and len(res) == len(ref) and not loaded and s.get("active") is False)
    elif mode == "g0":
        out["ok"] = bool(not changed and len(res) == len(ref) and loaded and s.get("n_mol", 0) > 0 and s.get("n_mol_changed") == 0)
    else:
        out["ok"] = bool(loaded and s.get("n_mol_gpos", 0) > 0 and s.get("n_mol_changed", 0) > 0 and len(changed) > 0)
    json.dump(out, open(os.path.join(work, "p093_check.json"), "w"), indent=1, ensure_ascii=False)
    print("[p093 e2]", json.dumps(out, ensure_ascii=False), flush=True)
    assert out["ok"], f"p093 e2 {panel} {mode}: 検査に落ちた"
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", choices=["e180_400", "e180_rest1172", "mb116"], required=True)
    ap.add_argument("--mode", choices=["base", "g0", "live"], required=True)
    ap.add_argument("--stub", action="store_true")
    a = ap.parse_args()
    run(a.panel, a.mode, a.stub)
