"""PROP-035: 公開 engine 2 (prvsiyan → megayak → seyit の two-ranker + BIO + AFIX) を b421 の NB から無改変で取り出す / 手元で回す。

取り出し: b421 cell 6 の ENG_FILES (pv.py・pv_fp.py・casmi_engine.py) と eng_runner.py の文字列を sha256 で固定して返す
(b420 の cell 6 とも同一。Ahmed の資産には依存しない — p035-s0)。

手元の実行 (段 1 の一致率の事前確認、レビュー B4・R9):
  - '/kaggle/input' → <work>/kroot/input (E2 の資産 5 個とコンペ dir のシンボリックリンクだけを置く = 自前資産の同名ファイルを掴まない)
  - eng_runner の workers=os.cpu_count() → affinity のコア数 (run_limited の上限を守る。Kaggle の NB では置き換えない)
  - --rdkit-overlay <site-packages>: その rdkit (と rdkit.libs) を PYTHONPATH の先頭に足す (主 rdkit 2026.3.3 で E2 を回す場合)
usage:
  CASMI_MAX_WORKERS=16 NUMBA_NUM_THREADS=16 scripts/run_limited.sh --cores 16 .venv_fwd/bin/python scripts/p035_e2.py \
      --comp data/raw --work data/processed/p035/e2_local/rd2025 [--rdkit-overlay .venv/lib/python3.12/site-packages]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
B421 = os.path.join(ROOT, "data/external/pub420/casmi26-b421/casmi26-b421.ipynb")
SHA = {  # p035-s0 で記録した値 (b420 の cell 6 と同一)
    "cell6": "e5e4d2161b58fbd694780fd82bfd6f1238605a069d30f12bef2745725d43c945",
    "pv.py": "1aeee82124c7e9b338b6fb1db4a117cfd1ee21a9a990ecbb338d7c5bc891c730",
    "pv_fp.py": "86a760b10a75f3b527a75fca8533e030783c3fd542daaca4711e051734914bcd",
    "casmi_engine.py": "67e4994c2597f4b43009f3532fa322c43bf043318b2ccdbbf0708c25f1a65455",
    "eng_runner.py": "35b5e8cc4bd05dfd46d21762bbecf717eddc86ba7f23de135cdb19a2f47dc9a2",
}
# E2 が開く資産 (元の Dataset 名のサブディレクトリのまま。eng_runner は 'casmi26-fp-models-v2' をパスに含む fp_*.pt だけを使う)
E2_DIRS = ["casmi26-fp-models-v2", "casmi26-ranker-features", "casmi26-simulated-ranker-rows",
           "coconut-casmi26-candidates", "chebi-lipidmaps-casmi26"]
P026_ASSETS = os.path.join(ROOT, "data/processed/kaggle_assets/casmi26-p026-b420-assets")
_RUNNER_HEAD = "open(os.path.join(ENG_DIR, 'eng_runner.py'), 'w').write("


def _sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def sources(nb_path: str = B421) -> dict:
    """{ファイル名: ソース文字列} (pv.py・pv_fp.py・casmi_engine.py・eng_runner.py)。sha256 が違えば止める。"""
    nb = json.load(open(nb_path))
    cell = "".join(nb["cells"][6]["source"])
    assert _sha(cell) == SHA["cell6"], "b421 cell 6 の版が違う"
    i = cell.find("ENG_FILES =")
    ns: dict = {}
    exec(cell[i:cell.find("\n", i)], ns)  # 辞書リテラル 1 行だけ
    out = dict(ns["ENG_FILES"])
    j = cell.find(_RUNNER_HEAD)
    line = cell[j:cell.find("\n", j)]
    out["eng_runner.py"] = eval(line[len(_RUNNER_HEAD):-1])  # 文字列リテラル
    for k, v in out.items():
        assert _sha(v) == SHA[k], f"{k} の sha256 が違う"
    assert set(out) == {"pv.py", "pv_fp.py", "casmi_engine.py", "eng_runner.py"}
    return out


def asset_sha256() -> dict:
    """E2 資産の期待 sha256 ({'<dataset>/<file>': sha}) = p026 の照合済みの値。"""
    d = json.load(open(os.path.join(ROOT, "experiments/evidence/p026-s1/assets_sha256.json")))
    out = {}
    for ref, v in d.items():
        slug = ref.split("/")[-1]
        if slug in E2_DIRS:
            for f, r in v["files"].items():
                out[f"{slug}/{f}"] = r["sha256"]
    assert {k.split("/")[0] for k in out} == set(E2_DIRS), "p026 の sha256 表から E2 の資産が全部引けない"
    return out


def run_local(comp: str, work: str, rdkit_overlay: str | None) -> dict:
    comp = os.path.abspath(comp)
    kroot = os.path.abspath(os.path.join(work, "kroot"))
    inp = os.path.join(kroot, "input")
    eng = os.path.join(os.path.abspath(work), "eng")
    os.makedirs(inp, exist_ok=True)
    os.makedirs(eng, exist_ok=True)
    for d in E2_DIRS:
        dst = os.path.join(inp, d)
        if not os.path.islink(dst):
            os.symlink(os.path.join(P026_ASSETS, d), dst)
    src = sources()
    ncpu = len(os.sched_getaffinity(0))
    for k, v in src.items():
        v = v.replace("/kaggle/input", inp)
        if k == "eng_runner.py":
            assert v.count("workers=os.cpu_count()") == 1
            v = v.replace("workers=os.cpu_count()", f"workers={ncpu}")
        open(os.path.join(eng, k), "w").write(v)
    env = dict(os.environ)
    if rdkit_overlay:
        ov = os.path.join(os.path.abspath(work), "rdkit_overlay")
        os.makedirs(ov, exist_ok=True)
        for n in os.listdir(rdkit_overlay):
            if n == "rdkit" or n.startswith("rdkit.") or n.startswith("rdkit-") or n == "rdkit.libs":
                p = os.path.join(ov, n)
                if not os.path.islink(p):
                    os.symlink(os.path.join(os.path.abspath(rdkit_overlay), n), p)
        env["PYTHONPATH"] = ov + os.pathsep + env.get("PYTHONPATH", "")
    out = os.path.join(os.path.abspath(work), "eng_lists.json")
    t0 = time.time()
    cmd = [sys.executable, os.path.join(eng, "eng_runner.py"), os.path.join(comp, "test.parquet"),
           os.path.join(comp, "train.parquet"), os.path.join(comp, "sample_submission.csv"), out]
    r = subprocess.run(cmd, cwd=eng, env=env, capture_output=True, text=True)
    open(os.path.join(work, "eng_runner.log"), "w").write(r.stdout + "\n--- stderr ---\n" + r.stderr)
    assert r.returncode == 0, r.stderr[-3000:]
    rd = subprocess.run([sys.executable, "-c", "import rdkit; print(rdkit.__version__)"], env=env,
                        capture_output=True, text=True).stdout.strip()
    meta = dict(secs=round(time.time() - t0), rdkit=rd, workers=ncpu, n=len(json.load(open(out))))
    json.dump(meta, open(os.path.join(work, "meta.json"), "w"), indent=1)
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--comp", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--rdkit-overlay")
    a = ap.parse_args()
    print(run_local(a.comp, a.work, a.rdkit_overlay), flush=True)
