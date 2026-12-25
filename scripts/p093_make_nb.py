"""PROP-093: 攻めの本線 casmi26-p086-src に p093 (学習した構造距離で engine 2 の類縁の近傍を選び直す) を入れた提出 NB を作る (push はしない)。

変えるのは engine 2 のセル (先頭 '# Our engine (two-ranker + BIO + AFIX) in a subprocess') だけ:
  ① ENG_FILES = scripts/p093_e2.patch_sources(本線の ENG_FILES) (casmi_engine.py のパッチ + p093.py)。本線の ENG_FILES が
     手元の engine (p093_e2.setup() の p084 + 085 の注入) と同じことを assert (= 手元の C3 と同じ文字列)
  ② subprocess の env に P093_DIR (= /kaggle/input の下の p093_meta.json の dir、ちょうど 1 つを assert)
  ③ engine の try/except の後: '[p093] LOADED ok' と SUMMARY が stdout にあることを assert (B2: 読み込みの失敗・engine の失敗で
     黙って本線に戻らない)。commit の実行 (IS_RERUN False) では g > 0 の分子 > 0・近傍が変わった分子 > 0 も assert (C9)。
     hidden では SUMMARY を log に出すだけ
他のセルは無改変。土台 = data/processed/kaggle_push/casmi26-p086-src (42 セル)。dataset_sources に --assets-ds を足す。
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p093_make_nb.py --out data/processed/kaggle_push/casmi26-p093-src \\
           --slug casmi26-p093-src --assets-ds kanekotakafumi/casmi26-ms2ds
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from p026_make_nb import code_cell  # noqa: E402
import p093_e2 as P93E  # noqa: E402

DATA = os.path.realpath(os.path.join(ROOT, "data"))
BASE_DIR = os.path.join(DATA, "processed/kaggle_push/casmi26-p086-src")
TAG = "# [PROP-093 追加]"
ENV_OLD = "env=dict(os.environ, P085_INJ='/kaggle/working/p086_inj.json'))"
ENV_NEW = "env=dict(os.environ, P085_INJ='/kaggle/working/p086_inj.json', P093_DIR=_P93_DIR))"
FIND93 = (f"{TAG} p093 の資産 (Dataset の p093_meta.json の dir)。無い・2 つ以上なら止める (黙って本線に戻らない)\n"
          "_p93_hits = sorted(glob.glob('/kaggle/input/**/p093_meta.json', recursive=True))\n"
          "assert len(_p93_hits) == 1, ('p093 の資産', _p93_hits)\n"
          "_P93_DIR = os.path.dirname(_p93_hits[0])\n"
          "P93_LOG = {}\n")
CAP_OLD = "    print(rr.stdout[-3000:]); print(rr.stderr[-3000:])\n"
CAP_NEW = CAP_OLD + (f"    {TAG} 読み込みの確認と g・近傍の変化の数\n"
                     "    P93_LOG['loaded'] = '[p093] LOADED ok' in rr.stdout\n"
                     "    _s93 = [l for l in rr.stdout.splitlines() if l.startswith('[p093] SUMMARY ')]\n"
                     "    P93_LOG['summary'] = json.loads(_s93[-1][len('[p093] SUMMARY '):]) if _s93 else None\n"
                     "    print('[p093]', json.dumps(P93_LOG), flush=True)\n")
CHECK93 = (f"{TAG} B2: p093 が読み込まれ、engine 2 が最後まで走ったこと。commit では g > 0・近傍の変化が 0 でないこと (C9)\n"
           "assert P93_LOG.get('loaded') and P93_LOG.get('summary'), ('p093 が効いていない (読み込みの失敗か engine 2 の失敗)', P93_LOG)\n"
           "if not IS_RERUN:\n"
           "    assert P93_LOG['summary']['n_mol_gpos'] > 0 and P93_LOG['summary']['n_mol_changed'] > 0, ('C9: g か近傍の変化が 0', P93_LOG)\n")


def sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def src(c) -> str:
    return "".join(c["source"])


def build_engine_cell(s: str) -> tuple[str, dict]:
    i = s.find("ENG_FILES = ")
    line = s[i:s.find("\n", i)]
    ns: dict = {}
    exec(line, ns)
    old = ns["ENG_FILES"]
    P5, _, _ = P93E.setup()
    ref = P5.sources(1)        # p093 のパッチ済み。元は patch の前の版と比べる
    unpatched = dict(ref)
    unpatched["casmi_engine.py"] = old["casmi_engine.py"]
    new = P93E.patch_sources(old)
    assert set(old) == {"pv.py", "pv_fp.py", "casmi_engine.py"}, set(old)
    for k in ("pv.py", "pv_fp.py"):
        assert old[k] == ref[k], f"本線の {k} が手元の engine と違う"
    assert new["casmi_engine.py"] == ref["casmi_engine.py"], "本線の casmi_engine.py にパッチを当てた結果が手元の engine と違う"
    assert new["p093.py"] == ref["p093.py"]
    s2 = s.replace(line, "ENG_FILES = " + repr(new))
    assert s2.count(ENV_OLD) == 1 and s2.count(CAP_OLD) == 1 and s2.count("ENG = {}\n") == 1
    s2 = s2.replace(ENV_OLD, ENV_NEW).replace(CAP_OLD, CAP_NEW).replace("ENG = {}\n", FIND93 + "ENG = {}\n", 1)
    s2 = s2.rstrip("\n") + "\n" + CHECK93
    if "import glob" not in s2:
        s2 = "import glob\n" + s2
    compile(s2, "engine_cell", "exec")
    return s2, dict(engine_old=sha(old["casmi_engine.py"]), engine_new=sha(new["casmi_engine.py"]), p093=sha(new["p093.py"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--slug", required=True)
    ap.add_argument("--assets-ds", required=True)
    a = ap.parse_args()
    assert os.path.abspath(a.out) != os.path.abspath(BASE_DIR)
    nb = json.load(open(os.path.join(BASE_DIR, "casmi26-p086.ipynb")))
    md = json.load(open(os.path.join(BASE_DIR, "kernel-metadata.json")))
    cells = nb["cells"]
    assert len(cells) == 42, len(cells)
    ie = [k for k, c in enumerate(cells) if c["cell_type"] == "code" and src(c).startswith("# Our engine (two-ranker + BIO + AFIX) in a subprocess")]
    assert len(ie) == 1, ie
    s_new, info = build_engine_cell(src(cells[ie[0]]))
    cells[ie[0]] = code_cell(s_new)
    os.makedirs(a.out, exist_ok=True)
    name = "casmi26-p093.ipynb"
    json.dump(nb, open(os.path.join(a.out, name), "w"), indent=1, ensure_ascii=False)
    ds = list(md["dataset_sources"]) + ([a.assets_ds] if a.assets_ds not in md["dataset_sources"] else [])
    md.update(id=f"kanekotakafumi/{a.slug}", title=a.slug, code_file=name, enable_gpu=False, dataset_sources=ds)
    json.dump(md, open(os.path.join(a.out, "kernel-metadata.json"), "w"), indent=1)
    info.update(slug=a.slug, base="casmi26-p086-src", engine_cell=ie[0], cell_sha=sha(s_new), dataset_sources=ds,
                docker_image=md.get("docker_image"))
    json.dump(info, open(os.path.join(a.out, "nb_build.json"), "w"), indent=1, ensure_ascii=False)
    print(json.dumps(info, ensure_ascii=False))


if __name__ == "__main__":
    main()
