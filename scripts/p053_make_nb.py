#!/usr/bin/env python3
"""PROP-053: 攻め (casmi26-p042-src v2) の提出 NB に X = WR1 の重み付きの束ね方のパッチを入れる (規約系統は 049 の LB の後に足す)。

元の NB は sha256 で固定し、パッチ (scripts/p053_patches.py) は「文字列の挿入」と「新しいセル」だけ:
  攻め: cell 8 (engine 2) の ENG_FILES を書き出す前に casmi_engine.py を置換・pv_fp.py に追記 /
        cell 13 (engine 1 の準備) の後に Engine.run・v6_items のパッチのセル / 末尾に健全性のセル。PubChem (cell 10) は変えない (承認 a)
出力: data/processed/kaggle_push/casmi26-p053-atk-src/ (NB・kernel-metadata.json・nb_build.json)
  scripts/run_limited.sh --cores 1 .venv/bin/python scripts/p053_make_nb.py atk
"""
import copy
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import p053_patches as PT  # noqa: E402

PUSH = os.path.join(ROOT, "data/processed/kaggle_push")
SRC = {
    "atk": dict(nb="casmi26-p042-src/casmi26-p042.ipynb", sha="268dc0512662c1275570a0cabe1f1cc3ab20a951effd92659ec371c22930341b",
                meta="casmi26-p042-src/kernel-metadata.json", slug="casmi26-p053-atk-src"),
    "cons": dict(nb="casmi26-p035-s2gl-src/casmi26-p035-s2gl-src.ipynb", sha="03f8811f7764c52ac7d47cb6c1eaa4034da015653fcb497eefb659545dadf84e",
                 meta="casmi26-p035-s2gl-src/kernel-metadata.json", slug="casmi26-p053-cons-src"),
}


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


def src_of(c):
    return "".join(c["source"])


def set_src(c, s):
    c["source"] = s.splitlines(keepends=True)


def code_cell(s):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": s.splitlines(keepends=True)}


def insert_before(c, anchor, code):
    s = src_of(c)
    assert s.count(anchor) == 1, f"挿入位置が 1 か所でない: {anchor[:60]!r} ({s.count(anchor)})"
    set_src(c, s.replace(anchor, code + anchor))


def find_cell(cells, head):
    hit = [i for i, c in enumerate(cells) if src_of(c).startswith(head)]
    assert len(hit) == 1, (head, hit)
    return hit[0]


def build(kind):
    cfg = SRC[kind]
    raw = open(os.path.join(PUSH, cfg["nb"])).read()
    assert hashlib.sha256(raw.encode()).hexdigest() == cfg["sha"], f"{kind}: 元の NB の版が違う"
    nb = json.loads(raw)
    cells = nb["cells"]
    orig = [sha(src_of(c)) for c in cells]
    log = {"kind": kind, "base_nb": cfg["nb"], "base_sha": cfg["sha"], "n_cells_base": len(cells), "changes": []}
    if kind == "atk":
        i8 = find_cell(cells, "# Our engine (two-ranker + BIO + AFIX) in a subprocess")
        insert_before(cells[i8], "for _n, _src in ENG_FILES.items():\n", PT.e2_patch_code("ENG_FILES"))
        i13 = find_cell(cells, "# v1 engine exactly as in v3.6")
        cells.insert(i13 + 1, code_cell(PT.E1_CELL))
        cells.append(code_cell(PT.ATK_HEALTH))
        log["changes"] = [f"cell {i8}: engine 2 patch (casmi_engine.py 置換 + pv_fp.py 追記)", f"insert after {i13}: engine 1 patch", "append: health",
                          "PubChem (cell 10) は変えない"]
    else:
        raise SystemExit("規約系統は PROP-049 の規約系統の LB の後に足す (§3.2)")
    # 元のセルで変わっていないもの・変わったものを記録
    now = [sha(src_of(c)) for c in cells]
    log["unchanged_base_cells"] = sum(1 for h in orig if h in now)
    log["n_cells_out"] = len(cells)
    for c in cells:
        if c["cell_type"] == "code":
            compile(src_of(c), "<cell>", "exec")      # 構文の検査 (実行はしない)
    out = os.path.join(PUSH, cfg["slug"])
    os.makedirs(out, exist_ok=True)
    fn = cfg["slug"] + ".ipynb"
    js = json.dumps(nb, ensure_ascii=False, indent=1)
    open(os.path.join(out, fn), "w").write(js)
    meta = json.load(open(os.path.join(PUSH, cfg["meta"])))
    meta.update(id=f"kanekotakafumi/{cfg['slug']}", title=cfg["slug"], code_file=fn)
    json.dump(meta, open(os.path.join(out, "kernel-metadata.json"), "w"), indent=1)
    log["out_sha"] = hashlib.sha256(js.encode()).hexdigest()
    log["patches_sha"] = hashlib.sha256(open(os.path.join(HERE, "p053_patches.py"), "rb").read()).hexdigest()
    json.dump(log, open(os.path.join(out, "nb_build.json"), "w"), indent=1, ensure_ascii=False)
    print(kind, json.dumps(log, ensure_ascii=False))


if __name__ == "__main__":
    for k in sys.argv[1:] or ["atk"]:
        build(k)
