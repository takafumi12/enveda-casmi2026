#!/usr/bin/env python3
"""ダッシュボードの class 配分シナリオの CI 用に、既存の strata json に分子ごとの値 (panels[p]["mol"]) を足す (司令指示)。

保存済みの候補表に eval_panels.py を同じ引数で掛け直し (決定的な採点、ranker の再学習なし)、出力先は一時 dir
(CASMI_STRATA_DIR)。掛け直した json から新しい欄 (mol・scoring・base_id) を除いたものが既存の json と**完全一致**
する場合だけ、既存の json に mol 欄を足して書き戻す。1 件でも差があれば書き戻さず、差の場所を出して止める。
引数は実行時のログの行 (run_limited の行) から取る。leak・reconstructed は空白を含むので p009 の遡りの chain
(experiments/evidence/p009-retro/retro_chain.sh) と同じ値を使う。

  .venv/bin/python scripts/p010_backfill_mol.py [--ids p010-m1,...]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STRATA = ROOT / "experiments/strata"
TMP = ROOT / "data/processed/p010/backfill"
LOGS = {"p002-a-ranker-v2": "data/processed/logs/p009_retro_r3b.log", "p003-gate0": "data/processed/logs/p009_retro_r3b.log",
        "p004-gate0-tau080": "data/processed/logs/p009_retro_r3b.log", "p006-m2": "data/processed/logs/p009_retro_r3b.log",
        "p008-own-judge": "data/processed/p008/logs/judge.log", "p010-m1": "data/processed/logs/p010_judge2.log",
        "p010-m1pc": "data/processed/logs/p010_judge2.log", "p011-b1": "data/processed/p011/logs/eval_B1.log",
        "p011-b2": "data/processed/p011/logs/eval_B2.log", "p011-b12-judge": "data/processed/p011/logs/eval_B12.log"}
NEW = {"mol", "scoring", "base_id"}


def args_from_retro(sid: str) -> list[str]:
    """retro_chain.sh と同じ引数 (ループは同じ形で組み、空白を含む --leak / --reconstructed は chain の文字列をそのまま使う)。"""
    sh = (ROOT / "experiments/evidence/p009-retro/retro_chain.sh").read_text(encoding="utf-8")
    quoted = dict(re.findall(r'--(leak|reconstructed) "([^"]+)"', sh))
    if sid == "p002-a-ranker-v2":
        A = [x for e in ("t0", "t101", "t102") for s in range(3) for x in ("--arm", f"{e}:{s}:data/processed/p005_cands/{e}/cands_s{s}.parquet")]
        return A + ["--out", "x", "--strata-id", sid, "--ledger-id", sid]
    if sid == "p003-gate0":
        return ["--arm", "t0:0:data/processed/p009_arms/p003-gate0/t0/cands_s0.parquet",
                "--base", "t0:0:data/processed/p005_cands/t0/cands_s0.parquet", "--out", "x", "--strata-id", sid,
                "--ledger-id", sid, "--leak", quoted["leak"]]
    if sid == "p004-gate0-tau080":
        A = [x for s in range(3) for x in ("--arm", f"t0:{s}:data/processed/p009_arms/p004-gate0-tau080/t0/cands_s{s}.parquet",
                                          "--base", f"t0:{s}:data/processed/p005_cands/t0/cands_s{s}.parquet")]
        return A + ["--out", "x", "--strata-id", sid, "--ledger-id", "p004-gate0", "--reconstructed", quoted["reconstructed"]]
    if sid == "p006-m2":
        A = [x for e in ("t0", "t101", "t102") for s in range(5)
             for x in ("--arm", f"{e}:{s}:data/processed/p006/m2_cands/{e}/s{s}.parquet", "--base", f"{e}:{s}:data/processed/p006/a_lists/{e}/s{s}.parquet")]
        return A + ["--extra-source", "pubchem:structure_db:data/processed/p006/pubchem_keys.parquet", "--out", "x",
                    "--strata-id", sid, "--ledger-id", sid]
    raise KeyError(sid)


def args_from_log(sid: str) -> list[str]:
    lines = [l for l in (ROOT / LOGS[sid]).read_text(encoding="utf-8", errors="replace").splitlines()
             if l.startswith("[run_limited]") and "eval_panels.py" in l and re.search(rf"--strata-id {re.escape(sid)}(\s|$)", l)]
    assert lines, f"{sid}: ログに eval_panels の行が無い"
    toks = lines[-1].split(" : ", 1)[1].split()
    assert "--leak" not in toks and "--reconstructed" not in toks, f"{sid}: 空白を含む引数はログから復元できない"
    i = toks.index("scripts/eval_panels.py")
    return toks[i + 1:]


def strip_new(o):
    if isinstance(o, dict):
        return {k: strip_new(v) for k, v in o.items() if k not in NEW}
    if isinstance(o, list):
        return [strip_new(v) for v in o]
    return o


def first_diff(a, b, path="") -> str | None:
    if type(a) is not type(b):
        return f"{path}: 型 {type(a).__name__} vs {type(b).__name__}"
    if isinstance(a, dict):
        if set(a) != set(b):
            return f"{path}: キー {sorted(set(a) ^ set(b))[:5]}"
        for k in a:
            d = first_diff(a[k], b[k], f"{path}/{k}")
            if d:
                return d
        return None
    if isinstance(a, list):
        if len(a) != len(b):
            return f"{path}: 長さ {len(a)} vs {len(b)}"
        for i, (x, y) in enumerate(zip(a, b)):
            d = first_diff(x, y, f"{path}[{i}]")
            if d:
                return d
        return None
    return None if a == b else f"{path}: {a!r} vs {b!r}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", default=",".join(LOGS))
    a = ap.parse_args()
    res = {}
    for sid in a.ids.split(","):
        old_p = STRATA / f"{sid}.json"
        old = json.loads(old_p.read_text(encoding="utf-8"))
        assert not old.get("superseded_by")
        if any("mol" in p for p in old["panels"].values()):
            res[sid] = "既に mol あり"
            continue
        args = args_from_retro(sid) if "p009_retro" in LOGS[sid] else args_from_log(sid)
        i = args.index("--out")
        args[i + 1] = str(TMP / f"{sid}-eval")                 # 判定の evidence は上書きしない
        env = {**os.environ, "CASMI_STRATA_DIR": str(TMP / "strata"), "CASMI_NO_REGEN": "1"}
        r = subprocess.run([sys.executable, str(ROOT / "scripts/eval_panels.py"), *args], cwd=ROOT, env=env,
                           capture_output=True, text=True)
        assert r.returncode == 0, f"{sid}: eval_panels 失敗\n{r.stderr[-1500:]}"
        new = json.loads((TMP / "strata" / f"{sid}.json").read_text(encoding="utf-8"))
        assert all("mol" in p for p in new["panels"].values()), f"{sid}: 掛け直しの json に mol が無い"
        d = first_diff(old, strip_new(new))
        if d:
            res[sid] = f"不一致 (書き戻さない): {d}"
            print(sid, res[sid], flush=True)
            continue
        for p, pv in old["panels"].items():
            pv["mol"] = new["panels"][p]["mol"]
        tmp = old_p.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(old, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, old_p)
        res[sid] = "一致 → mol を追加"
        print(sid, res[sid], {p: len(new["panels"][p]["mol"]["qid"]) for p in new["panels"]}, flush=True)
    (TMP / "backfill.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    bad = [k for k, v in res.items() if v.startswith("不一致")]
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
