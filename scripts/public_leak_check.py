"""public repo の push 前検査: 履歴の全 blob にコンペデータ (train/test) 由来の痕跡や第三者の転載が無いか数える。

rules §7 でコンペデータの再配布は禁止。2026-10-19 に履歴から除去した基準 (.gitignore 末尾) と同じ線で落とす:
  - *.parquet (圧縮で中身を照合できないので一律)
  - テキストで train の inchikey14 / normalized_smiles・test の molecule_id / spectrum_id の異なり数の合計 ≥ 10
  - Kaggle のページ・discussion の転載 (reference/pages|discussions/、discussions/、discussion_*.json)
鍵は data/raw から作り data/processed/public_leak/keys.pkl に置く。hook は追跡対象の .githooks/ (core.hooksPath、--install で設定):
pre-commit が --staged、pre-push が全履歴。

  .venv/bin/python scripts/public_leak_check.py            # HEAD から辿れる全履歴を検査、違反があれば exit 1
  .venv/bin/python scripts/public_leak_check.py --staged   # index に載った blob だけ (commit 前)
  .venv/bin/python scripts/public_leak_check.py --install  # git config core.hooksPath .githooks
"""
import argparse
import pickle
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KEYS = ROOT / "data/processed/public_leak/keys.pkl"
THRESHOLD = 10
THIRD_PARTY = re.compile(r"(^reference/(pages|discussions)/|/discussions/|(^|/)discussion_[^/]*\.json$)")
IK = re.compile(rb"(?<![A-Z])[A-Z]{14}(?![A-Z])")
TID = re.compile(rb"\b[ms]_[0-9a-f]{6,8}\b")
TOK = re.compile(rb"[^\s\"',|`;{}<>]+")


def load_keys():
    if KEYS.exists():
        return pickle.loads(KEYS.read_bytes())
    import pyarrow.parquet as pq
    tr = pq.read_table(ROOT / "data/raw/train.parquet", columns=["inchikey14", "normalized_smiles"])
    te = pq.read_table(ROOT / "data/raw/test.parquet", columns=["molecule_id", "spectrum_id"])
    keys = {"ik14": set(tr.column("inchikey14").to_pylist()) - {None},
            "smiles": set(tr.column("normalized_smiles").to_pylist()) - {None},
            "test_id": set(te.column("molecule_id").to_pylist()) | set(te.column("spectrum_id").to_pylist())}
    KEYS.parent.mkdir(parents=True, exist_ok=True)
    KEYS.write_bytes(pickle.dumps(keys))
    return keys


def count_hits(data, K):
    return (len({m for m in IK.findall(data) if m.decode() in K["ik14"]})
            + len({t for t in TOK.findall(data) if len(t) > 5 and t.decode("utf-8", "ignore") in K["smiles"]})
            + len({m for m in TID.findall(data) if m.decode() in K["test_id"]}))


def history_blobs(rev):
    raw = subprocess.run(["git", "-C", str(ROOT), "log", rev, "--format=", "--raw", "--no-abbrev", "--no-renames", "-m"],
                         capture_output=True, check=True).stdout.decode().splitlines()
    blob2paths = defaultdict(set)
    for line in raw:
        if line.startswith(":"):
            meta, path = line.split("\t", 1)
            if set(meta.split()[3]) != {"0"}:
                blob2paths[meta.split()[3]].add(path)
    return blob2paths


def staged_blobs():
    """index と HEAD の差分で、追加・変更された blob (削除は除く)。"""
    raw = subprocess.run(["git", "-C", str(ROOT), "diff", "--cached", "--raw", "--no-abbrev", "--no-renames", "--diff-filter=d"],
                         capture_output=True, check=True).stdout.decode().splitlines()
    blob2paths = defaultdict(set)
    for line in raw:
        if line.startswith(":"):
            meta, path = line.split("\t", 1)
            blob2paths[meta.split()[3]].add(path)
    return blob2paths


def scan(blob2paths):
    K = load_keys()
    bad = []
    p = subprocess.Popen(["git", "-C", str(ROOT), "cat-file", "--batch"], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    for b, paths in blob2paths.items():
        p.stdin.write((b + "\n").encode())
        p.stdin.flush()
        size = int(p.stdout.readline().split()[2])
        data = p.stdout.read(size)
        p.stdout.read(1)
        for path in paths:
            if path.endswith(".parquet"):
                bad.append((path, "parquet"))
            elif THIRD_PARTY.search(path):
                bad.append((path, "第三者の転載"))
        if not any(path.endswith(".parquet") for path in paths) and b"\0" not in data[:8000]:
            n = count_hits(data, K)
            if n >= THRESHOLD:
                bad += [(path, f"コンペデータの識別子 {n} 個") for path in paths]
    p.stdin.close()
    return sorted(set(bad)), len(blob2paths)


def install():
    subprocess.run(["git", "-C", str(ROOT), "config", "core.hooksPath", ".githooks"], check=True)
    old = Path(subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--git-common-dir"], capture_output=True, text=True,
                              check=True).stdout.strip()) / "hooks/pre-push"
    if not old.is_absolute():
        old = ROOT / old
    old.unlink(missing_ok=True)   # 旧 --install が置いた .git/hooks/pre-push (core.hooksPath で無効になるが紛らわしい)
    print("core.hooksPath = .githooks (pre-commit: --staged / pre-push: 全履歴)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rev", default="HEAD")
    ap.add_argument("--staged", action="store_true")
    ap.add_argument("--install", action="store_true")
    a = ap.parse_args()
    if a.install:
        return install()
    bad, n = scan(staged_blobs() if a.staged else history_blobs(a.rev))
    if bad:
        print(f"🔴 public_leak_check: {len(bad)} 件 (blob {n} 個を検査)。commit / push を止める。"
              "手元に残すなら .gitignore へ (git rm --cached <path>)", file=sys.stderr)
        for path, why in bad[:50]:
            print(f"  {why}: {path}", file=sys.stderr)
        sys.exit(1)
    print(f"public_leak_check: OK (blob {n} 個)")


if __name__ == "__main__":
    main()
