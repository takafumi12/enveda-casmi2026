"""PROP-071: 攻めの本線の資産 Dataset (casmi26-p026-b420-assets) から旧 BIO (chebi-lipidmaps-casmi26/) だけを外し、新 BIO
(sergiomalv/casmi-chebi-lmsd-structures、CC BY 4.0) を `casmi-chebi-lmsd-structures/` に入れた新しい private Dataset の中身を作る。
旧の Dataset は書き換えない (p070-src など LB の付いた版の再現性を残す)。

- 旧のファイルは hard link。MANIFEST_p026.json の sha256 と全数で照合してから置く (照合の正本になる)
- 新 BIO は bio_fp.npy・bio_mass.npy・bio_meta.pkl と ATTRIBUTION.md (帰属表示) だけ
- MANIFEST_p071.json: 全ファイルの sha256・bytes・出どころ。提出 NB の健全性セル (p071_parts.BIO_HEALTH) が読む
出力: data/processed/kaggle_assets/casmi26-p071-assets/
usage: CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p071_build_assets.py
"""
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data/processed/kaggle_assets/casmi26-p026-b420-assets"
BIO = ROOT / "data/external/sergiomalv_chebi_lmsd"
OUT = ROOT / "data/processed/kaggle_assets/casmi26-p071-assets"
SLUG = "kanekotakafumi/casmi26-p071-assets"
OLD_BIO_DIR = "chebi-lipidmaps-casmi26"
NEW_BIO_DIR = "casmi-chebi-lmsd-structures"
BIO_FILES = ("bio_fp.npy", "bio_mass.npy", "bio_meta.pkl", "ATTRIBUTION.md")


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def main():
    assert not OUT.exists(), f"{OUT} が既にある (作り直すなら消してから)"
    man = json.load(open(SRC / "MANIFEST_p026.json"))
    files = man["files"]
    keep = {k: v for k, v in files.items() if not k.startswith(OLD_BIO_DIR + "/")}
    assert len(keep) < len(files), "旧 BIO が MANIFEST_p026 に無い"
    on_disk = sorted(str(p.relative_to(SRC)) for p in SRC.rglob("*") if p.is_file()
                     and p.name not in ("MANIFEST_p026.json", "dataset-metadata.json") and "__pycache__" not in p.parts)   # 手元の import で出来た pyc は Dataset に無い
    assert set(on_disk) == set(files), (sorted(set(on_disk) ^ set(files))[:5])
    workers = int(os.environ.get("CASMI_MAX_WORKERS", "8"))
    with ThreadPoolExecutor(workers) as ex:
        got = dict(zip(keep, ex.map(lambda k: sha(SRC / k), keep)))
    bad = [k for k in keep if got[k] != keep[k]["sha256"]]
    assert not bad, f"旧の資産が MANIFEST_p026 と違う: {bad[:5]}"
    OUT.mkdir(parents=True)
    out_files = {}
    for k, v in keep.items():
        dst = OUT / k
        dst.parent.mkdir(parents=True, exist_ok=True)
        os.link(SRC / k, dst)
        out_files[k] = dict(v, origin="casmi26-p026-b420-assets (hard link)")
    for n in BIO_FILES:
        dst = OUT / NEW_BIO_DIR / n
        dst.parent.mkdir(parents=True, exist_ok=True)
        os.link(BIO / n, dst)
        out_files[f"{NEW_BIO_DIR}/{n}"] = dict(sha256=sha(dst), bytes=dst.stat().st_size,
                                               source="sergiomalv/casmi-chebi-lmsd-structures (CC BY 4.0、2026-10-16 取得)",
                                               origin="data/external/sergiomalv_chebi_lmsd (hard link)")
    os.link(SRC / "MANIFEST_p026.json", OUT / "MANIFEST_p026.json")
    json.dump(dict(dataset=SLUG, prop="PROP-071", base="kanekotakafumi/casmi26-p026-b420-assets", removed_dir=OLD_BIO_DIR,
                   added_dir=NEW_BIO_DIR, files=out_files), open(OUT / "MANIFEST_p071.json", "w"), indent=1, ensure_ascii=False)
    json.dump(dict(title="casmi26-p071-assets", id=SLUG, licenses=[dict(name="other")]), open(OUT / "dataset-metadata.json", "w"), indent=1)
    print(json.dumps(dict(n_files=len(out_files), kept=len(keep), bio={k: out_files[f"{NEW_BIO_DIR}/{k}"]["sha256"][:12] for k in BIO_FILES},
                          bytes=sum(v["bytes"] for v in out_files.values())), ensure_ascii=False))


if __name__ == "__main__":
    main()
