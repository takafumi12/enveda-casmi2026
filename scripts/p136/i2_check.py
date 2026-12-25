"""PROP-136 I2 の読み (submission-p136{p,a}-rule の線): smoke の全区画で [p136] I2 の行の役 (MANIFEST の役の全部) の sha256 が
凍結値 (experiments/evidence/p136-s0/e1_datasets.json の MANIFEST) と一致し、LOADED (cell 38) の sha も一致、fault 区画で I2 の assert が発火。
  python scripts/p136/i2_check.py p|rs --out experiments/evidence/p136-smoke-{p,a}/i2_check.json
"""
import argparse
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PR = Path(os.path.realpath(REPO / "data")) / "processed"
ARM = {"p": ("casmi26-p136-p", "p136-smoke-p", 10), "rs": ("casmi26-p136-rs", "p136-smoke-a", 8)}
FAULT_MSG = "[p136] I2: fragnet_stageB の sha256 が凍結値と違う"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("arm", choices=ARM); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ds, ev, n_role = ARM[a.arm]
    man = json.load(open(PR / f"kaggle_assets/{ds}/{ds}/MANIFEST.json"))
    froz = json.load(open(REPO / "experiments/evidence/p136-s0/e1_datasets.json"))
    role = man["role"]
    assert len(role) == n_role, (len(role), n_role)
    F = froz[a.arm]
    assert F["role"] == role, "MANIFEST の役が凍結値と違う"
    want = {r_: F["sha256"][p_] for r_, p_ in role.items()}
    import hashlib
    root = PR / f"kaggle_assets/{ds}/{ds}"
    man_sha = hashlib.sha256(open(root / "MANIFEST.json", "rb").read()).hexdigest()
    man_frozen = man_sha == F["manifest_sha"]
    # upload する木の file そのものも凍結値と照合 (smoke の後に替わっていない)
    disk = {p_: hashlib.sha256(open(root / p_, "rb").read()).hexdigest() for p_ in F["sha256"]}
    disk_diff = sorted(p_ for p_ in disk if disk[p_] != F["sha256"][p_])
    r = json.load(open(REPO / f"experiments/evidence/{ev}/i2_e1.json"))
    lanes, bad = {}, []
    for lane, v in r.items():
        if lane == "fault":
            ok = FAULT_MSG in (v.get("error") or "")
            lanes[lane] = dict(fired=ok)
            if not ok:
                bad.append((lane, "fault が発火しない"))
            continue
        got = {x[0]: x[2] for x in v.get("i2") or []}
        loaded = {x[0]: x[1] for x in v.get("i2_loaded") or []}
        miss = sorted(set(want) - set(got))
        diff = sorted(k for k in got if got[k] != want.get(k))
        ldiff = sorted(k for k in loaded if loaded[k] != want.get(k))
        lanes[lane] = dict(n_i2=len(got), n_loaded=len(loaded), missing=miss, sha_diff=diff, loaded_diff=ldiff)
        if miss or diff or ldiff or not loaded:
            bad.append((lane, miss, diff, ldiff, len(loaded)))
    out = dict(arm=a.arm, dataset=ds, manifest_sha256=man_sha, manifest_in_frozen=man_frozen, n_files_checked=len(disk), disk_diff=disk_diff, n_role=len(role),
               lanes=lanes, bad=bad, pass_=(not bad) and man_frozen and not disk_diff and lanes.get("fault", {}).get("fired") is True)
    print(json.dumps(out, ensure_ascii=False, indent=1))
    json.dump(out, open(a.out, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
