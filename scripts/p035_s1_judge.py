"""PROP-035 段 1 の判定 (事前登録 p035-s1-prereg のまま)。3 本の LB の csv から:
  E2 採用 = max(C1, C2) − B-0 ≥ +0.010 / 受け手 = C2 − C1 ≥ +0.003 なら C2、未満なら C1
出力: experiments/evidence/p035-s1-lb/judge.json
"""
import csv, glob, json, os
D = "experiments/evidence/p035-s1-lb"
def lb(tag):
    fs = glob.glob(f"{D}/{tag}/lb_*.csv")
    assert len(fs) == 1, (tag, fs)
    row = next(csv.reader(open(fs[0])))
    return float(row[-2]), row[0]
(b0, rb), (c1, r1), (c2, r2) = lb("b0"), lb("c1"), lb("c2")
best = max(c1, c2)
adopt = best - b0 >= 0.010 - 1e-9
recv = "C2" if c2 - c1 >= 0.003 - 1e-9 else "C1"
out = dict(lb={"B0": b0, "C1": c1, "C2": c2}, refs={"B0": rb, "C1": r1, "C2": r2},
           d_best_vs_b0=round(best - b0, 4), d_c1_vs_b0=round(c1 - b0, 4), d_c2_vs_c1=round(c2 - c1, 4),
           d_b0_vs_old_0296=round(b0 - 0.296, 4), adopt_e2=adopt, receiver=recv if adopt else None,
           rule="max(C1,C2) − B0 ≥ +0.010 で E2 採用 / C2 − C1 ≥ +0.003 なら C2、未満なら C1 (p035-s1-prereg)")
json.dump(out, open(f"{D}/judge.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False))
