"""PROP-085 §0・§3 の gate の通過確率 (設計レビュー R8、仮定の事前から MC で計算)。
事前 [仮定]: q ~ U(0.05, 0.40) (engine 2 が注入した正解を 2 位以内に置く割合)、得 = q × 73 RR / 408 (E180 MH)・q × 37 / 1164 (noMH)、
E180 MH の x1 の損 ~ U(0, 0.021) (最終 2 位 52 分子の上限、設計レビュー B1 (iii))、MB116 非ペプチドの損 ~ U(-0.06, 0)。
手元の標本の揺れ: SE (E180 MH) 0.0098 (SD 0.175 / √357 を 408 に)、noMH 0.003、MB116 非ペプチド 0.04 (SD ~0.25 / √32)。
規則: 段 1 (q ≥ 0.05 は事前で自動、予測 D(0.40) ≥ 0) → 段 2 (D(f) 3 点 ≥ 0 ∧ E180 MH の CI 下端 > 0)。拒否は入れない (上側の見積)。
出力: experiments/evidence/p085-prep/gate_mc.json"""
import json, os
import numpy as np
rng = np.random.default_rng(85)
N = 200_000
q = rng.uniform(0.05, 0.40, N)
mh = q * 73 / 408 - rng.uniform(0, 0.021, N)
nomh = q * 37 / 1164
mb = rng.uniform(-0.06, 0, N)
def D(f, a, b, c): return f * (0.788 * a + 0.212 * b) + (1 - f) * c
pred_ok = D(0.40, mh, nomh, mb) >= 0
mh_o = mh + rng.normal(0, 0.0098, N); nomh_o = nomh + rng.normal(0, 0.003, N); mb_o = mb + rng.normal(0, 0.04, N)
read_ok = np.all([D(f, mh_o, nomh_o, mb_o) >= 0 for f in (0.25, 0.40, 0.52)], axis=0) & (mh_o - 1.96 * 0.0098 > 0)
d040 = D(0.40, mh, nomh, mb)
ps = pred_ok & read_ok
out = {"D040_prior_mean": float(d040.mean()), "D040_given_pass_mean": float(d040[ps].mean()), "D040_given_pass_q10_q90": [float(np.quantile(d040[ps], .1)), float(np.quantile(d040[ps], .9))], "stage1_pass": float(pred_ok.mean()), "stage2_pass_given_stage1": float(read_ok[pred_ok].mean()),
       "overall_pass": float((pred_ok & read_ok).mean()),
       "true_D040_positive": float((D(0.40, mh, nomh, mb) > 0).mean()),
       "false_pass_given_true_D040_neg": float((pred_ok & read_ok)[D(0.40, mh, nomh, mb) <= 0].mean())}
here = os.path.dirname(os.path.abspath(__file__))
json.dump(out, open(os.path.join(here, "..", "experiments/evidence/p085-prep/gate_mc.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
