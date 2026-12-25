"""PROP-086 起案時の算術の追補 (設計レビュー 1 巡目 R1・R4・R5・R8・m4 の反映、ledger p086-prep-review、記述)。.venv で回す。

p086_prep.py の出力 (per_molecule.parquet) を p076-funnel の per_molecule と結合して:
  (m4) 引用の数字 (今の RR の和・最終順位の分布・rel・c15[0] の生の位置) を evidence に収める
  (R1) 基準 (昇格した合意の正解の 1 位、gentle) の最終 RR を rel の帯ごとに出し、目標 39 分子の rel と並べる → 得の算術を帯で補正
  (R4) 合意の順位を「list の順位」(e2k25 の engine 2 の list = key の重複を除いた 40 本) で数え直し、生の blend の順位とのずれを数える
  (R5) 目標 39 分子の正解と、枠の 1 位全体が PCL (PROP-084) にあるか
  (R8) 通過確率の MC (事前は docstring の下の PRIOR で固定)
出力: experiments/evidence/p086-prep/prep2.json
usage: cd <worktree> && scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p086_prep2.py
"""
import json, os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
EV = os.path.join(ROOT, 'experiments/evidence/p086-prep')
P85 = os.path.join(ROOT, 'data/processed/p085')
PCW = {'mb116': 'data/processed/p042/local/mb116', 'e180_400': 'data/processed/p042/local/e180_400_ref',
       'e180_rest1172': 'data/processed/p042/local/e180_rest1172_ref'}
# 通過確率の MC の事前 (結果を見る前に固定する値ではなく、起案時の見込み。gate の線は §3)
PRIOR = dict(p_top1=(0.25, 0.60),       # 目標 39 分子が昇格で最終 1 位になる確率 (rel 補正の基準 0.55-0.70 から逆算)
             h_w=(-0.35, 0.0),          # pool の中の正解の分子で、合意した誤答を昇格したときの分子あたりの ΔRR
             q_w=0.23, pi_w=0.33,       # 合意の率 (誤答の 1 位・未昇格・正解が pool の中) と、その分子の割合 (MB116 非ペプチド 10/30)
             loss_e180_wrong=(0.0, 1.46))  # E180 MH の合意する誤答 10 分子の損 (RR の和、上限 = 今の RR の和)
W_MH, FS, NSIM = 0.788, (0.25, 0.40, 0.52), 20000
rr = lambda s: s.map(lambda r: 0.0 if pd.isna(r) else 1.0 / r)


def main():
    R = pd.read_parquet(os.path.join(EV, 'per_molecule.parquet'))
    P = pd.read_parquet(os.path.join(ROOT, 'experiments/evidence/p076-funnel/per_molecule.parquet'))
    P['molecule_id'] = P.molecule_id.astype(str)
    R = R.merge(P[['molecule_id', 'rel', 'r_c19', 'r_xf', 'r_r2', 'xf_moved', 'r2_changed']], on='molecule_id', how='left')
    assert R.rel.notna().all()
    # R4: list の順位 (e2k25 の engine 2 の list の中の位置) と c15[0] の生の位置
    lr, raw_pos = [], []
    for panel in ('e180_400', 'e180_rest1172', 'mb116'):
        E = json.load(open(os.path.join(P85, 'e2', 'e2k25', panel, 'eng_lists.json')))
        pc = json.load(open(os.path.join(ROOT, PCW[panel], 'kroot/kaggle/working/pc_lists.json')))
        V = pd.read_parquet(os.path.join(P85, 'oracle', panel, 'p085_variants.parquet'))
        V = V[(V.arm == 'none') & (V.variant == 'pc_c15')]
        for m, s in zip(V.molecule_id.astype(str), V.smiles):
            l = [x for x in str(s).split(';') if x]
            if not l or m not in pc:
                continue
            raw_pos.append(pc[m]['pc'].index(l[0]) + 1)
            e = E.get(m, {}).get('smiles') or []
            lr.append((m, e.index(l[0]) + 1 if l[0] in e else None))
    L = pd.DataFrame(lr, columns=['molecule_id', 'lr_top_c15'])
    R = R.merge(L, on='molecule_id', how='left')
    R['agree_list'] = R.lr_top_c15.le(2)
    out = {}
    rp = pd.Series(raw_pos)
    out['m4_raw_pos_of_c15_top'] = {k: round(float((rp <= k).mean()), 4) for k in (1, 3, 5, 10)} | dict(n=int(len(rp)))
    e = R.panel.str.startswith('e180') & (R.gate != 'untouched')
    MH = e & R.has_mh
    tgt = MH & ~R.promoted & R.top_c15_truth & R.agree_c15
    base = MH & R.promoted & R.top_c15_truth & R.agree_c15 & (R.gate == 'gentle')
    out['m4_target39'] = dict(n=int(tgt.sum()), rr_sum_now=round(float(rr(R[tgt].r_post).sum()), 2),
                              r_post_dist={str(k): int(v) for k, v in R[tgt].r_post.fillna(99).value_counts().sort_index().items()},
                              final_top1_now=int((R[tgt].r_post == 1).sum()), rel_q=[round(float(x), 1) for x in R[tgt].rel.quantile([.1, .5, .9])],
                              xf_moved=int(R[tgt].xf_moved.sum()), r2_changed=int(R[tgt].r2_changed.sum()))
    bands = [(-1e9, 150), (150, 250), (250, 400), (400, 600), (600, 1e9)]
    out['r1_baseline_by_rel'] = []
    for lo, hi in bands:
        b = R[base & (R.rel > lo) & (R.rel <= hi)]
        if len(b):
            out['r1_baseline_by_rel'].append(dict(rel=f'({lo:g},{hi:g}]', n=int(len(b)), mean_rr=round(float(rr(b.r_post).mean()), 3),
                                                  c19_top1=round(float((b.r_c19 == 1).mean()), 3)))
    out['r1_baseline_rel_q'] = [round(float(x), 1) for x in R[base].rel.quantile([.1, .5, .9])]
    n_mh = 408
    for nm, c in (('naive_0.855', 0.855), ('band_150_250_0.70', 0.70), ('extrap_0.55', 0.55)):
        g = 39 * c - out['m4_target39']['rr_sum_now']
        out.setdefault('r1_gain_rr', {})[nm] = dict(gain_rr=round(g, 1), d_e180_mh=round(g / n_mh, 4))
    # R4
    sub = R[R.br_top_c15.notna()]
    out['r4_agree_raw_vs_list'] = dict(n=int(len(sub)), raw_le2=int(sub.agree_c15.sum()), list_le2=int(sub.agree_list.sum()),
                                       raw_only=int((sub.agree_c15 & ~sub.agree_list).sum()), list_only=int((~sub.agree_c15 & sub.agree_list).sum()),
                                       target39_list_agree=int(R[tgt].agree_list.sum()))
    for nm, mk in (('E180_MH', MH), ('MB116_nonpep', (R.panel == 'mb116') & (R.pep == False) & (R.gate != 'untouched')),
                   ('MB116_pep', (R.panel == 'mb116') & (R.pep == True) & (R.gate != 'untouched'))):
        S = R[mk & ~R.promoted]
        out.setdefault('r4_not_promoted_list_agree', {})[nm] = dict(
            truth_top=int((S.top_c15_truth & S.agree_list).sum()), wrong_top=int((~S.top_c15_truth & S.agree_list).sum()),
            n=int(len(S)))
    # R5: PCL
    pcl = set(pd.read_parquet(os.path.join(ROOT, 'data/processed/p084/keys_pcl.parquet')).mk.dropna())
    T = pd.read_parquet(os.path.join(ROOT, 'data/processed/p033/panels/e180_all1572/truth.parquet'))
    tk = dict(zip(T.molecule_id.astype(str), T.key))
    t39 = R[tgt].molecule_id
    out['r5_pcl'] = dict(target39_truth_in_pcl=int(sum(tk[m] in pcl for m in t39)), n=int(len(t39)),
                         e180_mh_truth_top_in_pcl=int(sum(tk[m] in pcl for m in R[MH & R.top_c15_truth].molecule_id)),
                         e180_mh_truth_top_n=int((MH & R.top_c15_truth).sum()))
    # R8: MC (近似: 分子ごとの差の正規近似、98.75% CI = k_eff 4)
    rng = np.random.default_rng(0)
    rr39 = rr(R[tgt].r_post).values
    passes, ds = 0, []
    z = 2.498
    for _ in range(NSIM):
        p = rng.uniform(*PRIOR['p_top1']); hw = rng.uniform(*PRIOR['h_w']); lw = rng.uniform(*PRIOR['loss_e180_wrong'])
        up = rng.random(len(rr39)) < p
        delta = np.zeros(n_mh); delta[:len(rr39)] = np.where(up, 1 - rr39, 0.0)
        delta[len(rr39)] -= lw
        dm = delta.mean(); se = delta.std(ddof=1) / np.sqrt(n_mh)
        mb = PRIOR['pi_w'] * PRIOR['q_w'] * hw
        D = [f * (W_MH * dm + (1 - W_MH) * 0.0008) + (1 - f) * mb for f in FS]
        ok = all(d >= 0 for d in D) and dm - z * se > 0
        passes += ok; ds.append(D[1])
    ds = np.array(ds)
    out['r8_mc'] = dict(prior=PRIOR, n_sim=NSIM, pass_prob=round(passes / NSIM, 3), d040_q=[round(float(x), 4) for x in np.quantile(ds, [.1, .5, .9])])
    json.dump(out, open(os.path.join(EV, 'prep2.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    print(json.dumps(out, indent=1, ensure_ascii=False, default=float))


if __name__ == '__main__':
    main()
