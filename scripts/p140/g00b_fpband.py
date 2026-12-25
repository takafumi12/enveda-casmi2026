"""PROP-140 起案の段 G0-0b (学習なし、CPU 数分): 設計レビュー 1 巡目 M4・M2・m9 の数え。

(1) 伸びしろの上限を **Q の経路の尺度** (FP 単独の RR = 正解の行の rank_fz から 1/rank、25 位より下は 0) の帯の傾きで置き直す (M4 (iii))。
    δ@up1 の EV1 の表 (p134/feat/ev1.parquet、z = Q_up1 2 seed の平均) の正解の行の rank_fz を使う。
    帯 = PROP-138 の tc_up、帯を上げる先 = max(tc_up, tc_ps) (p140-g00 の tc_ps)。EV1 の C2a・C2b と test の C2 の代理 (COCONUT 2,000) で
(2) 代理の C2a 1 分子あたりの伸びしろ (全体の MRR の帯、+0.156) を evidence に書く (M4 (iv))
(3) in_msg の数え: EV1 の層ごと (m9) と MB32 の正解 (M2: MB32 の正解は全部 PS に居るので、GLACIER が実測を覚えているかの数)
出力: experiments/evidence/p140-g00/g00b.json
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p140/g00b_fpband.py
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'src'))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from casmi import roles as RO  # noqa: E402

PR = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed')
EV = os.path.join(ROOT, 'experiments/evidence/p140-g00')
BANDS = [0.0, 0.40, 0.55, 0.70, 0.85, 1.01]
LAB = ['<0.40', '0.40-0.55', '0.55-0.70', '0.70-0.85', '>=0.85']
MRR_ALL_C2A = {'<0.40': 0.359, '0.40-0.55': 0.483, '0.55-0.70': 0.557, '0.70-0.85': 0.65, '>=0.85': 0.76}   # p140-g00 (X_on)


def band(x):
    return pd.cut(x, BANDS, labels=LAB, right=False).astype(str)


def main():
    E = pd.read_parquet(os.path.join(PR, 'p140/g00/tc_ps_ev1.parquet'))
    E['molecule_id'] = E.molecule_id.astype(str)
    T = pd.read_parquet(os.path.join(PR, 'p134/feat/ev1.parquet'), columns=['molecule_id', 'y', 'rank_fz'])
    T['molecule_id'] = T.molecule_id.astype(str)
    t = T[T.y == 1].groupby('molecule_id').rank_fz.min()
    E['rr_fz'] = E.molecule_id.map(lambda m: (1.0 / t[m]) if (m in t.index and t[m] <= 25) else 0.0)
    E['b_up'] = band(E.tc_up); E['b_new'] = band(np.maximum(E.tc_up, E.tc_ps))
    out = dict(prop='PROP-140', stage='G0-0b (設計レビュー 1 巡目 M4・M2・m9)', rr_fz='p134/feat/ev1.parquet の正解の行の rank_fz (≤ 25 で 1/rank、外は 0、正解の行が無い分子は 0)', ev1={})
    for lay, g in E.groupby('layer'):
        mb = g.groupby('b_up').rr_fz.mean()
        lift = (g.b_new.map(mb) - g.b_up.map(mb)).clip(lower=0)
        far = g.tc_up < 0.70
        out['ev1'][lay] = dict(n=int(len(g)), n_truth_row=int(g.molecule_id.isin(t.index).sum()),
                               rr_fz_by_band={k: round(float(mb.get(k, np.nan)), 3) for k in LAB},
                               n_by_band={k: int((g.b_up == k).sum()) for k in LAB},
                               cap_fp_cell=round(float(lift.mean()), 4),
                               cap_fp_far_per_mol=round(float(lift[far].mean()), 4),
                               far_leave_mean_lift=round(float(lift[far & (g.b_new != g.b_up)].mean()), 4))
    mbA = E[E.layer == 'C2a'].groupby('b_up').rr_fz.mean()
    C = pd.read_parquet(os.path.join(PR, 'p140/g00/tc_ps_coco.parquet'))
    bu, bn = band(C.tc_up), band(np.maximum(C.tc_up, C.tc_ps))
    out['coco'] = dict(n=int(len(C)),
                       fp_level_now=round(float(bu.map(mbA).mean()), 4), fp_level_after=round(float(bn.map(mbA).mean()), 4),
                       cap_fp_per_mol=round(float((bn.map(mbA) - bu.map(mbA)).mean()), 4),
                       cap_all_per_mol=round(float((bn.map(MRR_ALL_C2A) - bu.map(MRR_ALL_C2A)).mean()), 4),
                       note='代理は外挿の側だけ (自分の擬似の経路は入れない)。C2a の帯の値を当てた')
    # in_msg (m9・M2)
    S = pd.read_parquet(RO.RV / 'structs.parquet', columns=['key', 'in_msg'])
    F = pd.read_parquet(os.path.join(PR, 'p138/farband_ev1.parquet'), columns=['key', 'layer', 'tc_up'])
    F = F.merge(S, on='key', how='left', validate='many_to_one')
    out['ev1_in_msg'] = {l: dict(n=int(len(g)), in_msg=int(g.in_msg.astype(bool).sum()), frac=round(float(g.in_msg.astype(bool).mean()), 4))
                         for l, g in F.groupby('layer')}
    tr = pd.read_parquet(os.path.join(PR, 'p111/judge/comp/mb32/truth.parquet'))
    mk = tr['key'].astype(str).str[:14].tolist()   # truth の key は casmi.metric の key (p111 の器)
    msg = pd.read_parquet(os.path.join(PR, 'p003/msg_keys.parquet')) if os.path.exists(os.path.join(PR, 'p003/msg_keys.parquet')) else None
    out['mb32'] = dict(n=int(len(tr)), msg_list='p003/msg_keys.parquet' if msg is not None else '未発見 (段 0 で数える、要確認)')
    if msg is not None:
        col = [c for c in msg.columns if 'key' in c][0]
        ks = set(msg[col].astype(str).str[:14])
        out['mb32']['in_msg'] = int(sum(k in ks for k in mk if k))
    json.dump(out, open(os.path.join(EV, 'g00b.json'), 'w'), ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
