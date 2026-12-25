"""PROP-124 §7 の診断 (既存の保存物だけ、CPU 1 分): R1 の段ごとの符号の逆転 (v4 正 → c19 以降 負) を
「e2 の記憶」と「下流 (c19 の RRF・GL/ICE の融合) が古い e2 に合わせてある分」に分けられるかの先の検査。

量 (lane × 腕、腕 base = v5_J− と突き合わせ):
  e2_mrr      : engine 2 の list (eng_lists.json) そのものの正解の RR@25 の平均 = e2 の記憶の直接の量
                (記憶があれば J-c1np で base > xf、J-c1x (J-np の key を抜いても正解は残る) で差 ~0)
  stage       : 段 (v4 = c15 の差し込みまで、c19 = RRF + GL/ICE、post) ごとの ΔRR の平均
  by_e2dir    : 分子を「e2 の list の正解の RR が 下がった / 同じ / 上がった」で 3 群に分け、各群の段ごとの ΔRR の和 / n
                (c19 の段の損が「e2 の正解の RR が下がった」群に集まれば記憶、「同じ」群に出れば下流の合わせ・欠けの側)
出力: experiments/evidence/p124-c/stage_split.json (集計だけ、分子ごとの表は出さない)。p123・p124 の保存物は読むだけ。
"""
import json, os, pickle, sys, zlib
from collections import Counter

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, 'src'))
import p124_v5jp_spec as JP  # noqa: E402
import p114_spec as SP  # noqa: E402
from casmi.metric import rdkit_version_ok  # noqa: E402

OUT = os.path.join(ROOT, 'experiments/evidence/p124-c/stage_split.json')
REP = os.path.join(JP.P124, 'p114', 'replay')
LANES = {'j_c1np': ['xf'], 'j_c1x': ['f0', 'f1', 'f2', 'f3', 'f4'],
         'mm2a_0': ['f0', 'f1', 'f2', 'f3', 'f4'], 'mm2a_1': ['f0', 'f1', 'f2', 'f3', 'f4'], 'mm2a_2': ['f0', 'f1', 'f2', 'f3', 'f4']}


def rr(r):
    r = np.asarray(r, float)
    return np.where((r > 0) & (r <= 25), 1 / np.clip(r, 1, None), 0.0)


def rank_of(kk, lst, n=25):
    """p113_replay.rank_of の写し (keys の表 = casmi.metric の key の memo。正解と組成が同じか list で組成が重なる文字列だけ key)"""
    C, K, tk, tc = kk['C'], kk['K'], kk['tk'], kk['tc']
    cnt = Counter(C.get(s, ('?', s)) for s in lst)
    seen, out = set(), []
    for s in lst:
        assert s in C, f'list の文字列 {s[:40]} が keys の universe に無い'
        k = K[s] if (C[s] == tc or cnt[C[s]] > 1) else '~' + s
        if k is None or k in seen:
            continue
        seen.add(k); out.append(k)
        if len(out) == n:
            break
    return out.index(tk) + 1 if tk in out else 0


def e2_rr(ln, arm, KK, mids):
    E = json.load(open(os.path.join(JP.ARMSDIR, arm, ln, 'eng_lists.json')))
    r = np.array([rank_of(KK[m], [x for x in E[m]['smiles'] if x]) if m in E else 0 for m in mids])
    return rr(r), sum(m in E for m in mids)


def rows(ln, arm, mids):
    d = pd.read_parquet(os.path.join(REP, f'v5jp_{ln}_{arm}', 't0', 'rows.parquet'))
    d = d[d.arm == 'promote_rel_x1.0'].drop_duplicates('molecule_id').set_index('molecule_id')
    assert set(mids) <= set(d.index), (ln, arm)
    return d.loc[mids]


def main():
    assert rdkit_version_ok()
    out = {}
    for ln, arms in LANES.items():
        t = pd.read_parquet(os.path.join(SP.spec('v5jm_' + ln)['comp'], 'truth.parquet'))
        T = dict(zip(t.molecule_id.astype(str), t.key))
        b = rows(ln, 'base', sorted(T))
        mids = list(b.index)
        n = len(mids)
        KK = pickle.load(open(os.path.join(SP.OUT, 'keys', f'v5jp_{ln}_base.pkl'), 'rb'))
        assert all(KK[m]['tk'] == T[m] for m in mids), (ln, 'keys の表の正解 key が truth と違う')
        e2b, nb = e2_rr(ln, 'base', KK, mids)
        assert nb > 0 and e2b.sum() > 0, (ln, 'e2 の list が空か正解 0')
        L = dict(n=n, n_e2=nb, base=dict(e2_mrr=float(e2b.mean())), arms={})
        for a in arms:
            x = rows(ln, a, mids)
            e2a, _ = e2_rr(ln, a, KK, mids)
            st = {s: rr(x[f'r_{s}']) - rr(b[f'r_{s}']) for s in ('v4', 'c19', 'post')}
            seg = dict(v4=st['v4'], c19_step=st['c19'] - st['v4'], post_step=st['post'] - st['c19'])
            de = e2a - e2b
            grp = dict(down=de < 0, same=de == 0, up=de > 0)
            newmiss = ((x.miss_c19 | x.miss_gl2) & ~(b.miss_c19 | b.miss_gl2)).values
            A = dict(e2_mrr=float(e2a.mean()), d_e2_mrr=float(de.mean()), n_e2_down=int(grp['down'].sum()), n_e2_up=int(grp['up'].sum()),
                     stage={k: float(v.mean()) for k, v in seg.items()} | dict(total=float(st['post'].mean())),
                     by_e2dir={g: dict(n=int(msk.sum()), **{k: float(v[msk].sum() / n) for k, v in seg.items()},
                                       total=float(st['post'][msk].sum() / n),
                                       n_newmiss=int((msk & newmiss).sum())) for g, msk in grp.items()})
            if ln == 'j_c1np':
                fold = np.array([zlib.crc32(T[m].encode()) % 5 for m in mids])
                A['by_fold'] = {int(f): dict(n=int((fold == f).sum()), d_e2_mrr=float(de[fold == f].mean()),
                                             d_post=float(st['post'][fold == f].mean())) for f in range(5)}
                # c19 の段で落ちた分子の内訳 (e2 の向き × newmiss)
                c19m = seg['c19_step'] < 0
                A['c19_loss_mols'] = dict(n=int(c19m.sum()), e2_down=int((c19m & grp['down']).sum()),
                                          e2_same=int((c19m & grp['same']).sum()), e2_up=int((c19m & grp['up']).sum()),
                                          newmiss=int((c19m & newmiss).sum()))
                v4m = seg['v4'] > 0
                A['v4_gain_mols'] = dict(n=int(v4m.sum()), then_c19_loss=int((v4m & c19m).sum()),
                                         e2_down=int((v4m & grp['down']).sum()), e2_same=int((v4m & grp['same']).sum()))
            L['arms'][a] = A
            print(ln, a, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in A.items()
                                     if k in ('e2_mrr', 'd_e2_mrr', 'n_e2_down', 'n_e2_up')}),
                  {k: round(v, 4) for k, v in A['stage'].items()}, flush=True)
        out[ln] = L
    json.dump(out, open(OUT, 'w'), ensure_ascii=False, indent=1)
    print('wrote', OUT)


if __name__ == '__main__':
    main()
