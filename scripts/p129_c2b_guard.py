"""PROP-129 考察レビュー R2 (記述、.venv・CPU 数分): C2b で守りが C の正しい 1 位を e1 の 1 位で上書きする回数を、LB に出した実物の list で数える。
行・判定・θ・帯は変えない (p129-rule・submission-p129-rule 凍結、LB の後)。

  list : smoke の NB の同じ run の 4 list (p129/lists.json の on = 束+守り・off = 束、p128/lists.json の on = δ+守り・off = δ)、
         e180_400・rest_0〜2 の layer = C2b の分子 (scripts/p129_band.nb_lane と同じ作り、submission = 束+守りを assert)
  発火 : on の 1 位 ≠ off の 1 位 (metric key)。c127.guard は発火した分子の e1 の 1 位を 1 位へ移すだけなので、1 位が替わる ⇔ 発火
  数   : 腕 (束・δ) ごとに n_fire、上書きの損 = (off の 1 位が正解) ∧ 発火 (= on の 1 位 = e1 の 1 位は不正解)、上書きの得 = (off の 1 位が不正解) ∧ (on の 1 位が正解)
         全分子 1,527 と C の届く分子 (reach) の両方。読む半分 (h = 1)・選ぶ半分 (h = 0) も
出力: experiments/evidence/p129-s1b/c2b_guard.json (集計だけ、分子 id は書かない)
usage: CASMI_MAX_WORKERS=4 scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p129_c2b_guard.py
"""
import json, os, sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(ROOT, 'src')]
import pandas as pd  # noqa: E402
import p129_band as BD  # noqa: E402
import p128_fit as Q  # noqa: E402

PR = BD.PR
OUT = os.path.join(ROOT, 'experiments/evidence/p129-s1b/c2b_guard.json')


def top1_keys(lane):
    Wd = os.path.join(BD.SM, lane, 'kroot/kaggle/working')
    L9 = json.load(open(os.path.join(Wd, 'p129/lists.json')))
    L8 = json.load(open(os.path.join(Wd, 'p128/lists.json')))
    BD.mk_fill([x[0] for v in (L9['on'], L9['off'], L8['on'], L8['off']) for x in v.values() if x])
    out = {}
    for nm, Lx in (('LRg', L9['on']), ('LR', L9['off']), ('Dg', L8['on']), ('D', L8['off'])):
        k = {str(m): (BD.MK.get(x[0]) if x else None) for m, x in Lx.items()}
        assert all(v is not None for v in k.values()), (lane, nm, '1 位の metric key が無い')
        out[nm] = k
    return out


def count(X, on, off):
    fire = X[f't1_{on}'] != X[f't1_{off}']
    c_ok = X[off] == 1.0
    g_ok = X[on] == 1.0
    assert not (fire.eq(False) & (c_ok != g_ok)).any(), '発火していないのに 1 位の正誤が変わった'
    return dict(n=int(len(X)), n_fire=int(fire.sum()), fire_frac=float(fire.mean()),
                overwrite_loss=int((fire & c_ok).sum()), overwrite_gain=int((fire & ~c_ok & g_ok).sum()),
                fire_neutral=int((fire & ~c_ok & ~g_ok).sum()), c_top1_true=int(c_ok.sum()))


def main():
    S1 = pd.read_parquet(os.path.join(PR, 'p129/s1_per_mol.parquet')); S1['molecule_id'] = S1.molecule_id.astype(str)
    parts = []
    for l in BD.C2B_LANES:
        F = pd.read_parquet(os.path.join(BD.FEAT9, f'{l}.parquet'), columns=['molecule_id', 'key', 'mkey', 'y']); F['molecule_id'] = F.molecule_id.astype(str)
        pm, dsub, _ = BD.nb_lane(l, S1, {l: Q.half_of(F)})
        assert dsub < 1e-12, (l, 'submission ≠ 束+守り')
        tk = top1_keys(l)
        for nm in ('LRg', 'LR', 'Dg', 'D'):
            pm[f't1_{nm}'] = pm.molecule_id.map(tk[nm])
        assert pm[[f't1_{n}' for n in ('LRg', 'LR', 'Dg', 'D')]].notna().all().all(), (l, '1 位の欠け')
        parts.append(pm)
    c2b = pd.concat(parts); c2b = c2b[c2b.layer == 'C2b']
    assert len(c2b) == 1527 and not c2b.duplicated(['molecule_id']).any(), len(c2b)
    sets = {'all': c2b, 'reach': c2b[c2b.reach.astype(bool)], 'read_h1': c2b[c2b.h == 1], 'select_h0': c2b[c2b.h == 0]}
    res = dict(prop='PROP-129', id='p129-s1b (R2 の追記)', note='考察レビュー R2 の記述。C2b の守りの上書きを LB の実物の list で数える。行・判定・帯は変えない',
               arms=dict(LR='束+守り (θ 1.8128) − 束', D='δ+守り (θ 1.954) − δ'), by_set={})
    for sn, X in sets.items():
        a, b = count(X, 'LRg', 'LR'), count(X, 'Dg', 'D')
        res['by_set'][sn] = dict(LR=a, D=b, diff_loss=a['overwrite_loss'] - b['overwrite_loss'], diff_gain=a['overwrite_gain'] - b['overwrite_gain'])
    # 突き合わせ: 1 位の出入り (束+守り vs δ+守り) は band.json の top1_flips と同じ数
    a1, r1 = (c2b.LRg == 1.0), (c2b.Dg == 1.0)
    res['flips_LRg_vs_Dg'] = dict(gained_top1=int((a1 & ~r1).sum()), lost_top1=int((~a1 & r1).sum()))
    fl = json.load(open(os.path.join(ROOT, 'experiments/evidence/submission-p129-rule/band.json')))['desc']['top1_flips']['C2b']
    assert fl['gained_top1'] == res['flips_LRg_vs_Dg']['gained_top1'] and fl['lost_top1'] == res['flips_LRg_vs_Dg']['lost_top1'], (fl, res['flips_LRg_vs_Dg'])
    # 1 位の出入りの内訳: 守りなしの C の 1 位で既に違う分 vs 守りの上書きで違う分
    c1, d1 = (c2b.LR == 1.0), (c2b.D == 1.0)
    res['flips_LR_vs_D_noguard'] = dict(gained_top1=int((c1 & ~d1).sum()), lost_top1=int((~c1 & d1).sum()))
    json.dump(res, open(OUT, 'w'), indent=1, ensure_ascii=False, default=float)
    print('[p129 c2b_guard]', json.dumps({k: dict(LR=(v['LR']['n_fire'], v['LR']['overwrite_loss'], v['LR']['overwrite_gain']),
                                                  D=(v['D']['n_fire'], v['D']['overwrite_loss'], v['D']['overwrite_gain'])) for k, v in res['by_set'].items()}),
          json.dumps(res['flips_LRg_vs_Dg']), json.dumps(res['flips_LR_vs_D_noguard']), flush=True)


if __name__ == '__main__':
    main()
