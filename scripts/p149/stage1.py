"""PROP-149 段 1 (提出の前、CPU、読むだけ): timsTOF の問いでの照合の印 (A の lib の最大 ≥ 0.7) の残り率。

残り率 = (timsTOF の C1 型の問いの印の率) / (EV1 の C1 全体の印の率 0.80)。線 0.75 (submission-p149-rule、値の前に登録)。
主の組: EV1 の C1 のうち source == np-examples (問いの行が全部 timsTOF、b-probe-counts §1)。比べに非 timsTOF の dev_np_c1 と、
C2a・C2b の印の率も source ごとに並べる (記述)。問いの装置は panel の test.parquet の instrument_type で数え、assert で確かめる。
不確かさ: 分子の bootstrap (2,000 回) の 95% 区間を並べる。
出力: experiments/evidence/p149-s1/stage1.json (集計だけ。分子ごとの表は書かない)
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p149/stage1.py
"""
import json, os
import numpy as np, pandas as pd

WT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PR = os.path.join(os.path.realpath(os.path.join(WT, 'data')), 'processed')
OUT = os.path.join(WT, 'experiments/evidence/p149-s1'); os.makedirs(OUT, exist_ok=True)
LIB_T, LINE = 0.7, 0.75

m = pd.read_parquet(os.path.join(PR, 'p134/panels/ev1/meta.parquet'), columns=['molecule_id', 'source', 'layer'])
t = pd.read_parquet(os.path.join(PR, 'p134/panels/ev1/test.parquet'), columns=['molecule_id', 'instrument_type'])
f = pd.read_parquet(os.path.join(PR, 'p136/feat_r/ev1.parquet'), columns=['molecule_id', 'lib'])
assert len(m) == 1571 and len(f) > 100000 and f.lib.notna().mean() > 0.5
for d in (m, t, f):
    d['molecule_id'] = d.molecule_id.astype(str)
m['lmax'] = m.molecule_id.map(f.groupby('molecule_id').lib.max()).fillna(0.0)
m['flag'] = m.lmax >= LIB_T
m['tims'] = m.molecule_id.map(t.assign(x=t.instrument_type.eq('timsTOF')).groupby('molecule_id').x.mean())
assert m.tims.notna().all()

c1 = m[m.layer == 'C1']
base = float(c1.flag.mean())
assert abs(base - 0.80) < 0.02, base            # PROP の 0.80 (p149-sim の lmax と同じ定義)
src_tims = c1.groupby('source').tims.mean().to_dict()
TS = [s for s, v in src_tims.items() if v == 1.0]
NT = [s for s, v in src_tims.items() if v == 0.0]
assert len(TS) == 1 and len(NT) == 1 and len(TS) + len(NT) == c1.source.nunique(), src_tims
tm, nt = c1[c1.source == TS[0]], c1[c1.source == NT[0]]
assert 200 < len(tm) < 300, len(tm)

rng = np.random.default_rng(20261114)
def boot(x, n=2000):
    x = np.asarray(x, float); b = rng.choice(x, (n, len(x))).mean(1)
    return [float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))]

ft, fn = float(tm.flag.mean()), float(nt.flag.mean())
keep = ft / base
bk = rng.choice(tm.flag.values.astype(float), (2000, len(tm))).mean(1) / base
qs = [0.1, 0.25, 0.5, 0.75, 0.9]
res = dict(
    def_='残り率 = timsTOF の C1 (EV1 の ' + TS[0] + ') の印の率 / EV1 の C1 全体の印の率。印 = A の lib の最大 ≥ 0.7',
    line=LINE, base_c1=base, n_c1=len(c1),
    tims=dict(source=TS[0], n=len(tm), flag=ft, ci95=boot(tm.flag), lmax_q=dict(zip(map(str, qs), np.quantile(tm.lmax, qs).round(3).tolist()))),
    non_tims=dict(source=NT[0], n=len(nt), flag=fn, ci95=boot(nt.flag), lmax_q=dict(zip(map(str, qs), np.quantile(nt.lmax, qs).round(3).tolist()))),
    keep=keep, keep_ci95=[float(np.quantile(bk, 0.025)), float(np.quantile(bk, 0.975))],
    keep_vs_nontims=ft / fn if fn > 0 else None,
    pass_=bool(keep >= LINE),
    by_layer_source={f'{l}|{s}': dict(n=int(len(g)), flag=float(g.flag.mean()), tims=float(g.tims.mean()))
                     for (l, s), g in m.groupby(['layer', 'source'])},
    flag_by_layer=m.groupby('layer').flag.mean().round(4).to_dict(),
)
json.dump(res, open(os.path.join(OUT, 'stage1.json'), 'w'), indent=1, ensure_ascii=False)
print(json.dumps({k: res[k] for k in ('base_c1', 'tims', 'non_tims', 'keep', 'keep_ci95', 'keep_vs_nontims', 'pass_')}, ensure_ascii=False))
print(json.dumps(res['by_layer_source'], ensure_ascii=False))
