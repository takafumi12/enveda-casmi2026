"""③ の引く分布を極性 × 質量で数える (.venv、CPU 4、PROP-133 設計レビュー 4 巡目 B1 の条件、止める線にしない)。
誤差 (mDa) = (構造の単同位体質量 − 前駆体から出した中性質量) × 1000 (符号は器の ppm と同じ向き)。単位 = (構造, library, 極性) の行の中央値。
  (1) enveda-180 (fold 0-4・H 外・MSG 外の全材料、と別の library を持つ 2,244 構造) と np-examples の誤差を mDa・ppm で、極性 × 質量の bin ごとに
  (2) 極性ごとの mDa の質量への傾き (最小二乗)
  (3) 生成器の検査 (np-examples は検査にだけ使う): np-examples の単位の極性と質量に、enveda-180 から引いた ε を当てて ppm にし、
      np-examples の実測の ppm との KS を出す。生成器 = (g0) enveda-180 の ppm の周辺 (今の既定) (g1) 極性つきの mDa (g2) 極性 × 質量の bin つきの mDa
  (4) 天然物型の材料の単位の極性と質量の分布 (書き換えの対象の条件の形)
集計値だけを書く。usage: scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p133/j_ppm_pol.py <repo root> <out dir>
"""
import os, sys, json, zlib
import numpy as np, pandas as pd
ROOT = sys.argv[1]; OUT = sys.argv[2]
sys.path.insert(0, os.path.join(ROOT, 'src'))
from casmi.pool import neutral_mass  # v5 の chem と同じ式 (PROTON = H − ELECTRON、4 巡目の照合)
PR = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed'); SPLIT = os.path.join(PR, 'splits/split_v2')
g = pd.read_parquet(f'{SPLIT}/groups.parquet', columns=['group_id', 'fold', 'np_score', 'metric_key', 'mono_mass']).drop_duplicates('group_id')
r = pd.read_parquet(f'{SPLIT}/rows.parquet', columns=['row', 'group_id', 'fold', 'ingest_lib', 'label_conflict'])
ex = set(pd.read_parquet(f'{SPLIT}/excluded_rows.parquet')['row'])
meta = pd.read_parquet(f'{PR}/train_meta.parquet', columns=['row', 'num_peaks', 'adduct', 'precursor_mz', 'ionization_mode'])
rc = r[~r.label_conflict.fillna(False).astype(bool) & ~r.row.isin(ex)].merge(meta, on='row')
rc = rc[rc.num_peaks > 0].merge(g[['group_id', 'mono_mass', 'np_score', 'metric_key']], on='group_id', how='left')
nm = neutral_mass(rc.precursor_mz.values.astype(np.float64), rc.adduct.values)
rc['mda'] = (rc.mono_mass.values - nm) * 1000.0
rc['pol'] = np.where(rc.ionization_mode == 'positive', 'pos', 'neg')
rc = rc[np.isfinite(rc.mda)]
H = set(pd.read_parquet(f'{PR}/p096/h_set.parquet').metric_key)
MSG = set(pd.read_parquet(f'{PR}/p003/msg_keys.parquet').key)
base = rc[rc.fold.astype(str).isin(list('01234')) & ~rc.metric_key.isin(H) & ~rc.metric_key.isin(MSG)]


def units(d):
    u = d.groupby(['group_id', 'ingest_lib', 'pol']).agg(mda=('mda', 'median'), mass=('mono_mass', 'first')).reset_index()
    u['ppm'] = u.mda / 1000.0 / u.mass * 1e6
    return u[np.abs(u.ppm) < 10]          # 窓の外 (使えない問い) は除く


MB = [0, 250, 350, 450, 600, 5000]


def summ(x):
    x = np.asarray(x, float)
    if not len(x):
        return dict(n=0)
    return dict(n=int(len(x)), median=round(float(np.median(x)), 3), q05_25_75_95=[round(float(v), 3) for v in np.quantile(x, [.05, .25, .75, .95])],
                frac_pos=round(float((x > 0).mean()), 3))


def table(u):
    out = {}
    for p in ('pos', 'neg'):
        up = u[u.pol == p]
        out[p] = dict(mda=summ(up.mda), ppm=summ(up.ppm),
                      slope_mda_per_100da=round(float(np.polyfit(up.mass, up.mda, 1)[0] * 100), 4) if len(up) > 10 else None,
                      by_mass={f'{a}-{b}': dict(mda=summ(up.mda[(up.mass >= a) & (up.mass < b)]), ppm=summ(up.ppm[(up.mass >= a) & (up.mass < b)]))
                               for a, b in zip(MB[:-1], MB[1:])})
    return out


e_all = units(base[base.ingest_lib == 'enveda-180'])
gl = base.groupby('group_id').ingest_lib.nunique()
e_oth = units(base[(base.ingest_lib == 'enveda-180') & base.group_id.isin(set(gl.index[gl >= 2]))])
npx = units(rc[rc.ingest_lib == 'enveda-np-examples'])
npm = units(base[(base.np_score >= 0.48) & (base.ingest_lib != 'enveda-180')])
out = dict(note='mDa = (構造の質量 − 前駆体から出した中性質量) × 1000 (器の ppm と同じ向き)。単位 = (構造, library, 極性) の中央値、ppm の絶対値 < 10 の単位だけ',
           e180_material=table(e_all), e180_otherlib=table(e_oth), np_examples=table(npx),
           np_material_shape=dict(n=int(len(npm)), frac_neg=round(float((npm.pol == 'neg').mean()), 3),
                                  mass_q10_50_90=[round(float(v), 1) for v in np.quantile(npm.mass, [.1, .5, .9])],
                                  frac_theoretical_lt005ppm=round(float((np.abs(npm.ppm) < 0.05).mean()), 3)),
           np_examples_shape=dict(n=int(len(npx)), frac_neg=round(float((npx.pol == 'neg').mean()), 3),
                                  mass_q10_50_90=[round(float(v), 1) for v in np.quantile(npx.mass, [.1, .5, .9])]))


def ks(a, b):
    a = np.sort(a); b = np.sort(b); z = np.concatenate([a, b])
    return float(np.max(np.abs(np.searchsorted(a, z, 'right') / len(a) - np.searchsorted(b, z, 'right') / len(b))))


def gen(src, tgt, mode, rep=20):
    rng = np.random.default_rng(0); res = []
    for _ in range(rep):
        for p in ('pos', 'neg'):
            t = tgt[tgt.pol == p]
            if mode == 'g0':
                pool = src.ppm.values; e = rng.choice(pool, len(t)); res.append(e); continue
            if mode == 'g1':
                pool = src.mda[src.pol == p].values; e = rng.choice(pool, len(t))
            else:
                e = np.empty(len(t))
                for a, b in zip(MB[:-1], MB[1:]):
                    m = ((t.mass >= a) & (t.mass < b)).values
                    s = src[(src.pol == p) & (src.mass >= a) & (src.mass < b)].mda.values
                    if not len(s):
                        s = src.mda[src.pol == p].values
                    e[m] = rng.choice(s, m.sum())
            res.append(e / 1000.0 / t.mass.values * 1e6)
    return np.concatenate(res)


out['generator_check_vs_np_examples'] = {}
for nmz, src in (('e180_material', e_all), ('e180_otherlib', e_oth)):
    d = {}
    for mode in ('g0', 'g1', 'g2'):
        x = gen(src, npx, mode)
        d[mode] = dict(ks=round(ks(x, npx.ppm.values), 4), gen=summ(x))
    for p in ('pos', 'neg'):
        t = npx[npx.pol == p]
        x = gen(src, t.assign(pol=p), 'g2')
        d[f'g2_ks_{p}'] = round(ks(x, t.ppm.values), 4)
        x0 = gen(src, t.assign(pol=p), 'g0')
        d[f'g0_ks_{p}'] = round(ks(x0, t.ppm.values), 4)
    out['generator_check_vs_np_examples'][nmz] = d
out['np_examples_ppm'] = summ(npx.ppm)
os.makedirs(OUT, exist_ok=True)
json.dump(out, open(os.path.join(OUT, 'ppm_polarity.json'), 'w'), ensure_ascii=False, indent=1)
for k in ('e180_material', 'e180_otherlib', 'np_examples'):
    for p in ('pos', 'neg'):
        v = out[k][p]; print(k, p, v['mda'], v['ppm'], 'slope', v['slope_mda_per_100da'])
print(json.dumps(out['generator_check_vs_np_examples'], ensure_ascii=False))
print(out['np_material_shape'], out['np_examples_shape'], out['np_examples_ppm'])
