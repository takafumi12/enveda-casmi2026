"""PROP-130 起案の数え直し (.venv・CPU 4、~10 分、止める線にしない): J を C の学習の問いに回すときの量と漏れの材料。

数えるもの (集計値だけを evidence に書く。分子ごとの表は書かない):
  q    : H・J-alt・J-e180・J-np を H と同じ規則 (A の集合 = p118/a_out の A_a_inB に正解・層 = p117/feat の truth_flags.f_pool) で問いにしたときの数
         (層 C2a / C2b、ctx_lay = 0 [M+H]+ あり / 1 負イオンだけ / 2 その他)。J-c1x・J-c1np (p128/feat) は正解が表に居る問いの数
  sib  : 各集合の正解と 9 lane の正解 (p114/member: MM2-A・jnp_c1・MB32・E180 の 4 lane) の近さ (metric key の一致・ECFP4 2048 の Tc の最大)。
         H の問いは MM2-A と key か Tc ≥ 0.85 で重なる分子を除いている (p117_score.h_queries)
  msg  : 正解と MassSpecGym (GLACIER・ICEBERG の学習 = train ∪ val) の重なり (metric key)
  fold : J の中の兄弟の塊 (p110_panel.clusters、Tc ≥ 0.85) と割り crc32(cid) % 5、別の割りに Tc ≥ 0.7 の J の兄弟が居る分子の数
  extra (--stage extra、設計レビュー 1 巡の B2・R8・m4・m5): J-c1x の MSG の内、H の分子のうち別の割りに Tc ≥ 0.7 の J の兄弟が居る数 (H の割り =
         p117_score.h_queries の cid)、9 lane の分子のうち J に Tc ≥ 0.7 の兄弟が居る数、H の分子の一意 → g0_extra.json
出力: experiments/evidence/p130-g0/g0.json (・g0_extra.json)
usage: CASMI_MAX_WORKERS=4 scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p130_g0.py [--stage extra]
"""
import json, os, sys, zlib
import multiprocessing as mp

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, 'src'))
from casmi import metric  # noqa: E402

PR = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed')
EV = os.path.join(ROOT, 'experiments/evidence/p130-g0')
SETS = ('h', 'j_alt', 'j_e180', 'j_np')
NW = int(os.environ.get('CASMI_MAX_WORKERS', '4'))


def _mk(s):
    try:
        return metric.metric_key(s)
    except Exception:
        return None


def keys_of(smis):
    u = sorted(set(smis))
    with mp.get_context('fork').Pool(NW) as P:
        return dict(zip(u, P.map(_mk, u, chunksize=200)))


def fps(smis):
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    out = []
    for s in smis:
        m = Chem.MolFromSmiles(s)
        out.append(gen.GetFingerprint(m) if m is not None else None)
    return out


def maxsim(fa, fb):
    from rdkit import DataStructs
    fb = [f for f in fb if f is not None]
    return np.array([max(DataStructs.BulkTanimotoSimilarity(f, fb)) if f is not None else np.nan for f in fa])


def stage_q():
    out = {}
    for l in SETS:
        a = pd.read_parquet(os.path.join(PR, f'p118/a_out/{l}.parquet'), columns=['molecule_id', 'A_a_inB', 'y', 'n_B', 'ctx_lay'])
        a['molecule_id'] = a.molecule_id.astype(str)
        tf = {}
        for line in open(os.path.join(PR, f'p117/feat/{l}.jsonl')):
            r = json.loads(line); tf[str(r['molecule_id'])] = r.get('truth_flags')
        a['iy'] = a.A_a_inB & a.y
        g = a.groupby('molecule_id').agg(inset=('iy', 'any'), inpop=('y', 'any'), nB=('n_B', 'first'), lay=('ctx_lay', 'first'))
        g['layer'] = [('none' if tf.get(m) is None else ('C2a' if tf[m].get('f_pool') else 'C2b')) for m in g.index]
        assert len(g) > 0 and g.inset.sum() > 0, l
        out[l] = dict(n_mol=int(len(g)), n_inpop=int(g.inpop.sum()), n_inset=int(g.inset.sum()),
                      inset_by_layer={k: int(v) for k, v in g[g.inset].layer.value_counts().items()},
                      inset_by_ctxlay={str(k): int(v) for k, v in g[g.inset].lay.value_counts().items()},
                      all_by_ctxlay={str(k): int(v) for k, v in g.lay.value_counts().items()},
                      nB_median=float(g.nB.median()))
        out[l]['_mids_inset'] = sorted(g.index[g.inset])
        out[l]['_layer'] = g.layer.to_dict()
    for l in ('j_c1x', 'j_c1np'):
        x = pd.read_parquet(os.path.join(PR, f'p128/feat/{l}.parquet'), columns=['molecule_id', 'y'])
        out[l] = dict(n_mol=int(x.molecule_id.nunique()), n_truth_in_table=int(x[x.y.astype(bool)].molecule_id.nunique()))
    return out


def main():
    assert metric.rdkit_version_ok()
    os.makedirs(EV, exist_ok=True)
    Q = stage_q()
    # 正解の SMILES
    tr = {l: pd.read_parquet(os.path.join(PR, f'p096/panels/{l}/truth.parquet')).assign(molecule_id=lambda d: d.molecule_id.astype(str)) for l in SETS}
    mem = pd.read_parquet(os.path.join(PR, 'p114/member.parquet'))
    grp = {'C1_mm2a': mem[mem.lane.str.startswith('mm2a')], 'C1_jnp': mem[mem.lane == 'jnp_c1'], 'C2a_mb32': mem[mem.lane == 'mb32'],
           'C2b_e180': mem[mem.lane.isin(['e180_400', 'rest_0', 'rest_1', 'rest_2'])]}
    m = pd.read_csv(os.path.join(os.path.dirname(PR), 'external/massspecgym/MassSpecGym.tsv'), sep='\t', usecols=['smiles', 'fold'])
    allsmi = list(m.smiles.astype(str)) + [s for l in SETS for s in tr[l].smiles.astype(str)] + [s for d in grp.values() for s in d.smiles.astype(str)]
    K = keys_of(allsmi)
    m['key'] = m.smiles.astype(str).map(K)
    tv = set(m[m.fold.isin(['train', 'val'])].key.dropna()); te = set(m[m.fold == 'test'].key.dropna())
    G = {g: (set(k for k in (K[s] for s in d.smiles.astype(str)) if k), fps(d.smiles.astype(str))) for g, d in grp.items()}
    res = dict(q={l: {k: v for k, v in Q[l].items() if not k.startswith('_')} for l in Q},
               msg=dict(msg_trainval_keys=len(tv), msg_test_keys=len(te)), sib={}, sib_excl={}, fold={})
    F = {}
    for l in SETS:
        t = tr[l]; smi = t.smiles.astype(str).tolist(); ks = [K[s] for s in smi]
        F[l] = fps(smi)
        ins = set(Q[l]['_mids_inset']); lay = Q[l]['_layer']
        msg_in = np.array([k in tv for k in ks]); inset = t.molecule_id.isin(ins).values
        layv = t.molecule_id.map(lay).fillna('none').values
        res['msg'][l] = dict(n=len(ks), in_trainval=int(msg_in.sum()), in_test_only=int(sum((k in te) and (k not in tv) for k in ks if k)),
                             inset_in_trainval={ly: int((msg_in & inset & (layv == ly)).sum()) for ly in ('C2a', 'C2b')})
        r = {}; ov = np.zeros(len(t), bool)
        for g, (gk, gf) in G.items():
            mx = maxsim(F[l], gf); keq = np.array([k in gk for k in ks])
            r[g] = dict(key_eq=int(keq.sum()), tc_ge085=int(np.nansum(mx >= 0.85)), tc_ge07=int(np.nansum(mx >= 0.7)),
                        tc_median=float(np.nanmedian(mx)), tc_q90=float(np.nanquantile(mx, 0.9)))
            if l != 'j_np' or g != 'C1_jnp':
                ov |= keq | (np.nan_to_num(mx) >= 0.85)
        res['sib'][l] = r
        # 学習に入れられる問い = 集合に正解 ∧ 9 lane と重ならない ∧ MSG の外 (H は MSG 0 の見込み)
        res['sib_excl'][l] = dict(inset=int(inset.sum()), lane_overlap_inset=int((inset & ov).sum()), msg_in_inset=int((inset & msg_in).sum()),
                                  usable_by_layer={ly: int((inset & ~ov & ~msg_in & (layv == ly)).sum()) for ly in ('C2a', 'C2b')})
    # J の中の兄弟の塊と割り (J 全体 3,250 構造で塊を作る。H は J と Tc ≥ 0.85 の兄弟を持たないように選んである = PROP-096)
    from p110_panel import clusters
    J = pd.concat([tr[l].assign(src=l) for l in ('j_alt', 'j_e180', 'j_np')], ignore_index=True)
    mids = J.molecule_id.tolist()
    root, _ = clusters(mids, J.smiles.astype(str).tolist(), mids)
    comp = {}
    for mm, rr in zip(mids, root):
        comp.setdefault(rr, []).append(mm)
    cid = {mm: min(comp[rr]) for mm, rr in zip(mids, root)}
    J['f'] = J.molecule_id.map(lambda x: zlib.crc32(cid[x].encode()) % 5)
    FJ = F['j_alt'] + F['j_e180'] + F['j_np']
    from rdkit import DataStructs
    cross07 = np.zeros(len(J), bool); hj = maxsim(FJ, F['h'])
    for i in range(len(J)):
        if FJ[i] is None:
            continue
        other = [FJ[j] for j in range(len(J)) if J.f.iat[j] != J.f.iat[i] and FJ[j] is not None]
        cross07[i] = max(DataStructs.BulkTanimotoSimilarity(FJ[i], other)) >= 0.7
    res['fold'] = dict(n_clusters=len(comp), n_multi=int(sum(len(v) > 1 for v in comp.values())),
                       fold_sizes=J.f.value_counts().sort_index().astype(int).to_dict(),
                       cross_fold_sib07={l: int(cross07[J.src.values == l].sum()) for l in ('j_alt', 'j_e180', 'j_np')},
                       h_tc_ge085=int(np.nansum(hj >= 0.85)), h_tc_ge07=int(np.nansum(hj >= 0.7)))
    res['fold']['fold_sizes'] = {str(k): v for k, v in res['fold']['fold_sizes'].items()}
    json.dump(res, open(os.path.join(EV, 'g0.json'), 'w'), ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False), flush=True)


def extra():
    import p117_score as S
    assert metric.rdkit_version_ok()
    tr = {l: pd.read_parquet(os.path.join(PR, f'p096/panels/{l}/truth.parquet')).assign(molecule_id=lambda d: d.molecule_id.astype(str)) for l in SETS}
    m = pd.read_csv(os.path.join(os.path.dirname(PR), 'external/massspecgym/MassSpecGym.tsv'), sep='\t', usecols=['smiles', 'fold'])
    K = keys_of(list(m.smiles.astype(str)) + list(tr['j_alt'].smiles.astype(str)))
    m['key'] = m.smiles.astype(str).map(K)
    tv = set(m[m.fold.isin(['train', 'val'])].key.dropna())
    out = {}
    # m5: J-c1x (⊂ J-alt) の MSG の内
    x = pd.read_parquet(os.path.join(PR, 'p128/feat/j_c1x.parquet'), columns=['molecule_id', 'y']); x['molecule_id'] = x.molecule_id.astype(str)
    xm = sorted(set(x.molecule_id)); xt = set(x.molecule_id[x.y.astype(bool)])
    ka = dict(zip(tr['j_alt'].molecule_id, tr['j_alt'].smiles.astype(str).map(K)))
    assert all(mm in ka for mm in xm), 'J-c1x が J-alt に居ない'
    out['j_c1x_msg'] = dict(n=len(xm), truth_in_table=len(xt), msg_in=int(sum(ka[mm] in tv for mm in xm)),
                            msg_in_truth_in_table=int(sum(ka[mm] in tv for mm in xt)))
    # m4: H の分子の一意
    a = pd.read_parquet(os.path.join(PR, 'p118/a_out/h.parquet'), columns=['molecule_id'])
    out['h_unique'] = dict(a_out_mol=int(a.molecule_id.astype(str).nunique()), truth_rows=int(len(tr['h'])),
                           truth_mol=int(tr['h'].molecule_id.nunique()))
    # B2: H の分子 (問いの表) のうち、別の割りの J に Tc ≥ 0.7 の兄弟が居る数 (J の割りは main() と同じ)
    from p110_panel import clusters
    from rdkit import DataStructs
    Q, _ = S.h_queries(); Q['molecule_id'] = Q.molecule_id.astype(str)
    hf = {r.molecule_id: zlib.crc32(r.cid.encode()) % 5 for r in Q.drop_duplicates('molecule_id').itertuples()}
    J = pd.concat([tr[l].assign(src=l) for l in ('j_alt', 'j_e180', 'j_np')], ignore_index=True)
    mids = J.molecule_id.tolist()
    root, _ = clusters(mids, J.smiles.astype(str).tolist(), mids)
    comp = {}
    for mm, rr in zip(mids, root):
        comp.setdefault(rr, []).append(mm)
    jf = np.array([zlib.crc32(min(comp[rr]).encode()) % 5 for rr in root])
    FJ = fps(J.smiles.astype(str).tolist()); okJ = np.array([f is not None for f in FJ])
    FJv = [f for f in FJ if f is not None]; jfv = jf[okJ]; srcv = J.src.values[okJ]
    th = tr['h'].drop_duplicates('molecule_id'); FH = fps(th.smiles.astype(str).tolist())
    use = set(Q.molecule_id[Q.use])
    cnt = dict(n_h=0, any07=0, other_fold07=0, other_fold07_by_src={s_: 0 for s_ in ('j_alt', 'j_e180', 'j_np')}, other_fold07_noJnp=0)
    for mm, f in zip(th.molecule_id, FH):
        if f is None or mm not in hf or mm not in use:
            continue
        sim = np.array(DataStructs.BulkTanimotoSimilarity(f, FJv)); hit = sim >= 0.7
        cnt['n_h'] += 1; cnt['any07'] += int(hit.any())
        of = hit & (jfv != hf[mm])
        cnt['other_fold07'] += int(of.any())
        cnt['other_fold07_noJnp'] += int((of & (srcv != 'j_np')).any())
        for s_ in cnt['other_fold07_by_src']:
            cnt['other_fold07_by_src'][s_] += int((of & (srcv == s_)).any())
    out['h_side_sib07'] = cnt
    # R8: 9 lane の分子のうち J (j_np を除く = 主の学習に入る側) に Tc ≥ 0.7 の兄弟が居る数
    mem = pd.read_parquet(os.path.join(PR, 'p114/member.parquet'))
    lane = {}
    for g, d in (('C1_mm2a', mem[mem.lane.str.startswith('mm2a')]), ('C1_jnp', mem[mem.lane == 'jnp_c1']), ('C2a_mb32', mem[mem.lane == 'mb32']),
                 ('C2b_e180', mem[mem.lane.isin(['e180_400', 'rest_0', 'rest_1', 'rest_2'])])):
        Fl = fps(d.smiles.astype(str).tolist()); r = dict(n=len(Fl))
        for s_ in ('j_alt', 'j_e180'):
            Fs = [FJv[i] for i in range(len(FJv)) if srcv[i] == s_]
            r[s_] = int(sum(f is not None and max(DataStructs.BulkTanimotoSimilarity(f, Fs)) >= 0.7 for f in Fl))
        lane[g] = r
    out['lane_side_sib07'] = lane
    json.dump(out, open(os.path.join(EV, 'g0_extra.json'), 'w'), ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    if sys.argv[1:] == ['--stage', 'extra']:
        extra()
    else:
        main()
