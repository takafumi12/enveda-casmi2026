"""PROP-122 段 1c (e1_J−、論点 6、.venv・CPU): J の構造と J-e180 の問いを学習から抜いて e1 の ranker を学び直し、J-c1np (J-c1 (cap10) の
J-np 250 群) の窓の行 (p100_rows --jc1 → p102_dcol → p102_s1_rows_fn の 141 列、Q の z) を採点する。
学習 = p120_e1h.train_fold と同じ経路 (今の行 + MM2-B の B 行を ppm で揃えて重み 0.15・δ′ の rk_meta の params / 500 round・seed 0-3 の平均)。
  抜く問い: 今の行のうち queries_v1 の panel が j_e180 の問い、と正解の key が J (p116_r0.j_keys と同じ定義) の問い。
  抜く B 行: MM2-B (mm2b_k0) の正解の key が J の問い。
窓の上位 60 = p100_score.order_list (key で重複除去 + 0.15·知名度)。ラベル = 新しい行の smiles の metric key ∈ J-c1np の正解の key。
記述: (i) MM2-A (3 lane) の e1 単独の MRR (窓の上位 60 の順) を v5 の e1 (capture の BASE) と e1_J− で並べる (差 > 0.02 なら J-c1np の守りは下限で読む)
      (ii) J-c1np の窓の被覆・1 位率・e1 単独の MRR、正解の lib_max (列 0) の分布
出力: data/processed/p122/e1j/e1j.pkl ({('j_c1np', mid): 問いの dict、p120_e1h の res と同じ形})、experiments/evidence/p122-s1/e1j.json
usage: CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p122_e1j.py
"""
import json, os, pickle, sys, time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, 'src'))
import p120_e1h as EH  # noqa: E402
import p111_score as SC  # noqa: E402
import p111_train as TR  # noqa: E402
import p100_score as PS  # noqa: E402
import p114_spec as SPC  # noqa: E402

PR = EH.PR
ROWS = os.path.join(PR, 'p122/e1j/rows_fn_s11/jh_own3d_fix/rows/rows')
JC1 = os.path.join(PR, 'p122/jc1')
OUT = os.path.join(PR, 'p122/e1j')
EV = os.path.join(ROOT, 'experiments/evidence/p122-s1')
J_PANELS = ('J-e180', 'J-alt', 'J-np', 'J-c1')
T0 = time.time()


def log(*a):
    print(f'[p122 e1j {time.time()-T0:.0f}s]', *a, flush=True)


def q(v):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    return [round(float(x), 4) for x in np.percentile(v, [10, 25, 50, 75, 90])] if len(v) else None


def j_keys():
    pn = pd.read_parquet(os.path.join(PR, 'splits/split_v2/panels.parquet'), columns=['panel', 'group_id'])
    g = pd.read_parquet(os.path.join(PR, 'splits/split_v2/groups.parquet'), columns=['group_id', 'metric_key'])
    ks = set(g[g.group_id.isin(set(pn[pn.panel.isin(J_PANELS)].group_id))].metric_key.dropna().astype(str))
    assert len(ks) > 3000, len(ks)
    return ks


def rr_of(top_idx, y):
    for i, j in enumerate(top_idx):
        if y[j]:
            return 1.0 / (i + 1)
    return 0.0


def main():
    import p100_train as PT
    pop = SC.pop_v1()
    feats, params, rounds = TR.rk_meta()
    params = dict(params, num_threads=EH.NTH)
    X, y, g, keys = TR.cur_rows(feats)
    J = j_keys()
    QV = pd.read_parquet(os.path.join(PR, 'p103/s2/queries_v1.parquet'))
    QV = QV[QV['drop'] == '']
    drop_e180 = set(QV.molecule_id[QV.panel == 'j_e180'].astype(str))
    drop_jkey = {str(m) for m, ks in zip(QV.molecule_id, QV.truth_keys) if set(ks) & J}
    drop = drop_e180 | drop_jkey
    kmid = {str(k[0]) for k in keys}
    rb = pickle.load(open(os.path.join(TR.ROWS, 'mm2b_k0.pkl'), 'rb'))
    assert rb['feats'] == feats
    tb = pd.read_parquet(os.path.join(TR.P111, 'panels/mm2b_k0/truth.parquet'))
    bJ = set(tb.molecule_id.astype(str)[tb.key.isin(J)])
    rec_b_all = [(m, r) for m, r in sorted(rb['rec'].items()) if r['M'] is not None]
    rec_b = [(m, r) for m, r in rec_b_all if m not in bJ]
    cnt = dict(cur_groups=len(keys), cur_mids=len(kmid), drop_e180_mids=len(drop_e180 & kmid), drop_jkey_mids=len(drop_jkey & kmid),
               drop_groups=int(sum(str(k[0]) in drop for k in keys)), B_all=len(rec_b_all), B_dropJ=len(rec_b_all) - len(rec_b))
    log('学習から抜く', cnt)
    assert cnt['drop_e180_mids'] > 0, '抜く J-e180 の問いが 0 (配線切れ)'
    bs, mt = EH.train_fold(feats, params, rounds, X, y, g, keys, drop, rec_b)
    rk = (feats, bs)
    log('e1_J− 学習', mt)
    # ---- J-c1np の行
    Qj = pd.read_parquet(os.path.join(JC1, 'queries.parquet'))
    tk = {str(m): set(ks) for m, ks in zip(Qj.molecule_id, Qj.truth_keys)}
    import p103_s2_p2rk as P2K
    recj, met = P2K.F._rows(ROWS)
    assert all(mt_['cols'] == met[0]['cols'] for mt_ in met)
    cols = P2K.F._cols_own(met[0]['cols'])
    new = {}
    for (m, cl), r in recj.items():
        assert cl == 'c1' and m in tk, (m, cl)
        new[m] = r
    assert len(new) >= 245, ('J-c1np の行の欠け', len(new))
    smis = sorted({s for r in new.values() for s in r['smiles']})
    km = PT.mkeys(smis, min(8, EH.NTH))
    res, st = {}, dict(rr=[], top1=[], inwin=[], intop=[], t_lmax=[], t_raw=[], nwin=[])
    for m in sorted(tk):
        r = new.get(m)
        o = dict(lane='j_c1np', molecule_id=m, cls='c1', has=r is not None and len(r['key']) > 0)
        if o['has']:
            sc = SC.predict(r['M'], cols, rk).astype(np.float64)
            pid = np.asarray(r['pid'])
            idx, scs, _ = PS.order_list(sc, dict(key=r['key'], formula=r['formula'], pid=pid), pop)
            yy = np.array([km.get(s) in tk[m] for s in r['smiles']], bool)
            o.update(pid=pid, key=list(r['key']), smiles=list(r['smiles']), score=sc.astype(np.float32), y=yy,
                     top_idx=np.asarray(idx, np.int32), top_f=np.asarray(scs, np.float32))
            st['rr'].append(rr_of(idx, yy)); st['inwin'].append(bool(yy.any()))
            st['intop'].append(bool(yy[np.asarray(idx, int)].any()) if len(idx) else False)
            st['top1'].append(bool(yy[idx[0]]) if len(idx) else False); st['nwin'].append(len(pid))
            if yy.any():
                st['t_lmax'].append(float(r['M'][yy, 0].max())); st['t_raw'].append(float(sc[yy].max()))
        else:
            st['rr'].append(0.0)
        res[('j_c1np', m)] = o
    jc = dict(n=len(tk), has=int(sum(o['has'] for o in res.values())), e1_only_mrr=float(np.mean(st['rr'])),
              truth_in_window=float(np.mean(st['inwin'])), truth_in_top60=float(np.mean(st['intop'])), top1_truth=float(np.mean(st['top1'])),
              truth_lib_max_q=q(st['t_lmax']), truth_e1_raw_q=q(st['t_raw']), n_win_q=q(st['nwin']))
    log('J-c1np', jc)
    assert jc['truth_in_window'] > 0.3, ('J-c1np の窓に正解がほとんど無い (ラベルの配線)', jc)
    # ---- MM2-A の e1 単独: v5 (capture の BASE) と e1_J−
    d = pickle.load(open(SPC.FEATS_MM2A, 'rb'))
    rk_v5 = SC.ranker(SPC.RANKER_9C)
    mk = SC.mk_factory()
    mm = {}
    for ln in SPC.MM2A:
        tr = SPC.truth(ln)
        a, b, c5 = [], [], []
        for m, (k, s) in tr.items():
            r = d['mol'].get(m)
            if r is None or not len(r['key']):
                a.append(0.0); b.append(0.0); c5.append(0.0); continue
            yy = np.array([mk(x) == k for x in r['smiles']], bool)
            base = d['BASE'][m]['smis']
            a.append(next((1.0 / (i + 1) for i, x in enumerate(base[:60]) if mk(x) == k), 0.0))
            for rkx, lst in ((rk_v5, c5), (rk, b)):
                sc = SC.predict(r['M'], d['cols'], rkx).astype(np.float64)
                idx, _, _ = PS.order_list(sc, dict(key=r['key'], formula=r['formula'], pid=np.asarray(r['pid'])), pop)
                lst.append(rr_of(idx, yy))
        mm[ln] = dict(n=len(tr), v5_base=float(np.mean(a)), v5_rescored=float(np.mean(c5)), e1_jminus=float(np.mean(b)))
    mm['mean'] = {k: float(np.mean([mm[ln][k] for ln in SPC.MM2A])) for k in ('v5_base', 'v5_rescored', 'e1_jminus')}
    mm['diff_jminus_minus_v5'] = mm['mean']['e1_jminus'] - mm['mean']['v5_rescored']
    mm['read'] = '下限で読む (差 < −0.02)' if mm['diff_jminus_minus_v5'] < -0.02 else 'そのまま読む (|差| ≤ 0.02 か e1_J− の方が強い)'
    log('MM2-A e1 単独', mm)
    os.makedirs(OUT, exist_ok=True)
    pickle.dump(dict(res=res, meta=mt, feats=feats, seeds=list(EH.SEEDS), rounds=rounds, drop=cnt), open(os.path.join(OUT, 'e1j.pkl'), 'wb'), protocol=4)
    os.makedirs(EV, exist_ok=True)
    json.dump(dict(train=dict(cnt, **mt), j_c1np=jc, mm2a_e1_only=mm, out=os.path.relpath(os.path.join(OUT, 'e1j.pkl'), PR)),
              open(os.path.join(EV, 'e1j.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    log('DONE')


if __name__ == '__main__':
    main()
