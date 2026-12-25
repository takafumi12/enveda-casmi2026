"""PROP-123 段 0c (v5_J−) の採点と健全性 H12・H13・漏れの列挙 K5 (.venv = rdkit 2026.3.3、CPU)。
lane ごとの最終 25 本:
  v5_nb     = J lane の NB の run の submission.csv (p123/v5j/runs/<ln>)
  v5_replay = 差し替えなしの再生 (p114_replay の base の腕の post、<OUT>/replay/v5j_<ln>/<tag>/w_base/submission.csv)
  v5_jminus = BASE を e1_J− に差した再生 (GL/ICE を足した最後の tag)
r_post = casmi.metric.dedupe_candidates (stereo 除去 + 公式 key で重複除去、上位 25) の後の rank_of_truth (無ければ 0)。p114_replay の r_post (keys の表) とも突合。
H12 (J lane): v5_replay の post の文字列 = v5_nb の submission.csv (全分子) かつ r_post 全分子一致 (差 0)
H13 (MM2-A 3 lane): v5_jminus − v5_replay の MRR (分子を合わせた 1,180、分子の bootstrap 2,000 回)。|差| ≤ 0.005 が条件。v5_replay = p119/s1_per_mol_final の
  base (r_post_base) と全分子一致も確かめる。e1 の点の分位 (正解・1 位) は p123_v5j_prep の e1q
K5 (記述): 最終 25 本に入った「正解でない J の構造」(pool に残る train だけの J の行・comp 全体で共有の戻す行) の数、正解の MassSpecGym の在否 (GL/ICE の学習)、
  漏れの段の表 (コードの経路の引用)
出力: data/processed/p123/v5j/per_mol.parquet (1 行 = lane × molecule_id × variant: r_post・truth_in_list、git 外)・experiments/evidence/p123-s0/v5j_score.json
usage: scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p123_v5j_score.py --tags j_c1np=t0:final mm2a_0=t0:final ...
       (tags = <ln>=<v5j の tag>:<v5jm の tag>、v5jm の tag が '-' なら v5_jminus は無し)
"""
import argparse, json, os, sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, 'src'))
import p123_v5j_spec as VS  # noqa: E402
import p114_spec as SP  # noqa: E402
from casmi.metric import dedupe_candidates, rank_of_truth, official_key, rdkit_version_ok  # noqa: E402

EV = os.path.join(ROOT, 'experiments/evidence/p123-s0')
NB, SEED = 2000, 20261102
LEAKS = [
    dict(stage='e1 (BASE)', v5='自前 FPNet Q (全 train = qfull、NB cell 9「Q 4 本 (全 train)」cell 26) + own ranker (全 train)',
         v5_jminus='e1_J− (ranker は J の構造・J-e180 の問いを抜いて学び直し、p122_e1j)。行の z は p100_rows の Q の z (FPNet が J を抜いたかは要確認)',
         j_c1np='v5 は学習内 / v5_J− は ranker のみ学習外', j_c1x='同じ'),
    dict(stage='PC (PubChem probe の fz・S)', v5='z = Q (cell 4「z は Q だけ」) = qfull', v5_jminus='v5 のまま (差し替えない)',
         j_c1np='学習内 (Q が J-np を学習)', j_c1x='学習内 (Q が全 train = J-alt も学習)'),
    dict(stage='engine 2 (e2 の GBM 2 本)', v5='ranker は J-np の模擬の行で学習 (p093_diag の注記・codebase-map「engine 2 の ranker 2 本は J-np を学習済み」)。'
         'e2 の FPNet は J-np を学習していない (p068b-info)', v5_jminus='v5 のまま',
         j_c1np='学習内 (O5・O6 の行は J-np の問い)', j_c1x='学習外 (J-np だけ)'),
    dict(stage='GL/ICE (GLACIER・ICEBERG)', v5='MassSpecGym (train ∪ val) で学習', v5_jminus='v5 のまま + 足した点も同じ model',
         j_c1np='正解の MSG 在否は msg 列', j_c1x='同じ'),
    dict(stage='候補の母集団', v5='pool (資産、sha256 固定) は train だけの J の行を含む・戻す行は comp 全体で共有',
         v5_jminus='同じ (e1_J− の窓だけは pool から train だけの J の行を外し、問いごとに戻す)', j_c1np='decoy の数は jdecoy 列', j_c1x='同じ'),
]


def lists_of(path):
    s = pd.read_csv(path)
    return {str(m): [x for x in str(v).split(';') if x and x != 'nan'] for m, v in zip(s.molecule_id, s.smiles)}


def rpost(lst, tk):
    g = dedupe_candidates(lst, 25)
    r = rank_of_truth(g, {tk})
    return int(r or 0), g


def boot(d, seed=SEED):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), (NB, len(d)))
    b = d[idx].mean(1)
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)), float(b.std())


def j_keys():
    import p122_e1j as J
    return J.j_keys()


def msg_keys():
    from casmi.metric import metric_key
    p = os.path.join(SP.MAIN, 'external/massspecgym/MassSpecGym.tsv')
    m = pd.read_csv(p, sep='\t', usecols=['smiles', 'fold'])
    m = m[m.fold.isin(['train', 'val'])].drop_duplicates('smiles')
    return {metric_key(s) for s in m.smiles}


def main():
    assert rdkit_version_ok()
    ap = argparse.ArgumentParser()
    ap.add_argument('--tags', nargs='+', required=True)
    a = ap.parse_args()
    tags = {x.split('=')[0]: x.split('=')[1].split(':') for x in a.tags}
    J = j_keys()
    MSG = msg_keys()
    rows, out = [], dict(lanes={}, leaks=LEAKS)
    soft = {}
    for ln, (t5, tm) in tags.items():
        n5, nm = 'v5j_' + ln, 'v5jm_' + ln
        comp = SP.spec(n5)['comp']
        t = pd.read_parquet(os.path.join(comp, 'truth.parquet'))
        T = dict(zip(t.molecule_id.astype(str), t.key))
        var = {}
        if ln in VS.J_LANES:
            kw = SP.spec(n5)['kw']
            var['v5_nb'] = lists_of(os.path.join(kw, 'submission.csv'))
            sp = os.path.join(kw, 'p123_soft.json')
            soft[ln] = json.load(open(sp)) if os.path.exists(sp) else []
        R5 = os.path.join(SP.OUT, 'replay', n5, t5)
        var['v5_replay'] = lists_of(os.path.join(R5, 'w_base/submission.csv'))
        rr5 = pd.read_parquet(os.path.join(R5, 'rows.parquet')).query("arm == 'base'").drop_duplicates('molecule_id').set_index('molecule_id').r_post
        rrm = None
        if tm != '-':
            Rm = os.path.join(SP.OUT, 'replay', nm, tm)
            var['v5_jminus'] = lists_of(os.path.join(Rm, 'w_base/submission.csv'))
            rrm = pd.read_parquet(os.path.join(Rm, 'rows.parquet')).query("arm == 'base'").drop_duplicates('molecule_id').set_index('molecule_id').r_post
            mm = json.load(open(os.path.join(Rm, 'meta.json')))
            m5 = json.load(open(os.path.join(R5, 'meta.json')))
        mids = sorted(T)
        L = dict(n=len(mids), mrr={}, top1={}, in25={})
        R = {}
        jdec = {}
        for v, D in var.items():
            assert set(D) == set(mids), (ln, v, '分子の集合が truth と違う')
            rp, dec = [], []
            for m in mids:
                r, g = rpost(D[m], T[m])
                rp.append(r)
                ks = [official_key(x) for x in g]
                dec.append(sum(1 for k in ks if k in J and k != T[m]) if ln in VS.J_LANES else 0)
                rows.append(dict(lane=ln, molecule_id=m, variant=v, r_post=r, truth_in_list=r > 0))
            R[v] = np.array(rp)
            jdec[v] = np.array(dec)
            rr = np.where(R[v] > 0, 1.0 / np.maximum(R[v], 1), 0.0)
            L['mrr'][v] = float(rr.mean()); L['top1'][v] = float((R[v] == 1).mean()); L['in25'][v] = float((R[v] > 0).mean())
        # p114_replay の r_post (keys の表) との突合
        L['agree_replay_rows'] = dict(v5_replay=int((rr5.reindex(mids).values == R['v5_replay']).sum()))
        if rrm is not None:
            L['agree_replay_rows']['v5_jminus'] = int((rrm.reindex(mids).values == R['v5_jminus']).sum())
            L['miss'] = dict(v5_replay=dict(c19_mol=m5['metas'][0]['n_miss_mol'], gl2_mol=m5['metas'][0]['n_gl2_miss']),
                             v5_jminus=dict(c19_mol=mm['metas'][0]['n_miss_mol'], gl2_mol=mm['metas'][0]['n_gl2_miss']),
                             kw_add_jminus=mm['sp']['kw_add'], add_info=mm['info'])
        if ln in VS.J_LANES:
            L['H12'] = dict(n_diff_str=int(sum(var['v5_nb'][m][:25] != var['v5_replay'][m][:25] for m in mids)),
                            n_diff_rpost=int((R['v5_nb'] != R['v5_replay']).sum()),
                            replay_identity_meta=json.load(open(os.path.join(R5, 'meta.json')))['identity'])
            L['H12']['pass'] = L['H12']['n_diff_rpost'] == 0 and L['H12']['n_diff_str'] == 0
            L['K5'] = dict(truth_in_msg=float(np.mean([T[m] in MSG for m in mids])),
                           jdecoy_in25_mol={v: int((x > 0).sum()) for v, x in jdec.items()},
                           jdecoy_in25_total={v: int(x.sum()) for v, x in jdec.items()},
                           health_soft=soft.get(ln))
        if 'v5_jminus' in R:
            d = np.where(R['v5_jminus'] > 0, 1.0 / np.maximum(R['v5_jminus'], 1), 0.0) - np.where(R['v5_replay'] > 0, 1.0 / np.maximum(R['v5_replay'], 1), 0.0)
            lo, hi, _ = boot(d)
            L['jminus_minus_replay'] = dict(d=float(d.mean()), lo=lo, hi=hi, n_changed=int((R['v5_jminus'] != R['v5_replay']).sum()))
        eq = os.path.join(VS.V5J, 'e1q', f'{ln}.json')
        if os.path.exists(eq):
            L['e1q'] = json.load(open(eq))
        out['lanes'][ln] = L
        print('[p123 v5j score]', ln, json.dumps({k: L[k] for k in ('n', 'mrr', 'agree_replay_rows')}, ensure_ascii=False), flush=True)
    P = pd.DataFrame(rows)
    # H13 (MM2-A を合わせて)
    mm = [ln for ln in VS.MM2A if ln in tags and tags[ln][1] != '-']
    if mm:
        S1 = pd.read_parquet(os.path.join(SP.PR, 'p119/s1_per_mol_final.parquet'))
        S1 = S1[S1.lane.isin(mm)].set_index(['lane', 'molecule_id']).r_post_base
        X = P[P.lane.isin(mm)].pivot_table(index=['lane', 'molecule_id'], columns='variant', values='r_post')
        rr = lambda r: np.where(r > 0, 1.0 / np.maximum(r, 1), 0.0)
        d = rr(X.v5_jminus.values) - rr(X.v5_replay.values)
        lo, hi, se = boot(d)
        s1 = S1.reindex(X.index)
        out['H13'] = dict(lanes=mm, n=int(len(X)), mrr_v5_replay=float(rr(X.v5_replay.values).mean()), mrr_v5_jminus=float(rr(X.v5_jminus.values).mean()),
                          d=float(d.mean()), lo=lo, hi=hi, se=se, line=0.005, pass_=bool(abs(d.mean()) <= 0.005),
                          v5_replay_eq_s1_base=dict(n_eq=int((s1.values == X.v5_replay.values).sum()), n=int(len(X)), n_missing_s1=int(s1.isna().sum())),
                          per_lane={ln: out['lanes'][ln].get('jminus_minus_replay') for ln in mm},
                          e1q={ln: out['lanes'][ln].get('e1q', {}).get('e1q') for ln in mm})
        print('[p123 v5j score] H13', json.dumps({k: v for k, v in out['H13'].items() if k not in ('e1q', 'per_lane')}, ensure_ascii=False), flush=True)
    op = os.path.join(VS.V5J, 'per_mol.parquet')
    if os.path.exists(op):   # 走らせていない lane の行は残す (lane ごとに順に足す)
        old = pd.read_parquet(op)
        P = pd.concat([old[~old.lane.isin(set(tags))], P], ignore_index=True)
        prev = json.load(open(os.path.join(EV, 'v5j_score.json'))) if os.path.exists(os.path.join(EV, 'v5j_score.json')) else {}
        for k, v in (prev.get('lanes') or {}).items():
            out['lanes'].setdefault(k, v)
        if 'H13' not in out and 'H13' in prev:
            out['H13'] = prev['H13']
    P.to_parquet(op, index=False)
    out['per_mol'] = os.path.relpath(op, SP.PR)
    os.makedirs(EV, exist_ok=True)
    json.dump(out, open(os.path.join(EV, 'v5j_score.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    print('[p123 v5j score] DONE', flush=True)


if __name__ == '__main__':
    main()
