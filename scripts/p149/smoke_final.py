"""PROP-149 の smoke の最後 (smk_final)。参照 = δ_R の smoke (data/processed/p136/smoke_d/<区画>、NB 87bea85b = この NB の土台)。

区画ごとに:
  (a) δ_R の部分の一致: この run の submission_delta.csv (P1 のセルが move した δ_R の submission) と参照の submission.csv を分子ごとに比べる。
      線 (smoke の前に決めた): 分子の集合が同じ・1 位の違う分子 ≤ 2% (GPU の forward の揺れ、PROP-145 の 143 対 143 系の揺れ ~1%)。list の違いは記述
  (b) P1 の作り直し: p149/p1_in.parquet に src/casmi/popprobe.py を当て、印・C の表に無い分子は [He]、他は stereo を除いて重複を除いた list を作り、
      submission.csv と分子ごとに metric の key の並びで比べる (手元の rdkit 2026.3.3 で両側を key にする。NB は 2025.3.6 なので SMILES の文字列の一致は記述)。
      線: key の並びの違う分子 0
  (c) 規則の置き直しの材料 (mm2a のみ、記述): NB の印の率・pop の欠けの率 (行) を手元の feat_r (data/processed/p136/feat_r/<区画>) と並べ、
      分子ごとの印の一致の率と、(molecule_id, mkey) で突き合わせた pop の一致の率。差が 2 pt 以上なら resim_needed (規則どおり模擬を回し直して線を置き直し、
      LB の前に登録する。この script は止めない)
  (d) mm2a の正解での P1 の MRR@25 と δ_R (submission_delta.csv) の MRR@25、手元の比 r_local = P1 / δ_R (記述)。[He] の key が None でなく正解に一致しないこと
  (e) 公式の受け付けの条件 (casmi.metric.validate_submission) を submission.csv に
→ experiments/evidence/p149-smoke/smoke_final.json (集計だけ、分子 id は書かない)
  (f) F1 版 (2026-11-15) で足した: 線 r2 (submission-p149-rule-r2) は版 1 の smoke の NB の率 (印・pop の欠け) を写した模擬で置いた。
      置く位置が替わっても上流 (A・C の表) は同じなので、この run の率を版 1 の smoke の率と並べ、差が 2 pt 以上なら resim_needed_vs_r2 (規則どおり
      回し直して線を置き直し、LB の前に登録する。この script は止めない)。feat_r との差 (c) は記述として残す
  (g) この run の P1 の入力 (p1_in.parquet) から作った list が版 1 の smoke の submission.csv と同じ分子の割合 (記述、上流の揺れの量)
使い方: smoke_final.py <smoke の dir> '<{"mm2a_0": comp, ...} の json>'   (F1 版は P149_EV=p149-smoke2)
"""
import json, os, re, sys

import numpy as np
import pandas as pd
from rdkit import Chem

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from casmi import metric as M  # noqa: E402
from casmi import popprobe  # noqa: E402

PR = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed')
EV = os.path.join(ROOT, 'experiments/evidence', os.environ.get('P149_EV', 'p149-smoke'))   # F1 版は P149_EV=p149-smoke2
V1 = os.path.join(PR, 'p149/smoke')   # 版 1 の smoke (線 r2 の模擬に写した NB の率の出どころ)
REF = os.path.join(PR, 'p136/smoke_d')
TOP1_LINE = 0.02
STEREO = re.compile(r'[@/\\]')


def wk(d, l):
    return os.path.join(d, l, 'kroot/kaggle/working')


def lists(p):
    S = pd.read_csv(p)
    return {str(m): [x for x in str(s).split(';') if x] for m, s in zip(S.molecule_id, S.smiles.fillna(''))}


def destereo(s):   # NB の cell 52 の _destereo と同じ式
    m = Chem.MolFromSmiles(s)
    if m is None:
        return None if STEREO.search(s) else s
    Chem.RemoveStereochemistry(m)
    return Chem.MolToSmiles(m)


def delta_match(sm, l):
    a, b = lists(os.path.join(wk(sm, l), 'submission_delta.csv')), lists(os.path.join(wk(REF, l), 'submission.csv'))
    ms = sorted(set(a) & set(b))
    t1 = sum(1 for m in ms if a[m][:1] != b[m][:1])
    out = dict(mols=len(ms), same_mol_set=set(a) == set(b), top1_diff=t1, top1_diff_frac=t1 / max(len(ms), 1),
               list_diff=sum(1 for m in ms if a[m] != b[m]))
    out['pass_'] = bool(out['same_mol_set'] and out['top1_diff_frac'] <= TOP1_LINE)
    return out


def rebuild(sm, l):
    I = pd.read_parquet(os.path.join(wk(sm, l), 'p149/p1_in.parquet'))
    I['molecule_id'] = I.molecule_id.astype(str)
    o = popprobe.order(I)
    sub = lists(os.path.join(wk(sm, l), 'submission.csv'))
    n_key_diff = n_str_diff = 0
    for m, got in sub.items():
        if m not in o or o[m][0]:
            want = [popprobe.HE]
        else:
            seen, want = set(), []
            for i in o[m][1]:
                y = destereo(str(I.smiles.values[i]))
                if y is None or y in seen:
                    continue
                seen.add(y); want.append(y)
            want = want[:25] or [popprobe.HE]
        n_str_diff += int(want != got)
        n_key_diff += int([M.official_key(x) for x in want] != [M.official_key(x) for x in got])
    n_flag = sum(1 for v in o.values() if v[0])
    return dict(mols=len(sub), mols_A=len(o), n_flag=n_flag, flag_frac_A=n_flag / max(len(o), 1), rows_A=int(len(I)),
                pop_na_rows=float(pd.to_numeric(I['pop'], errors='coerce').isna().mean()), key_diff=n_key_diff, str_diff=n_str_diff,
                he_mols=sum(1 for v in sub.values() if v == [popprobe.HE]), pass_=n_key_diff == 0), I, o


def rule_inputs(I, o, l):
    F = pd.read_parquet(os.path.join(PR, 'p136/feat_r', f'{l}.parquet'), columns=['molecule_id', 'key', 'mkey', 'pop', 'lib'])
    F['molecule_id'] = F.molecule_id.astype(str)
    of = popprobe.order(F)
    ms = sorted(set(o) & set(of))
    fl_nb = np.array([o[m][0] for m in ms]); fl_f = np.array([of[m][0] for m in ms])
    a_ = I.dropna(subset=['mkey']).drop_duplicates(['molecule_id', 'mkey'])
    f_ = F.dropna(subset=['mkey']).drop_duplicates(['molecule_id', 'mkey'])
    J = a_[['molecule_id', 'mkey', 'pop']].merge(f_[['molecule_id', 'mkey', 'pop']], on=['molecule_id', 'mkey'], suffixes=('_nb', '_f'))
    x = pd.to_numeric(J.pop_nb, errors='coerce').values.astype(np.float16).astype(float)
    y = pd.to_numeric(J.pop_f, errors='coerce').values.astype(np.float16).astype(float)
    eq = (np.isnan(x) & np.isnan(y)) | (np.abs(np.nan_to_num(x, nan=-1) - np.nan_to_num(y, nan=-2)) < 1e-6)
    out = dict(mols_shared=len(ms), flag_frac_nb=float(fl_nb.mean()), flag_frac_feat_r=float(fl_f.mean()),
               flag_diff_pt=float(100 * (fl_nb.mean() - fl_f.mean())), flag_agree=float((fl_nb == fl_f).mean()),
               pop_na_rows_nb=float(pd.to_numeric(I['pop'], errors='coerce').isna().mean()), pop_na_rows_feat_r=float(F['pop'].isna().mean()),
               rows_nb=int(len(I)), rows_feat_r=int(len(F)), mkey_shared=int(len(J)), pop_eq_shared=float(eq.mean()) if len(J) else None)
    out['pop_na_diff_pt'] = 100 * (out['pop_na_rows_nb'] - out['pop_na_rows_feat_r'])
    out['resim_needed'] = bool(abs(out['flag_diff_pt']) >= 2.0 or abs(out['pop_na_diff_pt']) >= 2.0)
    return out


def mrr(sub, truth):
    rk = []
    for m, keys in truth.items():
        rk.append(M.rank_of_truth(sub.get(m, [])[:25], keys))
    return M.score_ranks(rk)


def main():
    sm, comps = sys.argv[1], json.loads(sys.argv[2])
    lanes = sorted(x for x in os.listdir(sm) if os.path.isfile(os.path.join(sm, x, 'run.json')) and x != 'fault')
    he_key = M.official_key(popprobe.HE)
    res = dict(prop='PROP-149', id='p149-smoke', stage='提出 NB の smoke の最後 (δ_R の部分の一致・P1 の作り直し・規則の材料・mm2a の MRR)',
               smoke=sm, ref=REF, top1_line=TOP1_LINE, he_key=he_key, lanes={})
    assert he_key, '[He] の key が None'
    for l in lanes:
        rec = dict(health=json.load(open(os.path.join(wk(sm, l), 'p149_health.json'))))
        rec['delta_vs_ref'] = delta_match(sm, l)
        rec['rebuild'], I, o = rebuild(sm, l)
        sub = lists(os.path.join(wk(sm, l), 'submission.csv'))
        S = pd.read_csv(os.path.join(wk(sm, l), 'submission.csv'))
        rec['validate'] = M.validate_submission(S, set(S.molecule_id))[:5]
        if l in comps:
            rec['rule_inputs'] = rule_inputs(I, o, l)
            T = pd.read_parquet(os.path.join(comps[l], 'truth.parquet'))
            truth = {str(m): {M.metric_key(s)} - {None} for m, s in zip(T.molecule_id, T.smiles)}
            assert all(truth.values()), '正解の key が作れない分子がある'
            assert not any(he_key in v for v in truth.values()), '[He] が正解に一致する'
            d = lists(os.path.join(wk(sm, l), 'submission_delta.csv'))
            p1, dr = mrr(sub, truth), mrr(d, truth)
            # 手元の模擬の同じ量 (feat_r の y で popprobe.rr)
            F = pd.read_parquet(os.path.join(PR, 'p136/feat_r', f'{l}.parquet'), columns=['molecule_id', 'key', 'mkey', 'pop', 'lib', 'y'])
            F['molecule_id'] = F.molecule_id.astype(str)
            rr_f = popprobe.rr(F)
            rec['mrr'] = dict(p1=p1, delta=dr, r_local=p1['mrr25'] / dr['mrr25'] if dr['mrr25'] else None,
                              p1_feat_r=float(np.mean([rr_f.get(m, 0.0) for m in truth])))
        if os.path.exists(os.path.join(wk(V1, l), 'p149_health.json')) and os.path.realpath(sm) != os.path.realpath(V1):
            h1 = json.load(open(os.path.join(wk(V1, l), 'p149_health.json'))); h = rec['health']
            d_flag = 100 * ((h.get('flag_frac_A') or 0) - (h1.get('flag_frac_A') or 0))
            d_pna = 100 * ((h.get('pop_na_rows') or 0) - (h1.get('pop_na_rows') or 0))
            s1, s2 = lists(os.path.join(wk(V1, l), 'submission.csv')), sub
            ms = sorted(set(s1) & set(s2))
            rec['vs_v1'] = dict(flag_frac_A=(h1.get('flag_frac_A'), h.get('flag_frac_A')), flag_diff_pt=d_flag,
                                pop_na_rows=(h1.get('pop_na_rows'), h.get('pop_na_rows')), pop_na_diff_pt=d_pna,
                                same_list_frac=sum(1 for m in ms if s1[m] == s2[m]) / max(len(ms), 1), mols=len(ms),
                                resim_needed_vs_r2=bool(l in comps and (abs(d_flag) >= 2.0 or abs(d_pna) >= 2.0)))
        res['lanes'][l] = rec
        print('[p149 smoke_final]', l, json.dumps({k: v for k, v in rec.items() if k != 'health'}, default=str)[:1500], flush=True)
    res['pass_'] = dict(delta_vs_ref=all(r['delta_vs_ref']['pass_'] for r in res['lanes'].values()),
                        rebuild=all(r['rebuild']['pass_'] for r in res['lanes'].values()),
                        validate=all(not r['validate'] for r in res['lanes'].values()))
    res['resim_needed'] = any(r.get('rule_inputs', {}).get('resim_needed') for r in res['lanes'].values())   # 対 feat_r (版 1 の規則、記述)
    res['resim_needed_vs_r2'] = any(r.get('vs_v1', {}).get('resim_needed_vs_r2') for r in res['lanes'].values())   # 対 版 1 の NB (F1 版の規則)
    os.makedirs(EV, exist_ok=True)
    json.dump(res, open(os.path.join(EV, 'smoke_final.json'), 'w'), indent=1, ensure_ascii=False, default=str)
    print('[p149 smoke_final]', json.dumps(res['pass_']), 'resim_needed (対 feat_r)', res['resim_needed'], 'resim_needed_vs_r2', res.get('resim_needed_vs_r2'), flush=True)
    assert all(res['pass_'].values()), res['pass_']


if __name__ == '__main__':
    main()
