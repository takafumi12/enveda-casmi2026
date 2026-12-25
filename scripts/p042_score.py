"""PROP-042 gate の採点: p042_parts.py の変種を外部 panel の正解で採点し、配線検査 (W1-W4)・読み (§2.2)・提出の形 (§3.1) を出す。

採点は p033_score.py と同じ (stereo 除去 + metric key で重複除去・25 本、25 位の外は 26 位、ΔMRR の CI = paired_delta_ci 2,000 回、
符号検定は両側)。読み方は PROP-042 §2.2 (p042-gate-prereg で固定):
  害 = CI 上端 < 0 かつ 上+下 ≥ 8 かつ 符号検定 p < 0.05 (効くは逆向き)、それ以外は読めない
  落とす = どちらかの panel で害、かつ もう片方が「効く」でない (p4 型の割れは落とさない)
usage: scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p042_score.py \
         --run e180_all1572=data/processed/p042/local/e180_400,data/processed/p042/local/e180_rest1172 \
         --run mb116=data/processed/p042/local/mb116 --out experiments/evidence/p042-gate/
"""
import argparse, json, os, sys
import numpy as np, pandas as pd
from scipy.stats import binomtest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'src'))
from casmi.metric import dedupe_candidates, metric_key, paired_delta_ci, rdkit_version_ok

TOGGLES = ['q1', 'q2', 'q1q2', 'pc']
JUDGED = {'e180_all1572': ['q1', 'q2', 'q1q2'], 'mb116': ['q2', 'q1q2']}     # MB116 の q1 は構造上 0 分子で検定しない (§2.2)
P033_REF = {'mb116': 'data/processed/p033/local/parts_mb116_bud/kroot/kaggle/working/p033_variants.parquet',
            'e180_all1572': 'data/processed/p033/local/e180_all1572_variants.parquet'}
W3_TOL = {'mb116': dict(frac=1.0, dmrr=0.0), 'e180_all1572': dict(frac=0.99, dmrr=0.002)}   # p042-gate-prereg で固定
WK = 'kroot/kaggle/working'


def reading(lo, hi, up, down, ps):
    sig = (lo > 0 or hi < 0) and up + down >= 8 and ps < 0.05
    return ('効く' if lo > 0 else '害') if sig else '読めない'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', action='append', required=True, help='panel=work[,work...]')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    assert rdkit_version_ok()
    os.makedirs(a.out, exist_ok=True)
    kc = {}

    def keys_of(s):
        out = []
        for g in dedupe_candidates([x for x in str(s).split(';') if x and x != 'CCO'], 25):
            if g not in kc:
                kc[g] = metric_key(g)
            out.append(kc[g])
        return out

    rows, wires, summ, judged = [], {}, {}, {}
    for spec in a.run:
        panel, works = spec.split('=')
        panel, refp = (panel.split(':') + [panel])[:2]          # smoke 用: mb_smoke:mb116 = mb116 の参照・閾値で読む
        works = [os.path.join(ROOT, w, WK) if not w.endswith('working') else w for w in works.split(',')]
        df = pd.concat([pd.read_parquet(os.path.join(w, 'p042_variants.parquet')) for w in works])
        dg = pd.concat([pd.read_parquet(os.path.join(w, 'p042_diag.parquet')) for w in works])
        metas = [json.load(open(os.path.join(w, 'p042_parts_meta.json'))) for w in works]
        tdir = os.path.join(ROOT, 'data/processed/p033/panels', panel)
        tdir = tdir if os.path.exists(tdir) else os.path.join(ROOT, 'data/processed/p042/panels', panel)
        truth = pd.read_parquet(os.path.join(tdir, 'truth.parquet'))
        tk = dict(zip(truth.molecule_id, truth.key))
        df = df[df.molecule_id.isin(tk)]
        mids = sorted(tk)
        assert df.groupby('variant').molecule_id.nunique().eq(len(mids)).all(), '変種の分子数が正解と合わない'
        L = {v: dict(zip(g.molecule_id, map(keys_of, g.smiles))) for v, g in df.groupby('variant')}
        S = {v: dict(zip(g.molecule_id, g.smiles)) for v, g in df.groupby('variant')}
        R = {v: {m: (l[m].index(tk[m]) + 1) if tk[m] in l[m] else 26 for m in mids} for v, l in L.items()}
        rr = {v: np.array([1.0 / R[v][m] if R[v][m] <= 25 else 0.0 for m in mids]) for v in R}
        summ[panel] = {v: dict(mrr25=float(rr[v].mean()), hit1=float(np.mean([R[v][m] == 1 for m in mids]))) for v in R}
        w = {}
        for base in ('A+p4', 'A'):
            d = dg[dg.base == base].set_index('molecule_id').reindex(mids)
            has_gl, ice_dict = d.has_gl.astype(bool).values, d.ice_dict.astype(bool).values
            diff = {t: np.array([L[f'{base}+{t}'][m] != L[base][m] for m in mids]) for t in TOGGLES}
            w[base] = dict(
                W1_q1_changed_with_gl=int((diff['q1'] & has_gl).sum()),
                W2_q2_changed_outside_gl_and_ice=int((diff['q2'] & ~(has_gl & ice_dict)).sum()),
                W4_q1_eligible=int(d.q1_eligible_80.sum()), q1_eligible_40=int(d.q1_eligible_40.sum()),
                q1_changed=int(diff['q1'].sum()), q2_changed=int(diff['q2'].sum()), q1q2_changed=int(diff['q1q2'].sum()),
                pc_changed=int(diff['pc'].sum()),
                n_gl=int(has_gl.sum()), n_no_gl=int((~has_gl).sum()), n_gl_but_no_ice_dict=int((has_gl & ~ice_dict).sum()),
                n_fused40_lt25=int((d.fused_len_40 < 25).sum()), n_fused80_gt40=int((d.fused_len_80 > 40).sum()))
            # R6: q2 で変わった分子を「41-80 位の候補が最終 25 位以内に入った」と「入らずに順が変わった」に分ける
            inflow = 0
            for i, m in enumerate(mids):
                if diff['q2'][i]:
                    deep = set(str(d.fused80_smiles.iloc[i]).split(';')[40:])
                    inflow += int(bool(deep & set(str(S[f'{base}+q2'][m]).split(';')[:25])))
            w[base].update(q2_inflow_41_80=inflow, q2_reorder_only=int(diff['q2'].sum()) - inflow)
            for t in TOGGLES:
                for layer, mask in (('all', np.ones(len(mids), bool)), ('gl', has_gl), ('no_gl', ~has_gl)):
                    idx = np.where(mask)[0]
                    if len(idx) == 0:
                        continue
                    a0, a1 = rr[base][idx], rr[f'{base}+{t}'][idx]
                    up = int(sum(R[f'{base}+{t}'][mids[i]] < R[base][mids[i]] for i in idx))
                    down = int(sum(R[f'{base}+{t}'][mids[i]] > R[base][mids[i]] for i in idx))
                    dm, (lo, hi) = paired_delta_ci(a0, a1) if len(idx) > 1 else (float((a1 - a0).mean()), (0.0, 0.0))
                    ps = float(binomtest(up, up + down).pvalue) if up + down else 1.0
                    dd = a1 - a0
                    rows.append(dict(panel=panel, base=base, toggle=t, layer=layer, n_mol=len(idx), touched=int(diff[t][idx].sum()),
                                     truth_up=up, truth_down=down, d_mrr=dm, ci_lo=lo, ci_hi=hi, sign_p=ps,
                                     reading=reading(lo, hi, up, down, ps), sd_d=float(dd.std(ddof=1)) if len(idx) > 1 else 0.0))
        # W3: 「なし」の変種が PROP-033 の同じ arm と一致 (A = b421_real、A+p4 = A+p4)
        ref = pd.read_parquet(os.path.join(ROOT, P033_REF[refp]))
        ref = ref[ref.molecule_id.isin(tk)]
        w3 = {}
        for mine, theirs in (('A', 'b421_real'), ('A+p4', 'A+p4')):
            g = ref[ref.variant == theirs]
            lt = dict(zip(g.molecule_id, map(keys_of, g.smiles)))
            same = np.mean([lt[m] == L[mine][m] for m in mids])
            rt = np.array([1.0 / (lt[m].index(tk[m]) + 1) if tk[m] in lt[m] else 0.0 for m in mids])
            dmrr = float(rr[mine].mean() - rt.mean())
            tol = W3_TOL[refp]
            w3[mine] = dict(vs=theirs, frac_identical=float(same), d_mrr=dmrr, ok=bool(same >= tol['frac'] and abs(dmrr) <= tol['dmrr']))
        w['W3'] = w3
        w['n_fail_cell19'] = {k: v['n_fail'] for m in metas for k, v in m.items() if isinstance(v, dict) and 'n_fail' in v}
        w['real_check'] = [m['_run']['real_check'] for m in metas]
        # 提出 NB の健全性セルが数えた「① が効きうる分子」= 診断の W4 (A+p4) と一致するか
        w['nb_health'] = [m.get('p042_health') for m in metas]
        w['nb_health_matches_W4'] = sum(h['q1_eligible'] for h in w['nb_health'] if h) == w['A+p4']['W4_q1_eligible']
        wires[panel] = w
        judged[panel] = JUDGED[refp]
    tab = pd.DataFrame(rows)
    tab.to_csv(os.path.join(a.out, 'gate_table.csv'), index=False)
    # 配線の合否
    wire_ok = all(w['A+p4']['W1_q1_changed_with_gl'] == 0 and w['A+p4']['W2_q2_changed_outside_gl_and_ice'] == 0
                  and w['A']['W1_q1_changed_with_gl'] == 0 and w['A']['W2_q2_changed_outside_gl_and_ice'] == 0
                  and all(x['ok'] for x in w['W3'].values()) and all(v == 0 for v in w['n_fail_cell19'].values()) and w['nb_health_matches_W4']
                  for w in wires.values())
    wire_ok = wire_ok and wires.get('e180_all1572', {}).get('A+p4', {}).get('W4_q1_eligible', 0) > 0
    # 読み → 落とす部品 (受け手 = A+p4、全分子の層)
    rd = {(r.panel, r.toggle): r.reading for r in tab[(tab.base == 'A+p4') & (tab.layer == 'all')].itertuples()}
    drop = {}
    for t in ('q1', 'q2', 'q1q2'):
        rs = [rd[(p, t)] for p in judged if t in judged[p]]
        drop[t] = ('害' in rs) and ('効く' not in rs)
    if not wire_ok:
        decision = 'invalid (配線)'
    elif drop['q1q2']:
        decision = '出さない (q1q2 が落とす)'
    elif drop['q2']:
        decision = '出さない (q2 が落とす、q1 は単独で測れない)'
    elif drop['q1']:
        decision = 'q2 だけを出す'
    else:
        decision = '束 (q1q2) を出す'
    pc = {p: rd.get((p, 'pc')) for p in judged}
    pc_sensitive = any(v == '害' for v in pc.values())
    # LB の偽採用率用: 分子ごとの差 (q1q2 − なし、A+p4) の SD → paired SE (n_public 100 / 400)
    se = {}
    for p in judged:
        r = tab[(tab.panel == p) & (tab.base == 'A+p4') & (tab.toggle == 'q1q2') & (tab.layer == 'all')].iloc[0]
        se[p] = dict(sd_d=r.sd_d, touched_frac=r.touched / r.n_mol, se_n100=r.sd_d / 10, se_n400=r.sd_d / 20)
    out = dict(wires=wires, wire_ok=bool(wire_ok), readings={f'{p}:{t}': v for (p, t), v in rd.items()}, drop=drop, decision=decision,
               pc_readings=pc, pc_sensitive=pc_sensitive, paired_se=se, summary=summ)
    json.dump(out, open(os.path.join(a.out, 'gate_summary.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    pd.set_option('display.width', 220)
    print(tab[tab.layer != 'x'].to_string(index=False, float_format=lambda x: f'{x:+.4f}'))
    print(json.dumps({k: out[k] for k in ('wire_ok', 'drop', 'decision', 'pc_readings', 'pc_sensitive', 'paired_se')}, ensure_ascii=False, default=float, indent=1))
    print(json.dumps(wires, ensure_ascii=False, default=float, indent=1))


if __name__ == '__main__':
    main()
