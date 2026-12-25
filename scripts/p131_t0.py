"""PROP-131 起案の t0: δ の NB の時間の内訳 (保存物の数え直し) と、削る候補ごとの T の見積り。

  cells : PROP-128 の smoke (手元 RTX 3090、NB p128g/p128d) の run.json のセルごとの秒を lane で並べ、段 (v5 の本体・v5 の混ぜる段・A・e1 の注入・足し・C) に振り分ける
  T     : PROP-125 W4 + PROP-128 R4 の式 (p128_webcheck.w4) を項に分解し、候補 (案 1〜4) ごとに何 h 空くかを lane で計算する
  bench : (--bench) e1 の注入の 1 候補の経路 (standardize → score_key → mol_props → raw_fingerprint → fragments_for_smiles) を
          jnp_c1・e180_400 の集合の SMILES の標本で CPU 1 コアで時間を測る (.venv_fwd = rdkit 2025.3.6、NB と同じ版)
入力 (読むだけ): data/processed/p128/smoke/<lane>/{run.json, kroot/kaggle/working/*_health.json, .../p128/ctab.parquet}、
  experiments/evidence/p125-c0/time/t_est.json、PROP-128 の webcheck_d.json の W4 の値 (下の W4D に写し、数を照合する)
出力: experiments/evidence/p131-t0/{cells.json, t_terms.json, bench.json} (数だけ、分子ごとの表は書かない)
usage: scripts/run_limited.sh --cores 1 .venv_fwd/bin/python scripts/p131_t0.py [--bench N]
"""
import argparse, json, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
WT = HERE.parent
P = (WT / 'data').resolve() / 'processed'
SM = P / 'p128/smoke'
EV = WT / 'experiments/evidence/p131-t0'
LANES = ['e180_400', 'jnp_c1', 'rest_0', 'rest_1', 'rest_2']
N_HID = 400
HID_V5_H = 4.5
# PROP-128 R4 (webcheck_d.json W4、11-04) の係数。数は下で webcheck_d.json の写しと照合する
W4D = dict(k_e1=3.222, k_cpu=1.859, r_e1_web=1.714, t4_ICE_add=2.0737793851717905, t4_GL_add=1.3805567095970086,
           t4_ICE=3.2219147758716105, t4_GL=1.9095022624434388, t4_GL2=1.6513317191283292,
           T_h={'e180_400': 6.325, 'jnp_c1': 8.891, 'rest_0': 6.358, 'rest_1': 6.589, 'rest_2': 6.435})

# 段: run.json の code セルの見出し (head = 1 行目の先頭 100 字) → (段, 説明)。番号は run ごとに見出しから引く
# (p128g の 45 code では 4・5・8・9・10・12・15・16・24・25・26・27・32・35・37・38・39。PROP-129 の 48 code では後ろへずれる)
STAGE_HEADS = [
    ('V17_PATCH = ', 'v5 本体', 'PubChem の list (Q の logits + pc_runner)'),
    ('# Our engine (two-ranker + BIO + AFIX)', 'v5 本体', 'engine 2 (子プロセス) + RRF'),
    ("# v1 engine code (the 0.358 model's engine)", 'v5 本体', 'engine 1 の準備'),
    ('# v1 engine exactly as in v3.6', 'v5 本体', 'engine 1 の準備 (V1FE)'),
    ('# all molecules -> base lists', 'v5 本体', 'engine 1 の base list'),
    ('# [PROP-121] A (H′) の表と α_d の list 変換', 'A', 'A (H′) の表と α_d の list 変換 (4 worker の子)'),
    ('# [PROP-128] δ の e1 の注入', 'e1 の注入', 'PROP-128 の e1 の注入'),
    ('# --- CLAW FIX', 'v5 の混ぜる段', 'ICE・GL・N1 を v5 の list に (c15 の並べ替え)'),
    ('# [PROP-060 追加: fraggap', 'v5 の混ぜる段', 'fraggap (MetFrag-lite)'),
    ('# [PROP-042 置換: cell 19', 'v5 の混ぜる段', 'FUSE_N 80 (metric_identity の RRF) + GL/ICE の並べ替え'),
    ('# [PROP-042 追加] ①', 'v5 の混ぜる段', 'PROP-042 の健全性 (再計算)'),
    ('# [PROP-059 追加] metric-identity fusion の健全性', 'v5 の混ぜる段', 'PROP-059 の健全性 (fuse2 の旧と新を全分子で再計算)'),
    ('# [PROP-062 追加 (採点経路)] 式をまたぐ GLACIER', 'v5 の混ぜる段', '式をまたぐ GLACIER (GL2・XF)'),
    ('# [PROP-068 追加 (採点経路)] rank2', 'v5 の混ぜる段', 'rank2'),
    ('# [PROP-125] 集合の全候補へ GL・ICE・frag', '足し', 'A の集合の全候補へ GL・ICE・frag を足す (準備の key を含む)'),
    ('# [PROP-125] C の表と 2 腕の list', 'C', 'C の表と PROP-125 の 2 腕の list'),
    ('# [PROP-128] δ のまとめた C と守り', 'C', 'δ のまとめた C と守り'),
]
# 番号で引く個別のセル (名前 → 見出し)。smoke_t の V5_CELLS も同じ表から引く
HEAD_OF = dict(e1='# [PROP-128] δ の e1 の注入', a='# [PROP-121] A (H′) の表と α_d の list 変換', add='# [PROP-125] 集合の全候補へ GL・ICE・frag',
               m37='# [PROP-059 追加] metric-identity fusion の健全性', m35='# [PROP-042 置換: cell 19', claw='# --- CLAW FIX',
               base='# all molecules -> base lists')
HEAD_CHECK = tuple(HEAD_OF.values())   # 旧の HEAD_CHECK (番号 → 見出し) の見出しの側。どの run にも 1 つずつ在ること


def heads_of(cs):
    """run.json の cells → 見出しの列 (i が 0 からの連番であることを確かめる)"""
    assert [c['i'] for c in cs] == list(range(len(cs))), ('run.json の cells の i が連番でない', [c['i'] for c in cs][:5])
    return [c['head'] for c in cs]


def code_ix(heads, h):
    """見出しの列から head が h で始まるセルを 1 つだけ探して番号を返す (0 個・2 個以上は落とす)"""
    ks = [k for k, x in enumerate(heads) if x.startswith(h)]
    assert len(ks) == 1, ('見出しのセルが 1 つでない', h, ks)
    return ks[0]


def stage_map(heads):
    """{番号: (段, 説明)} を見出しから。HEAD_CHECK の見出しが 1 つずつ在ることも確かめる"""
    for h in HEAD_CHECK:
        code_ix(heads, h)
    return {code_ix(heads, h): (st, d) for h, st, d in STAGE_HEADS}


def jl(p):
    return json.load(open(p))


def cells():
    out = {}
    for L in LANES + ['mb32', 'visible_d']:
        r = jl(SM / L / 'run.json')
        cs = r['cells']
        stg = stage_map(heads_of(cs))
        by = {}
        for c in cs:
            st = stg.get(c['i'], ('他', ''))[0]
            by[st] = by.get(st, 0.0) + float(c['secs'])
        out[L] = dict(nb=Path(r['nb']).name, total=round(sum(float(c['secs']) for c in cs), 1),
                      per_cell={c['i']: float(c['secs']) for c in cs if float(c['secs']) >= 1.0}, by_stage={k: round(v, 1) for k, v in by.items()})
    assert out['jnp_c1']['total'] > 0 and all(v['total'] > 0 for v in out.values()), '秒が 0 (読み込みの失敗)'
    return out


def t_terms(C):
    te = jl(WT / 'experiments/evidence/p125-c0/time/t_est.json')
    res = {}
    for L in LANES:
        w = SM / L / 'kroot/kaggle/working'
        h5, h8 = jl(w / 'p125_health.json'), jl(w / 'p128_health.json')
        n = int(h5['n_te']); sc = N_HID / n
        tl = te['lanes'][L]
        k_tp = 1.859   # Web の時間の pass (p128 W4 の k_tp = k_cpu_used)
        v5_h = HID_V5_H * tl['ratio']
        a_h = tl['T_A'] * (N_HID / tl['n_mol']) * k_tp / 3600
        a = h5['add']
        prep = max(0.0, float(h5['secs_add']) - sum(float(a['secs'][k]) for k in ('ice', 'gl', 'frag')))
        cpu = (prep + a['secs']['frag'] + h5['secs_c'] + h5.get('secs_dup', 0) + h5.get('secs_health', 0)) * sc * W4D['k_cpu'] / 3600
        ice_add = h5['sim_secs']['ICE_add'] * sc * W4D['t4_ICE_add'] / 3600
        gl_add = h5['sim_secs']['GL_add'] * sc * W4D['t4_GL_add'] / 3600
        e1 = float(h8['secs_e1']) * sc * W4D['k_e1'] / 3600
        c128 = float(h8['secs_c128']) * sc * W4D['k_cpu'] / 3600
        T = v5_h + a_h + cpu + ice_add + gl_add + e1 + c128
        assert abs(T - W4D['T_h'][L]) < 0.01, ('PROP-128 W4 の T と合わない', L, T, W4D['T_h'][L])
        # v5 の部分の局所の秒 → hidden の h の換算 (同じ lane の T_v5 の比、PROP-121 の式)
        tv5 = tl['T_v5'] if tl.get('T_v5') else te['lanes']['e180_400']['T_v5']   # rest は e180 の比を借りる (t_est と同じ)
        per_v5s = HID_V5_H / tv5
        pc = C[L]['per_cell']
        hd = heads_of(jl(SM / L / 'run.json')['cells'])
        stg = stage_map(hd)
        ix27, ix10 = code_ix(hd, HEAD_OF['m37']), code_ix(hd, HEAD_OF['base'])
        mix_s = sum(pc.get(i, 0.0) for i, (st, _) in stg.items() if st == 'v5 の混ぜる段')
        hs = h5['sim_secs']
        v5_glice_s = hs['ICE'] + hs['GL'] + hs['GL2']
        # 案 2+3: v5 の混ぜる段を外し、GL/ICE は A の集合に 1 回で (v5 が付けていた集合の行を足しの側で計算し直す)
        need_ice, need_gl = a['need']['ice']['cands'], a['need']['gl']['cands']
        c125 = None
        for line in (SM / L / 'run.log').read_text(errors='replace').splitlines():
            if line.startswith('[p125] C {'):
                c125 = json.loads(line[len('[p125] C '):])
        assert c125 is not None, ('[p125] C の行が log に無い', L)
        app_ice, app_gl = c125['cov']['ice_app_rows'], c125['cov']['gl_app_rows']
        v5cov_ice, v5cov_gl = app_ice - need_ice, app_gl - need_gl
        rate_ice = need_ice / hs['ICE_add']; rate_gl = need_gl / hs['GL_add']
        extra23 = (v5cov_ice / rate_ice * W4D['t4_ICE_add'] + v5cov_gl / rate_gl * W4D['t4_GL_add']) * sc / 3600
        save23 = mix_s * per_v5s
        # 案 3 だけ (v5 の混ぜる段は残し、GL/ICE を A の集合 ∪ v5 の候補に 1 回で): v5 の点の行のうち集合の外の分は残るので、空くのは呼び出し 1 回分の固定費だけ
        waste_ice, waste_gl = tl['pts']['ICE'] * (n / tl['n_mol']) - v5cov_ice, tl['pts']['GL'] * (n / tl['n_mol']) - v5cov_gl
        # e1 の注入: k を k_cpu にした場合 (注入が CPU の律速のとき) と Web の実測比
        e1_kcpu = float(h8['secs_e1']) * sc * W4D['k_cpu'] / 3600
        e1_kweb = float(h8['secs_e1']) * sc * W4D['r_e1_web'] / 3600
        e1rec = h8['e1']
        res[L] = dict(
            T_h=round(T, 3),
            terms_h=dict(v5=round(v5_h, 3), A=round(a_h, 3), add_cpu=round(cpu, 3), ICE_add=round(ice_add, 3), GL_add=round(gl_add, 3),
                         e1=round(e1, 3), c128=round(c128, 4)),
            add_prep_local_s=round(prep, 1), secs_c_local=h5['secs_c'],
            v5_local_s_per_hidden_h=round(per_v5s * 3600, 3),
            v5_mix_local_s=round(mix_s, 1), v5_mix_cells={i: pc.get(i, 0.0) for i, (st, _) in stg.items() if st == 'v5 の混ぜる段'},
            v5_glice_local_s=round(v5_glice_s, 1),
            p059_health_h=round(pc.get(ix27, 0.0) * per_v5s, 3),
            opt23=dict(save_v5_mix_h=round(save23, 3), extra_glice_h=round(extra23, 3), net_h=round(extra23 - save23, 3),
                       app_rows=dict(ice=app_ice, gl=app_gl), v5_covered=dict(ice=v5cov_ice, gl=v5cov_gl), need=dict(ice=need_ice, gl=need_gl),
                       v5_pts_outside_set=dict(ice=round(waste_ice), gl=round(waste_gl))),
            e1=dict(local_s=h8['secs_e1'], per_mol_s=round(float(h8['secs_e1']) / n, 2), per_cand_ms=round(1000 * float(h8['secs_e1']) / e1rec['stats']['cands'], 1),
                    cands_per_mol=round(e1rec['stats']['cands'] / n, 1), secs_max=e1rec['secs_max'], uniq=e1rec['stats']['uniq'],
                    h_k_e1=round(e1, 3), h_k_cpu=round(e1_kcpu, 3), h_k_web=round(e1_kweb, 3)),
            base_list_local_s=pc.get(ix10, 0.0))
    return res


def bench(nsamp):
    import numpy as np, pandas as pd
    code = (P / 'kaggle_assets/casmi26-p112-assets/casmi26-p103-assets/casmi26-v3-models/code').resolve()
    sys.path.insert(0, str(code))
    from casmi import chem, frag
    import rdkit
    out = dict(rdkit=rdkit.__version__, casmi=str(code), n=nsamp)
    from rdkit import Chem
    from rdkit.Chem.MolStandardize import rdMolStandardize
    _tc = rdMolStandardize.TautomerEnumerator()

    def mkey(smiles):   # NB の cell 35 の canonicalize_smiles_to_ik14 と同じ手順 (時間を測るだけの写し)
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                return None
            Chem.RemoveStereochemistry(mol)
            return Chem.MolToInchiKey(_tc.Canonicalize(mol))[:14]
        except (ValueError, RuntimeError, TypeError):
            return None
    for L in LANES + ['mb32']:
        D = pd.read_parquet(SM / L / 'kroot/kaggle/working/p128/ctab.parquet', columns=['molecule_id', 'smiles'])
        assert len(D) > 0
        S = D.smiles.drop_duplicates().sample(n=min(nsamp, D.smiles.nunique()), random_state=0).tolist()
        t = dict(standardize=0.0, score_key=0.0, mol_props=0.0, raw_fingerprint=0.0, fragments=0.0)
        tk, tm = [], 0.0
        frag.fragments_for_smiles('CCO')   # numba の JIT を外す
        for s in S:
            t0 = time.perf_counter(); std = chem.standardize_smiles(s) or chem.standardize_smiles(s, keep_charged=True); t1 = time.perf_counter()
            if std is None:
                continue
            k = chem.score_key(std); t2 = time.perf_counter()
            chem.mol_props(std); t3 = time.perf_counter()
            chem.raw_fingerprint(std); t4 = time.perf_counter()
            frag.fragments_for_smiles(std); t5 = time.perf_counter()
            mkey(s); tm += time.perf_counter() - t5
            t['standardize'] += t1 - t0; t['score_key'] += t2 - t1; t['mol_props'] += t3 - t2; t['raw_fingerprint'] += t4 - t3; t['fragments'] += t5 - t4
            tk.append(t2 - t1)
        tot = sum(t.values())
        tk = np.asarray(tk)
        out[L] = dict(n=len(S), n_set_rows=int(len(D)), n_set_uniq=int(D.smiles.nunique()), mkey_ms=round(1000 * tm / len(S), 2), ms_per_cand={k: round(1000 * v / len(S), 2) for k, v in t.items()}, ms_total=round(1000 * tot / len(S), 2),
                      frac={k: round(v / tot, 3) for k, v in t.items()},
                      score_key_ms_q=dict(p50=round(1000 * float(np.quantile(tk, 0.5)), 2), p90=round(1000 * float(np.quantile(tk, 0.9)), 2),
                                          p99=round(1000 * float(np.quantile(tk, 0.99)), 2), max=round(1000 * float(tk.max()), 1),
                                          top1pct_share=round(float(np.sort(tk)[-max(1, len(tk) // 100):].sum() / tk.sum()), 3)))
    return out


def forecast(T, B, eff=3.9, h25=(0.0, 0.25, 0.5), f25=0.8, n27=30):
    """案ごとの T の見込み [計算 + 仮]。設計レビュー B1・R4・R7 の反映 (11-04):
    eff = 4 worker の並列の実効 (手元の A の子の実測 3.96・Web の時間の pass 3.91 → 3.9)。h25・f25 = c25 の memo の当たり率と key の割合 (仮)。
    n27 = c27 (PROP-059 の健全性) の旧の fuse2 の全分子の比較を抜き取りに細くする分子の数 (案 1″)。
    strict = PROP-128 W4 をそのまま (v5 の項は t_est の定数の比 → v5 のセルを細くしても動かない、e1 のセル全体に k_e1)。
    v2 = T の規則 v2 (先回しに k_tp、v5 の項から改修したセルの手元の秒の差 × 4.5 h / T_v5 を引く)"""
    out = {}
    for L, v in T.items():
        b = B[L]
        h5 = jl(SM / L / 'kroot/kaggle/working/p125_health.json')
        n = int(h5['n_te']); sc = N_HID / n
        e1s = v['e1']['local_s']
        key_s = min(0.95 * e1s, v['e1']['uniq'] * b['ms_per_cand']['score_key'] / 1000)
        mk_s = min(v['add_prep_local_s'], b['n_set_uniq'] * b['mkey_ms'] / 1000)
        loop_s = e1s - key_s
        pool_s = (key_s + mk_s) / eff
        th = v['terms_h']
        add_new = th['add_cpu'] - mk_s * sc * W4D['k_cpu'] / 3600
        base = v['T_h'] - th['e1'] - th['add_cpu'] + add_new
        s1_v2 = base + (loop_s * W4D['k_e1'] + pool_s * W4D['k_cpu']) * sc / 3600
        s1_strict = base + (loop_s + pool_s) * W4D['k_e1'] * sc / 3600
        per = v['v5_local_s_per_hidden_h'] / 3600
        hd = heads_of(jl(SM / L / 'run.json')['cells'])
        c27, c25 = v['v5_mix_cells'][code_ix(hd, HEAD_OF['m37'])], v['v5_mix_cells'][code_ix(hd, HEAD_OF['m35'])]
        thin27 = c27 * max(0.0, 1 - n27 / n)
        s2_v2 = {str(h): round(s1_v2 - (thin27 + c25 * f25 * h) * per, 3) for h in h25}
        s2_kcpu = round(float(s2_v2['0.25']) - loop_s * (W4D['k_e1'] - W4D['k_cpu']) * sc / 3600, 3)
        o23_after = round(-(v['v5_mix_local_s'] - thin27 - c25 * f25 * 0.25) * per + v['opt23']['extra_glice_h'], 3)
        out[L] = dict(T_now=v['T_h'], key_frac_e1=round(key_s / e1s, 3), key_s=round(key_s, 1), mk_s=round(mk_s, 1), loop_s=round(loop_s, 1), pool_s=round(pool_s, 1),
                      S1_strict=round(s1_strict, 3), S1_v2=round(s1_v2, 3), S2_strict=round(s1_strict, 3), S2_v2=s2_v2,
                      c27_thin_h=round(thin27 * per, 3), S2_v2_loop_kcpu=s2_kcpu, opt23_alone=round(v['T_h'] + v['opt23']['net_h'], 3),
                      opt23_on_top_of_S2_v2=round(float(s2_v2['0.25']) + o23_after, 3), opt23_extra_after_S2_h=o23_after)
    out['_assume'] = dict(eff=eff, h25=list(h25), f25=f25, n27=n27,
                          note='S1 = e1 の score_key と足しの metric key を 4 worker で先回し。S2 = S1 + c27 の旧の fuse2 を n27 分子の抜き取りに (案 1″) + c25 の key の memo。'
                               'strict = PROP-128 W4 そのまま (v5 のセルの改修は見えない)、v2 = T の規則 v2。c10・c38 の memo の当たりは入れていない (上側の余地)')
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bench', type=int, default=0)
    a = ap.parse_args()
    EV.mkdir(parents=True, exist_ok=True)
    # W4D は PROP-128 の webcheck_d.json (branch prop/128) の写し。lane ごとの T が 0.01 h で一致することを t_terms で照合する
    C = cells()
    json.dump(C, open(EV / 'cells.json', 'w'), indent=1, ensure_ascii=False)
    T = t_terms(C)
    json.dump(T, open(EV / 't_terms.json', 'w'), indent=1, ensure_ascii=False)
    for L, v in T.items():
        print(L, v['T_h'], v['terms_h'], 'opt23', v['opt23']['net_h'], 'p059', v['p059_health_h'], 'e1', v['e1'])
    if a.bench:
        B = bench(a.bench)
        json.dump(B, open(EV / 'bench.json', 'w'), indent=1, ensure_ascii=False)
        print(json.dumps(B, ensure_ascii=False))
    if (EV / 'bench.json').exists():
        F = forecast(T, jl(EV / 'bench.json'))
        json.dump(F, open(EV / 'forecast.json', 'w'), indent=1, ensure_ascii=False)
        for L, v in F.items():
            print('forecast', L, v)


if __name__ == '__main__':
    main()
