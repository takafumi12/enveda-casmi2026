"""PROP-134 ① 監査と台帳の (c)(f)(g) の器 (読むだけの CPU の検査、学習しない)。3 本の script で分担する:
  audit_b.py --stage usage (.venv)  : (f) 過去の評価の組・練習問題の正解を casmi.metric の key で集め、構造ごとの使用履歴と、
                                      train の材料 (fold 0-4・NP_Score >= 0.48) の構造の属性 (層の材料・印・MSG・HOLDX の材料・使用) を書く
  audit_b_r95.py (.venv_fwd)        : (c) 写し (R95) を除いた独立な参照の数を集合ごとに数える (p133/b_r95.py と同じ関数・閾値)
  audit_b_msg.py (.venv_fwd)        : (g) MassSpecGym (GL/ICE の学習データ) との spectrum の重なり
  audit_b.py --stage msgprep (.venv): (g) の問いの表 (組・分子・key と train の行の問い) を書く
  audit_b.py --stage agg (.venv)    : 上の中間物を合わせて集計だけを experiments/evidence/p134-audit/b_counts.json に書く

usage の入力:
  split_v2 (groups・rows・excluded_rows・panels)・train_meta・p096 h_set と panels (h・j_alt・j_e180・j_np)・p114 member (9 lane)・
  p033 panels (mb116・e180_all1572)・p110 panels (mm2a・mm2a_tims300・mm2a_qtof300・idt30・idt_mb30・jnpc1_68・mm2jnp)・
  p110 mm2_split_v1 (MM2-B = half B)・p133-g0 の中間物 (data/processed/p134/audit/p133_in/ = S・queries・b_holdx)・p123 jc1x/mols (J-c1x = n_keep > 0)・p003 msg_keys・MassSpecGym1.5.tsv (fold)・v2-pool の pool_meta (COCONUT)
usage の出力 (git 外): data/processed/p134/audit/usage.parquet (使った構造ごと: key・smiles・組・PROP・役割)
                       data/processed/p134/audit/universe.parquet (fold 0-4・NP >= 0.48 の group ごとの属性)
agg の出力: data/processed/p134/audit/final_candidates.parquet (git 外、材料の group ごとの層の可否と使用) と experiments/evidence/p134-audit/b_counts.json (集計だけ。構造ごとの表やコンペデータの値は書かない)
usage:
  CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p134/audit_b.py --stage usage
  CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p134/audit_b.py --stage msgprep
  scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p134/audit_b_r95.py --set identity,npex,ht_all,ht_meas,meas,hrule
  scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p134/audit_b_msg.py
  scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p134/audit_b.py --stage agg
"""
import argparse, json, os, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'scripts')); sys.path.insert(0, os.path.join(ROOT, 'src'))
PR = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed'); SPLIT = os.path.join(PR, 'splits/split_v2')
OUT = os.path.join(PR, 'p134/audit'); EV = os.path.join(ROOT, 'experiments/evidence/p134-audit')
P133_SCR = os.path.join(OUT, 'p133_in')  # p133-g0 の中間物 (S・queries・b_holdx) を scratchpad holdx_count から写した物

# 組ごとの「足した PROP」と判定に使った PROP・役割 (docs/analysis/data-map-facts-2026-11-07.md §4 の写し。judged=False は判定に使っていない組)
SETS = {
    'J-np':        dict(added='PROP-001', props='PROP-001〜; jnp_c1 = PROP-093・9 lane PROP-114〜133; J-c1np = PROP-122〜130; J-np(c2) = PROP-130; e2 の GBM の学習 PROP-103・124',
                        role='正典の副・jnp_c1 (害の層)・J-c1np (C1 の守り)・J-np(c2)・e2 の学習行', judged=True),
    'J-alt':       dict(added='PROP-001/005', props='PROP-001〜117 (正典の主の物差し・PROP-116/117 の D3 の C2a)・J-c1x の源', role='主の物差し (旧)', judged=True),
    'J-e180':      dict(added='PROP-001', props='PROP-001〜 (前処理の比較)・PROP-116/117 の G_C2b・e1 の ranker の学習 (PROP-100)・PROP-130 で C の学習', role='前処理の比較・e1 の学習', judged=True),
    'J-c1':        dict(added='PROP-001/004', props='PROP-001〜 (正典の副、必ず併記)', role='C1 (旧)', judged=True),
    'J-c1x':       dict(added='PROP-123', props='PROP-123〜130 (C1 の守り)・PROP-130 の δ_J の学習', role='C1 の守り', judged=True),
    'H':           dict(added='PROP-096', props='PROP-117〜133 (C の学習の問い)・H′ (PROP-119)・e1 の ranker の学習 (PROP-100)・H の OOF で θ の選択 (PROP-120〜)', role='練習問題・OOF', judged=True),
    'MM2-A':       dict(added='PROP-110', props='PROP-110〜133 (D3 の C1)', role='D3 の C1', judged=True),
    'MM2-B':       dict(added='PROP-111/112', props='PROP-112 (e1 の ranker 9c′ の学習行)', role='e1 の学習行', judged=True),
    'tims300':     dict(added='PROP-110', props='PROP-130 (装置の印への感度)', role='装置の印の検査', judged=True),
    'mm2a_qtof300': dict(added='PROP-110', props='PROP-110 の器 (役割は data-map に記載なし)', role='未確認', judged=True),
    'idt30':       dict(added='PROP-110', props='PROP-110 の器 (役割は data-map に記載なし)', role='未確認', judged=True),
    'idt_mb30':    dict(added='PROP-110', props='PROP-110 の器 (役割は data-map に記載なし)', role='未確認', judged=True),
    'jnpc1_68':    dict(added='PROP-110', props='PROP-110 の器 (役割は data-map に記載なし)', role='未確認', judged=True),
    'mm2jnp':      dict(added='PROP-110', props='PROP-110 の器 (役割は data-map に記載なし)', role='未確認', judged=True),
    'MB116':       dict(added='PROP-028', props='PROP-028〜 (拒否の層)', role='拒否の層', judged=True),
    'MB32':        dict(added='PROP-105 以前 (未確認)', props='PROP-119〜133 (D3 の C2a)', role='D3 の C2a', judged=True),
    'E180':        dict(added='PROP-028/033 (e180_400)・PROP-105/106 頃 (rest)', props='PROP-119〜133 (D3 の C2b)・拒否の層', role='D3 の C2b', judged=True),
    'T-iso':       dict(added='PROP-001', props='開発用 (判定に使わない)', role='開発用', judged=False),
}


def load_sets():
    """組ごとの正解の SMILES (と train の group_id があれば) を返す: dict name -> DataFrame(smiles, group_id)"""
    S = {}
    def tr(p):
        return pd.read_parquet(p)
    for nm, d in (('J-np', 'j_np'), ('J-alt', 'j_alt'), ('J-e180', 'j_e180'), ('H', 'h')):
        t = tr(f'{PR}/p096/panels/{d}/truth.parquet'); S[nm] = pd.DataFrame({'smiles': t.smiles.astype(str), 'molecule_id': t.molecule_id.astype(str)})
    pn = pd.read_parquet(f'{SPLIT}/panels.parquet')
    for nm in ('J-c1', 'T-iso'):
        p = pn[pn.panel == nm]; S[nm] = pd.DataFrame({'smiles': p.truth_smiles.astype(str), 'molecule_id': p.molecule_id.astype(str), 'group_id': p.group_id.values})
    # J の panel にも group_id を付ける (split_v2 の panels.parquet、molecule_id で)
    for nm in ('J-np', 'J-alt', 'J-e180'):
        p = pn[pn.panel == nm].set_index('molecule_id').group_id
        S[nm]['group_id'] = S[nm].molecule_id.map(p)
        assert S[nm].group_id.notna().mean() > 0.99, nm
    hs = pd.read_parquet(f'{PR}/p096/h_set.parquet')
    S['H'] = pd.DataFrame({'smiles': hs.smiles.astype(str), 'group_id': hs.group_id.values})
    jx = pd.read_parquet(f'{PR}/p123/jc1x/mols.parquet'); ids = set(jx.molecule_id[jx.n_keep.fillna(0) > 0].astype(str))
    ja = S['J-alt']; S['J-c1x'] = ja[ja.molecule_id.isin(ids)].copy()
    assert len(S['J-c1x']) == 502, len(S['J-c1x'])
    for nm, d in (('MM2-A', 'mm2a'), ('tims300', 'mm2a_tims300'), ('mm2a_qtof300', 'mm2a_qtof300'), ('idt30', 'idt30'), ('idt_mb30', 'idt_mb30'),
                  ('jnpc1_68', 'jnpc1_68'), ('mm2jnp', 'mm2jnp')):
        t = tr(f'{PR}/p110/panels/{d}/truth.parquet'); S[nm] = pd.DataFrame({'smiles': t.smiles.astype(str), 'molecule_id': t.molecule_id.astype(str)})
    ms = pd.read_parquet(f'{PR}/p110/mm2_split_v1.parquet')
    S['MM2-B'] = pd.DataFrame({'smiles': ms.smiles[ms.half == 'B'].astype(str), 'group_id': ms.group_id[ms.half == 'B'].values})
    t = tr(f'{PR}/p033/panels/mb116/truth.parquet'); S['MB116'] = pd.DataFrame({'smiles': t.smiles.astype(str), 'molecule_id': t.molecule_id.astype(str)})
    mem = pd.read_parquet(f'{PR}/p114/member.parquet', columns=['lane', 'smiles'])
    S['MB32'] = pd.DataFrame({'smiles': mem.smiles[mem.lane == 'mb32'].astype(str)})
    t = tr(f'{PR}/p033/panels/e180_all1572/truth.parquet'); S['E180'] = pd.DataFrame({'smiles': t.smiles.astype(str), 'molecule_id': t.molecule_id.astype(str)})
    # 9 lane の正解が上の組に含まれることを確かめる (含まれなければ組の取りこぼし)
    S['_lane'] = mem
    for nm, n in (('J-np', 250), ('J-alt', 1500), ('J-e180', 1500), ('H', 2000), ('MM2-A', 1180), ('MM2-B', 1180), ('MB116', 116), ('MB32', 32), ('E180', 1572),
                  ('T-iso', 5000), ('J-c1', 271)):
        assert len(S[nm]) == n, (nm, len(S[nm]))
    return S


def material_sets(g1, rc, B):
    """HOLDX の材料: p133-g1 の 12,152 (k_hidden_tims と同じ定義) と p133-g2 の enveda-180 の 2,244 (g_e180 の other_lib) の group_id"""
    import p130_g0 as G
    mem = pd.read_parquet(f'{PR}/p114/member.parquet', columns=['lane', 'smiles'])
    jn = pd.read_parquet(f'{PR}/p096/panels/j_np/truth.parquet')
    J = pd.concat([pd.read_parquet(f'{PR}/p096/panels/{l}/truth.parquet') for l in ('j_alt', 'j_e180', 'j_np')], ignore_index=True)
    def sibflag(D, ref):
        FS = G.fps(D.normalized_smiles.astype(str).tolist())
        K = G.keys_of(ref); rk = set(v for v in K.values() if v)
        return D.metric_key.isin(rk) | (np.nan_to_num(G.maxsim(FS, G.fps(ref))) >= 0.85)
    ref_p = list(mem.smiles.astype(str)) + list(jn.smiles.astype(str)); ref_J = list(J.smiles.astype(str))
    b = B.copy()
    b['sib'] = sibflag(b, ref_p) | sibflag(b, ref_J)
    np_mat = set(b.group_id[~b.sib])
    assert len(np_mat) == 12152, len(np_mat)
    e180g = set(rc.group_id[rc.ingest_lib == 'enveda-180'])
    e = g1[g1.group_id.isin(e180g)].copy()
    libs = rc[rc.group_id.isin(set(e.group_id))].groupby('group_id').ingest_lib.nunique()
    e = e[e.group_id.map(libs).fillna(0) >= 2]
    e['sib'] = sibflag(e, ref_p) | sibflag(e, ref_J)
    n_before = len(e); e180_mat = set(e.group_id[~e.sib])
    print('e180 other_lib before/after sib', n_before, len(e180_mat), flush=True)
    return np_mat, e180_mat, n_before


def stage_usage():
    from casmi import metric
    import p130_g0 as G
    import p116_r0 as R
    assert metric.rdkit_version_ok()
    S = load_sets()
    allsmi = sorted(set(s for nm, d in S.items() if nm != '_lane' for s in d.smiles))
    K = G.keys_of(allsmi)
    nnull = sum(1 for s in allsmi if not K.get(s)); print('keys', len(allsmi), 'null', nnull, flush=True)
    assert nnull < 0.01 * len(allsmi)
    lane_keys = set(K.get(s) for s in S['_lane'].smiles.astype(str)) - {None}
    seen = set(k for nm, d in S.items() if nm != '_lane' for k in (K.get(s) for s in d.smiles) if k)
    assert lane_keys <= seen, len(lane_keys - seen)
    # train の group (全 key)
    g = pd.read_parquet(f'{SPLIT}/groups.parquet', columns=['group_id', 'fold', 'np_score', 'metric_key', 'ik14_rdkit', 'normalized_smiles'])
    gk = g.groupby('group_id').metric_key.agg(lambda s: set(s.dropna()))
    key2g = {}
    for gid, ks in gk.items():
        for k in ks:
            key2g.setdefault(k, gid)
    rows = []
    for nm, d in S.items():
        if nm == '_lane':
            continue
        for i, s in enumerate(d.smiles):
            k = K.get(s)
            gid = d.group_id.iloc[i] if 'group_id' in d.columns else np.nan
            if (gid is None or (isinstance(gid, float) and np.isnan(gid))) and k in key2g:
                gid = key2g[k]
            rows.append((nm, k, s, gid))
    U = pd.DataFrame(rows, columns=['set', 'key', 'smiles', 'group_id'])
    U = U[U.key.notna()]
    # group の別の key も「使った」にする (group は inchikey14 と metric key の union-find)
    gi = U.dropna(subset=['group_id'])
    ok = np.mean([k in gk.get(int(gid), set()) for k, gid in zip(gi.key, gi.group_id)])
    print('group_id の key 一致率', round(float(ok), 4), flush=True)
    assert ok > 0.95, ok
    extra = [(nm, k2, sm, gid) for nm, gid, sm in zip(gi.set, gi.group_id, gi.smiles) for k2 in gk.get(int(gid), set())]
    U = pd.concat([U, pd.DataFrame(extra, columns=U.columns)], ignore_index=True).drop_duplicates(['set', 'key'])
    agg = U.groupby('key').agg(smiles=('smiles', 'first'), group_id=('group_id', 'first'), sets=('set', lambda s: '|'.join(sorted(set(s))))).reset_index()
    agg['n_sets'] = agg.sets.str.count(r'\|') + 1
    agg['props'] = agg.sets.map(lambda x: ' / '.join(f'{s}: {SETS[s]["props"]}' for s in x.split('|')))
    agg['judged'] = agg.sets.map(lambda x: any(SETS[s]['judged'] for s in x.split('|')))
    for s in SETS:
        agg[f'in_{s}'] = agg.sets.str.split('|').map(lambda L, s=s: s in L)
    agg.to_parquet(f'{OUT}/usage.parquet', index=False)
    print('usage keys', len(agg), agg.sets.str.split('|').explode().value_counts().to_dict(), flush=True)
    # ---- train の材料 (fold 0-4・NP >= 0.48) の group の属性
    r = pd.read_parquet(f'{SPLIT}/rows.parquet', columns=['row', 'group_id', 'fold', 'ingest_lib', 'label_conflict'])
    ex = set(pd.read_parquet(f'{SPLIT}/excluded_rows.parquet')['row'])
    meta = pd.read_parquet(f'{PR}/train_meta.parquet', columns=['row', 'num_peaks', 'adduct', 'ionization_mode', 'instrument_type'])
    rc = r[~r.label_conflict.fillna(False).astype(bool) & ~r.row.isin(ex)].merge(meta, on='row')
    rc = rc[rc.num_peaks > 0].copy()
    rc['ht'] = (rc.ingest_lib == 'gnps') & (rc.instrument_type == 'ToF')
    rc['tims'] = rc.instrument_type == 'timsTOF'
    assert rc.ht.sum() > 20000
    H = set(pd.read_parquet(f'{PR}/p096/h_set.parquet').metric_key)
    mk = pd.read_parquet(f'{PR}/p003/msg_keys.parquet'); MSG = set(mk.key.dropna())
    s2k = dict(zip(mk.smiles, mk.key))
    mf = pd.read_csv(os.path.join(ROOT, 'data/external/massspecgym/MassSpecGym1.5.tsv'), sep='\t', usecols=['smiles', 'fold'])
    mf['key'] = mf.smiles.map(s2k)
    assert mf.key.notna().mean() > 0.99, mf.key.notna().mean()
    MSG_TV = set(mf.key[mf.fold.isin(['train', 'val'])].dropna())
    print('MSG keys all / train∪val', len(MSG), len(MSG_TV), flush=True)
    pm = pd.read_parquet(os.path.join(R.POOL, 'pool_meta.parquet'), columns=['key', 'src'])
    coco = set(pm.key[pm.src.isin([2, 3])])
    g1 = g.drop_duplicates('group_id')
    f04 = g1[g1.fold.astype(str).isin(list('01234')) & g1.group_id.isin(set(rc.group_id))].copy()
    # HOLDX の材料の再現 (k_hidden_tims と同じ: H・MSG 外・NP >= 0.48・兄弟を除いて 12,152)
    B = f04[~f04.metric_key.isin(H) & ~f04.metric_key.isin(MSG) & (f04.np_score >= 0.48)].copy()
    g1h = f04[~f04.metric_key.isin(H) & ~f04.metric_key.isin(MSG)]
    np_mat, e180_mat, e180_n_before = material_sets(g1h, rc, B)
    V = f04[f04.np_score >= 0.48].copy()
    V['gkeys'] = V.group_id.map(gk)
    V['coco'] = V.metric_key.isin(coco) | V.ik14_rdkit.isin(coco) | V.gkeys.map(lambda ks: bool(ks & coco))
    V['msg'] = V.gkeys.map(lambda ks: bool(ks & MSG)); V['msg_tv'] = V.gkeys.map(lambda ks: bool(ks & MSG_TV))
    V['in_H'] = V.gkeys.map(lambda ks: bool(ks & H))
    nl = rc.groupby('group_id').ingest_lib.nunique(); V['nlib'] = V.group_id.map(nl).fillna(0).astype(int)
    V['ht'] = V.group_id.isin(set(rc.group_id[rc.ht])); V['tims'] = V.group_id.isin(set(rc.group_id[rc.tims]))
    V['holdx_np'] = V.group_id.isin(np_mat); V['holdx_e180'] = V.group_id.isin(e180_mat)
    ukeys = set(agg.key)
    V['used_key'] = V.gkeys.map(lambda ks: bool(ks & ukeys))
    ukeys_j = set(agg.key[agg.judged])
    V['used_key_judged'] = V.gkeys.map(lambda ks: bool(ks & ukeys_j))
    used_sets = {}
    for k, s in zip(agg.key, agg.sets):
        used_sets[k] = s
    V['used_sets'] = V.gkeys.map(lambda ks: '|'.join(sorted(set('|'.join(used_sets[k] for k in ks if k in used_sets).split('|')) - {''})))
    # Tc >= 0.85 の塊: 使った構造 (正解の SMILES) との ECFP4 2048 の Tc の最大 (judged だけの版も)
    FS = G.fps(V.normalized_smiles.astype(str).tolist())
    FU = G.fps(agg.smiles.astype(str).tolist())
    V['used_tc'] = G.maxsim(FS, FU)
    FUj = [f for f, j in zip(FU, agg.judged) if j]
    V['used_tc_judged'] = G.maxsim(FS, FUj)
    V['fp_none'] = [f is None for f in FS]
    V = V.drop(columns=['gkeys'])
    V.to_parquet(f'{OUT}/universe.parquet', index=False)
    print(json.dumps(dict(universe=len(V), used_key=int(V.used_key.sum()), used_tc085=int((V.used_key | (V.used_tc >= 0.85)).sum()),
                          ht=int(V.ht.sum()), msg=int(V.msg.sum()), holdx_np=int(V.holdx_np.sum()), holdx_e180_in_univ=int(V.holdx_e180.sum()),
                          e180_mat=len(e180_mat), e180_before_sib=e180_n_before), ensure_ascii=False), flush=True)
    json.dump(dict(e180_mat=len(e180_mat), e180_before_sib=e180_n_before, np_mat=len(np_mat), msg_keys_all=len(MSG), msg_keys_trval=len(MSG_TV)),
              open(f'{OUT}/usage_meta.json', 'w'))


MSG_PANELS = {  # (g) の spectrum の重なりを数える評価の組: 名前 -> test.parquet (spectrum の実体)
    'J-np': 'p096/panels/j_np', 'J-alt': 'p096/panels/j_alt', 'J-e180': 'p096/panels/j_e180', 'H': 'p096/panels/h',
    'MM2-A': 'p110/panels/mm2a', 'tims300': 'p110/panels/mm2a_tims300', 'MM2-B': 'p111/panels/mm2b_k0|p111/panels/mm2b_k1',
    'MB116': 'p033/panels/mb116', 'E180': 'p033/panels/e180_400|p033/panels/e180_rest1172',
}


def stage_msgprep():
    """(g) の問いの表: msg_mol.parquet (組・分子・key・src) と msg_trainq.parquet (train の行を問いにする組: 組・分子・row)"""
    from casmi import metric
    import p130_g0 as G
    assert metric.rdkit_version_ok()
    mols = []
    for nm, src in MSG_PANELS.items():
        ts = []
        for s in src.split('|'):
            t = pd.read_parquet(f'{PR}/{s}/truth.parquet'); t['molecule_id'] = t.molecule_id.astype(str); ts.append(t[['molecule_id', 'smiles']])
        t = pd.concat(ts).drop_duplicates('molecule_id'); t['set'] = nm; t['src'] = src; mols.append(t)
    M = pd.concat(mols, ignore_index=True)
    K = G.keys_of(M.smiles.astype(str).tolist()); M['key'] = M.smiles.map(K)
    assert M.key.notna().mean() > 0.99
    # J-c1x = J-alt の 502 分子、MB32 = MB116 のうち 9 lane の mb32 の正解
    jx = pd.read_parquet(f'{PR}/p123/jc1x/mols.parquet'); ids = set(jx.molecule_id[jx.n_keep.fillna(0) > 0].astype(str))
    a = M[(M.set == 'J-alt') & M.molecule_id.isin(ids)].assign(set='J-c1x'); assert len(a) == 502
    mem = pd.read_parquet(f'{PR}/p114/member.parquet', columns=['lane', 'smiles'])
    k32 = set(K2 for K2 in G.keys_of(mem.smiles[mem.lane == 'mb32'].astype(str).tolist()).values() if K2)
    b = M[(M.set == 'MB116') & M.key.isin(k32)].assign(set='MB32'); assert len(b) == 32, len(b)
    M = pd.concat([M, a, b], ignore_index=True)
    # train の行を問いにする組 ((c)(2) 印の行・(c)(4) np-examples の行・HOLDX の C1 の問い (p133-g0))
    V = pd.read_parquet(f'{OUT}/universe.parquet')
    r = pd.read_parquet(f'{SPLIT}/rows.parquet', columns=['row', 'group_id', 'ingest_lib', 'label_conflict'])
    ex = set(pd.read_parquet(f'{SPLIT}/excluded_rows.parquet')['row'])
    meta = pd.read_parquet(f'{PR}/train_meta.parquet', columns=['row', 'num_peaks', 'instrument_type'])
    rc = r[~r.label_conflict.fillna(False).astype(bool) & ~r.row.isin(ex)].merge(meta, on='row'); rc = rc[rc.num_peaks > 0]
    ht = rc[(rc.ingest_lib == 'gnps') & (rc.instrument_type == 'ToF') & rc.group_id.isin(set(V.group_id[V.ht]))]
    pan = pd.read_parquet(f'{SPLIT}/panels.parquet'); gnp = set(pan.group_id[pan.panel == 'J-np'].astype(int))
    npx = rc[(rc.ingest_lib == 'enveda-np-examples') & rc.group_id.isin(gnp)]
    Q = pd.read_parquet(os.path.join(P133_SCR, 'queries.parquet'))
    TQ = pd.concat([pd.DataFrame({'set': 'ht', 'molecule_id': ht.group_id.astype(str), 'row': ht.row}),
                    pd.DataFrame({'set': 'npex', 'molecule_id': npx.group_id.astype(str), 'row': npx.row}),
                    pd.DataFrame({'set': 'HOLDX-C1', 'molecule_id': Q.group_id.astype(str), 'row': Q.row})], ignore_index=True)
    g = pd.read_parquet(f'{SPLIT}/groups.parquet', columns=['group_id', 'metric_key']).drop_duplicates('group_id').set_index('group_id').metric_key
    tm = pd.DataFrame({'set': TQ.set, 'molecule_id': TQ.molecule_id}).drop_duplicates()
    tm['key'] = tm.molecule_id.astype(int).map(g); tm['src'] = 'train'
    M = pd.concat([M[['set', 'molecule_id', 'key', 'src']], tm], ignore_index=True)
    M.to_parquet(f'{OUT}/msg_mol.parquet', index=False); TQ.to_parquet(f'{OUT}/msg_trainq.parquet', index=False)
    print(M.set.value_counts().to_dict(), TQ.set.value_counts().to_dict(), flush=True)


def q4(x):
    x = np.asarray(x, float)
    return [float(v) for v in np.percentile(x, [25, 50, 75, 90])] if len(x) else None


def bins(x):
    x = np.asarray(x)
    return {'le10': int((x <= 10).sum()), '11_32': int(((x > 10) & (x <= 32)).sum()), 'gt32': int((x > 32).sum())}


def refs_summary(n_task, nref, label):
    """nref = 写しでない参照の本数 (構造ごと)。kept = 1 本以上"""
    nref = np.asarray(nref); k = nref[nref > 0]
    return {'n': int(len(nref)), 'task (候補 >= 1)': int(n_task), 'kept (写しでない参照 >= 1)': int(len(k)), 'kept_frac': round(len(k) / max(len(nref), 1), 4),
            'refs_q25_50_75_90 (kept)': q4(k), 'bins (kept)': bins(k), 'def': label}


def stage_agg():
    o = {'note': 'PROP-134 ① 監査 b (c)(f)(g)。集計だけ。写し = R95 (p122_k1 / p133 b_r95 と同じ関数・閾値: copy_pk = 両向き peak 一致 >= 0.90 かつ '
                 '|Δ前駆体| <= 0.01、score = spectra.search kind 0 >= 0.95)。参照の候補 = 自分の構造の行・同じ極性・library の窓 ±10 ppm。'
                 '同じ library の候補は「測定」(adduct・極性・instrument_type・collision_energy_orig・前駆体 m/z 小数 2 桁) が問いと違う物だけ'}
    # ---------------- (c)
    c = {}
    S = pd.read_parquet(os.path.join(P133_SCR, 'S.parquet')); B = pd.read_parquet(os.path.join(P133_SCR, 'b_holdx.parquet')); B['group_id'] = B.mid.astype(int)
    U = S.groupby('group_id').agg(lane_sib=('lane_sib', 'any'), jc1np_sib=('jc1np_sib', 'any')).reset_index().merge(B, on='group_id', validate='1:1')
    cl = U[(U.n_noncopy > 0) & ~U.lane_sib & ~U.jc1np_sib]
    assert len(U) == 3869 and int((U.n_noncopy > 0).sum()) == 2207 and len(cl) == 2182
    idt = json.load(open(f'{OUT}/r95_identity.json'))
    c['1_holdx_2lib (p133-g0 の引用)'] = dict(groups=3869, task=int((U.n_cand > 0).sum()), kept_r95=2207, clean=2182,
        refs_q25_50_75_90_kept=q4(U.n_noncopy[U.n_noncopy > 0]), bins_kept=bins(U.n_noncopy[U.n_noncopy > 0]),
        refs_q25_50_75_90_clean=q4(cl.n_noncopy), bins_clean=bins(cl.n_noncopy),
        def_check='b_r95.py の写しは p122_k1 と同じ (copy_pk・score >= 0.95・候補 = 他の library・同じ極性・窓)。問いは H の規則 (行の最も多い library から k 本)',
        identity_this_impl=dict(agree_noncopy=round(idt['agree_noncopy'], 5), kept_new=idt['kept_new'], kept_p133=idt['kept_b'],
                                note='1/3,869 の違いは p133 の問いの表に同じ行が 2 回入る group (S の key が 2 つ) で、窓の中央値の重みが変わるため'))
    V = pd.read_parquet(f'{OUT}/universe.parquet')
    ha = pd.read_parquet(f'{OUT}/r95_ht_all.parquet'); hm = pd.read_parquet(f'{OUT}/r95_ht_meas.parquet')
    me = pd.read_parquet(f'{OUT}/r95_meas.parquet'); hr = pd.read_parquet(f'{OUT}/r95_hrule.parquet'); nx = pd.read_parquet(f'{OUT}/r95_npex.parquet')
    for D in (ha, hm, me, hr, nx):
        assert len(D) and D.group_id.is_unique
    pre = V[V.ht]; mat = V[V.ht & V.holdx_np]
    assert len(pre) == 1846 and len(mat) == 1187, (len(pre), len(mat))
    c2 = {}
    for nm, G_ in (('pre_fold04_np048 (1,846)', pre), ('material_ht (1,187)', mat)):
        d = ha[ha.group_id.isin(set(G_.group_id))]; assert len(d) == len(G_)
        x = refs_summary((d.n_cand_other > 0).sum(), d.n_nc_other, '問い = 印の行を全部・参照 = 他の library')
        x['kept_incl_gnps_nonht (同じ gnps の印の無い行も参照に)'] = int(((d.n_nc_other + d.n_nc_same) > 0).sum())
        x['kept_msg_out'] = int(((d.n_nc_other > 0) & ~d.group_id.isin(set(G_.group_id[G_.msg]))).sum())
        x['kept_nc_libs_ge2'] = int((d.nc_libs_other >= 2).sum())
        c2[nm] = x
    c['2_ht_query_otherlib'] = c2
    c3 = {}
    m1 = V[V.holdx_np & (V.nlib == 1)]; assert len(m1) == 8989
    d = me[me.group_id.isin(set(m1.group_id))]; assert len(d) == 8989, len(d)
    x = refs_summary((d.n_cand_same > 0).sum(), d.n_nc_same, '問い = 測定 1 つ (種 crc32(group_id#p134))・参照 = 同じ library の別の測定')
    x['kept_strict (CE だけ違う測定を除く)'] = int((d.n_nc_same_strict > 0).sum())
    x['refs_q25_50_75_90_strict'] = q4(d.n_nc_same_strict[d.n_nc_same_strict > 0])
    c3['material_1lib (8,989)'] = x
    m2 = V[V.ht & V.holdx_np & (V.nlib == 1)]; assert len(m2) == 1161
    d = hm[hm.group_id.isin(set(m2.group_id))]; assert len(d) == 1161, len(d)
    x = refs_summary(((d.n_cand_same + d.n_cand_other) > 0).sum(), d.n_nc_same + d.n_nc_other, '問い = 印の行の測定 1 つ・参照 = gnps の別の測定 (印の有無を問わない)')
    x['kept_strict (CE だけ違う測定を除く)'] = int((d.n_nc_same_strict > 0).sum())
    c3['material_ht_1lib (1,161)'] = x
    c['3_within_lib'] = c3
    mk = pd.read_parquet(f'{OUT}/msg_mol.parquet')
    c['4_np_examples'] = refs_summary((nx.n_cand_other > 0).sum(), nx.n_nc_other, '問い = enveda-np-examples の行を全部・参照 = 他の library')
    c['4_np_examples']['kept_nc_libs_ge2'] = int((nx.nc_libs_other >= 2).sum())
    c['4_np_examples']['n_copy_total'] = int(nx.n_copy.sum())
    o['c'] = c
    # ---------------- (f)
    us = pd.read_parquet(f'{OUT}/usage.parquet')
    f = {'usage_keys_by_set': {s: int(us[f'in_{s}'].sum()) for s in SETS}, 'usage_keys_total': int(len(us)),
         'set_props': {s: SETS[s]['props'] for s in SETS}}
    base = V[~V.in_H].copy()
    f['universe'] = dict(fold04_np048=int(len(V)), H=int(V.in_H.sum()), base_ex_H=int(len(base)))
    # C1 の可否 (問いの規則は印の有無と library の数で決める)
    ok = {}
    for D in (ha,):
        for g_, a_, b_ in zip(D.group_id, D.n_nc_other, D.n_nc_same):
            ok[g_] = (a_ + b_) > 0
    for g_, a_, b_ in zip(hm.group_id, hm.n_nc_other, hm.n_nc_same):
        ok[g_] = ok.get(g_, False) or (a_ + b_) > 0
    for D in (hr, me):
        for g_, a_, b_ in zip(D.group_id, D.n_nc_other, D.n_nc_same):
            if g_ not in ok:
                ok[g_] = (a_ + b_) > 0
    base['c1_known'] = base.group_id.isin(ok.keys()); base['c1'] = base.group_id.map(ok).fillna(False).astype(bool)
    vers = {'key': ~base.used_key, 'key+tc085': ~base.used_key & ~(base.used_tc >= 0.85),
            'key+tc085 (T-iso を使ったに数えない)': ~base.used_key_judged & ~(base.used_tc_judged >= 0.85)}
    lay = {}
    for vn, m in vers.items():
        b = base[m]
        assert b.c1_known[(b.nlib >= 2) | b.ht].all() or vn.startswith('key+tc085 (T'), vn
        x = {'unused': int(len(b))}
        known = b.c1_known
        for ln, lm in (('C1', b.c1), ('C2a', ~b.msg & b.coco), ('C2b', ~b.msg & ~b.coco)):
            bb = b[lm]
            x[ln] = {'n': int(len(bb)), 'ht_yes': int(bb.ht.sum()), 'ht_no': int((~bb.ht).sum()),
                     'holdx_overlap': int((bb.holdx_np | bb.holdx_e180).sum()), 'holdx_overlap_ht_yes': int(((bb.holdx_np | bb.holdx_e180) & bb.ht).sum()),
                     'not_holdx': int((~(bb.holdx_np | bb.holdx_e180)).sum()), 'not_holdx_ht_yes': int((~(bb.holdx_np | bb.holdx_e180) & bb.ht).sum())}
            if ln == 'C1':
                x[ln]['msg_in'] = int(bb.msg.sum()); x[ln]['msg_out'] = int((~bb.msg).sum())
                x[ln]['nlib_ge2'] = int((bb.nlib >= 2).sum()); x[ln]['nlib1_within_lib'] = int((bb.nlib == 1).sum())
                x[ln]['c1_unknown_in_version'] = int((~known).sum())
        x['C1_and_C2_both_eligible'] = int((b.c1 & ~b.msg).sum())
        lay[vn] = x
    f['candidates_by_layer'] = lay
    cand = base[['group_id', 'fold', 'np_score', 'metric_key', 'nlib', 'ht', 'tims', 'msg', 'msg_tv', 'coco', 'holdx_np', 'holdx_e180', 'used_key', 'used_tc', 'used_sets', 'c1_known', 'c1']].copy()
    cand['unused_key'] = vers['key'].values; cand['unused_key_tc085'] = vers['key+tc085'].values
    cand.to_parquet(f'{OUT}/final_candidates.parquet', index=False)
    f['note'] = ('C1 の可否は c1_known (R95 を回した group) だけで判定: 印あり = 印の行を問い (他の library ∪ gnps の印の無い行) か印の測定 1 つを問い、'
                 '印なし 2 library 以上 = H の規則、1 library = 測定 1 つ。T-iso を外す版の C1 は key で使った構造の R95 を回していないので下限。'
                 'holdx_e180 (2,244) は NP_Score < 0.48 がほとんどで材料 (NP >= 0.48) と重ならない')
    f['holdx_e180_in_universe'] = int(V.holdx_e180.sum())
    o['f'] = f
    # ---------------- (g)
    mf = pd.read_csv(os.path.join(ROOT, 'data/external/massspecgym/MassSpecGym1.5.tsv'), sep='\t', usecols=['smiles', 'fold'])
    mkk = pd.read_parquet(f'{PR}/p003/msg_keys.parquet'); s2k = dict(zip(mkk.smiles, mkk.key))
    mf['key'] = mf.smiles.map(s2k); MSG_ALL = set(mkk.key.dropna()); MSG_TV = set(mf.key[mf.fold.isin(['train', 'val'])].dropna())
    sp = pd.read_parquet(f'{OUT}/msg_spec.parquet')
    g = {}
    for nm, d in mk.groupby('set'):
        ks = set(d.key.dropna())
        s = sp[sp.set == nm]
        pm = s.groupby('molecule_id').agg(tv=('hit_tv', 'any'), an=('hit_any', 'any'))
        g[nm] = {'molecules': int(d.molecule_id.nunique()), 'structs': int(len(ks)), 'struct_in_msg_all': int(len(ks & MSG_ALL)), 'struct_in_msg_trval': int(len(ks & MSG_TV)),
                 'spectra': int(len(s)), 'spectra_pos': int((s['mode'] == 1).sum()),
                 'spec_hit_trval (R95)': int(s.hit_tv.sum()), 'spec_hit_any_fold': int(s.hit_any.sum()), 'spec_hit99_trval': int(s.hit99_tv.sum()),
                 'mol_with_spec_hit_trval': int(pm.tv.sum()), 'mol_with_spec_hit_any': int(pm.an.sum())}
    # p003 の判定 (同じ adduct・cos >= 0.99) との突き合わせ (J-np・J-alt)
    p3 = pd.read_parquet(f'{PR}/p003/spec_msg_any.parquet')
    p3['set'] = p3.qid.str.split(':').str[0]
    for nm in ('J-np', 'J-alt'):
        a = p3[p3.set == nm]; s = sp[sp.set == nm]
        hit3 = set(a.row[a['max_cos_1.5'] >= 0.99].astype(str)); hitn = set(s.spectrum[s.hit_any])
        g[nm]['p003_cos099_spectra'] = int(len(hit3)); g[nm]['p003_rows_checked'] = int(len(a))
        g[nm]['p003_hit_and_this_hit'] = int(len(hit3 & hitn)); g[nm]['this_hit_not_p003'] = int(len(hitn - hit3))
    o['g'] = g
    o['g_note'] = ('spectrum の重なり = MSG 1.5 の spectrum (同じ構造 ∪ |Δ前駆体| <= 0.01、MSG は正イオンだけ) のどれかが R95 の写し。trval = GL/ICE の学習の '
                   'train ∪ val の候補だけ。ht = (c)(2) の印の行 (1,846 構造)、npex = (c)(4)、HOLDX-C1 = p133-g0 の問い。MM2-B は k0 ∪ k1 の 2 draw の分子')
    os.makedirs(EV, exist_ok=True)
    json.dump(o, open(f'{EV}/b_counts.json', 'w'), ensure_ascii=False, indent=1, default=int)
    print(json.dumps(o, ensure_ascii=False, indent=1, default=int))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--stage', required=True, choices=['usage', 'msgprep', 'agg'])
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True); os.makedirs(EV, exist_ok=True)
    if a.stage == 'usage':
        stage_usage()
    elif a.stage == 'msgprep':
        stage_msgprep()
    else:
        stage_agg()
