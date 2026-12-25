"""PROP-134 ① 監査と台帳 (a)(b)(d): 評価の組の作りをコード経路 (file:line) とデータで確定する (.venv、CPU 4、読むだけ、~10 分)。

(a) 組ごとに、最新の判定 (PROP-128 p128_* / PROP-130 p130_* / p119_score の器) で特徴を作るときに使う前段の版
    (Q・own D・fragnet・e1 の ranker・GL/ICE) を、特徴の列の群 (e1__ = 注入の NB / A の集合の fz / e1_raw = 守りの点) ごとに file:line で。
    sha が手元で確かめられる物 (ranker 2 本・fragnet stageA・own D) は sha を取り、NB の cell の文字列で版を確かめる。
(b) 参照ありの組 (mm2a・jnp_c1・J-c1np・J-c1x・tims300・h_c1″) で (i) library の参照から外す物 (ii) 前段の学習から外す物を file:line で。
    データで確かめる: jnp_c1 の comp の library の lib ごとの行の数 (全 train との差)、戻す参照の本数 (readd の上限)、
    h_c1″ の e1 の側で見える正解の参照の本数 (A の側の上限 10 と比べる)、各組の正解が J ∪ H (Q all_q・D dft_v1 の除外)・
    fragnet jh の除外・train の構造に入る数。
(d) engine 1 の並べ方 9c′ (lanes.RANKER_9C) の学習の問いの構造 (queries_v1 の drop == '' のうち正例のある group = H 1,969 + J-e180 1,500、
    + MM2-B 1,180) と、評価の組の正解・np-examples 250・J-alt 1,500・HOLDX の材料 (p133/f_wide.py の 12,152・g_e180.py の 2,244 を同じ式で再現し
    数を assert)・gnps の代理の timsTOF の印 (p133/k_hidden_tims.py の material_ht 1,187・pre_fold04_np048 1,846) の重なりを
    metric key の一致・ECFP4 2048 の Tc ≥ 0.85 の最大 (直接)・Tc ≥ 0.85 の塊 (p110_panel.clusters、学習 ∪ 対象で union-find) で数える。

入力 (git 外、data/processed): splits/split_v2・p096 (h_set・panels・qz)・p100/train_mkeys・p102/s1/exclude_keys・p103/s2 (queries_v1・p2/labels_own)・
  p111 (rows/mm2b_k0・panels/mm2b_k0)・p110/panels/mm2a_tims300・p114/member・p122/jc1・p123 (jc1x・jc1x_e1・e1c1・featc)・p093/diag/jnp_c1/comp・
  p128/nb/p128_e1.ipynb・kaggle_assets (casmi26-p103-own)・p112/own_9c・train_meta。既存の evidence p128-k/k3.json・p130-g0/g0.json は引用元
出力: experiments/evidence/p134-audit/a_codepaths.json (集計と file:line の表だけ。分子・構造ごとの表は書かない)
      data/processed/p134/audit/train9c_structs.parquet (9c′ の学習の問いの構造の key・smiles・源、git 外の中間物)
usage: CASMI_MAX_WORKERS=4 scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p134/audit_a.py
"""
import hashlib, json, os, pickle, sys, time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'scripts')); sys.path.insert(0, os.path.join(ROOT, 'src'))
from casmi import metric  # noqa: E402
import p130_g0 as G  # noqa: E402  (keys_of・fps・maxsim = f_wide・g_e180・k_hidden_tims と同じ関数)
import p110_panel as P110  # noqa: E402  (clusters = Tc ≥ 0.85 の union-find)

assert metric.rdkit_version_ok()
PR = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed')
SPLIT = os.path.join(PR, 'splits/split_v2')
EV = os.path.join(ROOT, 'experiments/evidence/p134-audit')
MID = os.path.join(PR, 'p134/audit')
T0 = time.time()


def log(*a):
    print(f'[p134 audit_a {time.time() - T0:.0f}s]', *a, flush=True)


# ---------------------------------------------------------------- file:line
def loc(rel, needle, nth=1):
    """rel の中で needle を含む nth 番目の行 → 'rel:行'。見つからなければ落ちる (コードが動いたら表を直す合図)"""
    p = os.path.join(ROOT, rel)
    hits = [i + 1 for i, l in enumerate(open(p, encoding='utf-8').read().split('\n')) if needle in l]
    assert len(hits) >= nth, (rel, needle, hits)
    return f'{rel}:{hits[nth - 1]}'


NB128 = os.path.join(PR, 'p128/nb/p128_e1.ipynb')


def nb_cells(p):
    nb = json.load(open(p))
    return [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']


def nbloc(cells, ci, needle, name='data/processed/p128/nb/p128_e1.ipynb'):
    ls = cells[ci].split('\n')
    hits = [i + 1 for i, l in enumerate(ls) if needle in l]
    assert hits, (ci, needle)
    return f'{name} code cell {ci} 行 {hits[0]}'


def fsha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------- (a) 版の確認
def parts_check():
    KA = os.path.join(PR, 'kaggle_assets/casmi26-p103-own')
    c = nb_cells(NB128)
    # 器の NB (lane はそのまま、H・J は hj_parts で置換) の読む物
    assert "QNETS = {7: ('fp_single_all_qfull_s7_last.pt'" in c[9] and "_FE102 = [os.path.join(P102S_DS, 'p103_own_d_full.pt')]" in c[9]
    assert "_FRAG102S = os.path.join(P102S_DS, 'fragnet')" in c[9] and "_own102 = os.path.join(P102S_DS, 'p103_p2nodv_s11.pkl')" in c[9]
    rk_nb = pickle.load(open(os.path.join(KA, 'p103_p2nodv_s11.pkl'), 'rb'))
    rk_9c = pickle.load(open(os.path.join(PR, 'p112/own_9c/p103_p2nodv_s11.pkl'), 'rb'))
    sha = dict(ranker_harness_nb=fsha(os.path.join(KA, 'p103_p2nodv_s11.pkl'))[:8], ranker_9c_prime=fsha(os.path.join(PR, 'p112/own_9c/p103_p2nodv_s11.pkl'))[:8],
               fragnet_stageA_nb=fsha(os.path.join(KA, 'fragnet/stageA.npz'))[:8],
               fragnet_stageA_p103_jh=fsha(os.path.join(PR, 'p103/s2/p102tables_v1/jh/res/fragnet/stageA.npz'))[:8],
               fragnet_stageA_p102_jh=fsha(os.path.join(PR, 'p102/tables/jh/res/fragnet/stageA.npz'))[:8],
               own_d_full_nb=fsha(os.path.join(KA, 'p103_own_d_full.pt'))[:8],
               own_d_dft_v1=fsha(os.path.join(PR, 'p103/s2/dft_v1/own_d_s11/dft_ema.pt'))[:8])
    assert sha['ranker_harness_nb'] == 'aa48ddfb' and sha['ranker_9c_prime'] == '87fcb3e3', sha
    assert sha['fragnet_stageA_nb'] == sha['fragnet_stageA_p103_jh'] == '1ed8d039', sha
    assert sha['own_d_full_nb'] == '69d7ce7a' and sha['own_d_dft_v1'] == 'd958e250', sha
    sub = os.path.join(PR, 'kaggle_push/casmi26-p128g-src/casmi26-p128g.ipynb')
    s = open(sub).read()
    sub_rk = '87fcb3e3' in s and 'aa48ddfb' not in s
    prep_v1 = json.load(open(os.path.join(PR, 'p103/s2/dft_v1/prep.json')))
    prep_full = json.load(open(os.path.join(PR, 'p103/s3/dft_full_v1/prep.json')))
    return dict(
        sha8=sha,
        harness_nb_ranker_features_equal_9c=bool(list(rk_nb['features']) == list(rk_9c['features'])), n_rank_features=len(rk_9c['features']),
        submission_nb_p128g_reads_9c_prime=bool(sub_rk),
        own_d_dft_v1_hold=dict(n_struct_hold=prep_v1['n_struct_hold'], n_spec_hold=prep_v1['n_spec_hold'], n_pool_excl=prep_v1['n_pool_excl']),
        own_d_full_hold=dict(n_struct_hold=prep_full['n_struct_hold'], n_spec_hold=prep_full['n_spec_hold'], n_pool_excl=prep_full['n_pool_excl']),
        nb_loc=dict(Q=nbloc(c, 9, "QNETS = {7: ('fp_single_all_qfull"), D=nbloc(c, 9, "_FE102 = [os.path.join(P102S_DS, 'p103_own_d_full.pt')]"),
                    fragnet=nbloc(c, 9, "_FRAG102S = os.path.join(P102S_DS, 'fragnet')"), ranker=nbloc(c, 9, "_own102 = os.path.join(P102S_DS, 'p103_p2nodv_s11.pkl')"),
                    ICE=nbloc(c, 15, "ICE_PKG = os.path.dirname(find('casmi26-iceberg"), GL=nbloc(c, 15, "GL_PKG = os.path.dirname(find('casmi26-glacier")),
        note='器の NB の ranker (aa48ddfb、δ′4) は 9c′ (87fcb3e3) と違うが、注入のモードで使うのは特徴の名前の list (RK_FEATS) だけで 141 列は同じ → e1__ の値は変わらない見込み。'
             'C の 150 列は e1_raw 等の経路の点を持たない (p128_make_nb の assert)。守りの e1_raw は lane で 9c′ (p120_feat)、提出 NB p128g も 9c′')


L = {}   # file:line の索引 (表で使う)


def build_locs():
    L.update(
        q_allq_train=loc('scripts/p096_q_chain.sh', '--exclude-keys data/processed/p096/h_set.parquet --drop-j-keys'),
        q_qfull_train=loc('scripts/p102_s4_qfull_chain.sh', '--include-j'),
        d_v1_train=loc('scripts/p102_dft_prep.py', 'X = set() if full else (J | H)'),
        d_full_asset=loc('scripts/p103_s3_assets.py', "src['p103_own_d_full.pt'] = S3 / 'dft_full_v1/own_d_full_s11/dft_ema.pt'"),
        fn_jh_keys=loc('scripts/p102_s1_keys.py', '∪ 読む panel の正解 (E180 400'),
        fn_jh_train=loc('scripts/p102_s1_fragnet.py', "if ver == 'jh' else set()"),
        hj_parts=loc('scripts/p128_h.py', 'def hj_parts'), hj_q=loc('scripts/p128_h.py', "QNETS = {7: ('fp_single_all_q_s7_last.pt'"),
        hj_d=loc('scripts/p128_h.py', "_FE102 = [{HJ_OWN_D!r}]"), hj_apply=loc('scripts/p128_h.py', 'cells = hj_parts(cells)'),
        hj_apply130=loc('scripts/p130_h.py', 'cells = H8.hj_parts('),
        lane_nb=loc('scripts/p128_feat_chain.sh', 'scripts/p103_s3_nbrun.py --nb $P/nb/p128_e1.ipynb'),
        t300_nb=loc('scripts/p130_t300_chain.sh', '--comp $D/p110/panels/mm2a_tims300'),
        t300_z=loc('scripts/p130_t300.py', 'fp_single_all_qfull_s{s}_last.pt'), t300_rk=loc('scripts/p130_t300.py', 'rk = ranker(SP.RANKER_9C)'),
        lane_z_v5=loc('scripts/p116_r0.py', "working/p096_qz.npz"), lane_z_mm2=loc('scripts/p116_r0.py', "p116/mm2z/{lane}.npz"),
        mm2z_qfull=loc('scripts/p116_mm2z.py', 'fp_single_all_qfull_s{s}_last.pt'),
        hj_z=loc('scripts/p117_feat.py', "p096/qz/h_q_s{s}.npz"), j_z=loc('scripts/p117_feat.py', "p096/qz/{lane}_q_s{s}.npz"),
        jc1x_z=loc('scripts/p117_feat.py', "p096/qz/j_alt_q_s{s}.npz"), jc1_z=loc('scripts/p117_feat.py', "p096/qz/{src}_q_s{s}.npz"),
        qz_allq=loc('scripts/p096_r0_chain.sh', '--single $F/fp_single_all_q_s${s}_last.pt'),
        e1raw_lane=loc('scripts/p120_feat.py', 'rk = ranker(SP.RANKER_9C)'),
        e1raw_cap=loc('scripts/p120_feat.py', "assert d['sha']['p103_p2nodv_s11.pkl'][1].startswith('aa48ddfb')"),
        e1raw_hj=loc('scripts/p120_feat.py', "fe = {'j_c1np': 'p120/e1j/e1j.pkl'"), e1raw_none=loc('scripts/p120_feat.py', 'NOE1 = ('),
        e1h=loc('scripts/p120_e1h.py', 'H の割り k の問いの構造'), e1j=loc('scripts/p122_e1j.py', '抜く問い: 今の行のうち'),
        e1jx=loc('scripts/p123_jc1x.py', '--stage e1   : e1_J−'),
        no_e1raw_col=loc('scripts/p128_make_nb.py', "assert not {'e1_raw', 'e1_rank', 'e1_gap', 'pc_z', 'pc_rank'} & set(P128_FEATS)"),
        ranker9c=loc('src/casmi/lanes.py', 'RANKER_9C ='), lanes9=loc('src/casmi/lanes.py', 'V5 ='),
        glice=loc('scripts/p120_feat.py', '点の出どころ: 9 lane = v5 の保存'),
        comp_v5=loc('scripts/p114_spec.py', "comp = json.load(open(os.path.join(root, 'run.json')))['comp']"),
        comp_mm2=loc('scripts/p114_spec.py', "comp=os.path.join(PR, 'p111/judge/comp', name)"),
        comp_jnp=loc('scripts/p100_rows.py', "'jnp_c1': os.path.join(MAIN, 'processed/p093/diag/jnp_c1/comp')"),
        mask_lane=loc('scripts/p128_h.py', "if tr == 'lane':"),
        mask_h=loc('scripts/p128_h.py', "if lane == 'h':"),
        mask_hc1=loc('scripts/p128_h.py', "msk[rr[np.isin(L.lib[rr], tr['libs'])]] = True"),
        mask_hc1x=loc('scripts/p128_h.py', 'msk[xr] = True'),
        c1x_table=loc('scripts/p128_h.py', 'def c1x_table'),
        mask_j=loc('scripts/p128_h.py', "msk[z['jrows']] = True"), mask_jreadd=loc('scripts/p128_h.py', 'msk[xr] = False'),
        mask_jc2=loc('scripts/p130_h.py', '隠し方'),
        a_hc1_cand=loc('scripts/p117_feat.py', 'cand = rows[(~np.isin(libc[rows], list(qlibs))) & np.isin(modes[rows], list(qmodes))]'),
        a_hc1_cap=loc('scripts/p117_feat.py', 'keep = np.sort(rng.choice(cand, min(C1_CAP, len(cand)), replace=False))'),
        a_hc1_r95=loc('scripts/p117_feat.py', "keep = np.asarray(dd[C1_DEDUP['mode']], np.int64)"),
        a_h_c2=loc('scripts/p117_feat.py', 'spec_of[mid] = dict(own=own, cls=2'),
        a_hJ=loc('scripts/p117_feat.py', 'J の key も library と train の部分から抜く'),
        a_jc1=loc('scripts/p117_feat.py', 'ref = ref[ref.in_cap10]'),
        a_jc1x=loc('scripts/p117_feat.py', "p123/jc1x/draws.pkl"),
        jc1_hide=loc('scripts/p122_jc1_prep.py', 'jrows = np.flatnonzero(np.isin(lib_key, list(J)))'),
        jc1_readd=loc('scripts/p122_jc1_prep.py', 'ref = ref[ref.in_cap10]'),
        cap10_def=loc('scripts/make_split.py', '~pl.col("ingest_lib").is_in(TIMS_LIBS)'), cap10_draw=loc('scripts/make_split.py', 'capped.extend('),
        jc1x_r95=loc('scripts/p123_jc1x_count.py', 'R95 = copy_pk'), jc1x_cap=loc('scripts/p123_jc1x_count.py', '写しでない候補から ≤ 10 本'),
        r95_def=loc('scripts/p122_k1.py', 'R_copy = copy_pk'),
        mm2_dup=loc('scripts/p110_panel.py', '候補構造 = train にあり・J と H に無く・train 重複でない spectrum'),
        mm2_tims=loc('scripts/p110_panel.py', 'tims300 = A から seed 固定の 300 分子'),
        t9_cur=loc('scripts/p111_train.py', "Q = Q[Q['drop'] == '']"), t9_pos=loc('scripts/p100_train.py', 'and Y[k].any()]'),
        t9_B=loc('scripts/p112_train9c.py', "rec = pickle.load(open(os.path.join(TR.ROWS, 'mm2b_k0.pkl'), 'rb'))"),
        t9_w=loc('scripts/p112_train9c.py', 'c = W * nC / nB'),
        clusters=loc('scripts/p110_panel.py', 'def clusters'),
    )


# ---------------------------------------------------------------- 鍵の集合
def keyset_load():
    g = pd.read_parquet(f'{SPLIT}/groups.parquet', columns=['group_id', 'fold', 'np_score', 'metric_key', 'ik14_rdkit', 'normalized_smiles'])
    J = set(g.metric_key[g.fold.astype(str) == 'J'].dropna())
    H = set(pd.read_parquet(f'{PR}/p096/h_set.parquet').metric_key)
    TR = set(pd.read_parquet(f'{PR}/p100/train_mkeys.parquet').mkey.dropna())
    FX = pd.read_parquet(f'{PR}/p102/s1/exclude_keys.parquet')
    MSG = set(pd.read_parquet(f'{PR}/p003/msg_keys.parquet').key)
    assert len(J) > 3000 and len(H) > 1900 and len(TR) > 270000 and len(FX) > 7000, (len(J), len(H), len(TR), len(FX))
    return g, J, H, TR, FX, MSG


def eval_sets():
    """評価の組の正解の SMILES (分子ごと)。key は G.keys_of で casmi.metric"""
    S = {}
    mem = pd.read_parquet(f'{PR}/p114/member.parquet', columns=['lane', 'molecule_id', 'smiles'])
    for l, d in mem.groupby('lane'):
        S[l] = d.smiles.astype(str).tolist()
    jn = pd.read_parquet(f'{PR}/p096/panels/j_np/truth.parquet')
    S['J-c1np (= J-np 250 = np-examples)'] = jn.smiles.astype(str).tolist()
    ja = pd.read_parquet(f'{PR}/p096/panels/j_alt/truth.parquet'); ja['molecule_id'] = ja.molecule_id.astype(str)
    dr = pickle.load(open(f'{PR}/p123/jc1x/draws.pkl', 'rb'))
    keep = {str(m) for m, v in dr.items() if len(v['keep'])}
    assert len(keep) == 502, len(keep)
    S['J-c1x'] = ja.smiles[ja.molecule_id.isin(keep)].astype(str).tolist()
    S['J-alt'] = ja.smiles.astype(str).tolist()
    S['J-e180'] = pd.read_parquet(f'{PR}/p096/panels/j_e180/truth.parquet').smiles.astype(str).tolist()
    S['tims300'] = pd.read_parquet(f'{PR}/p110/panels/mm2a_tims300/truth.parquet').smiles.astype(str).tolist()
    S['H'] = pd.read_parquet(f'{PR}/p096/panels/h/truth.parquet').smiles.astype(str).tolist()
    hc = pd.read_parquet(f'{PR}/p123/featc/h_c1.parquet', columns=['molecule_id']).molecule_id.astype(str).unique()
    ht = pd.read_parquet(f'{PR}/p096/panels/h/truth.parquet'); ht['molecule_id'] = ht.molecule_id.astype(str)
    S['h_c1″'] = ht.smiles[ht.molecule_id.isin(set(hc))].astype(str).tolist()
    S['MB116'] = pd.read_parquet(f'{PR}/p033/panels/mb116/truth.parquet').smiles.astype(str).tolist()
    assert len(S['J-c1np (= J-np 250 = np-examples)']) == 250 and len(S['J-alt']) == 1500 and len(S['tims300']) == 300, {k: len(v) for k, v in S.items()}
    return S


# ---------------------------------------------------------------- HOLDX の材料と gnps の印 (p133 の式の再現)
def holdx_material(g, H, MSG, mem_smis, jn_smis, J_smis):
    r = pd.read_parquet(f'{SPLIT}/rows.parquet', columns=['row', 'group_id', 'fold', 'ingest_lib', 'label_conflict'])
    ex = set(pd.read_parquet(f'{SPLIT}/excluded_rows.parquet')['row'])
    meta = pd.read_parquet(f'{PR}/train_meta.parquet', columns=['row', 'num_peaks', 'instrument_type'])
    rc = r[~r.label_conflict.fillna(False).astype(bool) & ~r.row.isin(ex)].merge(meta, on='row')
    rc = rc[rc.num_peaks > 0]
    g = g.drop_duplicates('group_id')
    f04 = g[g.fold.astype(str).isin(list('01234'))]
    rk_p = set(v for v in G.keys_of(mem_smis + jn_smis).values() if v)
    rk_J = set(v for v in G.keys_of(J_smis).values() if v)
    fp_p, fp_J = G.fps(mem_smis + jn_smis), G.fps(J_smis)
    # f_wide.py:30-48 (np ≥ 0.48・兄弟を除く。key は metric_key だけ) → 12,152
    tr = f04[~f04.metric_key.isin(H) & ~f04.metric_key.isin(MSG)]
    tr = tr[tr.group_id.isin(set(rc.group_id))]
    B = tr[tr.np_score >= 0.48].copy()
    FS = G.fps(B.normalized_smiles.astype(str).tolist())
    sib = (B.metric_key.isin(rk_p) | (np.nan_to_num(G.maxsim(FS, fp_p)) >= 0.85)) | (B.metric_key.isin(rk_J) | (np.nan_to_num(G.maxsim(FS, fp_J)) >= 0.85))
    S = B[~sib.values]
    assert len(S) == 12152, len(S)
    log('HOLDX 天然物型の材料', len(S))
    # k_hidden_tims.py:30,43,62-67 (gnps かつ ToF) → 1,187 / 照合の前 1,846
    ht_g = set(rc.group_id[(rc.ingest_lib == 'gnps') & (rc.instrument_type == 'ToF')])
    Sh = S[S.group_id.isin(ht_g)]
    pre = f04[(f04.np_score >= 0.48) & f04.group_id.isin(ht_g)]
    assert len(Sh) == 1187 and len(pre) == 1846, (len(Sh), len(pre))
    # g_e180.py:33-56 ('all' の after_sib の other_lib、key は metric_key か ik14_rdkit) → 2,244。兄弟の判定は構造ごとなので other_lib に先に絞る
    e180g = set(rc.group_id[rc.ingest_lib == 'enveda-180'])
    te = f04[~f04.metric_key.isin(H) & ~f04.metric_key.isin(MSG) & f04.group_id.isin(e180g)].copy()
    nl = rc[rc.group_id.isin(set(te.group_id))].groupby('group_id').ingest_lib.nunique()
    te = te[te.group_id.map(nl).fillna(0).astype(int) >= 2].copy()
    FE = G.fps(te.normalized_smiles.astype(str).tolist())
    kp = te.metric_key.isin(rk_p) | te.ik14_rdkit.isin(rk_p); kj = te.metric_key.isin(rk_J) | te.ik14_rdkit.isin(rk_J)
    sx = (kp | (np.nan_to_num(G.maxsim(FE, fp_p)) >= 0.85)) | (kj | (np.nan_to_num(G.maxsim(FE, fp_J)) >= 0.85))
    E = te[~sx.values]
    assert len(E) == 2244, len(E)
    log('HOLDX enveda-180 (別の library あり)', len(E))
    pick = lambda d: list(zip(d.metric_key.astype(str), d.normalized_smiles.astype(str)))
    return {'HOLDX 天然物型 12,152 (f_wide)': pick(S), 'HOLDX enveda-180 2,244 (g_e180)': pick(E),
            'gnps の印 material_ht 1,187': pick(Sh), 'gnps の印 pre_fold04_np048 1,846': pick(pre)}


# ---------------------------------------------------------------- (d) 9c′ の学習の問い
def train9c_structs():
    Q = pd.read_parquet(f'{PR}/p103/s2/queries_v1.parquet')
    Q = Q[Q['drop'] == ''].reset_index(drop=True)                                   # p111_train.cur_rows
    Y, _ = pickle.load(open(f'{PR}/p103/s2/p2/labels_own.pkl', 'rb'))
    mids = set(Q.molecule_id)
    keys = [k for k in Y if k[0] in mids and k[1] in ('c1', 'c2', 'c3') and Y[k].any()]   # p100_train.matrix (rec の有無は labels と同じ前提)
    assert len(keys) == 6694, len(keys)                                             # p112_train9c.build の nC
    used = {k[0] for k in keys}
    cur = Q[Q.molecule_id.isin(used)]
    rec = pickle.load(open(f'{PR}/p111/rows/mm2b_k0.pkl', 'rb'))['rec']
    bi = {m for m, r in rec.items() if r['M'] is not None}
    assert len(bi) == 1180, len(bi)                                                 # train9c.json の n_B
    tb = pd.read_parquet(f'{PR}/p111/panels/mm2b_k0/truth.parquet'); tb = tb[tb.molecule_id.astype(str).isin(bi)]
    T = pd.concat([pd.DataFrame(dict(src=cur.panel.map({'h': 'H', 'j_e180': 'J-e180'}), smiles=cur.truth_smiles.astype(str), stored_key=cur.truth_key.astype(str))),
                   pd.DataFrame(dict(src='MM2-B', smiles=tb.smiles.astype(str), stored_key=tb.key.astype(str)))], ignore_index=True)
    K = G.keys_of(T.smiles.tolist()); T['key'] = T.smiles.map(K)
    agree = float((T.key == T.stored_key).mean())
    assert agree > 0.99, agree
    os.makedirs(MID, exist_ok=True)
    T.to_parquet(os.path.join(MID, 'train9c_structs.parquet'), index=False)
    n = T.src.value_counts().to_dict()
    log('9c′ の学習の問いの構造', n)
    return T, dict(n_questions_by_src={k: int(v) for k, v in n.items()}, n_groups_cur=len(keys), n_unique_keys=int(T.key.nunique()),
                   key_agree_stored=round(agree, 5), src_files=['data/processed/p103/s2/queries_v1.parquet (drop == \'\')', 'data/processed/p103/s2/p2/labels_own.pkl',
                                                            'data/processed/p111/rows/mm2b_k0.pkl (M が有る問い)', 'data/processed/p111/panels/mm2b_k0/truth.parquet'])


def overlap(T, items, name):
    """items = [(key, smiles)]。key 一致・直接の Tc ≥ 0.85・塊 (学習 ∪ 対象の union-find、key 一致も同じ塊) の数と、学習の源ごとの内訳"""
    from rdkit import Chem
    tk = set(T.key.dropna())
    ok_t = [Chem.MolFromSmiles(s) is not None for s in T.smiles]
    Tt = T[ok_t]
    keys = [k for k, _ in items]; smis = [s for _, s in items]
    ok = [Chem.MolFromSmiles(s) is not None for s in smis]
    n = len(items)
    res = dict(n=n, n_unparsable=int(n - sum(ok)), key_eq=int(sum(1 for k in keys if k in tk)))
    fa = G.fps([s for s, o in zip(smis, ok) if o])
    ms = {src: np.nan_to_num(G.maxsim(fa, G.fps(d.smiles.tolist()))) for src, d in Tt.groupby('src')}
    mall = np.max(np.vstack(list(ms.values())), 0)
    res['tc_ge085_direct'] = int((mall >= 0.85).sum())
    res['by_src'] = {src: dict(key_eq=int(sum(1 for k in keys if k in set(T.key[T.src == src]))), tc_ge085_direct=int((m >= 0.85).sum())) for src, m in ms.items()}
    # 塊: p110_panel.clusters (Tc ≥ 0.85 の union-find ∪ 同じ group_id)。group_id = metric key (key 一致を同じ塊に)
    kk = list(Tt.key.astype(str)) + [k for k, o in zip(keys, ok) if o]
    ss = list(Tt.smiles) + [s for s, o in zip(smis, ok) if o]
    cl, _ = P110.clusters(kk, ss, kk)
    nt = len(Tt)
    tcl = set(cl[:nt].tolist())
    res['cluster_with_train'] = int(sum(1 for c in cl[nt:] if c in tcl))
    log('重なり', name, res['n'], res['key_eq'], res['tc_ge085_direct'], res['cluster_with_train'])
    return res


# ---------------------------------------------------------------- (b) データの確かめ
def b_checks(S, J, H, TR, FX, MSG):
    out = {}
    # 正解の key が各除外・train に入る数 (組ごと)
    allk = G.keys_of([s for v in S.values() for s in v])
    fxk = set(FX.metric_key)
    fx_src = FX.groupby('src').size().to_dict()
    inc = {}
    for nm, sm in S.items():
        ks = [allk.get(s) for s in sm]
        ks = [k for k in ks if k]
        inc[nm] = dict(n=len(sm), n_key=len(ks), in_train=sum(k in TR for k in ks), in_J_or_H=sum((k in J) or (k in H) for k in ks),
                       in_fragnet_jh_excl=sum(k in fxk for k in ks), in_msg_all_incl_test=sum(k in MSG for k in ks))   # p003/msg_keys = MSG の train ∪ val ∪ test (28,895 key)。train ∪ val だけの数は k3.json/g0.json
    out['truth_vs_excl'] = inc
    out['fragnet_jh_exclude_by_src'] = {k: int(v) for k, v in fx_src.items()}
    # jnp_c1 の comp の library: lib ごとの行の数の差 (全 train − comp)
    import pyarrow.parquet as pq
    def libc(p):
        return pd.Series(pq.read_table(p, columns=['ingest_lib']).column(0).to_pylist()).value_counts()
    a = libc(os.path.join(ROOT, 'data/raw/train.parquet')); b = libc(os.path.join(PR, 'p093/diag/jnp_c1/comp/train.parquet'))
    d = (a - b.reindex(a.index).fillna(0)).astype(int)
    out['jnp_c1_comp_removed_rows_by_lib'] = {k: int(v) for k, v in d[d != 0].items()}
    out['jnp_c1_comp_rows'] = int(b.sum()); out['train_rows'] = int(a.sum())
    for nm in ('mm2a_0', 'mb32', 'rest_0'):
        out[f'{nm}_comp_train_is_full_train'] = os.path.realpath(os.path.join(PR, 'p111/judge/comp', nm, 'train.parquet') if nm != 'rest_0'
                                                                  else os.path.join(PR, 'p105/s1/comp/rest_0/train.parquet')) == os.path.realpath(os.path.join(ROOT, 'data/raw/train.parquet'))
    out['tims300_comp_train_is_full_train'] = os.path.realpath(os.path.join(PR, 'p110/panels/mm2a_tims300/train.parquet')) == os.path.realpath(os.path.join(ROOT, 'data/raw/train.parquet'))
    # 戻す参照の本数 (e1 の側の readd)
    for nm, p in (('J-c1np', 'p122/jc1/readd.parquet'), ('J-c1x', 'p123/jc1x_e1/readd.parquet')):
        x = pd.read_parquet(os.path.join(PR, p)); c = x.groupby('molecule_id').size()
        out[f'{nm}_readd_per_q'] = dict(n_q_with_readd=int(len(c)), median=float(c.median()), max=int(c.max()), le10=bool(c.max() <= 10))
    jq = pd.read_parquet(os.path.join(PR, 'p122/jc1/queries.parquet'))
    out['J-c1np_readd_zero_q'] = int((jq.n_readd == 0).sum())
    # h_c1″ の e1 の側 (p128_h): 正解の構造の行のうち問いの library の外 − R95 の行 = e1 で見える参照の本数。A の側は ≤ 10 (p117_feat C1_CAP)
    meta = pd.read_parquet(os.path.join(PR, 'p042/local/mb116/kroot/kaggle/working/work/spec_meta.parquet'), columns=['sid', 'lib'])
    sid = meta.sid.values; lib = meta.lib.values
    o = np.argsort(sid, kind='stable'); ss = sid[o]
    Q = pd.read_parquet(os.path.join(PR, 'p103/s2/queries_v1.parquet')); Q = Q[Q.panel == 'h'].set_index('molecule_id')
    hc = pd.read_parquet(os.path.join(PR, 'p123/featc/h_c1.parquet'), columns=['molecule_id']).molecule_id.astype(str).unique()
    x1 = pd.read_parquet(os.path.join(PR, 'p122/e1c1/extra.parquet')); x2 = pd.read_parquet(os.path.join(PR, 'p123/e1c1/extra.parquet'))
    X = {m: set(g.row) for m, g in x1.groupby(x1.molecule_id.astype(str))}
    X.update({m: set(g.row) for m, g in x2.groupby(x2.molecule_id.astype(str))})
    vis = []
    for m in hc:
        r = Q.loc[m]
        hs = [int(v) for v in r.hide_sids]
        if not hs:
            continue
        rr = np.concatenate([o[np.searchsorted(ss, v, 'left'):np.searchsorted(ss, v, 'right')] for v in hs])
        keep = rr[~np.isin(lib[rr], list(r.libs))]
        vis.append(len(set(keep.tolist()) - X.get(m, set())))
    vis = np.asarray(vis)
    assert len(vis) > 200, len(vis)
    out['h_c1pp_e1_visible_truth_refs'] = dict(n_q=int(len(vis)), median=float(np.median(vis)), q90=float(np.percentile(vis, 90)), max=int(vis.max()),
                                               frac_gt10=round(float((vis > 10).mean()), 4), frac_zero=round(float((vis == 0).mean()), 4),
                                               note='p128_h の h_c1 の隠し (問いの library の正解の行 + R95・R95x の行) の後に library に残る正解の構造の行。'
                                                    'A の集合の側 (p117_feat) は ≤ 10 本・同じ極性・窓の内に絞る')
    return out


# ---------------------------------------------------------------- (a)(b) の表
def tables():
    QQ = 'qfull (train 全量、20df0f25 ほか)'; QA = 'all_q (J ∪ H 抜き、p096 の 4 本 651a3b17 ほか)'
    DF = 'own D full 69d7ce7a (train 全量)'; DV = 'own D dft_v1 d958e250 (J ∪ H 抜き)'
    FN = 'fragnet jh 1ed8d039 (J ∪ H ∪ E180 1,572 ∪ MB116 ∪ J-np 抜き、全組で同じ)'
    GI = 'MSG 公式 ckpt (GLACIER 9192e4c2・ICEBERG deef0451/c49e330e、全組で同じ)'
    lane_e1 = dict(Q=f"{QQ} — {L['lane_nb']} → 器の NB {PC['nb_loc']['Q']} (hj_parts をかけない {L['hj_apply']})",
                   D=f"{DF} — {PC['nb_loc']['D']}", fragnet=f"{FN} — {PC['nb_loc']['fragnet']}")
    hj_e1 = dict(Q=f"{QA} — {L['hj_parts']} の置換 {L['hj_q']}", D=f"{DV} — {L['hj_d']}", fragnet=f"{FN} — 器の NB {PC['nb_loc']['fragnet']} (hj_parts は替えない)")
    rk_note = '注入の NB の ranker は aa48ddfb (特徴の名前だけ、9c′ と同じ 141 列) ' + PC['nb_loc']['ranker']
    T = {}
    for l, z in (('mm2a_0〜2', f"A の fz = {QQ} ({L['lane_z_mm2']} ← {L['mm2z_qfull']})"),
                 ('mb32・e180_400・rest_0〜2・jnp_c1', f"A の fz = {QQ} (v5 の run の p096_qz、{L['lane_z_v5']})")):
        T[l] = dict(e1__=lane_e1, A_fz=z, e1_ranker=f"e1_raw (守り) = 9c′ 87fcb3e3 ({L['e1raw_lane']}、capture は qfull・own D full の NB {L['e1raw_cap']})。{rk_note}",
                    GL_ICE=f"{GI} (lane は v5 の保存、{L['glice']})")
    T['tims300'] = dict(e1__=dict(Q=f"{QQ} — {L['t300_nb']} (hj_parts なし)", D=DF, fragnet=FN), A_fz=f"{QQ} ({L['t300_z']})",
                        e1_ranker=f"9c′ ({L['t300_rk']})", GL_ICE=f'{GI} (MM2-A のまま、p130_t300 docstring)')
    T['h・h_c1″ (H の OOF)'] = dict(e1__=hj_e1, A_fz=f"{QA} ({L['hj_z']} ← {L['qz_allq']})",
                                   e1_ranker=f"e1_raw = 9c′ の経路を H の割りごとに学び直した OOF ({L['e1raw_hj']}・{L['e1h']})", GL_ICE=f'{GI} (p120/glice の chunk)')
    T['J-c1np'] = dict(e1__=hj_e1, A_fz=f"{QA} ({L['jc1_z']})", e1_ranker=f"e1_raw = e1_J− (J と J-e180 の問いを抜いて学び直し、{L['e1j']})", GL_ICE=GI)
    T['J-c1x'] = dict(e1__=hj_e1, A_fz=f"{QA} ({L['jc1x_z']})", e1_ranker=f"e1_raw = e1_J− の作り直し ({L['e1jx']})", GL_ICE=GI)
    T['J-np(c2)・J-alt(c2)・J-e180(c2) (PROP-130)'] = dict(e1__=dict(Q=f"{QA} — {L['hj_apply130']}", D=DV, fragnet=FN), A_fz=f"{QA} ({L['j_z']})",
                                                         e1_ranker=f"e1_raw 無し ({L['e1raw_none']})", GL_ICE=GI)
    T['_C の列'] = f"C (δ) の 150 列は e1_raw・e1_rank・e1_gap を持たない ({L['no_e1raw_col']})。e1 の ranker の版は守りの e1top と表の旗にだけ効く"
    B = {
        'mm2a_0〜2': dict(lib_ref=f"何も外さない: comp の train = 全 train ({L['comp_mm2']}、train.parquet → data/raw/train.parquet)。e1 は模擬なし ({L['mask_lane']})。問いは MultiMS2 の train 重複でない spectrum ({L['mm2_dup']})",
                          upstream=f"Q qfull・own D full は何も外さない ({L['q_qfull_train']}・{L['d_full_asset']})。fragnet jh は J ∪ H ∪ 読む panel (MM2-A を含まない、{L['fn_jh_keys']}) → MM2-A の正解は学習内。9c′ は MM2-B (塊で半分、別の構造) で学ぶ"),
        'tims300': dict(lib_ref=f"mm2a と同じ (全 train、{L['t300_nb']})。装置の印だけ timsTOF ({L['mm2_tims']})", upstream='mm2a と同じ'),
        'jnp_c1': dict(lib_ref=f"enveda-np-examples の行だけを library から外す (他 lib の同じ構造の参照は全部残る、上限なし): comp = p093/diag/jnp_c1/comp ({L['comp_jnp']}・{L['comp_v5']})。数は data_checks.jnp_c1_comp_removed_rows_by_lib",
                       upstream=f"Q qfull・own D full は何も外さない (正解 250 とも学習内)。fragnet jh は J-np を外す ({L['fn_jh_keys']}) → fragnet だけ学習外"),
        'J-c1np': dict(lib_ref=f"J の全構造 (3,250) の spectrum を全 lib から隠し ({L['jc1_hide']}・{L['mask_j']})、jc1_reference の in_cap10 (timsTOF 以外の lib の同じ構造、seed 固定 ≤ 10 本、写しの検査なし、{L['cap10_def']}・{L['cap10_draw']}) だけ戻す ({L['jc1_readd']}・{L['mask_jreadd']})。A の集合も同じ ({L['a_jc1']})",
                       upstream=f"Q all_q・own D dft_v1 は J ∪ H を構造ごと外す ({L['q_allq_train']}・{L['d_v1_train']})、fragnet jh も J を外す。e1_raw は e1_J−"),
        'J-c1x': dict(lib_ref=f"J の全構造を隠し、正解の構造の行のうち問いの library と別・同じ極性・窓の内から R95 の写し ({L['r95_def']}) を除いて ≤ 10 本 (種 crc32(id+'#p123x')) を戻す ({L['jc1x_r95']}・{L['jc1x_cap']}・{L['a_jc1x']})。e1 の側は p123/jc1x_e1 の readd ({L['mask_jreadd']})",
                      upstream='J-c1np と同じ (J ∪ H を構造ごと外す)'),
        'h_c1″ (H の C1)': dict(lib_ref=f"A の集合: 正解の構造の行を全 lib から抜き、問いの library と別・同じ極性・窓の内から ≤ 10 本を戻す ({L['a_hc1_cand']}・{L['a_hc1_cap']})、R95・R95x の写しを除いた抽出 ({L['a_hc1_r95']})。J の key も抜く ({L['a_hJ']})。"
                                         f"**e1 の側 (p128_h) は別の作り**: 問いの library の正解の行と R95・R95x の行だけを隠し ({L['mask_hc1']}・{L['mask_hc1x']}・{L['c1x_table']})、別の lib の正解の参照は上限なしで見える。J の構造も見える",
                               upstream=f"Q all_q・own D dft_v1・fragnet jh は H を構造ごと外す ({L['q_allq_train']}・{L['d_v1_train']}・{L['fn_jh_keys']})。e1_raw は H の割りを抜いた OOF ({L['e1h']})"),
        'h (H の C2、参考)': dict(lib_ref=f"正解の構造の行を全部隠す (e1: {L['mask_h']}、A: {L['a_h_c2']})。A の側は J の key も抜くが e1 の側は J が見える", upstream='h_c1″ と同じ'),
    }
    return T, B


PC = {}


def main():
    build_locs()
    PC.update(parts_check())
    log('部品の sha と NB の文字列 ok')
    g, J, H, TR, FX, MSG = keyset_load()
    S = eval_sets()
    T9, t9meta = train9c_structs()
    bc = b_checks(S, J, H, TR, FX, MSG)
    log('(b) のデータの確かめ ok')
    mem = pd.read_parquet(f'{PR}/p114/member.parquet', columns=['smiles']).smiles.astype(str).tolist()
    jn = pd.read_parquet(f'{PR}/p096/panels/j_np/truth.parquet').smiles.astype(str).tolist()
    Jall = pd.concat([pd.read_parquet(f'{PR}/p096/panels/{l}/truth.parquet') for l in ('j_alt', 'j_e180', 'j_np')]).smiles.astype(str).tolist()
    HX = holdx_material(g, H, MSG, mem, jn, Jall)
    ov = {}
    K = G.keys_of([s for v in S.values() for s in v])
    for nm, sm in S.items():
        ov[nm] = overlap(T9, [(K.get(s) or '', s) for s in sm], nm)
    for nm, it in HX.items():
        ov[nm] = overlap(T9, it, nm)
    TA, TB = tables()
    out = dict(
        prop='PROP-134 ① 監査 (a)(b)(d)', script='scripts/p134/audit_a.py',
        cite=dict(k3='experiments/evidence/p128-k/k3.json (9 lane・h・h_c1・J の正解の train・MSG の内の数、部品の非対称)',
                  g0='experiments/evidence/p130-g0/g0.json (H・J の MSG の内・9 lane との兄弟)'),
        parts=PC, a_table=TA, b_table=TB, data_checks=bc,
        d_train9c=dict(meta=t9meta, def_=f"{L['t9_cur']}・{L['t9_pos']}・{L['t9_B']}、B の行の重み c = 0.15 × 6,694 / 1,180 = 0.851 ({L['t9_w']})",
                       overlap_method=f"key = casmi.metric (G.keys_of)。直接 = ECFP4 2048 の Tc の最大 ≥ 0.85。塊 = {L['clusters']} を (学習 ∪ 対象) にかけ group_id = key",
                       overlap=ov),
        locs=L, secs=round(time.time() - T0))
    os.makedirs(EV, exist_ok=True)
    json.dump(out, open(os.path.join(EV, 'a_codepaths.json'), 'w'), indent=1, ensure_ascii=False, default=lambda x: x.item() if hasattr(x, 'item') else str(x))
    log('DONE', os.path.join(EV, 'a_codepaths.json'))


if __name__ == '__main__':
    main()
