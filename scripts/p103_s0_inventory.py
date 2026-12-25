"""PROP-103 段 0: 中間ファイルの棚卸しの表 (行ごとの「作るコード・許可データ・自前で作り直す手段・費用・s_i」) と、s と価値の引き直し。
s_i の付け方と線は ledger p103-rule (棚卸しの前に登録)。行の根拠は experiments/evidence/p103-s0/ の trace_files.json (strace で
/kaggle/input の下で開いたファイル)・g0c*.json・fp6930.json・pcl_full.json と各 Dataset の card (10-24 に API で取得)。
出力: experiments/evidence/p103-s0/inventory.json
"""
import json, math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'experiments/evidence/p103-s0'

# ---- 範囲の内 (δ′ で自前の builder に置き換える。s に入れない)
IN_SCOPE = [
    dict(id='I1', file='v2-pool pool_meta.parquet', reader='engine 1・枠 (pc_runner の pool に無い key・best_pool_fz)', code='無し (card "No source code")',
         data='train + COCONUT', remedy='pool_v1 (自前 scripts/p002_candidates.py) + 自前の builder', note='段 1〜3 の本体'),
    dict(id='I2', file='v2-pool pool_fp.npy', reader='engine 1・枠', code='関数 (MIT chem.raw_fingerprint + fp_bits)',
         data='同上', remedy='自前の loop', note='v2-pool の SMILES に当てると 710,701 行の 99.9997% が完全一致 (bit の差 835、g0c.json match_v2pool_fwd)'),
    dict(id='I3', file='v2-pool fp_bits.npy (10,226)', reader='engine 1・枠・Q・D', code='**再現**: MIT structs.select_bits (200,000 抜き取り・default_rng(0)・頻度 [0.005, 0.995])',
         data='train.parquet だけ', remedy='規則を自前のコード (MIT の写し) にして据え置き', note='gate 0-c 通過 (Jaccard 1.0、rdkit 2025.3.6・2026.3.3 とも)'),
    dict(id='I4', file='v2-pool pool_frag_mass/off.npy', reader='engine 1', code='関数 (MIT frag.fragments_for_smiles)', data='同上', remedy='自前の loop', note=''),
    dict(id='I5', file='v2-pool train_structs.parquet・train_fp_sel.npy', reader='engine 1・δ の行', code='行・順・SMILES・n_spec は train.parquet の inchikey14 の初出順で再現 (275,810 行一致)。train_fp_sel = raw[:, fp_bits] が全行一致',
         data='train', remedy='自前の builder (formula・mass・key 等の列は段 1 の gate 0-b で照合)', note=''),
    dict(id='I6', file='v4b res/analog_struct/{pool,train}_* (14)', reader='engine 1 の fe_v4', code='関数 (MIT analog_struct)、builder は同梱されず', data='✓', remedy='自前の loop', note=''),
    dict(id='I7', file='v4b res/frag2/{pool_cap,pool_f1_*}・caps.txt', reader='同上', code='関数 (MIT fragcaps・frag2)、builder は同梱されず', data='✓', remedy='自前の loop', note=''),
    dict(id='I8', file='v4b res/fragnet/rec_* (5)', reader='同上', code='関数 (MIT fragnet)', data='✓', remedy='自前の loop', note=''),
    dict(id='I9', file='v4b res/fragnet countsA/featB/stageA/stageB/sets.pkl・derivation prior_tables.pkl', reader='同上',
         code='δ で自作 (PROP-102 段 1、probe v2 の NB はまだ Ahmed の表を読む)', data='sets の decoy・derivation の親が v2-pool', remedy='pool_v1 で作り直す', note='parity_fixture.pkl は self_test でだけ読む (記録)'),
    dict(id='I10', file='知名度 pool_lsid/pool_lpmid.npy (v2-pool の行順)', reader='cell 10', code='公開 build_pop.py (dmitrii、公開版に同梱、手元の写しには無い)', data='PubChem',
         remedy='自前の scripts/p035_build_pop.py の手順を pool_v1 の行順に (CID → key の対応は自前の pubchem_idx から)', note='Q3 解決: build_pop.py は公開 Dataset v4 に同梱 (README「both included」)'),
    dict(id='I11', file='δ の学習行・ranker (p102_own_d_fix.pkl・δ4)', reader='cell 9', code='自前', data='候補が v2-pool', remedy='pool_v1 で作り直す', note=''),
    dict(id='I12', file='Q (casmi26-p096-q)', reader='枠・engine 1', code='自前', data='✓', remedy='そのまま', note='bit 空間は I3 (再現済み)'),
    dict(id='I13', file='自前の D', reader='engine 1', code='自前', data='decoy = v2-pool (レビュー B4)', remedy='pool_v1 の decoy で学び直す', note='probe v2 の NB は Ahmed の fe_D を読む (δ4 で自前の D に替わる)'),
]

# ---- 範囲の外 (s_i を付ける)。s_i: 1 = 自前のコード、または公開のコードを自分で回して同じファイル / 0.5 = 公開のコードはあるが回していない・一部の列が未束縛 / 0 = 作るコードが無い
OUT_SCOPE = [
    dict(id='O1', file='Ahmed casmi26-pubchem-tier (pc_smiles/pc_mass/pc_off、105.9M 行、写し casmi26-p026-pctier)', reader='枠 (pc_runner の PC_DIR)・cell 1',
         code='無し (card は 1 文: CID-SMILES + CID-Mass、stereo 除去、CHNOPS + halogen、150〜1,250 Da)', data='PubChem (可)', s_i=0.0,
         remedy='自前の pubchem_idx (scripts/p006_build_pubchem.py、PROP-035) を pctier の形に組み直す。τ′_Q (653・143) は pctier で合わせた値 → 枠の r-meter を回し直す',
         cost_days=(1.0, 1.5), d_prior=(-0.010, 0.005), group='E1'),
    dict(id='O2', file='dmitrii 知名度 pc_lsid/pc_lpmid.npy (pctier の行順)', reader='枠 (cell 4 の V17_PATCH、CASMI_POP_DIR)',
         code='公開 build_pop.py (公開 Dataset v4 に同梱、回していない)。行順が O1 に従属', data='PubChem (可)', s_i=0.5,
         remedy='O1 を替えるなら自前の scripts/p035_build_pop.py (自前 pubchem_idx の行順、PROP-035 で作成済み) → 1', cost_days=(0.25, 0.5), d_prior=(0.0, 0.0), group='E1'),
    dict(id='O3', file='prvsiyan coconut-casmi26-candidates (coco_meta.pkl/coco_fp.npy/coco_mass.npy、436,389 行)', reader='engine 2 (pv.py の pool)・cell 12/13 の健全性 (key の集合)',
         code='公開 (GitHub cubres reproduction/legacy-v2/public_source の build_coconut.py・build_pool.py・build_fps.py は byte 保存の元のコード、export の wrapper は復元)。入力は COCONUT 09-2026 の CSV (手元に無い、手元は 10-2026)。回していない。SMILES からの FP は自前のコードで 2,000 行中 0.9985 一致 (p084-g0)',
         data='COCONUT (CC0/CC BY)', s_i=0.5,
         remedy='pool_v1 の COCONUT 部分 (2026-10) を自前の fingerprints_pub で engine 2 の形に → 1 (派生 ③)', cost_days=(0.5, 1.0), d_prior=(-0.005, 0.005), group='E2'),
    dict(id='O4', file='prvsiyan fp_bits.npy (6,930 bit、engine 2・BIO・PCL の bit 空間)', reader='engine 2',
         code='**再現**: prvsiyan の公開の元のコードの規則 (Morgan r2/r3 4096 + RDKit path 2048 + MACCS 167、全 train 構造で頻度 [0.005, 0.995]) を自前で train 構造に当てて同じ 6,930 bit (Jaccard 1.0、両 rdkit、fp6930.json)',
         data='train', s_i=1.0, remedy='不要 (自前のコードで作れる)', cost_days=(0.0, 0.0), d_prior=(0.0, 0.0), group='-'),
    dict(id='O5', file='prvsiyan casmi26-ranker-features rank_train.npz', reader='engine 2 の ranker (NB の中で学習)',
         code='公開 make_ranker3.py (復元) はあるが、A-cache の 12 列 (FPNet 由来) の作り方は未束縛・B-cache の書き手が複数 (card)。回していない', data='train', s_i=0.5,
         remedy='自前で行を作り直す (公開の FPNet v2 の重みで A-cache を自分で計算、make_ranker3 の手順)', cost_days=(1.5, 2.0), d_prior=(-0.010, 0.005), group='E3'),
    dict(id='O6', file='megayak casmi26-simulated-ranker-rows sim_rank_rows_nofp.npz', reader='engine 2 の 2 本目の ranker (NB の中で学習)',
         code='無し (card の説明文は空、README は中身の説明だけ)', data='train + COCONUT', s_i=0.0,
         remedy='engine 2 の特徴の関数 (NB の casmi_engine.py、base/libx/anapol/fragx) で 7 query 集合の模擬の行を自前で作り直す', cost_days=(1.5, 2.0), d_prior=(-0.010, 0.005), group='E3'),
    dict(id='O7', file='sergiomalv casmi-chebi-lmsd-structures (bio_meta.pkl/bio_fp.npy/bio_mass.npy、98,433 行)', reader='engine 2 の pool (BIO)',
         code='無し (card は手順の説明のみ: RDKit 2026.03.3・最大有機断片・電荷中和・COCONUT の IK14 を除く)', data='ChEBI 255・LMSD (CC BY)', s_i=0.0,
         remedy='ChEBI・LMSD の SDF から自前の builder (FP は自前の fingerprints_pub)', cost_days=(0.5, 1.0), d_prior=(-0.003, 0.003), group='E2'),
    dict(id='O8', file='franciscoangulo PCL (pubchemlite_meta.pkl/fp.npy/mass.npy、385,760 行、写し casmi26-pcl)', reader='engine 2 の pool (cell 12 の p084)',
         code='公開のコード無し (build manifest だけ)。自前のコードで FP は全 385,760 行が一致 (pcl_full.json)、行の規則 (cosmicbe の CSV − COCONUT の IK14) は 385,772 対 385,760 で 12 行が説明できない、mass は SMILES から最大 4.4 ppm 違う (p084-g0)',
         data='cosmicbe PubChemLite (CC0)', s_i=0.5,
         remedy='自前の builder で作り直す (CSV + 自前の fingerprints_pub + 自前の mass) → 1', cost_days=(0.25, 0.5), d_prior=(-0.001, 0.001), group='E2'),
]

# ---- 対象外 (重み・コード・実行時。記録だけ)
EXCLUDED = [
    'Ahmed v4b fe_D.pt (probe v2 で slot D に読む、δ4 で自前の D に替わる)・ranker_v4b.pkl・fe_A/fe_B・fpnet_0 (MANIFEST の sha 照合で開くだけ)',
    'Ahmed v3-models fpnet_0/1・ranker_0.pkl (枠の runner の casmi コード、重みは PROP-102 の範囲)・fpnet-full1 (読まない、sha 照合)',
    'prvsiyan casmi26-fp-models-v2 (engine 2 の FPNet、重み、学習コードは公開)',
    'GLACIER・ICEBERG の ckpt (公式 MSG、host 可) と wheel・runner',
    'rdkit 2025.3.6 wheel (PyPI)',
]


def phi(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def p_keep(g):
    return phi((0.023 - g) / 0.020)


def lhs(s, d, p, q, g=0.041):
    return p * (((1 - q) + q * s) * p_keep(g - d) - (1 - q) * p_keep(g))


R_DAY = 0.0012


def s_line(d_rem, d0, p, q, g=0.041):
    """lhs(s) ≥ d_rem·r を s について解く (lhs は s の 1 次)"""
    a = lhs(1.0, d0, p, q, g) - lhs(0.0, d0, p, q, g)
    b = lhs(0.0, d0, p, q, g)
    return (d_rem * R_DAY - b) / a


def main():
    s_now = 1.0
    for r in OUT_SCOPE:
        s_now *= r['s_i']
    groups = {}
    for r in OUT_SCOPE:
        if r['group'] == '-':
            continue
        g = groups.setdefault(r['group'], dict(ids=[], cost=[0.0, 0.0], d=[0.0, 0.0]))
        g['ids'].append(r['id']); g['cost'][0] += r['cost_days'][0]; g['cost'][1] += r['cost_days'][1]
        g['d'][0] += r['d_prior'][0]; g['d'][1] += r['d_prior'][1]
    # 案: 範囲の広げ方ごとの s・追加の日数・d の中心
    def s_with(fixed):
        s = 1.0
        for r in OUT_SCOPE:
            s *= 1.0 if r['id'] in fixed else r['s_i']
        return s
    byid = {r['id']: r for r in OUT_SCOPE}
    options = {}
    for name, fixed in [('A0 範囲のまま (δ′)', []), ('A1 +枠 (O1・O2)', ['O1', 'O2']), ('A2 +枠 +engine 2 の pool (O1・O2・O3・O7・O8)', ['O1', 'O2', 'O3', 'O7', 'O8']),
                        ('A3 +枠 +pool +megayak の行 (O5 は 0.5 のまま)', ['O1', 'O2', 'O3', 'O7', 'O8', 'O6']),
                        ('A4 全部 (O1〜O8)', ['O1', 'O2', 'O3', 'O5', 'O6', 'O7', 'O8'])]:
        add = [sum(byid[i]['cost_days'][k] for i in fixed) for k in (0, 1)]
        dlo = -0.001 + sum(byid[i]['d_prior'][0] for i in fixed); dhi = -0.001 + sum(byid[i]['d_prior'][1] for i in fixed)
        d0 = (dlo + dhi) / 2
        s = s_with(fixed)
        d_rem = 4.0 + sum(add) / 2
        line_max = s_line(d_rem, d0, 0.6, 0.9)
        line_ctr = s_line(d_rem, d0, 0.45, 0.7)
        val_max = lhs(s, d0, 0.6, 0.9); val_ctr = lhs(s, d0, 0.45, 0.7)
        # d の幅の平均 (一様、P_keep は非線形なので中心の値と並べる)
        dd = [dlo + (dhi - dlo) * (k + 0.5) / 200 for k in range(200)]
        val_ctr_avg = sum(lhs(s, x, 0.45, 0.7) for x in dd) / len(dd)
        options[name] = dict(fixed=fixed, s=s, add_days=add, d_rem=d_rem, d_prior=[round(dlo, 4), round(dhi, 4)], d0=round(d0, 4),
                             s_line_pmax_qmax=round(line_max, 3), s_line_center=round(line_ctr, 3),
                             gain_pmax_qmax=round(val_max, 4), gain_center=round(val_ctr, 4), gain_center_davg=round(val_ctr_avg, 4),
                             cost=round(d_rem * R_DAY, 4), pass_continue_line=bool(s >= line_max),
                             gain_center_minus_cost=round(val_ctr - d_rem * R_DAY, 4))
    out = dict(in_scope=IN_SCOPE, out_scope=OUT_SCOPE, excluded=EXCLUDED, s_now=s_now, groups=groups, options=options,
               constants=dict(g=0.041, p_keep_g=round(p_keep(0.041), 4), r_per_day=R_DAY, p_max=0.6, q_max=0.9, center=(0.45, 0.7)))
    json.dump(out, open(OUT / 'inventory.json', 'w'), indent=1, ensure_ascii=False)
    print('s_now', s_now)
    for k, v in options.items():
        print(k, v)


if __name__ == '__main__':
    main()
