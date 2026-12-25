"""PROP-133 段 0 (司令の判断 2026-11-08、§6.1): 計画 plan.parquet から、正解が A の集合の候補源の和のどれにも居ない C2b の問いを外す (CPU、数分)。

規則 (司令の判断 (1)、値の前に固定):
  対象 = 正解を隠す C2b の問い (kind c2b・e180c2b、hide == 'h')。C1 (h_c1) は library に戻す参照と pool の train の部分の旗で正解が
  候補に入り、C2a は COCONUT (pool の src 2・3) に居るので対象外 (数だけ記す)。
  候補源の和 (p116_r0.init・p117_feat.up1_patch と同じ式、up1 の世界):
    (s1) pool (v2-pool の pool_meta) の行のうち up1 で抜かれない物 = ~(src == 1 & key ∈ roles の excl_keys)
    (s2) engine 2 の DB (p116/e2db_mass.parquet) の train 以外の part (coco・bio・pcl)。train の part は excl_keys で抜かれる
    (s3) PubChem の索引 (pctier = data/processed/pubchem_idx と同じ mass.npy) に居る = roles の in_pubchem (1 ppm → hform → metric key)
  どれにも居ない問いを外す。居ても窓の選び (PC の上位 5,000 ∪ 知名度 200) で落ちる物は特徴の段の K2 (正解の行が 0) で落ちる。
  library の参照は構造ごとの側で隠されるので源に数えない。
  あわせて単位の作れなかった C2 の構造 777・enveda-180 の 30 の理由を、q_hx_plan.rows_table と同じ絞りの順で内訳にする:
    no_rows (split_v2 の除外・label_conflict・num_peaks 0 で行が残らない) / adduct (test の 10 種の adduct の行が無い) / ht_win (印の行が窓の外だけ)
出力: data/processed/p133/hx/plan_r.parquet (git 外、外した後の計画、列 reach_* を足す)・experiments/evidence/p133-s0/reach.json
usage: scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p133/r_plan_reach.py
"""
import json, os, sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'src')); sys.path.insert(0, HERE)
import casmi.roles as CR  # noqa: E402
from casmi.pool import ADDUCT_SHIFT  # noqa: E402
import q_hx_plan as Q  # noqa: E402

PR = Q.PR
POOLM = os.path.join(PR, 'p112/runs/9c/e180_400/kroot/kaggle/input/casmi26-p103-assets/casmi26-v2-pool/pool_meta.parquet')
E2 = os.path.join(PR, 'p116/e2db_mass.parquet')
EV = Q.EV
C2B_KINDS = ('c2b', 'e180c2b')
NEED_HALF = {'c2b': 900 / 2, 'e180c2b': 1840 / 2}   # 設計の使える問い [推] の半分 (§3.5 の線)


def main():
    assert CR.ROLES_VERSION == 'roles_v2', CR.ROLES_VERSION
    P = pd.read_parquet(os.path.join(Q.OUT, 'plan.parquet'))
    assert Q.RESEL or len(P) == 12281, len(P)
    EK = set(pd.read_parquet(os.path.join(Q.RV, 'excl_keys.parquet')).key.astype(str))
    pm = pd.read_parquet(POOLM, columns=['key', 'src'])
    s1 = set(pm.key[~((pm.src == 1) & pm.key.isin(EK))].astype(str))
    e2 = pd.read_parquet(E2, columns=['part', 'key'])
    s2 = set(e2.key[e2.part != 'train'].dropna().astype(str))
    s2_part = e2[e2.part != 'train'].dropna(subset=['key']).groupby('key').part.agg(lambda v: '+'.join(sorted(set(v))))
    k = P.key.astype(str)
    P['reach_pool'] = k.isin(s1).values
    P['reach_e2'] = k.isin(s2).values
    P['reach_pc'] = P.in_pubchem.eq(True).values
    P['reach_any'] = P.reach_pool | P.reach_e2 | P.reach_pc
    tgt = P.kind.isin(C2B_KINDS) & (P.hide == 'h')
    assert tgt.sum() == int(P.kind.isin(C2B_KINDS).sum())
    # 構造ごとの側の C2b の key は excl_keys の内 (pool の train の行は抜かれる) を確かめる
    assert k[tgt].isin(EK).all(), 'C2b の正解の key が excl_keys の外'
    drop = tgt & ~P.reach_any
    R = dict(rule='正解を隠す C2b (c2b・e180c2b) で、正解の key が (s1) up1 で抜かれない pool の行・(s2) engine 2 の DB の train 以外・'
                  '(s3) PubChem の索引 (in_pubchem) のどれにも居ない問いを外す (司令の判断 2026-11-08)',
             n_before=int(len(P)), n_drop=int(drop.sum()), n_after=int(len(P) - drop.sum()))
    by = {}
    for kd in C2B_KINDS:
        m = P.kind == kd
        d = P[m]
        by[kd] = dict(n=int(m.sum()), structs=int(d.group_id.nunique()),
                      reach_pc=int(d.reach_pc.sum()), reach_pool_only=int((d.reach_pool & ~d.reach_pc).sum()),
                      reach_e2_only=int((d.reach_e2 & ~d.reach_pc & ~d.reach_pool).sum()),
                      reach_any=int(d.reach_any.sum()), drop=int((~d.reach_any).sum()),
                      drop_structs=int(d.group_id[~d.reach_any].nunique()),
                      e2_part_of_rescued=s2_part.reindex(d.key[d.reach_e2 & ~d.reach_pc & ~d.reach_pool]).value_counts().to_dict(),
                      drop_by_source=d.source[~d.reach_any].value_counts().to_dict(),
                      drop_by_library=d.library[~d.reach_any].value_counts().head(12).to_dict(),
                      drop_by_ctx=d.ctx[~d.reach_any].value_counts().to_dict(),
                      keep_by_ctx=d.ctx[d.reach_any].value_counts().to_dict(),
                      drop_np_q50=float(d.np_score[~d.reach_any].median()) if (~d.reach_any).any() else None,
                      keep_np_q50=float(d.np_score[d.reach_any].median()),
                      half_line=NEED_HALF[kd], pass_half=bool(d.reach_any.sum() >= NEED_HALF[kd]))
    R['by_kind'] = by
    # 対象外の層の到達 (記述): C1 は戻す参照、C2a は COCONUT
    R['other_kinds_reach_any'] = {kd: dict(n=int((P.kind == kd).sum()), reach_any=int(P.reach_any[P.kind == kd].sum()))
                                  for kd in ('c1q', 'c1s', 'c2a', 'e180c1')}
    R['gpu_h_after'] = dict(n=R['n_after'], h_at_8p4s=round(R['n_after'] * 8.4 / 3600, 1),
                            h_saved=round(R['n_drop'] * 8.4 / 3600, 1), note='K6 で測り直す。θ_HX の e1 の窓 ~2.5 h は別')
    # ---------------- 単位の作れなかった構造の理由
    S = pd.read_parquet(os.path.join(Q.RV, 'structs.parquet'))
    X = S[(S.role == 'sim') & S.source.astype(str).str.startswith('holdx_') & (S.q_excl == '')]
    s2s = X[X.source.isin(Q.NP_SRC) & (X.holdout == 'struct')]
    e = X[X.source == 'holdx_e180']
    have = set(P.group_id[P.kind.isin(('c2a', 'c2b'))]); have_e = set(P.group_id[P.kind == 'e180c1'])
    no2 = set(s2s.group_id) - have; noe = set(e.group_id) - have_e
    assert Q.RESEL or (len(no2) == 777 and len(noe) == 30), (len(no2), len(noe))
    r = pd.read_parquet(os.path.join(Q.SPLIT, 'rows.parquet'), columns=['row', 'group_id', 'ingest_lib', 'label_conflict'])
    r = r[r.group_id.isin(no2 | noe)]
    rc = Q.rows_table(no2 | noe)
    def reason(g, e180=False):
        d = rc[rc.group_id == g]
        if e180:
            d = d[d.ingest_lib == 'enveda-180']
            if not len(r[(r.group_id == g) & (r.ingest_lib == 'enveda-180')]):
                return 'no_e180_rows'
        if not len(d):
            return 'no_rows'
        if not d.adduct.isin(set(ADDUCT_SHIFT)).any():
            return 'adduct'
        return 'ppm_win' if Q.RESEL else 'ht_win'   # RESEL: 全 library の行が |ppm| ≥ 10
    rs2 = pd.Series({g: reason(g) for g in no2}); rse = pd.Series({g: reason(g, True) for g in noe})
    lay = s2s.set_index('group_id').in_coco.reindex(list(no2)).map(lambda v: 'C2a' if v is True else 'C2b')
    R['no_unit'] = dict(c2=dict(n=len(no2), reason=rs2.value_counts().to_dict(),
                                by_layer=pd.crosstab(lay.reindex(rs2.index), rs2).to_dict()),
                        e180=dict(n=len(noe), reason=rse.value_counts().to_dict()))
    # 行は残るが adduct が外の構造の adduct の上位 (記述)
    ad = rc[rc.group_id.isin(rs2.index[rs2 == 'adduct'])].adduct.value_counts().head(10).to_dict()
    R['no_unit']['c2']['adduct_top_of_adduct_reason'] = {str(a): int(v) for a, v in ad.items()}
    P2 = P[~drop].reset_index(drop=True)
    P2.to_parquet(os.path.join(Q.OUT, 'plan_r.parquet'), index=False)
    R['plan_r_by_kind'] = P2.kind.value_counts().to_dict()
    os.makedirs(EV, exist_ok=True)
    json.dump(R, open(os.path.join(EV, 'reach.json'), 'w'), ensure_ascii=False, indent=1, default=str)
    print(json.dumps(R, ensure_ascii=False, indent=1, default=str))
    bad = [kd for kd, v in by.items() if not v['pass_half']]
    if bad:
        raise SystemExit(f'層の試す問いが見込みの半分未満: {bad} → 司令へ')


if __name__ == '__main__':
    main()
