"""PROP-138 段 1a: 遠い帯の器が読む近さの表 (EV1 1,571 分子、正本) を作る。

入力: data/processed/p138/tc_ev1.parquet (tc.py、roles_v2 の dev の key ごと) と EV1 の枠 (p134/panels/ev1/meta.parquet、
      塊は判定の器と同じ roles_v1 の cluster = scripts/p134/fit.py の ev1_frame)
出力: data/processed/p138/farband_ev1.parquet (git 外、Data Registry `farband_tc_ev1`)・experiments/evidence/p138-s1/table_meta.json
自己検査: T2 (分子の集合 = EV1 の 1,571、NaN 0、[0,1])・T3 (EV1 の構造が upstream に居ない = nself_up 0)
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p138/build_tc_table.py
"""
import hashlib, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
import pandas as pd  # noqa: E402

PR = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed')
OUT = os.path.join(PR, 'p138', 'farband_ev1.parquet')
EV = os.path.join(ROOT, 'experiments/evidence/p138-s1')


def main():
    os.makedirs(EV, exist_ok=True)
    M = pd.read_parquet(os.path.join(PR, 'p134/panels/ev1/meta.parquet'), columns=['molecule_id', 'group_id', 'key', 'source', 'layer'])
    M['molecule_id'] = M.molecule_id.astype(str)
    S = pd.read_parquet(os.path.join(PR, 'splits/roles_v1/structs.parquet'), columns=['group_id', 'cluster'])
    M = M.merge(S, on='group_id', how='left', validate='many_to_one').rename(columns={'cluster': 'cl'})
    assert len(M) == 1571 and M.molecule_id.is_unique and M.cl.notna().all()
    T = pd.read_parquet(os.path.join(PR, 'p138/tc_ev1.parquet'), columns=['key', 'layer0', 'np_score', 'tc_up', 'nn_up', 'nself_up', 'tc_old'])
    assert T.key.is_unique
    X = M.merge(T, on='key', how='left', validate='one_to_one')
    # T2
    assert len(X) == 1571 and X.tc_up.notna().all() and X.tc_old.notna().all(), 'EV1 の分子に近さが無い'
    assert X.tc_up.between(0, 1).all() and X.tc_old.between(0, 1).all()
    assert (X.layer == X.layer0).all(), 'EV1 の層が近さの表の層と違う'
    # T3: EV1 の構造は upstream に居ない (同じ key を除いた数 nself_up が 0)
    assert int(X.nself_up.sum()) == 0, 'EV1 の構造が upstream に居る'
    X = X[['molecule_id', 'group_id', 'key', 'layer', 'source', 'cl', 'tc_up', 'nn_up', 'tc_old', 'np_score']]
    X.to_parquet(OUT, index=False)
    tcm = json.load(open(os.path.join(ROOT, 'experiments/evidence/p138-pre/tc_meta.json')))
    meta = dict(prop='PROP-138', id='farband_tc_ev1', path='data/processed/p138/farband_ev1.parquet', n=int(len(X)),
                n_by_layer=X.layer.value_counts().to_dict(), fp=tcm['fp'], self_excl=tcm['self_excl'], refs=tcm['refs'], ref_def=tcm['ref_def'],
                cl='roles_v1 の cluster (判定の器 scripts/p134/fit.py の ev1_frame と同じ塊)',
                T2=dict(n=int(len(X)), nan=0, in_01=True), T3=dict(ev1_in_upstream=0, note='C1 は構造は upstream に居ないが、同じ構造の別のスペクトルを前段が学んでいる (近さは C2 でだけ学んだ物からの遠さ)'),
                sha256=hashlib.sha256(open(OUT, 'rb').read()).hexdigest())
    json.dump(meta, open(os.path.join(EV, 'table_meta.json'), 'w'), ensure_ascii=False, indent=1)
    print(json.dumps(meta, ensure_ascii=False))


if __name__ == '__main__':
    main()
