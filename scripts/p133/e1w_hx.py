"""PROP-133 段 1 の後段: θ_HX (記述、論点 8) の材料 = HOLDX の試す問いの engine 1 自身の e1 の窓 (.venv、CPU)。

--stage pick : θ_HX を測る問いを引く (値の前に固定した規則):
               使える見込みの問い = 150 列の表 (p133/feat/hx.parquet) で正解の行が在り e1_ok の正解の行が在る問い
               ∧ kind ∈ {c1q, c2a, c2b} (主の腕 X の学習に入る天然物型。c1s は C の側だけなので外す)
               ∧ 正解の構造が e1_sib でも e1_learned でもない (roles_v2 structs、engine 1 の学習外)
               → 塊 (roles_v2 structs.cluster) を crc32(f'{cluster}#p133t') の昇順に、塊の中は問いの id の順に並べ、塊ごと足して 1,000 問いに届いた所で止める
               → data/processed/p133/e1w/cands/hx.parquet (p133/cands/hx の行を問いで絞った物、hinj の問いの一覧)
                 experiments/evidence/p133-s1/e1w_pick.json
--stage score [--wtag smk] : 窓 (scripts/p134/hinj.py --mode identity --set hx、P134H_DIR=p133/e1w の出力 p133/e1w/hfeat/hx_up1_e1w[_tag]) に
               9c′ (p112/own_9c、EV1・守りと同じ ranker) の点を当て、上位 60 を SMILES の metric key で表の行へ (scripts/p134/e1_up1.py の
               stage_lanes の w=True と同じ関数) → data/processed/p133/e1_up1/hx_w[_smk].parquet・experiments/evidence/p133-s1/e1w_score[_smk].json
usage: scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p133/e1w_hx.py --stage pick|score [--wtag smk]
"""
import argparse, json, os, sys, zlib

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'scripts')); sys.path.insert(0, os.path.join(ROOT, 'scripts/p134')); sys.path.insert(0, os.path.join(ROOT, 'src'))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PR = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed')
P = os.path.join(PR, os.environ.get('P133_DIR', 'p133')); W = os.path.join(P, 'e1w')   # smoke は P133_DIR=p133/smk
EV = os.path.join(ROOT, os.environ.get('P133_EV', 'experiments/evidence/p133-s1'))
KINDS = ('c1q', 'c2a', 'c2b'); NPICK = 1000


def table():
    T = pd.read_parquet(os.path.join(P, 'feat/hx.parquet'), columns=['molecule_id', 'key', 'mkey', 'y', 'e1_ok'])
    T['molecule_id'] = T.molecule_id.astype(str)
    return T


def stage_pick():
    out = os.path.join(W, 'cands/hx.parquet')
    assert not os.path.exists(out), f'{out} が既にある'
    T = table()
    yy = T[T.y.astype(bool)]
    use = set(yy.molecule_id) & set(yy.molecule_id[yy.e1_ok.astype(bool)])
    M = pd.read_parquet(os.path.join(PR, 'p133/hx/panel/meta.parquet'), columns=['molecule_id', 'group_id', 'kind']); M['molecule_id'] = M.molecule_id.astype(str)
    S = pd.read_parquet(os.path.join(PR, 'splits/roles_v2/structs.parquet'), columns=['group_id', 'cluster', 'e1_sib', 'e1_learned'])
    M = M.merge(S, on='group_id', how='left')
    assert M.cluster.notna().all(), '塊の無い構造'
    c0 = M[M.kind.isin(KINDS) & M.molecule_id.isin(use)]
    sib = c0.e1_sib.astype(bool) | c0.e1_learned.astype(bool)
    c = c0[~sib].copy()
    c['o'] = [zlib.crc32(f'{x}#p133t'.encode()) for x in c.cluster]
    c = c.sort_values(['o', 'cluster', 'molecule_id'])
    pick, ncl = [], 0
    for _, g in c.groupby(['o', 'cluster'], sort=True):
        pick += g.molecule_id.tolist(); ncl += 1
        if len(pick) >= NPICK:
            break
    ps = set(pick)
    C = pd.read_parquet(os.path.join(P, 'cands/hx.parquet')); C['molecule_id'] = C.molecule_id.astype(str)
    C = C[C.molecule_id.isin(ps)].reset_index(drop=True)
    assert C.molecule_id.nunique() == len(ps), ('候補の表に居ない問い', len(ps) - C.molecule_id.nunique())
    os.makedirs(os.path.dirname(out), exist_ok=True); C.to_parquet(out, index=False)
    pk = c[c.molecule_id.isin(ps)]
    rep = dict(prop='PROP-133', stage='段 1 後段 θ_HX の問いの引き', rule=__doc__.split('--stage score')[0].strip(),
               usable_in_table=len(use), kinds_usable=int(len(c0)), dropped_e1_sib_or_learned=int(sib.sum()), pool=int(len(c)),
               picked=len(ps), clusters=ncl, by_kind=pk.kind.value_counts().to_dict(), cand_rows=int(len(C)))
    os.makedirs(EV, exist_ok=True)
    json.dump(rep, open(os.path.join(EV, 'e1w_pick.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    print(json.dumps(rep, ensure_ascii=False, default=float)[:2000])


def stage_score(tag):
    import e1_up1 as EU
    import p111_score as SC
    import p114_spec as SP
    EU.P = W                                         # recs が p133/e1w/hfeat を読む
    sub = '_up1_e1w' + (('_' + tag) if tag else '')
    R, cols = EU.recs('hx', sub)
    T = table()[['molecule_id', 'key', 'mkey', 'y']]
    want = set(pd.read_parquet(os.path.join(W, 'cands/hx.parquet'), columns=['molecule_id']).molecule_id.astype(str))
    assert set(R) <= want, '窓に引いていない問い'
    nemp = None
    if not tag:
        # 窓の無い問い = engine 1 が候補 0 件を返した問い (hinj の cnt.empty)。数が meta の empty の和と合い ≤ 1% なら記録して続ける (11-09、本走で 4 問い)
        import glob, pickle
        fs = sorted(glob.glob(os.path.join(W, 'hfeat', 'hx' + sub, 'c*of*.pkl')))
        nemp = sum(int(pickle.load(open(f, 'rb'))['meta']['cnt']['empty']) for f in fs)
        lack = want - set(R)
        assert len(lack) == nemp and nemp <= 0.01 * len(want), ('窓の無い問い', len(lack), 'hinj の empty', nemp)
    T = T[T.molecule_id.isin(set(R))].reset_index(drop=True)
    rk = SC.ranker(SP.RANKER_9C); pop = SC.pop_v1()
    O, ws = EU.window_w(T, R, cols, lambda m, M: SC.predict(M, cols, rk), pop)
    assert O.e1_raw.notna().any(), 'e1 の点が全欠け'
    st = EU.summary('hx', T, O)
    os.makedirs(os.path.join(P, 'e1_up1'), exist_ok=True)
    fo = os.path.join(P, 'e1_up1', f'hx_w{"_" + tag if tag else ""}.parquet')
    assert tag or not os.path.exists(fo), f'{fo} が既にある'
    O.to_parquet(fo, index=False)
    rep = dict(prop='PROP-133', stage='段 1 後段 θ_HX の e1 の窓 (9c′ の点)', tag=tag, ranker=os.path.relpath(SP.RANKER_9C, PR),
               win=ws, sets=dict(hx=st), n_q=len(R), n_picked=len(want), n_empty_window=nemp,
               empty_q=sorted(want - set(R)))
    os.makedirs(EV, exist_ok=True)
    json.dump(rep, open(os.path.join(EV, f'e1w_score{"_" + tag if tag else ""}.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    print(json.dumps(rep, ensure_ascii=False, default=float)[:2000])


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['pick', 'score'])
    ap.add_argument('--wtag', default='')
    a = ap.parse_args()
    stage_pick() if a.stage == 'pick' else stage_score(a.wtag)
