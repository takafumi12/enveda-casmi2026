"""PROP-133 段 0: 問いの単位の選び直し (司令の判断 2026-11-09 (ii)) の差分と、旧の panel・特徴への継ぎ足し (CPU、数分)。

背景: 計画 (q_hx_plan.py) の単位の選びは gnps の ToF の印の行にだけ前駆体の窓 (|ppm| < 10) を当てていたので、c2a の 21%・c2b の 16% の問いが
  理論値から |ppm| > 10 ずれた行 (注釈の壊れた行、test に無い問い) で作られ、窓 ±10 ppm の外で正解が候補に入らなかった (§6.4)。
  (ii) = 全 library で |ppm| < 10 の行だけから選び直す (P133_RESEL=1 の q_hx_plan → r_plan_reach → s_c1_readd → t_hx_panel、p133/hx2/panel)。
stage diff: 新 panel (p133/hx2/panel) の問いを旧 panel (p133/hx/panel) と照らす。qid・行 (spectrum_id の並び)・readd_rows・copy_rows が
  全部同じ → keep (旧の特徴を使う)。違う・新しい → 足す (qid に 'r' を付ける)。旧にあって keep でない → 落とす。
  足す問いの panel = p133/hx2/panel_add/{test,truth,meta} に、identity の照らしとして keep の問いを kind ごとに 5 つ (元の qid) 入れる。
  evidence p133-s0/resel/diff.json。
stage merge (足す問いの p117_feat の後、旧の chain の後): 旧の panel・qz・feat117・下流の出力を */v1 に退かし、
  keep + 足す問いを p133/hx/panel・p133/qz/hx_up1.npz・p133/feat117/hx.{parquet,jsonl} に書く (下流は旧と同じ置き場で作り直す)。
  照らしの問いは足す run の候補の表が旧と bit 一致を assert。evidence p133-s0/resel/merge.json (kind ごとの正解が候補に居る割合を含む)。
usage: scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p133/y_resel.py diff|merge
"""
import hashlib, json, os, shutil, sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
PR = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed')
P = os.path.join(PR, 'p133')
OLD = os.path.join(P, 'hx/panel'); NEW = os.path.join(P, 'hx2/panel'); ADD = os.path.join(P, 'hx2/panel_add')
EV = os.path.join(ROOT, 'experiments/evidence/p133-s0/resel')
N_CTRL = 5


def load(d):
    M = pd.read_parquet(os.path.join(d, 'meta.parquet'))
    T = pd.read_parquet(os.path.join(d, 'test.parquet'))
    R = pd.read_parquet(os.path.join(d, 'truth.parquet'))
    assert (R.molecule_id.values == M.molecule_id.values).all()
    rows = T.groupby('molecule_id', sort=False).spectrum_id.apply(lambda v: tuple(int(x) for x in v))
    M = M.assign(sig=[(rows[m], tuple(map(int, a)), tuple(map(int, b))) for m, a, b in zip(M.molecule_id, M.readd_rows, M.copy_rows)])
    return M, T, R


def sha(f):
    return hashlib.sha256(open(f, 'rb').read()).hexdigest()[:16]


def diff():
    Mo, To, Ro = load(OLD); Mn, Tn, Rn = load(NEW)
    so = dict(zip(Mo.molecule_id, Mo.sig))
    keep = np.array([so.get(m) == s for m, s in zip(Mn.molecule_id, Mn.sig)])
    kept = set(Mn.molecule_id[keep])
    drop = Mo[~Mo.molecule_id.isin(kept)]
    add = Mn[~keep].copy()
    ren = {m: m + 'r' for m in add.molecule_id}
    assert not (set(ren.values()) & set(Mo.molecule_id))
    # identity の照らし: keep の問いを kind ごとに N_CTRL (元の qid のまま)
    ctrl = Mn[keep].groupby('kind', sort=False).head(N_CTRL)
    A = pd.concat([add, ctrl]); ids = list(A.molecule_id)
    tn = Tn[Tn.molecule_id.isin(ids)].copy(); tn['molecule_id'] = tn.molecule_id.map(lambda m: ren.get(m, m))
    rn = Rn.set_index('molecule_id').loc[ids].reset_index(); rn['molecule_id'] = rn.molecule_id.map(lambda m: ren.get(m, m))
    mn = A.drop(columns=['sig']).copy(); mn['molecule_id'] = mn.molecule_id.map(lambda m: ren.get(m, m))
    assert (rn.molecule_id.values == mn.molecule_id.values).all()
    os.makedirs(ADD, exist_ok=True); os.makedirs(EV, exist_ok=True)
    tn.to_parquet(os.path.join(ADD, 'test.parquet'), index=False)
    rn.to_parquet(os.path.join(ADD, 'truth.parquet'), index=False)
    mn.to_parquet(os.path.join(ADD, 'meta.parquet'), index=False)
    pd.DataFrame(dict(molecule_id=list(ren.values()) + sorted(kept), status=['add'] * len(ren) + ['keep'] * len(kept))).to_parquet(
        os.path.join(P, 'hx2/resel_map.parquet'), index=False)
    # 落とす旧の問いの理由: 同じ (kind, group, unit) が新で選び直された / 構造ごと単位が無くなった
    gk_new = set(zip(Mn.kind, Mn.group_id))
    dr = drop.assign(why=['reselected' if (k, g) in gk_new else 'no_unit' for k, g in zip(drop.kind, drop.group_id)])
    rep = dict(rule='全 library で |ppm| < 10 の行だけから問いの単位を選び直す (司令の判断 2026-11-09 (ii))',
               n_old=int(len(Mo)), n_new=int(len(Mn)), n_keep=int(keep.sum()), n_add=int(len(add)), n_drop_old=int(len(drop)),
               n_ctrl=int(len(ctrl)), n_add_panel=int(len(mn)), n_add_spec=int(len(tn)),
               by_kind={k: dict(old=int((Mo.kind == k).sum()), new=int((Mn.kind == k).sum()), keep=int(((Mn.kind == k) & keep).sum()),
                                add=int((add.kind == k).sum()), drop_old=int((drop.kind == k).sum()),
                                drop_old_why=dr.why[dr.kind == k].value_counts().to_dict(),
                                structs_old=int(Mo.group_id[Mo.kind == k].nunique()), structs_new=int(Mn.group_id[Mn.kind == k].nunique()))
                        for k in sorted(set(Mo.kind) | set(Mn.kind))},
               gpu_h_add_at_8p4s=round(len(add) * 8.4 / 3600, 2),
               sha=dict(new_meta=sha(os.path.join(NEW, 'meta.parquet')), add_test=sha(os.path.join(ADD, 'test.parquet')),
                        add_meta=sha(os.path.join(ADD, 'meta.parquet'))))
    json.dump(rep, open(os.path.join(EV, 'diff.json'), 'w'), ensure_ascii=False, indent=1)
    print('[p133 resel diff]', json.dumps(rep, ensure_ascii=False), flush=True)


def _mv(src, dst_dir):
    if os.path.exists(src):
        os.makedirs(dst_dir, exist_ok=True)
        shutil.move(src, os.path.join(dst_dir, os.path.basename(src)))


def tic(jl, M):
    """kind ごとの正解が候補に居る割合 (p117 の jsonl の truth_in_cand)"""
    J = pd.DataFrame([json.loads(l) for l in open(jl)])[['molecule_id', 'truth_in_cand']]
    J = J.merge(M[['molecule_id', 'kind']], on='molecule_id', how='inner')
    return {k: dict(n=int(len(d)), truth_in_cand=round(float(d.truth_in_cand.mean()), 4)) for k, d in J.groupby('kind')}


def merge():
    F = os.path.join(P, 'feat117')
    for f in ('hx.parquet', 'hx.jsonl', 'hx_add.parquet', 'hx_add.jsonl'):
        assert os.path.getsize(os.path.join(F, f)) > 0, f
    mp = pd.read_parquet(os.path.join(P, 'hx2/resel_map.parquet'))
    kept = set(mp.molecule_id[mp.status == 'keep']); added = set(mp.molecule_id[mp.status == 'add'])
    Mo, To, Ro = load(OLD); Ma, Ta, Ra = load(ADD)
    old_full_tic = tic(os.path.join(F, 'hx.jsonl'), Mo)
    # identity の照らし: 照らしの問いの候補の表が旧の本走と bit 一致
    Do = pd.read_parquet(os.path.join(F, 'hx.parquet')); Da = pd.read_parquet(os.path.join(F, 'hx_add.parquet'))
    ctrl = sorted(set(Ma.molecule_id) & kept)
    assert len(ctrl) >= 3 * N_CTRL, len(ctrl)
    a = Do[Do.molecule_id.isin(ctrl)].sort_values(['molecule_id', 'key'], kind='mergesort').reset_index(drop=True)
    b = Da[Da.molecule_id.isin(ctrl)].sort_values(['molecule_id', 'key'], kind='mergesort').reset_index(drop=True)
    assert len(a) > 0 and list(a.columns) == list(b.columns)
    pd.testing.assert_frame_equal(a, b, check_exact=True)
    assert set(Da.molecule_id) - set(ctrl) <= added
    # 退かす (下流の出力も: chain が作り直す)
    V = lambda d: os.path.join(d, 'v1')  # noqa: E731
    for f in ('test.parquet', 'truth.parquet', 'meta.parquet'):
        shutil.copy2(os.path.join(OLD, f), os.path.join(os.makedirs(V(OLD), exist_ok=True) or V(OLD), f))
    for f in ('hx.parquet', 'hx.jsonl', 'meta.json'):
        _mv(os.path.join(F, f), V(F))
    _mv(os.path.join(P, 'qz/hx_up1.npz'), V(os.path.join(P, 'qz')))
    for f in ('a_out/hx.parquet', 'smi/hx.parquet', 'glice_need/hx.parquet'):
        _mv(os.path.join(P, f), V(os.path.dirname(os.path.join(P, f))))
    if os.path.isdir(os.path.join(P, 'glice/hx')):
        _mv(os.path.join(P, 'glice/hx'), V(os.path.join(P, 'glice')))
    for f in ('hprime_hx.json', 'glice_plan.json'):
        _mv(os.path.join(ROOT, 'experiments/evidence/p133-s0', f), V(EV))
    # 継ぎ足し
    ko = Mo.molecule_id.isin(kept).values; ka = Ma.molecule_id.isin(added).values
    M = pd.concat([Mo[ko], Ma[ka]]).drop(columns=['sig']).reset_index(drop=True)
    R = pd.concat([Ro[ko], Ra[ka]]).reset_index(drop=True)
    T = pd.concat([To[To.molecule_id.isin(kept)], Ta[Ta.molecule_id.isin(added)]]).reset_index(drop=True)
    assert (M.molecule_id.values == R.molecule_id.values).all() and set(T.molecule_id) == set(M.molecule_id)
    assert len(M) == len(kept) + len(added) and not M.molecule_id.duplicated().any()
    for f, d in (('test.parquet', T), ('truth.parquet', R), ('meta.parquet', M)):
        d.to_parquet(os.path.join(OLD, f), index=False)
    zo = np.load(os.path.join(V(os.path.join(P, 'qz')), 'hx_up1.npz')); za = np.load(os.path.join(P, 'qz/hx_add_up1.npz'))
    zd = dict(zip(zo['molecule_id'].astype(str), zo['z'])); zd.update(zip(za['molecule_id'].astype(str), za['z']))
    mids = M.molecule_id.astype(str).values
    np.savez(os.path.join(P, 'qz/hx_up1.npz'), molecule_id=mids, z=np.stack([zd[m] for m in mids]).astype(np.float32))
    D = pd.concat([Do[Do.molecule_id.isin(kept)], Da[Da.molecule_id.isin(added)]]).reset_index(drop=True)
    D.to_parquet(os.path.join(F, 'hx.parquet'), index=False)
    with open(os.path.join(F, 'hx.jsonl'), 'w') as w:
        for src, ok in ((os.path.join(V(F), 'hx.jsonl'), kept), (os.path.join(F, 'hx_add.jsonl'), added)):
            for l in open(src):
                if json.loads(l)['molecule_id'] in ok:
                    w.write(l)
    mo = json.load(open(os.path.join(V(F), 'meta.json'))); ma = json.load(open(os.path.join(F, 'meta_add.json')))
    mo['resel'] = dict(note='単位の選び直し (y_resel.py merge): keep は旧の本走、足す問いは hx_add の run', add_meta=ma['lanes'].get('hx'),
                       n_keep=len(kept), n_add=len(added))
    json.dump(mo, open(os.path.join(F, 'meta.json'), 'w'), indent=1)
    rep = dict(n=int(len(M)), by_kind=M.kind.value_counts().to_dict(), n_spec=int(len(T)), n_ctrl_identity=len(ctrl),
               ctrl_rows=int(len(a)), truth_in_cand_old_full=old_full_tic, truth_in_cand_new=tic(os.path.join(F, 'hx.jsonl'), M),
               ref=dict(ev1=dict(C2a=0.956, C2b=0.977, C1=1.0), h=dict(C2a=1.000, C2b=0.985)),
               sha=dict(test=sha(os.path.join(OLD, 'test.parquet')), meta=sha(os.path.join(OLD, 'meta.parquet')),
                        feat=sha(os.path.join(F, 'hx.parquet'))))
    json.dump(rep, open(os.path.join(EV, 'merge.json'), 'w'), ensure_ascii=False, indent=1)
    print('[p133 resel merge]', json.dumps(rep, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    {'diff': diff, 'merge': merge}[sys.argv[1]]()
