"""PROP-133 段 0 の K6 (GPU の短い試し) と K1 (hinj の分)・GL/ICE の代わりの照らしの入力を作る (.venv、CPU 数秒)。

作る物 (全部 data/processed/p133/k6/ 以下か p133/glice_need/、git 外):
  (1) 試す問い 20 (kind ごとに c2a 4・c2b 4・c1q 3・c1s 3・e180c1 3・e180c2b 3、seed 133 で引く) の
      - GL/ICE の need: p133/glice_need/k6hx.parquet (+ _meta.json、chunks 1・control なし) = p133/glice_need/hx の行そのまま
      - hinj の候補: p133/k6/cands/hx.parquet = p133/smi/hx の行 (molecule_id・key・smiles、A の集合の順) をそのまま
  (2) GL/ICE の代わりの照らし: EV1 の 6 分子 (p134/glice/ev1/c01 で新しく点を付けた分子) の need の行を p133/glice_need/k6ev.parquet に
      → lane k6ev (P120G_HTE_EXTRA で spectrum = p134/panels/ev1/test.parquet) を hx と同じ経路 (glice_reuse --stage run) で回し、
      p134/glice/ev1/c01 の点と突き合わせる (scripts/p133/z_k6_check.py)
  (3) hinj の set h の照らし: p134/cands/h.parquet を p133/k6/cands/h.parquet に写す (hinj の --set h --chunk 0/6 --limit 5 を
      p134/hfeat/h_up1/c0of6.pkl の同じ問いと突き合わせる)
→ experiments/evidence/p133-s0/k6/prep.json
"""
import json, os, shutil, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PR = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed')
P = os.path.join(PR, 'p133')
EV = os.path.join(ROOT, 'experiments/evidence/p133-s0/k6')
N_KIND = dict(c2a=4, c2b=4, c1q=3, c1s=3, e180c1=3, e180c2b=3)
N_EV = 6


def main():
    os.makedirs(EV, exist_ok=True); os.makedirs(os.path.join(P, 'k6', 'cands'), exist_ok=True)
    M = pd.read_parquet(os.path.join(P, 'hx/panel/meta.parquet')); M['molecule_id'] = M.molecule_id.astype(str)
    S = pd.read_parquet(os.path.join(P, 'smi/hx.parquet')); S['molecule_id'] = S.molecule_id.astype(str)
    N = pd.read_parquet(os.path.join(P, 'glice_need/hx.parquet')); N['molecule_id'] = N.molecule_id.astype(str)
    have = set(S.molecule_id) & set(N.molecule_id)
    rng = np.random.default_rng(133)
    pick = []
    for k, n in N_KIND.items():
        q = sorted(set(M.molecule_id[M.kind == k]) & have)
        assert len(q) >= n, (k, len(q))
        pick += [q[i] for i in sorted(rng.choice(len(q), n, replace=False))]
    ps = set(pick)
    nh = N[N.molecule_id.isin(ps)].reset_index(drop=True)
    sh = S[S.molecule_id.isin(ps)].reset_index(drop=True)
    assert nh.molecule_id.nunique() == sh.molecule_id.nunique() == len(pick), '20 問いの行が揃わない'
    nh.to_parquet(os.path.join(P, 'glice_need/k6hx.parquet'), index=False)
    json.dump(dict(control_gl={}, control_ice={}, keyctl_gl={}, keyctl_ice={}, chunks=1), open(os.path.join(P, 'glice_need/k6hx_meta.json'), 'w'))
    assert sh.smiles.notna().all() and (sh.smiles != '').all()
    sh[['molecule_id', 'key', 'smiles']].to_parquet(os.path.join(P, 'k6/cands/hx.parquet'), index=False)
    # (2) EV1 の照らし: p134/glice/ev1/c01 で GL・ICE の両方に点が 5 本以上付いた分子から 6 (sorted の等間隔)
    od = os.path.join(PR, 'p134/glice/ev1/c01')
    g = json.load(open(os.path.join(od, 'gl_out.json'))); i = json.load(open(os.path.join(od, 'ice_out.json')))
    ok = sorted(m for m in g if len(g[m]) >= 5 and len(i.get(m, {})) >= 5)
    assert len(ok) >= N_EV, len(ok)
    ev = [ok[j] for j in np.linspace(0, len(ok) - 1, N_EV).astype(int)]
    NE = pd.read_parquet(os.path.join(PR, 'p134/glice_need/ev1.parquet')); NE['molecule_id'] = NE.molecule_id.astype(str)
    ne = NE[NE.molecule_id.isin(set(ev))].reset_index(drop=True)
    assert ne.molecule_id.nunique() == N_EV
    ne.to_parquet(os.path.join(P, 'glice_need/k6ev.parquet'), index=False)
    json.dump(dict(control_gl={}, control_ice={}, keyctl_gl={}, keyctl_ice={}, chunks=1), open(os.path.join(P, 'glice_need/k6ev_meta.json'), 'w'))
    # (3) hinj の set h の照らし
    shutil.copyfile(os.path.join(PR, 'p134/cands/h.parquet'), os.path.join(P, 'k6/cands/h.parquet'))
    rep = dict(prop='PROP-133', stage='段 0 K6 / K1 (hinj) / GL・ICE の代わりの照らしの入力',
               hx=dict(pick=pick, by_kind={k: int((M.set_index('molecule_id').loc[pick].kind == k).sum()) for k in N_KIND},
                       need_rows=len(nh), need_gl=int(nh.gl.sum()), need_ice=int(nh.ice.sum()), cand_rows=len(sh),
                       cand_per_q=dict(median=float(sh.groupby('molecule_id').size().median()), mean=float(sh.groupby('molecule_id').size().mean())),
                       panel_cand_per_q_mean=float(len(S) / S.molecule_id.nunique()), panel_need_rows=len(N)),
               ev1_check=dict(mols=ev, need_rows=len(ne), need_gl=int(ne.gl.sum()), need_ice=int(ne.ice.sum()),
                              ref='p134/glice/ev1/c01', ref_gl=sum(len(g[m]) for m in ev), ref_ice=sum(len(i.get(m, {})) for m in ev)))
    json.dump(rep, open(os.path.join(EV, 'prep.json'), 'w'), indent=1, ensure_ascii=False)
    print(json.dumps(rep, ensure_ascii=False)[:1500])


if __name__ == '__main__':
    sys.exit(main())
