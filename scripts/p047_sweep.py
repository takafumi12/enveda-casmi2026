"""PROP-047 S4: MB116 で cell 19 (RRF 融合 → 同式群の GLACIER 並べ替え) の重みと手がかりを振った試算 (記述統計、判定なし)。

p047_replay.py の stages.parquet の v4 (cell 17 の後) を入力に、b421 の cell 19 と同じ fuse2 (RRF、KRR 3) と
gl_fuse.rerank_multi (同式群の中を z(RRF) + Σλ z(手がかり)、群の枠に戻す) を呼ぶ。基準の変種 (α 0.6・λ_GL 1) が
replay の final と 116/116 一致することを assert。振る組は結果を見る前に固定 (PROP-047 §2):
  GL の重み λ_GL ∈ {0, 0.5, 1, 2, 4, 1000} / engine 2 の票 α ∈ {0.3, 0.45, 0.6, 0.8, 1.0} (λ_GL 1) /
  手がかりを 3 本目に足す (λ 1、λ_GL 1): engine 1 の f·z (fz)・engine 1 の ranker の点 (e1score)・popularity (pop)・ICEBERG (ice)
engine 1 の手がかりは p047_e1feat.py の CPU 再計算 (上位 60 + 正解の行) で、無い候補は z 0 (gl_fuse の未被覆と同じ扱い)。
出力: data/processed/p047/sweep/sweep.parquet (variant, molecule_id, smiles = ';' 区切り 25 本)・sweep_meta.json
usage: CASMI_MAX_WORKERS=4 scripts/run_limited.sh --cores 4 .venv_fwd/bin/python scripts/p047_sweep.py
"""
import functools, json, os, sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ASSET = os.path.join(ROOT, 'data/processed/kaggle_assets/casmi26-p026-b420-assets')
sys.path.insert(0, os.path.join(ASSET, 'casmi26-v3-models/code'))
sys.path.append(os.path.join(ASSET, 'casmi26-glacier'))
from casmi import chem      # noqa: E402
import gl_fuse              # noqa: E402

WK = os.path.join(ROOT, 'data/processed/p042/local/mb116/kroot/kaggle/working')
RP = os.path.join(ROOT, 'data/processed/p047/replay')
E1 = os.path.join(ROOT, os.environ.get('P47_E1', 'data/processed/p047/e1_gpu'), 'e1_cands.parquet')
OUT = os.path.join(ROOT, 'data/processed/p047/sweep')
KRR = 3.0


def main():
    import rdkit
    assert rdkit.__version__ == '2025.03.6'
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    os.makedirs(OUT, exist_ok=True)
    import pickle
    kc = pickle.load(open(os.path.join(RP, 'km_cache.pkl'), 'rb'))     # p047_replay が chem.score_key で作った SMILES → key

    @functools.lru_cache(maxsize=None)
    def sk(s):
        return kc[s] if s in kc else chem.score_key(s)

    def form(s):
        try:
            return CalcMolFormula(Chem.MolFromSmiles(s))
        except Exception:
            return s

    def fuse2(v_smis, e_smis, e_keys, alpha, n=80):          # = b421 cell 19 の fuse2 (ALPHA を引数に)
        sc, smi_of = {}, {}
        for r, s in enumerate(v_smis, 1):
            k = sk(s) or s
            sc[k] = sc.get(k, 0.0) + 1.0 / (KRR + r); smi_of.setdefault(k, s)
        for r, (s, k) in enumerate(zip(e_smis, e_keys), 1):
            if not k:
                continue
            sc[k] = sc.get(k, 0.0) + alpha / (KRR + r); smi_of.setdefault(k, s)
        order = sorted(sc, key=lambda k: -sc[k])[:n]
        return [smi_of[k] for k in order], order, [sc[k] for k in order]

    st = pd.read_parquet(os.path.join(RP, 'stages.parquet'))
    ENG = json.load(open(os.path.join(WK, 'eng_lists.json')))
    GL = json.load(open(os.path.join(WK, 'gl_work', 'gl_out.json')))
    ICE = json.load(open(os.path.join(WK, 'ice_work', 'ice_out.json')))
    e1 = pd.read_parquet(E1).sort_values('score', ascending=False).drop_duplicates(['molecule_id', 'key'])
    cue = {c: {} for c in ('fz', 'e1score', 'pop')}
    for r in e1.itertuples():
        cue['fz'].setdefault(r.molecule_id, {})[r.key] = r.f_fz
        cue['e1score'].setdefault(r.molecule_id, {})[r.key] = r.score
        if r.pop is not None and r.pop == r.pop:
            cue['pop'].setdefault(r.molecule_id, {})[r.key] = r.pop
    V = {}
    for lam in (0, 0.5, 1, 2, 4, 1000):
        V[f'gl{lam}'] = dict(alpha=0.6, lam_gl=lam, extra=None)
    for a in (0.3, 0.45, 0.8, 1.0):
        V[f'a{a}'] = dict(alpha=a, lam_gl=1, extra=None)
    for c in ('fz', 'e1score', 'pop', 'ice'):
        V[f'+{c}'] = dict(alpha=0.6, lam_gl=1, extra=c)
    v4 = {m: g.sort_values('rank').smiles.tolist() for m, g in st[st.stage == 'v4'].groupby('molecule_id')}
    fin = {m: g.sort_values('rank').smiles.tolist() for m, g in st[st.stage == 'final'].groupby('molecule_id')}
    rows, meta = [], {}
    for name, cfg in V.items():
        n_rer = 0
        for m, vs in v4.items():
            e = ENG.get(m)
            if not (e and e.get('smiles')):
                rows.append((name, m, ';'.join(vs[:25]))); continue
            fsm, fk, fsc = fuse2(vs, e['smiles'], e['keys'], cfg['alpha'])
            g = GL.get(m, {}) or {}
            g = g if any(v is not None for v in g.values()) else {}
            dicts, lams = [], []
            if g and cfg['lam_gl'] > 0:
                dicts.append(g); lams.append(float(cfg['lam_gl']))
            if cfg['extra'] == 'ice':
                dicts.append(ICE.get(m, {}) or {}); lams.append(1.0)
            elif cfg['extra']:
                dicts.append(cue[cfg['extra']].get(m, {})); lams.append(1.0)
            # cell 19 は ICE の dict が空でない分子だけ並べ替える (`if ice:`)。MB116 は 116/116 で ICE の dict がある
            if ICE.get(m) and dicts and (g or cfg['extra']):
                o = gl_fuse.rerank_multi(fsm, fk, fsc, [form(x) for x in fsm], dicts, lams, top_n=len(fsm))
                n_rer += int(o[:25] != list(range(min(25, len(o)))))
                fsm = [fsm[i] for i in o]
            rows.append((name, m, ';'.join(fsm[:25])))
        meta[name] = dict(cfg, n_reordered=n_rer)
    df = pd.DataFrame(rows, columns=['variant', 'molecule_id', 'smiles'])
    base = df[df.variant == 'gl1'].set_index('molecule_id').smiles
    same = sum(int([sk(x) for x in base[m].split(';')] == [sk(x) for x in fin[m][:25]]) for m in fin)
    meta['identity_gl1_vs_final'] = same
    df.to_parquet(os.path.join(OUT, 'sweep.parquet'), index=False)
    json.dump(meta, open(os.path.join(OUT, 'sweep_meta.json'), 'w'), indent=1)
    print('[p047 sweep] identity', same, '/', len(fin), flush=True)
    assert same == len(fin), '基準の変種が replay の final と合わない'


if __name__ == '__main__':
    main()
