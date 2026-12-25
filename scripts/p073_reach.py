"""PROP-073 gate 0: 「本当にどこにも無い」正解に、DB の構造の修飾 1 手 (scripts/p073_mods.py) で届くかを数える。

段 (--stage):
  targets : 対象の集合 (T1 J-alt nowhere、T2 E180 nowhere) を数えて、spectrum・list 種と一緒に保存。MB116・J-np は数だけ
  trainidx: train 構造 (label_keys 全行) の式・骨格の表 (層 b・c の判定用)
  logits  : FPNet A (ECFP4 2048) の spectrum ごとの logits (T1 = p002 の保存物の h0/h1 平均、T2 = CPU で推論)
  control : 陽性対照 (可逆性 60 分子・既知の対) と陰性対照 (別分子の正解、200 組)。失敗は assert
  reach   : 分子ごとに N1m(正解)・W の DB 候補・L の list 種・生成候補・p̂ を数える (並列)
一致は casmi.metric.metric_key のみ (骨格 casmi.pubchem.skeleton は key 一致の必要条件としての前選別)。
usage: CASMI_MAX_WORKERS=24 scripts/run_limited.sh --cores 24 .venv/bin/python scripts/p073_reach.py --stage reach
"""
from __future__ import annotations

import argparse, json, os, sys, time, zlib
from collections import Counter, defaultdict
from multiprocessing import get_context

import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [os.path.join(ROOT, 'src'), HERE]
from rdkit import Chem, RDLogger
from casmi.metric import metric_key, rdkit_version_ok
from casmi.pubchem import PubChemIndex, hform_hash, skeleton
from p073_mods import MODS, DELTA, fstr, mol_counts, neighbors_mod, prep

RDLogger.DisableLog('rdApp.*')
P = os.path.join(ROOT, 'data/processed')
OUT = os.path.join(P, 'p073')
EVD = os.path.join(ROOT, 'experiments/evidence/p073-g0')
PPM = 10.0
S_L, S_W = (5, 25), (5, 25, 100)
LAYERS = ('a', 'b', 'c')
MAIN = ('b', 5, 25)  # 層 b・L5 ∪ W25 (p073-prereg)
CONFIGS = [('b', 5, 25), ('b', 5, 5), ('b', 25, 100), ('b', 5, 0), ('b', 0, 25), ('a', 5, 25), ('c', 5, 25)]
_PT = Chem.GetPeriodicTable()


def mono_mass(c: Counter) -> float:
    return float(sum(n * _PT.GetMostCommonIsotopeMass(e) for e, n in c.items()))


def hform_of(c: Counter) -> int:
    return hform_hash(''.join(f'{k}{c[k]}' for k in sorted(c) if k != 'H'))


def cnt_of_str(f):
    from p073_mods import fdict
    return fdict(f)


# ================================================================ targets
def stage_targets():
    os.makedirs(OUT, exist_ok=True); os.makedirs(EVD, exist_ok=True)
    kc = pd.read_parquet(os.path.join(P, 'p071/db/keys_coco.parquet'), columns=['mk'])
    ko = pd.read_parquet(os.path.join(P, 'p071/db/keys_old.parquet'), columns=['mk'])
    kn = pd.read_parquet(os.path.join(P, 'p071/db/keys_new.parquet'), columns=['mk'])
    coco = set(kc.mk.dropna()) | set(pd.read_parquet(os.path.join(P, 'candidate_db/coconut_2026-10.parquet'), columns=['key']).key)
    bio = set(ko.mk.dropna()) | set(kn.mk.dropna())
    res = {}
    # T1
    d = pd.read_parquet(os.path.join(P, 'p036/sets/jalt_nowhere.parquet'))
    n0 = len(d)
    inb, inc = d.truth_key.isin(bio), d.truth_key.isin(coco)
    d = d[~inb & ~inc].copy()
    res['T1'] = dict(n_nowhere=n0, in_bio=int(inb.sum()), in_engine_coconut=int(inc.sum()), n=len(d))
    lst = pd.read_parquet(os.path.join(P, 'p020/judge_f100r1/s_all/t0/cands_s0.parquet'))
    lst = lst.sort_values(['qid', 'pos']).drop_duplicates(['qid', 'key'])
    pm = pd.read_parquet(os.path.join(P, 'p020/pool_m1c/pool.parquet'), columns=['key', 'smiles']).drop_duplicates('key').set_index('key')['smiles']
    rows = []
    for r in d.itertuples():
        keys = lst.loc[lst.qid == r.molecule_id, 'key'].dropna().head(max(S_L)).tolist()
        smis = [pm[k] for k in keys if k in pm.index]
        assert len(smis) == len(keys), r.molecule_id
        sp = json.loads(r.spectra_json)
        rows.append(dict(molecule_id=r.molecule_id, set='T1', truth_smiles=r.truth_smiles.split(',')[0], truth_key=r.truth_key,
                         list_smiles=smis, list_keys=keys, spec_rows=[int(s['row']) for s in sp],
                         spectra=json.dumps([dict(mz=list(map(float, s['mzs'])), it=list(map(float, s['ints'])), prec=float(s.get('precursor_mz', r.precursor_mz)),
                                                  adduct=s.get('adduct', r.adduct), pol=1 if str(s.get('adduct', r.adduct)).endswith('+') else 0) for s in sp]),
                         form_rank=int(r.form_rank)))
    # T2
    t = pd.read_parquet(os.path.join(P, 'p033/panels/e180_all1572/truth.parquet'))
    pr = pd.read_parquet(os.path.join(ROOT, 'experiments/evidence/p028-g0/enveda180_pc_reach.parquet'))
    m = t.merge(pr[['key', 'in_window', 'reason']], on='key', how='left')
    assert m.in_window.notna().all()
    nw = m[~m.in_window.astype(bool)].copy()
    inb2, inc2 = nw.key.isin(bio), nw.key.isin(coco)
    pv1 = set(pd.read_parquet(os.path.join(P, 'candidate_db/pool_v1/pool.parquet'), columns=['key']).key)
    inp = nw.key.isin(pv1)
    nw = nw[~inb2 & ~inc2 & ~inp]
    res['T2'] = dict(n_e180=len(t), not_in_pubchem=int((~m.in_window.astype(bool)).sum()), in_bio=int(inb2.sum()),
                     in_coconut=int(inc2.sum()), in_pool_v1=int(inp.sum()), n=len(nw))
    sp = pd.concat([pd.read_parquet(os.path.join(P, f'p033/panels/{p}/test.parquet')) for p in ('e180_400', 'e180_rest1172')])
    fin = {}
    for p in ('e180_400', 'e180_rest1172'):
        V68 = pd.read_parquet(os.path.join(P, 'p068/g0', p, 'p068_variants.parquet'))
        V70 = pd.read_parquet(os.path.join(P, 'p070/g0', p, 'p070_variants.parquet'))
        f = dict(zip(*V68[V68.variant == 'rank2:post'][['molecule_id', 'smiles']].astype(str).values.T))
        f.update(dict(zip(*V70[V70.variant == 'r150:post'][['molecule_id', 'smiles']].astype(str).values.T)))
        fin.update(f)
    for r in nw.itertuples():
        g = sp[sp.molecule_id == r.molecule_id]
        assert len(g) > 0 and r.molecule_id in fin, r.molecule_id
        smis = [s for s in fin[r.molecule_id].split(';') if s][:max(S_L)]
        rows.append(dict(molecule_id=r.molecule_id, set='T2', truth_smiles=r.smiles, truth_key=r.key, list_smiles=smis,
                         list_keys=[None] * len(smis), spec_rows=[],
                         spectra=json.dumps([dict(mz=list(map(float, a)), it=list(map(float, b)), prec=float(c), adduct=e, pol=1 if pm_ == 'positive' else 0)
                                             for a, b, c, e, pm_ in zip(g.ms2_mzs, g.ms2_normalized_intensities, g.precursor_mz, g.adduct, g.ionization_mode)]),
                         form_rank=-1))
    # MB116・J-np は数だけ
    ov = json.load(open(os.path.join(ROOT, 'experiments/evidence/p071-gate0/db_overlap.json')))
    res['MB116'] = dict(n=ov['truth']['MB116']['n_mol'], in_engine_pool=ov['truth']['MB116']['in_pool_old'],
                        nowhere=ov['truth']['MB116']['n_mol'] - ov['truth']['MB116']['in_pool_old'])
    tp = pd.read_parquet(os.path.join(P, 'p010/truth_pc_v2/truth_pc.parquet'), columns=['set', 'cls'])
    res['J-np'] = tp[tp.set == 'J-np'].cls.value_counts().to_dict()
    res['J-alt_cls'] = tp[tp.set == 'J-alt'].cls.value_counts().to_dict()
    df = pd.DataFrame(rows)
    df.to_parquet(os.path.join(OUT, 'targets.parquet'), index=False)
    json.dump(res, open(os.path.join(EVD, 'targets.json'), 'w'), indent=1, ensure_ascii=False)
    print(json.dumps(res, ensure_ascii=False, indent=1))


# ================================================================ train の式・骨格
def _skel_row(s):
    m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
    if m is None:
        return None, None
    return skeleton(s), fstr(mol_counts(m))


def stage_trainidx():
    lk = pd.read_parquet(os.path.join(P, 'label_keys.parquet'), columns=['normalized_smiles', 'metric_key'])
    lk = lk.dropna().drop_duplicates('metric_key')
    with get_context('spawn').Pool(int(os.environ.get('CASMI_MAX_WORKERS', 8))) as p:
        r = p.map(_skel_row, lk.normalized_smiles.tolist(), chunksize=500)
    lk['skel'] = [a for a, _ in r]
    lk['formula'] = [b for _, b in r]
    assert lk.skel.notna().mean() > 0.99
    lk.to_parquet(os.path.join(OUT, 'train_idx.parquet'), index=False)
    print(len(lk), 'train 構造', flush=True)


# ================================================================ FPNet A の logits
def stage_logits():
    import torch
    from casmi.channels.fpnet import ADDUCT_ID, FPNet, batchify
    from casmi.spectra import preprocess
    tg = pd.read_parquet(os.path.join(OUT, 'targets.parquet'))
    rows = np.load(os.path.join(P, 'p002/fpnet_logit_rows.npy'))
    L0 = np.load(os.path.join(P, 'p002/fpnet_h0_logits.npy'), mmap_mode='r')
    L1 = np.load(os.path.join(P, 'p002/fpnet_h1_logits.npy'), mmap_mode='r')
    nets = []
    for h in (0, 1):
        n = FPNet(); n.load_state_dict(torch.load(os.path.join(P, f'p002/fpnet_h{h}.pt'), map_location='cpu')); n.eval(); nets.append(n)
    out = {}
    for r in tg.itertuples():
        if r.set == 'T1':
            idx = np.searchsorted(rows, r.spec_rows)
            assert (rows[idx] == np.asarray(r.spec_rows)).all(), r.molecule_id
            out[r.molecule_id] = (L0[idx].astype(np.float32) + L1[idx].astype(np.float32)) / 2
        else:
            sp = json.loads(r.spectra)
            pp = [preprocess(np.array(s['mz']), np.array(s['it']), s['prec']) for s in sp]
            mz, it, mask = batchify([a for a, _ in pp], [b for _, b in pp])
            t = lambda x, dt=torch.float32: torch.as_tensor(x, dtype=dt)  # noqa: E731
            x = (t(mz), t(it), t(mask, torch.bool), t(np.array([s['prec'] for s in sp], np.float32)),
                 t(np.array([s['pol'] for s in sp]), torch.long), t(np.array([ADDUCT_ID.get(s['adduct'], 0) for s in sp]), torch.long))
            with torch.no_grad():
                out[r.molecule_id] = ((nets[0](*x) + nets[1](*x)) / 2).numpy().astype(np.float32)
    for k, v in out.items():
        assert np.abs(v).sum() > 0, f'logits が全ゼロ: {k}'
    np.savez(os.path.join(OUT, 'logits.npz'), **{k.replace(':', '__'): v for k, v in out.items()})
    print('logits', len(out), flush=True)


# ================================================================ DB (worker 共有)
G = {}


def _init():
    from casmi.fp import _gen
    G['pc'] = PubChemIndex()
    pool = pd.read_parquet(os.path.join(P, 'candidate_db/pool_v1/pool.parquet'), columns=['key', 'smiles', 'formula', 'mass', 'j_group'])
    pool = pool[pool.j_group < 0].sort_values('mass', kind='stable').reset_index(drop=True)
    G['pool'] = pool; G['pmass'] = pool.mass.to_numpy(float)
    bio = pd.concat([pd.read_parquet(os.path.join(P, f'p071/db/keys_{n}.parquet'), columns=['smiles', 'mk', 'mass']) for n in ('old', 'new')])
    bio = bio.dropna(subset=['mk']).drop_duplicates('mk').sort_values('mass', kind='stable').reset_index(drop=True)
    G['bio'] = bio; G['bmass'] = bio.mass.to_numpy(float)
    G['bio_keys'] = set(bio.mk)
    G['coco_keys'] = set(pd.read_parquet(os.path.join(P, 'p071/db/keys_coco.parquet'), columns=['mk']).mk.dropna()) | \
        set(pd.read_parquet(os.path.join(P, 'candidate_db/coconut_2026-10.parquet'), columns=['key']).key)
    tr = pd.read_parquet(os.path.join(OUT, 'train_idx.parquet'))
    G['train_keys'] = set(tr.metric_key)
    G['train_skel'] = defaultdict(set)
    for s, f in zip(tr.skel, tr.formula):
        G['train_skel'][f].add(s)
    G['gen'] = _gen()
    G['logits'] = dict(np.load(os.path.join(OUT, 'logits.npz')))


def _win(arr, m):
    return np.searchsorted(arr, m * (1 - PPM * 1e-6)), np.searchsorted(arr, m * (1 + PPM * 1e-6), 'right')


def gather(c: Counter) -> dict:
    """式 c の DB 構造 {canonical SMILES: dict(pc, pool, bio, key)}。PubChem は質量窓 + 重原子組成、pool・BIO は式で照合。"""
    f = fstr(c)
    m = mono_mass(c)
    out = {}
    pc = G['pc']
    rows = pc.window([m], PPM)
    if len(rows):
        hf = hform_of(c)
        rows = rows[np.asarray(pc.hform[rows]) == hf]
        for s in pc.smiles(rows):
            out.setdefault(s, dict(pc=True, pool=False, bio=False, key=None))
    lo, hi = _win(G['pmass'], m)
    sub = G['pool'].iloc[lo:hi]
    for s, k, ff in zip(sub.smiles, sub.key, sub.formula):
        if ff == f:
            e = out.setdefault(s, dict(pc=False, pool=False, bio=False, key=None))
            e['pool'], e['key'] = True, k
    lo, hi = _win(G['bmass'], m)
    for s, k in zip(G['bio'].smiles.iloc[lo:hi], G['bio'].mk.iloc[lo:hi]):
        mm = Chem.MolFromSmiles(s)
        if mm is None:
            continue
        Chem.RemoveStereochemistry(mm)
        if mol_counts(mm) != c:
            continue
        s2 = Chem.MolToSmiles(mm)
        e = out.setdefault(s2, dict(pc=False, pool=False, bio=False, key=None))
        e['bio'], e['key'] = True, e['key'] or k
    return out


def canon_merge(raw: dict) -> dict:
    """文字列を同じ RDKit で canonical に直して出どころの flag を合併する。"""
    out = {}
    for s, e in raw.items():
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        Chem.RemoveStereochemistry(m)
        cs = Chem.MolToSmiles(m)
        o = out.setdefault(cs, dict(pc=False, pool=False, bio=False, key=None, mol=m))
        o['pc'] |= e['pc']; o['pool'] |= e['pool']; o['bio'] |= e['bio']; o['key'] = o['key'] or e['key']
    return out


class KeyCache(dict):
    def k(self, s):
        if s not in self:
            self[s] = metric_key(s)
        return self[s]


def layer_flags(s, e, f, cands, skel_of, kc: KeyCache):
    """候補 s の (train にあるか, 学習 fold だけか)。train は骨格 → key で照合、PubChem は同じ式の候補の骨格 → key。"""
    sk = skel_of(s)
    in_train = False
    if e['key'] is not None and e['key'] in G['train_keys']:
        in_train = True
    elif sk in G['train_skel'].get(f, ()):
        in_train = kc.k(s) in G['train_keys']
    if not in_train:
        return False, False
    key = e['key'] or kc.k(s)
    if e['pc'] or e['bio'] or key in G['coco_keys'] or key in G['bio_keys']:
        return True, False
    # PubChem の別表記 (同じ骨格の PubChem 候補) にあるか
    for s2 in cands.get('_skel_pc', {}).get(sk, ()):
        if s2 != s and kc.k(s2) == key:
            return True, False
    return True, True


def loglik_mean(L, bits):
    from casmi.fp import loglik
    return np.mean([loglik(L[j], bits) for j in range(len(L))], 0)


def mf_score(smiles, spectra):
    from casmi.channels.metfrag import explained, fragment_masses, ion_masses
    fr = fragment_masses(smiles)
    v = []
    for s in spectra:
        e, _ = explained(np.asarray(s['mz']), np.asarray(s['it']), s['prec'], ion_masses(fr, s['pol'] == 1))
        if np.isfinite(e):
            v.append(e)
    return float(np.mean(v)) if v else 0.0


def pess_rank(scores, i):
    """同点は悲観的 (正解より上か同点の他候補を全部上に数える)。"""
    return int((np.delete(scores, i) >= scores[i]).sum()) + 1


def work(task):
    t0 = time.time()
    mid, sname, tsmi, tkey, lsmi, lkeys, spectra = task
    spectra = json.loads(spectra)
    L = G['logits'][mid.replace(':', '__')]
    kc = KeyCache()
    r = dict(molecule_id=mid, set=sname)
    base, arom, c0 = prep(tsmi)
    r['prep_ok'] = base is not None
    if base is None:
        r['sec'] = time.time() - t0
        return r, None
    tm = Chem.MolFromSmiles(tsmi)
    r['charge'] = Chem.GetFormalCharge(tm)
    ft = fstr(c0)
    r['formula'] = ft
    tsk = skeleton(Chem.MolToSmiles(tm))
    # ---- N1m(正解) = 1 手で正解に届く種の集合
    nt = neighbors_mod(base, arom, c0)
    r['n1_truth'] = len(nt)
    prod_by_skel = defaultdict(list)
    for s in nt:
        prod_by_skel[skeleton(s)].append(s)

    def reaches(s):
        """s が N1m(正解) にあるか → (mod, sign) か None。s→正解の向きは nt の sign の逆。"""
        if s in nt:
            return nt[s][:2]
        sk = skeleton(s)
        if sk in prod_by_skel:
            k = kc.k(s)
            for q in prod_by_skel[sk]:
                if kc.k(q) == k:
                    return nt[q][:2]
        return None

    # ---- W: 式 F ∓ Δ の DB 構造 (全修飾・両向き)
    cands, form_of = {}, {}
    nwin = {}
    for mod in MODS:
        for sign in (+1, -1):
            c = c0 + DELTA[mod] if sign > 0 else c0 - DELTA[mod]
            if sign < 0 and any((c0[e] - n) < 0 for e, n in DELTA[mod].items()):
                continue
            c = Counter({e: n for e, n in c.items() if n > 0})
            f = fstr(c)
            if f in form_of.values():
                continue
            raw = gather(c)
            mg = canon_merge(raw)
            nwin[f'{mod}{"+" if sign > 0 else "-"}'] = len(mg)
            for s, e in mg.items():
                if s not in cands:
                    cands[s] = e; form_of[s] = f
    r['n_w_cand'] = len(cands)
    r['w_windows'] = nwin
    names = list(cands)
    if names:
        bits = np.stack([G['gen'].GetFingerprintAsNumPy(cands[s]['mol']).astype(bool) for s in names])
        sc = loglik_mean(L, bits)
    else:
        sc = np.zeros(0)
    order = np.argsort(-sc, kind='stable')
    skc = {}

    def skel_of(s):
        if s not in skc:
            skc[s] = skeleton(s)
        return skc[s]
    pc_by_skel = defaultdict(list)
    # 同じ式の PubChem 候補の骨格 (層 b の「PubChem の別表記」判定用。式ごとに引けるよう候補全部)
    for s in names:
        if cands[s]['pc']:
            pc_by_skel[skel_of(s)].append(s)
    aux = {'_skel_pc': pc_by_skel}
    # 届く種 (oracle) を全候補から: 骨格が N1m(正解) のどれかと同じものだけ key
    reach_w = {}
    for s in names:
        if s in nt or skel_of(s) in prod_by_skel:
            h = reaches(s)
            if h is not None:
                reach_w[s] = h
    fl = {}

    def flags(s):
        if s not in fl:
            fl[s] = layer_flags(s, cands[s], form_of[s], aux, skel_of, kc)
        return fl[s]

    def allowed(s, layer):
        if layer == 'a':
            return True
        tr, tro = flags(s)
        return not tro if layer == 'b' else not tr
    # oracle (S = ∞)
    for layer in LAYERS:
        ok = [s for s in reach_w if allowed(s, layer)]
        r[f'O_{layer}'] = bool(ok)
        r[f'O_{layer}_mods'] = sorted({f'{reach_w[s][0]}{"+" if reach_w[s][1] < 0 else "-"}' for s in ok})
    r['O_srcs'] = Counter(('pc' if cands[s]['pc'] else '') + ('pool' if cands[s]['pool'] else '') + ('bio' if cands[s]['bio'] else '') for s in reach_w)
    # W の順位 (層ごとに許される候補の中で)
    wsel = {}
    for layer in LAYERS:
        sel = []
        for i in order:
            s = names[i]
            if allowed(s, layer):
                sel.append(s)
                if len(sel) >= max(S_W):
                    break
        wsel[layer] = sel
        hit = [j for j, s in enumerate(sel) if s in reach_w]
        r[f'W_{layer}_best_rank'] = (hit[0] + 1) if hit else None  # None = 上位 100 に届く種なし
    pos = {names[i]: j + 1 for j, i in enumerate(order)}
    r['W_a_best_rank_all'] = min((pos[s] for s in reach_w), default=None)  # 層 a の全候補の中の順位 (100 位より下も)
    # L (list 種)
    lsmi = list(lsmi)
    lreach = []
    for j, s in enumerate(lsmi):
        m = Chem.MolFromSmiles(s)
        if m is None:
            lreach.append(None); continue
        Chem.RemoveStereochemistry(m)
        cs = Chem.MolToSmiles(m)
        h = reaches(cs)
        lreach.append(h)
    lflag = {}

    def l_allowed(j, layer):
        if layer == 'a':
            return True
        if j not in lflag:
            m = Chem.MolFromSmiles(lsmi[j]); Chem.RemoveStereochemistry(m)
            cs = Chem.MolToSmiles(m)
            k = (lkeys[j] if lkeys[j] is not None else kc.k(cs))
            tr = k in G['train_keys']
            if not tr:
                lflag[j] = (False, False)
            elif k in G['coco_keys'] or k in G['bio_keys']:
                lflag[j] = (True, False)
            else:
                c = mol_counts(m)
                g = canon_merge({x: e for x, e in gather(c).items() if e['pc']})
                skk = skeleton(cs)
                inpc = any(skeleton(x) == skk and kc.k(x) == k for x in g)
                lflag[j] = (True, not inpc)
        tr, tro = lflag[j]
        return not tro if layer == 'b' else not tr
    for layer in LAYERS:
        hit = [j for j, h in enumerate(lreach) if h is not None and l_allowed(j, layer)]
        r[f'L_{layer}_best_rank'] = (min(hit) + 1) if hit else None
    r['L_same_formula'] = sum(1 for s in lsmi if (lambda m: m is not None and fstr(mol_counts(m)) == ft)(Chem.MolFromSmiles(s)))
    # ---- 生成候補 (式 F の生成物) と p̂
    truth_db = canon_merge(gather(c0))
    db_by_skel = defaultdict(list)
    for s in truth_db:
        db_by_skel[skel_of(s)].append(s)
    detail = None
    nbc = {}
    for (layer, sl, sw) in CONFIGS:
        seeds = []
        for j in range(min(sl, len(lsmi))):
            if l_allowed(j, layer):
                seeds.append(('L', lsmi[j]))
        seeds += [('W', s) for s in wsel[layer][:sw]]
        prods = {}
        for kind, s in seeds:
            if s not in nbc:
                b, ar, cc = prep(s)
                nbc[s] = {} if b is None else {q: t for q, t in neighbors_mod(b, ar, cc).items()
                                                if fstr(mol_counts(Chem.MolFromSmiles(q))) == ft}
            for q, tag in nbc[s].items():
                prods.setdefault(q, []).append((kind, s, tag[0], tag[1]))
        tag = f'{layer}_L{sl}_W{sw}'
        r[f'N_{tag}'] = len(prods)
        r[f'n_seed_{tag}'] = len(seeds)
        # 正解が生成物にあるか
        hit = None
        for q in prods:
            if skel_of(q) == tsk and (q == Chem.MolToSmiles(tm) or kc.k(q) == tkey):
                hit = q; break
        r[f'R_{tag}'] = hit is not None
        if (layer, sl, sw) == MAIN:
            # 新規率 (DB に無い生成物の割合)
            newc = 0
            for q in prods:
                sk = skel_of(q)
                if sk in db_by_skel and any(kc.k(q) == kc.k(x) for x in db_by_skel[sk]):
                    continue
                newc += 1
            r['new_frac_main'] = newc / len(prods) if prods else None
            if hit is not None:
                qs = list(prods)
                ti = qs.index(hit)
                bq = np.stack([G['gen'].GetFingerprintAsNumPy(Chem.MolFromSmiles(q)).astype(bool) for q in qs])
                fps = loglik_mean(L, bq)
                mfs = np.array([mf_score(q, spectra) for q in qs])
                r['p_fp_rank'] = pess_rank(fps, ti)
                r['p_mf_rank'] = pess_rank(mfs, ti)
                # 位置違いだけの兄弟 (届かせた種 × 同じ修飾の生成物)
                src = prods[hit]
                sib = [i for i, q in enumerate(qs) if any((p[1], p[2], p[3]) == (s0[1], s0[2], s0[3]) for p in prods[q] for s0 in src)]
                si = sib.index(ti)
                r['n_sib'] = len(sib)
                r['p_fp_rank_sib'] = pess_rank(fps[sib], si)
                r['p_mf_rank_sib'] = pess_rank(mfs[sib], si)
                r['hit_mod'] = f'{src[0][2]}{"+" if src[0][3] > 0 else "-"}'
                r['hit_kind'] = src[0][0]
                detail = dict(molecule_id=mid, prods=qs, fp=fps.tolist(), mf=mfs.tolist(), truth=hit)
    r['n_keys'] = len(kc)
    r['sec'] = time.time() - t0
    return r, detail


def tasks_of(tg):
    return [(r.molecule_id, r.set, r.truth_smiles, r.truth_key, list(r.list_smiles), list(r.list_keys), r.spectra) for r in tg.itertuples()]


def stage_reach(limit, tag):
    tg = pd.read_parquet(os.path.join(OUT, 'targets.parquet'))
    if limit:
        tg = pd.concat([g.head(limit) for _, g in tg.groupby('set')])
    tasks = tasks_of(tg)
    nw = int(os.environ.get('CASMI_MAX_WORKERS', 4))
    print(f'分子 {len(tasks)}・worker {nw}', flush=True)
    res, det = [], []
    with get_context('spawn').Pool(nw, initializer=_init) as p:
        for i, (r, d) in enumerate(p.imap_unordered(work, tasks, chunksize=1)):
            res.append(r)
            if d:
                det.append(d)
            if (i + 1) % 20 == 0:
                print(f'{i + 1}/{len(tasks)} ({time.strftime("%H:%M:%S")})', flush=True)
    df = pd.DataFrame(res)
    for c in df.columns:
        if df[c].map(lambda x: isinstance(x, (dict, Counter, list))).any():
            df[c] = df[c].map(lambda x: json.dumps(dict(x) if isinstance(x, Counter) else x, ensure_ascii=False) if x is not None else None)
    df.to_parquet(os.path.join(OUT, f'reach_{tag}.parquet'), index=False)
    json.dump(det, open(os.path.join(OUT, f'detail_{tag}.json'), 'w'))
    # 中止条件: W の DB 候補 0 件の分子が 5% 超
    z = float((df.n_w_cand.fillna(0) == 0).mean())
    print(f'W 候補 0 件の分子 {z:.3f}・prep 失敗 {int((~df.prep_ok).sum())}', flush=True)
    assert z <= 0.05, 'W の DB 候補 0 件の分子が 5% 超 (配線切れ)'
    print('done', flush=True)


# ================================================================ 対照
def _ctl(task):
    """可逆性: 正解 → N1m の 1 本 q → 正解 ∈ N1m(q)。陰性: 別分子の正解は N1m に入らない。"""
    mid, tsmi, tkey, other = task
    b, ar, c = prep(tsmi)
    if b is None:
        return None
    nt = neighbors_mod(b, ar, c)
    if not nt:
        return dict(molecule_id=mid, n1=0, ok=None, neg=None)
    rng = np.random.default_rng(zlib.crc32(mid.encode()))
    q = list(nt)[rng.integers(len(nt))]
    bq, aq, cq = prep(q)
    nq = neighbors_mod(bq, aq, cq) if bq is not None else {}
    tm = Chem.MolFromSmiles(tsmi); Chem.RemoveStereochemistry(tm)
    tc, tsk = Chem.MolToSmiles(tm), skeleton(Chem.MolToSmiles(tm))
    ok = tc in nq or any(skeleton(s) == tsk and metric_key(s) == tkey for s in nq)
    neg = 0
    for osmi, okey in other:
        om = Chem.MolFromSmiles(osmi); Chem.RemoveStereochemistry(om)
        osk = skeleton(Chem.MolToSmiles(om))
        neg += any(skeleton(s) == osk and metric_key(s) == okey for s in nt)
    return dict(molecule_id=mid, n1=len(nt), ok=ok, neg=neg, mods=Counter(v[0] for v in nt.values()))


def stage_control():
    tg = pd.read_parquet(os.path.join(OUT, 'targets.parquet'))
    t1 = tg[tg.set == 'T1'].head(60)
    allt = tg[['molecule_id', 'truth_smiles', 'truth_key']].values.tolist()
    rng = np.random.default_rng(0)
    tasks = []
    for r in t1.itertuples():
        oth = [allt[i] for i in rng.choice(len(allt), 4, replace=False) if allt[i][0] != r.molecule_id][:3]
        tasks.append((r.molecule_id, r.truth_smiles, r.truth_key, [(o[1], o[2]) for o in oth]))
    with get_context('spawn').Pool(int(os.environ.get('CASMI_MAX_WORKERS', 4))) as p:
        res = [x for x in p.map(_ctl, tasks) if x]
    ok = [x['ok'] for x in res if x['ok'] is not None]
    neg_pairs = sum(len(t[3]) for t in tasks)
    neg = sum(x['neg'] or 0 for x in res)
    # 既知の対 (両向き)
    pairs = json.load(open(os.path.join(EVD, 'known_pairs.json')))
    kp = {}
    for name, (a, b) in pairs.items():
        out = {}
        for x, y, d in ((a, b, 'fwd'), (b, a, 'rev')):
            bx, ax, cx = prep(x)
            nb = neighbors_mod(bx, ax, cx)
            ky, sy = metric_key(y), skeleton(y)
            out[d] = [list(nb[s][:2]) for s in nb if skeleton(s) == sy and metric_key(s) == ky]
        kp[name] = out
    rep = dict(reversibility_ok=int(sum(ok)), reversibility_n=len(ok), negative_hits=int(neg), negative_pairs=int(neg_pairs),
               zero_n1=sum(1 for x in res if x['n1'] == 0), n=len(res), known_pairs=kp,
               mods_total=dict(sum((x.get('mods') or Counter() for x in res), Counter())))
    json.dump(rep, open(os.path.join(EVD, 'control.json'), 'w'), indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in rep.items() if k != 'known_pairs'}, ensure_ascii=False), flush=True)
    for k, v in kp.items():
        print(k, v, flush=True)
    assert len(ok) > 0 and all(ok), '可逆性の対照が失敗'
    assert neg == 0, '陰性対照で当たりが出た (照合の配線)'
    bad = [k for k, v in kp.items() if not (v['fwd'] and v['rev'])]
    assert not bad, f'既知の対が届かない: {bad}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['targets', 'trainidx', 'logits', 'control', 'reach'])
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--tag', default='main')
    a = ap.parse_args()
    assert rdkit_version_ok()
    os.makedirs(OUT, exist_ok=True); os.makedirs(EVD, exist_ok=True)
    dict(targets=stage_targets, trainidx=stage_trainidx, logits=stage_logits, control=stage_control)[a.stage]() if a.stage != 'reach' \
        else stage_reach(a.limit, a.tag)


if __name__ == '__main__':
    main()
