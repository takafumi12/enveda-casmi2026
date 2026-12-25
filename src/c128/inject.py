"""PROP-128 段 0 K1: engine 1 (v1 engine + V1FE、δ′ の e1) の候補を外から渡す「注入の器」。H・9 lane・J・NB で同じこの関数を使う (R6)。

全候補 (DB の候補も PubChem・engine 2 だけの候補も) を engine の生成の候補と同じ 1 つの経路で計算する (論点 4、B1):
  standardize_smiles → score_key → mol_props → raw_fingerprint[P.bits] → fragments_for_smiles。pid = −1 (V1FE の家族も SMILES の経路を通る)、
  is_gen = 0・gen_* = 0 (生成の列は δ では使わない)。train_sid は score_key で train の構造に引く (pool の train_sid の写像、引けなければ −1)。
  pid は呼び出し側の記帳だけに使う (この器は見ない)。
モード:
  'set'      : 候補 = 呼び出し側が set_query(smiles) で渡した列 (A の集合)、生成なし (cfg.generate = False)
  'identity' : 候補 = engine の元の窓 (P.window、drop_pid) を SMILES の経路で計算 + 生成はそのまま (元の engine と同じ候補・同じ順)。
               p111_feats.pkl の M (pid の経路) と列ごとに比べる K1 の identity 用
この file は NB のセルにそのまま埋める (Kaggle では import できないため)。casmi は呼び出し側の (v4b の) ものを受け取る。
"""
import numpy as np


class Injector:
    def __init__(self, E, chem, fragmod, cands_mod, mode='set'):
        assert mode in ('set', 'identity'), mode
        self.E, self.chem, self.frag, self.Cands, self.mode = E, chem, fragmod, cands_mod.Cands, mode
        P = E.pool
        ok = P.train_sid >= 0
        self.k2sid = dict(zip(P.key[ok].tolist(), P.train_sid[ok].tolist()))     # score_key → train の構造 (pool の写像)
        self.cache = {}
        self.cur = None
        self.stats = dict(queries=0, cands=0, fail=0, uniq=0, sid_hit=0, cache_hit=0)
        self._orig = E.candidates
        E.candidates = self.candidates
        if mode == 'set':
            E.cfg.generate = False

    # ---- 1 構造 = 生成の候補と同じ経路 (engine.generate の本体と同じ順)
    def rec(self, smi):
        r = self.cache.get(smi)
        if r is not None:
            self.stats['cache_hit'] += 1
            return r
        chem, P = self.chem, self.E.pool
        r = False
        std = chem.standardize_smiles(smi) if isinstance(smi, str) and smi else None
        if std is None and isinstance(smi, str) and smi:      # K1 (11-03): 4 級の陽イオン等は keep_charged=False で None → 電荷を残して同じ経路へ
            std = chem.standardize_smiles(smi, keep_charged=True)
            self.stats['charged_fallback'] = self.stats.get('charged_fallback', 0) + int(std is not None)
        k = chem.score_key(std) if std is not None else None
        p = chem.mol_props(std) if k is not None else None
        fp = chem.raw_fingerprint(std) if p is not None else None
        if fp is not None:
            r = dict(smiles=std, key=k, formula=p[0], mass=float(p[1]), n_heavy=int(p[2]), fp=fp[P.bits].astype(np.float32),
                     frags=self.frag.fragments_for_smiles(std), train_sid=int(self.k2sid.get(k, -1)))
            self.stats['uniq'] += 1
            self.stats['sid_hit'] += int(r['train_sid'] >= 0)
        if len(self.cache) > 300000:
            self.cache.clear()
        self.cache[smi] = r
        return r

    def set_query(self, smiles):
        """'set' のモード: 次の E.run の候補 (A の集合の SMILES、順に)。計算できない構造は落とし、ok の印 (入力の順) を返す"""
        recs = [self.rec(s) for s in smiles]
        ok = np.array([r is not False for r in recs], bool)
        self.cur = [r for r in recs if r is not False]
        self.stats['fail'] += int((~ok).sum())
        return ok

    def _cands(self, recs, gen=None):
        g = gen or []
        n = len(recs) + len(g)
        nb = self.E.pool.nbits
        fp = np.stack([r['fp'] for r in recs] + [x['fp'] for x in g]) if n else np.zeros((0, nb), np.float32)
        z = np.zeros(len(recs))
        return self.Cands(
            pid=np.full(n, -1, np.int64), key=[r['key'] for r in recs] + [x['key'] for x in g],
            smiles=[r['smiles'] for r in recs] + [x['smiles'] for x in g], formula=[r['formula'] for r in recs] + [x['formula'] for x in g],
            mass=np.array([r['mass'] for r in recs] + [x['mass'] for x in g], np.float64),
            n_heavy=np.array([r['n_heavy'] for r in recs] + [x['n_heavy'] for x in g], np.int32),
            train_sid=np.array([r['train_sid'] for r in recs] + [-1] * len(g), np.int64), fp=fp,
            frags=[r['frags'] for r in recs] + [x['frags'] for x in g],
            is_gen=np.concatenate([z, np.ones(len(g))]).astype(np.float32),
            gen_sim=np.concatenate([z, [x['sim'] for x in g]]).astype(np.float32),
            gen_steps=np.concatenate([z, [x['steps'] for x in g]]).astype(np.float32),
            gen_tan=np.concatenate([z, [x['tan'] for x in g]]).astype(np.float32))

    def candidates(self, target, drop_pid=-1, generated=None):
        self.stats['queries'] += 1
        if self.mode == 'set':
            assert self.cur is not None, '[p128 inject] set_query の前に E.run が呼ばれた'
            assert not generated, '[p128 inject] set のモードで生成の候補が来た'
            recs, self.cur = self.cur, None
            self.stats['cands'] += len(recs)
            return self._cands(recs)
        P = self.E.pool
        cand = P.window(target, self.E.cfg.ppm_win)
        if len(cand) == 0:
            cand = P.window(target, self.E.cfg.ppm_fallback)
        if drop_pid >= 0:
            cand = cand[cand != drop_pid]
        recs = [self.rec(P.smiles[c]) for c in cand]
        self.last_pid = np.asarray(cand, np.int64)[[r is not False for r in recs]]
        self.stats['fail'] += sum(r is False for r in recs)
        recs = [r for r in recs if r is not False]
        self.stats['cands'] += len(recs) + len(generated or [])
        return self._cands(recs, generated)
