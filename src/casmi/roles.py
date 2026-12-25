"""構造の台帳 roles_v1 (PROP-134) の読み口と封印の器。

台帳は data/processed/splits/roles_v1/ (structs・excl_keys・spectra・learned・meta.json、scripts/p134/roles_tables.py が書く、git 外)。
- 役割 (role: sim / dev / final / upstream) と外し方 (holdout: none / struct / query) は凍結。層は場面ごとに `layer_of` で導く
- 最終確認の組 FC1 (role == final) は封印: C・H′・9c′ の学習の問いの入口から `assert_sealed_queries` (FC1 と EV1 を塊の単位で)、前段の部品の入口から `assert_upstream_sealed` (行の単位) を呼び、読む器は `require_fc1_read` で
  env `CASMI_FC1_READ=<ledger id>` と ledger の行の 4 項目 (候補の版・比べる相手・前段の版・式と bootstrap) を要求する (PROP-134 §2.4・§3.4)
"""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# 台帳の版はここ 1 か所で決める (PROP-133 論点 11 (i) の器の切り替え、M1)。roles_v2 (FC1 に HOLDX の C2b 71 構造を足した版) は
# PROP-133 の K0 が作り、出来たら司令が main でこの 1 行を "roles_v2" に替える。env などで上書きできる形にはしない (黙って旧版を読むのを防ぐ)
ROLES_VERSION = "roles_v2"
FC1_N = {"roles_v1": 712, "roles_v2": 782}   # 版ごとの FC1 の分子の数 (K0 の負の assert が照らす)
RV = Path(os.path.realpath(ROOT / "data")) / "processed" / "splits" / ROLES_VERSION
FC1_READ_FIELDS = ("candidates_sha", "compare_to", "upstream_version", "score_def")


class SealedError(RuntimeError):
    """FC1 (封印) に触れた"""


@lru_cache(maxsize=1)
def _structs():
    import pandas as pd
    p = RV / "structs.parquet"
    assert p.exists(), f"{ROLES_VERSION} が無い: {p} (scripts/p134/roles.py の段 0)"
    return pd.read_parquet(p, columns=["group_id", "key", "cluster", "role", "holdout", "layer0", "source"])


@lru_cache(maxsize=1)
def final_keys() -> frozenset:
    s = _structs()
    return frozenset(s.key[s.role == "final"].dropna())


@lru_cache(maxsize=1)
def final_clusters() -> frozenset:
    s = _structs()
    return frozenset(s.cluster[s.role == "final"].dropna())


def excl_keys() -> set:
    import pandas as pd
    return set(pd.read_parquet(RV / "excl_keys.parquet").key)


def excl_rows() -> "pd.DataFrame":
    """up1 の学習から外す train の行 (row・excl = struct / query / copy)"""
    import pandas as pd
    sp = pd.read_parquet(RV / "spectra.parquet", columns=["row", "excl"])
    return sp[sp.excl != ""].reset_index(drop=True)


TC_SIB = 0.85      # 兄弟の線 (塊と同じ ECFP4 Tc、p110_panel.clusters)


@lru_cache(maxsize=1)
def _all_structs():
    import pandas as pd
    p = RV / "structs.parquet"
    assert p.exists(), f"{ROLES_VERSION} が無い: {p} (scripts/p134/roles.py の段 0)"
    return pd.read_parquet(p, columns=["key", "smiles_orig", "cluster", "role"])


def _fps(smiles):
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    out = []
    for s in smiles:
        m = Chem.MolFromSmiles(s)
        if m is None:
            raise SealedError(f"SMILES が読めない (封印の Tc の検査): {s}")
        out.append(gen.GetFingerprint(m))
    return out


@lru_cache(maxsize=4)
def _sealed_fps(roles: tuple):
    """封印の役割 (final / dev) の構造の ECFP4 (radius 2・2048 bit、p110_panel.fps と同じ)"""
    s = _all_structs()
    return _fps(s.smiles_orig[s.role.isin(roles)].tolist())


def assert_sealed_queries(keys, where: str = "", smiles: dict | None = None, roles=("final", "dev")) -> dict:
    """学習の問い・正例の構造の集合 (metric key) が封印の役割 (既定 FC1 = final と EV1 = dev) に**塊の単位で**触れていないこと
    (PROP-134 §2.4 (i)、考察レビュー S4)。C (δ の学習の表 p123_fit.h_table)・H′ (p134/hprime)・9c′ (p134/e1_up1 の割りの学び直し) の
    学習の問いの入口から呼ぶ。検査は 3 つ: (1) key の一致 (2) 塊 (roles_v1 の cluster = 成分 ≤ 200 はその成分) の一致
    (3) ECFP4 の Tc ≥ 0.85 の直接の近傍 (200 を超える成分の節点と、台帳の塊に居ない構造を拾う)。台帳に居ない key は `smiles` (key → SMILES) が要る。
    触れたら SealedError。返り値は数の記録"""
    from rdkit import DataStructs
    roles = tuple(roles)
    s = _all_structs()
    ks = set(k for k in keys if k)
    sealed = s[s.role.isin(roles)]
    hit = ks & set(sealed.key)
    if hit:
        raise SealedError(f"封印の役割 {roles} の構造 {len(hit)} 件が学習の集合に入っている ({where})")
    inr = s[s.key.isin(ks)]
    hc = set(inr.cluster.dropna()) & set(sealed.cluster.dropna())
    if hc:
        raise SealedError(f"封印の役割 {roles} の塊 {len(hc)} 個に学習の集合の構造が居る ({where}、兄弟)")
    sm = dict(zip(inr.key, inr.smiles_orig))
    miss = ks - set(sm)
    if miss:
        if smiles is None or any(k not in smiles for k in miss):
            raise SealedError(f"台帳に居ない key {len(miss)} 件の SMILES が無い (Tc の検査ができない、{where})")
        sm.update({k: smiles[k] for k in miss})
    ref = _sealed_fps(roles)
    for k, f in zip(sm.keys(), _fps(list(sm.values()))):
        if max(DataStructs.BulkTanimotoSimilarity(f, ref), default=0.0) >= TC_SIB:
            raise SealedError(f"封印の役割 {roles} の構造と Tc ≥ {TC_SIB} の構造が学習の集合に居る ({where}): {k}")
    return dict(where=where, n_keys=len(ks), n_in_roles=int(len(inr)), n_tc_checked=len(sm), roles=list(roles))


def assert_no_final(keys, where: str = "", smiles: dict | None = None) -> dict:
    """学習の問いの集合 (metric key の iterable) が FC1 の構造に**塊の単位で**触れていないこと (key・塊・Tc ≥ 0.85)。
    EV1 も守る入口は `assert_sealed_queries` (既定で final と dev)。前段の部品 (Q・own D・fragnet) は行の単位の `assert_upstream_sealed`"""
    return assert_sealed_queries(keys, where=where, smiles=smiles, roles=("final",))


@lru_cache(maxsize=1)
def final_struct_keys() -> frozenset:
    """FC1 のうち構造ごと外す側 (C2a・C2b) の key。FC1 の C1 は問いだけ外す (holdout = query) ので構造は上流の学習に居てよい"""
    s = _structs()
    return frozenset(s.key[(s.role == "final") & (s.holdout == "struct")].dropna())


def assert_upstream_sealed(rows=None, keys=None, where: str = "") -> None:
    """上流の部品 (Q・own D・fragnet) の学習の入口で呼ぶ封印の検査 (PROP-134 §2.1・§2.4 (i))。
    rows = 学習に使う train の行番号 (split_v2 の row)、keys = 正例・decoy・pool・親・found の metric key。
    (1) rows ∩ roles_v1 の外す行 (spectra.excl = struct / query / copy) = ∅ (FC1 の C1 の問いと写しを含む)
    (2) keys ∩ excl_keys = ∅ かつ keys ∩ FC1 の構造ごとの側 = ∅。FC1 の C1 の構造 (holdout = query) は test の C1 と同じく
    上流が学んでよいので、構造の単位の assert_no_final ではなくこの関数を使う (C・H′・9c′ の問いの集合には assert_no_final)"""
    if rows is not None:
        import numpy as np
        er = excl_rows()
        hit = np.intersect1d(np.asarray(rows, dtype=np.int64), er.row.to_numpy(np.int64))
        if len(hit):
            fr = er[er.row.isin(hit)]
            raise SealedError(f"roles_v1 の外す行 {len(hit)} 本が学習に入っている ({where}): {fr.excl.value_counts().to_dict()}")
    if keys is not None:
        ks = set(k for k in keys if k)
        hf = final_struct_keys() & ks
        if hf:
            raise SealedError(f"FC1 (封印) の構造ごとの側 {len(hf)} 件が上流の集合に入っている ({where})")
        hx = excl_keys() & ks
        if hx:
            raise SealedError(f"excl_keys の {len(hx)} 件が上流の集合に入っている ({where})")


def require_fc1_read(ledger_path: str | os.PathLike | None = None) -> dict:
    """FC1 の問い・候補・特徴を読む前に呼ぶ。env CASMI_FC1_READ の ledger 行に 4 項目が無ければ SealedError"""
    lid = os.environ.get("CASMI_FC1_READ")
    if not lid:
        raise SealedError("FC1 は封印 (CASMI_FC1_READ=<ledger id> が要る、PROP-134 §3.4)")
    lp = Path(ledger_path) if ledger_path else ROOT / "experiments" / "ledger.jsonl"
    row = None
    for line in open(lp, encoding="utf-8"):
        r = json.loads(line)
        if r.get("id") == lid:
            row = r
    if row is None:
        raise SealedError(f"ledger に {lid} が無い")
    fc = (row.get("metric") or {}).get("fc1_read") or {}
    miss = [f for f in FC1_READ_FIELDS if not fc.get(f)]
    if miss:
        raise SealedError(f"{lid} の metric.fc1_read に {miss} が無い")
    return fc


def reject_final_queries(group_ids, where: str = "") -> None:
    """候補の表・特徴の builder 用: 問いの group に FC1 が居れば、読む許可 (require_fc1_read) が無い限り止める"""
    s = _structs()
    fin = set(s.group_id[s.role == "final"])
    if fin & set(int(g) for g in group_ids):
        require_fc1_read()


def layer_of(has_noncopy_ref, in_pool, reachable_other) -> str:
    """問いごとの層 (参照の library の版・候補の版を与えた後の事実から導く):
    C1 = 写しでない参照 >= 1 / C2a = 参照なし ∧ 正解が自前の pool に居る / C2b = 参照なし ∧ pool の外 ∧ PubChem 等で届く / C3 = どこにも無い"""
    if has_noncopy_ref:
        return "C1"
    if in_pool:
        return "C2a"
    if reachable_other:
        return "C2b"
    return "C3"


# ================================================================ PROP-137: 封印の例外 2 つ (交差 cross_only・全学習 final_train) と重みの sha の台帳
# 例外は np-examples の 241 構造 (EV1.C1 の半分、source == np_examples) だけを C の学習に入れる。動作は 1 つ:
#   学ぶ np の構造を封印の参照から抜いて検査し、学ぶ np に近い (同じ塊か Tc >= 0.85) EV1 の分子は落とさず `near` で返す。FC1 に触れたら今までどおり例外。
# 割り・全学習の集合・重みは sha で見分ける。sha の台帳は git 管理の JSON (SEAL_REG)、その sha を ledger の `p137-rule` の `seal_registry_sha` が持つ。
# (PROP-137 §2.4、論点 1)
import hashlib
from dataclasses import dataclass

SEAL_REG = ROOT / "experiments" / "seal" / "p137_seal_registry.json"
SEAL_RULE_ID = "p137-rule"
WEIGHT_KINDS = ("cross_only", "final_train", "legacy_ok")


def _sha_keys(keys) -> str:
    return hashlib.sha256(json.dumps(sorted(set(keys))).encode()).hexdigest()


def file_sha(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


@lru_cache(maxsize=1)
def np_keys() -> frozenset:
    """np-examples の 241 構造の key (EV1.C1、holdout = query)"""
    s = _structs()
    k = frozenset(s.key[s.source == "np_examples"].dropna())
    assert len(k) == 241, len(k)
    return k


@dataclass(frozen=True)
class CrossSplit:
    """交差の割り。split_id = 'p137-npx-r{k}'、half = 学習側の半分 (0/1)。train_np ∪ score_np = np の 241、交わり ∅"""
    split_id: str
    half: int
    train_np: frozenset
    score_np: frozenset

    def sha(self) -> str:
        return hashlib.sha256(json.dumps([self.split_id, int(self.half), sorted(self.train_np), sorted(self.score_np)]).encode()).hexdigest()


@dataclass(frozen=True)
class FinalTrain:
    """全学習 (NP_full)。np_keys = 学ぶ np の key (241 構造)"""
    np_keys: frozenset

    def sha(self) -> str:
        return hashlib.sha256(json.dumps(["final_train", sorted(self.np_keys)]).encode()).hexdigest()


def _load_registry(path=None) -> dict:
    p = Path(path) if path else SEAL_REG
    if not p.exists():
        raise SealedError(f"封印の例外の台帳が無い: {p} (PROP-137 の p137-rule の前に作る)")
    return json.loads(p.read_text())


def _registry() -> dict:
    """台帳を読み、ledger の p137-rule の seal_registry_sha と照らす (照らせなければ例外)。テストでは差し替える"""
    reg = _load_registry()
    sha = file_sha(SEAL_REG)
    lp = ROOT / "experiments" / "ledger.jsonl"
    row = None
    for line in lp.read_text().splitlines():
        if f'"{SEAL_RULE_ID}"' in line:
            r = json.loads(line)
            if r.get("id") == SEAL_RULE_ID:
                row = r
    if row is None:
        raise SealedError(f"ledger に {SEAL_RULE_ID} が無い (例外の割り・全学習は値の前に登録した物だけを受ける)")
    reg_sha = row.get("seal_registry_sha") or (row.get("metric") or {}).get("seal_registry_sha")
    if reg_sha != sha:
        raise SealedError(f"台帳の sha {sha[:12]} が {SEAL_RULE_ID} の seal_registry_sha {str(reg_sha)[:12]} と違う")
    return reg


def _check_registered(ex, kind: str) -> None:
    reg = _registry()
    ok = set(reg.get("cross_splits" if kind == "cross" else "final_trains", {}).values())
    if ex.sha() not in ok:
        raise SealedError(f"登録の無い {type(ex).__name__} (sha {ex.sha()[:12]}、{SEAL_RULE_ID} に無い)")


def _near(np_learn: set, roles: tuple, s) -> tuple:
    """学ぶ np の構造に近い (同じ塊か Tc >= 0.85) 封印の役割の構造。FC1 (final) に近ければ例外、EV1 (dev) は返す"""
    from rdkit import DataStructs
    learn = s[s.key.isin(np_learn)]
    other = s[s.role.isin(roles) & ~s.key.isin(np_learn)]
    cl = set(learn.cluster.dropna())
    hit_cl = other[other.cluster.isin(cl)]
    if (hit_cl.role == "final").any():
        raise SealedError(f"学ぶ np の塊に FC1 の構造が {int((hit_cl.role == 'final').sum())} 件居る")
    near = set(hit_cl.key)
    if len(other):
        ofp = _fps(other.smiles_orig.tolist())
        okeys = other.key.tolist(); orole = other.role.tolist()
        for f in _fps(learn.smiles_orig.tolist()):
            sim = DataStructs.BulkTanimotoSimilarity(f, ofp)
            for j, v in enumerate(sim):
                if v >= TC_SIB:
                    if orole[j] == "final":
                        raise SealedError(f"学ぶ np の構造と Tc ≥ {TC_SIB} の FC1 の構造が居る: {okeys[j]}")
                    near.add(okeys[j])
    return near, len(learn)


def assert_sealed_queries_x(keys, where: str = "", smiles: dict | None = None, roles=("final", "dev"),
                            cross: CrossSplit | None = None, final: FinalTrain | None = None) -> dict:
    """`assert_sealed_queries` の例外つき版 (PROP-137 §2.4)。cross か final の片方だけを受ける。
    学ぶ np の key は封印の参照から抜いて検査し (FC1 は今までどおり)、ほかの key は今までどおり検査する。
    返り値に near (学ぶ np に近い EV1 の key) と例外の発火の記録を持つ"""
    if cross is not None and final is not None:
        raise SealedError(f"cross と final を同時に渡した ({where})")
    if cross is None and final is None:
        return assert_sealed_queries(keys, where=where, smiles=smiles, roles=roles)
    ks = set(k for k in keys if k)
    allnp = np_keys()
    if cross is not None:
        if not cross.split_id or cross.half not in (0, 1):
            raise SealedError(f"割りの id が無い CrossSplit ({where})")
        if cross.train_np & cross.score_np or (cross.train_np | cross.score_np) != allnp:
            raise SealedError(f"CrossSplit の学習側と採点側が np の 241 を割っていない ({where})")
        _check_registered(cross, "cross")
        learn = set(cross.train_np)
        bad = ks & set(cross.score_np)
        if bad:
            raise SealedError(f"採点側の np の key {len(bad)} 件が学習の集合に入っている ({where}、{cross.split_id})")
    else:
        if not set(final.np_keys) <= allnp:
            raise SealedError(f"np でない key {len(set(final.np_keys) - allnp)} 件を入れた FinalTrain ({where})")
        _check_registered(final, "final")
        learn = set(final.np_keys)
    np_in = ks & learn
    rest = ks - learn
    rep = assert_sealed_queries(rest, where=where, smiles=smiles, roles=roles) if rest else dict(where=where, n_keys=0)
    s = _all_structs()
    near, n_learn = _near(np_in, tuple(roles), s)
    if cross is not None and near & set(cross.score_np):
        raise SealedError(f"採点側の np が学習側の np に近い ({len(near & set(cross.score_np))} 件、K-split の群の作りの破れ、{cross.split_id})")
    rep.update(exception="cross_only" if cross is not None else "final_train",
               split_id=cross.split_id if cross is not None else "final", half=cross.half if cross is not None else None,
               n_np_passed=len(np_in), n_np_learn_in_ledger=n_learn, near=sorted(near), n_near=len(near), fired=1)
    return rep


# ---------------------------------------------------------------- 重みの sha の台帳 (cross_only / final_train / legacy_ok)
WEIGHTS_ADDED = SEAL_REG.with_name("p137_weights_added.jsonl")


def _weight_reg() -> dict:
    """legacy_ok は台帳 (p137-rule で sha を凍結)、cross_only・final_train は学んだ時点の追記 (WEIGHTS_ADDED)。同じ sha が別の扱いで 2 度出たら例外"""
    reg = dict(_registry().get("weights", {}))
    # PROP-146: 146 の追記の file (WEIGHTS_ADDED_P146) も合わせて引く (137 の行の扱いは変えない)
    for wf in (WEIGHTS_ADDED, globals().get("WEIGHTS_ADDED_P146")):
        if wf is None or not wf.exists():
            continue
        for line in wf.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if r["sha"] in reg and reg[r["sha"]]["kind"] != r["kind"]:
                    raise SealedError(f"同じ sha の重みが 2 つの扱いで台帳に居る: {r['sha'][:12]}")
                reg[r["sha"]] = r
    return reg


def weight_kind(path) -> tuple:
    """重みの txt の sha256 で扱いを決める。名前 (`_crossonly_`・`_finaltrain_`) と添え書き (<txt>.json の seal) が sha と食い違えば例外。
    どの台帳にも無い sha は例外。返り値 = (kind, 台帳の行)"""
    p = Path(path)
    sha = file_sha(p)
    reg = _weight_reg()
    ent = reg.get(sha)
    if ent is None or ent.get("kind") not in WEIGHT_KINDS:
        raise SealedError(f"sha の台帳に無い重み: {p.name} ({sha[:12]})")
    kind = ent["kind"]
    name_kind = "cross_only" if "_crossonly_" in p.name else ("final_train" if "_finaltrain_" in p.name else None)
    if name_kind is not None and name_kind != kind:
        raise SealedError(f"重みの名前の印 {name_kind} が sha の扱い {kind} と違う: {p.name}")
    side = p.with_suffix(p.suffix + ".json")
    if side.exists():
        sk = json.loads(side.read_text()).get("seal")
        if sk is not None and sk != kind:
            raise SealedError(f"添え書きの印 {sk} が sha の扱い {kind} と違う: {p.name}")
    return kind, ent


def assert_exportable(path, where: str = "") -> str:
    """重みを Dataset・NB に載せる共通の入口。final_train と legacy_ok だけを通す (cross_only・台帳に無い sha は例外)"""
    kind, _ = weight_kind(path)
    if kind == "cross_only":
        raise SealedError(f"交差の C (cross_only) は書き出せない: {Path(path).name} ({where})")
    return kind


def assert_scorable(path, score_keys, learned=None, near=None, where: str = "") -> str:
    """採点の器の入口。cross_only の C は「採点する key ∩ (学んだ np ∪ near) = ∅」、final_train の C は
    「採点する key ∩ (np の 241 ∪ near_full) = ∅」を要る (np のセル・D_EV1・D_EV1^x を NP_full から作れない)。
    learned・near は台帳の行の learned_sha・near_sha と照らす"""
    kind, ent = weight_kind(path)
    sk = set(score_keys)
    if kind == "legacy_ok":
        return kind
    if learned is None or near is None:
        raise SealedError(f"{kind} の C の採点に学んだ np と near が要る ({where})")
    if _sha_keys(learned) != ent.get("learned_sha") or _sha_keys(near) != ent.get("near_sha"):
        raise SealedError(f"学んだ np・near の sha が台帳の行と違う ({where})")
    if kind == "final_train":
        # 137 の行は np の 241 で照らす (今までどおり)。146 の行 (universe = p146-491) は学べる集合 491 で照らす
        lk = learnable_keys_p146() if ent.get("universe") == "p146-491" else np_keys()
        bad = sk & (lk | set(near))
        if bad:
            raise SealedError(f"final_train の C で np・near_full の分子 {len(bad)} 件を採点しようとした ({where})")
    bad = sk & (set(learned) | set(near))
    if bad:
        raise SealedError(f"学んだ np・near の分子 {len(bad)} 件を採点しようとした ({where})")
    return kind


def register_weight(path, kind: str, learned=(), near=(), meta: dict | None = None, reg_path=None) -> str:
    """学んだ時点で重みの sha を台帳に足す (cross_only・final_train)。legacy_ok は p137-rule の前に数え上げて足す。
    台帳の書き換えは seal_registry_sha を変えるので、cross_only・final_train の行は台帳とは別の追記の file (WEIGHTS_ADDED) に足す"""
    assert kind in ("cross_only", "final_train"), kind
    p = Path(reg_path) if reg_path else WEIGHTS_ADDED
    sha = file_sha(path)
    # 空の集合も sha を持つ (assert_scorable は _sha_keys(near) と照らすので、None だと near の無い割り r2/0・r6/0 の C を採点できない)
    row = dict(sha=sha, kind=kind, name=Path(path).name, learned_sha=_sha_keys(learned),
               near_sha=_sha_keys(near), meta=meta or {})
    with open(p, "a") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    side = Path(str(path) + ".json")
    side.write_text(json.dumps(dict(seal=kind, sha=sha, learned_sha=row["learned_sha"], near_sha=row["near_sha"], **(meta or {})),
                               ensure_ascii=False, indent=1))
    return sha


def reject_oof_es_only(df, where: str = "") -> None:
    """NP_full の OOF の np の行 (早期停止のための値、印 oof_es_only) を判定の器に渡したら例外 (5 巡目 S24 (b))"""
    if "oof_es_only" in getattr(df, "columns", []) and bool(df["oof_es_only"].any()):
        raise SealedError(f"oof_es_only の行 {int(df['oof_es_only'].sum())} 件を採点の入力に渡した ({where})")


# ================================================================ PROP-146: 491 構造 (np 241 + 未使用 250) の k 割りの交差と全学習の例外
# 137 の経路 (CrossSplit・FinalTrain・SEAL_REG・p137-rule・WEIGHTS_ADDED) は一切書き換えない。別の class と別の台帳で足す (PROP-146 §2.4、設計レビュー M1)。
# 学べる集合 (universe) = EV1.C1 の全部 = np ∪ 未使用 (source dev_np_c1)。例外の class は universe を持ち、台帳は universe の sha を持つ。
# 台帳 SEAL_REG_P146 の sha は ledger の `p146-rule` の seal_registry_sha が持つ。p146-rule の前 (段 1-0 の器の identity) だけは
# env CASMI_P146_PRE_RULE=1 で ledger との照合を飛ばせる: その間は重みを台帳に足せず (register_weight_p146 が拒む)、
# ledger に p146-rule が入った後はこの env を拒む (後から照合を外す抜け道にしない)
SEAL_REG_P146 = ROOT / "experiments" / "seal" / "p146_seal_registry.json"
SEAL_RULE_ID_P146 = "p146-rule"
WEIGHTS_ADDED_P146 = SEAL_REG.with_name("p146_weights_added.jsonl")
UNIVERSE_P146 = "p146-491"


@lru_cache(maxsize=1)
def unused_keys() -> frozenset:
    """未使用の天然物 250 構造の key (EV1.C1、source == dev_np_c1、holdout = query)"""
    s = _structs()
    k = frozenset(s.key[s.source == "dev_np_c1"].dropna())
    assert len(k) == 250, len(k)
    return k


@lru_cache(maxsize=1)
def learnable_keys_p146() -> frozenset:
    """PROP-146 の学べる集合 = np 241 ∪ 未使用 250 (491)"""
    k = frozenset(np_keys() | unused_keys())
    assert len(k) == 491, len(k)
    return k


@dataclass(frozen=True)
class CrossSplitK:
    """k 割りの交差 (PROP-146)。split_id = 'p146-u5-r{n}'、fold = 採点側の fold (0..k-1)。
    train_keys ∪ score_keys = universe (491)、交わり ∅。sha の式は 137 の CrossSplit と別 (先頭の印 'k')"""
    split_id: str
    k: int
    fold: int
    train_keys: frozenset
    score_keys: frozenset
    universe: frozenset

    def sha(self) -> str:
        return hashlib.sha256(json.dumps(["k", self.split_id, int(self.k), int(self.fold), sorted(self.train_keys),
                                          sorted(self.score_keys), _sha_keys(self.universe)]).encode()).hexdigest()


@dataclass(frozen=True)
class FinalTrainU:
    """universe を持つ全学習 (NPU_full)。keys = 学ぶ key (universe の全部)"""
    keys: frozenset
    universe: frozenset

    def sha(self) -> str:
        return hashlib.sha256(json.dumps(["final_train_u", sorted(self.keys), _sha_keys(self.universe)]).encode()).hexdigest()


def _ledger_row(rule_id: str):
    lp = ROOT / "experiments" / "ledger.jsonl"
    row = None
    for line in lp.read_text().splitlines():
        if f'"{rule_id}"' in line:
            r = json.loads(line)
            if r.get("id") == rule_id:
                row = r
    return row


def _registry_p146() -> dict:
    """146 の台帳を読み、ledger の p146-rule の seal_registry_sha と照らす。universe の sha も照らす。テストでは差し替える"""
    if not SEAL_REG_P146.exists():
        raise SealedError(f"PROP-146 の封印の台帳が無い: {SEAL_REG_P146} (scripts/p146/k5_split.py が作る)")
    reg = json.loads(SEAL_REG_P146.read_text())
    if reg.get("universe_sha") != _sha_keys(learnable_keys_p146()):
        raise SealedError("PROP-146 の台帳の universe の sha が学べる集合 (491) と違う")
    sha = file_sha(SEAL_REG_P146)
    row = _ledger_row(SEAL_RULE_ID_P146)
    if row is None:
        if os.environ.get("CASMI_P146_PRE_RULE") == "1":
            return dict(reg, _pre_rule=True)
        raise SealedError(f"ledger に {SEAL_RULE_ID_P146} が無い (例外の割り・全学習は値の前に登録した物だけを受ける)")
    if os.environ.get("CASMI_P146_PRE_RULE") == "1":
        raise SealedError(f"{SEAL_RULE_ID_P146} の登録後に CASMI_P146_PRE_RULE=1 は使えない")
    reg_sha = row.get("seal_registry_sha") or (row.get("metric") or {}).get("seal_registry_sha")
    if reg_sha != sha:
        raise SealedError(f"PROP-146 の台帳の sha {sha[:12]} が {SEAL_RULE_ID_P146} の seal_registry_sha {str(reg_sha)[:12]} と違う")
    return reg


def _check_registered_p146(ex, reg: dict) -> None:
    ok = set(reg.get("cross_splits" if isinstance(ex, CrossSplitK) else "final_trains", {}).values())
    if ex.sha() not in ok:
        raise SealedError(f"登録の無い {type(ex).__name__} (sha {ex.sha()[:12]}、{SEAL_RULE_ID_P146} の台帳に無い)")


def assert_sealed_queries_k(keys, where: str = "", smiles: dict | None = None, roles=("final", "dev"),
                            cross: CrossSplitK | None = None, final: FinalTrainU | None = None) -> dict:
    """PROP-146 の例外つきの学習の入口。cross (k 割り) か final (全学習) の片方だけを受ける。
    学ぶ key (universe の学習側) は封印の参照から抜いて検査し (FC1 は今までどおり例外)、ほかの key は今までどおり検査する。
    返り値に near (学ぶ key に近い EV1 の key) と発火の記録。採点側の key が学習に入る・採点側が学習側に near・
    universe が 491 でない・台帳に無い割りは例外"""
    if cross is not None and final is not None:
        raise SealedError(f"cross と final を同時に渡した ({where})")
    if cross is None and final is None:
        return assert_sealed_queries(keys, where=where, smiles=smiles, roles=roles)
    ks = set(k for k in keys if k)
    uni = learnable_keys_p146()
    ex = cross if cross is not None else final
    if frozenset(ex.universe) != uni:
        raise SealedError(f"universe が PROP-146 の学べる集合 (491) と違う ({where})")
    reg = _registry_p146()
    if cross is not None:
        if not cross.split_id or not (int(cross.k) >= 2 and 0 <= int(cross.fold) < int(cross.k)):
            raise SealedError(f"割りの id・k・fold が不正な CrossSplitK ({where})")
        if cross.train_keys & cross.score_keys or (cross.train_keys | cross.score_keys) != uni:
            raise SealedError(f"CrossSplitK の学習側と採点側が universe を割っていない ({where})")
        _check_registered_p146(cross, reg)
        learn = set(cross.train_keys)
        bad = ks & set(cross.score_keys)
        if bad:
            raise SealedError(f"採点側の key {len(bad)} 件が学習の集合に入っている ({where}、{cross.split_id}/f{cross.fold})")
    else:
        if not set(final.keys) <= uni:
            raise SealedError(f"universe の外の key {len(set(final.keys) - uni)} 件を入れた FinalTrainU ({where})")
        _check_registered_p146(final, reg)
        learn = set(final.keys)
    u_in = ks & learn
    rest = ks - learn
    rep = assert_sealed_queries(rest, where=where, smiles=smiles, roles=roles) if rest else dict(where=where, n_keys=0)
    s = _all_structs()
    near, n_learn = _near(u_in, tuple(roles), s)
    if cross is not None and near & set(cross.score_keys):
        raise SealedError(f"採点側の key が学習側に近い ({len(near & set(cross.score_keys))} 件、K5-split の群の作りの破れ、{cross.split_id}/f{cross.fold})")
    rep.update(exception="cross_only_k" if cross is not None else "final_train_u", universe=UNIVERSE_P146,
               split_id=cross.split_id if cross is not None else "final", fold=int(cross.fold) if cross is not None else None,
               n_learn_passed=len(u_in), n_np_passed=len(u_in & np_keys()), n_unused_passed=len(u_in & unused_keys()),
               n_learn_in_ledger=n_learn, near=sorted(near), n_near=len(near), fired=1, pre_rule=bool(reg.get("_pre_rule")))
    return rep


def register_weight_p146(path, kind: str, learned=(), near=(), meta: dict | None = None, reg_path=None) -> str:
    """PROP-146 の重みの sha を 146 の追記の file (WEIGHTS_ADDED_P146) に足す。p146-rule の前 (pre_rule) は拒む。
    行は universe を持ち、assert_scorable は final_train の C で universe (491) ∪ near の分子の採点を拒む"""
    assert kind in ("cross_only", "final_train"), kind
    reg = _registry_p146()
    if reg.get("_pre_rule"):
        raise SealedError("p146-rule の前 (CASMI_P146_PRE_RULE) の重みは台帳に足せない")
    if not set(learned) <= learnable_keys_p146():
        raise SealedError("学んだ集合が universe (491) の外の key を含む")
    p = Path(reg_path) if reg_path else WEIGHTS_ADDED_P146
    sha = file_sha(path)
    old = _weight_reg().get(sha)
    if old is not None and old.get("kind") != kind:
        raise SealedError(f"同じ sha の重みが別の扱い {old.get('kind')} で台帳に居る: {sha[:12]}")
    row = dict(sha=sha, kind=kind, name=Path(path).name, learned_sha=_sha_keys(learned), near_sha=_sha_keys(near),
               universe=UNIVERSE_P146, universe_sha=_sha_keys(learnable_keys_p146()), meta=meta or {})
    with open(p, "a") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    side = Path(str(path) + ".json")
    side.write_text(json.dumps(dict(seal=kind, sha=sha, learned_sha=row["learned_sha"], near_sha=row["near_sha"],
                                    universe=UNIVERSE_P146, **(meta or {})), ensure_ascii=False, indent=1))
    return sha
