#!/usr/bin/env python3
"""PROP-058: 公開 NB の日次追跡 (読むだけ。Kaggle で kernel を走らせない・提出しない)。dir 名の weekly は初版の名残

段:
  1. score の一括取得 — 検索 API (ListEntities) の kernel_document.best_public_score (kernel 単位 = 全版の最良。版ごとではない)。
     索引に無い kernel は一覧 API で補う: LB 順 (scoreDescending) の上位 100・実行日順・WATCH の作者・WATCH_REFS の作者
     (score は不明 → LB 順で後ろの索引の score を下限に、または題名の LB)。一覧の失敗は数えて facts に出す (全滅は引き金)
  2. 対象の選定 — 前回の snapshot と比べて (a) score が LB_REF - BAND 以上で新規 / score 上昇 / 更新あり、
     (b) 土台の作者 (WATCH) の新規・更新。前回が無ければ PROP-041 の public_scores.json (10-10) を前回とみなす
  3. 最新版の取得 — SDK get_kernel (CLI の owner/slug/N は 403)。429 で止まったら取れた分だけで続ける
  4. 解析 — 系譜 (参照 NB との行差が最小のもの)、自前の攻め (OWN_TAG = casmi26-p097) との diff、同じ kernel の前の版との diff、
     作者の本文・コメントにある LB の記載、依存 Dataset と台帳の照合 (未登録はライセンスを metadata で取る)、
     リーク (可視 test の molecule_id リテラル) と NIST の印 (physics.nist.gov の参照 URL は除外)、同一コードの写し (mark_copies)、
     既知の土台の包み (KNOWN_BASE_SHA)。引き金 (ii) は写し・包みでは鳴らさない
  5. 出力 — data/processed/weekly_public/<date>.md (全表) と <date>.facts.md (司令向けの事実の要約の素)。
     生データは data/processed/weekly_public/<date>/ (scores.json・targets.json・diff/)

usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p058_track.py [--date YYYY-MM-DD] [--max-fetch 40] [--no-fetch]
       [--evidence experiments/evidence/p058-w1]  (evidence に表と diff を写す。日次の通常運転では付けない)
"""
from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import date, datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(os.environ.get("P058_OUT", ROOT / "data/processed/weekly_public"))   # 試験は P058_OUT=<scratch> で本番の snapshot を汚さない
NB_DIR = ROOT / "data/external/pub_weekly"
PREV_NB_DIRS = [ROOT / "data/external/pub441", ROOT / "data/external/pub433", NB_DIR]
P041_SCORES = ROOT / "experiments/evidence/p041-s1/public_scores.json"
LICENSES = ROOT / "docs/reference/external-data-licenses.md"
KG = str(ROOT / "scripts/kg.sh")
COMP = "enveda-CASMI26-molecule-id-mass-spectra"
MY = "kanekotakafumi"   # 自チーム (検索 API は認証者の private kernel も返す) → 対象から外す

LB_REF = 0.463          # 攻めの本線 (casmi26-p097-src v2 = p086 + N1 challenger 案 B) の LB。本線が変わったら OWN・OWN_TAG・REFS[OWN] と一緒に直す (10-17 p058-d1017 で 0.442 → 0.451、10-22 p058-d1022 で 0.451 → 0.456、10-26 p058-d1026 で 0.456 → 0.463)
BAND = 0.005            # これより下は「近い」に入れない (LB 1 本の揺れ ±0.003〜0.004 + 1 分子)
B421_AUTHORS = {"lszlst", "samanyu1808"}   # 本線の土台 (b421・v14) の作者。新版は引き金 (iii)
WATCH = {"lszlst", "rajrajak99", "samanyu1808", "canqiang", "nursrijan", "flexonafft", "synthreaper",
         "obstacledeveloper", "amanatar", "spark328", "huseyinemreaksoy", "prvsiyan", "shafiquatali"}
# 検索 API の索引に出ない kernel を ref で直接追う (10-27: kozykappa の 0.468・票 53 を取り逃した)。一覧 API で owner ごとに探す
WATCH_REFS = {"kozykappa/lb-0-468-balanced-acquisition-evidence"}
QUERIES = ["casmi26", "casmi26 apex", "casmi26-b4", "casmi", "enveda casmi", "casmi 2026", "casmi26 e00", "ice fallback"]
# 系譜の参照 (diff の行数が最小のものを「土台」とみなす)
REFS = {
    "own:p097 (p086+n1chal 案 B, 0.463)": ROOT / "data/processed/kaggle_push/casmi26-p097-src/casmi26-p097.ipynb",
    "b421 (lszlst)": ROOT / "data/external/pub420/casmi26-b421/casmi26-b421.ipynb",
    "v180 = b429 (rajrajak99/lszlst)": ROOT / "data/external/pub441/lszlst__casmi26-b429/v1.ipynb",
    "V1.1 (obstacledeveloper, 0.433)": ROOT / "data/external/pub441/obstacledeveloper__casmi26-v1-1-metric-audit-and-safe-tail/v1.ipynb",
    "samanyu v14 (0.438)": ROOT / "data/external/pub441/samanyu1808__casmi26-iceberg-where-glacier-is-blind-lb-0-438/v1.ipynb",
    "flexonafft v80 (0.436)": ROOT / "data/external/pub441/flexonafft__casmi26-public-baseline-adaptation-experiments/v80.ipynb",
    # 10-15 追加: 公開の 0.44x の多くは E006 (v80 + window 40 + ICE fallback) か v7c (E006 + fraggap) の上に数十行 → 新しい部品が埋もれないように
    "E006 = lszlst p1-offset v7 (0.440)": ROOT / "data/external/pub_weekly/lszlst__casmi26-p1-offset/v7.ipynb",
    "v7c = E006+fraggap (ahmedberatozer, 0.441)": ROOT / "data/external/pub_weekly/ahmedberatozer__casmi26-v7c-e006-fraggap/v1.ipynb",
    # 10-17 追加: 公開の 0.451 の土台 = v7c + rel150 + rank2 (metric key) + 新 BIO (本線 p071 から XF を抜いた組、p058-d1017)
    "v22 = v7c+rel150+r2mi+bio (easonyanyan, 0.451)": ROOT / "data/external/pub_weekly/easonyanyan__casmi26-v22-rel150-e2r2-clean/v1.ipynb",
    # 10-22 追加: 公開の 0.46x の土台 = v22 + PubChemLite + N1A + N1 challenger (GLACIER の proxy を ICE のある分子にも・ICE と合わせた並べ替え、p058-d1022)
    "a22n1 = v22+pcl+n1a+n1chal (ahmedberatozer, 0.463)": ROOT / "data/external/pub_weekly/ahmedberatozer__casmi26-v22-n1-challenger/v1.ipynb",
    # 10-27 追加: 0.465 系 (sanpier の frozen_0465 sha aa1a43cd + neural 採点器の RRF) の 2 つの顔。包みは frozen を 1 行の文字列に
    # 埋め込むので 50〜80 行、展開した側は dmitrii data-behind v19 (frozen_0465 の中身) の上に数十〜数百行 (p058-d1026/d1027)。
    # 包みの参照は 52 行しかなく、どんな NB でも行差の最小になりやすい (新しい系統が -50 行に見えて引き金 (ii) が鳴らない) →
    # 既知の土台の sha (KNOWN_BASE_SHA) を本文に含む NB だけを包みの参照と比べる (WRAPPER_REFS)
    "frozen_0465 包み (alexchilton o1 v3, 0.467)": ROOT / "data/external/pub_weekly/alexchilton__casmi26-lb-0-467-one-knob-rrf-offset-3-to-1/v3.ipynb",
    "data-behind v19 = frozen_0465 の中身 (dmitriigluzdov, 0.464)": ROOT / "data/external/pub_weekly/dmitriigluzdov__casmi-26-the-data-behind-spectra-to-structures/v19.ipynb",
    # 11-04 追加: 公開の 0.480 の土台 = midx 0.479 + 2 本目の spectrum→structure 採点器の z 50/50 (2〜25 位、= bgunshui)。b421 との差 +900〜1,000 行で
    # 引き金 (ii) が 18 件誤発火した (p058-daily a00720、偵察で写し・合わせ直しと確認)
    "ne480 = midx+2 本目の採点器 (alexchilton v9, 0.480)": ROOT / "data/external/pub_weekly/alexchilton__casmi26-lb-0-480-neural-ensemble/v9.ipynb",
}
WRAPPER_REFS = {"frozen_0465 包み (alexchilton o1 v3, 0.467)"}
# 包みが本文に書く土台の sha256 (FROZEN_SHA256 / SOURCE_SHA256)。含む NB は「既知の土台の包み」で、引き金 (ii) の対象にしない
KNOWN_BASE_SHA = {
    "aa1a43cd050f5428cad36a82143555422bd897d1ae48ebfc733f90ce67b88743": "frozen_0465 (sanpier、dmitrii v19/v20 + PubChem 昇格の修正)",
    "d260683aca8a3c95cedde1d6ac7e89adc620926c37b132c74700f355d70d8664": "romanrozen 0.468 (frozen_0465 + leader-safe RRF)",
}
RE_SHA256 = re.compile(r"\b[0-9a-f]{64}\b")
OWN = "own:p097 (p086+n1chal 案 B, 0.463)"
OWN_TAG = "p097"   # 表の見出し用
# 土台 (b421 系・v180 系) が共通で使う 16 個。攻めの本線で精査済み (PROP-026/033) なので表では隠し、追加分だけ出す
BASE_DS = {"prvsiyan/casmi26-fp-models-v2", "dmitriigluzdov/casmi26-pubchem-popularity-prior", "prvsiyan/casmi26-ranker-features",
           "megayak/casmi26-simulated-ranker-rows", "ahmedberatozer/casmi26-fpnet-full1", "ahmedberatozer/casmi26-glacier",
           "ahmedberatozer/casmi26-iceberg", "ahmedberatozer/casmi26-pubchem-tier", "ahmedberatozer/casmi26-v2-pool",
           "ahmedberatozer/casmi26-v3-models", "ahmedberatozer/casmi26-v4b-models", "prvsiyan/chebi-lipidmaps-casmi26",
           "prvsiyan/coconut-casmi26-candidates", "hengck23/hengck23-dreams-enveda-casmi26", "metric/rdkit-2026-3-3-wheel",
           "eveliaveldrine/rdkit-wheels"}
RE_TITLE_LB = re.compile(r"lb[\s_-]*0[.-](\d{3})", re.I)
RE_MID = re.compile(r"\bm_[0-9a-f]{6}\b")
# NIST の MS ライブラリの使用の語 (NIST14/17/20/23・nist_msms・hr_msms_nist・mainlib/replib・.MSP)。
# 参照 URL (physics.nist.gov の同位体比・原子量の表、10-27 youyouwou) は先に消してから当てる (RE_NIST_REF_URL)
RE_NIST = re.compile(r"\bNIST\s*(?:1[147]|20|23)?\b|nist[_-]?(?:1[147]|20|23|msms|ms2?\b|hr|lib)|_nist\b|mainlib|replib|\.MSP\b", re.I)
_NIST_REF_HOST = r"https?://(?:www\.)?physics\.nist\.gov"
RE_NIST_REF_URL = re.compile(r"\[([^\]\n]*)\]\(\s*" + _NIST_REF_HOST + r"[^)\s]*\)|" + _NIST_REF_HOST + r"[^\s)\]'\"<>]*", re.I)
RE_BARE_NIST = re.compile(r"\bNIST\b(?!\s*(?:1[147]|20|23)\b)", re.I)


def nist_hits(txt: str) -> tuple[list[str], int]:
    """(NIST の使用の語, 除外した参照 URL の数)。markdown のリンクは文字だけ残し、文字の素の「NIST」(版の番号なし) だけを消す。"""
    n = 0

    def strip(m: re.Match) -> str:
        nonlocal n
        n += 1
        return RE_BARE_NIST.sub(" ", m.group(1)) if m.group(1) is not None else " "
    t = RE_NIST_REF_URL.sub(strip, txt)
    return sorted(set(m.group(0) for m in RE_NIST.finditer(t)))[:5], n
RE_LB = re.compile(r"(?:\bLB\b|public\s*(?:lb|score)|score)[^\n]{0,40}?\b(0\.[34]\d{2})\b", re.I)


def load_nb(path: Path) -> dict:
    """ipynb をそのまま、script kernel (.py の本文) は 1 セルの NB として読む。"""
    src = path.read_text()
    try:
        return json.loads(src)
    except json.JSONDecodeError:
        return {"cells": [{"cell_type": "code", "source": src}]}


def code_lines(nb: dict) -> list[str]:
    out = []
    for i, c in enumerate(c for c in nb["cells"] if c["cell_type"] == "code"):
        s = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
        out.append(f"#@@code{i}")
        out.extend(s.splitlines())
    return out


def all_text(nb: dict) -> str:
    return "\n".join("".join(c["source"]) if isinstance(c["source"], list) else c["source"] for c in nb["cells"])


def diff(a: list[str], b: list[str], na: str, nb_: str) -> tuple[int, int, list[str]]:
    d = list(difflib.unified_diff(a, b, na, nb_, lineterm="", n=2))
    add = sum(1 for l in d if l.startswith("+") and not l.startswith("+++"))
    rem = sum(1 for l in d if l.startswith("-") and not l.startswith("---"))
    return add, rem, d


# ---------- 1. score ----------
def fetch_scores() -> dict:
    from kaggle.api.kaggle_api_extended import KaggleApi
    from kagglesdk.search.types.search_api_service import ListEntitiesRequest, ListEntitiesFilters
    from kagglesdk.search.types.search_enums import DocumentType
    api = KaggleApi(); api.authenticate()
    out = {}
    with api.build_kaggle_client() as k:
        for q in QUERIES:
            tok = None
            for _ in range(40):
                r = ListEntitiesRequest(); f = ListEntitiesFilters(); f.query = q; f.document_types = [DocumentType.KERNEL]
                r.filters = f; r.page_size = 100
                if tok:
                    r.page_token = tok
                resp = k.search.search_api_client.list_entities(r)
                for d in resp.documents:
                    owner = d.owner_user.user_name if d.owner_user else (d.owner_organization.slug if d.owner_organization else "-")
                    kd = d.kernel_document
                    out[f"{owner}/{d.slug}"] = dict(title=d.title, best_public_score=kd.best_public_score if kd else None,
                                                    update_time=str(d.update_time), create_time=str(d.create_time), votes=d.votes)
                tok = resp.next_page_token
                if not tok or not resp.documents:
                    break
                time.sleep(0.5)
            print(f"[score] {q}: 累計 {len(out)}", flush=True)
    out = {k: v for k, v in out.items() if "casmi" in (k + v["title"]).lower() or "enveda" in (k + v["title"]).lower()}
    assert len(out) > 100, f"CASMI の kernel が {len(out)} 件しか取れない (検索 API の不調か認証切れ)"
    for k in out:
        out[k]["src"] = "search"
    # 検索の索引は新しい kernel を取りこぼす (10-13: lszlst b432 以降が無い) → コンペの実行日順の一覧と作者の一覧で補う (score は不明)
    # 10-27 追加: LB の順 (scoreDescending、score の値は出ない) の 1 頁 = 公開の上位 100。索引に無いものは、順で後ろにいる
    # 索引の kernel の score の最大を下限 (score_lb) とする (+1 呼び出し)
    by_score = kg_list("--competition", COMP, "--sort-by", "scoreDescending", pages=1)
    for i, r in enumerate(by_score):
        if r["ref"] not in out:
            later = [sc(out[x["ref"]]["best_public_score"]) for x in by_score[i + 1:] if x["ref"] in out and out[x["ref"]]["src"] == "search"]
            out[r["ref"]] = dict(title=r["title"], best_public_score=None, score_lb=max(later) if later else None, score_rank=i + 1,
                                 update_time=r["lastRunTime"], create_time="", votes=int(r.get("totalVotes") or 0), src="list")
    listed = kg_list("--competition", COMP, "--sort-by", "dateRun", pages=3)
    owners = sorted(WATCH | {w.split("/")[0] for w in WATCH_REFS})
    for o in owners:
        listed += kg_list("--user", o, "--competition", COMP, "--sort-by", "dateRun", pages=1)
    for r in listed:
        if r["ref"] not in out:
            out[r["ref"]] = dict(title=r["title"], best_public_score=None, update_time=r["lastRunTime"],
                                 create_time="", votes=int(r.get("totalVotes") or 0), src="list")
    LIST_STATS["watch_missing"] = sorted(w for w in WATCH_REFS if w not in out)
    print(f"[score] 一覧で補った kernel {sum(1 for v in out.values() if v['src'] == 'list')} (うち LB 上位 100 の中 "
          f"{sum(1 for v in out.values() if v.get('score_rank'))}) / 一覧 API {LIST_STATS['calls']} 回中 失敗 {LIST_STATS['failed']}"
          f" / watch の ref で一覧に無い {len(LIST_STATS['watch_missing'])}", flush=True)
    return out


LIST_STATS = dict(calls=0, failed=0, errors=[])   # 一覧 API の呼び出しと失敗 (facts に出す。黙って 0 件で続けない)


def kg_list(*args: str, pages: int) -> list[dict]:
    """kernels list の CSV。stdout の先頭に kaggle の版の警告 (10-24〜 2.2.5) が混じるので、見出し行 (ref,…) から読む。
    見出しが無い (= 解析できない) 頁は失敗として LIST_STATS に数える。"""
    import csv, io
    rows = []
    for page in range(1, pages + 1):
        LIST_STATS["calls"] += 1
        try:
            r = subprocess.run([KG, "kernels", "list", *args, "--page-size", "100", "--page", str(page), "-v"],
                               capture_output=True, text=True, timeout=300)
            out = r.stdout.splitlines()
        except subprocess.TimeoutExpired:
            r, out = None, []
        hi = next((i for i, l in enumerate(out) if l.startswith("ref,")), None)
        if hi is None:
            # 該当 0 件 (作者の kernel が無い等) は rc=0 で「Not found」/「No kernels found」の 1 行 (警告の行を除く)
            body = [l.strip() for l in (r.stdout + r.stderr).splitlines() if l.strip() and not l.startswith("Warning:")] if r is not None else []
            empty = r is not None and r.returncode == 0 and body in (["Not found"], ["No kernels found"])
            if not empty:   # 該当 0 件は失敗に数えない
                LIST_STATS["failed"] += 1
                msg = " ".join(body) if r is not None else "timeout"
                LIST_STATS["errors"].append(f"{' '.join(args)} p{page}: rc={r.returncode if r else '-'} {msg[:80]}")
            break
        lines = [l for l in out[hi:] if l.strip() and not l.startswith("Next Page")]
        got = list(csv.DictReader(io.StringIO("\n".join(lines))))
        rows += [g for g in got if g.get("ref")]
        time.sleep(1.0)
        if len(got) < 100:
            break
    return rows


def prev_snapshot(today: str) -> tuple[str, dict]:
    """前回の表 (<date>.md) がある日の snapshot と比べる (cron が落ちた日があっても、その間の差分を取りこぼさない)。"""
    days = sorted(p.name for p in OUT.glob("20??-??-??") if p.is_dir() and p.name < today and (p / "scores.json").exists()
                  and (OUT / f"{p.name}.md").exists())
    if days:
        return days[-1], json.loads((OUT / days[-1] / "scores.json").read_text())
    return "2026-10-10 (PROP-041)", json.loads(P041_SCORES.read_text())


def sc(v) -> float:
    return float(v) if v not in (None, "") else 0.0


# ---------- 2. 対象 ----------
def select(cur: dict, prev: dict, max_fetch: int) -> list[dict]:
    rows = []
    for ref, v in cur.items():
        owner = ref.split("/")[0]
        if owner == MY:
            continue
        p = prev.get(ref)
        s, ps = sc(v["best_public_score"]), sc(p["best_public_score"]) if p else None
        new, up = p is None, (p is not None and s > ps + 1e-9)
        upd = p is not None and v["update_time"] > p["update_time"]
        near = s >= LB_REF - BAND
        score_src = "search"
        if v["best_public_score"] is None:   # 索引に無い kernel: LB 順の下限か題名・slug の「LB 0.44x」を手がかりに (題名の LB は別の版のことがある)
            m = RE_TITLE_LB.search(ref + " " + v["title"])
            est = [(float(v["score_lb"]), "LB 順の下限")] if v.get("score_lb") is not None else []
            est += [(float("0." + m.group(1)), "題名")] if m else []
            s, score_src = max(est) if est else (0.0, "不明")
            near = s >= LB_REF - BAND
        why = []
        if near and (new or up or upd):
            why.append("near")
        if (owner in WATCH or ref in WATCH_REFS) and (new or up or upd):
            why.append("watch")
        if why:
            rows.append(dict(ref=ref, owner=owner, title=v["title"], score=s, score_src=score_src, prev_score=ps, new=new, up=up, updated=upd,
                             update_time=v["update_time"], create_time=v.get("create_time", ""), votes=v["votes"], why="+".join(why)))
    rows.sort(key=lambda r: (-("near" in r["why"]), -r["score"], r["ref"]))
    return rows[:max_fetch]


# ---------- 3. 取得 ----------
def fetch_latest(rows: list[dict]) -> None:
    from kaggle.api.kaggle_api_extended import KaggleApi
    from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest
    api = KaggleApi(); api.authenticate()
    with api.build_kaggle_client() as k:
        for r in rows:
            owner, slug = r["ref"].split("/", 1)
            time.sleep(2.0)
            q = ApiGetKernelRequest(); q.user_name = owner; q.kernel_slug = slug
            try:
                resp = k.kernels.kernels_api_client.get_kernel(q)
            except Exception as e:
                r["fetch_error"] = repr(e)[:160]
                if "429" in repr(e):
                    print("[fetch] 429: 残りは取らずに続ける", flush=True)
                    for rr in rows[rows.index(r):]:
                        rr.setdefault("fetch_error", "429 (skipped)")
                        use_saved(rr)
                    return
                use_saved(r)   # 403/404 = 非公開化・削除。日次で保存した版があればそれで解析する
                continue
            md, src = resp.metadata, resp.blob.source
            v = md.current_version_number
            d = NB_DIR / f"{owner}__{slug}"; d.mkdir(parents=True, exist_ok=True)
            (d / f"v{v}.ipynb").write_text(src)
            meta = dict(dataset_sources=list(md.dataset_data_sources), kernel_sources=list(md.kernel_data_sources),
                        model_sources=list(md.model_data_sources), docker_image=md.docker_image, machine_shape=md.machine_shape,
                        enable_gpu=md.enable_gpu, enable_internet=md.enable_internet, last_run_time=str(md.last_run_time))
            (d / f"v{v}.meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
            r.update(version=v, nb=str((d / f"v{v}.ipynb").relative_to(ROOT)), nb_sha256=hashlib.sha256(src.encode()).hexdigest(), **meta)
            print(f"[fetch] {r['ref']} v{v}", flush=True)


def use_saved(r: dict) -> None:
    """取得できなかった kernel (非公開化・削除・429) を、前の日までに保存した最新版 (pub_weekly) で解析に回す。無ければ何もしない。"""
    d = NB_DIR / r["ref"].replace("/", "__", 1)
    vs = sorted((int(m.group(1)), q) for q in d.glob("v*.ipynb") if (m := re.match(r"v(\d+)\.ipynb$", q.name))) if d.exists() else []
    if not vs:
        return
    v, q = vs[-1]
    mp = q.with_name(f"v{v}.meta.json")
    meta = json.loads(mp.read_text()) if mp.exists() else {}
    r.update(version=v, nb=str(q.relative_to(ROOT)), saved_copy=True, **meta)
    r["fetch_error"] = r.get("fetch_error", "") + " → 保存版で解析"


def previous_version(owner: str, slug: str, v: int) -> Path | None:
    best = None
    for base in PREV_NB_DIRS:
        d = base / f"{owner}__{slug}"
        for p in d.glob("v*.ipynb") if d.exists() else []:
            m = re.match(r"v(\d+)\.ipynb$", p.name)
            if m and int(m.group(1)) < v and (best is None or int(m.group(1)) > best[0]):
                best = (int(m.group(1)), p)
    return best[1] if best else None


# ---------- 4. 解析 ----------
def code_sha(cl: list[str]) -> str:
    """コードセルだけの hash (markdown・出力の違いは無視)。ipynb のバイト一致はこれの特別な場合"""
    return hashlib.sha256("\n".join(cl).encode()).hexdigest()


def mark_copies(rows: list[dict], refs: dict[str, list[str]]) -> None:
    """同一コードの写しに印 (copy_of) を付ける。引き金 (ii)「新しい系統?」は写しでは発火させず、facts では 1 行に畳む。
    - 系譜の参照・前の日までに保存した別の kernel (今日の対象に無いもの) と同一 → copy_of = その名 (束ごと既知)
    - 今日の対象どうしで同一 → 作成の早いもの (create_time、無ければ ref の順) を原典、残りを copy_of = 原典"""
    known = {code_sha(cl): f"系譜の参照 {name}" for name, cl in refs.items()}
    today = {r["ref"] for r in rows}
    for base in PREV_NB_DIRS:
        for d in sorted(base.iterdir()) if base.exists() else []:
            kref = d.name.replace("__", "/", 1)
            if kref in today or not d.is_dir():
                continue
            for q in sorted(d.glob("v*.ipynb")):
                try:
                    known.setdefault(code_sha(code_lines(load_nb(q))), f"保存済みの {kref} {q.stem}")
                except (KeyError, TypeError, ValueError):   # 壊れた保存版は既知の束に入れない (数えて出すほどでない)
                    continue
    groups: dict[str, list[dict]] = {}
    for r in rows:
        if "code_sha256" in r:
            groups.setdefault(r["code_sha256"], []).append(r)
    for h, g in groups.items():
        g.sort(key=lambda r: (r.get("create_time") or "9999", r["ref"]))
        src = known.get(h)
        for i, r in enumerate(g):
            r["copy_of"] = src if src else (g[0]["ref"] if i > 0 else None)
            r["copies"] = [x["ref"] for x in g if x is not r] if i == 0 else []
            r["byte_identical_to"] = [x["ref"] for x in g if x is not r and x["nb_sha256"] == r["nb_sha256"]]


def license_registry() -> str:
    return LICENSES.read_text()


def registry_status(reg: str, ref: str) -> str:
    """台帳の表で ref (または slug) を含む行の status 列 (4 列目)。無ければ「未登録」。"""
    slug_ = ref.split("/")[-1]
    for line in reg.splitlines():
        if line.startswith("|") and (ref in line or slug_ in line):
            cols = [c.strip() for c in line.strip().strip("|").split("|")]
            return re.sub(r"\*\*", "", cols[3])[:40] if len(cols) >= 4 else "?"
    return "未登録"


def ds_license(ref: str, cache: Path) -> str:
    cache.mkdir(parents=True, exist_ok=True)
    f = cache / (ref.replace("/", "__") + ".json")
    if not f.exists():
        tmp = cache / "_tmp"; shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir()
        r = subprocess.run([KG, "datasets", "metadata", "-p", str(tmp), ref], capture_output=True, text=True, timeout=120)
        got = list(tmp.glob("*.json"))
        if not got:
            return f"取得失敗 ({(r.stdout + r.stderr).strip()[:60]})"
        shutil.move(str(got[0]), f); shutil.rmtree(tmp, ignore_errors=True)
        time.sleep(1.0)
    m = json.loads(f.read_text())
    info = m.get("info", m)
    return ",".join(x.get("name", "?") for x in info.get("licenses", [])) or "?"


def analyze(rows: list[dict], day_dir: Path) -> None:
    missing = [f"{n}: {p}" for n, p in REFS.items() if not p.exists()]
    assert not missing, f"系譜の参照の NB が無い (黙って外すと系譜と引き金 (ii) がずれる): {missing}"
    refs = {name: code_lines(load_nb(p)) for name, p in REFS.items()}
    reg = license_registry()
    ddir = day_dir / "diff"; ddir.mkdir(parents=True, exist_ok=True)
    for r in rows:
        if "nb" not in r:
            continue
        nb = load_nb(ROOT / r["nb"])
        cl, txt = code_lines(nb), all_text(nb)
        tag = r["ref"].replace("/", "__")
        # 系譜: 参照ごとの +/- 行数、最小を土台とみなす。包みの参照は既知の土台の sha を含む NB だけと比べる
        r["embeds_base"] = sorted({KNOWN_BASE_SHA[h] for h in RE_SHA256.findall(txt) if h in KNOWN_BASE_SHA})
        dist = {}
        for name, rl in refs.items():
            if name in WRAPPER_REFS and not r["embeds_base"]:
                continue
            a, b, d = diff(rl, cl, name, r["ref"])
            dist[name] = (a, b)
            if name == OWN:
                (ddir / f"{tag}__vs_own.diff").write_text("\n".join(d) + "\n")
        base = min(dist, key=lambda n: sum(dist[n]))
        r["lineage"] = base
        r["vs_lineage"] = dist[base]
        r["vs_own"] = dist[OWN]
        if base != OWN:
            a, b, d = diff(refs[base], cl, base, r["ref"])
            (ddir / f"{tag}__vs_lineage.diff").write_text("\n".join(d) + "\n")
        # 同じ kernel の前の版
        owner, slug = r["ref"].split("/", 1)
        pv = previous_version(owner, slug, r["version"])
        if pv is not None:
            a, b, d = diff(code_lines(load_nb(pv)), cl, str(pv.relative_to(ROOT)), r["nb"])
            r["vs_prev_version"] = dict(path=str(pv.relative_to(ROOT)), add=a, rem=b)
            (ddir / f"{tag}__vs_prev.diff").write_text("\n".join(d) + "\n")
        # 印
        r["n_mid_literals"] = len(set(RE_MID.findall(txt)))
        r["leak_flag"] = r["n_mid_literals"] >= 20
        r["nist_hits"], r["nist_ref_urls"] = nist_hits(txt)
        r["lb_claims"] = sorted(set(RE_LB.findall(txt)), reverse=True)[:6]
        r["n_code_lines"] = len(cl)
        r["code_sha256"] = code_sha(cl)
        r["nb_sha256"] = hashlib.sha256((ROOT / r["nb"]).read_bytes()).hexdigest()
        dsl = []
        for ds in r.get("dataset_sources", []):
            if ds in BASE_DS:
                continue
            if not ds:
                dsl.append(dict(ref="(名前なし)", registered=False, status="未登録", license="不明 (名前なしの source)"))
                continue
            st = registry_status(reg, ds)
            dsl.append(dict(ref=ds, registered=st != "未登録", status=st,
                            license=None if st != "未登録" else ds_license(ds, OUT / "ds_meta")))
        r["datasets"] = dsl
    mark_copies(rows, refs)
    # 同じ週の NB どうしの最近傍 (写し・派生の束を見つける。+/- は相手 → 自分)
    got = [r for r in rows if "nb" in r]
    lines = {r["ref"]: code_lines(load_nb(ROOT / r["nb"])) for r in got}
    for r in got:
        best = None
        for o in got:
            if o is r:
                continue
            a, b, _ = diff(lines[o["ref"]], lines[r["ref"]], o["ref"], r["ref"])
            if best is None or a + b < best[1] + best[2]:
                best = (o["ref"], a, b)
        r["nearest_peer"] = best
        if best and best[1] + best[2] <= 400:
            _, _, d = diff(lines[best[0]], lines[r["ref"]], best[0], r["ref"])
            (ddir / f"{r['ref'].replace('/', '__')}__vs_peer.diff").write_text("\n".join(d) + "\n")


# ---------- 5. 出力 ----------
def fmt_score(r: dict) -> str:
    s = f"{r['score']:.3f}" if r["score"] else "-"
    if r["score"] and r.get("score_src", "search") != "search":
        s = f"{s}? (索引外、{r['score_src']})"
    if r["new"]:
        return s + " (新)"
    if r["up"]:
        return f"{s} (↑{r['prev_score']:.3f})"
    return s


def write_md(today: str, prev_day: str, cur: dict, prev: dict, rows: list[dict], day_dir: Path, stats: dict) -> tuple[Path, Path]:
    top = sorted(((sc(v["best_public_score"]), k) for k, v in cur.items() if not k.startswith(MY + "/")), reverse=True)[:15]
    n_new = sum(1 for k in cur if k not in prev)
    n_up = sum(1 for k, v in cur.items() if k in prev and sc(v["best_public_score"]) > sc(prev[k]["best_public_score"]) + 1e-9)
    md = [f"# 公開 NB 日次追跡 {today} (PROP-058)", "",
          f"取得 {datetime.now():%H:%M} / 前回 {prev_day} / CASMI kernel {len(cur)} (新規 {n_new}・score 上昇 {n_up}) / 基準 = 攻め {OWN_TAG} {LB_REF:.3f}", "",
          "score は検索 API の best_public_score (kernel 単位 = 全版の最良。**版ごとではない**)。版への割り付けは「版が 1 つ」か作者の本文で。", "",
          "## 公開の上位 15 (best_public_score)", "", "| score | kernel | 前回 |", "|---|---|---|"]
    for s, k in top:
        p = prev.get(k)
        md.append(f"| {s:.3f} | {k} | {'新' if p is None else f'{sc(p['best_public_score']):.3f}'} |")
    md += ["", f"## 対象 ({len(rows)} 件: near = score ≥ {LB_REF - BAND:.3f} で新規・上昇・更新 / watch = 土台の作者の新規・更新)", "",
           f"| kernel | 版 | score | 理由 | 系譜 (+/- 行) | 自前 {OWN_TAG} との +/- | 前の版との +/- | 同週の最近傍 (+/-) | 本文の LB 記載 (≥0.430) | 印 | 土台の 16 個以外の Dataset ([ライセンス] / [台帳の status]) |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if "nb" not in r:
            md.append(f"| {r['ref']} | - | {fmt_score(r)} | {r['why']} | 取得失敗: {r.get('fetch_error', '?')[:40]} | | | | | | |")
            continue
        flags = []
        if r["leak_flag"]:
            flags.append(f"**leak (id {r['n_mid_literals']})**")
        if r["nist_hits"]:
            flags.append("NIST? " + "/".join(r["nist_hits"]))
        if r.get("nist_ref_urls"):
            flags.append(f"(NIST の参照 URL {r['nist_ref_urls']} は除外)")
        if r.get("copy_of"):
            flags.append(f"写し ← {r['copy_of']}" + (" (バイト一致)" if r.get("byte_identical_to") else ""))
        if r.get("embeds_base"):
            flags.append("土台の包み: " + " / ".join(b.split(" (")[0] for b in r["embeds_base"]))
        if r.get("enable_internet"):
            flags.append("internet on")
        pvv = r.get("vs_prev_version")
        unreg = [f"{d['ref']} [{d['license']}]" for d in r["datasets"] if not d["registered"]]
        unreg += [f"{d['ref']} [台帳: {d['status']}]" for d in r["datasets"] if d["registered"]]
        peer = r.get("nearest_peer")
        claims = [c for c in r["lb_claims"] if float(c) >= 0.430][:3]
        md.append(f"| {r['ref']} | v{r['version']} | {fmt_score(r)} | {r['why']} | {r['lineage']} (+{r['vs_lineage'][0]}/-{r['vs_lineage'][1]}) | "
                  f"+{r['vs_own'][0]}/-{r['vs_own'][1]} | {f'+{pvv['add']}/-{pvv['rem']} ({Path(pvv['path']).name})' if pvv else '-'} | "
                  f"{f'{peer[0]} (+{peer[1]}/-{peer[2]})' if peer else '-'} | {', '.join(claims) or '-'} | {' '.join(flags) or '-'} | {'; '.join(unreg) or '-'} |")
    md += ["", "## 移す候補 (期待 Δ と根拠) — 読み手 (runner / 司令) が diff を読んで書く", "", "_(自動では書かない)_", ""]
    p = OUT / f"{today}.md"
    p.write_text("\n".join(md) + "\n")
    # 司令向けの事実の要約の素 (≤15 行)
    near = [r for r in rows if "near" in r["why"]]
    above = [r for r in rows if r["score"] > LB_REF + 1e-9]
    facts = [f"# 公開 NB 追跡 {today} の事実 (前回 {prev_day}、PROP-058)",
             f"- 公開の最高 {top[0][0]:.3f} ({top[0][1]}) / 攻め {LB_REF:.3f} を超える公開 kernel {sum(1 for s, _ in top if s > LB_REF + 1e-9)} 本 (上位 15 内)",
             f"- 対象 {len(rows)} 件 (near {len(near)}・watch {len(rows) - len(near)})、取得失敗 {sum(1 for r in rows if 'nb' not in r)}",
             f"- leak の印 {sum(1 for r in rows if r.get('leak_flag'))} 件 / NIST の語 {sum(1 for r in rows if r.get('nist_hits'))} 件"
             f" (参照 URL の除外 {sum(1 for r in rows if r.get('nist_ref_urls'))} 件) / 未登録 Dataset を使う NB {sum(1 for r in rows if any(not d['registered'] for d in r.get('datasets', [])))} 件",
             f"- 取得: 一覧 API {stats.get('calls', '?')} 回中 失敗 {stats.get('failed', '?')}・索引外で補った {sum(1 for v in cur.values() if v.get('src') == 'list')} 本"
             f" (LB 上位 100 の中 {sum(1 for v in cur.values() if v.get('score_rank'))})"
             + (f"・watch の ref で一覧に無い {', '.join(stats['watch_missing'])}" if stats.get("watch_missing") else "")]
    # 同一コードの写し (mark_copies) は原典の行に畳む。原典が対象に無い (既知の参照・保存版の写し) ものは束で 1 行
    shown, folded = [], {}
    above_refs = {x["ref"] for x in above if "nb" in x}
    for r in above:
        if "nb" not in r:
            continue
        c = r.get("copy_of")
        if c and c in above_refs:   # 原典の行に「写し n 本」として出る
            continue
        if c and c not in {x["ref"] for x in rows}:
            if c in folded:
                folded[c].append(r["ref"]); continue
            folded[c] = []
        shown.append(r)
    for r in shown[:8]:
        cp = r.get("copies") or folded.get(r.get("copy_of"), [])
        head = f"- {r['ref']} v{r['version']} {fmt_score(r)}: "
        if r.get("copy_of") and r["copy_of"] not in {x["ref"] for x in rows}:
            facts.append(head + f"{r['copy_of']} と同一コードの写し{f' (ほか {len(cp)} 本)' if cp else ''}")
            continue
        facts.append(head + f"系譜 {r['lineage']} +{r['vs_lineage'][0]}/-{r['vs_lineage'][1]}"
                     f"{f'、同一コードの写し {len(cp)} 本' if cp else ''}")
    f = OUT / f"{today}.facts.md"
    # 引き金 (PROP-058 §2.4): 満たした週だけ司令が runner を立てる。cron は空でなければ attention に ALERT を書く
    prev_top = max((sc(v["best_public_score"]) for k, v in prev.items() if not k.startswith(MY + "/")), default=0.0)
    trig = []
    if top and top[0][0] > prev_top + 1e-9 and top[0][0] >= LB_REF + 0.001:
        trig.append(f"(i) 公開の最高が上がった {prev_top:.3f} → {top[0][0]:.3f} ({top[0][1]})")
    if isinstance(stats.get("calls"), int) and stats["calls"] > 0 and stats.get("failed") == stats["calls"]:
        trig.append(f"(取得) 一覧 API が {stats['calls']} 回とも失敗 (索引外の kernel を取り逃す): {stats['errors'][0][:80]}")
    for r in rows:
        if "nb" in r and r["score"] >= LB_REF - BAND and sum(r["vs_lineage"]) > 1000 and r["vs_lineage"][1] >= 200 and not r.get("leak_flag") \
                and not r.get("copy_of") and not r.get("embeds_base"):   # 同一コードの写しは原典の 1 件に、既知の土台の包みは対象外
            cp = r.get("copies") or []
            trig.append(f"(ii) 新しい系統? {r['ref']} {r['score']:.3f} (系譜 {r['lineage']} から +{r['vs_lineage'][0]}/-{r['vs_lineage'][1]}"
                        f"{f'、同一コードの写し {len(cp)} 本' if cp else ''})")
        if r["owner"] in B421_AUTHORS and r["new"]:
            trig.append(f"(iii) b421 系の作者の新版 {r['ref']}")
    facts = facts[:15 - min(len(trig), 3) - 1] + [f"- 引き金 {len(trig)} 件" + ("" if trig else " (runner 不要)")] + [f"  - {t}" for t in trig[:3]]
    (OUT / f"{today}.trigger.json").write_text(json.dumps(trig, ensure_ascii=False, indent=1))
    f.write_text("\n".join(facts[:15]) + "\n")
    return p, f


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default=date.today().isoformat())
    ap.add_argument("--max-fetch", type=int, default=40)
    ap.add_argument("--no-fetch", action="store_true", help="NB を取らず score の差分だけ")
    ap.add_argument("--refresh", action="store_true", help="同じ日の scores.json があっても取り直す")
    ap.add_argument("--evidence", help="表と diff を写す先 (git 管理の evidence)")
    x = ap.parse_args()
    if x.date > "2026-12-14":
        return 0
    day_dir = OUT / x.date; day_dir.mkdir(parents=True, exist_ok=True)
    sp = day_dir / "scores.json"
    stp = day_dir / "list_stats.json"   # 一覧 API の取得の成否 (同じ日の再解析では取得した時のものを読む)
    if sp.exists() and not x.refresh:
        cur = json.loads(sp.read_text())
        stats = json.loads(stp.read_text()) if stp.exists() else dict(calls="?", failed="?", note="取得時の記録なし (10-27 以前)")
    else:
        cur = fetch_scores()
        stats = dict(LIST_STATS)
        stp.write_text(json.dumps(stats, ensure_ascii=False, indent=1))
    sp.write_text(json.dumps(cur, ensure_ascii=False, indent=1))
    prev_day, prev = prev_snapshot(x.date)
    rows = select(cur, prev, x.max_fetch)
    print(f"[select] 対象 {len(rows)} 件 (前回 {prev_day})", flush=True)
    if not x.no_fetch:
        fp = day_dir / "fetched.json"   # 取り直しで API を叩かない (同じ日の再解析)
        if fp.exists() and not x.refresh:
            rows = json.loads(fp.read_text())
            for r in rows:   # 10-27 以前の fetched.json には無い (写しの原典を作成の早さで決める)
                r.setdefault("create_time", cur.get(r["ref"], {}).get("create_time", ""))
        else:
            fetch_latest(rows)
            fp.write_text(json.dumps(rows, ensure_ascii=False, indent=1))
        analyze(rows, day_dir)
    (day_dir / "targets.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))
    p, f = write_md(x.date, prev_day, cur, prev, rows, day_dir, stats)
    print(f"wrote {p}\nwrote {f}")
    if x.evidence:
        ev = ROOT / x.evidence; ev.mkdir(parents=True, exist_ok=True)
        for src in (p, f, day_dir / "targets.json", day_dir / "scores.json"):
            shutil.copy(src, ev / src.name)
        # diff は小さいもの (系譜・前の版・同週の最近傍で +/- ≤ 600 行) だけ。自前比は data/ 側から作り直せる
        (ev / "diff").mkdir(exist_ok=True)
        for d in sorted((day_dir / "diff").glob("*.diff")):
            if "__vs_own" in d.name:
                continue
            n = sum(1 for l in d.read_text().splitlines() if l[:1] in "+-" and l[:3] not in ("+++", "---"))
            if n <= 600:
                shutil.copy(d, ev / "diff" / d.name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
