"""PROP-103 段 1 O1O2: engine 2 の合意の表 (p086_agree.json) を、枠の 25 本を替えて作り直す (.venv_fwd、GPU)。

提出 NB の engine 2 (cell 5) は枠の 25 本を自分の pool に注入し (`_p85_pool`)、混ぜた採点の list の中の注入の候補の順位を合意の表にする
(list = eng_lists.json は窓だけの採点なので枠に依らない)。再生 (p097_replay.compose) は合意の表を保存物
data/processed/p086/e2p84/e2k25/<panel>/p086_agree.json (古い枠の 25 本) で固定するので、枠の SMILES が変わると合意を引けない
(O1O2 の枠は SMILES の表記まで替わり、e180_400 で 396/400 分子の 1 位が表に無い)。そこで腕ごとに作り直す:
  --arm q   : 枠 = PROP-102 の r2pc_q の Q 腕 (= 再生の base own3d_fix_q の PCq、data/processed/p102/replay/cands/<panel>/pc_q.json と一致を assert)
  --arm o12 : 枠 = data/processed/p103/r2pc_o12 の Q 腕 (自前の pctier・知名度)
engine のソース・資産・runner は scripts/p086_e2.py --base p084 と同じ (p086_e2.RUNNER86・p084_parts.engine_sources・PCL Dataset)。
変えるのは注入の 25 本の出どころと出力先だけ。identity: eng_lists.json (窓だけの採点) = data/processed/p084/e2/pcl/<panel>/eng_lists.json (全分子)。
出力: data/processed/p103/e2ag/<arm>/e2k25/<panel>/{eng_lists.json, p086_agree.json, p085_inj.pkl, meta.json, p103_check.json}
usage:
  CUDA_VISIBLE_DEVICES=<gpu> CASMI_MEM_GB=0 NUMBA_NUM_THREADS=12 scripts/run_limited.sh --cores 12 .venv_fwd/bin/python \
      scripts/p103_s1_e2ag.py --arm o12 --panel mb116
"""
from __future__ import annotations

import argparse, json, os, re, sys
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
sys.path.insert(0, HERE)
import p086_e2 as P86  # noqa: E402

P5 = P86.P5
OUT = os.path.join(MAIN, 'processed/p103/e2ag')
SRC = {'q': os.path.join(MAIN, 'processed/p102/r2pc_q'), 'o12': os.path.join(MAIN, 'processed/p103/r2pc_o12'),
       'p1': os.path.join(MAIN, 'processed/p103/s2/r2pc_p1')}   # 段 2 P1: 枠の窓の pool を pool_v1 に (pctier・知名度は base)
K = 25
_SRC84 = None   # p084_parts.engine_sources() の結果 (本線 + v14 の 17 行、patch は 1 回だけ)


def frame_lists(arm: str, panel: str) -> dict:
    D = json.load(open(os.path.join(SRC[arm], f'{panel}.json')))['mol']
    out = {m: list(r['arms']['Q'].get('pc', []))[:K] for m, r in D.items()}
    assert sum(map(len, out.values())) > 0, f'{arm} {panel}: 枠の 25 本が全分子で空'
    if arm == 'q':
        PCq = json.load(open(os.path.join(MAIN, 'processed/p102/replay/cands', panel, 'pc_q.json')))
        bad = [m for m in PCq if list(PCq[m]['pc'])[:K] != out.get(m, [])]
        assert not bad, f'q {panel}: r2pc_q の Q 腕が再生の PCq と {len(bad)} 分子で違う {bad[:3]}'
    return out


def setup(arm: str, panel: str):
    """p086_e2.p84_setup と同じ置き方 (出力先だけ p103)"""
    import importlib
    if P86.P84_SCRIPTS not in sys.path:
        sys.path.insert(0, P86.P84_SCRIPTS)
    Q = importlib.import_module('p084_parts')
    import p035_e2 as E2
    import p071_e2 as E71
    # 1 プロセスで panel を 2 つ回すと、2 回目の engine_sources() は 1 回目に差し替えた E2.sources (patch 済み) を
    # もう一度 patch して assert で落ちる (10-24 の e2ag の FAILED)。patch 済みのソースは最初の 1 回だけ作って使い回す
    global _SRC84
    if _SRC84 is None:
        _SRC84 = Q.engine_sources()
    _src84 = _SRC84
    E2.sources = lambda: dict(_src84)
    out = os.path.join(OUT, arm)
    inp = os.path.join(out, 'e2k25', panel, 'kroot', 'input')
    os.makedirs(inp, exist_ok=True)
    dst = os.path.join(inp, Q.PCL_DS_NAME)
    tgt = str(Path(Q.PCL_LOCAL).resolve())
    if os.path.islink(dst) and os.readlink(dst) != tgt:
        os.remove(dst)
    if not os.path.islink(dst):
        os.symlink(tgt, dst)
    P86.links_resolved(inp)
    assert os.path.exists(os.path.join(dst, 'pubchemlite_fp.npy')), dst
    sha = {f: E71._sha_file(os.path.join(Q.PCL_LOCAL, f)) for f in Q.PCL_SHA}
    assert sha == Q.PCL_SHA, sha
    return out, Q


def run(arm: str, panel: str) -> dict:
    out, Q = setup(arm, panel)
    inj = frame_lists(arm, panel)
    P5.RUNNER = P86.RUNNER86
    P5.OUT = out

    def _inj(panel_, arm_, comp):
        import pandas as pd
        mids = sorted(set(pd.read_parquet(os.path.join(comp, 'test.parquet')).molecule_id.astype(str)))
        assert sum(m in inj for m in mids) > 0.9 * len(mids), (panel_, len(inj), len(mids))
        return {m: inj.get(m, []) for m in mids}
    P5.inj_lists = _inj
    meta = P5.run('e2k25', panel)
    work = os.path.join(out, 'e2k25', panel)
    res = json.load(open(os.path.join(work, 'eng_lists.json')))
    ag = json.load(open(os.path.join(work, 'p086_agree.json')))
    lg = open(os.path.join(work, 'eng_runner.log')).read()
    n = re.findall(r"\+ PubChemLite CC0 ([0-9,]+) new structures", lg)
    assert 'PubChemLite CC0 skipped' not in lg and len(n) == 1 and int(n[0].replace(',', '')) == Q.N_PCNEW, ('PCL の読み込み', n)
    ref = json.load(open(os.path.join(MAIN, 'processed/p084/e2/pcl', panel, 'eng_lists.json')))
    bad = [m for m in res if res[m] != ref.get(m)]
    ag0 = json.load(open(os.path.join(MAIN, 'processed/p086/e2p84/e2k25', panel, 'p086_agree.json')))
    chk = dict(arm=arm, panel=panel, secs=meta['secs'], n=len(res), n_agree_mol=len(ag), inj=meta['inj'],
               list_vs_p084=dict(n_ref=len(ref), mismatch=len(bad), ex=bad[:5]),
               agree_mol_changed_vs_saved=sum(ag.get(m) != ag0.get(m) for m in set(ag) | set(ag0)),
               agree_le2=sum(any(v <= 2 for v in a['rank'].values()) for a in ag.values()))
    chk['ok'] = bool(not bad and len(res) == len(ref) and len(ag) > 0 and meta['inj']['added'] > 0)
    json.dump(chk, open(os.path.join(work, 'p103_check.json'), 'w'), indent=1)
    print('[p103 e2ag]', json.dumps(chk, ensure_ascii=False), flush=True)
    assert chk['ok'], f'{arm} {panel}: engine 2 の窓だけの list が p084 の保存物と違う / 合意の表が空'
    return chk


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', choices=list(SRC), required=True)
    ap.add_argument('--panel', choices=['e180_400', 'mb116'], action='append', required=True)
    a = ap.parse_args()
    for p in a.panel:
        if os.path.exists(os.path.join(OUT, a.arm, 'e2k25', p, 'p103_check.json')):
            print(f'[p103 e2ag] {a.arm} {p}: 済み → 飛ばす', flush=True)
            continue
        run(a.arm, p)
