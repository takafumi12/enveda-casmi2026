"""PROP-096 段 2 (c): class 1 の模擬 (jnp_c1) を最終の水準で採点する (.venv、公式 rdkit 2026.3.3、casmi.metric の key)。

入力: scripts/p096_nbrun.py の出力 data/processed/p096/c1/<arm>/kroot/kaggle/working/ (submission.csv・pc_lists.json・p086_agree.json・
run_manifest.json) と arm none の cell 17 の capture (BASE の lib_max)、comp の truth.parquet (key = metric key)。
腕 = none (本線 p097) / Q (p096 = AB + Q・τ′)。他の部品の腕も同じ dir の形なら --arms で足せる (基盤、12 月の最終選定で使う)。
  - 最終の 25 本の MRR@25・recall@25・mrr_given_c (腕ごと)、Q − none の分子ごとの差の paired bootstrap 95% CI (20,000 回、seed 96)
  - 止める条件 (c) (`submission-p096-rule`): Q − none の MRR の 95% CI 上端 < 0 → 発火
  - 昇格の旗: cell 23 の規則 (S・pop・rel > 閾値・合意) を保存物から分子ごとに再現し、run_manifest の promoted と数が一致することを assert。
    jnp_c1 の正解は全部 pool の中 (class 1) → 新たな旗は全部誤り。Q 対 none の 新たに / 外れる / 正味 を数える ((b) の参考)
出力: experiments/evidence/p096-c1/score.json、分子ごとの表は data/processed/p096/c1/per_molecule.parquet (git 外)
usage: scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p096_c1_score.py [--arms none,Q]
"""
import argparse, json, os, pickle, sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
sys.path.insert(0, os.path.join(ROOT, 'src'))
W = os.path.join(MAIN, 'processed/p096/c1')
COMP = os.path.join(MAIN, 'processed/p093/diag/jnp_c1/comp')
EV = os.path.join(ROOT, 'experiments/evidence/p096-c1')
REL = {'none': 150.0, 'Q': 146.4936}       # cell 23 の昇格の閾値 (腕ごと、NB の文字列と一致を assert)
S_TAU, POP_TAU, LIB_TAU, AGREE_TH = 6.0, 5.0, 0.9, 2


def wk(arm):
    return os.path.join(W, arm, 'kroot/kaggle/working')


def flags(arm, base_lib):
    """cell 23 の昇格の規則を分子ごとに再現 (BASE の lib_max・PC・合意)。返り値 {mid: bool} (gate に入った分子だけ)"""
    PC = json.load(open(os.path.join(wk(arm), 'pc_lists.json')))
    AG = json.load(open(os.path.join(wk(arm), 'p086_agree.json')))
    out = {}
    for mid, p in PC.items():
        if not p.get('pc') or base_lib.get(mid, 0.0) >= LIB_TAU:
            continue
        rel = (p['fz_top'] if p.get('fz_top') is not None else p['pc_fz'][0]) - p['best_pool_fz'] if np.isfinite(p['best_pool_fz']) else 1e9
        S, pt = p.get('S'), float(p.get('top_pop') or 0.0)
        d = AG.get(str(mid))
        # 合意の引き金は cell 19 の c15 が並べ替えた後の枠の 1 位で引く (pc_lists.json は並べ替え前) → 分子ごとには再現できないので
        # ここは S・pop・rel の規則の部分だけ (合意で新たに昇格した数は p086_health の stats.agree で数える)
        out[mid] = bool((S is not None and float(S) > S_TAU and pt >= POP_TAU) or rel > REL[arm])
    return out


def main():
    from casmi.metric import metric_key, rdkit_version_ok
    assert rdkit_version_ok()
    ap = argparse.ArgumentParser()
    ap.add_argument('--arms', default='none,Q')
    a = ap.parse_args()
    arms = a.arms.split(',')
    assert arms[0] == 'none'
    tr = pd.read_parquet(os.path.join(COMP, 'truth.parquet'))
    truth = dict(zip(tr.molecule_id.astype(str), tr.key))
    cap = [f for f in os.listdir(os.path.join(W, 'none', 'capture')) if f.endswith('.pkl')]
    assert len(cap) == 1, cap
    class _U(pickle.Unpickler):
        """capture には engine 1 の object (V4CODE の casmi・torch) も入る。BASE だけ要るので、.venv に無いと分かっている module
        (casmi.* = V4CODE の別の casmi、torch*) の class だけを空の型にする。他の import の失敗は落とす"""
        STUB = ('casmi.', 'torch', 'fe_v4', 'lightgbm', 'numba')

        def find_class(self, mod, name):
            try:
                return super().find_class(mod, name)
            except (ModuleNotFoundError, AttributeError):
                if not mod.startswith(self.STUB):
                    raise
                return type(name, (), {'__init__': lambda self, *a, **k: None, '__setstate__': lambda self, st: None})
    BASE = _U(open(os.path.join(W, 'none', 'capture', cap[0]), 'rb')).load()['names']['BASE']
    assert len(BASE) == len(truth) == 250, (len(BASE), len(truth))
    assert all(isinstance(v, tuple) and len(v) == 5 for v in BASE.values())
    base_lib = {str(m): float(v[2]) for m, v in BASE.items()}
    kc = {}

    def keys(L):
        out = []
        for s in L:
            if s not in kc:
                kc[s] = metric_key(s)
            k = kc[s]
            if k and k not in out:
                out.append(k)
        return out[:25]
    rr, top, F, res = {}, {}, {}, dict(n_mol=len(truth), arms={})
    for arm in arms:
        sub = pd.read_csv(os.path.join(wk(arm), 'submission.csv'))
        L = dict(zip(sub.molecule_id.astype(str), sub.smiles.fillna('').astype(str)))
        assert set(L) == set(truth), (arm, len(set(L) ^ set(truth)))
        rr[arm] = np.array([(1.0 / (keys(L[m].split(';')).index(truth[m]) + 1)) if truth[m] in keys(L[m].split(';')) else 0.0 for m in sorted(truth)])
        top[arm] = {m: L[m].split(';')[0] for m in truth}
        F[arm] = flags(arm, base_lib)
        man = json.load(open(os.path.join(wk(arm), 'run_manifest.json')))
        h70 = json.load(open(os.path.join(wk(arm), 'p070_health.json')))
        h86 = json.load(open(os.path.join(wk(arm), 'p086_health.json')))
        n_rule = sum(F[arm].values())
        assert n_rule + h86['stats']['agree'] == man['merge']['promoted'], (arm, n_rule, h86['stats'], man['merge'])
        r = rr[arm]
        hit = r > 0
        res['arms'][arm] = dict(mrr25=round(float(r.mean()), 4), recall_c=round(float(hit.mean()), 4),
                                mrr_given_c=round(float(r[hit].mean()), 4) if hit.any() else None, top1=int((r == 1).sum()),
                                gate=len(F[arm]), promoted=man['merge']['promoted'], promoted_rule=n_rule, promoted_agree=h86['stats']['agree'],
                                merge=man['merge'], soft_fail=json.load(open(os.path.join(W, arm, 'run.json'))).get('soft_fail'))
    mids = sorted(truth)
    rng = np.random.default_rng(96)
    per = pd.DataFrame({'molecule_id': mids, **{f'rr_{a_}': rr[a_] for a_ in arms}, 'lib_max': [base_lib.get(m, np.nan) for m in mids]})
    for arm in arms[1:]:
        d = rr[arm] - rr['none']
        idx = rng.integers(0, len(d), (20000, len(d)))
        b = d[idx].mean(1)
        lo, hi = float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))
        fn, fq = F['none'], F[arm]
        gate = set(fn) | set(fq)
        new = sorted(m for m in gate if fq.get(m) and not fn.get(m))
        lost = sorted(m for m in gate if fn.get(m) and not fq.get(m))
        moved = [m for i, m in enumerate(mids) if rr[arm][i] != rr['none'][i]]
        res['arms'][arm].update(
            delta=dict(mrr25=round(float(d.mean()), 4), ci95=[round(lo, 4), round(hi, 4)], up=int((d > 0).sum()), down=int((d < 0).sum()),
                       rr_moved=len(moved), top1_changed=sum(top[arm][m] != top['none'][m] for m in mids),
                       lost_from_25=int(((rr['none'] > 0) & (rr[arm] == 0)).sum()), gained_25=int(((rr['none'] == 0) & (rr[arm] > 0)).sum())),
            flags_vs_none=dict(rule_new=len(new), rule_lost=len(lost), rule_net=len(new) - len(lost),
                               agree_net=res['arms'][arm]['promoted_agree'] - res['arms']['none']['promoted_agree'],
                               promoted_net=res['arms'][arm]['promoted'] - res['arms']['none']['promoted'],
                               note='jnp_c1 の正解は全部 pool の中 (class 1) → 新たな昇格は全部誤り。分子 id は per_molecule.parquet (git 外)'),
            stop_c=bool(hi < 0))
        per[f'flag_{arm}'] = [fq.get(m) for m in mids]
    per['flag_none'] = [F['none'].get(m) for m in mids]
    per.to_parquet(os.path.join(W, 'per_molecule.parquet'), index=False)
    os.makedirs(EV, exist_ok=True)
    json.dump(res, open(os.path.join(EV, 'score.json'), 'w'), indent=1, ensure_ascii=False)
    print(json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
