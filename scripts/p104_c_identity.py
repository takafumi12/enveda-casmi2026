"""PROP-104 段 2 (c1027-C) の identity の判定 (§3 段 2、p104-s2-rule): c1027-C の NB × assets の新しい版の smoke の出力が δ′4 の出力と一致するか。
  出力の一致: 各 panel の submission.csv が基準と全分子で文字列一致 (一致しない分子があれば casmi.metric の key の 25 本の列で比べ直す)
     visible  : c の NB 全セル                 ↔ PROP-103 smoke の visible (δ′4 の NB 全セル、p103/s3/psmoke/visible)
     jnp_c1   : c の NB 全セル                 ↔ T0 の jnp_c1 (δ′4 の NB 全セル、p104/t0/jnp_c1。psmoke の jnp_c1 と全行一致)
     mb116    : c の inject NB (cell 10 = psmoke の capture) ↔ T0 の mb116 (同じ inject、cell 31 の後の submission.csv)
     e180_400 : 同じ ↔ T0 の e180_400
  LOADED (visible・jnp_c1、全セルの run): p102p_loaded.json の bad = []、主プロセスと枠の runner の LOADED に外した 9 本の名前が 0、
     runner の bank_ab_loaded False、I4 (p103_i4) の記録がある
  [p104c] の行: 全 run で「removed weights left []」と V3MOD True
  故障注入 (fault): c の NB × 元の assets (9 本あり) で cell 3 の [p104c] assert が発火して止まる
出力: experiments/evidence/p104-s2/identity.json
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p104_c_identity.py
"""
import json, re, sys
from pathlib import Path

import pandas as pd

WT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WT / 'src'))
from casmi.metric import metric_key, rdkit_version_ok  # noqa: E402

P = (WT / 'data').resolve() / 'processed'
SM = P / 'p104/s2c'
REF = {'visible': P / 'p103/s3/psmoke/visible', 'jnp_c1': P / 'p104/t0/jnp_c1', 'mb116': P / 'p104/t0/mb116', 'e180_400': P / 'p104/t0/e180_400'}
FULL = ('visible', 'jnp_c1')
REMOVED_NAMES = ('fpnet_full1.pt', 'fe_A.pt', 'fe_B.pt', 'fe_D.pt', 'ranker_v4b.pkl', 'casmi26-v3-models/fpnet_0.pt',
                 'casmi26-v3-models/fpnet_1.pt', 'casmi26-v3-models/ranker_0.pkl', 'casmi26-v4b-models/fpnet_0.pt')
EV = WT / 'experiments/evidence/p104-s2'


def sub(d):
    f = d / 'kroot/kaggle/working/submission.csv'
    assert f.is_file() and f.stat().st_size > 0, f
    s = pd.read_csv(f, dtype=str)
    assert list(s.columns) == ['molecule_id', 'smiles'] and len(s) > 0 and s.molecule_id.is_unique, f
    return dict(zip(s.molecule_id, s.smiles))


def keys(smi):
    return [metric_key(x) for x in str(smi).split(';')]


def main():
    assert rdkit_version_ok()
    res, ok = {}, True
    for p, ref in REF.items():
        d = SM / p
        r = dict(run=None)
        run = json.load(open(d / 'run.json'))
        r['run_ok'], r['secs'] = run['ok'], round(run.get('secs', 0))
        r['soft_fail'] = [(x['i'], x['head'][:40]) for x in run.get('soft_fail', [])]
        r['error'] = (run.get('error') or '')[:300]
        a, b = sub(d), sub(ref)
        r['n_mol'], r['n_ref'] = len(a), len(b)
        r['same_ids'] = sorted(a) == sorted(b)
        diff = [m for m in b if a.get(m) != b[m]]
        r['str_diff'] = len(diff)
        r['key_diff'] = sum(keys(a.get(m, '')) != keys(b[m]) for m in diff)
        r['key_top1_diff'] = sum(keys(a.get(m, ''))[:1] != keys(b[m])[:1] for m in diff)
        log = (d / 'run.log').read_text(errors='replace') if (d / 'run.log').is_file() else ''
        m = re.findall(r"\[p104c\] removed weights left (\[.*?\]) \| V3MOD (\S+) (True|False) \| v4b MANIFEST files (\d+)", log)
        r['p104c_line'] = m[-1] if m else None
        r['p104c_ok'] = bool(m) and m[-1][0] == '[]' and m[-1][2] == 'True' and m[-1][3] == '59'
        good = r['same_ids'] and r['str_diff'] == 0 and r['p104c_ok'] and run['ok']
        if p in FULL:
            L = json.load(open(d / 'kroot/kaggle/working/p102p_loaded.json'))
            R = json.load(open(d / 'kroot/kaggle/working/p102p_runner_loaded.json'))
            paths = list(L.get('main', {})) + list(L.get('runner', {})) + list(R.get('loaded', []))
            r['loaded_bad'] = L.get('bad')
            r['loaded_n'] = dict(main=L.get('n_main'), runner=L.get('n_runner'))
            r['loaded_removed'] = [x for x in paths if any(x.endswith(n) for n in REMOVED_NAMES)]
            r['runner_bank_ab'] = R.get('bank_ab_loaded')
            r['i4'] = L.get('p103_i4')
            good = good and L.get('bad') == [] and not r['loaded_removed'] and R.get('bank_ab_loaded') is False and bool(L.get('p103_i4'))
        r['pass'] = bool(good)
        ok = ok and good
        res[p] = r
        print(p, json.dumps(r, ensure_ascii=False, default=str)[:900], flush=True)
    f = json.load(open(SM / 'fault/run.json'))
    flog = (SM / 'fault/run.log').read_text(errors='replace') if (SM / 'fault/run.log').is_file() else ''
    fired = (f['ok'] is False) and '[p104c]' in (f.get('error') or '') and 'casmi26-v4b-models/fe_A.pt' in flog
    res['fault'] = dict(fired=bool(fired), error=(f.get('error') or '')[:300], n_cells=len(f.get('cells', [])))
    print('fault', res['fault'], flush=True)
    ok = ok and fired
    res['verdict'] = 'pass' if ok else 'fail'
    EV.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(EV / 'identity.json', 'w'), indent=1, ensure_ascii=False, default=str)
    print('[p104 c identity] verdict', res['verdict'], flush=True)
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
