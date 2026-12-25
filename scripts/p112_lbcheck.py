"""PROP-112 提出前の照合 R4: Web の GPU の版 (casmi26-p103s-src version 6) の visible の出力と log を、手元の smoke と比べる。
通過の線 (比べる前に固定、2026-10-30):
  (a) log: LOADED の ranker p103_p2nodv_s11.pkl の sha が 9c′ (87fcb3e3…)・LOADED_OK [] (bad 0)・外した第三者の重み 9 本の LOADED 0・
      log の 9c′ の full sha ≥ 1・[p104c] の行が「removed weights left [] | V3MOD … True | v4b MANIFEST files 59」
      (own の古い版を掴むと cell 9 の [p102p] の assert で止まる = 走り切った時点で own の新しい版、smoke の故障注入で発火済み)
  (b) health: n_errors 0・sub_rows 400・sub_with_stereo 0・eng_nonempty = n_mol = 12・gpu Tesla T4
  (c) 出力: Web v6 と手元 smoke の visible が 1 位の key で 400/400 一致、かつ差のある分子の数 ≤ 環境の床
      (= v4 の Web と v4 の手元 smoke の差の分子数 12、p104c の照合と同じ型)
記述 (線に入れない): Web v6 vs Web v4 (ranker の差 + 環境)・smoke v5 vs smoke v4 (ranker の差だけ)・差のある分子の集合の重なり
  (数だけ)・時間 (Web の可視 v4 1,194 s vs v6、手元 smoke の v4 → v5 の比 = hidden の時間の見込み)
出力: experiments/evidence/p112-web-check/lbcheck.json (数だけ、分子ごとの表は保存しない)
実行: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p112_lbcheck.py
"""
import json
import re
import sys
from pathlib import Path

import pandas as pd

WT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WT / 'src'))
from casmi.metric import metric_key, rdkit_version_ok  # noqa: E402

P = (WT / 'data').resolve() / 'processed'
WEB6 = P / 'p112/web/v6'
WEB4 = P / 'p104/web/v4'
SM5 = P / 'p112/smoke/visible/kroot/kaggle/working/submission.csv'
SM4 = P / 'p104/s2c/visible/kroot/kaggle/working/submission.csv'
SHA9C = '87fcb3e39e7d6585854e75cb629f4623ddd889d38e190d5b030b35d96c78ee4f'
REMOVED_NAMES = ('fpnet_full1.pt', 'fe_A.pt', 'fe_B.pt', 'fe_D.pt', 'ranker_v4b.pkl', 'casmi26-v3-models/fpnet_0.pt',
                 'casmi26-v3-models/fpnet_1.pt', 'casmi26-v3-models/ranker_0.pkl', 'casmi26-v4b-models/fpnet_0.pt')
OUT = WT / 'experiments/evidence/p112-web-check/lbcheck.json'


def sub(f):
    assert f.is_file() and f.stat().st_size > 0, f
    s = pd.read_csv(f, dtype=str)
    assert list(s.columns) == ['molecule_id', 'smiles'] and len(s) == 400 and s.molecule_id.is_unique, f
    return dict(zip(s.molecule_id, s.smiles))


def keys(smi):
    return [metric_key(x) for x in str(smi).split(';') if x]


def cmp(a, b):
    assert set(a) == set(b)
    diff = sorted(m for m in a if a[m] != b[m])
    kd = [m for m in diff if keys(a[m]) != keys(b[m])]
    t1 = sum(keys(a[m])[:1] != keys(b[m])[:1] for m in diff)
    jac = [len(set(keys(a[m])) & set(keys(b[m]))) / len(set(keys(a[m])) | set(keys(b[m]))) for m in kd]
    return dict(n_rows=len(a), str_diff=len(diff), key_diff=len(kd), same_top1_key=len(a) - t1,
                diff_keyset_jaccard_min=round(min(jac), 3) if jac else None), set(kd)


def log_text(f):
    out = []
    for line in f.read_text().splitlines():
        try:
            out.append(json.loads(line.lstrip(',[').rstrip(',]'))['data'])
        except Exception:
            pass
    assert out, f
    return ''.join(out)


def main():
    assert rdkit_version_ok()
    log = log_text(WEB6 / 'casmi26-p103s-src.log')
    loaded = re.findall(r'\[p102p\] LOADED (main|runner) (\S+) ([0-9a-f]{16})', log)
    assert loaded, 'LOADED の行が 0'
    rk = [h for _, p, h in loaded if p == 'p103_p2nodv_s11.pkl']
    removed = [p for _, p, _ in loaded if any(n.endswith(p) or p.endswith(n) for n in REMOVED_NAMES)]
    ok_line = re.findall(r'\[p102p\] LOADED_OK (\[.*?\])', log)
    m = re.findall(r'\[p104c\] removed weights left (\[.*?\]) \| V3MOD (\S+) (True|False) \| v4b MANIFEST files (\d+)', log)
    a = dict(n_loaded=len(loaded), ranker_sha16=rk, loaded_removed=removed, loaded_ok=ok_line,
             sha9c_in_log=log.count(SHA9C), p104c_line=list(m[-1]) if m else None)
    a['pass'] = (rk == [SHA9C[:16]] and ok_line == ['[]'] and not removed and a['sha9c_in_log'] > 0 and bool(m)
                 and m[-1][0] == '[]' and m[-1][2] == 'True' and m[-1][3] == '59')

    h6 = json.loads((WEB6 / 'casmi_health.json').read_text())
    h4 = json.loads((WEB4 / 'casmi_health.json').read_text())
    hk = ('n_mol', 'secs', 'n_errors', 'eng_nonempty', 'sub_rows', 'sub_with_stereo', 'gpu', 'ice_n_scored', 'gl_n_scored', 'merge')
    b = dict(web6={k: h6.get(k) for k in hk}, web4={k: h4.get(k) for k in hk})
    b['pass'] = (h6['n_errors'] == 0 and h6['sub_rows'] == 400 and h6['sub_with_stereo'] == 0
                 and h6['eng_nonempty'] == h6['n_mol'] == 12 and h6['gpu'] == 'Tesla T4')

    w6, w4, s5, s4 = sub(WEB6 / 'submission.csv'), sub(WEB4 / 'submission.csv'), sub(SM5), sub(SM4)
    c_w6s5, d_env5 = cmp(w6, s5)
    c_w4s4, d_env4 = cmp(w4, s4)
    c_w6w4, d_web = cmp(w6, w4)
    c_s5s4, d_rk = cmp(s5, s4)
    floor = c_w4s4['key_diff']
    c = dict(web6_vs_smoke5=c_w6s5, web4_vs_smoke4_floor=c_w4s4, web6_vs_web4=c_w6w4, smoke5_vs_smoke4=c_s5s4,
             overlap=dict(env5_and_env4=len(d_env5 & d_env4), env5_only=len(d_env5 - d_env4), env4_only=len(d_env4 - d_env5),
                          web_diff_and_ranker_diff=len(d_web & d_rk), web_diff_only=len(d_web - d_rk), ranker_diff_only=len(d_rk - d_web)))
    c['pass'] = c_w6s5['same_top1_key'] == 400 and c_w6s5['key_diff'] <= floor

    sm = {k: round(json.loads((P / f'{d}/run.json').read_text())['secs']) for k, d in
          (('v4_visible', 'p104/s2c/visible'), ('v5_visible', 'p112/smoke/visible'), ('v4_e180_400', 'p104/s2c/e180_400'),
           ('v5_e180_400', 'p112/smoke/e180_400'), ('v4_jnp_c1', 'p104/s2c/jnp_c1'), ('v5_jnp_c1', 'p112/smoke/jnp_c1'))}
    t = dict(web_visible_v4=h4['secs'], web_visible_v6=h6['secs'], smoke_secs=sm,
             smoke_ratio_v5_v4={k: round(sm[f'v5_{k}'] / sm[f'v4_{k}'], 3) for k in ('visible', 'e180_400', 'jnp_c1')})
    res = dict(log=a, health=b, outputs=c, time=t, pass_=bool(a['pass'] and b['pass'] and c['pass']),
               note='visible は train の抜粋のダミー (実分子 12・CCO 388)。一致の数だけ、統計は取らない')
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
