"""PROP-097 段 1 の smoke (.venv_fwd、GPU 1 枚)。規則 experiments/evidence/p097-prereg/rules.json の stage1_checks。

提出物そのもの (data/processed/kaggle_push/casmi26-p097-src) のセルの文字列を使う:
 (a) commit の分岐の正の対照: cell 19 の N1 の塊 (公開の逐語) を IS_RERUN False で、E180 の [M+H]+ を持つ 12 分子 (可視 12 の代わり、
     merged CE を持つ分子を含む) に GPU で回す → 合成 N1 (n1x:<mid>) の proxy GL・公開の commit の assert (proxy の検査・arm-B guard・
     merged CE・proxy と H1 の GL の Spearman) → MERGE (gl_rerank の後に入る PROP-097 の塊) → 新しい健全性セルの commit の分岐
     (合成 N1 に元の分子の ICE を写して _n1_first・rerank_multi) が [p097] HEALTH_OK
 (b) 故障注入: _n1_first が常に False を返すと (a) の健全性が HEALTH_FAIL で落ちる
 (c) R11: B3 の N1-ice 17 (data/processed/p097/b3) の候補・ICE・proxy GL を、NB の _n1_first と cell 29 と同じ rerank_multi の呼び方
     (基点の点は一定) に当て、B3 の算術 (scripts/p097_b3.fused、同点は元の位置の順) の順と全順位で一致する分子を数える
 (d) 時間: 段 0 の proxy GL (scripts/p097_gl.py の meta) から分子あたりの秒を出し、hidden の N1 の塊の見積 (8% / 20%、T4 倍率 2.5、
     上限 1,200 s) と hidden 全体 (6.0 h + N1) を出す
出力: experiments/evidence/p097-s1/smoke.json
usage: CUDA_VISIBLE_DEVICES=$(scripts/gpu_pick.sh) CASMI_MEM_GB=0 CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p097_s1_smoke.py
"""
import contextlib, copy, hashlib, io, json, math, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
sys.path.insert(0, HERE)
NB = os.path.join(MAIN, 'processed/kaggle_push/casmi26-p097-src/casmi26-p097.ipynb')
OUT = os.path.join(MAIN, 'processed/p097/s1')
EV = os.path.join(ROOT, 'experiments/evidence/p097-s1')
PANEL = 'e180_400'


def cells():
    nb = json.load(open(NB))
    return [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']


def merge_code(cs):
    s = [c for c in cs if "N1_SCOPE97 = 'ice'" in c]
    assert len(s) == 1
    s = s[0]
    a = s.index('# [PROP-097 追加] N1 の proxy GL を範囲で')
    b = s.index('for m in list(BASE):', a)
    return s[a:b]


def health_code(cs):
    s = [c for c in cs if c.startswith('# [PROP-097 追加] N1 challenger の健全性')]
    assert len(s) == 1
    return s[0]


def run_commit(I, cs, mids12, fault, od):
    """(a)/(b): commit の分岐 (塊 → MERGE → 健全性)。返り値 (ok, N1_97, log)"""
    import numpy as np, pandas as pd
    import p097_gl as G
    blk = G.nb_block().replace('__N1WORK__', repr(os.path.join(od, 'n1_work'))).replace('__RAW__', repr(os.path.join(od, 'n1_gl_raw.json')))
    blk = blk.replace('N1_BUDGET = 40000.0', 'N1_BUDGET = 600.0')     # commit の値に戻す
    gl_pkg, ice_pkg = os.path.join(G.ASSET, 'casmi26-glacier'), os.path.join(G.ASSET, 'casmi26-iceberg')
    import fuse as ice_fuse, gl_fuse
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    def _form2(s):
        try:
            return CalcMolFormula(Chem.MolFromSmiles(s))
        except Exception:
            return s
    te = I['te'][I['te'].molecule_id.isin(mids12)].copy()
    cands = {m: list(I['ICE'][m]) for m in mids12}
    mc = merge_code(cs).replace('/kaggle/working/n1_work/n1_gl_raw.json', os.path.join(od, 'n1_gl_raw.json'))
    hc = health_code(cs)
    if fault:
        old = "def _n1_first(mid, mids=None):\n    return str(mid) in (N1_GL_MIDS if mids is None else mids)\n"
        assert mc.count(old) == 1
        mc = mc.replace(old, "def _n1_first(mid, mids=None):   # [p097 故障注入]\n    return False\n")
    ns = dict(__name__='__main__', np=np, pd=pd, json=json, os=os, sys=sys, time=time, T0=time.time(), hashlib=hashlib, subprocess=subprocess,
              math=math, te=te, cands=cands, GL_SCORES={m: dict(I['GL'].get(m) or {}) for m in mids12},
              ICE_SCORES={m: dict(I['ICE'].get(m) or {}) for m in mids12}, IS_RERUN=False, ice_fuse=ice_fuse, gl_fuse=gl_fuse,
              GL_PKG=gl_pkg, ICE_PKG=ice_pkg, sha256=lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest(),
              CELL19_ICE=False, ICE_LAM=1.0, GL_LAM=1.0, _form2=_form2)
    log = io.StringIO()
    cwd = os.getcwd(); os.chdir(od)
    ok = True
    try:
        with contextlib.redirect_stdout(log):
            if not fault:
                exec(compile(blk, 'p097-n1-commit', 'exec'), ns)
            exec(compile(mc, 'p097-merge', 'exec'), ns)
            try:
                exec(compile(hc, 'p097-health', 'exec'), ns)
            except AssertionError as e:
                ok = False
                print('HEALTH ASSERT', repr(e)[:400])
    finally:
        os.chdir(cwd)
    return ok, ns.get('N1_97'), log.getvalue(), ns


def r11(cs):
    """(c): B3 の 17 分子を NB の _n1_first と cell 29 と同じ rerank_multi の呼び方に当てる"""
    import gl_fuse
    import p097_b3 as B3
    items = json.load(open(os.path.join(B3.OUT, 'inputs.json')))
    F = json.load(open(os.path.join(B3.OUT, 'fwd.json')))
    ns = dict(json=json, os=os, math=math, ICE_SCORES={}, GL_SCORES={})
    mc = merge_code(cs).replace('/kaggle/working/n1_work/n1_gl_raw.json', '/nonexistent/n1_gl_raw.json')
    exec(compile(mc, 'p097-merge-r11', 'exec'), ns)
    ice_items = [it for it in items if it['set'] in ('real_ice', 'sim_ice')]
    mids = {str(it['mid']) for it in ice_items}
    ns['N1_GL_MIDS'] = mids
    n_same, n_top1, rows = 0, 0, []
    for it in ice_items:
        m, c = str(it['mid']), it['cands']
        ice, gl = F['ice'].get(m) or {}, F['gl_proxy'].get(m) or {}
        forms = [it['formula']] * len(c)
        o = gl_fuse.rerank_multi(c, c, [0.0] * len(c), forms, [(ice if (False or ns['_n1_first'](m)) else {}), gl], [1.0, 1.0], top_n=len(c))
        f = B3.fused(c, [ice, gl])
        ref = sorted(range(len(c)), key=lambda k: (-f[k], k))
        n_same += int(list(o) == ref)
        n_top1 += int(o[0] == ref[0])
        rows.append(dict(mid=m, same=list(o) == ref))
    return dict(n=len(ice_items), same_order=n_same, same_top1=n_top1, key_type=sorted({type(x).__name__ for x in mids}))


def main():
    import numpy as np
    import rdkit
    assert rdkit.__version__ == '2025.03.6', rdkit.__version__
    import p097_gl as G
    sys.path.append(os.path.join(G.ASSET, 'casmi26-iceberg')); sys.path.append(os.path.join(G.ASSET, 'casmi26-glacier'))
    cs = cells()
    res = {}
    res['r11'] = r11(cs)
    print('[p097 s1] R11', json.dumps(res['r11']), flush=True)
    I = G.inputs(PANEL, int(os.environ.get('CASMI_MAX_WORKERS', '8')))
    te = I['te']
    pos = te[(te.ionization_mode == 'positive') & (te.adduct == '[M+H]+')]
    multi = pos[pos.collision_energy_ev.map(lambda x: len(x) if hasattr(x, '__len__') else 1) >= 2].molecule_id.unique().tolist()
    single = [m for m in pos.molecule_id.unique().tolist() if m not in set(multi)]
    def ok(m):
        g = I['GL'].get(m) or {}
        return sum(v is not None for v in g.values()) >= 4 and sum(v is not None for v in (I['ICE'].get(m) or {}).values()) >= 2
    mids12 = [m for m in multi if ok(m)][:6] + [m for m in single if ok(m)][:6]
    assert len(mids12) == 12, len(mids12)
    for fault in (False, True):
        od = os.path.join(OUT, 'fault' if fault else 'commit')
        os.makedirs(od, exist_ok=True)
        if fault:   # 故障注入は (a) の n1_gl_raw.json を使う (GPU を回し直さない)
            import shutil
            shutil.copy(os.path.join(OUT, 'commit', 'n1_gl_raw.json'), os.path.join(od, 'n1_gl_raw.json'))
        t0 = time.time()
        okh, n97, L, ns = run_commit(I, cs, mids12, fault, od)
        open(os.path.join(od, 'exec.log'), 'w').write(L)
        key = 'fault' if fault else 'commit'
        res[key] = dict(health_ok=okh, n97=n97, secs=round(time.time() - t0, 1), health_ok_line='[p097] HEALTH_OK' in L,
                        n1x=ns.get('N1X_STATS'), drv={k: (ns.get('N1_DRV') or {}).get(k) for k in ('status', 'n_pred', 'seconds', 'n_spec_merged')})
        print(f'[p097 s1] {key}', json.dumps(res[key], default=str), flush=True)
    res['pass_commit'] = bool(res['commit']['health_ok'] and res['commit']['n97']['ctl_joint'] >= 1 and res['commit']['n97']['ctl_changed'] >= 1)
    res['pass_fault'] = bool(not res['fault']['health_ok'])
    # (d) 時間
    tm = {}
    for p in ('e180_400', 'e180_rest1172'):
        f = os.path.join(G.OUT, p, 'meta.json')
        if os.path.exists(f):
            d = json.load(open(f))
            tm[p] = dict(n1=d['n1'], driver_secs=(d.get('driver') or {}).get('seconds'), n_pred=(d.get('driver') or {}).get('n_pred'))
    sec = [v['driver_secs'] / v['n1'] for v in tm.values() if v.get('driver_secs') and v['n1']]
    per = float(np.mean(sec)) if sec else float('nan')
    est = {f'{int(fr * 100)}pct': min(1200.0, fr * 400 * per * 2.5) for fr in (0.08, 0.20)}
    res['time'] = dict(local=tm, sec_per_n1_mol_local=round(per, 3), hidden_n1_block_s_T4x2_5=est,
                       hidden_total_h_max=round(6.0 + max(est.values()) / 3600, 2), cap_s=1200)
    res['pass_time'] = res['time']['hidden_total_h_max'] <= 7.5
    os.makedirs(EV, exist_ok=True)
    json.dump(res, open(os.path.join(EV, 'smoke.json'), 'w'), indent=1, default=str, ensure_ascii=False)
    print('[p097 s1] DONE', json.dumps({k: res[k] for k in ('pass_commit', 'pass_fault', 'pass_time', 'r11')}, default=str), flush=True)
    assert res['pass_commit'] and res['pass_fault'] and res['pass_time'], '中止条件'


if __name__ == '__main__':
    main()
