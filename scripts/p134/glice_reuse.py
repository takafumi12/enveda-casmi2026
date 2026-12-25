"""PROP-134 段 2 (e) の GL/ICE (.venv_fwd): up1 の A の集合 (p134/smi/<lane>) の候補に GL・ICE の点を付ける。旧の点を使い回し、足りない分だけ GPU で。

GL・ICE の点は (問いの spectrum, 候補) で決まり z に依らない (p122_glice・p120_glice.do_lane と同じ前提。identity control で確かめる)。
  旧の点の出どころ (先勝ち):
    h・h_c1 : p096/panels/h の問い = p120/glice/h/c*・p120/glice/h_c1/c00・p122/glice/h_c1/c00・p123/glice/h_c1/c00 (分子の id は同じ)
    ev1     : 問いの spectrum の組 (adduct・前駆体・mz と強度の hash) が旧の panel (h・j_alt・j_np・j_e180) の分子と全く同じときだけ、その分子の旧の点
              (j_alt = p130/glice/j_alt/c*・p123/glice/j_c1x/c*、j_np = p130/glice/j_np/c*・p120/glice/j_c1np/c*、j_e180 = p130/glice/j_e180/c*)
    守りの lane (mm2a_0〜2・mb32・e180_400・e180_rest1172 = rest_0〜2): v5 の保存 (p120_glice.lane_saved = kw・kw_add・p119/add) + 旧の足し
              (p120/glice/<lane>/{gl,ice}_out.json)。問いの spectrum は旧と同じ comp
  候補の突き合わせ: (分子, SMILES の文字列)。ICE だけは合わなければ (分子, key) (旧の SMILES に v3 の chem.score_key = a_out の key と同じ関数)。
    GL は同じ key でも SMILES の書き方で点が変わる (mb32 の smoke で key の一致の 91% が |差| > 1e-3、ICE は 1.4%) ので文字列の一致だけ使い、他は付け直す
  足す規則: H 型 (h・h_c1・ev1) = 旧で試した分子は旧で点の付いた分子だけ (付けられない分子は新しい候補でも付かない、p122_glice と同じ)、
            旧に居ない分子は全候補。守り = v5 の保存で点の付いた分子 (NB の範囲) だけ (p120_glice.do_lane と同じ)
--stage plan : 使い回しの点を p134/glice/<lane>/creuse/{gl_out,ice_out,control}.json (新しい SMILES の文字列で) に、足りない候補を
               p134/glice_need/<lane>.parquet に、control の分子 (使い回しの点が 5 本以上、GL・ICE ごとに 10) を need の meta に書く。
               e180_rest1172 の問いの表 (rest_0〜2 の comp の和) を p134/panels/e180_rest1172/test.parquet に。
               → experiments/evidence/p134-feat/glice_plan.json (lane ごとの使い回しの割合・足す候補の数・GPU の見積もり)
--stage run --lane L --chunk k : need の分子 (sorted) を 400 分子ごとに切った k 番目に点を付ける (chunk 0 は control の分子を混ぜて付け直し、
               p119_add.control の線 (中央値 < 1e-4 かつ |差| > 1e-3 の割合 ≤ 5%) を越えたら exit 4) → p134/glice/<lane>/c<k>/
usage: scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p134/glice_reuse.py --stage plan
       CUDA_VISIBLE_DEVICES=$(scripts/gpu_pick.sh) CASMI_MEM_GB=0 scripts/run_limited.sh --cores 4 .venv_fwd/bin/python scripts/p134/glice_reuse.py --stage run --lane h --chunk 0
(source scripts/p134/redirect.env が要る。p120_glice.H_TE に守り・ev1 の spectrum を足す)
"""
import argparse, glob, hashlib, json, math, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); SC = os.path.dirname(HERE); ROOT = os.path.dirname(SC)
sys.path.insert(0, SC)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import p114_spec as SP  # noqa: E402
from p119_add import control, _fin  # noqa: E402
import p120_glice as G  # noqa: E402

PR = SP.PR
# PROP-133: env P134G_DIR (glice_need の置き場、PR からの相対) と P134G_EV (evidence) で差し替える (scripts/p133/redirect.env、既定は p134 のまま)
P134 = os.path.join(PR, os.environ.get('P134G_DIR', 'p134'))
EVD = os.path.join(ROOT, os.environ.get('P134G_EV', 'experiments/evidence/p134-feat'))
H_LANES = ['h', 'h_c1', 'ev1', 'hx', 'rm']     # hx = PROP-133 の試す問い (H 型、ev1 と同じ扱い = spectrum の hash で旧の panel の点を使い回す)
# rm = PROP-147 段 3 の R_m の模擬の群 (hx と同じ扱い、scripts/p147/rm_redirect.env)
GUARD = ['mm2a_0', 'mm2a_1', 'mm2a_2', 'mb32', 'e180_400', 'e180_rest1172']
LANES = [l for l in H_LANES if l not in ('hx', 'rm')] + GUARD   # 既定の lane は p134 のまま
REST = ['rest_0', 'rest_1', 'rest_2']
CHUNK = 400
N_CONTROL = 10
# 旧の panel → 旧の点の chunk の dir (PR からの相対、glob)
OLD_PANEL = {
    'h': ('p096/panels/h/test.parquet', ['p120/glice/h/c*', 'p120/glice/h_c1/c00', 'p122/glice/h_c1/c00', 'p123/glice/h_c1/c00']),
    'j_alt': ('p096/panels/j_alt/test.parquet', ['p130/glice/j_alt/c*', 'p123/glice/j_c1x/c*']),
    'j_np': ('p096/panels/j_np/test.parquet', ['p130/glice/j_np/c*', 'p120/glice/j_c1np/c*']),
    'j_e180': ('p096/panels/j_e180/test.parquet', ['p130/glice/j_e180/c*']),
}
T0 = time.time()


def log(*a):
    print(f'[p134 glice {time.time() - T0:.0f}s]', *a, flush=True)


def need_path(lane):
    return os.path.join(P134, 'glice_need', f'{lane}.parquet')


def sig(te):
    """分子 → 問いの spectrum の組の hash (adduct・前駆体・mz・強度・mode、行の順に依らない)"""
    out = {}
    for m, g in te.groupby('molecule_id', sort=False):
        rows = []
        for r in g.itertuples():
            h = hashlib.sha1(np.asarray(r.ms2_mzs, np.float64).tobytes() + np.asarray(r.ms2_normalized_intensities, np.float64).tobytes()).hexdigest()
            rows.append(f'{r.adduct}|{float(r.precursor_mz):.5f}|{r.ionization_mode}|{h}')
        out[str(m)] = hashlib.sha1('\n'.join(sorted(rows)).encode()).hexdigest()
    return out


def read_te(rel):
    te = pd.read_parquet(os.path.join(PR, rel))
    te['molecule_id'] = te.molecule_id.astype(str)
    return te


def old_chunks(globs):
    """旧の chunk の点 (先勝ち) と試した分子"""
    GL, ICE, tried = {}, {}, set()
    for gp in globs:
        ds = sorted(glob.glob(os.path.join(PR, gp)))
        assert ds, ('旧の点の dir が無い', gp)
        for d in ds:
            assert os.path.exists(os.path.join(d, 'control.json')), d
            for D, nm in ((GL, 'gl_out.json'), (ICE, 'ice_out.json')):
                for m, dd in json.load(open(os.path.join(d, nm))).items():
                    m = str(m); tried.add(m)
                    tg = D.setdefault(m, {})
                    for c, v in (dd or {}).items():
                        if not _fin(tg.get(c)) and _fin(v):
                            tg[c] = v
    return GL, ICE, tried


def guard_saved(lane):
    """守りの lane: v5 の保存 (lane_saved) + 旧の足し (p120/glice/<lane> の flat)。NB の範囲 = v5 の保存で点の付いた分子"""
    subs = REST if lane == 'e180_rest1172' else [lane]
    GL, ICE, app_gl, app_ice = {}, {}, set(), set()
    for s in subs:
        _, g, i, ag, ai = G.lane_saved(s)
        for D, src in ((GL, g), (ICE, i)):
            for m, d in src.items():
                assert str(m) not in D, (lane, '分子の id が rest の間で重なる', m)
                D[str(m)] = dict(d or {})
        app_gl |= {str(m) for m in ag}; app_ice |= {str(m) for m in ai}
        for D, nm in ((GL, 'gl_out.json'), (ICE, 'ice_out.json')):
            f = os.path.join(PR, 'p120/glice', s, nm)
            assert os.path.exists(f), f
            for m, d in json.load(open(f)).items():
                tg = D.setdefault(str(m), {})
                for c, v in (d or {}).items():
                    if not _fin(tg.get(c)) and _fin(v):
                        tg[c] = v
    return GL, ICE, app_gl, app_ice


def stage_plan(lanes):
    import p071_replay as R
    chem, _, _ = R._mods()
    mk = chem.score_key
    os.makedirs(os.path.join(P134, 'glice_need'), exist_ok=True); os.makedirs(EVD, exist_ok=True)
    # e180_rest1172 の問いの表
    fr = os.path.join(PR, 'p134/panels/e180_rest1172/test.parquet')   # P134G_DIR に依らず p134
    if not os.path.exists(fr):
        tt = pd.concat([pd.read_parquet(os.path.join(SP.spec(s)['comp'], 'test.parquet')) for s in REST], ignore_index=True)
        assert tt.groupby('molecule_id').ngroups == 1172, tt.molecule_id.nunique()
        os.makedirs(os.path.dirname(fr), exist_ok=True); tt.to_parquet(fr, index=False)
    old_sig = {}
    for p, (rel, _) in OLD_PANEL.items():
        for m, h in sig(read_te(rel)).items():
            old_sig.setdefault(h, (p, m))
    kcache = {}

    def skey(s):
        if s not in kcache:
            try:
                kcache[s] = mk(s)
            except Exception:
                kcache[s] = None
        return kcache[s]
    rep = {}
    for lane in lanes:
        A = pd.read_parquet(SP.rp(f'p120/smi/{lane}.parquet'))
        A['molecule_id'] = A.molecule_id.astype(str)
        A = A[A.smiles.notna()].reset_index(drop=True)
        te = read_te(G.H_TE[lane])
        mids = set(A.molecule_id)
        assert mids <= set(te.molecule_id), (lane, '問いの表に居ない分子', len(mids - set(te.molecule_id)))
        if lane in GUARD:
            GL, ICE, app_gl, app_ice = guard_saved(lane)
            allow_gl = lambda m: m in app_gl      # noqa: E731  NB の範囲
            allow_ice = lambda m: m in app_ice    # noqa: E731
            how = dict(src='v5 の保存 + p120/glice の足し')
        else:
            if lane in ('h', 'h_c1'):
                GL, ICE, tried = old_chunks(OLD_PANEL['h'][1])
                ns = sig(te[te.molecule_id.isin(mids)]); osg = sig(read_te(OLD_PANEL['h'][0]))
                assert all(ns[m] == osg.get(m) for m in mids), (lane, 'H の問いの spectrum が旧と違う')
                how = dict(src='p096/panels/h の旧の点', n_map=len(mids), n_tried=len(tried & mids))
            else:
                ns = sig(te[te.molecule_id.isin(mids)])
                src, srcp = {}, {}
                for m in mids:
                    hit = old_sig.get(ns[m])
                    if hit:
                        srcp[m] = hit[0]; src[m] = hit[1]
                GL, ICE, tried = {}, {}, set()
                for p in sorted(set(srcp.values())):
                    g, i, t = old_chunks(OLD_PANEL[p][1])
                    for m, om in src.items():
                        if srcp[m] != p:
                            continue
                        if om in g:
                            GL[m] = g[om]
                        if om in i:
                            ICE[m] = i[om]
                        if om in t:
                            tried.add(m)
                how = dict(src='spectrum の組の hash で旧の panel の分子へ', n_map=len(srcp),
                           by_panel={p: sum(1 for v in srcp.values() if v == p) for p in sorted(set(srcp.values()))}, n_tried=len(tried))
            app_gl = {m for m, d in GL.items() if any(_fin(v) for v in d.values())}
            app_ice = {m for m, d in ICE.items() if any(_fin(v) for v in d.values())}
            allow_gl = lambda m, t=tried, a=app_gl: (m not in t) or (m in a)      # noqa: E731
            allow_ice = lambda m, t=tried, a=app_ice: (m not in t) or (m in a)    # noqa: E731
        # 突き合わせ: (分子, SMILES) → (分子, key)。key の表は分子ごとに要るときだけ作る
        kmap = {}

        def kof(nm, D, m):
            if (nm, m) not in kmap:
                km = {}
                for c, vv in (D.get(m) or {}).items():
                    if _fin(vv):
                        kk = skey(c)
                        if kk is not None and kk not in km:
                            km[kk] = vv
                kmap[(nm, m)] = km
            return kmap[(nm, m)]
        rg, ri, ng, ni = {}, {}, [], []
        bys, byk = dict(gl={}, ice={}), dict(gl={}, ice={})     # control は文字列で一致した点 (旧と同じ SMILES を付け直す)。key で一致した点は記録だけ
        n_str = n_key = 0
        for m, k, s in zip(A.molecule_id.values, A.key.values, A.smiles.values):
            for nm, D, out, need, allow in (('gl', GL, rg, ng, allow_gl), ('ice', ICE, ri, ni, allow_ice)):
                v = (D.get(m) or {}).get(s)
                if _fin(v):
                    out.setdefault(m, {})[s] = float(v); bys[nm].setdefault(m, {})[s] = float(v); n_str += 1; continue
                if nm == 'ice' and D.get(m):          # GL は SMILES の書き方で点が変わる (mb32 の smoke: key で一致の 91% が |差| > 1e-3) → 文字列の一致だけ
                    km = kof(nm, D, m)
                    if k in km:
                        out.setdefault(m, {})[s] = float(km[k]); byk[nm].setdefault(m, {})[s] = float(km[k]); n_key += 1; continue
                if allow(m):
                    need.append((m, s))
        need = pd.DataFrame(ng, columns=['molecule_id', 'smiles']).assign(gl=True).merge(
            pd.DataFrame(ni, columns=['molecule_id', 'smiles']).assign(ice=True), on=['molecule_id', 'smiles'], how='outer')
        need['gl'] = need.gl.fillna(False).astype(bool); need['ice'] = need.ice.fillna(False).astype(bool)
        need = need.sort_values(['molecule_id', 'smiles']).reset_index(drop=True)
        cg = [m for m in sorted(bys['gl']) if len(bys['gl'][m]) >= 5][:N_CONTROL]
        ci = [m for m in sorted(bys['ice']) if len(bys['ice'][m]) >= 5][:N_CONTROL]
        od = os.path.join(SP.rp(f'p120/glice/{lane}'), 'creuse')
        assert not os.path.exists(os.path.join(od, 'control.json')), (od, '既にある (作り直すなら消してから)')
        os.makedirs(od, exist_ok=True)
        json.dump(rg, open(os.path.join(od, 'gl_out.json'), 'w')); json.dump(ri, open(os.path.join(od, 'ice_out.json'), 'w'))
        nch = int(math.ceil(need.molecule_id.nunique() / CHUNK)) if len(need) else 0
        r = dict(lane=lane, mols=len(mids), cand=int(len(A)), how=how,
                 reuse_gl=int(sum(map(len, rg.values()))), reuse_ice=int(sum(map(len, ri.values()))), reuse_by_str=n_str, reuse_by_key=n_key,
                 need_gl=int(need.gl.sum()), need_ice=int(need.ice.sum()), need_mol=int(need.molecule_id.nunique()), need_chunks=nch,
                 frac_reuse_gl=float(sum(map(len, rg.values())) / max(1, sum(map(len, rg.values())) + int(need.gl.sum()))),
                 frac_reuse_ice=float(sum(map(len, ri.values())) / max(1, sum(map(len, ri.values())) + int(need.ice.sum()))),
                 control_gl=cg, control_ice=ci)
        json.dump(dict(r, chunk='creuse', source='旧の点の使い回し (新しい SMILES の文字列で)'), open(os.path.join(od, 'control.json'), 'w'), indent=1)
        need.to_parquet(need_path(lane), index=False)
        json.dump(dict(control_gl={m: bys['gl'][m] for m in cg}, control_ice={m: bys['ice'][m] for m in ci},
                       keyctl_gl={m: byk['gl'].get(m, {}) for m in cg}, keyctl_ice={m: byk['ice'].get(m, {}) for m in ci}, chunks=nch),
                  open(need_path(lane).replace('.parquet', '_meta.json'), 'w'))
        rep[lane] = {k: v for k, v in r.items() if not k.startswith('control')}
        log(lane, json.dumps(rep[lane], ensure_ascii=False))
    # GPU の見積もり: 足す候補の数 × 率 (H: p120-glice の 0.125 s/候補 (gl + ice)、守り: p120 の mm2a 0.041 s/候補)
    pj = os.path.join(EVD, 'glice_plan.json')
    old = json.load(open(pj))['lanes'] if os.path.exists(pj) else {}
    rep = dict(old, **rep)
    est = {l: (rep[l]['need_gl'] + rep[l]['need_ice']) / 2 * (0.125 if l in H_LANES else 0.041) / 3600 for l in rep}
    out = dict(prop='PROP-134', stage='段 2 (e) GL/ICE の使い回しの計画', lanes=rep, gpu_h_est=est, gpu_h_total=sum(est.values()),
               rate='H 型 0.125 s/候補・守り 0.041 s/候補 (§4 の段 2 の改訂の見積もりと同じ率、(gl + ice) / 2 の候補で)')
    json.dump(out, open(pj, 'w'), indent=1, ensure_ascii=False)
    log('plan', json.dumps(dict(gpu_h_total=out['gpu_h_total'], est=est)))


def stage_run(lane, k):
    import p071_replay as R
    _, ice_fuse, gl_fuse = R._mods()
    need = pd.read_parquet(need_path(lane))
    meta = json.load(open(need_path(lane).replace('.parquet', '_meta.json')))
    mids = sorted(need.molecule_id.unique())
    assert 0 <= k < max(1, meta['chunks']), (lane, k, meta['chunks'])
    od = os.path.join(SP.rp(f'p120/glice/{lane}'), f'c{k:02d}')
    if os.path.exists(os.path.join(od, 'control.json')):
        log('済み', lane, k); return
    os.makedirs(od, exist_ok=True)
    sub = need[need.molecule_id.isin(set(mids[k * CHUNK:(k + 1) * CHUNK]))]
    ng = {m: g.smiles.tolist() for m, g in sub[sub.gl].groupby('molecule_id')}
    ni = {m: g.smiles.tolist() for m, g in sub[sub.ice].groupby('molecule_id')}
    CG, CI = (meta['control_gl'], meta['control_ice']) if k == 0 else ({}, {})
    KG, KI = (meta['keyctl_gl'], meta['keyctl_ice']) if k == 0 else ({}, {})
    rg = {m: list(v) for m, v in ng.items()}
    for m, d in CG.items():
        rg[m] = sorted(set(rg.get(m, [])) | set(d) | set(KG.get(m, {})))
    ri = {m: list(v) for m, v in ni.items()}
    for m, d in CI.items():
        ri[m] = sorted(set(ri.get(m, [])) | set(d) | set(KI.get(m, {})))
    te = read_te(G.H_TE[lane])
    out_gl, out_ice = G.run(gl_fuse, ice_fuse, te, rg, ri, od, G.pkgs(SP.spec('e180_400')))
    ctl = {}
    if len(CG) >= 3:
        ctl['gl'] = control(CG, out_gl, list(CG))
    if len(CI) >= 3:
        ctl['ice'] = control(CI, out_ice, list(CI))
    keyrec = {}
    for nm, K, O in (('gl', KG, out_gl), ('ice', KI, out_ice)):
        ds = [abs(v - O[m][s]) for m, d in K.items() for s, v in d.items() if _fin((O.get(m) or {}).get(s))]
        if ds:
            ds = sorted(ds)
            keyrec[nm] = dict(n=len(ds), median_abs=ds[len(ds) // 2], frac_off=sum(x > 1e-3 for x in ds) / len(ds), max_abs=ds[-1])
    gl_add = {m: {s: out_gl[m][s] for s in cs if (out_gl.get(m) or {}).get(s) is not None} for m, cs in ng.items()}
    ice_add = {m: {s: out_ice[m][s] for s in cs if (out_ice.get(m) or {}).get(s) is not None} for m, cs in ni.items()}
    rep = dict(lane=lane, chunk=k, mols=int(sub.molecule_id.nunique()), need_gl=int(sub.gl.sum()), need_ice=int(sub.ice.sum()),
               scored_gl=sum(map(len, gl_add.values())), scored_ice=sum(map(len, ice_add.values())), run_s=round(time.time() - T0, 1),
               key_reuse_check=keyrec,
               control={kk: {a: b for a, b in v.items() if a not in ('control', 'blocked_old')} | dict(n_mol=len(v['control'])) for kk, v in ctl.items()})
    log(json.dumps(rep, ensure_ascii=False, default=float))
    bad = {kk: dict(median_abs=v['median_abs'], frac_off=v['frac_off']) for kk, v in ctl.items() if not v['identity_ok']}
    if bad:
        json.dump(dict(rep, control_full=ctl, stop=bad), open(os.path.join(od, 'control_stop.json'), 'w'), indent=1, default=float)
        log('STOP: identity control', json.dumps(bad)); raise SystemExit(4)
    assert rep['need_gl'] + rep['need_ice'] == 0 or rep['scored_gl'] + rep['scored_ice'] > 0, (lane, k, '足す候補に GL も ICE も 0 件 (配線切れ)')
    json.dump(gl_add, open(os.path.join(od, 'gl_out.json'), 'w')); json.dump(ice_add, open(os.path.join(od, 'ice_out.json'), 'w'))
    json.dump(dict(rep, control_full=ctl), open(os.path.join(od, 'control.json'), 'w'), indent=1, default=float)


if __name__ == '__main__':
    assert os.environ.get('P120G_HTE_EXTRA'), 'source scripts/p134/redirect.env'
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['plan', 'run', 'nch'])
    ap.add_argument('--lane', default='')
    ap.add_argument('--lanes', default='')
    ap.add_argument('--chunk', type=int, default=0)
    a = ap.parse_args()
    if a.stage == 'plan':
        stage_plan(a.lanes.split(',') if a.lanes else LANES)
    elif a.stage == 'nch':
        print(json.load(open(need_path(a.lane).replace('.parquet', '_meta.json')))['chunks'])
    else:
        stage_run(a.lane, a.chunk)
