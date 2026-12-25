"""PROP-131 段 1 の T: 新 NB (p131-smoke) の手元の秒から T を strict と規則 v2 (p131-rule の rules.json + rules_amend1) で計算する。

strict = PROP-128 W4 そのまま (p131_t0.t_terms と同じ式を新の手元の秒に当てる。v5 の項は t_est の定数の比 = v5 のセルの改修は見えない、
         e1 のセル全体に k_e1)
v2     = e1 のセル (nb22 = code 15) の手元の秒を 先回し (p131_health の prefetch.secs_pool + secs_serial) × k_tp 1.859 と
         loop (残り) × k_e1 3.222 に分ける。v5 の項から Σ_{nb35 (code 25)・nb37 (code 27)・nb17 (code 10)} (旧 − 新の手元の秒) × 4.5 h / T_v5(lane)
         を引く (nb50 は add_cpu の項で数え v5 からは引かない、rules_amend1)。他の項は W4 の式を新の手元の秒に
lane = 規則の lane のうち smoke したもの (jnp_c1・e180_400)。rest_0〜2 は smoke しないので入れない (司令の判断 11-05、
       分子あたりは e180_400 で代表)。mb32・visible は t_est に lane の定数 (T_A・T_v5・ratio) が無く規則の T は出せない → 手元の秒の旧 − 新だけ記述
記述: セルごと・段ごとの旧 − 新の手元の秒、memo の当たり (p131_health.stats)、見込み (p131-i0 reforecast) との項ごとの差
出力: experiments/evidence/p131-smoke/t_smoke.json
usage: scripts/run_limited.sh --cores 1 .venv/bin/python scripts/p131_smoke_t.py
"""
import json
from pathlib import Path

WT = Path(__file__).resolve().parent.parent
P = (WT / 'data').resolve() / 'processed'
OLD, NEW = P / 'p128/smoke', P / 'p131/smoke'
EV = WT / 'experiments/evidence/p131-smoke'
import sys
sys.path.insert(0, str(WT / 'scripts'))
from p131_t0 import W4D, HEAD_OF, N_HID, HID_V5_H, heads_of, code_ix, stage_map  # noqa: E402

K_TP = 1.859
T_LANES = ['jnp_c1', 'e180_400']
D_LANES = ['jnp_c1', 'e180_400', 'mb32', 'visible_d', 'visible_g']
# v2 で v5 の項から引くセル (名前は PROP-131 の呼び名 = p128 の全セルの序数) → 見出し。番号は run ごとに見出しから引く (p128 の code では 25・27・10)
V5_CELLS = {'nb35': HEAD_OF['m35'], 'nb37': HEAD_OF['m37'], 'nb17': HEAD_OF['base']}


def jl(p):
    return json.load(open(p))


def cells(root, L):
    """{番号: 秒} と見出しの列 (stage_map で HEAD_CHECK の見出しが 1 つずつ在ることを確かめる)"""
    r = jl(root / L / 'run.json')
    cs = r['cells']
    hd = heads_of(cs)
    stage_map(hd)
    pc = {c['i']: float(c['secs']) for c in cs}
    assert sum(pc.values()) > 0, ('秒が 0 (読み込みの失敗)', root, L)
    return pc, hd


def align(ho, hn):
    """旧の番号 → 新の番号 (見出しが同じセル、どちらでも 1 つだけ)。同じ並びの NB なら恒等"""
    m = {}
    for i, h in enumerate(ho):
        js = [j for j, x in enumerate(hn) if x == h]
        assert len(js) == 1 and ho.count(h) == 1, ('旧と新で見出しのセルが 1 対 1 でない', i, h[:60], js)
        m[i] = js[0]
    return m


def terms(root, L, te):
    """p131_t0.t_terms と同じ W4 の項 (手元の秒を root の smoke から)"""
    w = root / L / 'kroot/kaggle/working'
    h5, h8 = jl(w / 'p125_health.json'), jl(w / 'p128_health.json')
    n = int(h5['n_te']); sc = N_HID / n
    tl = te['lanes'][L]
    v5_h = HID_V5_H * tl['ratio']
    a_h = tl['T_A'] * (N_HID / tl['n_mol']) * K_TP / 3600
    a = h5['add']
    prep = max(0.0, float(h5['secs_add']) - sum(float(a['secs'][k]) for k in ('ice', 'gl', 'frag')))
    cpu = (prep + a['secs']['frag'] + h5['secs_c'] + h5.get('secs_dup', 0) + h5.get('secs_health', 0)) * sc * W4D['k_cpu'] / 3600
    ice_add = h5['sim_secs']['ICE_add'] * sc * W4D['t4_ICE_add'] / 3600
    gl_add = h5['sim_secs']['GL_add'] * sc * W4D['t4_GL_add'] / 3600
    e1 = float(h8['secs_e1']) * sc * W4D['k_e1'] / 3600
    c128 = float(h8['secs_c128']) * sc * W4D['k_cpu'] / 3600
    return dict(n=n, sc=sc, v5=v5_h, A=a_h, add_cpu=cpu, ICE_add=ice_add, GL_add=gl_add, e1=e1, c128=c128,
                local=dict(e1=float(h8['secs_e1']), add_prep=round(prep, 1), secs_c=h5['secs_c'], ICE_add=h5['sim_secs']['ICE_add'],
                           GL_add=h5['sim_secs']['GL_add']))


def main():
    te = jl(WT / 'experiments/evidence/p125-c0/time/t_est.json')
    rf = jl(WT / 'experiments/evidence/p131-i0/reforecast.json')
    out = dict(rule='rules.json (sha256 859f5958) + rules_amend1.json', lanes={}, describe={})
    for L in T_LANES:
        to, tn = terms(OLD, L, te), terms(NEW, L, te)
        T_old = sum(to[k] for k in ('v5', 'A', 'add_cpu', 'ICE_add', 'GL_add', 'e1', 'c128'))
        assert abs(T_old - W4D['T_h'][L]) < 0.01, ('旧の T が PROP-128 W4 と合わない', L, T_old, W4D['T_h'][L])
        h131 = jl(NEW / L / 'kroot/kaggle/working/p131_health.json')
        pf = h131['prefetch']
        assert h131['mode'] == 'pool' and pf['n_serial'] == 0 and h131['recheck']['mis'] == 0 and not h131['bad'], ('p131_health が健全でない', L)
        pool_s = float(pf['secs_pool']) + float(pf['secs_serial'])
        e1_s = tn['local']['e1']
        assert 0 < pool_s < e1_s, ('先回しの秒が e1 のセルの秒の外', L, pool_s, e1_s)
        loop_s = e1_s - pool_s
        sc = tn['sc']
        e1_v2 = (pool_s * K_TP + loop_s * W4D['k_e1']) * sc / 3600
        tv5 = te['lanes'][L]['T_v5']
        per = HID_V5_H / tv5   # 手元の v5 の 1 秒 → hidden の h
        (co, ho), (cn, hn) = cells(OLD, L), cells(NEW, L)
        vo, vn = {k: code_ix(ho, h) for k, h in V5_CELLS.items()}, {k: code_ix(hn, h) for k, h in V5_CELLS.items()}
        v5_save = {k: (co[vo[k]] - cn[vn[k]]) * per for k in V5_CELLS}   # 手元の秒 × 4.5 h / T_v5 秒 = hidden の h
        strict_terms = {k: tn[k] for k in ('v5', 'A', 'add_cpu', 'ICE_add', 'GL_add', 'e1', 'c128')}
        v2_terms = dict(strict_terms, e1=e1_v2, v5=tn['v5'] - sum(v5_save.values()))
        T_st, T_v2 = sum(strict_terms.values()), sum(v2_terms.values())
        f = rf['pre68'][L]
        out['lanes'][L] = dict(
            T_old=round(T_old, 3), T_strict=round(T_st, 3), T_v2=round(T_v2, 3),
            terms_old={k: round(to[k], 3) for k in strict_terms}, terms_strict={k: round(v, 3) for k, v in strict_terms.items()},
            terms_v2={k: round(v, 3) for k, v in v2_terms.items()},
            e1_local=dict(cell=e1_s, pool=pool_s, loop=round(loop_s, 1), secs_prefetch=h131.get('secs_prefetch'), secs_std=h131.get('secs_std'),
                          eff=pf['eff'], n_tasks=pf['n_tasks'], old_cell=to['local']['e1']),
            v5_save_h={k: round(v, 3) for k, v in v5_save.items()},
            v5_cells_local={k: dict(old=co[vo[k]], new=cn[vn[k]]) for k in V5_CELLS},
            local_old=to['local'], local_new=tn['local'],
            forecast_i0=dict(T_v2=f['T_v2'], T_strict=f['T_strict'], e1_v2=f['e1_h']['v2'], add_cpu=f['add_cpu_h']['new'],
                             nb35=f['v5_save_h']['nb35'], nb37=f['v5_save_h']['nb37'], nb17=0.0),
            gap_vs_forecast_h=dict(T_v2=round(T_v2 - f['T_v2'], 3), e1_v2=round(e1_v2 - f['e1_h']['v2'], 3),
                                   add_cpu=round(tn['add_cpu'] - f['add_cpu_h']['new'], 3),
                                   ICE_add_GL_add=round(tn['ICE_add'] + tn['GL_add'] - to['ICE_add'] - to['GL_add'], 3),
                                   nb35=round(v5_save['nb35'] - f['v5_save_h']['nb35'], 3), nb37=round(v5_save['nb37'] - f['v5_save_h']['nb37'], 3),
                                   nb17=round(v5_save['nb17'], 3)))
    out['T_max'] = dict(v2=max(out['lanes'][L]['T_v2'] for L in T_LANES), strict=max(out['lanes'][L]['T_strict'] for L in T_LANES),
                        argmax_v2=max(T_LANES, key=lambda L: out['lanes'][L]['T_v2']), old=max(out['lanes'][L]['T_old'] for L in T_LANES))
    for L in D_LANES:
        (co, ho), (cn, hn) = cells(OLD, L), cells(NEW, L)
        so, sn = stage_map(ho), stage_map(hn)
        by = {}
        for i in co:   # 段の順は旧の並び、新の秒は新の見出しの段で足す
            st = so.get(i, ('他', ''))[0]
            o, n = by.get(st, (0.0, 0.0))
            by[st] = (o + co[i], n)
        for j in cn:
            st = sn.get(j, ('他', ''))[0]
            o, n = by.get(st, (0.0, 0.0))
            by[st] = (o, n + cn[j])
        mp = align(ho, hn)
        big = {i: (round(co[i], 1), round(cn[mp[i]], 1)) for i in co if abs(co[i] - cn[mp[i]]) >= 20}
        h131 = jl(NEW / L / 'kroot/kaggle/working/p131_health.json')
        st = h131['stats']
        hit = {f: {c: round(v['hit'] / v['calls'], 3) for c, v in d.items() if v['calls']} for f, d in st.items()}
        out['describe'][L] = dict(total_local=(round(sum(co.values()), 1), round(sum(cn.values()), 1)),
                                  by_stage={k: (round(a, 1), round(b, 1)) for k, (a, b) in by.items()}, cells_diff_ge20s=big,
                                  memo_hit=hit, dict_n=h131.get('dict_n'), secs_h=h131.get('secs_h'))
    EV.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(EV / 't_smoke.json', 'w'), indent=1, ensure_ascii=False)
    print('T_max', out['T_max'])
    for L, v in out['lanes'].items():
        print(L, 'old', v['T_old'], 'strict', v['T_strict'], 'v2', v['T_v2'], 'terms_v2', v['terms_v2'], 'v5_save', v['v5_save_h'])
        print('   gap', v['gap_vs_forecast_h'], 'e1', v['e1_local'])
    for L, v in out['describe'].items():
        print(L, v['total_local'], v['by_stage'], v['cells_diff_ge20s'])
        print('   hit', v['memo_hit'])


if __name__ == '__main__':
    main()
