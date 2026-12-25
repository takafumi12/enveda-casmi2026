"""PROP-129 段 3 (11-06): 改修 (PROP-131 の p131_patch_nb) を当てた p129 の NB の本番の時間 T を PROP-131 の式 (strict・v2) で出す。

式は scripts/p131_smoke_t.py のまま (terms・e1 の先回しの分け方・v5 の項から nb35・nb37・nb17 の旧 − 新を引く)。違いは 3 つだけ:
  旧 = 改修の前の p129 の smoke (smoke_pre131、NB 4ee2d333)、新 = 改修の後 (smoke)。旧の T を PROP-128 W4 と照合する assert は外す
  (旧が p128g でなく p129 = 束のセル 3 つの分だけ違う。照合の代わりに旧の T を記録する)
  束のセルの項 c129 = p129_health の secs_c129 × (400 / n) × k_cpu 1.859 を足す (c128 の項と同じ換算)
lane = jnp_c1・e180_400 (PROP-131 と同じ。rest は e180_400 で代表、mb32・visible は t_est に定数が無い)。
記述: PROP-131 の Web の差 (Web − smoke = +0.223 h、p131-web-check の t_decomp.json) を足した見込み (線ではなく読みの目安)
線: 8.5 h (submission-p129-rule の T の扱い = δ+守りの W4 の線、論点 9)。v2 の最大で読み、strict を並べる
出力: experiments/evidence/p129-smoke/t_smoke.json
usage: scripts/run_limited.sh --cores 1 .venv/bin/python scripts/p129_t.py
"""
import json, sys
from pathlib import Path

WT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WT / 'scripts'))
import p131_smoke_t as ST  # noqa: E402
from p131_t0 import W4D, N_HID, HID_V5_H  # noqa: E402

P = (WT / 'data').resolve() / 'processed'
OLD, NEW = P / 'p129/smoke_pre131', P / 'p129/smoke'
EV = WT / 'experiments/evidence/p129-smoke'
LINE_H = 8.5
WEB_GAP_H = 0.223   # p131-web-check: Web v2 7.002 − smoke v2 6.779 (jnp_c1)


def c129_h(root, L):
    w = root / L / 'kroot/kaggle/working'
    h5, h9 = ST.jl(w / 'p125_health.json'), ST.jl(w / 'p129_health.json')
    s = float(h9['secs_c129'])
    assert s > 0, ('secs_c129 が 0 (読み込みの失敗)', L)
    return s * (N_HID / int(h5['n_te'])) * W4D['k_cpu'] / 3600, s


def main():
    te = ST.jl(WT / 'experiments/evidence/p125-c0/time/t_est.json')
    out = dict(rule='p131_smoke_t の式 (strict・v2) + 束のセルの項 c129。線 8.5 h (v2 の最大で読む)', line_h=LINE_H, lanes={})
    for L in ST.T_LANES:
        to, tn = ST.terms(OLD, L, te), ST.terms(NEW, L, te)
        h131 = ST.jl(NEW / L / 'kroot/kaggle/working/p131_health.json')
        pf = h131['prefetch']
        assert h131['mode'] == 'pool' and pf['n_serial'] == 0 and h131['recheck']['mis'] == 0 and not h131['bad'], ('p131_health が健全でない', L)
        pool_s = float(pf['secs_pool']) + float(pf['secs_serial'])
        e1_s = tn['local']['e1']
        assert 0 < pool_s < e1_s, ('先回しの秒が e1 のセルの秒の外', L, pool_s, e1_s)
        loop_s = e1_s - pool_s
        e1_v2 = (pool_s * ST.K_TP + loop_s * W4D['k_e1']) * tn['sc'] / 3600
        per = HID_V5_H / te['lanes'][L]['T_v5']
        (co, ho), (cn, hn) = ST.cells(OLD, L), ST.cells(NEW, L)
        vo = {k: ST.code_ix(ho, h) for k, h in ST.V5_CELLS.items()}
        vn = {k: ST.code_ix(hn, h) for k, h in ST.V5_CELLS.items()}
        v5_save = {k: (co[vo[k]] - cn[vn[k]]) * per for k in ST.V5_CELLS}
        c9o, so = c129_h(OLD, L)
        c9n, sn = c129_h(NEW, L)
        keys = ('v5', 'A', 'add_cpu', 'ICE_add', 'GL_add', 'e1', 'c128')
        old_terms = dict({k: to[k] for k in keys}, c129=c9o)
        strict_terms = dict({k: tn[k] for k in keys}, c129=c9n)
        v2_terms = dict(strict_terms, e1=e1_v2, v5=tn['v5'] - sum(v5_save.values()))
        T_old, T_st, T_v2 = sum(old_terms.values()), sum(strict_terms.values()), sum(v2_terms.values())
        out['lanes'][L] = dict(T_old_strict=round(T_old, 3), T_strict=round(T_st, 3), T_v2=round(T_v2, 3), T_v2_plus_web_gap=round(T_v2 + WEB_GAP_H, 3),
                               terms_old={k: round(v, 3) for k, v in old_terms.items()}, terms_strict={k: round(v, 3) for k, v in strict_terms.items()},
                               terms_v2={k: round(v, 3) for k, v in v2_terms.items()}, v5_save_h={k: round(v, 3) for k, v in v5_save.items()},
                               v5_cells_local={k: dict(old=co[vo[k]], new=cn[vn[k]]) for k in ST.V5_CELLS},
                               e1_local=dict(cell=e1_s, pool=pool_s, loop=round(loop_s, 1), eff=pf['eff'], n_tasks=pf['n_tasks'], old_cell=to['local']['e1']),
                               secs_c129=dict(old=so, new=sn), total_local=(round(sum(co.values()), 1), round(sum(cn.values()), 1)))
    lv = out['lanes']
    out['T_max'] = dict(v2=max(v['T_v2'] for v in lv.values()), strict=max(v['T_strict'] for v in lv.values()),
                        v2_plus_web_gap=max(v['T_v2_plus_web_gap'] for v in lv.values()), argmax_v2=max(lv, key=lambda L: lv[L]['T_v2']),
                        old_strict=max(v['T_old_strict'] for v in lv.values()))
    out['within_line'] = dict(v2=out['T_max']['v2'] <= LINE_H, strict=out['T_max']['strict'] <= LINE_H,
                              v2_plus_web_gap=out['T_max']['v2_plus_web_gap'] <= LINE_H)
    json.dump(out, open(EV / 't_smoke.json', 'w'), indent=1, ensure_ascii=False)
    print('[p129 T]', json.dumps(dict(T_max=out['T_max'], within=out['within_line']), ensure_ascii=False))
    for L, v in lv.items():
        print(L, 'old', v['T_old_strict'], 'strict', v['T_strict'], 'v2', v['T_v2'], 'terms_v2', v['terms_v2'], 'v5_save', v['v5_save_h'])
    return 0


if __name__ == '__main__':
    sys.exit(main())
