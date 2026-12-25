"""PROP-131 段 0 の後の見込みの登録し直し ([[reregister-forecast-between-stages]])。§3 の線は変えない。

p131-t0 の t_terms.json (PROP-128 W4 の項、手元の秒) と、p131-i0 の lane ごとの実測 (全 SMILES の 1 本ずつの秒・並列の実効・
nb35/nb37/nb49・nb50 の memo の当たり) から、案 1′ (M1 + M2 + M4) の T を strict と規則 v2 (p131-rule) で計算し直す。
  - 負荷の補正: i0 の bench の標本 (p131_t0 と同じ 400 本) の秒 / bench.json の秒 = c。全 SMILES の秒の和を c で割って bench の尺度に揃える
  - e1 (nb22): 先回し = std (主) + 重原子数 (主) + (score_key(std) の重複なし + canonicalize(集合)) / 並列の実効、loop = 今の e1 − 今の key の秒
  - 足し (nb49・nb50 = add_cpu の項): metric key の秒のうち memo が当たる分を引く (k_cpu)
  - v5 の項 (v2 だけ): nb35 は memo の当たりの秒、nb37 は 30 分子の抜き取り (新 = 旧 × 30 / n_fuse_mol)、nb17 は段 1 で数える (0 = 上側)
    nb50 は add_cpu の項に入るので v5 からは引かない (二重に数えない、rules_amend1.json)
出力: experiments/evidence/p131-i0/reforecast.json
usage: scripts/run_limited.sh --cores 1 .venv/bin/python scripts/p131_reforecast.py
"""
import json
from pathlib import Path

WT = Path(__file__).resolve().parent.parent
EV0 = WT / 'experiments/evidence/p131-t0'
EV = WT / 'experiments/evidence/p131-i0'
SM = (WT / 'data').resolve() / 'processed/p128/smoke'
LANES = ['e180_400', 'jnp_c1', 'rest_0', 'rest_1', 'rest_2']
K_E1, K_CPU, K_TP = 3.222, 1.859, 1.859
N_HID = 400
N27 = 30


def jl(p):
    return json.load(open(p))


def lane(L, T, B, proxy):
    t, b, o = T[L], B[L], jl(EV / f'{L}.json')
    assert o['I0_pass'], ('I0 が通っていない lane で見込みを作らない', L)
    n = int(jl(SM / L / 'kroot/kaggle/working/p125_health.json')['n_te']); sc = N_HID / n
    c_k = o['bench_sample']['score_key_ms'] / b['ms_per_cand']['score_key']
    c_m = o['bench_sample']['mkey_ms'] / b['mkey_ms']
    s = o['secs']
    e1s = float(t['e1']['local_s'])
    key_now = min(0.95 * e1s, s['key_now']['sum_s'] / c_k)
    key_u = s['key_uniq_std']['sum_s'] / c_k
    mk_set = s['mk_set']['sum_s'] / c_m
    eff = o['pool']['eff']
    pool_main = o['std']['secs'] + o['pool'].get('secs_heavy', 0.0)
    pool = pool_main + (key_u + mk_set) / eff
    loop = e1s - key_now
    th = t['terms_h']
    e1_v2 = (pool * K_TP + loop * K_E1) * sc / 3600
    e1_st = (pool + loop) * K_E1 * sc / 3600
    r = o['replay'][proxy]
    add_local_now = float(t['add_prep_local_s']) + float(t['secs_c_local'])
    add_save = min(0.95 * add_local_now, (r['nb49_50']['now_s'] - r['nb49_50']['new_s']) / c_m)
    add_new = th['add_cpu'] - add_save * sc * K_CPU / 3600
    per = t['v5_local_s_per_hidden_h'] / 3600          # 手元の v5 の 1 秒 → hidden の h
    c25, c27 = float(t['v5_mix_cells']['25']), float(t['v5_mix_cells']['27'])
    m = r['memo']
    save35 = sum((m[f]['now_s'].get('nb35', 0.0) - m[f]['new_s'].get('nb35', 0.0)) / (c_k if f == 'score_key' else c_m) for f in m)
    save35 = min(0.95 * c25, save35)
    n37 = int(r['nb37']['P59_H']['n_fuse_mol'])
    new37 = c27 * min(1.0, N27 / max(n37, 1))
    save37 = c27 - new37
    base = t['T_h'] - th['e1'] - th['add_cpu']
    T_st = base + e1_st + add_new
    T_v2 = base + e1_v2 + add_new - (save35 + save37) * per
    return dict(T_now=t['T_h'], T_strict=round(T_st, 3), T_v2=round(T_v2, 3),
                e1_h=dict(now=th['e1'], v2=round(e1_v2, 3), strict=round(e1_st, 3)),
                add_cpu_h=dict(now=th['add_cpu'], new=round(add_new, 3)),
                v5_save_h=dict(nb35=round(save35 * per, 3), nb37=round(save37 * per, 3)),
                local_s=dict(e1=e1s, key_now=round(key_now, 1), key_uniq_std=round(key_u, 1), mk_set=round(mk_set, 1), pool_main=round(pool_main, 1),
                             pool=round(pool, 1), loop=round(loop, 1), add_save=round(add_save, 1), nb35_obs=c25, nb35_save=round(save35, 1),
                             nb37_obs=c27, nb37_new=round(new37, 1)),
                eff=eff, calib=dict(c_k=round(c_k, 3), c_m=round(c_m, 3)), key_frac_e1=round(key_now / e1s, 3),
                hit=dict(nb35={f: m[f]['stats'].get('nb35') for f in m}, nb37={f: m[f]['stats'].get('nb37') for f in m},
                         nb49_50=r['nb49_50']['hit_frac']))


def main():
    T, B = jl(EV0 / 't_terms.json'), jl(EV0 / 'bench.json')
    F0 = jl(EV0 / 'forecast.json')
    out = {}
    for proxy in ('pre68', 'base'):
        out[proxy] = {L: lane(L, T, B, proxy) for L in LANES}
        out[proxy]['_max'] = dict(T_v2=max(out[proxy][L]['T_v2'] for L in LANES), T_strict=max(out[proxy][L]['T_strict'] for L in LANES),
                                  argmax_v2=max(LANES, key=lambda L: out[proxy][L]['T_v2']))
    out['registered'] = dict(T_max_v2=F0['jnp_c1']['S2_v2']['0.25'], T_max_v2_range=[F0['jnp_c1']['S2_v2']['0.5'], F0['jnp_c1']['S2_v2']['0.0']],
                             T_max_strict=F0['jnp_c1']['S2_strict'])
    out['_note'] = ('pre68 = nb35/nb37 の v の代理を fuse2 の後の list (当たりの上側)、base = lists_c12 の BASE の上位 25 (下側)。'
                    'nb17 の memo の当たりは 0 (段 1 で数える、上側の余地)。nb50 は add_cpu の項で数え v5 からは引かない')
    EV.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(EV / 'reforecast.json', 'w'), indent=1, ensure_ascii=False)
    for p in ('pre68', 'base'):
        print(p, out[p]['_max'])
        for L in LANES:
            print(' ', L, {k: out[p][L][k] for k in ('T_now', 'T_strict', 'T_v2', 'e1_h', 'add_cpu_h', 'v5_save_h', 'eff', 'calib', 'key_frac_e1')})
    print('registered', out['registered'])


if __name__ == '__main__':
    main()
