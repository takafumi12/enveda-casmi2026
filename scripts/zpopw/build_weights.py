"""ZPOPW の重みの表を作る (評価プロトコル §4.0.4、casmi.zpopw)。CPU 1 分。

  入力: data/processed/p136/feat_r/ev1.parquet (pop・y)・data/processed/p134/a_out/ev1.parquet (源の旗)・EV1 の分子と層 (遠い帯の表)
  出力: data/processed/zpopw/ev1_w.parquet (分子ごと、git 外) / experiments/evidence/zpopw/weights.json (帯ごとの集計・sha、分子 id を含めない)
  試作 (zero-base-2026-11-13 §2.3) の有効標本数 C2a 230・C2b 265 と分子数 539・445 を assert で確かめる
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/zpopw/build_weights.py [--force]
"""
import argparse, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from casmi import farband as FB  # noqa: E402
from casmi import zpopw as ZP  # noqa: E402

EVD = os.path.join(ROOT, 'experiments/evidence/zpopw')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--force', action='store_true')
    g = ap.parse_args()
    out = ZP.W_PATH
    assert g.force or not os.path.exists(out), f'既に在る: {out} (作り直すなら --force、sha が変わったら SHA_W と §4.0.4 も)'
    ev1 = FB.load_tc().reset_index()[['molecule_id', 'layer']]
    T, S = ZP.build_table(ev1)
    L = S['layers']
    assert (L['C2a']['n_reweighted'], L['C2b']['n_reweighted']) == (539, 445), {c: L[c]['n_reweighted'] for c in L}
    assert round(L['C2a']['ess_reweighted']) == 230 and round(L['C2b']['ess_reweighted']) == 265, {c: L[c]['ess_reweighted'] for c in L}
    os.makedirs(os.path.dirname(out), exist_ok=True); os.makedirs(EVD, exist_ok=True)
    T.to_parquet(out, index=False)
    T2 = ZP.load_w(sha=S['sha256']).reset_index()
    assert ZP.table_sha(T2) == S['sha256']
    S.update(id='zpopw-weights', path='data/processed/zpopw/ev1_w.parquet (git 外、分子ごと)',
             inputs=dict(feat=os.path.relpath(ZP.FEAT_PATH, ZP.DATA), a_out=os.path.relpath(ZP.AOUT_PATH, ZP.DATA), ev1='p138/farband_ev1.parquet (molecule_id・layer)'),
             definition='正解の pop = 分子の正解の候補 (feat_r の y = 1) の pop の最大。目標 C2a = feat_r の誤候補のうち f_coco=1 ∧ f_train=0 ∧ f_lib=0 の pop、'
                        'C2b = 誤候補のうち f_pconly=1 の pop。帯ごとの w = 目標の割合 / EV1 の割合 を層の中で平均 1 に直す (12 桁に丸め)。'
                        '正解の pop が無い分子と C1 は w = 1',
             kinds={k: int(v) for k, v in T.kind.value_counts().items()},
             sha_pinned=ZP.SHA_W, sha_matches_pinned=bool(S['sha256'] == ZP.SHA_W))
    json.dump(S, open(os.path.join(EVD, 'weights.json'), 'w'), ensure_ascii=False, indent=1)
    for c in ('C2a', 'C2b'):
        x = L[c]
        print(f"{c}: n {x['n']}・重み直し {x['n_reweighted']}・pop 無し {x['n_no_tpop']}・有効 {x['ess_reweighted']:.1f} (層 {x['ess_layer']:.1f})・"
              f"w {x['w_min']:.3f}〜{x['w_max']:.3f}")
        for b in x['bands']:
            print(f"   {b['band']:>12}: EV1 {b['ev1_share']:.3f} ({b['n_ev1']})・目標 {b['target_share']:.3f}・w {b['w']}")
    print('sha256', S['sha256'], '固定と一致' if S['sha256'] == ZP.SHA_W else '固定と違う → casmi.zpopw.SHA_W を替える')


if __name__ == '__main__':
    main()
