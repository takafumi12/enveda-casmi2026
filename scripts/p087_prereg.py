"""PROP-087 prereg: 判定の規則・seed・二項の表を experiments/evidence/p087-prereg/rules.json に固定し、sha256 を出す。

p087_sets.py の後に回す (sets_summary.json の件数を assert し、その sha256 も rules に入れる)。
結果 (段 0 以降) を見る前に回し、出力の sha256 を ledger `p087-prereg` に書く。規則を変えるときは新しい版として別に登録する。
usage: scripts/run_limited.sh --cores 1 .venv/bin/python scripts/p087_prereg.py
"""
import hashlib, json, os
from scipy.stats import binom

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
EVD = os.path.join(ROOT, 'experiments/evidence/p087-prereg')


def sha(path):
    return hashlib.sha256(open(path, 'rb').read()).hexdigest()


def main():
    sp = os.path.join(EVD, 'sets_summary.json')
    ss = json.load(open(sp))
    n = {k: ss['sets'][k]['n'] for k in ('A', 'Aprime', 'C', 'B')}
    assert n == dict(A=249, Aprime=13, C=408, B=24), n
    nA = n['A']
    k_close = 12      # h(a) < 5% ⇔ 249 中 12 件以下
    k_open = 13       # h(b) ≥ 5% ⇔ 13 件以上
    assert k_close / nA < 0.05 <= (k_close + 1) / nA and k_open / nA >= 0.05 > (k_open - 1) / nA
    k_c = 9           # C の h(a) ≥ 2% ⇔ 408 中 9 件以上 (8.16 → 9)
    assert (k_c - 1) / n['C'] < 0.02 <= k_c / n['C']
    power = dict(
        close_by_true_ha={p: round(float(binom.cdf(k_close, nA, p)), 3) for p in (0.003, 0.02, 0.03, 0.05, 0.074, 0.10, 0.15)},
        open1_by_true_ha_x0675={p: round(float(binom.sf(k_open - 1, nA, 0.675 * p)), 3) for p in (0.003, 0.02, 0.03, 0.05, 0.074, 0.10, 0.15)},
        open1_by_true_hb={p: round(float(binom.sf(k_open - 1, nA, p)), 3) for p in (0.03, 0.05, 0.065, 0.10)},
        c_line_by_true={p: round(float(binom.sf(k_c - 1, n['C'], p)), 3) for p in (0.01, 0.02, 0.05)},
        p0_diff_note='P0 の本物 − 並べ替え ≥ 10/200 (5 点) は件数の差で読む (点推定)',
    )
    rules = dict(
        prop='PROP-087', version=1, fixed_before='段 0 の推論 (DualLGD の資産の取得前)',
        sets_summary_sha256=sha(sp), sets=n, seeds=dict(selection=0, shuffle=0, generation='0 + 分子の通し番号 (torch・numpy・random)'),
        inference=dict(ckpt='DualLGD の MSG fine-tune 版 (tarball の中身は段 0 で列挙)', batch=1, samples_per_spectrum_formula=100,
                       steps_main='repo の評価 config の既定 (段 0 で値を記録)', steps_fast=10,
                       subformula='MIST の assign_subformulae (repo 同梱版) で、与える式ごとに作り直す。mass-diff-thresh は repo の MSG 前処理と同じ',
                       ranking='100 本 (式 (b) は 3 式 × 100) を casmi.metric の key で束ね、出た回数の降順。同数は最初に出た順 (式 (b) は式の順位の高い方)',
                       invalid='有効な分子 0 本の spectrum・語彙外・大きさの上限外は「外れ」として分母に残す (除いた値も併記)。有効 0 本が全体の 10% を超えたら止める'),
        stage0=dict(
            identity=dict(sets='P0 の 200 本 (P0_order.parquet の先頭から、repo の test split にあるもの)',
                          conditions=['subformula の注釈が peak の 99% 以上で一致 (repo の前処理 vs 自前)',
                                      '同じ spectrum の encoder の出力の cosine ≥ 0.999',
                                      '|h_repo − h_wrap| ≤ 0.03 (hit@1) かつ 分子ごとの hit@10 の一致 ≥ 0.90'],
                          fail='段 1 に進まない。直す、直せなければ verdict invalid'),
            shuffle=dict(rule='P0 の 200 本に、p087_sets.derangement(keys, seed=0) で別 key の分子の spectrum を割り当て、式は自分の正解の式',
                         close_if='h(P0 本物) − h(P0 並べ替え) < 10/200 (5 点) → 閉じる (段 1 に進まない)'),
            describe=['P0 の絶対値 (論文 23.9%)', 'P0 batch 16 − batch 1', 'P1 (MSG train 100) − P0', '条件づけの経路 (FP か埋め込みか)、FP なら Tc (40 分子)']),
        stage1=dict(set='A (249)', formula='a', close_if=f'hit@1 ≤ {k_close} 件 (h(a) < 5%) → done-rejected (closed-at-gate0)、段 2 を回さない'),
        stage2=dict(open_if_all=[f'A 式 (b) 500 step の hit@1 ≥ {k_open} 件',
                                 f'A 式 (b) 10 step の hit@1 ≥ {k_open} 件',
                                 'A の MSG train への最大 Tc < 0.7 の層 (起案時 208 分子) で h(b) ≥ 0.05 (層が 30 分子未満なら記述)',
                                 'A 式 (a) の本物 − 並べ替え ≥ h(a) の半分 (件数で)',
                                 f'C 式 (a) の hit@1 ≥ {k_c} 件 (≥ 2%)。C から decoder の事前学習の構造を key で除けない場合 (leak: unknown) はこの条件を外す'],
                    hold_types={'式推定が律速': 'h(a) ≥ 5% ∧ h(b) 500 step < 5%',
                                '速さが律速': 'h(b) 500 step ≥ 5% ∧ 10 step < 5%',
                                '記憶・装置が律速': '遠い層・C・並べ替えとの差のどれかで落ちる'},
                    hold_action='提出の PROP を起こさず、型を名指しして閉じる'),
        reading='件数 (点推定) を線と比べる。Clopper-Pearson 95% CI は併記のみ。identity は casmi.metric の key',
        power=power,
    )
    rp = os.path.join(EVD, 'rules.json')
    json.dump(rules, open(rp, 'w'), indent=1, ensure_ascii=False)
    print(json.dumps(power, ensure_ascii=False))
    print('rules.json sha256', sha(rp))
    print('sets_summary.json sha256', sha(sp))


if __name__ == '__main__':
    main()
