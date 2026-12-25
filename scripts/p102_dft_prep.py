#!/usr/bin/env python3
"""PROP-102 段 2 の準備: 自前の D (DreaMS の ssl ckpt を J ∪ H 抜きで fine-tune) の学習用 work dir と除外の表 (.venv、CPU 数分)。

- work dir: Ahmed の casmi.traindata.Data が読む `work/` (spec_*・spec_meta・train_structs・pool_meta・pool_fp・fp_bits) を、
  NB の実行で作った work (p102 c1 own_d_q の kroot、全 train の library) へのリンクで作る。fp_bits は v2-pool の 10,226 bit
  (= fe_D の nbits、bit の空間を fe_D に合わせる)
- split.parquet: sid ごとの fold。metric key (p100 train_mkeys = casmi.metric の key) が J (split_v2 fold J) ∪ H (p096 h_set) の
  構造は 'hold' (学習から除く)。Q の学習 (p096_q_chain → p008 --exclude-keys h_set --drop-j-keys) と同じ除き方
- pool_excl.npy: decoy の pool から除く行 (pool_meta の key が J ∪ H の metric key)。Q と同じく decoy にも使わない
- 記述: MB116・E180 400・J-np の正解の key が学習に残る数 (J-np は J に含まれ 0 を assert。MB116・E180 は Q と同じく除かない)
出力: data/processed/p102/dft/{work/, prep.json}
PROP-134 (--roles): 測る版 up1。除く構造 = roles_v1 の excl_keys (J は戻す)、decoy の pool からも excl_keys を除き、
  行の単位の除外 (spectra.excl != '') を row_excl.npy (work の spec_meta の行ごと) に書く (p102_dft.py が学習の行から外す)。
  work の spec_meta = train の行から enveda-np-examples の library を除いた並び (2,538,424 行、precursor・adduct・peak 数で照合済み)。
  出力の dir は P103_DFT_OUT (既定 processed/p134/dft_up1)、pool は P103_DFT_POOL (dft_v1 と同じ assets_v1 の v2-pool)
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
SRC_WORK = os.path.join(MAIN, 'processed/p102/c1/own_d_q/kroot/kaggle/working/work')
OUT = os.path.join(MAIN, 'processed/p102/dft')
LINKS = ['spec_it.npy', 'spec_mz.npy', 'spec_off.npy', 'spec_meta.parquet', 'train_structs.parquet', 'pool_meta.parquet',
         'pool_fp.npy', 'fp_bits.npy']


def main():
    global OUT, SRC_WORK
    full = '--full' in sys.argv
    roles = '--roles' in sys.argv
    assert not (full and roles)
    if roles:
        OUT = os.path.join(MAIN, 'processed/p134/dft_up1')  # PROP-102 段 4: 提出版 = 全 train (hold なし)。work は visible の smoke (np-examples の行も持つ全 train)
    if full:
        OUT = os.path.join(MAIN, 'processed/p102/dft_full')
        SRC_WORK = os.path.join(MAIN, 'processed/p102/psmoke_v2/visible/kroot/kaggle/working/work')
    # PROP-103 段 2 (I13): P103_DFT_OUT = 出力の dir、P103_DFT_POOL = pool の 4 本 (pool_meta・pool_fp・fp_bits・train_structs) の dir
    # (資産の木 assets_v1 の casmi26-v2-pool = 自前の pool_v1)。spectrum (spec_*) は SRC_WORK のまま。既定は不変
    OUT = os.environ.get('P103_DFT_OUT', OUT)
    pdir = os.environ.get('P103_DFT_POOL')
    PFILES = ('train_structs.parquet', 'pool_meta.parquet', 'pool_fp.npy', 'fp_bits.npy')
    wd = os.path.join(OUT, 'work')
    os.makedirs(wd, exist_ok=True)
    for f in LINKS:
        src = os.path.realpath(os.path.join(pdir if (pdir and f in PFILES) else SRC_WORK, f))
        assert os.path.getsize(src) > 0, src
        dst = os.path.join(wd, f)
        if os.path.lexists(dst):
            os.remove(dst)
        os.symlink(src, dst)
    st = pd.read_parquet(os.path.join(wd, 'train_structs.parquet'), columns=['sid', 'key'])
    mk = pd.read_parquet(os.path.join(MAIN, 'processed/p100/train_mkeys.parquet'))
    assert len(mk) == len(st) and (mk['sid'].to_numpy() == st['sid'].to_numpy()).all(), 'train_mkeys と train_structs の sid がずれる'
    g = pd.read_parquet(os.path.join(MAIN, 'processed/splits/split_v2/groups.parquet'), columns=['metric_key', 'fold'])
    J = set(g.loc[g['fold'] == 'J', 'metric_key'])
    H = set(pd.read_parquet(os.path.join(MAIN, 'processed/p096/h_set.parquet'), columns=['metric_key'])['metric_key'])
    assert len(J) > 3000 and len(H) > 1900, (len(J), len(H))  # h_set は 2,000 行・1,993 key
    X = set() if full else (J | H)
    if roles:  # PROP-134 up1: 除く構造は excl_keys だけ (J ∪ H の固定の除外を置き換える)
        X = set(pd.read_parquet(os.path.join(MAIN, 'processed/splits/roles_v1/excl_keys.parquet')).key)
        assert len(X) > 10000, len(X)
    hold = mk['mkey'].isin(X).to_numpy()
    split = pd.DataFrame({'sid': st['sid'].to_numpy(), 'fold': np.where(hold, 'hold', 'train')})
    split.to_parquet(os.path.join(wd, 'split.parquet'))
    pool = pd.read_parquet(os.path.join(wd, 'pool_meta.parquet'), columns=['key'])
    pex = pool['key'].isin(X).to_numpy()
    np.save(os.path.join(OUT, 'pool_excl.npy'), pex)
    meta = pd.read_parquet(os.path.join(wd, 'spec_meta.parquet'), columns=['sid', 'precursor_mz', 'adduct'])
    sp_hold = hold[meta['sid'].to_numpy()]
    n_row_excl = 0
    if roles:  # 行の単位の除外: work の spec の行 → train の行 (np-examples の library を除いた train の並び)
        tm = pd.read_parquet(os.path.join(MAIN, 'processed/train_meta.parquet'), columns=['row', 'ingest_lib', 'precursor_mz', 'adduct'])
        tw = tm[tm['ingest_lib'] != 'enveda-np-examples'].reset_index(drop=True)
        assert len(tw) == len(meta) and np.allclose(tw['precursor_mz'].to_numpy(), meta['precursor_mz'].to_numpy(), atol=1e-4) \
            and (tw['adduct'].to_numpy() == meta['adduct'].to_numpy()).all(), 'work の spec_meta と train の行の対応がずれる'
        sp = pd.read_parquet(os.path.join(MAIN, 'processed/splits/roles_v1/spectra.parquet'), columns=['row', 'excl'])
        er = set(sp.loc[sp['excl'].fillna('') != '', 'row'])
        rx = tw['row'].isin(er).to_numpy()
        np.save(os.path.join(OUT, 'row_excl.npy'), rx)
        np.save(os.path.join(OUT, 'work_train_row.npy'), tw['row'].to_numpy(np.int64))
        n_row_excl = int(rx.sum())
        # np-examples の library の行は work に無い (外さない行のうち work に無い数を記録)
        npx = tm[(tm['ingest_lib'] == 'enveda-np-examples') & ~tm['row'].isin(er)]
        print(f'[up1] 行の除外 {n_row_excl:,} 本 (台帳 {len(er):,} 本、np-examples の library で外さないが work に無い行 {len(npx)})', flush=True)
    # 記述: 読む panel の正解の key が学習に残る数
    trk = set(mk.loc[~hold, 'mkey'])
    pan = {}
    for name, p in [('mb116', 'processed/p033/panels/mb116/truth.parquet'), ('e180_400', 'processed/p033/panels/e180_400/truth.parquet')]:
        t = pd.read_parquet(os.path.join(MAIN, p))
        pan[name] = {'n': int(len(t)), 'in_train_after_excl': int(t['key'].isin(trk).sum())}
    jnp = g.loc[g['fold'] == 'J', 'metric_key']
    if full:
        assert hold.sum() == 0 and pex.sum() == 0
    elif roles:
        assert not (X & trk), 'excl_keys が学習に残る'
    else:
        assert not set(jnp) & trk, 'J の key が学習に残る'
    rep = {'n_struct': int(len(st)), 'n_struct_hold': int(hold.sum()), 'n_spec': int(len(meta)), 'n_spec_hold': int(sp_hold.sum()),
           'n_pool': int(len(pool)), 'n_pool_excl': int(pex.sum()), 'J_keys': len(J), 'H_keys': len(H),
           'J_keys_in_train_structs': int(mk['mkey'].isin(J).sum()), 'H_keys_in_train_structs': int(mk['mkey'].isin(H).sum()),
           'panel_truth_in_train': pan, 'roles': roles, 'n_row_excl': n_row_excl, 'src_work': SRC_WORK, 'pool_dir': pdir,
           'links': {f: os.path.realpath(os.path.join(wd, f)) for f in LINKS}}
    json.dump(rep, open(os.path.join(OUT, 'prep.json'), 'w'), indent=1)
    print(json.dumps(rep, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    sys.exit(main())
