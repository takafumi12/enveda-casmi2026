# CASMI26: training code for the ahmedberatozer model files

This package records how every model file in our public Kaggle datasets that the CASMI26 notebooks load was produced. For
each file it gives the training script, the exact arguments, the split code, the inputs and the training logs. It covers the
datasets `casmi26-v3-models`, `casmi26-v4b-models` and `casmi26-fpnet-full1`.

It answers the host's reproducibility rule (discussions 745841 / 745072): a weight may be used only if the code that trained
it and the permitted data (competition `train.parquet`, COCONUT, ...) are public. Nobody needs to retrain anything.

**Licence:** MIT ([LICENSE](LICENSE)). `dreams_model.py` is a PyTorch port of DreaMS (MIT, (c) 2024 Roman Bushuiev). See
[THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt).

## 1. Model files and their training code

| # | Published file | Producer in this package | Training log |
|---|---|---|---|
| 1 | `casmi26-v4b-models/fe_D.pt` (DreamsFP, a DreaMS fine-tune) | `dreams_ft/review_fixes/train_dreams_fp.py`, then `dreams_ft/extract_step20k_ema.py` | `dreams_ft/logs/pilot_d1.txt`, `pilot_d1_summary.json`, `dreams_ft/runs.jsonl` line 10, `dreams_ft/s2_eval/` |
| 2 | FPNet A: `casmi26-v3-models/fpnet_0.pt` = `casmi26-v4b-models/fe_A.pt` = `casmi26-v4b-models/fpnet_0.pt` | `scripts/06_train_fpnet.py` | `logs/log_train_a.txt` |
| 3 | FPNet B: `casmi26-v3-models/fpnet_1.pt` = `casmi26-v4b-models/fe_B.pt` | `scripts/06_train_fpnet.py` | `logs/log_train_b.txt` |
| 4 | `casmi26-fpnet-full1/fpnet_full1.pt` | `scripts/06_train_fpnet.py` | `logs/log_train_full1.txt` |
| 5 | `casmi26-v4b-models/ranker_v4b.pkl` (4 LightGBM lambdarank boosters) | `fe_v4/simulate_v1ctx.py`, then `fe_v4/build_feats.py`, then `fe_v4/train_v4_ranker.py` | `v1fe_sim1x/log_*.txt`, `fe_v4/build_sim1x_loop*.log`, `fe_v4/eval_sim1x.log`, `fe_v4/ranker_v4b.json` |
| 6 | `casmi26-v4b-models/code/fe_v4/res/derivation/prior_tables.pkl` | `class3_v2/priors_build.py` (copied by `fe_v4/res_derivation.py`) | `class3_v2/priors_build.log`, `class3_v2/priors_tables.log`, `fe_v4/res_derivation.log` |
| 7 | `casmi26-v4b-models/code/fe_v4/res/fragnet/stageA.npz`, `stageB.txt` | `fe_v4/res_fragnet.py` | `fe_v4/res_fragnet_{rec,countA,featB,fitB}.log` |
| 8 | `casmi26-dreamsfp-d2/dreamsfp_d2.pt` (DreamsFP D2, added 2026-10-19) | `dreams_ft/train_dreams_fp.py` | `dreams_ft/logs/d2_p100_60k.txt`, `d2_p100_60k_summary.json`, `dreams_ft/runs.jsonl` line 11 |

The SHA256 of each file (all re-checked against our local originals):

```
8ae5bee2c978f4f01ea7cfe29b514cd3e9112006ab51aa8b13f20e26e9365362  fe_D.pt
edccf479a2a2e53461a06bc5e1aee4341b22abb32302c4f6d2c45281000d742a  fe_A.pt = fpnet_0.pt (FPNet A)
6f60a22b3c3b21aa48d47328bb9523bdf07cc004bfb72966e0f9713507c24f2e  fe_B.pt = fpnet_1.pt (FPNet B)
d13a3611e499d7783c4a6fce5b04363eb297dcf70f2d7d00bb66f9ff1f547123  fpnet_full1.pt
6172e926fb2de244f0b9189ed54e1ed8a15e76d166592b724129a4d6a34931da  ranker_v4b.pkl
217905818dd187da47cb458a60aeae2a5f2b0139904b4e320f70e41a9bd74c90  code/fe_v4/res/derivation/prior_tables.pkl
3a501ecbfae647d86d7fda87605eda2d573475201b2482ca02a130aa2a3d7a68  code/fe_v4/res/fragnet/stageA.npz
6916c25c6f32fdea4a20f5c0b4b5cf45a3f6bbbfa625552195a7909e8ae8685b  code/fe_v4/res/fragnet/stageB.txt
262c68612841fbb17e3025c6dc38fcd0d3ee323134200ea609841bac61d7cec6  dreamsfp_d2.pt (casmi26-dreamsfp-d2)
```

`casmi26-v4b-models/MANIFEST.json` lists the SHA256 of every file in that dataset, and the notebooks check those hashes
before they run. `casmi26-v3-models/ranker_0.pkl` is not loaded: the notebooks only use it to find the folder that holds
`fpnet_0.pt` and `fpnet_1.pt`. The GLACIER and ICEBERG checkpoints (`casmi26-glacier`, `casmi26-iceberg`) are the
official ms-pred checkpoints (MIT); we did not train them.

## 2. Commands

Run every command from the repository root, with the layout restored as in section 4. Wherever a launch command was not
saved to a script or log, it is marked *reconstructed* and was rebuilt from recorded arguments.

### 2.1 FPNet A, B and full1 (`scripts/06_train_fpnet.py`)

The training loop is in `scripts/06_train_fpnet.py`. The data sampler, augmentation and validation metric are in
`casmi/traindata.py`; the model and checkpoint format are in `casmi/fpnet.py`.

**Default recipe (all three runs):**
- 40,000 steps, batch 256.
- AdamW: lr 3e-4, weight decay 0.05, betas (0.9, 0.98).
- Schedule: linear warm-up over 2,000 steps, then cosine down to 2 % of lr.
- Gradient clip 1.0, bf16 autocast.
- Model: d 512, 8 layers, 8 heads.
- Loss: BCE + 1.0 x candidate cross-entropy (K = 63 negatives from the +-10 ppm mass window) + 0.1 x element MSE.
- merge_p 0.5, EMA 0.999.
- Holdout: folds np, nplib, syn, plusk, twin.

The saved file is the EMA weights at the best validation step, where the score is 0.5 np + 0.5 np-merged.

```
# A (command from the script docstring; all other arguments at their defaults, seed 7). Best step 38,000.
python scripts/06_train_fpnet.py --steps 40000 --out work/fpnet_a.pt
# B: same recipe, different seed (not recorded; B's step-0 batch statistics differ from A's, so it was not 7). Best step 40,000.
python scripts/06_train_fpnet.py --steps 40000 --seed <not recorded> --out work/fpnet_b.pt
# full1 (reconstructed): every fold in training, enveda-np-examples included, one validation at the end.
python scripts/06_train_fpnet.py --steps 40000 --holdout "" --val_every 40000 --out work/fpnet_full1.pt
```

**full1 evidence:**
- Its log shows 2,539,608 training spectra, against 2,409,534 with the default holdout. Any `--holdout` value that names
  no fold gives this.
- The log has a single VAL line, at step 40,000.
- Its validation numbers come from structures it trained on, so they are not a generalisation estimate.
- The seed was not recorded.

### 2.2 DreamsFP (fe_D.pt)

**Training (reconstructed).** Arguments come from `dreams_ft/runs.jsonl` line 10 and the `args` saved in
`logs/pilot_d1_summary.json` and inside fe_D.pt. The run used the `review_fixes/` copy of the trainer
(`s2_eval/prereg_trackD.json`). The top-level `dreams_ft/train_dreams_fp.py` differs only in the kill-rule check, and that
rule did not fire in this run.

```
python work/analysis/dreams_ft/review_fixes/train_dreams_fp.py --name pilot_d1 --steps 20000 --bs 128 --n_peaks 60 \
       --grad_ckpt --attn_bf16 --save_every 4000 --final_eval --mem_cap_gb 9
```

**Defaults in effect:**
- seed 11.
- lr: backbone 3e-5, head and conditioning 3e-4; warm-up 1,000.
- EMA 0.999, K 63, `neg_arm control` (holdout-clean negatives).
- val_every 2,000; kill rule at step 10,000 if np-dev < 0.53. np-dev was 0.5945, so the run continued.
- Positives come from train-fold structures only. The holdout folds np, nplib, syn, plusk, twin never supply positives,
  negatives or decoys.

**Environment:** RTX 5090 Laptop GPU, torch 2.14.0+cu130, CUDA 13.0.

**Base weights:** the official DreaMS self-supervised checkpoint `data/external/dreams/ssl_model.ckpt` (Bushuiev et al.,
Nat Biotechnol 2025).
- Sources: Zenodo record 10997887 (CC BY 4.0) and Hugging Face `roman-bushuiev/DreaMS` (MIT). Code at
  github.com/pluskal-lab/DreaMS (MIT).
- 1,392,710,212 bytes; sha256 4b73da583a4b4e4abef4bb3ab496dc12f716ed484ea0e4066ad45d6952856fef; step 71,500.
- Size and MD5 match the Zenodo listing.

**Which weights were published.** fe_D.pt is not the trainer's "best" file: `ckpt/pilot_d1.pt` holds the EMA at step
18,000. fe_D.pt is the EMA at the final step 20,000, taken from `ckpt/pilot_d1_last.pt` and re-wrapped in the
`save_dreams_fp` format with `val = None`. That step was done interactively on 2026-09-23. `dreams_ft/extract_step20k_ema.py`
writes the same operation down; `--check` compares every tensor with the published file.

```
python work/analysis/dreams_ft/extract_step20k_ema.py --run_dir work/analysis/dreams_ft --name pilot_d1 \
       --out work/analysis/dreams_ft/s2/pilot_d1_step20k_ema.pt --check <casmi26-v4b-models/fe_D.pt>
```

**Validation and final evaluation** use `fpnet_v2/np_split.parquet` and `fpnet_v2/evalq.parquet`, which are included. They
are made by `fpnet_v2/np_split.py` and `fpnet_v2/evalsets.py`, with helpers in `fpnet_v2/v2lib.py`. `dreams_ft/s2_eval/`
holds the evaluation of this exact file: `check_D20k.log`, `D20k_eval_info.json` (with the SHA256 above),
`D20k_report.txt` and `D20k_decision.json`.

### 2.2b DreamsFP D2 (casmi26-dreamsfp-d2/dreamsfp_d2.pt)

Same trainer and data as fe_D, run with different arguments. They are recorded in `dreams_ft/runs.jsonl` line 11 and in the summary json. The run was resumed in segments of at most 420 minutes, and the file is the EMA at the best validation step (np-dev 0.651, np-dev merged 0.702, nplib 0.632).

```
python work/analysis/dreams_ft/train_dreams_fp.py --name d2_p100_60k --steps 60000 --bs 128 --n_peaks 100 --seed 12 \n       --attn_bf16 --save_every 4000 --resume --final_eval --max_minutes 420 --mem_cap_gb 16
```

Which trainer copy ran (`train_dreams_fp.py` or `review_fixes/`) was not logged. The two differ only in the kill-rule check, which did not fire here.

### 2.3 ranker_v4b.pkl

The ranker is trained on simulated queries; the ranker itself is `engine_v6_casmi/ranker.py`.

**Step 1: simulation.** This runs 6 shards of `simulate_v1ctx.py` with seed 21.
- Folds np, nplib, syn, plusk; regimes c1, c2, c3.
- Engine bank: FPNet A. Model-view features: FPNet A, FPNet B and DreamsFP D (= fe_D).

```
bash work/analysis/fe_v4/launch_sim1x.sh
```

**Step 2: family features.** This runs `build_feats.py --fams ids,derivation,frag2,analog_struct,model_views,fragnet`
with `FE_SIM`, `FE_CTX` and `FE_FEATS` set to `work/analysis/v1fe/sim1x/{rows,ctx,feats}`.

```
bash work/analysis/fe_v4/build_sim1x_loop.sh
```

**Step 3: go decision only.** This produced v1_all5_b3: ALL +0.0120 [+0.0096, +0.0143].

```
bash work/analysis/fe_v4/eval_sim1x.sh
```

**Step 4: training (reconstructed).** The command matches three records: `fe_v4/ranker_v4b.json`, the parameters stored in
the pkl's boosters (4 x 500 trees, seeds 0-3, num_threads 12), and the identical ranker_v4d line in
`fe_v4/after_sim1x_d2.sh`.

```
FE_SIM=work/analysis/v1fe/sim1x/rows FE_CTX=work/analysis/v1fe/sim1x/ctx FE_FEATS=work/analysis/v1fe/sim1x/feats \
python work/analysis/fe_v4/train_v4_ranker.py --no_lock --fams derivation,frag2,analog_struct,model_views,fragnet \
       --only "$(cat work/analysis/fe_v4/v4b_only.txt)" --rounds 500 --lr 0.03 --seeds 0,1,2,3 --threads 12 \
       --out work/analysis/v1fe/ranker_v4b.pkl
```

**Training rows:**
- 15,701 simulated queries, of which 11,086 groups have the truth in the candidate list.
- 1,204,705 rows and 160 features: 94 v1 base features plus the 66 family features in `fe_v4/v4b_only.txt`.

**How queries are drawn:**
- They cover every structure in folds np, nplib, syn and plusk (5,350 structures), with a per-structure RNG seeded on
  (21, sid).
- c1 hides the query library's spectra. c2 hides all of the structure's spectra. c3 also removes the truth from the pool.

The final fit uses every group; cross-validation exists only in `fe_v4/evalfe.py`.

**Helpers:**
- `fe_v4/ctxlib.py`, which puts `engine_v6/code` on the path.
- `fe_v4/v1engine.py`, `fe_v4/hooks_v1.py`, `fe_v4/fams/*.py`.
- `v1fe_code_casmi/`, the v1 engine code, byte-identical to `casmi26-v4b-models/code/casmi`.

### 2.4 prior_tables.pkl (derivation family)

```
python work/analysis/class3_v2/priors_build.py build 30000
python work/analysis/class3_v2/priors_build.py tables
python work/analysis/fe_v4/res_derivation.py     # md5-checked copy into fe_v4/res/derivation + parity_fixture.pkl
```

- Parents: 30,000 COCONUT entries from `work/pool_meta.parquet` (src 2/3, 5-80 heavy atoms), drawn with
  `sample(30000, random_state=2026)`.
- Products: `casmi/derive.py`, 71 transforms, using `class3_v2/priors.py` (heavy-atom filter, MIN_N 20, A 2.0). 6 worker
  processes, RDKit 2026.03.3.
- Holdout structures from `work/split.parquet` are dropped (log: 3,378,874 rows down to 3,378,502).
- The pickle records it was built on 2026-09-23 14:10 with the note "holdout-clean".
- The `priors_build.py` docstring says `build 24000`, but the log shows 30,000 parents.

### 2.5 fragnet stageA.npz / stageB.txt

```
python work/analysis/fe_v4/res_fragnet.py --step rec --procs 4
python work/analysis/fe_v4/res_fragnet.py --step sets --nspec 32000 --seed 0
python work/analysis/fe_v4/res_fragnet.py --step countA --procs 4
python work/analysis/fe_v4/res_fragnet.py --step featB --procs 4
python work/analysis/fe_v4/res_fragnet.py --step fitA       # writes stageA.npz (chains A, H; alpha 80)
python work/analysis/fe_v4/res_fragnet.py --step fitB --procs 4   # writes stageB.txt
```

- `--nspec 32000` must be given. The current default is 30,000, but the decision log at the top of `fe_v4/fams/fragnet.py`
  records parts A 16,144 / B 12,751 / V 3,105, which sum to 32,000.
- `stageB.txt` itself records LightGBM num_threads 4, seed 0, deterministic 1, 300 trees.
- Only train-fold structures are used; holdout keys are never decoys.
- `fe_v4/build_fragnet.log` is not a training log. It is the later feature build that used the trained stage files.

### 2.6 The other data tables in `casmi26-v4b-models/code/fe_v4/res/` (built, not trained)

| Files | Producer | Log |
|---|---|---|
| `analog_struct/{pool,train}_{hash,num,fvec}.npy` | `res_analog_struct.py --step rec` | `res_analog_struct.log` |
| `analog_struct/{pool,train}_{elsmi,coresmi}_{buf,off}.npy` | `res_analog_struct.py --step str` | `res_analog_struct.log` |
| `derivation/parity_fixture.pkl` | `res_derivation.py` | `res_derivation.log` |
| `frag2/pool_cap.npy`, `caps.txt` | `res_frag2.py --step caps` | `res_frag2.log` |
| `frag2/pool_f1_{off,mass}.npy` | `res_frag2.py --step f1 --procs 4` | `res_frag2_f1.log` |
| `fragnet/rec_{ok,aoff,atom,boff,bond}.npy` | `res_fragnet.py --step rec` | `res_fragnet_rec.log` |
| `fragnet/sets.pkl`, `countsA.npz`, `featB.npz` | `res_fragnet.py --step sets / countA / featB` | as in 2.5 |

All of these scripts are in `fe_v4/`. The dataset was packaged by `fe_v4/build_v4v1.py`.

## 3. Data

**Competition data.** `train.parquet` is the only spectral training data. The host has said it may be treated as open
source (discussion 745072).

**Preprocessed training inputs (public):**
- `ahmedberatozer/casmi26-spec-cache`: `spec_{mz,it,off}.npy`, `spec_meta.parquet` and the holdout split
  `split.parquet`. Made by `scripts/03_build_spec_cache.py` and `scripts/04_make_split.py`.
- `ahmedberatozer/casmi26-v2-pool`: `train_structs.parquet`, `pool_meta.parquet`, `pool_fp.npy`, `fp_bits.npy`. Made by
  `scripts/01_build_train_structs.py`, `scripts/02_build_coconut.py` and `scripts/05_build_pool.py`.
- These are byte-identical to the files the models were trained against (re-checked by SHA256 on 2026-10-17). The
  SHA256 list is in `casmi26-spec-cache/docs/README.md`.

**Holdout folds** (`scripts/04_make_split.py`, structure level, rng 2026):
- np: every enveda-np-examples structure.
- nplib: 3,000 NP-library structures.
- syn: 1,500 enveda-180-only structures.
- plusk: 600 pluskal_ms2 structures.
- twin: train structures that share a key with a holdout structure.
- train: everything else.

**Other inputs:**
- COCONUT natural products, CSV lite export 09-2026, used for the candidate pool, decoys and derivation parents.
- The DreaMS SSL checkpoint (section 2.2).

## 4. Package layout and original repository paths

The scripts use repository-relative paths, and several of them set `ROOT = 'C:/Users/omen/Desktop/envedaCasmi'` and
`os.chdir(ROOT)`; point that line at your checkout. To re-run, copy each folder back:

| In this package | Repository path |
|---|---|
| `casmi/` | `src/casmi/` |
| `scripts/` | `scripts/` |
| `dreams_ft/` | `work/analysis/dreams_ft/` (`s2_eval/` = `s2/` and `s2/logs/`) |
| `fpnet_v2/` | `work/analysis/fpnet_v2/` |
| `fe_v4/` | `work/analysis/fe_v4/` |
| `engine_v6_casmi/` | `work/analysis/engine_v6/code/casmi/` |
| `v1fe_code_casmi/` | `work/analysis/v1fe/code/casmi/` |
| `v1fe_sim1x/` | `work/analysis/v1fe/sim1x/` (logs only) |
| `class3_v2/` | `work/analysis/class3_v2/` |
| `logs/` | `work/` (FPNet and early ranker training logs) |

**Python environment then:** python 3.14.5, torch 2.14.0+cu130, lightgbm 4.7.0, rdkit 2026.03.3.

## 5. Known gaps

- **Unlogged launch commands.** The commands for fe_D, ranker_v4b, FPNet B and FPNet full1 were not logged. The commands
  above are rebuilt from recorded arguments: `runs.jsonl`, the saved `args`, the json records, the parameters inside the
  files, and the logs.
- **Missing seeds.** The seeds of FPNet B and full1 were not recorded, nor was full1's exact `--holdout` string. The
  spectrum count confirms the effect: no fold was held out.
- **fe_D extraction.** The fe_D re-wrap was done interactively. `dreams_ft/extract_step20k_ema.py` was written afterwards
  and has not been re-run; use `--check`.
- **DreaMS download.** The download command for `ssl_model.ckpt` was not recorded; it is the official file.
- **Scripts edited after their runs.** The earlier revisions are not kept:
  - `simulate_v1ctx.py` on 09-26 gained `--engine_models` / `--no_ctx`. `after_sim1x_d2.log` shows the edited script
    reproduces all 15,701 sim1x query draws.
  - `ctxlib.py` was edited 5 minutes after the first simulation shards started.
  - `priors.py` was edited after the 14:10 build.
  - `res_fragnet.py` and `fams/fragnet.py` were edited after the fits.
  - `res_analog_struct.py` was edited after its `rec` outputs.
  - `rec_bond.npy` was re-saved as uint8 without a recorded command.
- **No log.** The ranker_v4b fit has no training log; `ranker_v4b.json` is its record. The fragnet `sets` and `fitA` steps
  have no logs either.
- **Not bit-exact.** GPU training and multi-threaded LightGBM (deterministic 0) do not reproduce files byte for byte, and
  `prior_tables.pkl` embeds its build time. Compare predictions, tensors or table contents rather than file hashes.
