"""PROP-067: ms-pred の train_contr_joint を無改変で呼ぶ包み (p065_train_wrap.py の写し + lr の上書き・記録・エポック数の決定)。

- tensorboard が .venv_fwd に無い → TensorBoardLogger を CSVLogger に差し替える
- fit の前に model.lr を P67_LR (既定 1e-4) に上書きする。ms-pred は --train-checkpoint のとき ckpt の hparams の lr (4e-4) を
  引き継ぎ、CLI の --learning-rate を使わない (PROP-067 §2.2)。optimizer は fit の中で新しく作られる
- fit の前に公式 ckpt (= 読み込んだ直後の model) で同じ val を 1 回測る (step 0 の val_loss、中止条件の基準)
- lr の実値を step 0・P67_WARMUP_CHECK (既定 2000)・終了時に記録し、warmup 後が P67_LR ± 1% でなければ落とす (B2)
- step 1000 の速度から F50 の 2 エポックの時間を見積もり、14 h を超えるなら max_epochs を 1 にする (§3.4、全 arm 一律:
  最初に決めた arm が P67_EPOCH_DECISION に書き、後の arm はそれに従う)
- (2026-10-15 追加) epoch の途中も P67_STEP_CKPT_DIR に 2,000 step ごとに checkpoint を保存し、P67_RESUME (あれば) から再開する
- (2026-10-15 追加) decoy の守り: generate_decoys の出力のうち FragmentEngine(canonicalized=True) が読めない (MolFromSmiles が None) ものを
  外し、外した SMILES を P67_DECOY_DROP に追記する (chain2 は decoy 表の重水素化 glycine で 4 本とも落ちた。表は p067_precheck で除去済み、
  これは突然変異で作られる decoy への守り)
出力: P67_LOG (json: lr・速度・val・決定)
使い方: python scripts/p067_train_wrap.py <train_contr_joint の引数...>
"""
from __future__ import annotations

import json
import os
import time

import pytorch_lightning as pl
import torch
from pytorch_lightning import loggers as pl_loggers

LR = float(os.environ.get("P67_LR", "1e-4"))
WARM_CHECK = int(os.environ.get("P67_WARMUP_CHECK", "2000"))
F50_STEPS = int(os.environ["P67_F50_STEPS"])          # F50 の 1 エポックの step 数 (batch 16)
LIMIT_H = float(os.environ.get("P67_LIMIT_H", "14"))
DECISION = os.environ["P67_EPOCH_DECISION"]
LOG = os.environ["P67_LOG"]
RESUME = os.environ.get("P67_RESUME", "")
RESUME = RESUME if RESUME and os.path.exists(RESUME) else ""
STEP_DIR = os.environ["P67_STEP_CKPT_DIR"]
DROP = os.environ["P67_DECOY_DROP"]
REC = {"lr_target": LR, "lr": {}, "val": [], "epoch_decision": None}
if RESUME and os.path.exists(LOG):
    REC = json.load(open(LOG))
    REC.setdefault("resumed_from", []).append(RESUME)


def dump():
    with open(LOG, "w") as f:
        json.dump(REC, f, indent=1)


def cur_lr(trainer):
    return [float(g["lr"]) for g in trainer.optimizers[0].param_groups]


class _Watch(pl.Callback):
    def __init__(self):
        self.t1 = None

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        s = trainer.global_step
        if s == 0 and "0" not in REC["lr"]:
            REC["lr"]["0"] = cur_lr(trainer); dump()
        if s == 200 and self.t1 is None:
            self.t1 = time.time()
        if s == WARM_CHECK and str(s) not in REC["lr"]:
            lrs = cur_lr(trainer)
            REC["lr"][str(s)] = lrs; dump()
            assert all(abs(x / LR - 1) < 0.01 for x in lrs), f"warmup 後の lr が {LR} でない: {lrs}"
        if s == 1200 and REC["epoch_decision"] is None:
            sps = (time.time() - self.t1) / 1000
            proj_h = sps * F50_STEPS * 2 / 3600
            if os.path.exists(DECISION):
                dec = json.load(open(DECISION))
            else:
                dec = {"max_epochs": 1 if proj_h > LIMIT_H else 2, "sec_per_step": sps, "f50_2ep_hours": round(proj_h, 2),
                       "by": LOG}
                with open(DECISION, "w") as f:
                    json.dump(dec, f)
            REC["epoch_decision"] = dec | {"own_sec_per_step": sps}
            trainer.fit_loop.max_epochs = dec["max_epochs"]
            dump()

    def on_validation_end(self, trainer, pl_module):
        REC["val"].append({"step": trainer.global_step, "epoch": trainer.current_epoch, "fn": str(trainer.state.fn),
                           "val_loss": float(trainer.callback_metrics.get("val_loss", float("nan")))})
        dump()

    def on_train_end(self, trainer, pl_module):
        REC["lr"]["end"] = cur_lr(trainer); REC["global_step"] = trainer.global_step; dump()


_orig_init = pl.Trainer.__init__
_orig_fit = pl.Trainer.fit


def _init(self, *a, **kw):
    from pytorch_lightning.callbacks import ModelCheckpoint
    step_ck = ModelCheckpoint(dirpath=STEP_DIR, filename="step", every_n_train_steps=int(os.environ.get("P67_STEP_EVERY", "2000")), save_top_k=1, monitor=None,
                              save_last=False, save_on_train_epoch_end=False)
    kw["callbacks"] = list(kw.get("callbacks") or []) + [_Watch(), step_ck]
    _orig_init(self, *a, **kw)


def _fit(self, model, train_dataloaders=None, val_dataloaders=None, *a, **kw):
    REC["lr_ckpt_hparam"] = float(model.lr)
    model.lr = LR
    if RESUME:
        kw["ckpt_path"] = RESUME
        dump()
    elif val_dataloaders is not None:
        t = time.time()
        r = self.validate(model, val_dataloaders, verbose=False)
        REC["val_step0_official"] = {"val_loss": float(r[0]["val_loss"]) if r and "val_loss" in r[0] else None, "sec": round(time.time() - t, 1)}
        dump()
    return _orig_fit(self, model, train_dataloaders, val_dataloaders, *a, **kw)


def _guard_decoys():
    from rdkit import Chem
    from ms_pred.glacier.dataset import IntenContrDataset
    orig = IntenContrDataset.generate_decoys

    def gen(self, smi):
        out = orig(self, smi)
        ok = [d for d in out if Chem.MolFromSmiles(d) is not None]
        if len(ok) < len(out):
            with open(DROP, "a") as f:
                for d in out:
                    if d not in ok:
                        f.write(f"{smi}\t{d}\n")
        return ok
    IntenContrDataset.generate_decoys = gen


_guard_decoys()
pl.Trainer.__init__ = _init
pl.Trainer.fit = _fit
pl_loggers.TensorBoardLogger = lambda save_dir, name="": pl_loggers.CSVLogger(save_dir, name=name)

if __name__ == "__main__":
    from ms_pred.glacier import train_contr_joint as m
    m.train_model()
