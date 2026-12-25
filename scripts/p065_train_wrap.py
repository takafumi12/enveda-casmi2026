"""PROP-065 (info): ms-pred の GLACIER 学習スクリプトを無改変で呼ぶための薄い包み。

- .venv_fwd に tensorboard が無い (共有 venv に足さない) → TensorBoardLogger を CSVLogger に差し替える
- 1 step ごとの時間と GPU メモリの最大を P65_TIMING (json) に書く callback を Trainer に足す
使い方: python scripts/p065_train_wrap.py {contr,joint} <ms-pred の train の引数...>
"""
from __future__ import annotations

import json
import os
import sys
import time

import pytorch_lightning as pl
import torch
from pytorch_lightning import loggers as pl_loggers


class _Timing(pl.Callback):
    def __init__(self, path):
        self.path, self.t, self.rows, self.t0 = path, None, [], time.time()

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        self.t = time.time()

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        loss = outputs["loss"].item() if isinstance(outputs, dict) and "loss" in outputs else None
        self.rows.append({"step": trainer.global_step, "sec": time.time() - self.t, "loss": loss,
                          "max_mem_gb": torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0})
        self._dump()

    def on_validation_end(self, trainer, pl_module):
        self.rows.append({"val_loss": float(trainer.callback_metrics.get("val_loss", float("nan"))), "wall": time.time() - self.t0})
        self._dump()

    def _dump(self):
        with open(self.path, "w") as f:
            json.dump(self.rows, f)


_orig_init = pl.Trainer.__init__


def _init(self, *a, **kw):
    kw["callbacks"] = list(kw.get("callbacks") or []) + [_Timing(os.environ["P65_TIMING"])]
    _orig_init(self, *a, **kw)


pl.Trainer.__init__ = _init
pl_loggers.TensorBoardLogger = lambda save_dir, name="": pl_loggers.CSVLogger(save_dir, name=name)

if __name__ == "__main__":
    which = sys.argv.pop(1)
    if which == "contr":
        from ms_pred.glacier import train_contr_joint as m
    else:
        from ms_pred.glacier import train_joint as m
    m.train_model()
