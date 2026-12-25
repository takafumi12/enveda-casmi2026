"""PROP-113 段 1: 自前の XEnc (src/casmi/xenc_own.py) を train の同じ分子式の群で listwise に学ぶ (.venv_gpu、GPU 1 枚)。
群 = 正解 + 同じ CalcMolFormula の pool 構造 (Tanimoto の高い順 8 = hard + 一様 7、一様は epoch ごとに引き直す)、損失 = 群の softmax の交差エントロピー。
val = MM2-B (p111/panels/mm2b_k0) の群 (正解 + hard 8 + 一様 7、固定): spectrum ごとの点の平均 (m4) で正解 > 異性体の割合 (同点 0.5) を分子で平均 = val_acc。
最良の val_acc の epoch の重みを ckpt_best.pt に。1% の試走は --frac 0.01 --epochs 1 (1 問いあたりの秒から全体の時間を計る)。
入力: data/processed/p113/xenc/ (scripts/p113_xenc_prep.py)。出力: data/processed/p113/xenc/run_<tag>/{ckpt_best.pt, log.jsonl, summary.json}
usage: CUDA_VISIBLE_DEVICES=$(scripts/gpu_pick.sh) CASMI_MEM_GB=0 scripts/run_limited.sh --cores 8 .venv_gpu/bin/python scripts/p113_xenc_train.py --tag s0 --seed 0
"""
import argparse, json, math, os, sys, time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'src')); sys.path.insert(0, HERE)
import casmi.xenc_own as XO  # noqa: E402

assert os.path.dirname(XO.__file__) == os.path.join(ROOT, 'src', 'casmi'), f'xenc_own は worktree の src から読む: {XO.__file__}'
D = os.path.realpath(os.path.join(ROOT, 'data/processed/p113/xenc'))


def load():
    mols = np.load(os.path.join(D, 'mols.npz'))
    MI = pd.read_parquet(os.path.join(D, 'mol_index.parquet'))
    H = np.load(os.path.join(D, 'hard.npy'))
    Q = pd.read_parquet(os.path.join(D, 'train_q.parquet'))
    VG = pd.read_parquet(os.path.join(D, 'val_groups.parquet'))
    tr = XO.Store(mols, np.load(os.path.join(D, 'train_spec.npz')))
    va = XO.Store(mols, np.load(os.path.join(D, 'val_spec.npz')))
    assert len(Q) > 0 and len(VG) > 0 and (H[MI.in_pool.values] >= 0).any(axis=1).all(), '学習の表が空か hard が無い構造がある'
    return MI, H, Q, VG, tr, va


class TrainBatches:
    """batch ごとに組む (DataLoader の worker で)。epoch と seed で一様の負例を引き直す"""

    def __init__(self, MI, H, Q, store, qidx, bq, seed, epoch, n_uni=7):
        self.MI, self.H, self.Q, self.st = MI, H, Q, store
        self.pool = {f: np.asarray(ix) for f, ix in MI[MI.in_pool].groupby('formula').groups.items()}
        self.form = MI.formula.values
        rng = np.random.default_rng(seed * 1000 + epoch)
        o = rng.permutation(qidx)
        self.chunks = [o[i:i + bq] for i in range(0, len(o), bq)]
        self.seed, self.epoch, self.n_uni = seed, epoch, n_uni

    def __len__(self):
        return len(self.chunks)

    def __getitem__(self, k):
        rng = np.random.default_rng((self.seed * 1000 + self.epoch) * 100000 + k)
        cands, c2s, gsz = [], [], []
        qs = self.chunks[k]
        for j, q in enumerate(qs):
            t = int(self.Q.mol.iat[q])
            hard = [int(x) for x in self.H[t] if x >= 0]
            rest = np.setdiff1d(self.pool[self.form[t]], [t] + hard, assume_unique=False)
            uni = list(rng.choice(rest, size=min(self.n_uni, len(rest)), replace=False)) if len(rest) else []
            g = [t] + hard + [int(x) for x in uni]
            cands += g; c2s += [j] * len(g); gsz.append(len(g))
        b = self.st.batch(list(qs), cands, c2s)
        b['gsz'] = np.asarray(gsz, np.int64)
        return b


def to_dev(b, dev):
    import torch
    out = {}
    for k, v in b.items():
        t = torch.from_numpy(np.ascontiguousarray(v)) if isinstance(v, np.ndarray) else v
        out[k] = t.to(dev, non_blocking=True)
    return out


def group_ce(score, gsz):
    """score (C,) を群ごとに (G, maxg) に並べ、先頭 (正解) の softmax の交差エントロピー"""
    import torch
    G, mg = gsz.shape[0], int(gsz.max())
    pos = torch.arange(mg, device=score.device).unsqueeze(0)
    valid = pos < gsz.unsqueeze(1)
    S = torch.full((G, mg), float('-inf'), device=score.device, dtype=score.dtype)
    S[valid] = score
    return torch.nn.functional.cross_entropy(S.float(), torch.zeros(G, dtype=torch.long, device=score.device))


def score_groups(model, store, groups, dev, max_c=512, amp=True):
    """groups: list of (spec_rows list, cand_mols list) → list of np.array (cand,) = spectrum ごとの点の平均 (m4)
    amp=False は fp32 (段階 ③ の計器の検査、bf16 の出力は |XS| ~22 で 0.125 刻み)"""
    import torch
    model.eval(); out = [None] * len(groups)
    i = 0
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16, enabled=amp):
        while i < len(groups):
            sr, cm, c2s, idx = [], [], [], []
            while i < len(groups) and (not idx or len(cm) + len(groups[i][0]) * len(groups[i][1]) <= max_c):
                rows, cands = groups[i]
                for s in rows:
                    j = len(sr); sr.append(s)
                    cm += list(cands); c2s += [j] * len(cands)
                idx.append(i); i += 1
            sc = model(to_dev(store.batch(sr, cm, c2s), dev)).float().cpu().numpy()
            p = 0
            for g in idx:
                rows, cands = groups[g]
                n = len(rows) * len(cands)
                out[g] = sc[p:p + n].reshape(len(rows), len(cands)).mean(0); p += n
    return out


def pair_acc(s):
    """s[0] = 正解。正解 > 異性体の割合 (同点 0.5)"""
    o = s[1:]
    return float(((s[0] > o).sum() + 0.5 * (s[0] == o).sum()) / len(o))


def val_eval(model, VG, va, dev):
    groups = [(list(r), list(c)) for r, c in zip(VG.spec_idx, VG.cands)]
    S = score_groups(model, va, groups, dev)
    acc = np.array([pair_acc(s) for s in S]); top1 = np.array([float(np.argmax(s) == 0) for s in S])
    assert np.isfinite(acc).all() and np.std(np.concatenate([s for s in S])) > 0, 'val の点が定数か NaN'
    return dict(val_acc=round(float(acc.mean()), 4), val_top1=round(float(top1.mean()), 4), val_n=int(len(acc)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--frac', type=float, default=1.0); ap.add_argument('--epochs', type=int, default=6)
    ap.add_argument('--bq', type=int, default=32); ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--warmup', type=int, default=1000); ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--max_steps', type=int, default=0, help='試走: この step で止める (0 = 無制限)')
    ap.add_argument('--eval_every', type=int, default=0)
    args = ap.parse_args()
    import torch
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    dev = 'cuda'
    assert torch.cuda.is_available()
    out = os.path.join(D, f'run_{args.tag}'); os.makedirs(out, exist_ok=True)
    MI, H, Q, VG, tr, va = load()
    rng = np.random.default_rng(113 + args.seed)
    if args.frac < 1.0:
        ks = Q.key.unique(); keep = set(rng.choice(ks, size=max(1, int(len(ks) * args.frac)), replace=False))
        qidx = np.where(Q.key.isin(keep))[0]
    else:
        qidx = np.arange(len(Q))
    model = XO.build_model().to(dev)
    nparam = sum(p.numel() for p in model.parameters())
    steps_per_ep = math.ceil(len(qidx) / args.bq)
    total = steps_per_ep * args.epochs if not args.max_steps else min(args.max_steps, steps_per_ep * args.epochs)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / args.warmup) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    log = open(os.path.join(out, 'log.jsonl'), 'a')
    print(f'[xenc] tag {args.tag} seed {args.seed} 問い {len(qidx)} (構造 {Q.key.iloc[qidx].nunique()}) step/epoch {steps_per_ep} total {total} param {nparam/1e6:.1f}M', flush=True)
    v0 = val_eval(model, VG, va, dev); print('[xenc] val (学習前)', v0, flush=True)
    log.write(json.dumps(dict(epoch=0, step=0, **v0)) + '\n'); log.flush()
    best, step, t0, hist = -1.0, 0, time.time(), []
    for ep in range(1, args.epochs + 1):
        ds = TrainBatches(MI, H, Q, tr, qidx, args.bq, args.seed, ep)
        dl = torch.utils.data.DataLoader(ds, batch_size=None, shuffle=False, num_workers=args.workers, pin_memory=True, persistent_workers=False, prefetch_factor=4)
        model.train(); te = time.time(); run_loss, nb, nq = 0.0, 0, 0
        for b in dl:
            b = to_dev(b, dev)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                s = model(b)
            loss = group_ce(s, b['gsz'])
            assert torch.isfinite(loss), f'loss が NaN (step {step})'
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
            run_loss += float(loss); nb += 1; nq += int(b['gsz'].shape[0]); step += 1
            if step % 200 == 0:
                el = time.time() - te
                print(f'[xenc] ep {ep} step {step} loss {run_loss/nb:.4f} {nq/el:.1f} 問い/s ({el:.0f}s)', flush=True)
            if args.eval_every and step % args.eval_every == 0:
                v = val_eval(model, VG, va, dev); model.train(); print('[xenc] val', step, v, flush=True)
            if args.max_steps and step >= args.max_steps:
                break
        el = time.time() - te
        v = val_eval(model, VG, va, dev)
        rec = dict(epoch=ep, step=step, loss=round(run_loss / max(nb, 1), 4), secs=round(el), q_per_s=round(nq / max(el, 1e-9), 2), n_q=nq, **v)
        hist.append(rec); log.write(json.dumps(rec) + '\n'); log.flush()
        print('[xenc] epoch', rec, flush=True)
        if v['val_acc'] > best:
            best = v['val_acc']
            torch.save(dict(state=model.state_dict(), epoch=ep, val=v, args=vars(args)), os.path.join(out, 'ckpt_best.pt'))
        if args.max_steps and step >= args.max_steps:
            break
    qps = float(np.mean([h['q_per_s'] for h in hist]))
    summ = dict(tag=args.tag, seed=args.seed, frac=args.frac, n_q=int(len(qidx)), n_q_full=int(len(Q)), param_M=round(nparam / 1e6, 2),
                val_before=v0, hist=hist, best_val_acc=best, best_epoch=int(max(hist, key=lambda h: h['val_acc'])['epoch']),
                q_per_s=round(qps, 2), est_hours_per_full_epoch=round(len(Q) / qps / 3600, 2), secs_total=round(time.time() - t0),
                gpu=torch.cuda.get_device_name(0))
    json.dump(summ, open(os.path.join(out, 'summary.json'), 'w'), indent=1, ensure_ascii=False)
    print('[xenc] DONE', json.dumps({k: v for k, v in summ.items() if k != 'hist'}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
