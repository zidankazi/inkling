# uv run train.py [--dim 24 --steps 4000 ...]

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.utils import parametrize

from data import IGNORE, Split
from model import Config, Model
from quant import bits_for, fake_quant

ROOT = Path(__file__).resolve().parent.parent


@torch.no_grad()
def evaluate(model, split: Split, device, max_files=None):
    model.eval()
    labels = model.cfg.labels
    by_lang = defaultdict(lambda: [0, 0])
    confusion = torch.zeros(labels, labels, dtype=torch.long)
    for f, a, b, s, l, m in split.iter_files(device, max_files=max_files):
        pred = model(a, b, s, m).argmax(-1)
        keep = l != IGNORE
        p, t = pred[keep].cpu(), l[keep].cpu()
        by_lang[f["lang"]][0] += (p == t).sum().item()
        by_lang[f["lang"]][1] += t.numel()
        confusion += torch.bincount(t * labels + p, minlength=labels * labels).view(labels, labels)
    model.train()
    correct = sum(c for c, _ in by_lang.values())
    total = sum(n for _, n in by_lang.values())
    per_lang = {k: c / n for k, (c, n) in sorted(by_lang.items()) if n}
    macro = sum(per_lang.values()) / max(1, len(per_lang))
    return {"acc": correct / max(1, total), "macro": macro, "per_lang": per_lang, "confusion": confusion.tolist()}


class FakeQuant(torch.nn.Module):
    def __init__(self, bits: int, per: str):
        super().__init__()
        self.bits, self.per = bits, per

    def forward(self, w):
        return fake_quant(w, self.bits, self.per)


def quant_aware(model, bits: int, emb_bits: int, per: str):
    """train against the rounded weights the file will hold"""
    for name, p in list(model.named_parameters()):
        b = bits_for(name, p, bits, emb_bits)
        if b == 16:
            continue
        mod = model.get_submodule(name.rsplit(".", 1)[0]) if "." in name else model
        parametrize.register_parametrization(mod, name.rsplit(".", 1)[-1], FakeQuant(b, per))


def plain(model):
    """drop the fake quant again, keeping the float weights underneath"""
    for mod in list(model.modules()):
        if parametrize.is_parametrized(mod):
            for name in list(mod.parametrizations.keys()):
                parametrize.remove_parametrizations(mod, name, leave_parametrized=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dim", type=int, default=32)
    ap.add_argument("--buckets", type=int, default=512)
    ap.add_argument("--tag", default="model", help="writes to build/<tag>/")
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-files", type=int, default=600)
    ap.add_argument("--init", help="start from build/<init>/model.pt")
    ap.add_argument("--qat-bits", type=int, help="train against weights rounded to this many bits")
    ap.add_argument("--qat-emb-bits", type=int)
    ap.add_argument("--qat-scale", choices=("row", "tensor"), default="tensor")
    args = ap.parse_args()

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    meta = json.loads((Path(__file__).resolve().parent.parent / "build/dataset/meta.json").read_text())
    cfg = Config(hash_buckets=args.buckets, shape_count=meta["shapeCount"], labels=len(meta["labels"]), dim=args.dim)
    model = Model(cfg)
    if args.init:
        ckpt = torch.load(ROOT / "build" / args.init / "model.pt", map_location="cpu")
        assert Config(**ckpt["config"]) == cfg, "--init has a different shape"
        model.load_state_dict(ckpt["state"])
    if args.qat_bits:
        quant_aware(model, args.qat_bits, args.qat_emb_bits or args.qat_bits, args.qat_scale)
    model.to(device)
    print(f"params: {model.num_params():,}  device: {device}")

    train, test, unseen = (Split(n, args.buckets) for n in ("train", "test", "unseen"))
    print(f"tokens  train {len(train):,}  test {len(test):,}  unseen {len(unseen):,}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    warmup = 100
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(1, s / args.steps)))
    )

    t0 = time.time()
    for step in range(1, args.steps + 1):
        a, b, s, l, m = train.batch(rng, args.batch, args.seq, device)
        logits = model(a, b, s, m)
        loss = F.cross_entropy(logits.reshape(-1, cfg.labels), l.reshape(-1), ignore_index=IGNORE)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 100 == 0:
            print(f"step {step:5d}  loss {loss.item():.4f}  lr {sched.get_last_lr()[0]:.2e}  {time.time() - t0:.0f}s", flush=True)
        if step % 1000 == 0 or step == args.steps:
            r = evaluate(model, test, device, max_files=args.eval_files)
            print(f"   test acc {r['acc']:.4f}  macro {r['macro']:.4f}", flush=True)

    OUT = ROOT / "build" / args.tag
    OUT.mkdir(parents=True, exist_ok=True)

    # with qat on, this scores the rounded weights, which is what ships
    report = {"config": cfg.to_dict(), "params": model.num_params(), "args": vars(args)}
    for split in (test, unseen):
        r = evaluate(model, split, device)
        report[split.name] = r
        print(f"\n{split.name}: acc {r['acc']:.4f}  macro {r['macro']:.4f}")
        for lang, acc in sorted(r["per_lang"].items(), key=lambda kv: -kv[1]):
            print(f"  {lang:14s} {acc:.4f}")
    report["labels"] = meta["labels"]
    (OUT / "report.json").write_text(json.dumps(report, indent=1))

    # save the floats underneath; export rounds them the same way again
    plain(model)
    torch.save({"config": cfg.to_dict(), "state": model.state_dict()}, OUT / "model.pt")
    print(f"\nsaved {OUT / 'model.pt'}")

if __name__ == "__main__":
    main()
