# uv run export.py [--tag model] [--bits 16|8|6|5|4] [--emb-bits 4] [--scale tensor]
#
# weights/model.bin, format 2:
#   "LXR2", u32 header len, json header, padding to 4, then the tensors.
#   each tensor is f16, or int8 / packed int4 with an f16 scale per row (see
#   quant.py; per-tensor scales are just the same scale repeated). torch layouts: Linear [out, in], Conv1d [out, in, k].
# test/fixtures/parity.json: inputs + logits for the js parity test

import argparse
import json
import struct
from pathlib import Path

import numpy as np
import torch

from data import Split
from model import Config, Model
from quant import apply, bits_for, container, pack

ROOT = Path(__file__).resolve().parent.parent


def write_model(model, cfg: Config, out: Path, bits: int, emb_bits: int, per: str = "row"):
    tensors, blobs, offset = [], [], 0
    for name, t in model.state_dict().items():
        b = bits_for(name, t, bits, emb_bits)
        data, scale = pack(name, t, b, per)
        entry = {"name": name, "shape": list(t.shape), "bits": container(b), "offset": offset}
        blobs.append(data)
        offset += len(data)
        if scale:
            entry["scale"] = offset
            blobs.append(scale)
            offset += len(scale)
        tensors.append(entry)
        pad = (-offset) % 4
        blobs.append(b"\0" * pad)
        offset += pad
    header = json.dumps({"format": 2, "config": cfg.to_dict(), "tensors": tensors}).encode()
    hpad = (-(8 + len(header))) % 4
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as f:
        f.write(b"LXR2" + struct.pack("<I", len(header) + hpad) + header + b" " * hpad)
        for b in blobs:
            f.write(b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="model")
    ap.add_argument("--bits", type=int, default=8)
    ap.add_argument("--emb-bits", type=int, default=None)
    ap.add_argument("--scale", choices=("row", "tensor"), default="row")
    args = ap.parse_args()
    emb_bits = args.emb_bits or args.bits

    ckpt = torch.load(ROOT / "build" / args.tag / "model.pt", map_location="cpu")
    cfg = Config(**ckpt["config"])
    model = Model(cfg)
    model.load_state_dict(ckpt["state"])
    model.eval()
    # round first so the fixture matches what ships
    apply(model, args.bits, emb_bits, args.scale)

    out = ROOT / "weights/model.bin"
    write_model(model, cfg, out, args.bits, emb_bits, args.scale)
    print(f"wrote {out} ({out.stat().st_size / 1024:.1f} KB, {model.num_params():,} params, {args.bits} bit, embeddings {emb_bits} bit)")

    test = Split("test", cfg.hash_buckets)
    cases = []
    rng = np.random.default_rng(1)
    for fi in rng.choice(len(test.files), size=4, replace=False):
        f = test.files[fi]
        n = min(400, f["count"])
        a, b, s, _ = test.window(f, 0, n)
        t = lambda x: torch.from_numpy(x.astype(np.int64))[None]
        with torch.no_grad():
            logits = model(t(a), t(b), t(s), torch.ones(1, n))[0]
        cases.append({
            "lang": f["lang"],
            "hashA": a.tolist(), "hashB": b.tolist(), "shape": s.tolist(),
            "logits": [round(v, 4) for v in logits.flatten().tolist()],
        })
    fx = ROOT / "test/fixtures/parity.json"
    fx.parent.mkdir(exist_ok=True)
    fx.write_text(json.dumps({"labels": cfg.labels, "cases": cases}))
    print(f"wrote {fx}")


if __name__ == "__main__":
    main()
