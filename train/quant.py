# storing weights in fewer bits.
#
# each weight matrix becomes small integers times an f16 scale, one scale per
# row or one for the whole tensor (written out once per row, so the runtime
# doesn't care). 4 bit and under is packed two per byte; 5 to 8 bit sits in an
# int8, since brotli only pays for the values actually used. vectors (norms,
# biases) stay f16. the runtime multiplies them back out on load.
#
#   uv run quant.py --tag sweep/d32-b1024 --bits 8 --emb-bits 4 [--scale tensor]
# prints held-out accuracy with those weights and how big the file would be.

import argparse
import subprocess
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent


def is_matrix(name: str, t: torch.Tensor) -> bool:
    return t.dim() >= 2


def row_scale(t: torch.Tensor, bits: int, per: str) -> torch.Tensor:
    """f16-representable scale per row, as float32 [rows]"""
    rows = t.detach().reshape(t.shape[0], -1).float()
    m = rows.abs().amax(1) if per == "row" else rows.abs().amax().expand(rows.shape[0])
    return (m / (2 ** (bits - 1) - 1)).clamp(min=1e-8).half().float()


def quantize(t: torch.Tensor, bits: int, per: str = "row"):
    """-> (int8 values in the tensor's shape, f16 scale per row)"""
    if bits == 16:
        raise ValueError("16 bits is stored as plain f16")
    qmax = 2 ** (bits - 1) - 1
    scale = row_scale(t, bits, per)
    rows = t.reshape(t.shape[0], -1).float()
    q = torch.round(rows / scale[:, None]).clamp(-qmax, qmax).to(torch.int8)
    return q.reshape(t.shape), scale.half()


def fake_quant(w: torch.Tensor, bits: int, per: str) -> torch.Tensor:
    """rounds like quantize() on the way forward, passes gradients straight through"""
    qmax = 2 ** (bits - 1) - 1
    scale = row_scale(w, bits, per).view(-1, *[1] * (w.dim() - 1))
    q = torch.round(w / scale).clamp(-qmax, qmax) * scale
    return w + (q - w).detach()


def dequantize(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    rows = q.reshape(q.shape[0], -1).float() * scale.float()[:, None]
    return rows.reshape(q.shape)


def bits_for(name: str, t: torch.Tensor, bits: int, emb_bits: int) -> int:
    if not is_matrix(name, t):
        return 16
    return emb_bits if name.startswith("emb_") else bits


def container(bits: int) -> int:
    """how many bits each value takes in the file"""
    return 16 if bits == 16 else 4 if bits <= 4 else 8


def apply(model, bits: int, emb_bits: int, per: str = "row"):
    """round the model's weights exactly the way the exported file will"""
    with torch.no_grad():
        for name, p in model.state_dict().items():
            b = bits_for(name, p, bits, emb_bits)
            if b == 16:
                p.copy_(p.half().float())
            else:
                p.copy_(dequantize(*quantize(p, b, per)))


def pack(name: str, t: torch.Tensor, bits: int, per: str = "row") -> tuple[bytes, bytes]:
    """-> (data bytes, scale bytes). 4 bit values are packed two per byte, low nibble first"""
    if bits == 16:
        return t.detach().numpy().astype(np.float16).tobytes(), b""
    q, scale = quantize(t, bits, per)
    flat = q.flatten().numpy().astype(np.int8)
    if container(bits) == 8:
        data = flat.tobytes()
    else:
        u = (flat + 8).astype(np.uint8)
        if len(u) % 2:
            u = np.append(u, 8)
        data = (u[0::2] | (u[1::2] << 4)).astype(np.uint8).tobytes()
    return data, scale.numpy().astype(np.float16).tobytes()


def brotli_size(path: Path) -> int:
    js = "const z=require('zlib');process.stdout.write(String(z.brotliCompressSync(require('fs').readFileSync(process.argv[1]),{params:{[z.constants.BROTLI_PARAM_QUALITY]:11}}).length))"
    return int(subprocess.check_output(["node", "-e", js, str(path)]))


def main():
    from data import Split
    from model import Config, Model
    from train import evaluate
    from export import write_model

    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="model")
    ap.add_argument("--bits", type=int, default=8)
    ap.add_argument("--emb-bits", type=int, default=None)
    ap.add_argument("--scale", choices=("row", "tensor"), default="row")
    ap.add_argument("--eval-files", type=int, default=None)
    args = ap.parse_args()
    emb_bits = args.emb_bits or args.bits

    ckpt = torch.load(ROOT / "build" / args.tag / "model.pt", map_location="cpu")
    cfg = Config(**ckpt["config"])
    model = Model(cfg)
    model.load_state_dict(ckpt["state"])
    model.eval()
    apply(model, args.bits, emb_bits, args.scale)

    out = ROOT / "build" / args.tag / f"model-q{args.bits}e{emb_bits}{args.scale[0]}.bin"
    write_model(model, cfg, out, args.bits, emb_bits, args.scale)

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model.to(device)
    res = {s: evaluate(model, Split(s, cfg.hash_buckets), device, max_files=args.eval_files) for s in ("test", "unseen")}
    print(
        f"{args.tag:20s} bits {args.bits:2d} emb {emb_bits:2d} {args.scale:6s}  "
        f"test {100 * res['test']['acc']:.2f} (macro {100 * res['test']['macro']:.2f})  "
        f"unseen {100 * res['unseen']['acc']:.2f}  "
        f"file {out.stat().st_size / 1024:.1f} KB  brotli {brotli_size(out) / 1024:.1f} KB"
    )


if __name__ == "__main__":
    main()
