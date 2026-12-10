import json
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent / "build" / "dataset"
IGNORE = 255


class Split:
    def __init__(self, name: str, buckets: int = 2048):
        d = ROOT / name
        self.name = name
        # the dataset is hashed into 2048 rows; x % 2048 % b == x % b for b a power of two
        self.hash_a = np.fromfile(d / "hash_a.u16", dtype=np.uint16) % buckets
        self.hash_b = np.fromfile(d / "hash_b.u16", dtype=np.uint16) % buckets
        self.shape = np.fromfile(d / "shape.u16", dtype=np.uint16)
        self.label = np.fromfile(d / "label.u8", dtype=np.uint8)
        self.files = json.loads((d / "files.json").read_text())
        self.files = [f for f in self.files if f["count"] > 0]
        # sample by size so every token is equally likely
        sizes = np.array([f["count"] for f in self.files], dtype=np.float64)
        self.p = sizes / sizes.sum()

    def __len__(self):
        return len(self.label)

    def window(self, f, start, length):
        o = f["offset"] + start
        s = slice(o, o + length)
        return self.hash_a[s], self.hash_b[s], self.shape[s], self.label[s]

    def batch(self, rng: np.random.Generator, batch_size: int, seq_len: int, device):
        ha = np.zeros((batch_size, seq_len), np.int64)
        hb = np.zeros((batch_size, seq_len), np.int64)
        sh = np.zeros((batch_size, seq_len), np.int64)
        lb = np.full((batch_size, seq_len), IGNORE, np.int64)
        mask = np.zeros((batch_size, seq_len), np.float32)
        for i, fi in enumerate(rng.choice(len(self.files), size=batch_size, p=self.p)):
            f = self.files[fi]
            n = min(seq_len, f["count"])
            start = int(rng.integers(0, f["count"] - n + 1))
            a, b, s, l = self.window(f, start, n)
            ha[i, :n], hb[i, :n], sh[i, :n], lb[i, :n], mask[i, :n] = a, b, s, l, 1
        t = lambda x: torch.from_numpy(x).to(device)
        return t(ha), t(hb), t(sh), t(lb), t(mask)

    def iter_files(self, device, max_len: int = 16384, max_files: int | None = None):
        for f in self.files[:max_files]:
            for start in range(0, f["count"], max_len):
                n = min(max_len, f["count"] - start)
                a, b, s, l = self.window(f, start, n)
                t = lambda x: torch.from_numpy(x.astype(np.int64))[None].to(device)
                yield f, t(a), t(b), t(s), t(l), torch.ones(1, n, device=device)
