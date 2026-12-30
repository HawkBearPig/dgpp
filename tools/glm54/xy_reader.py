"""Read the original Xylolabs GLM EXL3 shards into the common GLM BF16 runner."""

import json
import time
from pathlib import Path

import torch
from codec import LinearEXL3
from model import INDEX, PREFIX, layer, read
from stream import load


class Xylolabs:
    def __init__(self, root=Path("audit/xyl")):
        self.root = root
        self.idx = json.loads((root / "model.safetensors.index.json").read_text())[
            "weight_map"
        ]
        self.tested = {}

    def shard(self, key):
        f = self.idx[key]
        for _ in range(360):
            if (self.root / f).exists():
                break
            time.sleep(5)
        t = load(self.root / f)
        assert all(self.idx[k] == f for k in t)
        return t

    def top(self, keys):
        files = {}
        for k in keys:
            if self.idx[k] not in files:
                files[self.idx[k]] = self.shard(k)
        return {k: files[self.idx[k]][k].to(torch.bfloat16) for k in keys}

    def matrix(self, raw, p):
        settings = {k: raw[p + "." + k] for k in ("suh", "svh", "trellis", "mul1")}
        k, n = settings["suh"].numel(), settings["svh"].numel()
        bits = settings["trellis"].numel() * 16 / (k * n)
        assert bits in (2.5, 3, 3.5, 6, 8)
        op = LinearEXL3(None, k, n, out_dtype=torch.half, **settings)
        w = op.get_weight_tensor().to(torch.bfloat16)
        if bits not in self.tested:
            x = torch.randn((4, k), device=w.device, dtype=torch.half)
            direct = op.forward(x, {}).float()
            alt = x.float() @ w.float()
            rel = float((direct - alt).norm() / direct.norm())
            print("reader", bits, p, rel, flush=True)
            assert rel < 0.01
            self.tested[bits] = rel
        if p.endswith(".kv_a_proj_with_mqa"):
            assert w.shape == (6144, 640)
            w = w[:, :576]
        return w.T.contiguous()

    def head(self):
        return self.matrix(self.shard("lm_head.trellis"), "lm_head")

    def __call__(self, i):
        pre = f"{PREFIX}layers.{i}."
        raw = self.shard(pre + "input_layernorm.weight")
        state = {}
        for name, t in raw.items():
            assert name.startswith(pre)
            if name.endswith(".trellis"):
                p = name.removesuffix(".trellis")
                state[p + ".weight"] = self.matrix(raw, p)
            elif not name.endswith((".suh", ".svh", ".mul1")):
                state[name] = (
                    t
                    if name.endswith("e_score_correction_bias")
                    else t.to(torch.bfloat16)
                )
        assert set(state) == {k for k in INDEX if k.startswith(pre)}
        return state


@torch.inference_mode()
def check():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(54)
    xy = Xylolabs()
    keys = [PREFIX + "embed_tokens.weight", PREFIX + "norm.weight"] + [
        f"loop_region_gate_1_{c}.{p}" for c in (0, 1) for p in ("weight", "bias")
    ]
    top = xy.top(keys)
    assert all(torch.equal(t, top[k]) for k, t in read(keys).items())
    for i in [0, 3, 26]:
        if not (
            xy.root / xy.idx[f"{PREFIX}layers.{i}.input_layernorm.weight"]
        ).exists():
            continue
        block = layer(i, xy)
        assert all(torch.isfinite(t).all() for t in block.state_dict().values())
        pre = f"{PREFIX}layers.{i}."
        for k, t in block.state_dict().items():
            if "experts." in k or t.ndim != 2:
                continue
            ref = read([pre + k])[pre + k]
            cos = float(
                torch.nn.functional.cosine_similarity(
                    t.float().flatten(), ref.float().flatten(), dim=0
                )
            )
            print(i, k, cos, flush=True)
            assert cos > 0.9
        print("layer checked", i, flush=True)
        del block
    assert torch.isfinite(xy.head()).all()
    print("reader ok", flush=True)


if __name__ == "__main__":
    check()
