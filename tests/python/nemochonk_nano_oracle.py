#!/usr/bin/env python3
"""Check Nano's four teacher-forced logit rows directly from the consolidated shards.

Run with PyTorch and safetensors on CPU. The release's weight scales and
BF16 boundaries are explicit. FP32 reductions can differ from CUDA, so
compare the full distributions and allow a near tie on the first token.
This short prefix fits entirely inside the sparse selection budget.
"""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open


def bf(x):
    return x.bfloat16().float()


def e4m3(x):
    return x.clamp(-448, 448).to(torch.float8_e4m3fn).float()


def mx(x, group=32):
    blocks = x.reshape(-1, group)
    scales = (blocks.abs().amax(-1, keepdim=True).clamp_min(1e-20) / 448).log2().ceil().exp2()
    return (e4m3(blocks / scales) * scales).reshape_as(x)


def activate(x):
    return bf((16 * torch.tanh(x.relu() / 16)).square())


class Nano:
    def __init__(self, directory):
        self.params = json.loads((directory / "params.json").read_text())
        self.index = json.loads((directory / "consolidated.safetensors.index.json").read_text())["weight_map"]
        self.files = {f: safe_open(directory / f, framework="pt", device="cpu") for f in set(self.index.values())}

    def weight(self, name):
        return self.files[self.index[name]].get_tensor(name)

    def linear(self, x, name):
        w = self.weight(name + ".weight").float()
        if name + ".qscale_weight" in self.index:
            scales = self.weight(name + ".qscale_weight").reshape(-1, 1)
            w = (e4m3(w.reshape(-1, 32) / scales) * scales).reshape_as(w)
            x = mx(x)
        return bf(F.linear(x, w))

    def norm(self, x, name):
        w = self.weight(name + ".weight").float().reshape(x.shape[1:])
        return bf(x * (x.square().mean(-1, keepdim=True) + 1e-5).rsqrt() * w)

    def read(self, streams, name, norm):
        gains = bf(self.weight(name + ".read_logit").float().sigmoid()).reshape(3, 1, 1)
        return self.norm(bf((gains * streams).sum(0)), norm)

    def write(self, streams, y, name):
        keep = 1 - 0.1 * (-self.weight(name + ".discount.retention_logit").float()).sigmoid()
        gain = 2 * self.weight(name + ".write_logit").float().sigmoid()
        return bf(keep.reshape(3, 1, 1) * streams + gain.reshape(3, 1, 1) * y)

    def gdp(self, x, p):
        def conv(c):
            v = F.pad(self.linear(x, p + "w" + c), (0, 0, 3, 0))
            kernel = self.weight(p + c + "_conv1d.weight").float()
            return bf(F.silu((v.unfold(0, 4, 1) * kernel).sum(-1)))

        def unit(v):
            return v * (v.square().sum(-1, keepdim=True) + 1e-6).rsqrt()

        q = unit(conv("q").reshape(len(x), 24, 128))
        k = unit(conv("k").reshape(len(x), 24, 3, 128))
        v = conv("v").reshape(len(x), 24, 3, 64)
        beta = self.linear(x, p + "w_beta").reshape(len(x), 24, 3, 1).sigmoid()
        dt = F.softplus(self.linear(x, p + "w_decay") + self.weight(p + "decay.dt_bias").float())
        decay = (-self.weight(p + "decay.A_log").float().exp() * dt).exp()
        state = torch.zeros(24, 64, 128)
        y = []
        for i in range(len(x)):
            state *= decay[i, :, None, None]
            for j in range(3):
                key = k[i, :, j]
                prediction = torch.bmm(state, key.unsqueeze(-1)).squeeze(-1)
                delta = beta[i, :, j] * (v[i, :, j] - prediction)
                state += delta.unsqueeze(-1) * key.unsqueeze(-2)
            y.append(torch.bmm(state, q[i].unsqueeze(-1)).squeeze(-1) / 128**0.5)
        out = bf(torch.stack(y)) * F.silu(self.linear(x, p + "wo_gate").reshape(len(x), 24, 64))
        return self.linear(self.norm(out, p + "o_norm").flatten(1), p + "wo")

    def attention(self, x, p):
        q = self.linear(x, p + "wq").reshape(len(x), 16, 256)
        k, v = (mx(self.linear(x, p + "w" + c), 128) for c in "kv")
        future = torch.ones(len(x), len(x), dtype=torch.bool).triu(1)
        probs = (q @ k.T / 16).masked_fill(future[:, None, :], -torch.inf).softmax(-1)
        return self.linear(bf(probs @ v).flatten(1), p + "wo")

    def ffn(self, x, p):
        return self.linear(activate(self.linear(x, p + "w1")), p + "w2")

    def routed(self, x, p):
        scores = F.linear(x, self.weight(p + "gate.weight").float()).sigmoid()
        ids = (scores + self.weight(p + "router_biases")).topk(10).indices
        weights = scores.gather(1, ids)
        weights = 3.16 * weights / weights.sum(-1, keepdim=True)
        latent = mx(self.linear(x, p + "routed_expert_down_proj"))
        levels = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0., -0.5, -1, -1.5, -2, -3, -4, -6])

        def expert(z, name):
            b = self.weight(name + ".weight")
            codes = torch.stack([b & 15, b >> 4], dim=-1).reshape(b.shape[0], -1, 32)
            scales = (self.weight(name + ".weight_scale").float() - 127).exp2().unsqueeze(-1)
            return F.linear(z, (levels[codes.long()] * scales).flatten(1))

        out = torch.zeros_like(latent)
        for eid in ids.unique().tolist():
            rows, choices = (ids == eid).nonzero(as_tuple=True)
            key = f"{p}experts.{eid}."
            h = mx(activate(bf(expert(latent[rows], key + "w1"))))
            out[rows] += expert(h, key + "w2") * weights[rows, choices, None]
        return self.linear(self.norm(bf(out), p + "routed_expert_norm"), p + "routed_expert_up_proj")

    def forward(self):
        tokens = [1, 36, 3745, 69242]
        streams = self.weight("tok_embeddings.weight")[tokens].float()[None].repeat(3, 1, 1)
        pattern = self.params["hybrid_layer_pattern"]
        for i, kind in enumerate(pattern):
            # An E sublayer shares its checkpoint prefix with the preceding mixer.
            p = f'layers.{i - (kind == "E")}.'
            branch = p + ("attention" if kind in "M*" else "ffn")
            x = self.read(streams, branch + "_connection.reader", branch + "_norm")
            if kind in "M*" and pattern[i + 1] == "E":
                shortcut = self.read(streams, p + "shortcut_moe_reader", p + "shortcut_moe_pre_norm")
            if kind == "M":
                y = self.gdp(x, branch + ".")
            elif kind == "*":
                y = self.attention(x, branch + ".")
            elif kind == "-":
                y = self.ffn(x, p + "ffn.ffn.")
            elif kind == "E":
                y = self.ffn(x, p + "shared_experts.") + self.routed(shortcut, p)
            else:
                raise ValueError(f"unknown layer {kind!r}")
            streams = self.write(streams, y, branch + "_connection.writer")
        h = self.read(streams, "wide_residual_readout", "norm")
        return torch.cat([F.linear(h, b.float()) for b in self.weight("output.weight").split(4096)], dim=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--check", type=Path, help="FP32 file from nemochonk_nano_forward_test --dump-logits")
    args = parser.parse_args()
    torch.set_num_threads(min(6, torch.get_num_threads()))
    ref = Nano(args.snapshot).forward()
    print("CPU top two", ref.topk(2))
    if args.check:
        if args.check.stat().st_size != ref.nbytes:
            raise ValueError("wrong number of logits")
        gpu = torch.from_file(str(args.check), size=ref.numel(), dtype=torch.float32).reshape_as(ref)
        cos = F.cosine_similarity(gpu, ref)
        print("GPU top two", gpu.topk(2))
        print("cosine per prefix", cos)
        margin = ref.amax(-1) - ref.gather(1, gpu.argmax(-1, keepdim=True)).flatten()
        if not ((cos > 0.999).all() and (margin < 0.1).all()):
            raise SystemExit("GPU predictions disagree with the CPU reference")


if __name__ == "__main__":
    main()
