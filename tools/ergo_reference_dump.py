#!/usr/bin/env python3
"""Ergo reference comparison on an EXL3 pack.

Runs Amazon's Hugging Face Transformers implementation of Ergo
(transformers.models.ergo.modeling_ergo: ErgoDecoderLayer and the modules
under it) one layer at a time on the weights an EXL3 pack decodes to, and
compares it with a state dump the engine writes for one prompt.

The pack is decoded here, from the format rules alone
(docs/deepseek_v41_flash_exl3_plan.md sections 2.1 and 2.2): the trellis
bit stream of each 16x16 tile, the mul1 codebook, the tile order, the two
128-point Hadamard rotations and the per-channel factors,
W = D_suh . H_K . w_inner . H_N . D_svh with the HF weight W^T. The
reconstruction runs in fp32, is rounded to fp16 (the dtype the quantizer's
own reconstruction returns) and cast to the branch dtype.

Dtypes follow the reference: the residual stream fp32, the branches in
bfloat16, norms, gates and the router's accumulation in fp32.

Per layer, teacher-forced on the engine's states:
  attention half    on the engine's layer input, against the engine's
                    state after the attention residual gate
  feed-forward half on the engine's state after the attention gate,
                    against the engine's state after the layer
  router            the reference's top-k set on that input against the
                    engine's route ids, with the reference's 8th/9th key
                    margin on rows that differ, and the route weights
A free-running reference chain (its own states from the embedding on) gives
the final-state error and the head's top-1 agreement.

Routed experts are decoded only where a row routes to them. A layer's
decoded experts sit in Amazon's ErgoExperts module built for that subset,
with the router's ids remapped on the way in.

Engine dump (little-endian): int32 [T, hidden, layers, moe_layers, top_k],
int64 ids[T], fp32 embedded rows [T, hidden], per layer fp32 state after
the attention gate and fp32 state after the layer, then per MoE layer
int32 route ids [T, top_k] (ascending) and fp32 route weights [T, top_k].

Usage:
  ergo_reference_dump.py compare --pack DIR --dump FILE [--layers N]
      [--from-layer K] [--device cpu|cuda] [--out JSON] [--attn eager|sdpa]
      [--branch-dtype bfloat16|float32] [--threads N] [--max-experts N]
  ergo_reference_dump.py validate --pack DIR [--source REPO]
      [--layer L --expert E] [--out JSON]
"""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import glob
import json
import math
import os
import struct
import sys
import time
import urllib.request

import numpy as np
import torch

BLOCK = 128  # the Hadamard block
TILE = 16    # a trellis tile's side
MUL1 = 0x83DCD12D


def log(*a):
    print(*a, flush=True)


# ---------------------------------------------------------------- the pack

_NP = {"F32": "<f4", "F16": "<f2", "BF16": "<u2", "I16": "<i2", "I32": "<i4", "I64": "<i8", "U8": "u1"}


class SafeFile:
    """A safetensors file read with pread (thread-safe, no mapping kept)."""

    def __init__(self, path):
        self.path = path
        self.fd = os.open(path, os.O_RDONLY)
        n = struct.unpack("<Q", os.pread(self.fd, 8, 0))[0]
        self.header = json.loads(os.pread(self.fd, n, 8))
        self.meta = self.header.pop("__metadata__", {})
        self.base = 8 + n

    def close(self):
        os.close(self.fd)

    def __contains__(self, key):
        return key in self.header

    def shape(self, key):
        return tuple(self.header[key]["shape"])

    def _read(self, off, n):
        buf = bytearray(n)
        got = 0
        view = memoryview(buf)
        while got < n:
            r = os.preadv(self.fd, [view[got:got + (1 << 30)]], off + got)
            if r <= 0:
                raise IOError(f"{self.path}: short read")
            got += r
        return buf

    def array(self, key):
        e = self.header[key]
        a, b = e["data_offsets"]
        arr = np.frombuffer(self._read(self.base + a, b - a), dtype=_NP[e["dtype"]])
        return arr.reshape(e["shape"])

    def rows(self, key, idx):
        """Rows `idx` of a 2-D tensor, without reading the rest."""
        e = self.header[key]
        rows, cols = e["shape"]
        dt = np.dtype(_NP[e["dtype"]])
        out = np.empty((len(idx), cols), dtype=dt)
        for i, r in enumerate(idx):
            assert 0 <= r < rows
            out[i] = np.frombuffer(self._read(self.base + e["data_offsets"][0] + r * cols * dt.itemsize,
                                              cols * dt.itemsize), dtype=dt)
        return out

    def tensor(self, key):
        """A native tensor in its own dtype (BF16 as torch.bfloat16)."""
        arr = self.array(key)
        if self.header[key]["dtype"] == "BF16":
            return torch.from_numpy(arr.view(np.int16).copy()).view(torch.bfloat16)
        return torch.from_numpy(arr.copy())

    def quad(self, name):
        """The four tensors of a quantized matrix: trellis I16 [K/16, N/16, 16 bits], suh F16 [K], svh F16 [N], mul1."""
        tr = self.array(name + ".trellis")
        suh = self.array(name + ".suh")
        svh = self.array(name + ".svh")
        mul = int(self.array(name + ".mul1").reshape(-1)[0]) & 0xFFFFFFFF
        kt, nt, w = tr.shape
        if w % 16 or not 1 <= w // 16 <= 8:
            raise ValueError(f"{name}: trellis width {w} is not 16 x an integer bit width")
        if kt * TILE != suh.shape[0] or nt * TILE != svh.shape[0] or suh.shape[0] % BLOCK or svh.shape[0] % BLOCK:
            raise ValueError(f"{name}: trellis {tr.shape} does not match suh {suh.shape} / svh {svh.shape}")
        return tr, suh, svh, mul


# ------------------------------------------------------------ EXL3 decoder

def mul1_table(mul=MUL1):
    """The codebook: value of every 16-bit state, 65,536 fp16 numbers.
    x = state * mul mod 2^32, h = fp16 pattern 0x6400 + byte sum of x, value = fp16(h * fp16(0x1eee) + fp16(0xc931))."""
    s = np.arange(65536, dtype=np.uint64)
    x = (s * np.uint64(mul)) & np.uint64(0xFFFFFFFF)
    bsum = (x & 0xFF) + ((x >> 8) & 0xFF) + ((x >> 16) & 0xFF) + ((x >> 24) & 0xFF)
    h = (np.uint64(0x6400) + bsum).astype(np.uint16).view(np.float16).astype(np.float64)
    kinv = float(np.array([0x1EEE], dtype=np.uint16).view(np.float16)[0])
    kbias = float(np.array([0xC931], dtype=np.uint16).view(np.float16)[0])
    return (h * kinv + kbias).astype(np.float16)  # the product and sum are exact in double: one rounding


def tile_maps(bits):
    """For each tile element (r, c) in row-major order: the three raw byte indices that cover its 16-bit state
    and the right shift that aligns it.

    Position p of a tile is element r = (t % 4) * 2 + {0, 1, 8, 9}[j % 4], c = t / 4 + 8 * (j / 4) with t = p / 8,
    j = p % 8. The tile's bytes, taken as little-endian uint32 words, are a bit stream MSB-first; position p's
    state is its bits [(p + 1) bits - 16, (p + 1) bits) modulo the stream length."""
    nbytes, length = 32 * bits, 256 * bits
    p = np.arange(256)
    t, j = p // 8, p % 8
    r = (t % 4) * 2 + np.array([0, 1, 8, 9])[j % 4]
    c = t // 4 + 8 * (j // 4)
    slot = r * TILE + c
    assert np.array_equal(np.sort(slot), np.arange(256))
    start = ((p + 1) * bits - 16) % length
    first, off = start // 8, start % 8

    def raw(s):  # stream byte s (MSB-first) -> index into the stored bytes (little-endian uint32 words)
        s = s % nbytes
        return 4 * (s // 4) + 3 - (s % 4)

    at = np.empty(256, dtype=np.int64)
    at[slot] = p
    gather = np.stack([raw(first), raw(first + 1), raw(first + 2)])[:, at]
    shift = (8 - off)[at]
    return gather, shift


class Exl3Codec:
    def __init__(self, device):
        self.device = torch.device(device)
        h = torch.ones(1, 1, dtype=torch.float64)
        while h.shape[0] < BLOCK:
            h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
        self.had = (h / math.sqrt(BLOCK)).to(self.device, torch.float32)  # Sylvester, symmetric, orthonormal
        self._lut, self._maps = {}, {}

    def lut(self, mul):
        if mul not in self._lut:
            self._lut[mul] = torch.from_numpy(mul1_table(mul).astype(np.float32)).to(self.device)
        return self._lut[mul]

    def maps(self, bits):
        if bits not in self._maps:
            g, s = tile_maps(bits)
            self._maps[bits] = (torch.from_numpy(g).to(self.device),
                                torch.from_numpy(s.astype(np.int32)).to(self.device).unsqueeze(1))
        return self._maps[bits]

    def inner(self, trellis, mul):
        """trellis int16 [KT, NT, 16 bits] (host array) -> the decoded values w_inner fp32 [KT * 16, NT * 16]."""
        kt, nt, w = trellis.shape
        bits = w // 16
        raw = torch.from_numpy(np.ascontiguousarray(trellis).view(np.uint8).reshape(kt * nt, 32 * bits)).to(self.device)
        raw = raw.t().contiguous()  # [bytes, tiles]
        g, shift = self.maps(bits)
        v = raw.index_select(0, g[0]).to(torch.int32) << 16
        v |= raw.index_select(0, g[1]).to(torch.int32) << 8
        v |= raw.index_select(0, g[2]).to(torch.int32)
        state = torch.bitwise_right_shift(v, shift) & 0xFFFF  # [256 elements (r, c), tiles]
        vals = self.lut(mul).index_select(0, state.reshape(-1))
        return vals.view(TILE, TILE, kt, nt).permute(2, 0, 3, 1).reshape(kt * TILE, nt * TILE)

    def weight(self, trellis, suh, svh, mul):
        """W = D_suh . H_K . w_inner . H_N . D_svh in fp32, [K, N] = (in, out)."""
        w = self.inner(trellis, mul)
        k, n = w.shape
        w = torch.matmul(self.had, w.view(k // BLOCK, BLOCK, n)).reshape(k, n // BLOCK, BLOCK)
        w = torch.matmul(w, self.had).reshape(k, n)
        w *= torch.from_numpy(suh.astype(np.float32)).to(self.device).unsqueeze(1)
        w *= torch.from_numpy(svh.astype(np.float32)).to(self.device).unsqueeze(0)
        return w

    def weight_chunks(self, quad, max_elems=1 << 26):
        """Yields (n0, n1, W[:, n0:n1]) over whole output blocks, so a large matrix never sits whole in fp32."""
        tr, suh, svh, mul = quad
        k, n = suh.shape[0], svh.shape[0]
        step = max(BLOCK, (max_elems // k) // BLOCK * BLOCK)
        for n0 in range(0, n, step):
            n1 = min(n, n0 + step)
            yield n0, n1, self.weight(tr[:, n0 // TILE:n1 // TILE], suh, svh[n0:n1], mul)


def to_branch(w, dtype):
    """The fp32 reconstruction as the reference holds it: rounded to fp16, then cast to the branch dtype."""
    return w if dtype == torch.float32 else w.to(torch.float16).to(dtype)


def linear_weight(codec, quad, dtype):
    """A quantized matrix as an nn.Linear weight [N, K] in `dtype`."""
    k, n = quad[1].shape[0], quad[2].shape[0]
    out = torch.empty(n, k, dtype=dtype, device=codec.device)
    for n0, n1, w in codec.weight_chunks(quad):
        out[n0:n1] = to_branch(w, dtype).t()
    return out


def bits_of(quad):
    return quad[0].shape[2] // 16


# ------------------------------------------------------ the reference layer

class ExpertSubset(torch.nn.Module):
    """Stands where ErgoMoE holds its ErgoExperts: Amazon's ErgoExperts built for the experts a batch routes to,
    the router's ids remapped to that subset on the way in. The forward that runs is ErgoExperts.forward."""

    def __init__(self):
        super().__init__()
        self.inner = None
        self.remap = None

    def forward(self, hidden_states, top_k_index, top_k_weights):
        local = self.remap[top_k_index]
        if bool((local < 0).any()):
            raise RuntimeError("a row routes to an expert that was not decoded")
        return self.inner(hidden_states, local, top_k_weights)


class Reference:
    def __init__(self, pack, args):
        from transformers.models.ergo.configuration_ergo import ErgoConfig
        from transformers.models.ergo.modeling_ergo import ErgoRotaryEmbedding

        self.pack = pack
        self.device = torch.device(args.device)
        self.dtype = {"bfloat16": torch.bfloat16, "float32": torch.float32}[args.branch_dtype]
        self.threads = args.threads
        self.max_experts = args.max_experts
        raw = json.load(open(os.path.join(pack, "config.json")))
        self.quant = raw.pop("quantization_config", {})
        self.config = ErgoConfig.from_dict(raw)
        self.config._attn_implementation = args.attn
        self.config._experts_implementation = "eager"  # ErgoExpertProjections.forward as written in modeling_ergo.py
        self.codec = Exl3Codec(self.device)
        self.rot = ErgoRotaryEmbedding(self.config).to(self.device)
        self.ctx = None

    def context(self, tokens):
        """Masks and rotary tables the way ErgoModel.forward builds them for one row of `tokens` positions."""
        if self.ctx is None or self.ctx[0] != tokens:
            from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
            dummy = torch.zeros(1, tokens, 1, dtype=torch.float32, device=self.device)
            pos = torch.arange(tokens, device=self.device).unsqueeze(0)
            kw = dict(config=self.config, inputs_embeds=dummy, attention_mask=None, cache=None, position_ids=pos)
            masks = {"full_attention": create_causal_mask(**kw),
                     "sliding_attention": create_sliding_window_causal_mask(**kw)}
            pe = {lt: self.rot(dummy, pos, lt) for lt in self.rot.rope_type}
            self.ctx = (tokens, masks, pe, pos)
        return self.ctx[1:]

    def open_layer(self, idx):
        return SafeFile(os.path.join(self.pack, f"layer-{idx:03d}.safetensors"))

    def build_layer(self, idx, sf):
        """ErgoDecoderLayer with the pack's tensors under transformers' key mapping (conversion_mapping "ergo").
        A sparse layer comes back with an empty ExpertSubset; load_experts fills it."""
        from transformers.models.ergo.modeling_ergo import ErgoDecoderLayer

        p = f"layers.{idx}."
        sparse = self.config.mlp_layer_types[idx] != "dense"
        dev, dt = self.device, self.dtype
        bits = {}

        def native(name):
            return sf.tensor(p + name).to(dev)

        def lin(name):
            q = sf.quad(p + name)
            bits[name] = bits_of(q)
            return linear_weight(self.codec, q, dt)

        sd = {
            "input_layernorm.weight": native("attention_norm.weight"),
            "post_attention_layernorm.weight": native("post_attention_norm.weight"),
            "pre_feedforward_layernorm.weight": native("ffn_norm.weight"),
            "post_feedforward_layernorm.weight": native("post_ffn_norm.weight"),
            "attention_residual_gate.weight": native("post_attention_residual.scale"),
            "feedforward_residual_gate.weight": native("post_ffn_residual.scale"),
            "self_attn.qkv_proj.weight": lin("attention.wqkv"),
            "self_attn.o_proj.weight": lin("attention.wo"),
            "self_attn.q_norm.weight": native("attention.q_norm.weight"),
            "self_attn.k_norm.weight": native("attention.k_norm.weight"),
        }
        if sparse:
            sd.update({
                "mlp.gate.linear.weight": native("feed_forward.gate_kernel").t().contiguous().float(),
                "mlp.gate.e_score_correction_bias": native("feed_forward.router_bias"),
                "mlp.shared_experts.up_proj.weight": lin("feed_forward.shared_up_proj"),
                "mlp.shared_experts.down_proj.weight": lin("feed_forward.shared_down_proj"),
                "mlp.shared_experts.norm.weight": native("feed_forward.shared_expert_output_norm.scale"),
            })
        else:
            sd.update({
                "mlp.up_proj.weight": lin("feed_forward.up"),
                "mlp.down_proj.weight": lin("feed_forward.down"),
            })
        for k, v in sd.items():
            want = dt if k.endswith(("_proj.weight",)) else torch.float32
            assert v.dtype == want, (k, v.dtype)
        with torch.device("meta"):
            layer = ErgoDecoderLayer(self.config, idx)
        if sparse:
            layer.mlp.experts = ExpertSubset()
        res = layer.load_state_dict(sd, strict=True, assign=True)
        assert not res.missing_keys and not res.unexpected_keys, res
        layer.eval()
        return layer, sparse, bits

    def load_experts(self, layer, idx, sf, expert_ids, bits):
        """Decode the routed experts `expert_ids` of layer `idx` into Amazon's ErgoExperts for that subset."""
        from transformers.models.ergo.modeling_ergo import ErgoExperts

        cfg, dev, dt = self.config, self.device, self.dtype
        n = len(expert_ids)
        hid, mid = cfg.hidden_size, cfg.moe_intermediate_size
        layer.mlp.experts.inner = layer.mlp.experts.remap = None  # the previous group goes before this one is held
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        up = torch.empty(n, hid, mid, dtype=dt, device=dev)
        down = torch.empty(n, mid, hid, dtype=dt, device=dev)
        p = f"layers.{idx}.feed_forward."
        seen = {"up_proj": set(), "down_proj": set()}

        def fetch(job):
            i, e, which = job
            return i, which, sf.quad(f"{p}{which}.{e}")

        def decode(i, which, q):
            seen[which].add(bits_of(q))
            with torch.inference_mode():  # per thread
                w = self.codec.weight(*q)
                (up if which == "up_proj" else down)[i].copy_(to_branch(w, dt))

        jobs = [(i, e, which) for i, e in enumerate(expert_ids) for which in ("up_proj", "down_proj")]
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.threads) as pool:
            if dev.type == "cpu":
                # one decode per worker thread, each on one core
                torch.set_num_threads(1)
                try:
                    list(pool.map(lambda j: decode(*fetch(j)), jobs))
                finally:
                    torch.set_num_threads(self.threads)
            else:
                for i, which, q in pool.map(fetch, jobs):
                    decode(i, which, q)
        for which, key in (("up_proj", "expert_up"), ("down_proj", "expert_down")):
            assert len(seen[which]) == 1, f"layer {idx} {which}: mixed bit widths {seen[which]}"
            bits[key] = seen[which].pop()

        sub = copy.deepcopy(cfg)
        sub.num_experts = n
        with torch.device("meta"):
            experts = ErgoExperts(sub)
        ids = torch.tensor(expert_ids, dtype=torch.long, device=dev)
        scale = sf.tensor(p + "expert_output_norm.scale").to(dev)
        res = experts.load_state_dict({"up_proj": up, "down_proj": down, "post_expert_norm.weight": scale[ids]},
                                      strict=True, assign=True)
        assert not res.missing_keys and not res.unexpected_keys, res
        experts.eval()
        remap = torch.full((cfg.num_experts,), -1, dtype=torch.long, device=dev)
        remap[ids] = torch.arange(n, device=dev)
        layer.mlp.experts.inner, layer.mlp.experts.remap = experts, remap

    # ErgoDecoderLayer.forward in its two halves (the same statements, split at the attention gate's output).
    def attn_half(self, layer, lt, h):
        masks, pe, pos = self.context(h.shape[1])
        branch = layer.self_attn.o_proj.weight.dtype
        x = layer.input_layernorm(h).to(branch)
        x, _ = layer.self_attn(hidden_states=x, position_embeddings=pe.get(lt), attention_mask=masks[lt],
                               cache=None, position_ids=pos)
        x = layer.post_attention_layernorm(x.float())
        return layer.attention_residual_gate(x, h)

    def ffn_half(self, layer, h):
        branch = layer.self_attn.o_proj.weight.dtype
        x = layer.pre_feedforward_layernorm(h).to(branch)
        x = layer.mlp(x)
        x = layer.post_feedforward_layernorm(x.float())
        return layer.feedforward_residual_gate(x, h)

    def whole(self, layer, lt, h):
        masks, pe, pos = self.context(h.shape[1])
        return layer(h, position_embeddings=pe.get(lt), attention_mask=masks[lt], cache=None, position_ids=pos)

    def route(self, layer, h):
        """ErgoTopkRouter on the feed-forward half's input: (logits fp32 [T, E], weights [T, k], ids [T, k])."""
        branch = layer.self_attn.o_proj.weight.dtype
        x = layer.pre_feedforward_layernorm(h).to(branch)
        return layer.mlp.gate(x)

    def ffn_streams(self, layer, idx, sf, streams, routes, bits):
        """The feed-forward half of a sparse layer on several [1, T, H] streams. Experts are decoded for all rows
        at once when their number fits --max-experts, else for groups of rows."""
        tokens = streams[0].shape[1]
        rows = [(s, t) for t in range(tokens) for s in range(len(streams))]
        groups, cur, cur_set = [], [], set()
        for s, t in rows:
            e = set(routes[s][t].tolist())
            if cur and len(cur_set | e) > self.max_experts:
                groups.append((cur, sorted(cur_set)))
                cur, cur_set = [], set()
            cur.append((s, t))
            cur_set |= e
        groups.append((cur, sorted(cur_set)))
        decoded = sorted(set().union(*[set(g[1]) for g in groups]))
        if len(groups) == 1:
            self.load_experts(layer, idx, sf, groups[0][1], bits)
            outs = [self.ffn_half(layer, h) for h in streams]
        else:
            outs = [torch.empty_like(h) for h in streams]
            for members, experts in groups:
                self.load_experts(layer, idx, sf, experts, bits)
                for s in range(len(streams)):
                    ts = [t for ss, t in members if ss == s]
                    if ts:
                        outs[s][:, ts] = self.ffn_half(layer, streams[s][:, ts])
        return outs, decoded, len(groups)


# ---------------------------------------------------------- the engine dump

class EngineDump:
    def __init__(self, path):
        self.path = path
        size = os.path.getsize(path)
        with open(path, "rb") as f:
            self.tokens, self.hidden, self.layers, self.moe_layers, self.top_k = struct.unpack("<5i", f.read(20))
        t, h = self.tokens, self.hidden
        off = 20
        self.ids = np.memmap(path, "<i8", "r", off, (t,))
        off += 8 * t
        self.emb = np.memmap(path, "<f4", "r", off, (t, h))
        off += 4 * t * h
        self.states = np.memmap(path, "<f4", "r", off, (self.layers, 2, t, h))
        off += 4 * self.layers * 2 * t * h
        self.route_at = off
        if size != off + self.moe_layers * 8 * t * self.top_k:
            raise ValueError(f"{path}: size {size} does not match its header "
                             f"[{t}, {h}, {self.layers}, {self.moe_layers}, {self.top_k}]")

    def after_attn(self, layer):
        return np.array(self.states[layer, 0])

    def after_layer(self, layer):
        return np.array(self.states[layer, 1])

    def routes(self, moe_index):
        t, k = self.tokens, self.top_k
        off = self.route_at + moe_index * 8 * t * k
        ids = np.array(np.memmap(self.path, "<i4", "r", off, (t, k)))
        w = np.array(np.memmap(self.path, "<f4", "r", off + 4 * t * k, (t, k)))
        return ids, w


# ------------------------------------------------------------------ compare

def row_err(a, b):
    """Per-row |a - b| / |b| over [.., T, H] states: (median, mean, max, per-row values)."""
    a, b = a.reshape(-1, a.shape[-1]).double(), b.reshape(-1, b.shape[-1]).double()
    r = ((a - b).square().sum(-1) / b.square().sum(-1)).sqrt()
    return r.median().item(), r.mean().item(), r.max().item(), r


def stats(prefix, a, b, into):
    med, mean, mx, r = row_err(a, b)
    into[prefix + "_median"], into[prefix + "_mean"], into[prefix + "_max"] = med, mean, mx
    into[prefix + "_argmax_row"] = int(r.argmax())
    return r


def compare_routes(layer, logits, w_ref, idx_ref, eng_ids, eng_w, factor, into):
    """The reference router's choice on the engine's feed-forward input against the engine's routes."""
    dev = logits.device
    eng_ids = torch.from_numpy(eng_ids.astype(np.int64)).to(dev)
    eng_w = torch.from_numpy(eng_w).to(dev)
    top_k = idx_ref.shape[1]
    scores = logits.sigmoid()
    keys = scores + layer.mlp.gate.e_score_correction_bias
    order = idx_ref.sort(dim=1)
    ref_ids, ref_w = order.values, w_ref.gather(1, order.indices)
    s = scores.gather(1, ref_ids)
    ref_w32 = s / (s.sum(dim=-1, keepdim=True) + 1e-20) * factor  # the router's weights before its bf16 rounding
    ranked = keys.sort(dim=1, descending=True).values
    margin = ranked[:, top_k - 1] - ranked[:, top_k]
    same = (ref_ids == eng_ids).all(dim=1)
    diff = (~same).nonzero().flatten()
    into["engine_ids_ascending"] = bool((eng_ids[:, 1:] > eng_ids[:, :-1]).all())
    into["route_rows_diff"] = int(diff.numel())
    into["route_margin_min_all_rows"] = margin.min().item()
    if diff.numel():
        deficit = ranked[diff, top_k - 1] - keys[diff].gather(1, eng_ids[diff]).min(dim=1).values
        swapped = [(len(set(eng_ids[r].tolist()) - set(ref_ids[r].tolist()))) for r in diff.tolist()]
        into["route_diff_rows"] = diff.tolist()
        into["route_diff_margin_min"] = margin[diff].min().item()
        into["route_diff_margin_max"] = margin[diff].max().item()
        # how far below the reference's cut the engine's lowest pick scores, in the reference's own keys
        into["route_diff_engine_deficit_max"] = deficit.max().item()
        into["route_diff_experts_swapped_max"] = max(swapped)
    if bool(same.any()):
        into["route_weight_rel_max"] = ((eng_w[same] - ref_w[same]).abs() / ref_w[same].abs()).max().item()
        into["route_weight_rel_max_vs_fp32"] = ((eng_w[same] - ref_w32[same]).abs() / ref_w32[same].abs()).max().item()
    return same


def kind_of(lt, sparse):
    return ("slide" if lt == "sliding_attention" else "full") + "/" + ("moe" if sparse else "dense")


def widths_of(bits, sparse):
    att = f"{bits['attention.wqkv']}{bits['attention.wo']}"
    if sparse:
        return f"a{att} s{bits['feed_forward.shared_up_proj']}{bits['feed_forward.shared_down_proj']} " \
               f"u{bits['expert_up']} d{bits['expert_down']}"
    return f"a{att} u{bits['feed_forward.up']} d{bits['feed_forward.down']}"


HEADER = ("  L kind        widths        | attention half: med     mean      max | feed-forward half: med  mean      max |"
          " routes: diff  margin min..max   w rel max | free-run med   max | exp   s")


def layer_line(r):
    route = " " * 44
    if "route_rows_diff" in r:
        if r["route_rows_diff"]:
            m = f"{r['route_diff_margin_min']:.1e}..{r['route_diff_margin_max']:.1e}"
        else:
            m = "-"
        route = f"{r['route_rows_diff']:4d}/{r['rows']:<3d} {m:>18s}   {r.get('route_weight_rel_max', float('nan')):9.2e}"
    return (f"{r['layer']:3d} {r['kind']:<11s} {r['widths']:<13s} | {r['attn_median']:19.3e} {r['attn_mean']:9.3e} "
            f"{r['attn_max']:9.3e} | {r['ffn_median']:17.3e} {r['ffn_mean']:9.3e} {r['ffn_max']:9.3e} | {route} |"
            f" {r['free_median']:9.3e} {r['free_max']:9.3e} | {r.get('experts_decoded', 0):3d} {r['seconds']:4.0f}")


def head_logits(ref, top, states):
    """lm_head(norm(state)) for each [T, H] fp32 state, with Amazon's ErgoRMSNorm and ErgoLinearWithFP32Output
    (the state rounded to the head's dtype, fp32 accumulation). The head is decoded in output ranges."""
    from transformers.models.ergo.modeling_ergo import ErgoLinearWithFP32Output, ErgoRMSNorm

    dev, dt = ref.device, ref.dtype
    cfg = ref.config
    norm = ErgoRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
    norm.load_state_dict({"weight": top.tensor("norm.weight")}, strict=True)
    norm = norm.to(dev).eval()
    normed = [norm(s) for s in states]
    quad = top.quad("output")
    out = [torch.empty(s.shape[0], cfg.vocab_size, dtype=torch.float32, device=dev) for s in states]
    for n0, n1, w in ref.codec.weight_chunks(quad):
        with torch.device("meta"):
            head = ErgoLinearWithFP32Output(cfg.hidden_size, n1 - n0, cast_input_to_weight_dtype=True)
        head.load_state_dict({"weight": to_branch(w, dt).t().contiguous()}, strict=True, assign=True)
        for o, x in zip(out, normed):
            o[:, n0:n1] = head(x)
    return out, bits_of(quad)


def cmd_compare(args):
    import transformers

    torch.set_num_threads(args.threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    t_start = time.time()
    pack = resolve_pack(args.pack)
    dump = EngineDump(args.dump)
    ref = Reference(pack, args)
    cfg = ref.config
    dev = ref.device
    assert (dump.hidden, dump.layers, dump.top_k) == (cfg.hidden_size, cfg.num_hidden_layers, cfg.num_experts_per_tok), \
        "the dump's header does not match the pack's config"
    sparse_layers = [i for i, k in enumerate(cfg.mlp_layer_types) if k != "dense"]
    assert dump.moe_layers == len(sparse_layers)
    n_layers = cfg.num_hidden_layers if args.layers is None else min(args.layers, cfg.num_hidden_layers)
    ids = [int(i) for i in dump.ids]
    widths = ref.quant.get("widths", {})

    report = {
        "pack": pack, "dump": os.path.abspath(args.dump), "tokens": dump.tokens, "ids": ids,
        "layers_compared": n_layers, "device": str(dev),
        "reference": {
            "implementation": "transformers.models.ergo.modeling_ergo (ErgoDecoderLayer, ErgoAttention, ErgoMoE, "
                              "ErgoTopkRouter, ErgoExperts, ErgoResidualGate, ErgoRMSNorm, ErgoLinearWithFP32Output)",
            "transformers": transformers.__version__, "torch": torch.__version__,
            "attention": args.attn, "experts": "eager (ErgoExpertProjections.forward)",
            "residual_stream": "float32", "branch_dtype": args.branch_dtype,
            "norms_gates_router_accumulation": "float32",
            "weights": "EXL3 decoded by this tool in float32" +
                       ("" if ref.dtype == torch.float32 else ", rounded to float16, cast to " + args.branch_dtype),
            "masks": "create_causal_mask / create_sliding_window_causal_mask, one row, no padding, no cache",
        },
        "layers": [],
    }
    log(f"pack {pack}")
    log(f"dump {args.dump}: {dump.tokens} tokens, hidden {dump.hidden}, {dump.layers} layers "
        f"({dump.moe_layers} MoE), top-k {dump.top_k}")
    log(f"reference: transformers {transformers.__version__} modeling_ergo, torch {torch.__version__}, {dev}, "
        f"attention {args.attn}, experts eager; residual stream fp32, branches {args.branch_dtype} "
        f"({report['reference']['weights']}), norms / gates / router sums fp32")

    with torch.inference_mode():
        # the embedding
        top = SafeFile(os.path.join(pack, "top.safetensors"))
        emb_ref = top.rows("tok_embeddings.weight", ids)
        emb_eng = np.array(dump.emb)
        exact = bool(np.array_equal(emb_ref.view(np.uint32), emb_eng.view(np.uint32)))
        report["embedding"] = {"bit_exact": exact, "max_abs_diff": float(np.abs(emb_ref - emb_eng).max()),
                               "rows_differing": int((emb_ref != emb_eng).any(axis=1).sum())}
        log(f"embedding: dump rows {'==' if exact else '!='} tok_embeddings.weight[ids] "
            f"(bit-exact {exact}, max abs diff {report['embedding']['max_abs_diff']:.3e})")

        first = args.from_layer
        if first == 0:
            free = torch.from_numpy(emb_ref.copy()).to(dev).unsqueeze(0)  # the reference's own chain
            eng_prev = torch.from_numpy(emb_eng).to(dev).unsqueeze(0)
            seed = "the embedding"
        else:
            # a partial run: the free-running chain starts from the engine's state at the first layer compared
            eng_prev = torch.from_numpy(dump.after_layer(first - 1)).to(dev).unsqueeze(0)
            free = eng_prev.clone()
            seed = f"the engine's state after layer {first - 1}"
        report["first_layer"], report["free_chain_seed"] = first, seed
        log(HEADER)
        for idx in range(first, n_layers):
            t0 = time.time()
            lt = cfg.layer_types[idx]
            sf = ref.open_layer(idx)
            layer, sparse, bits = ref.build_layer(idx, sf)
            eng_attn = torch.from_numpy(dump.after_attn(idx)).to(dev).unsqueeze(0)
            eng_out = torch.from_numpy(dump.after_layer(idx)).to(dev).unsqueeze(0)
            r = {"layer": idx, "kind": kind_of(lt, sparse), "rows": dump.tokens}

            # attention half, teacher-forced on the engine's layer input
            ref_attn = ref.attn_half(layer, lt, eng_prev)
            stats("attn", eng_attn, ref_attn, r)
            # ... and relative to what the branch itself adds to the stream
            carried = layer.attention_residual_gate(torch.zeros_like(eng_prev), eng_prev)
            r["attn_branch_median"] = row_err(eng_attn - carried, ref_attn - carried)[0]

            free_in = free
            free_attn = ref.attn_half(layer, lt, free)

            if sparse:
                logits, w_ref, idx_ref = ref.route(layer, eng_attn)
                eng_ids, eng_w = dump.routes(sparse_layers.index(idx))
                same = compare_routes(layer, logits, w_ref, idx_ref, eng_ids, eng_w, cfg.moe_routed_scaling_factor, r)
                _, _, idx_free = ref.route(layer, free_attn)
                (ref_out, free), decoded, groups = ref.ffn_streams(layer, idx, sf, [eng_attn, free_attn],
                                                                   [idx_ref.cpu(), idx_free.cpu()], bits)
                r["experts_decoded"], r["expert_groups"] = len(decoded), groups
            else:
                same, groups = None, 1
                ref_out = ref.ffn_half(layer, eng_attn)
                free = ref.ffn_half(layer, free_attn)

            per_row = stats("ffn", eng_out, ref_out, r)
            carried = layer.feedforward_residual_gate(torch.zeros_like(eng_attn), eng_attn)
            r["ffn_branch_median"] = row_err(eng_out - carried, ref_out - carried)[0]
            if same is not None and bool(same.any()) and not bool(same.all()):
                r["ffn_max_rows_same_routes"] = per_row[same].max().item()
            stats("free", eng_out, free, r)

            if groups == 1 and not args.no_split_check:
                # the two halves above against ErgoDecoderLayer.forward itself, on the free-running input
                whole = ref.whole(layer, lt, free_in)
                r["halves_equal_layer_forward"] = bool(torch.equal(whole, free))
                if not r["halves_equal_layer_forward"]:
                    r["halves_vs_layer_forward_max_abs"] = (whole - free).abs().max().item()

            r["bits"] = bits
            r["widths"] = widths_of(bits, sparse)
            # One dense width for every layer, or a list of one a layer (the 3.08 bpw pack).
            dense = widths.get("dense") if widths else None
            if isinstance(dense, list):
                dense = dense[idx]
            want = [dense] * 4 if widths else None
            if widths and sparse:
                got = [bits["attention.wqkv"], bits["attention.wo"], bits["feed_forward.shared_up_proj"],
                       bits["feed_forward.shared_down_proj"], bits["expert_up"], bits["expert_down"]]
                want = want + [widths["expert_up"][idx], widths["expert_down"][idx]]
                r["widths_match_config"] = got == want
            elif widths:
                got = [bits["attention.wqkv"], bits["attention.wo"], bits["feed_forward.up"], bits["feed_forward.down"]]
                r["widths_match_config"] = got == want
            r["seconds"] = time.time() - t0
            report["layers"].append(r)
            log(layer_line(r))
            eng_prev = eng_out
            sf.close()
            del layer
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            if args.out:
                write_json(args.out, report)

        last = n_layers - 1
        final = {"after_layer": last}
        stats("free_state", eng_prev, free, final)
        log(f"free-running reference chain (from {seed}) against the engine after layer {last}: per-row |engine - ref| / |ref| "
            f"median {final['free_state_median']:.3e} mean {final['free_state_mean']:.3e} max {final['free_state_max']:.3e}")
        if n_layers == cfg.num_hidden_layers:
            (lg_eng, lg_ref), head_bits = head_logits(ref, top, [eng_prev[0], free[0]])
            top1_eng, top1_ref = lg_eng.argmax(-1), lg_ref.argmax(-1)
            agree = (top1_eng == top1_ref)
            final["head_bits"] = head_bits
            final["top1_agree"], final["top1_rows"] = int(agree.sum()), dump.tokens
            final["top1_disagree_rows"] = (~agree).nonzero().flatten().tolist()
            final["logit_rel_err_last_row"] = ((lg_eng[-1] - lg_ref[-1]).norm() / lg_ref[-1].norm()).item()
            tok = load_tokenizer(pack)
            for name, lg in (("engine", lg_eng), ("reference", lg_ref)):
                v, i = lg[-1].topk(5)
                final[f"top5_last_{name}"] = [{"id": int(a), "logit": float(b), "text": decode(tok, int(a))}
                                              for a, b in zip(i, v)]
            log(f"head ({head_bits} bits) on norm(final state): top-1 agreement {final['top1_agree']}/{dump.tokens} "
                f"positions" + (f", rows that differ {final['top1_disagree_rows']}" if not bool(agree.all()) else ""))
            for name in ("engine", "reference"):
                log(f"  last position top-5, {name:<9s}: " + "  ".join(
                    f"{e['id']}{'' if e['text'] is None else ' ' + json.dumps(e['text'], ensure_ascii=False)} {e['logit']:.3f}"
                    for e in final[f"top5_last_{name}"]))
        report["final"] = final
        top.close()

    report["seconds"] = time.time() - t_start
    L = report["layers"]
    worst_a = max(L, key=lambda r: r["attn_max"])
    worst_f = max(L, key=lambda r: r["ffn_max"])
    report["summary"] = {
        "attn_median_max_over_layers": max(r["attn_median"] for r in L),
        "ffn_median_max_over_layers": max(r["ffn_median"] for r in L),
        "attn_max": worst_a["attn_max"], "attn_max_layer": worst_a["layer"],
        "ffn_max": worst_f["ffn_max"], "ffn_max_layer": worst_f["layer"],
        "route_rows_diff_total": sum(r.get("route_rows_diff", 0) for r in L),
        "layers_with_route_diff": [r["layer"] for r in L if r.get("route_rows_diff")],
        # checked only where a layer's experts were held in one group
        "halves_equal_layer_forward_all": all(r["halves_equal_layer_forward"] for r in L
                                              if "halves_equal_layer_forward" in r),
        "halves_checked_layers": sum("halves_equal_layer_forward" in r for r in L),
        "widths_match_config_all": all(r.get("widths_match_config", True) for r in L),
    }
    s = report["summary"]
    log(f"summary: attention half median up to {s['attn_median_max_over_layers']:.3e}, max {s['attn_max']:.3e} "
        f"(layer {s['attn_max_layer']}); feed-forward half median up to {s['ffn_median_max_over_layers']:.3e}, "
        f"max {s['ffn_max']:.3e} (layer {s['ffn_max_layer']}); rows with a different route set "
        f"{s['route_rows_diff_total']} in layers {s['layers_with_route_diff']}; halves == layer forward "
        f"{s['halves_equal_layer_forward_all']} on the {s['halves_checked_layers']} of {len(L)} layers checked; "
        f"widths match config {s['widths_match_config_all']}; "
        f"{report['seconds']:.0f} s on {dev}")
    if args.out:
        write_json(args.out, report)
        log(f"wrote {args.out}")


def write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def resolve_pack(path):
    path = os.path.expanduser(path)
    if not os.path.exists(os.path.join(path, "config.json")):
        hits = sorted(glob.glob(os.path.join(path, "snapshots", "*", "config.json")))
        if len(hits) != 1:
            raise SystemExit(f"{path}: no config.json and not a hub cache folder with one snapshot")
        path = os.path.dirname(hits[0])
    return os.path.realpath(path)


def load_tokenizer(pack):
    path = os.path.join(pack, "tokenizer.json")
    if not os.path.exists(path):
        return None
    try:
        from tokenizers import Tokenizer
        return Tokenizer.from_file(path)
    except Exception:
        return None


def decode(tok, token_id):
    return None if tok is None else tok.decode([token_id], skip_special_tokens=False)


# ----------------------------------------------------------------- validate

def http_range(repo, name, start, count):
    """Bytes [start, start + count) of a file of a public Hugging Face repo. No credentials are sent."""
    url = f"https://huggingface.co/{repo}/resolve/main/{name}"
    out = bytearray()
    step = 32 << 20
    while len(out) < count:
        lo = start + len(out)
        hi = min(start + count, lo + step) - 1
        req = urllib.request.Request(url, headers={"Range": f"bytes={lo}-{hi}", "User-Agent": "curl/8"})
        with urllib.request.urlopen(req, timeout=300) as r:
            out += r.read()
    return bytes(out)


def remote_header(repo, name):
    n = struct.unpack("<Q", http_range(repo, name, 0, 8))[0]
    return json.loads(http_range(repo, name, 8, n)), 8 + n


def bf16_to_f32(buf):
    return (np.frombuffer(buf, dtype="<u2").astype(np.uint32) << 16).view(np.float32)


def cmd_validate(args):
    """The decoder against the format's own statistics and against the BF16 checkpoint the pack was made from."""
    torch.set_num_threads(args.threads)
    pack = resolve_pack(args.pack)
    codec = Exl3Codec("cpu")
    lut = mul1_table()
    out = {"pack": pack, "source": args.source,
           "codebook": {"distinct_values": int(np.unique(lut).size), "min": float(lut.min()), "max": float(lut.max()),
                        "mean": float(lut.astype(np.float64).mean()), "var": float(lut.astype(np.float64).var())},
           "matrices": []}
    log(f"codebook: {out['codebook']['distinct_values']} distinct fp16 values in [{out['codebook']['min']:.4f}, "
        f"{out['codebook']['max']:.4f}], mean {out['codebook']['mean']:.4f}, variance {out['codebook']['var']:.4f}")
    L, E = args.layer, args.expert
    deep = args.deep_layer
    cases = [  # (pack file, quad name, source shard, source tensor, source layout, expert)
        (L, f"layers.{L}.feed_forward.up_proj.{E}", f"layers.{L}.feed_forward.up_proj", "E_in_out", E),
        (L, f"layers.{L}.feed_forward.down_proj.{E}", f"layers.{L}.feed_forward.down_proj", "E_in_out", E),
        (deep, f"layers.{deep}.feed_forward.up_proj.{E}", f"layers.{deep}.feed_forward.up_proj", "E_in_out", E),
        (L, f"layers.{L}.attention.wo", f"layers.{L}.attention.wo.weight", "out_in", None),
        (L, f"layers.{L}.feed_forward.shared_up_proj", f"layers.{L}.feed_forward.shared_up_proj", "in_out", None),
    ]
    headers = {}
    log("matrix                                      bits  K x N         inner min/max     mean    var   "
        "rel RMS vs BF16  (as bf16)  max|err|/max|w|  permuted control")
    for layer, name, src_name, layout, expert in cases:
        sf = SafeFile(os.path.join(pack, f"layer-{layer:03d}.safetensors"))
        quad = sf.quad(name)
        sf.close()
        tr, suh, svh, mul = quad
        k, n = suh.shape[0], svh.shape[0]
        inner = codec.inner(tr, mul)
        w = codec.weight(*quad)  # [K, N]
        shard = "model-%05d-of-00065.safetensors" % (layer + 2)
        if shard not in headers:
            headers[shard] = remote_header(args.source, shard)
        hdr, base = headers[shard]
        e = hdr[src_name]
        assert e["dtype"] == "BF16", e
        if layout == "E_in_out":
            assert e["shape"][1:] == [k, n], (e["shape"], k, n)
            src = bf16_to_f32(http_range(args.source, shard, base + e["data_offsets"][0] + expert * k * n * 2, k * n * 2))
            src = src.reshape(k, n)
        elif layout == "in_out":
            assert e["shape"] == [k, n], (e["shape"], k, n)
            src = bf16_to_f32(http_range(args.source, shard, base + e["data_offsets"][0], k * n * 2)).reshape(k, n)
        else:
            assert e["shape"] == [n, k], (e["shape"], k, n)
            src = bf16_to_f32(http_range(args.source, shard, base + e["data_offsets"][0], k * n * 2)).reshape(n, k).T
        src = torch.from_numpy(np.ascontiguousarray(src))
        rel = ((w - src).double().norm() / src.double().norm()).item()
        wb = to_branch(w, torch.bfloat16).float()
        rel_b = ((wb - src).double().norm() / src.double().norm()).item()
        # control: the same decode with the tile order ignored (stream order as row-major)
        kt, nt = k // TILE, n // TILE
        g, _ = tile_maps(bits_of(quad))
        t, j = np.arange(256) // 8, np.arange(256) % 8
        slot = ((t % 4) * 2 + np.array([0, 1, 8, 9])[j % 4]) * TILE + t // 4 + 8 * (j // 4)
        wrong = inner.view(kt, TILE, nt, TILE).permute(0, 2, 1, 3).reshape(kt, nt, 256)[:, :, torch.from_numpy(slot)]
        wrong = wrong.view(kt, nt, TILE, TILE).permute(0, 2, 1, 3).reshape(k, n)
        wrong = torch.matmul(codec.had, wrong.view(k // BLOCK, BLOCK, n)).reshape(k, n // BLOCK, BLOCK)
        wrong = torch.matmul(wrong, codec.had).reshape(k, n)
        wrong = wrong * torch.from_numpy(suh.astype(np.float32)).unsqueeze(1) * torch.from_numpy(svh.astype(np.float32))
        rel_wrong = ((wrong - src).double().norm() / src.double().norm()).item()
        m = {"name": name, "bits": bits_of(quad), "K": k, "N": n, "mul1": f"0x{mul:08X}",
             "inner_min": inner.min().item(), "inner_max": inner.max().item(), "inner_mean": inner.mean().item(),
             "inner_var": inner.var().item(), "rel_rms_vs_bf16": rel, "rel_rms_vs_bf16_after_bf16_cast": rel_b,
             "max_abs_err_over_max_abs": ((w - src).abs().max() / src.abs().max()).item(),
             "rel_rms_wrong_tile_order": rel_wrong}
        out["matrices"].append(m)
        log(f"{name:<43s} {m['bits']:4d}  {k:5d}x{n:<6d} {m['inner_min']:7.3f}/{m['inner_max']:6.3f}  {m['inner_mean']:7.4f} "
            f"{m['inner_var']:6.3f}   {rel:14.4f}  {rel_b:9.4f}  {m['max_abs_err_over_max_abs']:15.4f}  {rel_wrong:16.4f}")
    if args.out:
        write_json(args.out, out)
        log(f"wrote {args.out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    threads = max(1, min(16, (os.cpu_count() or 4) - 4))

    c = sub.add_parser("compare", help="Amazon's layers on the pack's decoded weights against an engine state dump")
    c.add_argument("--pack", required=True, help="the pack folder (or its hub cache folder)")
    c.add_argument("--dump", required=True, help="the engine's state dump")
    c.add_argument("--layers", type=int, default=None, help="compare the first N layers")
    c.add_argument("--from-layer", type=int, default=0,
                   help="start at this layer; the free-running chain then starts from the engine's state there")
    c.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    c.add_argument("--out", default=None, help="write the numbers as JSON")
    c.add_argument("--attn", choices=("eager", "sdpa"), default="eager",
                   help="the reference's attention function (eager: modeling_ergo.eager_attention_forward)")
    c.add_argument("--branch-dtype", choices=("bfloat16", "float32"), default="bfloat16",
                   help="bfloat16 is the reference's; float32 keeps the decoded weights and the branches unrounded")
    c.add_argument("--threads", type=int, default=threads)
    c.add_argument("--max-experts", type=int, default=None,
                   help="routed experts held decoded at once (134 MB each in bfloat16, 268 MB in float32); "
                        "default 256 on cpu, 96 on cuda")
    c.add_argument("--no-split-check", action="store_true",
                   help="skip checking the two halves against ErgoDecoderLayer.forward")
    c.set_defaults(fn=cmd_compare)

    v = sub.add_parser("validate", help="the decoder against the BF16 checkpoint (HTTP range requests, public repo)")
    v.add_argument("--pack", required=True)
    v.add_argument("--source", default="Amazon-FMR/Ergo-bf16")
    v.add_argument("--layer", type=int, default=1)
    v.add_argument("--deep-layer", type=int, default=35, help="a second layer, for another expert bit width")
    v.add_argument("--expert", type=int, default=0)
    v.add_argument("--threads", type=int, default=threads)
    v.add_argument("--out", default=None)
    v.set_defaults(fn=cmd_validate)

    args = ap.parse_args()
    if sys.byteorder != "little":
        raise SystemExit("this tool reads little-endian files on a little-endian host")
    if args.cmd == "compare" and args.max_experts is None:
        args.max_experts = 256 if args.device == "cpu" else 96
    args.fn(args)


if __name__ == "__main__":
    main()
