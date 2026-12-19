"""Independent CPU check of the serialized Glimmer text stack, including the activation recipe."""

import json
from pathlib import Path
import sys

import numpy as np


def bf(x):
    bits = np.asarray(x, dtype=np.float32).view(np.uint32)
    return ((bits + 32767 + ((bits >> 16) & 1)) & np.uint32(0xFFFF0000)).view(np.float32)


def read_bf(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32)


def nearest(x, levels):
    # Round half-way cases to the even code.
    i = np.searchsorted((levels[1:] + levels[:-1]) / 2, x)
    return levels[i + ((i % 2 == 1) & (i + 1 < len(levels)) &
                       (2 * x == levels[i] + levels[np.minimum(i + 1, len(levels) - 1)]))]


def e4(c):
    exponent, mantissa = np.divmod(c.astype(np.int32), 8)
    return np.ldexp((exponent > 0) + mantissa / 8., np.maximum(1, exponent) - 7).astype(np.float32)


FP4 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6], dtype=np.float32)
FP8 = e4(np.arange(127))


def load(path):
    payload = path.read_bytes()
    length = int.from_bytes(payload[:8], "little")
    header = json.loads(payload[8:8 + length])
    tensors = {}
    for name, item in header.items():
        a, b = item["data_offsets"]
        dtype = {"BF16": "<u2", "F32": "<f4"}.get(item["dtype"], "u1")
        v = np.frombuffer(payload[8 + length + a:8 + length + b], dtype).reshape(item["shape"])
        tensors[name] = read_bf(v) if item["dtype"] == "BF16" else v
    return tensors


def norm(x, eps, weight=1):
    return bf(x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * weight)


def reference(root, native):
    w = load(root / "model.safetensors")
    ids = [13, 254, 8, 155, 31, 9, 44, 112, 17]
    length = len(ids)

    def weight(key):
        byte = w[key + ".weight"]
        code = np.stack((byte & 15, byte >> 4), -1).reshape(len(byte), -1)
        scale = e4(w[key + ".weight_scale"]).repeat(16, axis=1)
        return (FP4[code % 8] * np.where(code < 8, 1, -1) * scale * w[key + ".weight_scale_2"]).astype(np.float32)

    def linear(x, key):
        matrix = weight(key)
        if native and ".mlp." in key:
            g = w[key + ".input_scale"]
            group = x.reshape(length, -1, 16)
            scale = nearest(abs(group).max(-1, keepdims=True) / (6 * g), FP8) * g
            # The quantizer rounds the reciprocal to float32 before the
            # product. Direct division flips E2M1 ties on real BF16 inputs.
            inverse = np.float32(1) / np.where(scale > 0, scale, 1)
            codes = nearest(abs(group) * inverse, FP4)
            x = (np.sign(group) * codes * scale).reshape(x.shape)
        return bf(x @ matrix.T)

    def rotary(x):
        phase = np.arange(length)[:, None, None] * 500000 ** (-np.arange(64) / 64)
        left, right = np.split(x, 2, -1)
        s, c = np.sin(phase), np.cos(phase)
        return bf(np.concatenate((left * c - right * s, right * c + left * s), -1))

    path = root / ("native.bin" if native else "bf16.bin")
    f = path.open("rb")
    state = norm(bf(weight("model.language_model.embed_tokens")[ids]), 1e-5)

    def check(label, got, expected):
        error = np.linalg.norm(got - expected) / np.linalg.norm(expected)
        print(path.name, label, "relative L2", float(error))
        if not error < 1e-5:
            raise ValueError(f"{label} relative error {error}")

    for layer in range(4):
        p = f"model.language_model.layers.{layer}."
        a = p + "self_attn."

        def centered(x, name, eps):
            return norm(x, eps, 1 + w[p + name + "_layernorm.weight"])

        x = centered(state, "input", 1e-5)
        q = bf(norm(linear(x, a + "q_proj").reshape(length, 4, 128), 1e-5) * 3.87)
        k = norm(linear(x, a + "k_proj").reshape(length, 2, 128), 1e-5)
        v = linear(x, a + "v_proj").reshape(length, 2, 128)
        if layer < 3:
            q, k = rotary(q), rotary(k)
        scores = np.einsum("ihd,jhd->hij", q, k.repeat(2, axis=1)) / np.sqrt(128.)
        i, j = np.indices((length, length))
        scores[:, (j > i) | ((layer < 3) & (j <= i - 5))] = -np.inf
        exp = np.exp(scores - scores.max(-1, keepdims=True))
        probs = bf(exp) / exp.sum(-1, keepdims=True)
        attn = bf(np.einsum("hij,jhd->ihd", probs, v.repeat(2, axis=1))).reshape(length, -1)
        gated = bf(attn / (1 + np.exp(-linear(x, a + "gate_proj"))))
        state = bf(state + centered(linear(gated, a + "o_proj"), "post_attention", 1e-8))
        x = centered(state, "pre_feedforward", 1e-5)
        gate = linear(x, p + "mlp.gate_proj")
        up = linear(x, p + "mlp.up_proj")
        silu = gate / (1 + np.exp(-gate))
        activation = bf((silu if native else bf(silu)) * up)
        mlp = linear(activation, p + "mlp.down_proj")
        state = bf(state + centered(mlp, "post_feedforward", 1e-8))
        actual = read_bf(np.fromfile(f, "<u2", count=state.size)).reshape(state.shape)
        check(f"layer {layer}", actual, state)
    hidden = norm(state, 1e-5, w["model.language_model.norm.weight"])
    logits = 20 * np.tanh((hidden @ weight("lm_head").T) * .19611613513818404 / 20)
    check("logits", np.fromfile(f, "<f4").reshape(logits.shape), logits)
    f.close()


if __name__ == "__main__":
    directory = Path(sys.argv[1])
    for use_native in (False, True):
        reference(directory, use_native)
