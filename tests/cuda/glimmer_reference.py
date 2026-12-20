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


def weight(w, key):
    byte = w[key + ".weight"]
    if byte.dtype == np.float32:
        return byte
    code = np.stack((byte & 15, byte >> 4), -1).reshape(len(byte), -1)
    scale = e4(w[key + ".weight_scale"]).repeat(16, axis=1)
    return (FP4[code % 8] * np.where(code < 8, 1, -1) * scale * w[key + ".weight_scale_2"]).astype(np.float32)


def make_hybrid(root):
    # Keep the toy checkpoint's exact weights while making the four QKVG
    # multipliers distinct. One exponent step in E4M3 compensates for a
    # factor of two in the projection scale. This isolates loader and
    # kernel errors from unrelated changes to the activation distribution.
    dst = Path(str(root) + "_hybrid")
    dst.mkdir(exist_ok=True)
    config = json.loads((root / "config.json").read_text())
    layers = config["quantization_config"]["quantized_layers"] = {}
    weights = load(root / "model.safetensors")
    tensors = {}
    for name, value in weights.items():
        if name.endswith(".input_scale"):
            continue
        key, suffix = name.rsplit(".", 1)
        if key in ("lm_head", "model.language_model.embed_tokens"):
            if suffix == "weight":
                tensors[name] = weight(weights, key)
        elif key + ".weight_scale_2" in weights:
            layers[key] = dict(quant_algo="W4A16_NVFP4", group_size=16)
            shift = {"k_proj": 1, "v_proj": 2, "gate_proj": -1}.get(key.split(".")[-1], 0)
            if suffix == "weight_scale_2":
                value = np.ldexp(value, shift)
            elif suffix == "weight_scale":
                value = (value.astype(np.int16) - 8 * shift).astype(np.uint8)
            tensors[name] = value
        else:
            tensors[name] = value
    header, data = {}, bytearray()
    for name, value in tensors.items():
        if value.dtype == np.float32 and not name.endswith(".weight_scale_2"):
            value = (bf(value).view(np.uint32) >> 16).astype("<u2")
            dtype = "BF16"
        elif name.endswith(".weight_scale_2"):
            dtype = "F32"
        else:
            dtype = "F8_E4M3" if name.endswith(".weight_scale") else "U8"
        begin = len(data)
        data.extend(value.tobytes())
        header[name] = dict(dtype=dtype, shape=list(value.shape), data_offsets=[begin, len(data)])
    h = json.dumps(header).encode()
    (dst / "model.safetensors").write_bytes(len(h).to_bytes(8, "little") + h + data)
    (dst / "config.json").write_text(json.dumps(config))
    (dst / "generation_config.json").write_bytes((root / "generation_config.json").read_bytes())


def reference(root, native):
    w = load(root / "model.safetensors")
    ids = [13, 254, 8, 155, 31, 9, 44, 112, 17]
    length = len(ids)

    def linear(x, key):
        matrix = weight(w, key)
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
    state = norm(bf(weight(w, "model.language_model.embed_tokens")[ids]), 1e-5)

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
    logits = 20 * np.tanh((hidden @ weight(w, "lm_head").T) * .19611613513818404 / 20)
    check("logits", np.fromfile(f, "<f4").reshape(logits.shape), logits)
    f.close()


if __name__ == "__main__":
    directory = Path(sys.argv[1])
    if "--make-hybrid" in sys.argv:
        make_hybrid(directory)
        sys.exit(0)
    for use_native in (False, True):
        reference(directory, use_native)
    reference(Path(str(directory) + "_hybrid"), False)
