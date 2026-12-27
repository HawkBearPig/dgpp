"""Small CPU oracle for the Hy4.1 serialized fixture. Requires NumPy.

Use explicit, expanded keys and values, dense score masks and a token loop
over routed experts. None of the device layouts or page arithmetic enter
this calculation. See docs/hy41_flash_plan.md for the pinned forward.
"""
import argparse
import json
import os
from pathlib import Path
import struct

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np


DTYPES = {"BF16": "<u2", "F32": "<f4", "I32": "<i4", "U8": "u1", "F8_E4M3": "u1"}


def bf(x):
    bits = np.asarray(x, dtype=np.float32).view(np.uint32)
    return ((bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000).view(np.float32)


def read_weights(path):
    with path.open("rb") as f:
        size, = struct.unpack("<Q", f.read(8))
        entries = json.loads(f.read(size))
        data = f.read()
    out = {}
    for key, item in entries.items():
        kind = item["dtype"]
        start, end = item["data_offsets"]
        v = np.frombuffer(data[start:end], dtype=DTYPES[kind])
        if kind == "BF16":
            v = (v.astype(np.uint32) << 16).view(np.float32)
        out[key] = v.reshape(item["shape"])
    return out


class Checkpoint:
    """Memory-map individual shards and materialize only the rows in use.

    A full expert stack or Engram head cannot be converted to FP32 on a
    single GB10. Basic indexing selects slices before the conversion.
    """
    def __init__(self, directory):
        self.directory = directory
        self.map = json.loads((directory / "model.safetensors.index.json").read_text())["weight_map"]
        self.headers = {}
        self.shards = {}
        self.views = {}

    def __getitem__(self, name):
        if name in self.views:
            return self.views[name]
        path = self.directory / self.map[name]
        if path not in self.headers:
            with path.open("rb") as f:
                size, = struct.unpack("<Q", f.read(8))
                self.headers[path] = (8 + size, json.loads(f.read(size)))
            self.shards[path] = np.memmap(path, mode="r", dtype="u1")
        base, header = self.headers[path]
        item = header[name]
        kind = item["dtype"]
        start, end = item["data_offsets"]
        dtype = DTYPES[kind]
        array = self.shards[path][base + start:base + end].view(dtype).reshape(item["shape"])
        if array.nbytes != end - start:
            raise ValueError(f"invalid shape for {name}")
        if kind != "BF16":
            return array
        if name.endswith(("embedding.embedding.weight", ".experts.down_proj", ".experts.gate_up_proj",
                          "embed_tokens.weight")):
            self.views[name] = BfRows(array)
            return self.views[name]
        return widen(array)


def widen(array):
    return (array.astype(np.uint32) << 16).view(np.float32)


class BfRows:
    def __init__(self, array):
        self.array = array

    def __getitem__(self, index):
        return widen(self.array[index])


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def inverse(x, eps):
    return 1 / np.sqrt((x * x).mean(axis=-1, keepdims=True) + eps)


def rms(x, weight, eps=1e-5):
    return bf(bf(x * inverse(x, eps)) * weight)


def e4m3_round_trip(x):
    scale = bf(np.maximum(abs(x).max(axis=-1, keepdims=True), 1e-12) / 448)
    a = np.clip(abs(bf(x / scale)), 0, 448)
    # The exponent floor also gives the E4M3 subnormal step of 2^-9.
    step = np.exp2(np.maximum(-6, np.frexp(a)[1].astype(np.float32) - 1) - 3)
    q = np.copysign(np.rint(a / step) * step, x)
    return bf(x + bf(bf(q * scale) - x))


def engram(ids, residual, cfg, w, layer):
    def weight(key):
        return w[f"model.layers.{layer}.engram_layer.{key}"]

    vocab = np.array(cfg["engram_layer_head_vocab_sizes"][str(layer + 1)]).ravel()
    pad = cfg["engram_pad_id"]
    table = weight("lookup_table")
    rng = np.random.default_rng(cfg["engram_seed"] + 10007 * (layer + 1))
    mult = rng.integers(0, (2**63 - 1) // len(table) // 2, size=3, dtype=np.int64) * 2 + 1
    history = np.pad(ids, (2, 0), constant_values=pad)
    hash_base = table[np.lib.stride_tricks.sliding_window_view(history, 3)[:, ::-1]] * mult
    mixed = np.bitwise_xor.accumulate(hash_base, axis=1)
    idx = mixed[:, [1, 2]].repeat(8, axis=1) % vocab + (vocab.cumsum() - vocab)
    rows = e4m3_round_trip(weight("multi_head_embedding.embedding.weight")[idx])
    gain = np.stack([weight(f"lookup_per_head_norms.{i}.weight") for i in range(16)])
    eps = np.finfo(np.float32).eps
    x = rms(rows, gain, eps).reshape(len(ids), -1)

    def project(name):
        return bf(x @ weight(name + ".weight").T + weight(name + ".bias"))

    value = rms(project("value_proj"), weight("unified_pre_gamma"), eps)
    out = residual.copy()
    for i in range(4):
        k = rms(project(f"key_projs.{i}"), weight(f"norm_key.{i}.weight"), eps)
        q = rms(residual[:, i, :], weight(f"norm_query.{i}.weight"), eps)
        product = bf(bf(bf(k * q).sum(-1, keepdims=True)) * cfg["hidden_size"] ** -0.5)
        gate = bf(sigmoid(np.sign(product) * bf(np.sqrt(np.maximum(abs(product), 1e-6)))))
        delta = bf(bf(value * gate) + bf(value * weight(f"unified_per_hc_scales.{i}")))
        out[:, i] = bf(out[:, i] + np.where((ids == pad)[:, None], 0, delta))
    return out


def mix(x, prefix, w, cfg, final=False):
    flat = x.reshape(len(x), -1)
    logits = (flat @ w[prefix + "fn"].T) * inverse(flat, cfg["rms_norm_eps"])
    scale = np.repeat(w[prefix + "scale"], 4)
    gates = sigmoid(logits * scale + w[prefix + "base"])
    collapsed = bf((x * (gates[:, :4, None] + cfg["hc_eps"])).sum(axis=1))
    if final:
        return collapsed
    return collapsed, cfg["hc_magnitude"] * gates[:, 4:, None] + cfg["hc_eps"]


def rotate(x, theta):
    half = x.shape[-1] // 2
    angle = np.arange(len(x))[:, None, None] * theta ** (-np.arange(half) / half)
    a, b = x[..., ::2], x[..., 1::2]
    c, s = np.cos(angle), np.sin(angle)
    return bf(np.stack([a * c - b * s, a * s + b * c], axis=-1).reshape(x.shape))


def attention(x, layer, w, cfg):
    t = len(x)
    kind = cfg["layer_types"][layer]
    window = kind == "sliding_attention"
    theta = cfg["rope_parameters"][kind]["rope_theta"]
    heads = cfg["swa_num_attention_heads" if window else "num_attention_heads"]
    a, r, d = (cfg[k] for k in ("qk_nope_head_dim", "qk_rope_head_dim", "v_head_dim"))

    def weight(key):
        return w[f"model.layers.{layer}.self_attn.{key}"]

    def linear(x, key):
        return bf(x @ weight(key + ".weight").T)

    q = rms(linear(x, "q_a_proj"), weight("q_a_layernorm.weight"))
    q = linear(q, "q_b_proj").reshape(t, heads, a + r)
    q[..., a:] = rotate(q[..., a:], theta)
    kv = linear(x, "kv_a_proj_with_mqa")
    latent = rms(kv[:, :-r], weight("kv_a_layernorm.weight"))
    expanded = linear(latent, "kv_b_proj").reshape(t, heads, a + d)
    rotor = rotate(kv[:, None, -r:], theta).repeat(heads, axis=1)
    k = np.concatenate([expanded[:, :, :a], rotor], axis=-1)
    v = expanded[:, :, a:]
    # The end-to-end fixture stays below the index budget. The dedicated
    # sparse selection test covers the first excluded group and longer runs.
    assert window or t <= cfg["index_topk"]
    scores = bf(np.einsum("qhd,khd->hqk", q, k)) / np.sqrt(a + r)
    distance = np.arange(t)[:, None] - np.arange(t)
    valid = (distance >= 0) & (distance < (cfg["sliding_window"] if window else t))
    scores = np.where(valid, scores, -np.inf)
    sink = np.broadcast_to(weight("learnable_sink_param")[:, None, None], (heads, t, 1))
    scores = np.concatenate([scores, sink], axis=-1)
    prob = np.exp(scores - scores.max(-1, keepdims=True))
    prob = bf((prob / prob.sum(-1, keepdims=True))[:, :, :-1])
    y = bf(np.einsum("hqk,khd->qhd", prob, v)).reshape(t, -1)
    return linear(bf(y * bf(sigmoid(linear(x, "linear_gate")))), "o_proj")


E2M1 = np.array([0., .5, 1., 1.5, 2., 3., 4., 6.], dtype=np.float32)


def nvfp4_matrix(weight, expert, projection):
    """Decode the stored nibble pairs, E4M3 block multipliers and FP32 tensor scalar."""
    key = f"experts.{expert}.{projection}_proj."
    codes = weight(key + "weight")
    pairs = np.stack((codes & 15, codes >> 4), axis=-1)
    values = np.where(pairs < 8, 1, -1).astype(np.float32) * E2M1[pairs & 7]
    blocks = weight(key + "weight_scale")
    assert (blocks < 127).all()
    exponent = (blocks >> 3).astype(np.int32)
    scale = np.ldexp((blocks & 7).astype(np.float32) + 8 * (exponent != 0),
                     np.maximum(exponent, 1) - 10)
    return (values.reshape(*blocks.shape, 16) * scale[..., None]).reshape(len(codes), -1).astype(
        np.float32) * weight(key + "weight_scale_2")


def nvfp4_activation(x, calibration):
    """Quantize/dequantize in groups of 16, rounding ties to the even code."""
    groups = x.reshape(-1, 16)
    maximum = abs(groups).max(axis=-1, keepdims=True)
    scaled = np.minimum(maximum / (6 * calibration), 448)
    step = np.exp2(np.maximum(-6, np.frexp(scaled)[1].astype(np.float32) - 1) - 3)
    block = np.rint(scaled / step) * step * calibration
    normalized = abs(groups) * np.divide(1., block, out=np.zeros_like(block), where=block > 0)
    midpoint = (E2M1[1:] + E2M1[:-1]) * .5
    code = np.searchsorted(midpoint, normalized)
    ties = (code % 2 == 1) & (normalized == midpoint[np.minimum(code, 6)])
    return np.copysign(E2M1[code + ties] * block, groups).reshape(x.shape)


def nvfp4_routes(w, cfg, output):
    """Feed exact rows to the routed branch alone, independent of attention and the router."""
    def weight(key):
        return w["model.layers.1.mlp." + key]

    t, e, k, r = 155, 16, 4, 128
    row, col = np.indices((t, r))
    latent = ((row * 5 + col * 13 + row * col) % 67 - 33).astype(np.float32) / 8
    gu_scale = max(weight(f"experts.{i}.{p}_proj.input_scale").item()
                   for i in range(e) for p in ("gate", "up"))
    down_scale = max(weight(f"experts.{i}.down_proj.input_scale").item() for i in range(e))
    latent = nvfp4_activation(latent, gu_scale)
    row, j = np.indices((t, k))
    ids = np.where(row % 11, k - 1 - j, (row * 7 + j * 3) % e)
    limit = cfg["swiglu_limit"]
    expected = np.zeros_like(latent)
    for expert in range(e):
        indices, slot = np.nonzero(ids == expert)
        gate, up = (bf(latent[indices] @ nvfp4_matrix(weight, expert, p).T) for p in ("gate", "up"))
        gate = np.minimum(gate, limit)
        act = bf(bf(gate * sigmoid(gate)) * np.clip(up, -limit, limit))
        down = nvfp4_activation(act, down_scale) @ nvfp4_matrix(weight, expert, "down").T
        expected[indices] += down * ((k - slot[:, None]).astype(np.float32) / 8)
    expected[3::19] = 0
    bf(expected).tofile(output)


def feed_forward(x, layer, w, cfg, nvfp4=False):
    def weight(key):
        return w[f"model.layers.{layer}.mlp.{key}"]

    def swiglu(gate, up):
        return bf(bf(gate * sigmoid(gate)) * up)

    prefix = "" if layer == 0 else "shared_experts."
    gate, up = (bf(x @ weight(prefix + p + "_proj.weight").T) for p in ("gate", "up"))
    shared = bf(swiglu(gate, up) @ weight(prefix + "down_proj.weight").T)
    if layer == 0:
        return rms(shared, weight("post_fc2_norm.weight"))
    scores = sigmoid(x @ weight("gate.weight").T)
    priority = scores + weight("gate.e_score_correction_bias")
    routes = np.argsort(-priority, axis=1)[:, :cfg["num_experts_per_tok"]]
    latent = bf(x @ weight("routed_expert_down_proj.weight").T)
    limit = cfg["swiglu_limit"]
    if nvfp4:
        def calibration(*projections):
            return max(weight(f"experts.{e}.{proj}_proj.input_scale").item()
                       for e in range(cfg["n_routed_experts"]) for proj in projections)

        latent = nvfp4_activation(latent, calibration("gate", "up"))
        down_scale = calibration("down")
    routed = np.zeros_like(latent)
    for i, choices in enumerate(routes):
        weights = scores[i, choices]
        weights = weights / weights.sum() * cfg["routed_scaling_factor"]
        for expert, coefficient in zip(choices, weights):
            if nvfp4:
                gate, up = (bf(nvfp4_matrix(weight, expert, proj) @ latent[i])
                            for proj in ("gate", "up"))
            else:
                gu = bf(weight("experts.gate_up_proj")[expert] @ latent[i])
                gate, up = np.split(gu, 2)
            act = swiglu(np.minimum(gate, limit), np.clip(up, -limit, limit))
            if nvfp4:
                down = nvfp4_matrix(weight, expert, "down")
                routed[i] += coefficient * (down @ nvfp4_activation(act, down_scale))
            else:
                routed[i] += coefficient * bf(weight("experts.down_proj")[expert] @ act)
    out = bf(bf(routed) @ weight("routed_expert_up_proj.weight").T)
    return rms(bf(shared + out), weight("combine_output_norm.weight"))


def forward(cfg, w, ids, output=None, nvfp4=False, stages=None):
    state = np.repeat(w["model.embed_tokens.weight"][ids, None, :], 4, axis=1)
    for i in range(cfg["num_hidden_layers"]):
        p = f"model.layers.{i}."
        if i + 1 in cfg["engram_layer_ids"]:
            state = engram(ids, state, cfg, w, i)
        x, gate = mix(state, p + "hc_attn_layer.hc_pre.hc_", w, cfg)
        y = attention(rms(x, w[p + "input_layernorm.weight"]), i, w, cfg)
        state = bf(state + gate * rms(y, w[p + "self_attn.post_proj_norm.weight"])[:, None])
        x, gate = mix(state, p + "hc_mlp_layer.hc_pre.hc_", w, cfg)
        y = feed_forward(rms(x, w[p + "post_attention_layernorm.weight"]), i, w, cfg, nvfp4)
        state = bf(state + gate * y[:, None])
        if stages:
            native = widen(np.fromfile(stages, "<u2", state.size)).reshape(state.shape)
            relative = np.linalg.norm(native - state) / np.linalg.norm(state)
            print(f"layer {i} relative L2 with identical inputs {relative:.6f}")
            assert relative < 0.03
            state = native
        elif output:
            state.tofile(output)
        else:
            print(f"layer {i} RMS {np.sqrt(np.mean(state**2)):.6f}", flush=True)
    last = mix(state, "model.hc_head.hc_head_", w, cfg, final=True)
    hidden = rms(last, w["model.norm.weight"])
    logits = hidden @ w["lm_head.weight"].T
    assert np.isfinite(logits).all() and logits.std() > 0
    if stages:
        native = np.fromfile(stages, "<f4", logits.size).reshape(logits.shape)
        assert not stages.read(1)
        assert np.linalg.norm(native - logits) < 0.03 * np.linalg.norm(logits)
        np.testing.assert_array_equal(native.argmax(axis=-1), logits.argmax(axis=-1))
    elif output:
        hidden.tofile(output)
        logits.tofile(output)
    return logits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--check-stages", action="store_true",
                        help="compare each layer on the native forward's incoming residual streams")
    parser.add_argument("--checkpoint", action="store_true",
                        help="read only, predict the top five next tokens for 'The capital of France is'")
    args = parser.parse_args()
    directory = args.directory
    root = json.loads((directory / "config.json").read_text())
    cfg = root["text_config"]
    nvfp4 = root.get("quantization_config", {}).get("quant_algo") == "NVFP4"
    if args.checkpoint:
        ids = np.array([802, 8778, 299, 12749, 341])
        logits = forward(cfg, Checkpoint(directory), ids, nvfp4=nvfp4)[-1]
        top = np.argsort(-logits)[:5]
        print(json.dumps({"ids": top.tolist(), "logits": logits[top].tolist()}))
    else:
        if cfg["hidden_size"] != 128 or cfg["vocab_size"] != 256:
            parser.error("use --checkpoint for a real checkpoint")
        w = read_weights(directory / "model.safetensors")
        ids = (np.arange(13) * 37 + 11) % 251
        if args.check_stages:
            with (directory / "native.bin").open("rb") as stages:
                forward(cfg, w, ids, nvfp4=nvfp4, stages=stages)
            return
        if nvfp4:
            nvfp4_routes(w, cfg, directory / "routes.bin")
        with (directory / "reference.bin").open("wb") as output:
            forward(cfg, w, ids, output, nvfp4)


if __name__ == "__main__":
    main()
