"""Check saved BF16 outputs against Transformers' native text forward on dev rows."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch
from safetensors import safe_open
from transformers.models.glm_loop import modeling_glm_loop as glm

SOURCE = Path("bf16")
INDEX = json.loads((SOURCE / "model.safetensors.index.json").read_text())["weight_map"]
PREFIX = "model.language_model."


def load(keys):
    shards = defaultdict(list)
    for k in keys:
        shards[INDEX[k]].append(k)
    for shard, group in sorted(shards.items()):
        with safe_open(SOURCE / shard, framework="pt") as f:
            for key in group:
                yield key, f.get_tensor(key).cuda()


class StreamedLayer(torch.nn.Module):
    def __init__(self, cfg, i):
        super().__init__()
        self.cfg = cfg
        self.i = i
        prefix = f"{PREFIX}layers.{i}."
        self.keys = [k for k in INDEX if k.startswith(prefix)]
        self.prefix = prefix

    def forward(self, *args, **kwargs):
        with torch.device("meta"):
            block = glm.GlmLoopDecoderLayer(self.cfg, self.i)
        tensors = {}
        if self.i >= 3:
            for k, shape in [
                ("gate_up", (256, 4096, 6144)),
                ("down", (256, 6144, 2048)),
            ]:
                tensors[f"mlp.experts.{k}_proj"] = torch.empty(
                    shape, device="cuda", dtype=torch.bfloat16
                )
        seen = set()
        for key, w in load(self.keys):
            name = key.removeprefix(self.prefix)
            if name.startswith("mlp.experts."):
                _, _, expert, part, _ = name.split(".")
                idx = int(expert)
                assert w.dtype == torch.bfloat16
                if part == "down_proj":
                    dest = tensors["mlp.experts.down_proj"][idx]
                else:
                    dest = tensors["mlp.experts.gate_up_proj"][idx].chunk(2)[
                        ["gate_proj", "up_proj"].index(part)
                    ]
                assert dest.shape == w.shape
                dest.copy_(w)
                seen.add((idx, part))
            else:
                tensors[
                    name.replace(
                        "self_attn.indexers_proj", "self_attn.indexer.weights_proj"
                    )
                ] = w
        assert len(seen) == (768 if self.i >= 3 else 0)
        block.load_state_dict(tensors, strict=True, assign=True)
        print("loaded", self.i, flush=True)
        return block.eval()(*args, **kwargs)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("indices", nargs="+", type=int)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = torch.load("panels.pt", weights_only=True)["dev"]
    keep = torch.load("keep.pt", weights_only=True)["dev"]
    assert set(args.indices) <= set(keep)
    ids = torch.stack([data[i][1] for i in args.indices]).cuda()
    cfg = glm.GlmLoopTextConfig.from_pretrained(SOURCE)
    cfg._attn_implementation = "sdpa"
    cfg._experts_implementation = "eager"
    with torch.device("meta"):
        model = glm.GlmLoopTextModel(cfg)
    model.layers = torch.nn.ModuleList(
        [StreamedLayer(cfg, i) for i in range(cfg.num_hidden_layers)]
    )
    model.rotary_emb = glm.GlmLoopRotaryEmbedding(cfg).cuda()
    keys = [PREFIX + "embed_tokens.weight", PREFIX + "norm.weight"] + [
        f"loop_region_gate_1_{i}.{part}" for i in (0, 1) for part in ("weight", "bias")
    ]
    model.load_state_dict(
        {
            k.removeprefix(PREFIX).replace("loop_region_gate_1_", "loop_damp_gates."): w
            for k, w in load(keys)
        },
        strict=True,
        assign=True,
    )
    y = model.eval()(input_ids=ids, use_cache=False).last_hidden_state
    head = dict(load(["lm_head.weight"]))["lm_head.weight"]
    rows = []
    with safe_open("reference-dev/final.st", framework="pt") as f:
        for i, tokens, out in zip(args.indices, ids, y, strict=True):
            offset = sum(len(data[j][1]) for j in keep[: keep.index(i)])
            sl = slice(offset, offset + len(tokens))
            assert torch.equal(f.get_slice("ids")[sl], tokens.cpu())
            ref = f.get_slice("h")[sl].cuda()
            sums = torch.zeros(2, device="cuda", dtype=torch.float64)
            for a, b in zip(out[:-1].split(512), ref[:-1].split(512), strict=True):
                p, q = [
                    torch.nn.functional.linear(t, head).float().log_softmax(-1)
                    for t in (a, b)
                ]
                sums[0] += (p.exp() * (p - q)).double().sum()
                sums[1] += (p.argmax(1) != q.argmax(1)).sum()
            rows.append(
                {
                    "dev": i,
                    "length": len(tokens),
                    "hidden_equal": torch.equal(out, ref),
                    "kl": sums[0].item() / (len(tokens) - 1),
                    "disagreements": int(sums[1]),
                }
            )
    print(rows, flush=True)
    args.output.write_text(json.dumps(rows, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
