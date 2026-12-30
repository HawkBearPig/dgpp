"""Compare serialized expert matrices with source and direct EXL3 inference."""

import json
from pathlib import Path

import torch
from exllamav3.modules.quant.exl3 import LinearEXL3
from model import PREFIX, read
from safetensors import safe_open


@torch.inference_mode()
def main():
    torch.manual_seed(54)
    result = []
    for i in [3, 25, 26, 39, 53, 54, 65, 77]:
        with safe_open(f"baseline4/layer-{i:02}.safetensors", framework="pt") as packed:
            for e in (0, 57, 129, 255):
                root = f"{PREFIX}layers.{i}.mlp.experts.{e}."
                for proj, parts in [("gate_up", ["gate", "up"]), ("down", ["down"])]:
                    names = [root + tag + "_proj.weight" for tag in parts]
                    original = read(names)
                    base = torch.cat([original[k] for k in names]).T.float()
                    values = {
                        k: packed.get_tensor(f"mlp.experts.{e}.{proj}.{k}").cuda()
                        for k in ["trellis", "suh", "svh", "mul1"]
                    }
                    lin = LinearEXL3(None, *base.shape, **values)
                    weight = lin.get_weight_tensor()
                    x = torch.randn(
                        1, base.shape[0], dtype=torch.float16, device="cuda"
                    )
                    direct = lin.forward(x, {}, out_dtype=torch.float32)
                    decoded = x.float() @ weight.bfloat16().float()
                    err = (decoded - direct).norm() / direct.norm()
                    cos = torch.nn.functional.cosine_similarity(
                        base.flatten(), weight.float().flatten(), dim=0
                    )
                    result.append(
                        {
                            "layer": i,
                            "expert": e,
                            "matrix": proj,
                            "cosine": float(cos),
                            "direct_error": float(err),
                            "rel_weight_error": float(
                                (base - weight).norm() / base.norm()
                            ),
                        }
                    )
        print(
            i,
            min(x["cosine"] for x in result),
            max(x["direct_error"] for x in result),
            flush=True,
        )
    Path("audit/experts.json").write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
