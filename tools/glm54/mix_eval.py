"""Replay saved mixed-seven weights on matched development/reference layouts."""

from pathlib import Path

import torch
from mix_pack import OUT, MixedSeven
from pack import digest
from projection_replay import panels
from safetensors import safe_open
from stream import run


def top(keys):
    with safe_open(OUT / "top.safetensors", framework="pt", device="cuda:0") as f:
        return {k: f.get_tensor(k) for k in keys}


def check():
    torch.backends.cuda.matmul.allow_tf32 = False
    assert (
        digest(OUT / "SHA256SUMS")
        == "76d5801599a9f605b79395bc01f6240df8e93834352c726f109032341adfb7e1"
    )
    return MixedSeven(OUT)


@torch.inference_mode()
def main():
    pack = check()
    dest = Path("mix7/eval/dev")
    dev, reason = panels("dev"), panels("reason")
    rows = dev[0] + reason[0]
    sizes = dev[1] + reason[1]
    assert sizes == [311417, 124404]
    del dev, reason
    print("development", sizes, flush=True)
    run(rows, dest, packed=pack, panel_sizes=sizes, resident=True, read_top=top)
    print("dev ready", flush=True)


if __name__ == "__main__":
    main()
