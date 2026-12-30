"""Repack a complete pilot layer, then compare both readers on every element."""

import json

import torch
from capture import WORK
from codec import unpack
from model import PREFIX, layer
from pack import Pack, native
from stream import load, save


@torch.inference_mode()
def check():
    folder = WORK / "check-pack"
    folder.mkdir(exist_ok=True)
    pack = Pack(folder)
    widths = json.loads((WORK / "plans.json").read_text())["mixed-1024"]
    state = native(77)
    for e in range(256):
        path = WORK / f"exl3-{widths[str(e)]}" / f"{e}.st"
        for name, value in load(path).items():
            state[f"mlp.experts.{e}.{name}"] = value
    save(pack.path(77), **state)
    print(
        "payload",
        sum(v.nbytes for v in state.values()),
        "file",
        pack.path(77).stat().st_size,
        flush=True,
    )
    del state
    block = layer(77, pack)
    tensors = block.state_dict()
    for name, value in native(77).items():
        assert torch.equal(tensors[name.removeprefix(PREFIX + "layers.77.")], value)
    for e in range(256):
        up, down = unpack(WORK / f"exl3-{widths[str(e)]}" / f"{e}.st")
        assert torch.equal(up.T, block.mlp.experts.gate_up_proj[e])
        assert torch.equal(down.T, block.mlp.experts.down_proj[e])
    print("verified 256 experts and all native tensors")


if __name__ == "__main__":
    check()
