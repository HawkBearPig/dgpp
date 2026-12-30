"""Differential checks across CUDA scratch boundaries and serialized trellis tiles."""

import torch
from exllamav3.modules.quant.exl3 import LinearEXL3
from exllamav3.modules.quant.exl3_lib import quantize as q
from frac45 import decode_tiles, encode_tiles, install, reconstruct, unpack


@torch.inference_mode()
def main():
    gen = torch.Generator(device="cuda").manual_seed(54)
    install()
    for count in (1, 127, 128, 129, 513):
        x = torch.randn((count, 256), generator=gen, device="cuda")
        for k in (3, 4):
            args = {"K": k + 0.5, "mul1": True}
            output, codes = encode_tiles(x, k)
            if k == 3:
                gold, indices = q.quantize_tiles_frac(x, args)
                assert torch.equal(gold, output) and torch.equal(indices, codes)
            t = q.pack_trellis(codes.view(1, count, 256), args)
            idx = unpack(t)
            assert t.nbytes == count * (32 * k + 16)
            assert torch.equal(idx[0], codes)
            assert torch.equal(decode_tiles(idx).float(), output)
            print(count, k + 0.5, "tile check passed")
    for k in (3, 4):
        args = {"K": k + 0.5, "mul1": True}
        x = torch.randn((256, 256), generator=gen, device="cuda")
        _, codes = q.quantize_tiles_frac(x, args)
        t = q.pack_trellis(codes.view(16, 16, 256), args)
        state = {"trellis": t, **q.codebook_markers(args)}
        for key in ("suh", "svh"):
            state[key] = torch.randn(
                (256,), generator=gen, dtype=torch.float16, device="cuda"
            )
        actual = reconstruct(state)
        if k == 3:
            expected = LinearEXL3(
                None, 256, 256, out_dtype=torch.half, **state
            ).get_weight_tensor()
            assert torch.equal(expected, actual)
        assert torch.isfinite(actual).all()
        print("reconstruction passed", k + 0.5)


if __name__ == "__main__":
    main()
