"""Offline 4.5-bit EXL3 mul1 encoding and reference reconstruction."""

import ctypes
from functools import lru_cache
from pathlib import Path

import torch
from exllamav3.modules.quant.exl3_lib import quantize as q


@lru_cache(maxsize=1)
def kernel():
    lib = ctypes.CDLL(str(Path(__file__).resolve().with_name("libfrac45.so")))
    fn = lib.glm_frac
    ptr = ctypes.c_void_p
    integer = ctypes.c_int
    fn.argtypes = [integer, *([ptr] * 5), integer, integer, ptr]
    fn.restype = integer
    return fn


def encode_tiles(tiles, k):
    if (
        tiles.ndim != 2
        or tiles.shape[1] != 256
        or not tiles.is_cuda
        or tiles.dtype != torch.float32
        or k not in (3, 4)
    ):
        raise ValueError("Expected CUDA FP32 rows of 256 and K=3 or 4")
    x = tiles.contiguous()
    y = torch.empty_like(x)
    codes = torch.empty_like(x, dtype=torch.int16)
    with torch.cuda.device(x.device):
        costs, hist = q.get_temp_buffers_frac(x.device, k)
        status = kernel()(
            k,
            x.data_ptr(),
            y.data_ptr(),
            codes.data_ptr(),
            costs.data_ptr(),
            hist.data_ptr(),
            len(x),
            min(len(costs), len(hist)),
            torch.cuda.current_stream().cuda_stream,
        )
        if status:
            raise RuntimeError(f"GLM fractional encoder CUDA error {status}")
    return y, codes


def install():
    """Add one specialization to this process. Leave supported widths untouched."""
    if getattr(q.quantize_tiles_frac, "glm45", False):
        return
    original = q.quantize_tiles_frac
    kernel()

    def dispatch(tiles, args):
        if args["K"] != 4.5:
            return original(tiles, args)
        if q.quant_codebook(args) != (False, True):
            raise ValueError("4.5 requires mul1")
        return encode_tiles(tiles, 4)

    dispatch.glm45 = True
    q.quantize_tiles_frac = dispatch


def unpack(trellis):
    ka, rem = divmod(trellis.shape[-1], 16)
    if (
        rem != 8
        or ka not in (3, 4)
        or trellis.dtype != torch.int16
        or not trellis.is_cuda
    ):
        raise ValueError("Expected CUDA 3.5 or 4.5 bit trellis")
    idx = torch.empty(
        (*trellis.shape[:2], 256), device=trellis.device, dtype=torch.int16
    )
    q.ext.unpack_trellis_frac(idx, trellis.contiguous(), ka, 0xAAAA)
    return idx


def decode_tiles(idx):
    # The extension launches one grid row per tile.
    x = idx.view(-1, 256)
    out = torch.empty_like(x, dtype=torch.float16)
    for a, b in zip(x.split(32768), out.split(32768), strict=True):
        q.ext.decode(a, b, False, True)
    return out


def reconstruct(state):
    t = state["trellis"]
    if set(state) != {"trellis", "mul1", "suh", "svh"}:
        raise ValueError("Expected mul1 with explicit scales")
    k, n = t.shape[0] * 16, t.shape[1] * 16
    if state["suh"].shape != (k,) or state["svh"].shape != (n,):
        raise ValueError("Scale lengths disagree with trellis")
    raw = decode_tiles(unpack(t))
    tiles = raw[:, q.tensor_core_perm_i(t.device)]
    weight = tiles.view(k // 16, n // 16, 16, 16).permute(0, 2, 1, 3).reshape(k, n)
    weight = q.preapply_had_l_(weight, q.had_k)
    weight *= state["suh"][:, None]
    weight = q.preapply_had_r_(weight, q.had_n)
    weight *= state["svh"][None, :]
    return weight
