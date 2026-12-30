"""Build/read mixed-seven projection shards and separately refitted EXL3 expert shards."""

import argparse
import json
import shutil

import torch
from mix_reference import ROOT, calibration
from model import INDEX, PREFIX, read
from model import ROOT as SOURCE
from pack import Pack, digest, native, quantize
from projection_codec import compress, decode_planes
from projection_plans import PLANS, kind, width
from stream import load, run, save

OUT = ROOT / "rotated7"
HEAD = "lm_head.weight"


def category(k):
    return (
        "head" if k == HEAD else kind(k) if k.startswith(PREFIX + "layers.") else None
    )


def unpack(raw):
    result = {}
    for k, v in raw.items():
        if k.endswith(".planes"):
            key = k.removesuffix(".planes")
            assert v.shape[2] == width("rotated7", category(key))
            result[key] = decode_planes(v, raw[key + ".scale"], key != HEAD)
        elif not k.endswith(".scale"):
            result[k] = v
    return result


def write(path, state):
    payload = {}
    count = 0
    for k, v in state.items():
        tag = category(k)
        if tag and v.ndim == 2:
            bits = width("rotated7", tag)
            planes, scale = compress(v, bits, k != HEAD)
            payload[k + ".planes"] = planes
            payload[k + ".scale"] = scale
            count += 1
        else:
            payload[k] = v
    assert count == 1 if HEAD in state else count >= 8
    stage = path.with_suffix(".staging")
    save(stage, **payload)
    raw = load(stage)
    if raw.keys() != payload.keys() or any(
        not torch.equal(v, raw[k]) for k, v in payload.items()
    ):
        raise RuntimeError(f"projection readback failed {path}")
    stage.replace(path)
    print("packed", path.name, count, path.stat().st_size, flush=True)


class MixedSeven(Pack):
    def proj(self, i):
        return self.folder / f"projection-{i:02}.safetensors"

    def native_payload(self, i):
        return {}

    def first(self, i):
        state = unpack(load(self.proj(i)))
        if i >= 3:
            pre = f"{PREFIX}layers.{i}.mlp.experts."
            state.update(read(k for k in INDEX if k.startswith(pre)))
        return state

    def __call__(self, i):
        state = unpack(load(self.proj(i)))
        if i >= 3:
            state.update(super().__call__(i))
        return state

    def head(self):
        from safetensors import safe_open

        with safe_open(
            self.folder / "top.safetensors", framework="pt", device="cuda:0"
        ) as f:
            return decode_planes(
                f.get_tensor(HEAD + ".planes"), f.get_tensor(HEAD + ".scale"), False
            )


@torch.inference_mode()
def main(stage):
    torch.backends.cuda.matmul.allow_tf32 = False
    rows, _, sha, ref = calibration()
    pack = MixedSeven(OUT)
    OUT.mkdir(exist_ok=True)
    plan = {
        "format": "glm54-exl3-rotated7-v1",
        "source": "a546af7b525aac32187222e5fcff6a67ed960a08",
        "exllamav3": "b1adc573f4bd0a64d440de05f3122d172334e348",
        "calibration": sha,
        "mtp": False,
        "loop_math": "native",
        "projection": PLANS["rotated7"],
        "rotation": "signed-H128-seed54-except-head",
        "router": "bf16-lossless-bf12-at-load",
        "widths": {str(i): [[4, 4]] * 256 for i in range(3, 78)},
    }
    pack.plan = plan
    recipe = OUT / "recipe.json"
    if stage == "project":
        if not recipe.exists():
            assert not any(OUT.iterdir())
            recipe.write_text(json.dumps(plan, indent=2))
        assert json.loads(recipe.read_text()) == plan
        for f in SOURCE.iterdir():
            if f.is_file() and not f.name.startswith("model") and f.name != "README.md":
                shutil.copy2(f, OUT / f.name)
        for i in range(78):
            if not pack.proj(i).exists():
                write(pack.proj(i), native(i))
        top = OUT / "top.safetensors"
        if not top.exists():
            write(top, read(k for k in INDEX if not k.startswith(PREFIX + "layers.")))
        for i in (0, 3, 26, 53, 77):
            from projection_codec import quant

            actual = unpack(load(pack.proj(i)))
            for k, t in native(i).items():
                expected = (
                    quant(t, width("rotated7", kind(k)), True)
                    if t.ndim == 2 and kind(k)
                    else t
                )
                assert torch.equal(actual[k], expected), k
        assert torch.equal(pack.head(), quant(read([HEAD])[HEAD], 8))
        (ROOT / "project.complete").write_text(sha)
        print("projection validation passed", flush=True)
        return
    assert json.loads(recipe.read_text()) == plan
    assert (ROOT / "project.complete").read_text() == sha
    if stage == "fit":
        assert (ref / "complete").read_text() == sha
        pack.loop_reference = ref
    elif stage == "pilot":
        pack.folder = ROOT / "pilot"
        pack.folder.mkdir(exist_ok=True)
        pack.proj = lambda i: OUT / f"projection-{i:02}.safetensors"
        rows = [
            next(r for r in rows if r[0] == src)
            for src in ("ergo", "agent", "terminal", "swe")
        ]
    from fracq2 import FracQ2

    encoder = FracQ2("./ahead12.so", 296, (3, 4))
    encoder.install(quantize, verify_every=64)
    print("start", stage, sha, len(rows), sum(len(t) for _, t in rows), flush=True)
    run(
        rows,
        ROOT / (stage + "-states"),
        fit=pack.fit,
        packed=pack,
        large=True,
        loop_math="native",
        first_reader=pack.first,
        save_final=False,
        limit=4 if stage == "pilot" else 106,
    )
    stats = encoder.take_stats()
    print(stats, flush=True)
    assert stats["differing_tiles"] == 0
    if stage == "fit":
        assert all(pack.path(i).is_file() for i in range(3, 78))
        files = sorted(f for f in OUT.iterdir() if f.name != "SHA256SUMS")
        (OUT / "SHA256SUMS").write_text(
            "".join(f"{digest(f)}  {f.name}\n" for f in files)
        )
    print(stage, "complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["project", "pilot", "fit"])
    main(parser.parse_args().stage)
