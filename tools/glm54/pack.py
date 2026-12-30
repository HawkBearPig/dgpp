"""Sequential GLM EXL3 candidate builder and layer reader for offline experiments."""

import argparse
import hashlib
import json
import shutil
from collections import defaultdict
from pathlib import Path

import torch
from codec import decode
from fit import ExpertFit, quantize
from mixed import rank
from model import INDEX, PREFIX, ROOT, read
from stream import load, run, save
from verify import training


def native(i):
    return read(
        k
        for k in INDEX
        if k.startswith(f"{PREFIX}layers.{i}.") and ".experts." not in k
    )


def decode_pair(payload, e):
    prefix = f"mlp.experts.{e}."
    return (
        decode(payload, prefix + "gate_up.", 6144, 4096),
        decode(payload, prefix + "down.", 2048, 6144),
    )


class Pack:
    def __init__(self, folder):
        self.folder = folder
        self.reference = None
        self.batch_size = 8

    def path(self, i):
        return self.folder / f"layer-{i:02}.safetensors"

    def __call__(self, i):
        raw = load(self.path(i))
        state = {k: v for k, v in raw.items() if ".experts." not in k}
        if i >= 3:
            for e in range(256):
                up, down = decode_pair(raw, e)
                gate, up = up.T.chunk(2)
                prefix = f"mlp.experts.{e}."
                state[prefix + "gate_proj.weight"] = gate
                state[prefix + "up_proj.weight"] = up
                state[prefix + "down_proj.weight"] = down.T
        return state

    def init(self, plan):
        self.folder.mkdir(exist_ok=True)
        manifest = self.folder / "recipe.json"
        if manifest.exists():
            if json.loads(manifest.read_text()) != plan:
                raise ValueError("Use a fresh output directory for a different plan")
        elif any(self.folder.iterdir()):
            raise ValueError("Output directory must be empty")
        else:
            manifest.write_text(json.dumps(plan, indent=2))
        self.plan = plan
        for i in range(3):
            if not self.path(i).exists():
                save(self.path(i), **native(i))
        top = self.folder / "top.safetensors"
        if not top.exists():
            save(top, **read(k for k in INDEX if not k.startswith(PREFIX + "layers.")))
        for path in ROOT.iterdir():
            if (
                path.is_file()
                and not path.name.startswith("model")
                and path.name != "README.md"
            ):
                shutil.copy2(path, self.folder / path.name)

    def choose(self, i, fitter):
        if self.reference is None:
            return self.plan["widths"][str(i)]
        choices, losses = rank(i, fitter, load(self.reference.path(i)), decode_pair)
        self.plan["widths"][str(i)] = choices
        scores = self.folder.with_name(self.folder.name + "-scores")
        scores.mkdir(exist_ok=True)
        (scores / f"{i:02}.json").write_text(json.dumps(losses))
        tmp = self.folder / "recipe.tmp"
        tmp.write_text(json.dumps(self.plan, indent=2))
        tmp.replace(self.folder / "recipe.json")
        return choices

    def native_payload(self, i):
        return {k: v.cpu() for k, v in native(i).items()}

    def fit(self, i, block, x):
        ex = block.mlp.experts
        path = self.path(i)
        if not path.exists():
            # The cycle-2 reference comes from the same calibration corpus.
            if 26 <= i < 54:
                extra = load(self.loop_reference / f"second{i}.st")["x"]
                x = torch.cat([x, extra])
                del extra
            fitter = ExpertFit(block.mlp, x, i)
            payload = self.native_payload(i)
            groups = defaultdict(list)
            for e, bits in enumerate(self.choose(i, fitter)):
                groups[tuple(bits)].append(e)
            for (a, b), experts in sorted(groups.items()):
                for j in range(0, len(experts), self.batch_size):
                    group = experts[j : j + self.batch_size]
                    ups, u = fitter.up(group, a)
                    downs, d = fitter.down(group, ups, b)
                    for e, up, down, us, ds in zip(
                        group, ups, downs, u, d, strict=True
                    ):
                        for name, state in (("gate_up", us), ("down", ds)):
                            for tag, tensor in state.items():
                                payload[f"mlp.experts.{e}.{name}.{tag}"] = (
                                    tensor.cpu().contiguous()
                                )
                        ex.gate_up_proj[e].copy_(up.T)
                        ex.down_proj[e].copy_(down.T)
                    print("fit", i, a, b, j + len(group), len(experts), flush=True)
            del fitter, x
            save(path, **payload)
            del payload
            check = True
        else:
            check = False
        # Feed only values reproduced from the serialized payload into successors.
        raw = load(path)
        for e in range(256):
            up, down = decode_pair(raw, e)
            for tensor, value in (
                (ex.gate_up_proj[e], up.T),
                (ex.down_proj[e], down.T),
            ):
                if check and not torch.equal(tensor, value):
                    raise RuntimeError(f"Readback failed at layer {i}, expert {e}")
                tensor.copy_(value)


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "--widths",
        type=Path,
        help="Layer number to 256 [gate_up,down] pairs, default uniform 4",
    )
    parser.add_argument(
        "--rank-from",
        type=Path,
        help="Rank mixed 3/4-bit upgrades using this finished 4-bit pack",
    )
    parser.add_argument("--limit", type=int, default=106, choices=range(4, 107))
    parser.add_argument("--batch-size", type=int, choices=(8, 16))
    parser.add_argument(
        "--legacy-calibration",
        action="store_true",
        help="Reproduce the archived fit only",
    )
    parser.add_argument("--loop-math", choices=("native", "fp32", "fp32-row"))
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    mode = args.loop_math or ("native" if args.legacy_calibration else "fp32")
    if args.legacy_calibration:
        path = Path("cal.pt")
        rows = training()
    else:
        path = Path("audit/native-v2.pt")
        manifest = json.loads(Path("audit/common-v2.json").read_text())
        if digest(path) != manifest["calibration_sha256"]:
            raise ValueError("Recheck calibration overlap")
        data = torch.load(path, weights_only=True)
        assert (len(data["short"]), len(data["long"])) == (1440, 360)
        rows = [(name, t) for name in ("short", "long") for t in data[name]]
    widths = (
        json.loads(args.widths.read_text())
        if args.widths
        else {str(i): [[4, 4]] * 256 for i in range(3, 78)}
    )
    assert set(widths) == {str(i) for i in range(3, 78)}
    for layer in widths.values():
        assert len(layer) == 256
        assert all(
            len(pair) == 2 and all(k in (2.5, 3, 3.5, 4, 5) for k in pair)
            for pair in layer
        )
    pack = Pack(args.folder)
    pack.batch_size = args.batch_size or (16 if args.rank_from else 8)
    plan = {
        "format": "glm54-exl3-1",
        "source": "a546af7b525aac32187222e5fcff6a67ed960a08",
        "exllamav3": "b1adc573f4bd0a64d440de05f3122d172334e348",
        "mtp": False,
        "calibration": digest(path),
        "widths": widths,
    }
    if not args.legacy_calibration or mode != "native":
        plan["loop_math"] = mode
    if args.rank_from:
        if args.widths:
            parser.error("--rank-from cannot be combined with --widths")
        reference = Pack(args.rank_from)
        metadata = json.loads((args.rank_from / "recipe.json").read_text())
        assert metadata == plan and (args.rank_from / "SHA256SUMS").is_file()
        pack.reference = reference
        plan["selector"] = "4bit-route-weighted-sse-3.55"
        plan["reference_manifest"] = digest(args.rank_from / "SHA256SUMS")
        recipe = pack.folder / "recipe.json"
        plan["widths"] = (
            json.loads(recipe.read_text())["widths"] if recipe.exists() else {}
        )
    pack.init(plan)
    if args.limit > 26:
        reference = (
            args.folder.parent / f"loop-reference-{plan['calibration']}-{mode}-seed54"
        )
        pack.loop_reference = reference
        if not all((reference / f"second{i}.st").exists() for i in range(26, 54)):
            generator = torch.Generator().manual_seed(54)
            subset = [rows[i] for i in torch.randperm(1440, generator=generator)[:256]]
            subset.extend(
                rows[1440 + i] for i in torch.randperm(360, generator=generator)[:64]
            )
            run(subset, reference, capture=True, limit=82, loop_math=mode)
    encoder = None
    if Path("ahead12.so").exists() and all(
        k in (3, 4) for layer in widths.values() for pair in layer for k in pair
    ):
        from fracq2 import FracQ2

        encoder = FracQ2("./ahead12.so", 296, (3, 4))
        encoder.install(quantize, verify_every=64)
    run(
        rows,
        args.folder.with_name(args.folder.name + "-states"),
        fit=pack.fit,
        packed=pack,
        large=True,
        loop_math=mode,
        limit=args.limit,
    )
    if encoder:
        stats = encoder.take_stats()
        print(stats)
        assert stats["differing_tiles"] == 0
    if args.limit == 106:
        if args.rank_from:
            assert len(plan["widths"]) == 75
            assert (
                sum(a * 2 + b for v in plan["widths"].values() for a, b in v) == 204480
            )
        files = sorted(p for p in args.folder.iterdir() if p.name != "SHA256SUMS")
        (args.folder / "SHA256SUMS").write_text(
            "".join(f"{digest(p)}  {p.name}\n" for p in files)
        )


if __name__ == "__main__":
    main()
