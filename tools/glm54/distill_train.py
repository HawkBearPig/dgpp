"""Local, visit-aware distillation. The downstream replay never uses teacher internals."""

import argparse
import itertools
import json
import time

import torch
from distill_capture import BANK, ROOT
from distill_data import VISITS
from distill_next import context, frozen, predict
from distill_objective import ARMS, VALIDATION, adjust, losses
from loop_math import blend
from model import CFG, glm
from pack import digest
from stream import load, save
from visit_replay import OUT
from xy_pilot import inputs


def parameters(experts, rank):
    gen = torch.Generator(device="cuda").manual_seed(54)
    params = {}
    for e in experts:
        values = {"gain": torch.zeros(6144, device="cuda")}
        if rank:
            values["left"] = (
                torch.randn(2048, rank, device="cuda", generator=gen) / 2048**0.5
            )
            values["right"] = torch.zeros(rank, 6144, device="cuda")
        params[e] = {k: torch.nn.Parameter(v) for k, v in values.items()}
    return params


def flatten(params):
    return {f"{e}.{k}": v for e, subset in params.items() for k, v in subset.items()}


def contributions(data, sl, params):
    start = sl.start
    parts = data["parts"][sl].clone().view(-1, 6144)
    changes = []
    indices = []
    for e, settings in params.items():
        sub = data["slices"][e][start]
        if sub.start == sub.stop:
            continue
        row = data[f"{e}.row"][sub] - start
        col = data[f"{e}.col"][sub]
        y = adjust(data[f"{e}.z"][sub], data[f"{e}.y"][sub], settings)
        changes.append((y * data[f"{e}.w"][sub]).to(y.dtype))
        indices.append(row * 8 + col)
    if changes:
        parts.index_copy_(0, torch.cat(indices), torch.cat(changes))
    chunks = parts.view(-1, 8, 6144)
    routed = chunks[:, 0]
    for j in range(1, 8):
        routed = routed + chunks[:, j]
    y = data["h"][sl] + (routed + data["shared"][sl])
    return blend(data["start"][sl], y, data["beta"][sl], "native")


class Study:
    def __init__(self):
        meta = json.loads((OUT / "fit.json").read_text())
        self.experts = meta["experts"]
        rows, _, _ = inputs()
        saved = load(ROOT / "inputs.st")
        assert torch.equal(saved["ids"].cpu(), torch.cat([x for _, x in rows]))
        lengths = [len(x) for _, x in rows]
        assert saved["lengths"].tolist() == lengths
        bounds = [0]
        for n in lengths:
            bounds.append(bounds[-1] + n)
        self.slices = [slice(a, b) for a, b in itertools.pairwise(bounds)]
        self.train = [i for i in range(len(rows)) if i not in VALIDATION]
        self.rotary = glm.GlmLoopRotaryEmbedding(CFG).cuda()
        self.blocks = {i: frozen(i) for i in (26, 54)}
        self.kv = load(BANK / "kv26.st")["kv"][: bounds[-1]].clone()
        self.ix = load(BANK / "index26.st")["ids"][: bounds[-1]].clone()
        self.data = {}
        for visit in VISITS:
            v = load(ROOT / (visit + ".st"))
            v["slices"] = {}
            for e in self.experts:
                starts = torch.searchsorted(
                    v[f"{e}.row"], torch.tensor(bounds, device="cuda")
                ).tolist()
                v["slices"][e] = {
                    sl.start: slice(starts[i], starts[i + 1])
                    for i, sl in enumerate(self.slices)
                }
            with torch.no_grad():
                teacher = []
                for sl in self.slices:
                    t = v["target"][sl]
                    teacher.append(
                        self.next_layer(visit, sl, t, context(self.rotary, t))
                    )
                v["teacher"] = teacher
            self.data[visit] = v
            print(
                "teacher",
                visit,
                "peak GiB",
                torch.cuda.max_memory_allocated() / 2**30,
                flush=True,
            )
        self.data["rollout"] = self.data["shifted"]
        self.baseline = {}
        with torch.no_grad():
            empty = parameters(self.experts, 0)
            for visit in (*VISITS, "rollout"):
                metrics = torch.stack(
                    [self.metrics(empty, visit, j) for j in range(len(rows))]
                )
                assert torch.isfinite(metrics).all()
                self.baseline[visit] = metrics
                print("uncorrected", visit, metrics.mean(0).tolist(), flush=True)

    def next_layer(self, visit, sl, h, ctx):
        entry = visit == "entry"
        return predict(
            self.blocks[26 if entry else 54],
            h,
            ctx,
            (self.kv[sl], self.ix[sl]) if entry else None,
        )

    def metrics(self, params, visit, j):
        sl = self.slices[j]
        data = self.data[visit]
        z = contributions(data, sl, params)
        a, r = self.next_layer(visit, sl, z, context(self.rotary, z))
        teacher = self.data["clean" if visit == "rollout" else visit]["teacher"][j]
        route, attn, misses = losses(a, r, *teacher)
        return torch.stack([route, attn, misses.float(), route.new_tensor(len(z) * 8)])

    def fit(self, arm, epochs):
        rank = 8 if arm in ("adapter", "first", "rollout", "clean") else 0
        params = parameters(self.experts, rank)
        visits = ["entry"]
        if arm != "first":
            visits.append(arm if arm in ("rollout", "clean") else "shifted")
        keys = flatten(params)
        opt = torch.optim.AdamW(
            [
                {
                    "params": [v for k, v in keys.items() if k.endswith("gain")],
                    "lr": 0.012,
                },
                {
                    "params": [v for k, v in keys.items() if not k.endswith("gain")],
                    "lr": 0.0015,
                },
            ],
            weight_decay=0.02,
        )
        weights = torch.tensor(
            {"route": [1.0, 0.0], "attn": [0.0, 1.0]}.get(arm, [0.5, 0.5]),
            device="cuda",
        )
        gen = torch.Generator().manual_seed(54)
        report = []
        best = float("inf")
        scale = {
            k: self.baseline[k][self.train, :2].mean(0).clamp_min(1e-12) for k in visits
        }
        for epoch in range(epochs):
            t0 = time.monotonic()
            for j in torch.randperm(len(self.train), generator=gen).tolist():
                i = self.train[j]
                opt.zero_grad(set_to_none=True)
                for visit in visits:
                    metric = self.metrics(params, visit, i)
                    loss = ((metric[:2] / scale[visit]) * weights).sum() / len(visits)
                    if loss.requires_grad:
                        loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    list(keys.values()), 1.0, error_if_nonfinite=True
                )
                opt.step()
            with torch.no_grad():
                score = 0.0
                val = {}
                stored = {
                    e: {k: v.bfloat16() for k, v in subset.items()}
                    for e, subset in params.items()
                }
                for visit in visits:
                    scores = torch.stack(
                        [self.metrics(stored, visit, i) for i in VALIDATION]
                    )
                    base = self.baseline[visit][list(VALIDATION)]
                    ratio = scores[:, :2].mean(0) / base[:, :2].mean(0).clamp_min(1e-12)
                    score += float((ratio * weights).sum()) / len(visits)
                    val[visit] = {
                        "loss_ratio": ratio.tolist(),
                        "misses": int(scores[:, 2].sum()),
                        "baseline_misses": int(base[:, 2].sum()),
                        "routes": int(base[:, 3].sum()),
                    }
                if score < best:
                    best = score
                    save(ROOT / f"{arm}.st", **flatten(stored))
                report.append(
                    {"epoch": epoch + 1, "objective": score, "validation": val}
                )
                print(
                    arm,
                    epoch + 1,
                    round(time.monotonic() - t0, 2),
                    score,
                    val,
                    flush=True,
                )
                (ROOT / f"{arm}-fit.json").write_text(
                    json.dumps(report, indent=2, allow_nan=False)
                )
        assert (ROOT / f"{arm}.st").exists()


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    args = p.parse_args()
    study = Study()
    for arm in args.arms:
        study.fit(arm, args.epochs)
    manifest = {arm: digest(ROOT / f"{arm}.st") for arm in args.arms}
    (ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print("finished", flush=True)
