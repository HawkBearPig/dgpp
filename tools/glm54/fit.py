"""EXL3 expert pilot with routed covariances and down-projection error compensation."""

import torch
import torch.nn.functional as F
from exllamav3.modules.quant.exl3 import LinearEXL3
from exllamav3.modules.quant.exl3_lib import quantize
from model import DEVICE, DTYPE, routes

quantize.NO_SWAP = True


def encode(weights, covariances, bits, seed):
    shapes = [w.shape for w in weights]
    captures, options = [], []
    for j, cov in enumerate(covariances):
        key = f"expert.{seed}.{j}"
        captures.append(
            {
                "H": cov,
                "count": 1,
                "finalized": False,
                "num_total": 0,
                "first_key": key,
                "inf_nan": torch.zeros(2, dtype=torch.long, device=DEVICE),
                "device": DEVICE,
            }
        )
        options.append(
            {
                "K": bits,
                "devices": [DEVICE],
                "device_ratios": None,
                "apply_out_scales": None,
                "debug_dir": "debug",
                "key": key,
                "seed": seed,
                "mul1": True,
                "scaled_hessian": True,
            }
        )
    results = quantize.quantize_exl3_batch(weights, captures, options)
    decoded = []
    for (k, n), (_, state) in zip(shapes, results):
        lin = LinearEXL3(
            None,
            k,
            n,
            suh=state["suh"],
            svh=state["svh"],
            trellis=state["trellis"],
            mul1=state.get("mul1"),
            mcg=state.get("mcg"),
            out_dtype=torch.half,
        )
        decoded.append(lin.get_weight_tensor().to(DTYPE))
    assert all(torch.isfinite(w).all() for w in decoded)
    return decoded, [state for _, state in results]


def hidden(x, weight):
    gate, up = (x @ weight).chunk(2, dim=-1)
    return F.silu(gate) * up


def gram(x):
    h = torch.zeros(x.shape[1], x.shape[1], device=x.device)
    for chunk in x.split(16384):
        a = chunk.float()
        h.addmm_(a.T, a)
    return h


class ExpertFit:
    def __init__(self, mlp, x, seed):
        self.seed = seed
        self.x = x
        self.ex = mlp.experts
        # Avoid a full calibration-sized FP32 router-logit allocation.
        routed = [mlp.gate(batch)[1:] for batch in x.split(65536)]
        weights, ids = [torch.cat(parts) for parts in zip(*routed, strict=True)]
        self.pairs = routes(ids, weights)
        self.prior = gram(x) / len(x)
        g = torch.Generator().manual_seed(seed)
        self.sample = x[torch.randperm(len(x), generator=g)[:8192].to(x.device)]

    def chunks(self, e):
        idx, w = self.pairs[e]
        if not len(idx):
            yield (
                self.sample,
                torch.ones(len(self.sample), device=DEVICE) / len(self.sample),
            )
            return
        # Interpolate between linear and squared router weights.
        w = w.pow(1.5)
        w = w / w.sum()
        for ids, wt in zip(idx.split(32768), w.split(32768), strict=True):
            yield self.x[ids], wt

    def up(self, experts, bits):
        covs, weights = [], []
        for e in experts:
            cov = torch.zeros_like(self.prior)
            for x, w in self.chunks(e):
                cov.add_(gram(x.float() * w.sqrt()[:, None]))
            covs.append(cov.add_(self.prior, alpha=0.01))
            weights.append(self.ex.gate_up_proj[e].T.contiguous())
        return encode(weights, covs, bits, self.seed)

    def down(self, experts, ups, bits, strength=0.5):
        covs, weights = [], []
        for e, up in zip(experts, ups):
            cov = torch.zeros(2048, 2048, device=DEVICE)
            cross = torch.zeros_like(cov)
            for x, w in self.chunks(e):
                a = hidden(x, up).float()
                weighted = (a * w[:, None]).T
                cov.addmm_(weighted, a)
                if strength:
                    residual = hidden(x, self.ex.gate_up_proj[e].T).float() - a
                    cross.addmm_(weighted, residual)
            prior = hidden(self.sample, up)
            cov.add_(gram(prior), alpha=0.01 / len(prior))
            target = self.ex.down_proj[e].T.float()
            if strength:
                system = cov.clone()
                system.diagonal().add_(cov.diagonal().mean() * 0.02)
                adjust = torch.cholesky_solve(cross, torch.linalg.cholesky(system))
                target = target.addmm(adjust, target, alpha=strength)
            weights.append(target.contiguous())
            covs.append(cov)
        return encode(weights, covs, bits, self.seed)


if __name__ == "__main__":
    from model import layer

    with torch.inference_mode():
        mlp = layer(3).mlp
        x = torch.randn(16384, 6144, device=DEVICE, dtype=DTYPE)
        fit = ExpertFit(mlp, x, 3)
        for bits in (3, 4, 5):
            ups, states = fit.up([0, 1], bits)
            downs, rest = fit.down([0, 1], ups, bits)
            print(
                bits,
                [sum(v.nbytes for v in s.values()) for s in (states[0], rest[0])],
                float((ups[0].T - mlp.experts.gate_up_proj[0]).float().norm()),
                flush=True,
            )
