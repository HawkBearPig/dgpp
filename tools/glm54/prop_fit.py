"""First-visit reduced-rank correction and a selective high-precision comparison."""

import json
from pathlib import Path

import torch

RESULT = Path("audit/prop53")


def reduced_rank(features, residual, w, rank=16):
    # Minimize route-weighted squared error with a ridge penalty. In whitened
    # coordinates the rank constraint is solved by truncating the SVD.
    a = features.float() * w[:, None]
    b = residual.float() * w[:, None]
    gram = a.T @ a
    gram.diagonal().add_(0.02 * gram.diagonal().mean())
    chol = torch.linalg.cholesky(gram)
    target = torch.linalg.solve_triangular(chol, a.T @ b, upper=False)
    eigvec = torch.linalg.eigh(target @ target.T).eigenvectors[:, -rank:].flip(1)
    left = torch.linalg.solve_triangular(chol.T, eigvec, upper=True)
    right = eigvec.T @ target
    # Balance factor ranges before storing the two matrices.
    ratio = (
        (right.norm(dim=1) / left.norm(dim=0).clamp_min(1e-12)).clamp_min(1e-12).sqrt()
    )
    return (left * ratio).bfloat16().contiguous(), (
        right / ratio[:, None]
    ).bfloat16().contiguous()


@torch.inference_mode()
def main():
    from fit import ExpertFit, hidden
    from loop_pilot import WORK
    from model import layer, routes
    from pack import decode_pair, digest
    from stream import load, save
    from visit_replay import OUT, variants
    from xy_pilot import inputs

    torch.backends.cuda.matmul.allow_tf32 = False
    RESULT.mkdir(exist_ok=True)
    rows, _, _ = inputs()
    cut = sum(len(t) for _, t in rows)
    assert cut == 135401
    meta = json.loads((OUT / "fit.json").read_text())
    assert digest(Path("audit/native-v2.pt")) == meta["calibration"]
    block = layer(53)
    sets = variants(block, meta)
    x = load(WORK / "first53.st")["x"][:cut].clone()
    _, wt, ix = block.mlp.gate(x)
    routed = routes(ix, wt)
    factors = {}
    for e in meta["experts"]:
        idx, w = routed[e]
        z = x[idx]
        up, down = sets["S"][e]
        raw, v = sets["B"][e]
        h = hidden(z, up)
        residual = (hidden(z, raw) @ v).float() - (h @ down).float()
        l, r = reduced_rank(h, residual, w.float())
        assert torch.isfinite(l).all() and torch.isfinite(r).all()
        factors[f"{e}.left"] = l
        factors[f"{e}.right"] = r
        print("correction", e, len(idx), flush=True)
    save(RESULT / "rank.st", **factors)
    train = torch.cat([x, load(WORK / "second53.st")["x"][:cut]])
    fit = ExpertFit(block.mlp, train, 53)
    experts = meta["experts"]
    for bits in (6, 8):
        ups, g = fit.up(experts, bits)
        downs, d = fit.down(experts, ups, bits)
        payload = {
            f"mlp.experts.{e}.{name}.{k}": v
            for j, e in enumerate(experts)
            for name, state in [("gate_up", g[j]), ("down", d[j])]
            for k, v in state.items()
        }
        path = RESULT / f"q{bits}.st"
        save(path, **payload)
        stored = load(path)
        for j, e in enumerate(experts):
            u, v = decode_pair(stored, e)
            assert torch.equal(u, ups[j]) and torch.equal(v, downs[j])
        print("verified", bits, flush=True)
    (RESULT / "manifest.json").write_text(
        json.dumps(
            {
                p.name: digest(p)
                for p in [
                    OUT / "fit.json",
                    RESULT / "rank.st",
                    RESULT / "q6.st",
                    RESULT / "q8.st",
                ]
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
