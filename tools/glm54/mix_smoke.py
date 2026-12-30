"""Check the standalone mixed-seven reader against the evaluation reader."""

import torch
from load_mixed7 import config, load_layer
from mix_eval import check
from mix_pack import OUT
from mix_score import calls, scores, summarize
from model import layer


@torch.inference_mode()
def main():
    pack = check()
    cfg, widths = config(OUT)
    for i in (0, 3, 26, 77):
        a = load_layer(OUT, i, cfg, widths).state_dict()
        b = layer(i, pack).state_dict()
        assert a.keys() == b.keys()
        for k in a:
            assert torch.equal(a[k], b[k]), k
        del a, b
        print("matched", i, flush=True)
    x = torch.randn(8, 16, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(50, 16, device="cuda", dtype=torch.bfloat16)
    z = scores(torch.arange(8), [x, x, x], [w, w + 0.01, w + 0.02], torch.arange(8) > 0)
    assert summarize([z])["tokens"] == 7
    assert calls(
        torch.tensor([154843, 2, 154844]),
        torch.ones(3, dtype=torch.bool),
        torch.ones(3, 2, dtype=torch.bool),
    ) == [[1, 1, 1, 1, 1]]
    print("tested scorer", flush=True)


if __name__ == "__main__":
    main()
