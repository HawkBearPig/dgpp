# NemoChonk Flash Preview on four GB10 nodes

The [four-rank template](../../deploy/cluster_nemochonk-flash-422b-a24b-preview_mxfp4-bf16_w4.example.json)
serves the text model from [Mistral's consolidated checkpoint](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview).
It reads the 13 shards, `tekken.json` and `params.json` directly. Use a
local NVMe resident cache on each node. The target and draft caches are
independent so a plain launch can reuse the target.

```sh
cfg=deploy/cluster_nemochonk-flash-422b-a24b-preview_mxfp4-bf16_w4.example.json
scripts/dgpp-cluster doctor --config "$cfg"
scripts/dgpp-cluster up --config "$cfg"
```

The checkpoint takes 240.5 GiB across the cluster. Replication and
partitioning give each rank 61.06 GiB of target weights and 1.56 GiB for
the optional draft. The 1,048,576-token pool is shared by eight slots.
Each cached token occupies 528 bytes of K/V and 132 bytes of index data
per sparse layer, with 12 target layers and one additional draft layer.
The 40 recurrent layers also keep fixed-size state per active slot and
verification row. Budget separately for prefix snapshots, workspaces,
graph storage and staging. Check the memory plan on the intended nodes.

## Numerical behavior

The [reference implementation](https://github.com/mistral/Mistral5-NemoChonk-Preview/tree/16916ca8d880553d3fa46e40715654c1b6d2f2c3)
uses a BF16 backbone for Flash. The routed experts use the checkpoint's
packed E2M1 codes and one E8M0 scale per 32 values. Both routed products
use E4M3 activations with dynamic per-32 E8M0 scales and FP32 accumulation.
The GDP state uses FP32. Sparse attention uses BF16 queries, a native
FP8 indexer and an FP8 K/V cache with independent power-of-two scales
for each half of each key and value. BF16 attention products use the
expanded values, with FP32 softmax and accumulation. The output projection
produces FP32 logits. No additional quantization is required.

## Requests

Use an optional system message followed by alternating user and assistant
text messages, ending with a user message. Set `reasoning_effort` to
`low`, `high` or `max`. The default follows the model card (`high`).
The reference server README uses `low`, so set it explicitly for comparisons.
The sampling defaults are temperature 1, top-p 1 and min-p 0.005. Set
temperature to zero for greedy validation. This port currently handles
text. The checkpoint also includes a Pixtral encoder and supports Mistral
tool calls upstream.

For how the projections, residuals and reductions fit together, see the
[implementation notes](../nemochonk_plan.md).
