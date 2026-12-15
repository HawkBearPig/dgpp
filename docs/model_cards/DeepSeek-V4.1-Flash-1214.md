# DeepSeek-V4.1-Flash-1214 on four Sparks

The [four-node template](../../deploy/cluster_deepseek-v4.1-flash-1214_mxfp4-fp8_w4.example.json)
serves text and tool calls from
[deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214).
It uses the 1017 release's native MXFP4
expert and FP8 projection kernels. Six request slots share 1,048,576 KV
tokens. The template keeps bounded prefill with native activations,
512 index selections per query and adaptive DSpark verification up to
depth 4. The schedule costs come from 1017.

## Prepare the checkpoint

Cache the same revision on each node. The
[verified snapshot](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/1589ebaad349c28fa53ee02584ff0b48c1728522)
contains 48 shards (about 475 GiB). All 96,085 tensor names, shapes and
dtypes match the V4.1 loader. The config and tokenizer match 1017 byte
for byte. The index moves 256 vision tensors to other shards. DGPP skips
the vision tower and serves text only.

With a shared Hugging Face cache, set
`DGPP_NGRAM_CACHE_DIR="~/.cache/dgpp/ngram"` in `.env` to place the
[Engram tables on local NVMe](../configuration.md#local-n-gram-tables).
The first start copies about 47.2 GiB of rows and scales to each node.
Later starts verify and reuse those files. Without this setting each
rank maps both tables directly from the checkpoint, so a page fault on
NFS can put network I/O on the request path.

Before the first start, generate `dgpp_engram_tables.json` beside the
1214 weights. Both Engram tables are in the checkpoint. This small file
provides the token map and hash constants for looking up their rows.
From the repository or extracted package root on rank 0, with
[site settings](../configuration.md) configured and the downloader's
virtual environment ready, run the following once per snapshot.

```sh
config=deploy/cluster_deepseek-v4.1-flash-1214_mxfp4-fp8_w4.example.json
.venv/bin/python -m pip install 'tokenizers>=0.22,<0.24' numpy
.venv/bin/python tools/dsv41_engram_tables.py --model deepseek-ai/DeepSeek-V4.1-Flash-1214
python3 scripts/download_model.py --config "$config" --sync-only
```

A shared cache needs one copy. With separate caches, `--sync-only`
copies the generated file with the snapshot. Add `--check` to the
Engram command to verify an existing file without writing it.

## Serve

For a packaged release, follow the install and start commands in the
package's `README.md` with this template. For a source build, run the
following commands.

```sh
python3 scripts/dgpp-cluster doctor --config "$config"
python3 scripts/dgpp-cluster up --config "$config"
python3 scripts/dgpp-cluster status --config "$config"
```

Use `python3 scripts/dgpp-cluster down --config "$config"` to stop this
deployment. The first launch builds a resident image on each node when
the resident cache is enabled. Allow about 73 GiB per node for that image.

The [model card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214#minimal-inference)
recommends `temperature` and `top_p` of 1.0 and at least 256K output
tokens. To use those settings, pass `"temperature": 1.0`, `"top_p": 1.0`
and `"max_tokens": 262144` in the request. The template keeps the
32,768-token default from 1017. Full admission reserves the prompt and
output together, so large budgets reduce the number of concurrent requests
that fit.

## Chat encoding

DGPP follows the checkpoint's
[reference encoder](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/encoding.py).
For example, a user quoting `<think>` or `<｜Assistant｜>` sends those
characters as ordinary text. Only the renderer emits role, reasoning and
DSML control tokens. In assistant replies, reasoning and tool arguments,
the opening and closing markers for `polygon`, `point`, `box` and `ref`
also keep their token IDs. For a standalone `--checkpoint-dir` copy, keep
`encoding/encoding.py` so the server can identify this format. DGPP reads
the file to detect `tokenize_prompt` and runs the encoder in C++.
