# Image and video inputs

DeepSeek-V4.1-Flash-1214, GLM-5.3-Flash, Hy4.1-flash, Ling 3.3 Flash, Qwen3.8-Flash-Next, Qwen3.8-27B, MiniMax-M3.1-Flash,
Inkling 2 Mini, Muse Glimmer 1.5, NemoChonk Flash Preview and NemoChonk Nano Preview
accept images through
`POST /v1/chat/completions`. The engine runs the vision encoder in BF16
and projects image features into the language model's prompt. It
supports streaming, multiple choices
and speculative drafting (DSpark, MTP, DFly or the DFlash2 block drafter). Other model frontends reject image inputs until they have their own
encoder integration.

Check `input_modalities` on `GET /v1/models` for `image` and `video`.
Loading a compatible checkpoint with
`vision_config` enables the encoder automatically; no Python runtime or
external image service is required.

## Request format

Put PNG, JPEG or WebP base64 data URIs in a user message's content array. Text and
images retain their order, including across conversation turns.

```python
import base64
import json
from pathlib import Path
from urllib.request import Request, urlopen

endpoint = "http://127.0.0.1:18080"
model = json.load(urlopen(endpoint + "/v1/models"))["data"][0]["id"]
image = base64.b64encode(Path("photo.jpg").read_bytes()).decode("ascii")
body = {
    "model": model,
    "messages": [{"role": "user", "content": [
        {"type": "text", "text": "Describe this image."},
        {"type": "image_url", "image_url": {
            "url": "data:image/jpeg;base64," + image,
            "detail": "auto",
        }},
    ]}],
    "max_completion_tokens": 512,
}
request = Request(endpoint + "/v1/chat/completions",
                  data=json.dumps(body).encode(),
                  headers={"Content-Type": "application/json"})
print(json.load(urlopen(request))["choices"][0]["message"])
```

## Limits and behavior

| Input | Supported behavior |
| --- | --- |
| Source | `data:image/png;base64,...`, `data:image/jpeg;base64,...` or `data:image/webp;base64,...`; remote URLs, local paths and file IDs are rejected |
| Size | Up to 20 MiB of decoded PNG/JPEG/WebP file bytes, 32 megapixels and 16,384 pixels per source dimension |
| History | Image tokens use the ordinary context budget; no separate image-count or aggregate visual-token cap |
| Decoded data | Up to 256 MiB of resized pixels or normalized Pixtral patches per request, independently of compressed upload size |
| Detail | `auto` and `high` allow up to 1,024 visual tokens per image (576 for MiniMax, 3,025 for Pixtral, 4,096 cells plus newlines for Hy4.1). `low` allows 256 cells. Inkling 2 Mini keeps an image's own size at every setting, up to 1,024 tokens |
| Preprocessing | RGB conversion and the checkpoint's resize and normalization rules — see [per-family preprocessing](#per-family-preprocessing) |
| Usage | Each merged patch block contributes one prompt token; image delimiters also count. Normal context and admission limits still apply |
| Prefix cache | Identical image content, geometry and token positions can reuse prompt and generated-continuation snapshots; `cached_tokens` reports reuse |
| Scheduling | Graph prefill can yield between bounded chunks for both image and text requests; active decodes run after each chunk |

## Per-family preprocessing

The served towers disagree about geometry, so the resize policy and the
delimiters are per-family data (`serve/image_inputs.hpp`,
`models/<family>/vision_config.hpp`), not constants in the shared path.

| | GLM-5.3-Flash | Qwen3.8-Flash-Next | Qwen3.8-27B |
| --- | --- | --- | --- |
| Visual token | 28 pixels on a side (patch 14 × merge 2) | 32 pixels on a side (patch 16 × merge 2) | 32 pixels on a side (patch 16 × merge 2), same processor |
| Canvas | rounded **up** to the grid, the remainder painted black | rounded to the **nearest** multiple of the grid (ties to even), never padded | as Flash-Next (shared frontend) |
| Pixel budget | at least 16 tokens, at most 1,024 | at least 64 tokens, at most 1,024 (`min_pixels`/`max_pixels` growth and shrink, so a small image is scaled up rather than refused) | as Flash-Next |
| Normalization | CLIP mean/std, temporal patch duplication | mean = std = 0.5, both temporal frames identical | as Flash-Next |
| Delimiters | `image_start_token_id` 154830, `image_token_id` 154854, `image_end_token_id` 154831 | `vision_start_token_id`, `image_token_id`, `vision_end_token_id` (248053, 248056, 248054), rendered from the tokenizer's own vocabulary | same ids (248053, 248056, 248054) |
| Tower | 24 blocks, RMSNorm, SwiGLU, windowed attention, deepstack injections | 27 blocks, LayerNorm ε 1e-6, GELU MLP, full attention, 2-D axial RoPE with θ 10000, a learned 48×48 position table resampled bilinearly, `deepstack_visual_indexes: []` | same 27-block tower, merger to 5120 (the dense model's width) |
| Where the rows enter | the embedding and the deepstack layers | the embedding only (no deepstack) | the embedding only (no deepstack) |

[Ling 3.3 Flash](model_cards/Ling-3.3-flash.md) shares the Qwen3-VL
encoder. Its still-image processor uses bicubic resizing on a 32-pixel
grid with CLIP normalization. DGPP allows 4 to 1,024 visual tokens per
image. The Bailing projector maps each merged 4,608-channel patch to
4,096 text channels. The prompt places these rows between tokens
157158 and 157159, replacing one 157157 pad per row.

For video, Ling follows the snapshot's v1 processor. It samples at 2 fps
by default, up to 512 frames per clip. Set `video_url.fps` to change the
rate. The sample count cannot exceed the largest even number of source
frames, except for a one-frame clip. For example, at 1 fps a five-second
clip encoded at 1 fps yields frames 0, 1, 2 and 4. The same clip encoded
at 2 fps yields five samples. Each pair shares one 32-pixel grid, uses
video pad 156909 and has a timestamp at the midpoint of the pair. A final
unpaired sample repeats with the same timestamp. A clip uses at most
1,024 visual tokens per pair and shares the 256 MiB decoded request
budget with the images. Enable native video at build time to accept
inline MP4 and WebM.

[Muse Glimmer 1.5](model_cards/Muse-Glimmer-1.5-30B-NVFP4.md) uses
14-pixel patches and merges two neighboring patches along each axis.
The processor chooses the closest aspect ratio on a 28-pixel grid and
resizes with Lanczos. Each still supplies both frames of a temporal pair.
The template emits one marker per media part. The frontend expands it
after tokenization, preserving the template's escaping of ordinary text.
Each rank expands the mixed MXFP8 and NVFP4 vision weights once and
reserves 3.89 GiB for the BF16 encoder, projector and workspace.

With native video enabled, Glimmer accepts the same inline MP4 and WebM
format as MiniMax. It samples uniformly at two frames per second by
default, up to 600 frames, subject to the decoded request byte limit.
Each temporal pair contributes a timestamp and up to 256 visual tokens.
The first frame of each pair sets the timestamp. The video keeps its own
delimiters and a separator between pairs.

MiniMax-M3.1-Flash uses a 28-pixel grid, nearest-grid resize, a minimum
four-token pixel budget and a maximum 576-token budget (672² pixels), as
the pinned fast processor does. It uses CLIP normalization and duplicates
the temporal patch of a still image. Its 32-block tower has LayerNorm,
exact GELU, partial 3-D RoPE (78 of each head's 80 dimensions), full
attention, no final LayerNorm, and a projector before the 2×2 merger.
Image delimiters are `]<]start of image[>[`, `]<]image[>[` and
`]<]end of image[>[` (200029, 200025 and 200030). Projected rows enter
the target embedding; DSpark receives the resulting target features.
Its language-model positions stay one-dimensional, as in the published
MiniMax decoder.

Inkling 2 Mini uses a 40-pixel grid (patch 20 x merge 2) and does not
resize. An image keeps its own size and is padded on the right and bottom to
whole cells, and the tower reads the processor's padding value there whatever
the canvas holds. Past 1,024 tokens the image is scaled down to the largest
size that fits, keeping its aspect. Transparency is composited on the
processor's 8-pixel gray checkerboard. Its 23-block tower has LayerNorm, a
GELU MLP with biases, a learned scale on every sublayer output, full
attention with a rotary embedding along columns and rows, a 32 x 32 position
table resampled bilinearly, a class token and no final norm. A two-layer
projector turns the four patches of a cell into one row at the language
model's width. The checkpoint's template renders the image block itself
(`<|content_image|>`, one `<|unused_200054|>` placeholder, `<|end_message|>`),
so the frontend leaves image parts to the template and expands each
placeholder to its image's tokens. A row enters in place of the placeholder's
normed embedding, and the draft model reads the states that follow like any
other token's.

NemoChonk Flash and Nano Preview use a 28-pixel grid with up to 55 cells on
each axis. The processor scales the longest side to at most 1,540 pixels
(448 for low detail), rounds each side up to the grid and uses area
resampling. The server sends CLIP-normalized BF16 patches to each rank.
The 30-block Pixtral encoder uses 14-pixel patches, full attention and
two-dimensional RoPE. The merger combines 2 × 2 patches per `[IMG]`.
Each row ends in `[IMG_BREAK]` except the last, which ends in `[IMG_END]`.

MiniMax also accepts user content parts of the form
`{"type":"video_url","video_url":{"url":"data:video/mp4;base64,...","fps":1}}`.
WebM data URIs work too. Native FFmpeg decoding requires a build with
`DGPP_ENABLE_VIDEO=ON` (the default); `/v1/models` advertises `video` only
when both the frontend and model support it.
The API samples uniformly across the complete clip, using 1 fps by default
and an optional positive rate up to 30. It selects 4–768 frames, bounded by
the source frame count, and repeats the last frame when the count is odd.
Per-frame resolution uses the published 28-pixel grid and 4–768-token
budget, further bounded by the processor's 57,600-token total pixel budget
over selected raw frames. Encoded inputs are limited to 32 MiB and decoded
media across a request to 256 MiB. Remote URLs are not fetched.

Every two frames form a temporal patch. A segment contains at most four
temporal patches (eight raw frames), with bidirectional attention inside
that segment and temporal RoPE positions starting at zero for each segment.
Each pair contributes a timestamp `]<]0.0 seconds[>[`, image start/end
delimiters, and one `]<]video[>[` token (200026) per merged spatial patch.
The admission journal carries all RGB frames and the discontiguous token
spans. Prefix-cache identity includes the whole segment even when a cached
cut lies inside its first span: later frames can change earlier embeddings.

### Hy4.1-flash

Tencent BF16 and RadixArk NVFP4 use the same processor. See the
[client example](model_cards/Hy4.1-flash.md#images-and-video). The default
build accepts inline MP4 and WebM clips up to 32 MiB each. Resized RGB data
across all media in a request must fit in 256 MiB. The decoder permits
up to 100,000 source frames with fixed dimensions and a usable frame rate.
It never fetches a remote URL. Audio is ignored.

DGPP enables uniform sampling at 2 fps by default. The optional
`video_url.fps` accepts positive values up to 30. The sample count is
`floor(source_frames / source_fps × fps)`, clamped to 2–2,048 and bounded
by the number of source frames. The first and last frames are included. A
one-frame clip stays one frame. Odd counts need no padding.

The processor aligns frames to 32-pixel cells, with at most 1,024 cells
per frame. Each row ends in a learned newline, so a clip with `T` sampled
frames of `H` by `W` cells uses `T × H × (W + 1)` visual tokens plus two
delimiters. Resizing keeps the visual total within 60,000. For example,
eight 896 × 672 frames take 4,872 visual tokens. The regular context and
admission budgets apply.

The BF16 tower encodes each frame independently. The prompt contains
one continuous run of video pads between the clip delimiters, with no
timestamp text. Each new frame advances the three rotary coordinates by
`max(H, W + 1)`. A cached prefix may include identical earlier frames.
Changing a frame invalidates its own span and all subsequent tokens.

### Qwen3.8

Qwen3.8-Flash-Next deviations, both recorded here rather than hidden in a
comment: images are single frames (`video_token_id` is refused, never
decoded), and the tower's rows are spliced into a prompt whose positions are
still one-dimensional. The same holds for Qwen3.8-27B (shared frontend and
position design), with one of its own: the DFlash2 draft embeds the pad ids
directly, so drafts at image rows are weaker while the verify stays exact;
measured on image-heavy traffic the damage is negligible (p1 acceptance
74.5%, inside the 70-89% text-only band; 36.4% of draft tokens accepted
overall). Prefix reuse across image requests is measured too: a repeated
image prompt attaches 1,722 of 1,727 cached tokens, first sight caches
nothing, and a TTFT-hit request serves in ~133 ms against ~470 ms misses. The checkpoint's language model expects interleaved
mRoPE, where an image span advances the height and width axes independently;
DGPP's position array is also its cache-slot index, so the three-axis
positions land with that split, not before it. Spatially demanding prompts
(fine-grained layout, dense tables, OCR of long rows) are the ones to
re-measure when it does. Until then the served behaviour is a usable but
degraded reading of the reference.

### Other processor limits

The GLM processor targets at least 16 visual tokens for small images. Aspect
ratio and grid alignment determine the actual count. DGPP's 1,024-token
per-image ceiling bounds the native encoder's workspace; it is lower than
the upstream processor's 8,000-token default. Images are decoded and resized
on the HTTP head before admission, so preparation of a large image can delay
other HTTP work. PNG/JPEG/WebP decoding does not apply EXIF orientation or color
profiles. WebP supports lossy and lossless still images. DeepSeek drops
alpha when converting to RGB. Other processors composite WebP on white or
on their own background. Animated WebP is unsupported. PDF file inputs
still extract text only; page rasterization is not part of this feature.
Audio inputs are unsupported. Hy4.1, Ling, MiniMax and Muse Glimmer accept video as
described above.

## Prefix cache

Images of the same dimensions have identical placeholder token IDs but
different embeddings. Cache lookups compare processed RGB pixels, geometry
and token positions as well as the text prefix; a hash match alone is not
enough. Repeated turns share immutable image data in the index. A changed or
new image can still reuse an earlier prefix, before that image affects model
state. Suffix prefill encodes only images that are not wholly covered by the
attached snapshot, including images straddling the attach position. The
cache identity includes MTP's next-token image dependency at a snapshot cut.
The prefix index shares immutable pixels and retains at most 256 MiB of unique
pixel identities. When this budget is full, new cache insertions are skipped;
requests still execute. Metrics expose `image_bytes` and `skipped_image_bytes`.

The GLM and Qwen encoders reuse one image-output buffer and a 2,049-row staging window.
Qwen splits wider model chunks into windows, copying each window before
staging the next. Each resumable cursor borrows its request's image vector;
the model exposes that borrow only during a prefill call and invalidates the
shared window on entry and exit. Main-model and MTP consumers finish
before the window is reused. An image crossing a chunk or attachment boundary
is encoded in full, then only the required rows are staged. The single-image
output can serve successive chunks without re-encoding. Historical images
already represented by an attached prefix need no encoder work.

### DeepSeek-V4.1-Flash-1214

The [four-Spark MXFP4/FP8 deployment](model_cards/DeepSeek-V4.1-Flash-1214.md)
and [two- and four-Spark EXL3 deployments](model_cards/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw.md)
load the BF16 tower from the selected checkpoint. Use the existing
deployment templates and the user-message format above. For a local copy
without a model ID, retain `encoding/encoding.py` so DGPP can distinguish
1214 from earlier releases with the same tokenizer and model configuration.

The processor targets at least 544 × 544 pixels before applying the token
limit. It fits the image to a 14-pixel patch grid using bicubic resizing
and centered gray padding, then normalizes RGB to [−1, 1]. Each of the 32
transformer blocks attends to the full image with two-dimensional rotary
positions. To match CUDA FlashAttention, DGPP processes 128 keys at a
time, starting with the last tile. It accumulates the running maximum,
denominator and weighted sum in FP32. Tensor cores multiply unnormalized
BF16 weights by the values. DGPP normalizes once after the last tile.
The aligner groups 3 × 3 patches, padding partial groups with zeros after
the final normalization. Its first projection preserves the layout of
DeepSeek's transposed `F.unfold` output.

For a processed canvas of width W and height H, the prompt uses
`2 + ceil(H / 42) × (ceil(W / 42) + 1)` tokens. This includes a learned
start, one newline after every row and a learned end. A 546 × 546 canvas
uses 184 tokens. The 1,024-token limit (256 for low detail) includes all
these positions. The renderer fills the entire span with token ID 129264.
The model replaces it with the corresponding vectors in all four residual
streams, selects experts with the visual router bias and resets Engram's
text history at the image.

Each rank reserves about 0.90 GiB for the weights and 0.20 GiB for the
workspace, including tiled attention and the most recent image's output.
Image requests can yield between chunks and resume from a cached prefix
inside an image. DGPP runs each image reader in a separate prefill pass.

To check the encoder against a trusted DeepSeek snapshot, build
`dsv41_vision_check` and compare the output using CUDA PyTorch and safetensors.
Set `BASE` to the snapshot containing DeepSeek's `inference/vision.py`.
For EXL3, use the pack directory as the first argument to the binary and
append `"$BASE"` as its Engram source. The Python command always uses the
original snapshot.

```sh
cmake --build build-release --target dsv41_vision_check
rows=$(mktemp)
build-release/dsv41_vision_check "$BASE" 546 546 "$rows"
python3 tools/dsv41_vision_reference.py "$BASE" 546 546 "$rows"
build-release/dsv41_vision_check "$BASE" 546 546 "$rows" --solid-colors
python3 tools/dsv41_vision_reference.py "$BASE" 546 546 "$rows" --solid-colors
rm "$rows"
```

The first check uses a patterned canvas. The second runs the solid red,
green and blue canvases from the history test. Both require bitwise equality
of every BF16 projection and delimiter. The reference used for validation
was DeepSeek's [1214 vision code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/vision.py)
on GB10 with PyTorch 2.15.0+cu132, CUDA FlashAttention and the default
BF16 matrix multiplication settings. Different attention backends and
cuBLAS plans can round differently.

## Deployment and validation

For GLM-5.3-Flash, each rank loads approximately 1.05 GiB of replicated vision weights and
reserves 0.33 GiB of workspace. The startup memory plan includes both, even
for text-only traffic. Workspace is allocated before collective execution
starts; image requests do not allocate CUDA buffers while another rank may
be spinning in a collective. Resized RGB bytes and token offsets travel in
the admission journal so every rank uses the same input.

MiniMax instead reserves 1.615 GiB of visual weights and 1.789 GiB of workspace
per rank. This includes a 384 MiB cache for eight encoded images or eight-frame
segments, so interleaved readers can reuse complete embeddings across prompt
chunks. Cache entries compare geometry and every frame's pixels; prompt offsets
only control embedding placement. Least-recently-used entries are evicted and
recomputed without changing the numerical recipe. The retained RGB identities
use at most another 147 MiB of host memory per rank. It stages up to 513 rows
per window. The encoder uses
FP32 SGEMM for the patch projection, FP32 scores with BF16 probabilities,
and BF16 projections with the validated 1 MiB cuBLASLt workspace recipe.
The FP32 rotary tables are built on CUDA. These choices preserve the
reference's rounding across the full 32-layer tower.
For segments above 9,216 patch rows, attention softmax follows the reference's
four-value reduction order, including its shared-memory cutoff and scalar
tail. The shorter still-image reduction cannot be extended unchanged to
16,384 patch rows without accumulating full-depth error.

Inkling 2 Mini reserves 0.61 GiB of visual weights and 0.33 GiB of workspace
per rank, with a cache of four encoded images keyed on pixels, canvas and
content region. Its attention keeps scores and probabilities in FP32 and
rounds the output, as the released kernel does. `inkling2_vision_test`
compares the tower stage by stage with `tools/inkling2_vision_reference.py`
on a small synthetic tower, and with `--foreign` it takes dumps of the image
rows another implementation wrote from the release. Against transformers the
engine's rows sit 2 to 3 percent from the FP32 tower, which is where
transformers' own BF16 tower sits.

For the MiniMax encoder, build `minimax_vision_check` and run the real-weight
regressions on an idle GPU (the oracle requires NumPy and PyTorch):

```bash
python3 tools/minimax_vision_regression.py --checkpoint-dir "$CKPT" \
  --binary build-release/minimax_vision_check --output-dir build-minimax-vision-regression
```

Eight fixed image cases cover gradients, noise, checkerboards, rectangular images,
the 128-query tile boundary, the processor's 576-token budget and the
encoder's 1,024-token allocation limit. All eight final embeddings match
the CUDA reference bitwise with the pinned real checkpoint. Eight additional
video cases cover 2/4/6/8-frame segments, temporal coordinates and the
largest allocated segment. `--media image` or `--media video` selects a
subset for focused development checks. The numerical
gate remains relative RMS ≤0.005 and cosine ≥0.99998. See the
[MiniMax implementation record](minimax_m31_flash_plan.md#native-still-image-encoder)
for checkpoint and arithmetic details; encoder parity alone does not certify
end-to-end visual task accuracy.

The lossless API fixtures `tests/data/minimax_video_10frames.mp4` and `.webm`
contain ten 56×56 constant RGB frames at 2 fps. Frame `i` is
`[17*i, 255-11*i, 10+7*i]`. They were encoded with FFmpeg 6.1.1 using
`libx264rgb -crf 0 -preset veryslow -pix_fmt rgb24 -movflags +faststart` and
`libvpx-vp9 -lossless 1 -pix_fmt gbrp`, respectively. The host regression
checks exact decoded pixels, frame selection, odd-frame repetition,
segment boundaries, timestamp text, token spans, and invalid inputs.

On an idle test deployment, run:

```bash
python3 scripts/vision_api_check.py --help
python3 scripts/vision_api_check.py --url http://127.0.0.1:18080
python3 scripts/vision_prefix_cache_check.py --url http://127.0.0.1:18080
# Flash-1214 uses 652 tokens per 1,024 × 1,024 history image.
python3 scripts/vision_prefix_cache_check.py --url http://127.0.0.1:18080 --history-images 20
# MiniMax needs more images to cross the same 12,288-token history gate:
python3 scripts/vision_prefix_cache_check.py --url http://127.0.0.1:18080 --history-images 24
python3 scripts/prefill_fairness_check.py --url http://127.0.0.1:18080
python3 scripts/prefill_fairness_check.py --url http://127.0.0.1:18080 --images
python3 scripts/prefill_fairness_check.py --url http://127.0.0.1:18080 --images --image-count 12 --decoders 2
```

The check generates its own images and exercises different image content,
multiple images, streaming, multiple choices, large images, prefill chunk
boundaries and concurrent requests. Stop the deployment and compare rank
operation-stream hashes as described in [operations](operations.md).

For encoder arithmetic, build `glm_vision_check` and set `CKPT` to the
GLM-5.3-Flash snapshot directory. The optional oracle requires NumPy and
PyTorch; serving does not. `qwen_vision_check` is the same harness for
Qwen3.8-Flash-Next, with `tools/qwen_vision_reference.py` as its oracle and a
32-pixel canvas (`64 64` is 2×2 visual tokens).

`glm_vision_stream_test` compares staged rows bitwise with whole-image
encoder outputs across 12 full-size images, 256/2,048-token windows, MTP
lookahead and an attachment inside an image. It uses the cached serving
checkpoint, or `DGPP_VISION_TEST_CHECKPOINT` when set. Run this GPU test
with serving stopped.

`qwen_image_prefill_test` uses synthetic text and vision weights to check
cold image prefills, interleaved cursors with and without MTP, cancellation,
slot reuse, and MTP catch-up at an attached prefix. It needs a GPU but no
downloaded checkpoint.

`dsv41_model_test` checks the 16-head attention kernel against CUDA PyTorch
at 127, 128, 129 and 257 patches. It and `dsv41_model_test_avifenesh` check
exact and bounded prefill on synthetic native and EXL3 weights. Two readers alternate at the
same position inside different images. The tests also restore a prefix
snapshot at that position and check the resulting logits against a cold
continuation. `dsv41_engram_test` checks visual expert selection, gating
and the text history on both sides of a chunk boundary.

The 27B model has corresponding `qwen35_image_prefill_test` and
`qwen35_mixed_image_prefill_test` gates for the FP8 and mixed NVFP4 formats.
They also check grouped image requests and the shared prefill task's ownership
of prompts, pixels and snapshot boundaries across yields.

```bash
cmake --build build-ci -j 4 --target glm_vision_check
build-ci/glm_vision_check "$CKPT" 112 112 /tmp/vision.bf16 /tmp/vision-trace
python3 tools/glm_vision_reference.py "$CKPT" 112 112 /tmp/vision.bf16 \
  --device cuda --trace-dir /tmp/vision-trace --isolate-layers
python3 tools/glm_vision_reference.py "$CKPT" 112 112 /tmp/vision.bf16 --device cuda
```

The GLM oracle targets CUDA BF16 eager attention and enforces a full-depth
relative RMS bound of 0.5% and cosine similarity of at least 0.99998. The same
bounds apply to isolated blocks and operations; patches must match exactly.
The pinned 30-case regression runner requires bitwise matching final embeddings.
Use `--isolate-ops` with traces to locate the first mismatch. The checker
accepts `-` as its trace directory to suppress dumps, and an optional final
regular expression limits the traced stages. `--diagnostic` on the oracle
reports distances without declaring parity; `--attention fp32` preserves the
initial investigation's different attention contract.

The numerical investigation
records the fixes and comparisons against the same eager reference. All
five synthetic cases and 25 pinned diagram cases have bitwise identical final
embeddings. The diagrams contain 18 distinct images: this is a small
regression sample, not a guarantee of general vision quality or identical
outputs across attention backends. The
initial validation also records
input plumbing and controlled answer comparisons.

GLM encoder equations and preprocessing follow the official Transformers
[GLM5-Next implementation](https://github.com/huggingface/transformers/blob/f0d778337771dd81082653d752f8bd6563b1d2eb/src/transformers/models/glm5_next/modeling_glm5_next.py).
All projections explicitly select FP32 reductions followed by BF16 output,
with a fused epilogue when a bias is present. Final LayerNorm follows the
CUDA reference’s Welford reduction order before BF16 rounding and GELU. Vision
RMSNorm uses FP32 reductions and separate BF16 normalization/weight steps.
Attention rounds QK scores and scaling to BF16 before FP32 softmax, then
rounds probabilities to BF16. It batches heads and tiles queries while using
the untiled matrix's algorithm, preserving the reduction order without
increasing workspace. The oracle disables TF32 and reduced-precision BF16
reductions. Serving does not depend on PyTorch.

For Qwen, build `qwen_vision_check` and `qwen_vision_test`, and set `CKPT` to
the Qwen3.8-Flash-Next snapshot directory:

```bash
cmake --build build-ci -j 4 --target qwen_vision_check qwen_vision_test
ctest --test-dir build-ci --output-on-failure -R '^qwen_vision_test$'
build-ci/qwen_vision_check "$CKPT" 1024 1024 /tmp/qwen-vision.bf16
python3 tools/qwen_vision_reference.py "$CKPT" 1024 1024 /tmp/qwen-vision.bf16
```

The Qwen oracle checks the native encoder's BF16 projections and probabilities
with FP32 attention scores and scaling. Blocks use tanh GELU; the merger uses
exact GELU. The same 0.5% relative RMS and 0.99998 cosine limits apply, without
asserting bitwise parity with Transformers attention backends that round scores
to BF16. The PR follow-up validation
records bitwise agreement for four deterministic canvases, including the
1,024-token ceiling, plus memory and race sanitizer checks. These encoder
checks do not cover the language-model mRoPE limitation described above.

### DeepSeek-V4.1-Flash-1214 image history

Both checkpoint formats produced bitwise identical BF16 embeddings to the
[reference encoder](#deepseek-v41-flash-1214) for ten patterned grids,
three solid colors and the carrots and corn photos in DeepSeek's
`inference/examples/images` directory. For the photos, both processors
started from the same decoded RGB pixels. The comparison covered every
projected row, newline and outer delimiter, including a 6,090 × 294
canvas at the 1,024-token limit.

The two- and four-Spark EXL3 deployments and the
four-Spark MXFP4/FP8 deployment passed `vision_api_check.py`. The image
checks also covered JPEG and WebP digit recognition, changed pixels,
a new image after a cache hit and a return to text-only requests.

A twelve-turn prompt with eleven red images followed by a blue image can
still elicit “Red”. The image history check expects “Blue” and reports a
failure in this case. It disables the prefix cache. The UUID is part of
the system message, so use the UUID printed on failure to replay the
same prompt.

```sh
python3 scripts/vision_prefix_cache_check.py --replay-mixed 092a63a65755458e9fa73871d58a29a3
```

With this UUID, DeepSeek's `inference/generate.py` answered “Red” at low
reasoning effort. This independent run used the original checkpoint, all
40 language layers and greedy generation. It used PyTorch equivalents of
the TileLang kernels and disabled reduced-precision BF16 reductions, following
[`dsv41_torch_reference.py`](../tools/dsv41_torch_reference.py). All
2,354 prompt tokens, image positions and pixels matched DGPP.

With reasoning disabled the prompt has 2,329 tokens. The first answer
token can differ across language models even with identical image
embeddings. For the comparison below, the reference language layers
received the same default CUDA vision output checked above.

| Implementation | Low reasoning | Reasoning disabled | Probability of “Blue” with reasoning disabled |
| --- | --- | --- | ---: |
| DeepSeek reference with PyTorch kernels | Red | Blue | 97.2% |
| MXFP4/FP8, four Sparks, bounded prefill | Red | Blue | 91.0% |
| MXFP4/FP8, four Sparks, exact prefill | Red | Blue | 95.9% |
| EXL3, two Sparks, bounded prefill | Red | Red | 6.7% |
| EXL3, four Sparks, bounded prefill | Red | Red | 23.3% |

The reference language model uses the original weights. These answers
alone cannot establish how much of the difference comes from quantization.
To check EXL3 rounding separately, we used the blue image's 184 BF16 rows
as test inputs to three real Avifenesh matrices (layer 0 `wkv` and `wq_a`,
and layer 2 expert 0 `w1`). DGPP scales and rotates the inputs in FP32,
converts them to FP16 for the tensor cores, then accumulates, rotates
and scales the result in FP32. The relative L2 error against the
[NumPy calculation](../tools/dsv41_reference_dump.py) with the same input
conversion and double-precision products was at most 1.1 × 10⁻⁶. For all
three matrices the BF16 output matched rounding the FP32 output once.

In a separate long-prefix check, bounded prefill on four Sparks with
MXFP4/FP8 returned “Red” with cache reuse and “red” with caching disabled.
Both identify the color correctly, but the check requires an exact string
match. A run with exact prefill passed the 20-image history check.
