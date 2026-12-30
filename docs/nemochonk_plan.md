# NemoChonk Flash 422B A24B Preview

The [release](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview/tree/5941d164b2d55751022d52304750b9878eafac29)
uses Mistral's consolidated layout. The [reference](https://github.com/mistral/Mistral5-NemoChonk-Preview/tree/16916ca8d880553d3fa46e40715654c1b6d2f2c3)
is the Mistral Large 5 implementation in Mistral’s vLLM fork.

## Checkpoint census and placement

The index records 258,257,436,246 payload bytes in 13 shards. The 240.5 GiB
image already includes packed routed experts. Keep the original codes and
one E8M0 scale per 32 weights. Three or four GB10 ranks leave room for the model,
recurrent state, a paged attention cache, and the engine. Two ranks would
start at 120.3 GiB each before any replicated tensors or workspaces.

| Component | Layout |
|---|---|
| Embedding and independent output | BF16, 262144 by 5632, FP32 logits |
| Wide residual | Three streams, learned read, write and retention coefficients |
| 40 GDP layers | 40 heads of 128 by 64, three updates per token, width-four Q/K/V convolutions |
| 12 sparse layers | 32 query heads, one 256-wide K/V head, no RoPE, eight 128-wide index heads, causal top 2048 |
| Four dense FFNs | Width 22528, squared ReLU with a tanh clamp |
| 36 shortcut MoEs | 512 experts, top ten, 1536-wide latent, width 7168, one BF16 shared branch |
| Other checkpoint components | Pixtral encoder and adapter, one three-step prediction layer |

The 92 positions in `hybrid_layer_pattern` are individual sublayers.
An E uses the preceding attention position's shortcut weights. Keep the
shortcut input alive across that attention update. The normal FFN read
and shortcut read have independent weights. Partition GDP heads, sparse
queries, FFN intermediate channels and output vocabulary across ranks.
Keep single-head K/V and the indexer on each rank. Use the session engine
for row staging, prefix ownership, positions and graph capture.

## Three-rank placement

The [three-Spark template](../deploy/cluster_nemochonk-flash-422b-a24b-preview_mxfp4-bf16_w3.example.json)
keeps the checkpoint's BF16 matrices, three-token MTP and Pixtral.
Eight slots share a 262,144-token pool. The memory plan uses the largest
weight and vocabulary slices, both on rank zero. With `bf12+bf16`, it
budgets 100.89 GiB of device memory, 9.46 GiB of pinned host memory and
1.49 GiB for driver page records on GB10. The `checkpoint` setting uses
92.59 GiB, 7.62 GiB and 1.35 GiB respectively. Each rank needs about
87 GiB of local disk for its resident images. The three- and four-rank
images have separate cache keys.

| Partition | Rank 0 | Rank 1 | Rank 2 | Allocated per rank |
|---|---:|---:|---:|---:|
| Recurrent heads | 14 | 14 | 12 | 14 |
| Sparse query heads | 11 | 11 | 10 | 11 |
| Routed and shared intermediate channels | 2,432 | 2,432 | 2,304 | 2,432 |
| Dense intermediate channels | 7,552 | 7,552 | 7,424 | 7,552 |
| Output vocabulary rows | 87,424 | 87,424 | 87,296 | As listed |
| Draft fusion input columns | 5,632 | 2,816 | 2,816 | As listed |

The loader validates the original shapes and zero-fills the last rank's
unused heads and channels in both projections. Packed codes and scales
split on the same 32-weight groups. The recurrent state and rollback slots
use 14 heads on every rank. All ranks keep Flash's 40-layer stride and
log-decay floor. Split attention uses one block of 11 query heads per
split during decode.

The GDP, shared and dense output projections have 896, 2,432 and 7,552
input columns. Their final 128 columns occupy a separate packed unit.
The decode kernel stages only the live activations and multiplies two
groups of 64 columns in that step. Every dot product follows the original
BF16 accumulation order, including rows that the encoder stored raw.
These copies add 1.26 GiB per rank to the memory plan. The short GDP
output fills the grid at 5,632 rows even though it falls below the usual
8 MiB threshold. Prefetch and GEMM use the same size rule.

Rank two's column slices have 128 trailing zeros in those three
projections and 256 in the sparse output. Packing those zeros can
exceed the escape allowance on every row. For decode the loader packs
just the live columns at the original source pitch. The kernel uses
the full activation stride and reads 768, 2,304, 7,424 or 2,560 live
columns respectively. Prefill and the fallback retain the complete
BF16 matrix. The memory budget uses the widest rank.

The vocabulary slices end on 128-row screen blocks. Both the draft and
target score exactly the local rows, including the shorter last rank.
The draft fusion multiplies the normalized embedding on rank zero and
half of the normalized previous hidden state on each peer. An all-reduce
combines the three products.

On a two-rail write bus decode graphs through 32 rows split the
shortcut router and latent input projection by output column. Each rank projects 176 router
logits and 512 latent channels. The router logits travel as two 16-bit
words each, so the combined gather uses 864 words per row per rank.
The output gather uses 1,888 columns per rank. The final rank starts
16 router columns and 32 output columns early to keep all runs the same
size. The consumers skip those duplicates. Every dot product still uses
all its inputs. The output projection stays local from 30 rows onward.
Graphs above 32 rows and other transports keep all three projections
local.

Bulk prefill uses two alternating banks on a two-rail write bus with
32 slots per lane and 256 KiB stripes. A segment spans 96 stripes on
TP3 or 128 on TP4. Either way each owner has at most 32 stripes,
16 per lane. The next segment can start staging while prior sends retire.
Both Flash deployments use 64-row expert tiles from 2,048 rows and
32-row tiles below that size. Both expert products and the route list
use the same tile height. Larger tiles reduce repeated reads on busy
experts but can increase padding on lightly used ones.

## Four-rank placement

Each rank owns ten recurrent heads, eight sparse query heads, one quarter
of each expert's intermediate width and one quarter of the output
vocabulary. All ranks see the same router inputs. The load-balancing bias
affects the selected expert IDs. The ten weights use the unbiased sigmoid
scores, normalized and multiplied by 3.16. The shared branch and unnormalized
routed latent occupy adjacent regions of one buffer. Each rank combines
its local ten routes into a 1,536-wide partial sum before communicating.
Decode carries both regions in one reduction at each of the 36 target
MoEs and each draft pass.

## Collectives and compute

The four-rank template uses the write transport over two rails. Like
DeepSeek-V4.1-Flash-1214 it can wait on the message trailer and switch
wide reductions to reduce-scatter followed by a gather. The bulk path
pairs segments across rails as in the DeepSeek and Ergo deployments.
The stream-ordered reducer can start a prefill transfer as soon as the
mixer records its event. The independent shortcut experts run while that
transfer is in flight.

Bulk pacing spaces stripe submissions per queue pair. Three peers and
two lanes give each receiver six incoming queue pairs. Credits return
at the end of the paired segments, so each queue pair needs room for
16 stripes (two segments of 32 slots divided among four ranks). The
bus raises smaller requested windows to 16 and logs both values.

Each peer has 64 staging stripes. A paired launch uses at most 32,
so the next segment can stage in the other half while the network
drains the previous sends. Each lane tracks the last send for each half.
A half becomes reusable when every lane has retired its own sends from
it. The flight still drains all sends before returning. The receive
credits and placement checks are unchanged.

For prefill batches of at least 512 rows the latent and shared sums
can travel separately. An event after the routed branch releases the
latent buffer to the bus while the shared expert computes both products.
A second event releases the shared output while the GPU normalizes
and projects the reduced latent. Each transfer finishes before its
consumer reads the result. If the reducer declines the first event,
the original combined reduction handles both buffers.

Both Flash templates start at 4,096 tokens when idle and 1,024 when
a decoder or eligible arrival needs a turn. The first idle chunk can
delay a new arrival. Set `engine.prefill_idle_initial_tokens` to zero to
start at the busy budget in either case. Once the scheduler has cost
samples, it can choose a different chunk size. The four-rank template
uses an 800 ms decode gap target to limit pauses for active readers.

Flash accepts multiples of 1,024 through
4,096 for `engine.prefill_chunk_tokens`. The choice sizes scratch before
model allocation. The cuBLASLt plan still uses the original 2,048-row
reference shape so even short prompts keep the same reduction order.
The causal selector still switches at 2,048 tokens.

At 512 or more rows, the residual update and its one or two readers
move pairs of adjacent BF16 columns. Each lane keeps separate even and
odd FP32 sums of squares. The two sums meet after the other four warp
reduction steps, preserving the reduction order of the scalar kernel.

In captured decode, the mixer and shortcut read the incoming residual
in the same kernel launch. Each uses its own weights. A second CUDA
stream starts at the mixer output. Through 32 rows each rank computes
one quarter of the router and latent input projections. The two products
share a tensor-core launch. Each block writes either FP32 logits or BF16
latent values directly into its part of the message. The four ranks
gather both in one operation. The FP32 logits travel as pairs of 16-bit
words. One block per token selects the ten experts directly from these
quarters while a second block quantizes the BF16 latent to MXFP8.
The shared expert runs on the second stream during the gather and
routed computation. It reuses the finished mixer's key buffer for its
intermediate values. The two streams write disjoint regions of the same
message and join before reducing it. The residual update reads the
second gather's output quarters in rank order. The draft uses the same
overlap after computing its projections from the post-attention residual
and adds the shared output as it reads the quarters.

From 30 rows each rank computes the full 5,632-wide output locally.
The 2,560-wide input message still uses a gather, so the shared expert
can overlap it and the routed computation at 30 and 32 rows too.
An explicit gather copies each owner's slice in one graph node, even
at sizes where a reduction uses two nodes. Only the owner's slice
contains valid data.

The L2 prefetcher can read the routed output projection during the
combined reduction, the next query weights during the output gather
and the GDP output weights during the recurrence. It looks up the
representation the next GEMM will actually read. This includes packed
matrices with a partial final tile. A rank that computes only a slice
of a matrix prefetches that BF16 slice. The collective windows grow
with the number of rows and respect the configured byte limit.

The expert kernels use a 16 by 64 weight layout and 32-row tiles for
the 1,536 and 1,792 inner dimensions. For up to 32 tokens each expert
needs at most one tile. A single CUDA block builds the per-expert token
masks, scans them for the row offsets and emits the tile list. Both
products use six stages of asynchronous copies for at most 320 tile
slots (32 tokens times ten routes). Larger grids use three stages so
two blocks can run on one SM.

The first grouped product applies the soft-capped squared ReLU and encodes
its output as MXFP8 in the epilogue. It rounds the projection and
activation to BF16 at the same points as the separate kernels. Each
32-value group retains its original codes and scale. The first product's
input fits in the second product's output buffer until the latter starts.

The GDP decode path groups the query, key, value and output-gate
projections. The gate matrix and both coefficient matrices are
contiguous on each rank. The fourth product returns 640 gate values,
30 beta values and 10 decays per row. Prefill retains the original
three separate products to preserve the GEMM reduction order.
The GDP path precomputes the convolution and update coefficients before the
recurrence. For batches of at least 64 rows without rollback snapshots,
each warp loads inputs two tokens ahead within its span. The state still
receives the three corrections in order. For 128 rows or more, a block
keeps one token's three updated BF16 residual streams in registers
through the next layer's normalized reads. Smaller batches use separate
grids to spread each token's writes across more SMs.

The lossless packed GEMV handles the 1,792-column shared
output and 2,816-column draft fusion by reusing the first two partial
steps' registers for the last 256 columns.
The `mma_gemv_test` checks both widths against the original BF16 weights
with FP32 and BF16 outputs.

## Adaptive verification

A greedy pass can check zero through three proposals after the pending
token. The scheduler estimates prefix survival from the product of the
draft probabilities. An extra verification row is worthwhile when its
expected token gain exceeds what the engine could generate in the same
time. The template starts with 46.5 ms plus 2.2 ms per target row.
Each rank updates its rate from the same committed token count and
modeled time, so the ranks agree on the graph without exchanging timings.
In a batch, the scheduler accounts for each request's remaining budget
and recent progress, then packs the chosen prefixes into an available
graph size.

The graph's row spans and the physical request slots are independent.
After a request finishes, a smaller graph can serve the remaining slots.
Positions, recurrent state, proposals, RNG counters and confidence stay
with the physical slot. A rollback restores the snapshot at the accepted
row in the packed pass. Every accepted row updates the draft K/V and
index keys. The first draft step gathers the residual and normalized
input of the last valid row of each request before forming attention
queries, index queries and index weights. Only those rows run selection,
sparse attention, the output projection, experts and vocabulary scoring.
The picker reads the resulting logits at the original row position.

The three-token chain generates two proposals after a scalar pass checks
fewer than two. A packed pass uses the same rule on the mean number
checked per graph slot. With up to four requests, the third pass covers
the whole group once the mean reaches two. At that threshold, larger
groups run a third pass on half the slots rounded up, plus one slot per
additional verification row, capped at the graph's request count. The
scheduler orders requests by the depth just chosen. Ties favor slots
whose previous proposal was shorter. The first two passes can therefore
restore a slot's full depth. Both the picker and the graph feed use the
same limit. The next pass only reads proposals the last graph generated.

The schedule for sampled proposals uses completed passes of
the same request. For each position, the engine counts how often the
target accepted the whole prefix among passes that checked that position.
It adds one success and one failure to smooth the estimate. It caps each
fraction at the preceding prefix's survival probability, then divides
by that probability to get a conditional estimate. These counts reset
when the slot closes. They never depend on the pending proposal.

With `engine.lookup_draft` enabled, an unconstrained sampled request can
use a complete continuation from committed prompt and output tokens.
The match must reach `lookup_nstrong`. Its selection is independent of
the neural draws. The verifier and the host fallback treat each replaced
proposal as a point mass, including when the lookup and neural token
happen to coincide. Greedy requests may also use weaker matches on
agreement. The sampled path avoids partial replacement because later
neural draws depend on their original prefix.

### Longer copy requests

For workloads dominated by verbatim reproduction and sparse edits, the
existing `engine.lookup_tail` can extend verification to seven proposals.
Use these overrides in the four-rank template's `engine` section for a
dedicated run.

```json
{
  "max_concurrency": 4,
  "mtp_depth": 3,
  "mtp_schedule": false,
  "mtp_schedule_drawn": false,
  "mtp_schedule_adapt": false,
  "mtp_schedule_per_request": false,
  "lookup_draft": true,
  "lookup_tail": 4
}
```

Four full blocks occupy all 32 target rows. This fixed path generates
the longer neural chain on replay even when history replaces its
proposals. To isolate the effect of history, repeat with `lookup_draft`
false and the same tail. Edits that repeatedly change the next token
can break many matches. Fresh code and reasoning still pay for the
extra rows. Keep the deployed eight-slot schedule for general traffic.

A full 32-row graph uses two-stage reductions for wide boundaries.
Allow up to 220 target collective nodes, a target pick, six nodes per
draft and one extra node for the first wide draft fusion. The default
depth of three fits the regular allocation of 256. The seven-proposal
case needs room for 264. Size the write transport's node storage and
memory plan together before capture.

The [tree verification design note](nemochonk_tree_verification.md)
covers the cost and correctness checks for branching beyond one chain.

### Parallel draft feasibility on three ranks

These estimates assume a proposed five-layer BF16 drafter with hidden
width 5,632, FFN width 12,288, 32 query heads and eight KV heads.
A compatible checkpoint and loader support are still required.
The deployment continues to use native MTP.

The three-Spark template uses a 4,096-row prefill workspace and eight
request slots. The drafter would keep each group of four queries with its
KV head. The widest draft vocabulary slice holds 87,424 rows.

| Rank | Query / KV heads | FFN rows | BF16 weights | BF16 draft KV | Estimated total |
|---|---|---:|---:|---:|---:|
| 0, 1 | 12 / 3 | 4,096 | 1.542 GiB | 1.875 GiB | 3.633 GiB |
| 2 | 8 / 2 | 4,096 | 1.475 GiB | 1.250 GiB | 2.941 GiB |

These are incremental planning estimates before graph growth and any
savings from removing MTP. Obtain each slice with `DFlash2Config::tp_slice`.
Use `dflash2_weights_bytes` on the local dimensions at world one, then
pass that weight count to `DFlash2Drafter::plan_entries` at world three.
Use 32 decode rows, 4,096 workspace rows and the widest vocabulary slice.
The draft KV planes add two BF16 arrays of 262,144 positions × five
layers × local KV heads × 128 channels. The feature path and scratch
account for the remaining 0.216 GiB per rank.

The standard BF16 loader requires even head counts across ranks.
A Flash integration needs unequal row slices for Q, K and V, matching
input slices for O and a native weight count for the planner. Compare
the summed projections against an unsplit checkpoint before testing
acceptance. At seven proposals a full block costs eight verification
rows. Four blocks fill the 32-row target graph. Serving eight clients
at once requires shorter proposals or another pass. Include both
concurrency levels in the comparison with native MTP.

## Draft vocabulary search

With `engine.draft_head` set to `screen`, each rank builds an auxiliary
2-bit index of its local vocabulary rows. A fixed sign pattern and a
128-element Walsh-Hadamard transform rotate each weight row at load
time. At runtime the same rotation uses FP32 arithmetic and stores the
result in BF16 in the draft FFN's input buffer. Eight warps each score
16 vocabulary entries against up to eight requests. Each lane reads
the codes for four consecutive tensor-core instructions in one word.
The dot products accumulate in FP32 before applying the per-token scale.

The maximum in each block of 128 vocabulary entries determines which
blocks reach the exact rescore, subject to the error margin and the
configured cap. The draft uses the original BF16 weights for those
blocks and assigns the other entries negative infinity. The sampler
retains the distribution it actually drew from. Target verification
and prefill still use the entire output matrix.

## Attention, state and images

The paged pool holds K, V, the two scales of each and one 128-wide index
key with its scale. Prefill through 2,048 tokens uses every causal key.
Rows beyond that threshold use the sparse selector. In decode the
normalization kernel gates the two BF16 index projections when all
queries fit the dense prefix. Index keys are written at every position.
The FP8 selector scores 16 keys against eight heads in each warp. Up to
four consecutive queries from one request share each index tile. A
second kernel selects from the score keys and radix histograms, with
the original token position breaking ties. Refinement uses one block
per query, with 1,024 threads through eight rows, 512 through 32 and
256 for larger groups. Prefill scores up to 96 queries per launch.

The eight-head selector stores the inverted sortable FP32 score in
32 bits. The pool position is already the column index. Each refinement
pass restores that position as the low bits of the comparison key in
registers. At 96 rows and 1,048,576 positions this saves 384 MiB per
rank. The 32- and 64-head paths retain their full comparison keys.

### Distributed index selection

K/V, index keys, index queries and index weights are replicated.
Only the sparse attention query heads are partitioned. During target
prefill, assign each eligible query to the rank that owns its stripe
in the bulk all-gather. Compute ownership once per walk and reuse it
at all twelve sparse layers. The owner scores the full visible prefix
and selects 2,048 logical positions in the same order as the local
selector. Each rank maps those positions through its own page table
before computing attention.

Use this exchange for prefill spans of at least 512 rows starting at
position 8,192 or later when the transport supports the deal. By then
every list is full. The ranks reconstruct counts locally. When the
last position is at most 65,535, borrow the attention output buffer
for unsigned 16-bit IDs. A span crossing that limit exchanges the
original 32-bit IDs in place. Both transfers copy bits without a
floating-point reduction. Settle outstanding folds and finish the
local selector and packing kernels before the transfer. Decode,
graph capture, short spans and transports without a bulk gather
keep local selection. Mixed walks apply the choice separately to
each prefill span and keep the decoder prefix local.

### Attention and state

Decode uses split attention. A prefill span of at least 128 rows uses
a warp per query to share K/V reads among its local heads. Select this
path per request before coalescing neighbors so the batch's total length
cannot change the softmax reduction order for a short prompt. Keep projection
groups of 32 rows or fewer separate as well. Their tensor-core dispatch
threshold stays fixed when the draft depth changes.

On both Flash deployments, a warp prefill can expand FP8 keys and
values to BF16 once in split-attention scratch.
The visible prefix limit is 12,288 tokens below 2,048 queries, 14,336
from 2,048 queries and 16,384 from 4,096 queries. The prefix must also
fit the scratch buffer. Each request uses its own page table.
The warp kernel then reads the same BF16 values in the same order.
Beyond the cutoff, dispersed selections can make the expanded cache
more expensive to read. Those spans retain direct FP8 reads.

Recurrence snapshots contain the convolution
history and FP32 matrices. An MTP proposal consumes the previous normalized
hidden and the next input embedding. A prefill of this single draft layer
ends after its K/V and index append.

Pixtral receives normalized BF16 patches on every rank. All 30 layers use
two-dimensional rotary attention over one image, with a 256-query tile to
bound the score workspace. The merger puts each channel's four neighboring
patches together before the learned projection. The adapter supplies rows
to the target embedding and the shifted draft embedding. Pixel data and
geometry are part of the prefix key.

## Profiling decode graphs

Collect a single rank's CUDA trace with Nsight Systems using
`--trace=cuda --cuda-graph-trace=node`. Set `DGPP_NEMO_ROUTE_COUNTS=1`
for the diagnostic run. At shutdown rank zero logs total calls and
distinct expert counts per slot count and row count. Draft passes use
slot count zero. Through 32 rows the route table has exactly one tile
per active expert. Negative padding contributes no tiles. Normal serving
uses the uninstrumented kernel.

Export the trace to SQLite with `nsys export --type sqlite`. Supply the
matching rank log and sustained bandwidth of a read sweep on the same
device in decimal GB/s.

```sh
python3 scripts/nemochonk_profile.py "$TRACE_SQLITE" \
  --rank-log "$RANK_ZERO_LOG" --read-gbs "$MEASURED_GBS"
```

The report groups launches by physical slots, rows, draft widths and
projection gathers. The GPU span is the interval from the first kernel
start to the last kernel end. The bus intervals separate overlap with
compute, overlap with prefetch alone and time on its own. Individual
kernel sums may overlap across streams.

For an experiment that changes projection widths, capture demangled kernel
names. The profiler identifies the output gather from the rank-major
residual writes in a complete 92-layer graph. With missing or unrecognized
specializations it falls back to the standard Flash width cutoff.

Add `--eager-walks` to check where prefill splits a prompt. The report
lists eager target walks in capture order with their starting timestamp,
row count, GPU span, idle gaps and bus overlap. Each walk starts at the
embedding and stops before the next embedding or graph replay. The
profiler requires 40 GDP recurrences and 92 residual updates, which
excludes shifted draft passes. Match these intervals to request logs
before attributing a one-row walk to a prompt boundary. Eager decode can
also produce a one-row walk. Use the engine's prefill counter for request
timing.

Use `--world 3 --rank 0` for a three-rank head trace. Choose the
corresponding rank for a peer trace. The default is rank zero of four.
When analyzing an earlier TP3 build that used raw BF16 for all three
output projections, add `--raw-tails`.

`read_ms` divides the modeled matrix payload by the supplied bandwidth.
Each active expert reads two local matrices of 1,536 by 2,432 elements
on TP3 or 1,536 by 1,792 on TP4. One scale byte covers 32 packed 4-bit
weights. The model uses the mean distinct expert count in each shape
and includes the lossless decode matrices, raw BF16 slices and draft
screen. The estimate includes both BF16 index projections by default.
Pass `--short-context` for traces where every target and draft query
stays within the first 2,048 tokens. Mixed traces may overestimate
projection traffic. Omitting the log leaves expert bytes and the read
estimate unset. Cache hits, repeated loads, BF12 outliers, rescore candidates,
activation and state traffic can all change actual memory traffic.
Use `read_fraction` to compare the estimated read time with the mean
graph span. Hardware counters are needed to measure DRAM utilization.

## Validation

`nemochonk_layout_test` checks the Flash weight census, coverage of
every split tensor across three ranks, and bytewise copies of padded
rows and columns without a checkpoint. The CUDA test covers the
14-head recurrence, 11-head attention, 2,432-channel expert kernels and
both sizes of draft vocabulary slice.

On 2026-12-30 the three-Spark configuration with checkpoint-only weights
and 28 Gb/s bulk pacing served eight concurrent requests
covering both vocabulary boundaries and token 262,143. It also handled
streaming, sampling, a named tool call and seven new prompts while an
eighth request decoded. A 262,104-token uncached prompt occupied all
4,096 blocks with its output reservation. The completion recalled the
word at the start of the prompt and generated 20 tokens.

After restarting from the resident images with `--no-mtp`, the four
96-token greedy replies from `scripts/serve_greedy_transcript.py` matched
the MTP run exactly. All three ranks ran the same binary with zero swap.
The operation streams matched across ranks in each run.

The standard `vision_api_check.py` failed on a single 112 × 112 color
swatch at each world size. The [model card](model_cards/NemoChonk-Flash-422B-A24B-Preview.md#requests)
records the answers. With 224 × 224 swatches and the 4,096-token chunk
checks used for Nano, both Flash deployments passed single and paired
images, streaming, multiple choices, concurrent requests and images
straddling a chunk boundary.

The prompt fixtures use mistral-common 2.0.0rc1 with the revision above.
Run the `nemochonk_test` and `nemochonk_kernel_test` CTest cases for
prompt IDs, routing, the first GDP update, chunked versus stepped state,
FP8 cache scaling, patch ordering, projection gathers and bytewise
comparisons of the expert tile maps, activation codes, scales and two
expert matrix layouts. The selector tests compare full score keys and selected
IDs against a zero-padded 32-head reference, including ties and negative
padding. They also check mixed-span ownership, the unsigned 16-bit
boundary and full-width IDs. The draft tests check cache writes and
index queries with partial and empty prefixes. `head_screen_test` checks
the BF16 screen against an independent host rotation and dot products,
including partial vocabulary blocks and batches. The scheduler cases
in `unit_tests` cover the graph budget and row selection. The CUDA
cases in `glm_pick_test` exercise the shared sampler, block verification,
confidence publication and rollback with reordered slots, unequal spans
and padding.
The [deployment notes](model_cards/NemoChonk-Flash-422B-A24B-Preview.md)
cover launch and request defaults.
