# Amazon Ergo (EXL3 packs) on dgpp: architecture facts and design

Status: section 8. The engine serves the `HawkBearPig/Ergo-EXL3-*` packs of
`Amazon-FMR/Ergo`. The architecture study uses Amazon's model cards, the
release `config.json`, the safetensors headers of the BF16 release and the
Transformers 5.25.0 implementation (`models/ergo/modeling_ergo.py`), which
states the released arithmetic: which values are fp32, which are bf16 and
where each rounding sits.

The [four-rank decode profile](experiments/ergo-decode-profile.md) covers
verification after a burst, GPU time by stage, collective waits, residual
kernels and expert input rotations for the 3.08 bpw v2 pack. It also
traces bursts of slow decode steps to proactive memory compaction on
the late rank and tests the [recommended host policy](configuration.md#linux-memory-compaction).

The [decode work study](experiments/ergo-decode-work.md) measures expert
reuse within and across requests. It shows how to compare verification
depth, step cost and client update latency on matching transcripts.

The [TP4 projection study](experiments/ergo-tp4-projections.md) explains
how to preserve the split sum order for FP32 QKV, how to size a lone
request's final verification pass and how changes in rounding affected
the next-token distribution. It also covers the [target head and draft
table](experiments/ergo-tp4-projections.md#two-different-vocabulary-operations)
and [replaying fixed verify depths](experiments/ergo-tp4-projections.md#holding-decode-work-fixed).

## 0. Summary

Ergo (`ErgoForCausalLM`, `model_type ergo`) is a mixture-of-experts decoder
with 1.1 trillion parameters: 64 layers, hidden size 8,192, a vocabulary of
262,144 tokens and a positional ceiling of 1,048,576 tokens. Layer 0 has a
dense MLP. Layers 1 to 63 each hold 256 experts and route a token to eight
of them beside one shared expert.

Four things shape the engine's work.

1. **An fp32 residual stream with bf16 branches.** Each branch reads a
   normalized bf16 copy of the stream, and a learned gate blends the
   normalized branch output back into the fp32 stream.
2. **Two kinds of attention.** Every fourth layer attends over the whole
   context and carries no positional signal. The other 48 layers attend
   over the last 512 positions with a rotary embedding.
3. **A normalization per expert.** Each routed expert's output passes
   through its own RMSNorm with a learned scale before the weighted sum.
   A rank that holds a slice of an expert cannot normalize its partial
   output, so every route's row crosses the ranks.
4. **Size.** The 3.25 bpw pack is 427 GiB. Four Sparks hold 107.7 GiB of
   weights each, which leaves the caches about 6 GiB a rank.

## 1. The model

### 1.1 Configuration

| field | value |
|---|---|
| layers | 64 |
| hidden size | 8,192 |
| attention | 64 query heads, 8 key/value heads, head width 128 |
| full-attention layers | every fourth: 3, 7, ..., 63 |
| sliding layers | the other 48, window 512 including the query's own position |
| rotary base | 1e6, on the sliding layers only |
| dense MLP (layer 0) | intermediate width 32,768 |
| experts (layers 1 to 63) | 256 routed of width 4,096, top 8 a token, one shared of width 8,192 |
| routed scaling factor | sqrt(8) |
| norm epsilon | 1e-12 |
| vocabulary | 262,144, embedding and head untied |
| positions | 1,048,576 |
| end of sequence | ids 1 and 248 |

The parser (`models/ergo/config.hpp`) reads every field the engine depends
on and refuses, by name, the settings it does not implement: an attention
scale on the full layers, a head width other than 128, a routing method
other than the sigmoid top-k, a latent expert width, tied embeddings.

### 1.2 A layer

With `h` the fp32 residual stream:

```
x  = bf16(norm_a(h))
h  = gate_a(post_norm_a(attention(x)), h)
x  = bf16(norm_f(h))
h  = gate_f(post_norm_f(feed_forward(x)), h)
```

Every norm is an RMSNorm with fp32 weights. A gate has one learned vector
`w` and returns `sigmoid(w) * branch + sqrt(1 + sigmoid(w)) *
exp(-softplus(w) / 2) * h`. The loader computes the two multipliers once.
The model output reads `bf16(norm(h))` through the head, and the logits
are fp32.

### 1.3 Attention

One matrix `wqkv` produces the queries, keys and values. Each head's query
and key pass through an RMSNorm of width 128 with fp32 weights, rounded to
bf16. On the sliding layers a rotary embedding then turns adjacent pairs
`(2i, 2i + 1)`, with fp32 frequencies and float64 angles. The softmax scale
is `128^-0.5`. A sliding layer's query sees its own position and the 511
before it.

### 1.4 The feed-forward branch

Layer 0 computes `down(relu(up(x))^2)`.

A MoE layer scores the 256 experts with a bf16 router (fp32 accumulation),
takes a sigmoid, and selects the top eight by score plus a learned bias.
The bias takes part in the selection only. The eight weights are the
sigmoids divided by their sum, times sqrt(8), rounded to bf16. Each
selected expert computes `down_e(relu(up_e(x))^2)`, and its output passes
through that expert's RMSNorm with a learned scale. The layer output is the
weighted sum of the eight normalized rows, rounded to bf16, plus the shared
expert's row through its own norm.

### 1.5 The draft model

`Amazon-FMR/Ergo-dspark` is a DSpark draft model of 3.24 B parameters (five
decoder layers, feed-forward width 16,384, a 32,768-token window) that
reads the target's states after layers 1, 16, 31, 46 and 61 and proposes
blocks of eight tokens with a rank-256 Markov head. It brings no embedding
and no output head: it embeds with the target's table and projects through
the target's head.

The engine runs it on the shared block drafter (`models/dflash2/drafter.hpp`)
as the backbone `DSparkQwen3`: plain Qwen3 layers, the Markov head and the
confidence head. A pass verifies the pending token and seven proposals, so
the draft proposes seven tokens from a block of the anchor and six mask
rows. The layers are decoder layers, as the vendor's reference runs a
`sliding_attention` layer: a row reads the context before the block and
the block's rows up to its own. Each rank holds its heads' rows of the attention projections and its
quarter of the MLP, and the projection of the tapped states, the norms and
the Markov matrices whole. The draft's keys and values ride the full
layers' block table as five more planes of the pool. Its products are bf16
kernel launches with a workspace of their own, since the EXL3 products'
workspace takes no other writer. `engine.dflash_model` names the draft's
directory or repository for `dgpp-serve`, and `ergo_forward_check
--draft-dir` runs it from token ids.

`engine.dflash_weights: "fp8"` converts the draft's matrices when it loads:
each layer's five matrices and the projection of the tapped states become
e4m3 codes with one scale a 128 by 128 block. The norms, the Markov
matrices and the confidence head stay bf16, and a rank keeps the successor
matrix's rows for its own quarter of the vocabulary only. On the same text
the FP8 draft proposes blocks the target accepts as often as the bf16
draft's (4.45 against 4.44 tokens a pass with the whole block verified) and
a pass is 4.2 ms shorter.

A rank also keeps only its quarter of the projection's output rows. Each
rank sums its own columns of the five taps, and behind the last tap the
ranks fold those columns into whole bf16 rows, which the draft's norm
reads. A rank then reads 84 MB of projection a pass where it read 335 MB,
and its FP8 draft is 0.92 GiB.

A quantized draft pack stores each layer's matrices and the projection as
EXL3, the q, k and v rows as one matrix, and names each class's bit width
in its `config.json` (`"exl3"`). A rank keeps its slices of those matrices
as stored and reads the context's keys and values from the same k and v
rows. A pack may bring an output head of its own over part of the
vocabulary (`draft_vocab_size` rows, `draft_head`, and `d2t` with each
row's token id): the draft then proposes through that head and the
successor matrix's rows for the same tokens, and a rank serves its share of
the rows. `engine.dflash_weights` stays `checkpoint` for a pack.

Two packs are published. `HawkBearPig/Ergo-dspark-EXL3-4bit` holds the
layers at 4 bits and the projection at 6 and proposes through Ergo's own
head. `HawkBearPig/Ergo-dspark-EXL3-4bit-english-code` adds a 4-bit head
over the 152,064 tokens written in ASCII, the common typographic
characters, the special tokens and the byte tokens, and the template names
it. A draft step reads all of the draft's weights and the head's rows, so
the packs shorten it: 7.5 ms with the FP8 conversion, 6.1 ms with the
4-bit pack and 4.3 ms with its own head, where a rank's draft is 0.92,
0.54 and 0.67 GiB. The target accepts the packs' proposals as often as the
BF16 draft's: over 10,160 held-out blocks 2.31 proposals a block for the
BF16 draft, 2.30 for the 4-bit pack and 2.31 with its own head. The head
cannot propose a token outside its rows, 0.02 % of that text. On text in
other scripts its proposals fail, and the pack through Ergo's head is the
one to name there.

The draft's activations are large: the rows that enter a layer's output
projection and its feed-forward down projection reach millions, and an
EXL3 product keeps its rotated input in fp16. A pack therefore moves a
power of two from the input factor to the output factor of those ten
matrices, which leaves each matrix unchanged, sized from the largest input
over the calibration text (`exl3_input_shift` in the pack's `config.json`).
A block that still overflows is not finite. Its proposals fail, the
schedule verifies none of its rows, and the engine reports it once.

The engine's draft is checked against a reference forward of the vendor's
definition on the target's own states, for the BF16 checkpoint and for
both packs: the block's rows agree within bf16 rounding and the proposals
are the same tokens.

## 2. The packs

The packs keep the release's tensor names and store every projection in
the EXL3 trellis form of `docs/deepseek_v41_flash_exl3_plan.md` section 2:
a matrix `X` is `X.trellis`, `X.suh`, `X.svh` and the codebook marker
`X.mul1`. The layout name in `config.json` is `ergoq-1`.

| file | contents |
|---|---|
| `top.safetensors` | `tok_embeddings.weight` (fp32), `norm.weight`, the head `output.*` |
| `layer-NNN.safetensors` | the layer's `attention.wqkv`, `attention.wo`, the norms, the two gate vectors, and either the dense MLP (`feed_forward.up`, `feed_forward.down`) or the router (`gate_kernel` in bf16, `router_bias`), the experts' norm scales, the shared expert and `up_proj.E`, `down_proj.E` for the 256 experts |

`quantization_config.widths` gives the bit widths: the dense matrices'
(attention, shared expert, layer 0) as one width or as a list of one per
layer, one for the head, and one per layer for the routed experts' up and
down projections.

| pack | dense | head | routed up | routed down |
|---|---|---|---|---|
| 3.25 bpw | 6 | 6 | 2 on 10 layers, 3 on 38, 4 on 15 | 3 on 43 layers, 4 on 20 |
| 3.23 bpw | 5 | 6 | as 3.25 | as 3.25 |
| 3.08 bpw | 6 in layers 0 to 6, 5 in the rest | 6 | 2 on 10 layers, 3 on 48, 4 on 5 | 3 on 53 layers, 4 on 10 |

The engine reads all three width tables. Sections 6 to 8 measure the
3.25 bpw pack on the fabric and section 7.2 the 3.08 bpw pack. The 3.23
bpw pack has not been loaded.

`models/ergo/binding.hpp` lists every tensor a pack must contain with its
dtype and shape, and the loader checks a pack against that table before it
reads a byte of payload. The kernels are compiled for routed widths 2 to 6
and dense widths 5 and 6.

## 3. Placement by world size W

Rank r holds query heads `[64r/W, +64/W)` with their key/value heads.

| piece | placement |
|---|---|
| `wqkv` | the rank's query, key and value heads' output rows as one matrix `[Q \| K \| V]` |
| `wo` | the rank's query heads' input columns. The partial output is all-reduced |
| routed and shared experts, dense MLP | every rank holds every matrix on the same slice of the intermediate width: the up projection's output rows and the down projection's input columns |
| router, norms, gates, expert norm scales | replicated |
| embedding | vocabulary-sharded |
| head | vocabulary-sharded |

Slicing every expert, instead of giving whole experts to ranks, keeps a
rank's bytes per token the same for every routing, so no rank waits on the
busiest one. Every slice is a whole number of 128-value blocks, which the
trellis form's rotations need.

The release has eight key/value heads. The collective bus supports up to
six ranks. Worlds of one, two and four keep the equal slices above.
For other sizes, each key/value head stays with its eight query heads.
The lowest ranks receive the remainder heads (2/2/1/1/1/1 at W = 6).
The highest ranks receive the remainder 128-value intermediate blocks.
At W = 6 the routed experts split 5/5/5/5/6/6 and the shared expert
splits 10/10/11/11/11/11. The DSpark draft follows the same rules.
Its optional output head and successor table split together at 128-row
boundaries, with extra blocks on the lowest ranks.

Each rank stores its own K/V planes and sliding windows. The widest
slice determines the number of prefix slots and the NVMe page layout,
so every rank can apply the same eviction and restore decisions.
`ergo_tp_test`, `ergo_engine_test` and `ergo_draft_test` cover uneven
worlds on loopback. The six-rank example uses the physical fabric.

A layer costs two collectives. The attention fold carries one row of 8,192
bf16 values per token. The feed-forward fold carries nine: a rank's
partial of every route's row, because the per-expert norm needs the whole
row before the weighted sum can form. After a fold every rank holds the
same bits, so everything behind it (norms, gates, the router) is
replicated and bitwise equal across ranks.

The fp32 embedding crosses the bus as three bf16 terms whose sum is the
fp32 value. The loader verifies that property for every row of the table.
One rank owns a token's row and the others send zeros, so the fold is
exact.

At W = 4 a rank holds 107.7 GiB of weights from the 3.25 bpw pack. The
loader writes that as a resident image on first boot (about ten minutes a
rank) and maps it afterwards (about 35 seconds).

### 3.1 The activation exchange

`engine.ergo_activation_gather` gives a rank every expert's down projection
by its output rows instead: 2,048 of the 8,192 rows at four ranks, over the
whole intermediate width. A rank then needs an expert's whole activation,
and each rank computes a quarter of it. A MoE layer makes three exchanges.

1. The ranks gather their activation slices. A token's unit holds its eight
   routed slices of 1,024 values and its shared slice of 2,048.
2. Each rank multiplies its rows of the down projections and holds its
   2,048 columns of every route's row. The ranks gather each row's sum of
   squares over their columns. A sum crosses as the four bytes of its fp32
   value.
3. Each rank normalizes and combines its own columns with the whole sums,
   and the ranks gather the combined columns.

A token sends 10,240 values a layer to each peer where the partial rows
send 73,728. A gather moves bits, so a row's value is rounded once where
the fold sums four rounded partials. On the test fixture the feed-forward
half sits 3e-4 from the host reference with the exchange and 2.3e-3 with
the partial rows.

At a world that does not divide the widths the ranks' slices differ, and a
gather needs every rank's unit to be the same size with the pieces at the
same offsets. `ErgoExchangeLayout` fixes one layout for the world. A routed
slice sits at a stride sized for the widest rank's piece and the shared
slice behind the eight routed ones at a multiple of its own stride, so a
narrower rank leaves the tail of its slots unused. The 8,192 output rows go
out in whole 128-row blocks with the remainder on the lowest ranks, the
opposite end from the intermediate remainder, and a rank's columns ride in
a slot sized for the widest share. At W = 6 a routed slot is 768 values
for pieces of 640 and 768, the shared slot 1,536 for 1,280 and 1,408, a
token's unit 7,680 values, and the rows go 11/11/11/11/10/10 blocks. The
dealt gathers of a prefill chunk reserve room for a stripe count the world
does not divide. W = 2 and 4 keep the layout above and their images.

A rank reads the same weight bytes per token under either placement, and
each placement has a resident image of its own. A recorded decode pass
takes the bus's partitioned collectives for its gathers. A prefill chunk
takes the bulk machine's gather: the bus deals a segment's stripes among
the ranks, and the model lays the chunk's units out by that deal. Plain
and drafted decoding write the same tokens, since a gather gives a row the
same bits whatever rows cross beside it.

A prefill chunk's scratch is small enough that a longer chunk fits beside
the pool. The expert layer rotates 8,192 rows at a time into one buffer
and multiplies them before it rotates the next batch, on both sides of the
first gather, so the rotated rows of a chunk never stand in memory
together. The combined columns and the embedding's terms use the
activation units' buffer while it is idle. Attention walks a chunk in
parts of 1,024 rows, so its scratch and a sliding layer's ring hold one
part whatever the chunk. A part's keys and values are in the caches before
the next part reads them, so the parts see what one pass would.

Two details of the products follow from the longer chunk. An expert with
65 or more rows left takes a block of 128 rows against one pass over its
matrix, and the rest take blocks of 64. The up projection's store writes
the squared ReLU of the value it rounds, which is bitwise what a second
pass over the stored rows wrote.

The 3.08 bpw template turns the exchange on. Section 7.3 has its
measurements.

## 4. The layer in the engine

`ErgoModel` (`models/ergo/forward.hpp`) is a `SessionModel`. Its layer code
is Ergo's own (`models/ergo/layers.hpp`, `kernels/ergo.hpp`,
`kernels/exl3_moe_rows.hpp`) on the shared EXL3 streaming core.

**Arithmetic.** The engine keeps the reference's roundings: the fp32
stream, the bf16 branch inputs and outputs, the bf16 queries, keys and
route weights, the bf16 rounding of each normalized expert row. A row's
sum of squares runs in a fixed order, so a row's result does not depend on
the rows beside it. ReLU keeps a NaN, as the reference does.

**Projections.** Every projection stays in its trellis form. The kernels
decode the codes as they multiply, so a decode step reads 3.25 bits a
weight from memory instead of 16.

**Experts at decode.** Up to 64 rows take the slot form: one launch for
the up projections with the squared ReLU and one for the down projections
over the rows' nine slots each, sorted by expert so that rows sharing an
expert stream it once. The down launch writes one row per route.
With activation exchange on four ranks, a one-row step caps the up and
down projections' asynchronous copy pipelines at four stages. Larger
batches keep their configured stage caps.
For contiguous rank runs on four ranks, the up projection writes the
eight 1,024-column pieces and the 2,048-column shared piece directly into
each token's unit. The down rotation uses the shared-first order to assign
eight blocks to each 8,192-column shared row and four to each 4,096-column
routed row. Each block reads 1,024 gathered columns. Mapped gathers and
other geometries keep the separate pack and general slot rotation.

**Experts at prefill.** A longer batch takes the grouped form: the routes
sorted by expert on the device and one grouped launch per projection, so
each expert's matrices stream once for all of its rows. The up
projection's input rotation reads each route's token row through the
sorted order's row map, so no pass copies the rows into that order first.
The routed launches run on the experts' segments cut into the product's
64-row groups, so a grid holds no block without rows. A product block
stages and multiplies only the 16-row tiles its group fills: the groups
hold 25 rows on average. The fold carries the rows in that order (every rank
orders them alike), and the combine reads them through the slot map. Both
forms write the same bits for a row.

**The combine.** One launch computes each route row's normalizer and a
second forms the scaled, weighted sum, both spread over the device.

**Prefetch windows.** A decode step is a serial chain, and whenever the
chain waits on latency the memory system idles. Windows on a side stream
read the next known matrices into the L2 cache in that time. Under the
feed-forward fold: the next layer's norms, gates and `wqkv`. Beside the
`wqkv` product, which then computes out of the cache: as much of `wo` as
the cache holds next to it, and the rest behind it. Beside the `wo`
product and the attention fold: the router and the shared expert's up
projection. With activation exchange, the shared slots form one run at
the front of the order. Batches of up to 32 rows process that run in
one or two 16-row tiles in the first launch, before the routed experts
can evict the shared weights. Larger batches use a separate launch for
long runs. A window during the activation gather fetches the shared down
projection. Results are bit-identical with the windows on or off.

## 5. Caches

The sixteen full-attention layers keep their keys and values in the paged
pool (`MimoKvPool`, 64-token blocks). `engine.kv_dtype` picks the rows'
form: bf16, or FP8, where a head's row is 128 e4m3 codes and one scale
(its largest magnitude over 448). An FP8 token costs 8.25 KiB a rank across
the sixteen layers against 16.0 KiB in bf16. The attention kernels read a
code as its own value, which is exact in bf16, and apply the row's scale
once to the key's score and once to the value's probability. The sliding
layers' rings and the draft model's planes hold bf16 rows in either case.

On a 1,024-token text the FP8 cache picks the same next token as the bf16
cache at 90.5 % of positions and finds the text's own next token as often
(492 positions against 499). A 12-bit code, with an error eighty times
smaller, moves as many picks, and nearly all of them are at positions where
the bf16 cache also missed the text: the model's routing turns any small
change in a row into a different near-tie. At a 32,768-token context a
decode step takes 42.5 ms with FP8 rows and 42.9 ms with bf16.

The 48 sliding layers never read more than 511 positions back, so each
request owns a ring per layer (`KvWindowCache`) reached through a static
cyclic block table. A ring holds the window plus one walk's rows. Full
history for these layers would cost about 12 GiB a rank at 262,144 tokens.
The rings cost megabytes.

A prefix snapshot holds the full layers' blocks and, for the sliding
layers, the last 511 positions' rows (about 24 MiB a rank). The NVMe cold
tier stores and restores both. A snapshot opens at its own position only,
since the rings hold nothing older. The cache cuts a prompt where a turn
ends (`<ctrl100>`), so a prompt's first cut is the end of its system turn,
tool definitions included. A system turn of 1,024 tokens or more gets a
snapshot of its own there, and every conversation under that system prompt
opens from it: of a 1,127-token prompt 1,111 tokens come from the cache.
Conversations that arrive together before the first of them has prefilled
that head each compute it.

A finished reply leaves its snapshot at its last token, where the next
turn cuts. A step with a draft often commits the end of the turn together
with the tokens after it, and the model's state then stands a few rows past
the reply's end. The snapshot is taken behind the step all the same: the
rows before a position do not depend on later rows, and a ring holds the
window and a whole step's rows. A tool call in the history is written as
the model wrote it when the client returns the same arguments in another
key order or spelling (`text/call_text.hpp`), so the prompt repeats the
reply token for token and the next turn opens on the whole conversation.

## 6. Validation

| check | what it holds |
|---|---|
| `ergo_kernels_test` | every row kernel bitwise against a host statement of its arithmetic. The EXL3 expert kernels against the strict host oracle, stage by stage. Row results independent of the batch. The grouped form bitwise equal to the slot form |
| `exl3_gemv_test` | the streaming core at Ergo's shapes and widths, 2-bit and 5-bit included |
| `ergo_forward_test` | a five-layer synthetic checkpoint against a host reference written from Amazon's code: exact routes in every MoE layer, each half-layer within its rounding bound, at dense widths 6 and 5 |
| `ergo_tp_test` | worlds of two to six ranks, uneven ones included, with and without the activation exchange: bitwise agreement across ranks, the sharded embedding exact, each half-layer within bound of the reference |
| `ergo_decode_test` | the session surface: verify rows equal scalar steps bitwise, rollback, interleaved requests, ring wrap, prefix snapshots hot against cold, snapshots behind a multi-row step in both cache formats, the window's edge |
| `ergo_engine_test` | the graph engine's transcripts equal the eager engine's |
| `tools/ergo_reference_dump.py` | Amazon's Transformers implementation, layer by layer, on a pack's weights through an independent EXL3 decoder, compared with a state dump of the engine |

On the 3.25 bpw pack the engine agrees with Amazon's implementation at all
64 layers of a 60-token prompt: the embedded rows are bit-exact, all 3,780
rows select the same eight experts, and each half-layer differs by 0.6e-3
to 5e-3 in relative terms per row (median), which is the distance between
the reference's own bf16 and fp32 paths.

`apps/ergo_forward_check` runs a pack from token ids, one process per rank
(`scripts/fabric_ergo_forward.sh` starts a world): a forward with per-layer
state digests that every rank must print alike, decode steps on the eager
or the graph engine with their step times, and the state dump the
reference tool reads.

## 7. The decode step

On the [v2 template](model_cards/Ergo-EXL3-3.08bpw-v2.md), a plain decode
step at W = 4 uses about 7.31 GB of target matrix weights per rank. This
estimate combines 4.06 GB of fixed projections and routers with 3.25 GB
of routed experts, weighted by the checkpoint's calibration routes. The
unpacked BF16 head raises the total to 7.58 GB. These are logical weight
bytes. They exclude K/V reads, scales, activations and communication.
During speculative decoding, verification rows can share expert weights
and one head read can cover several emitted tokens.

On the earlier 3.25 bpw pack, one row at W = 4 reads 7.55 GB a rank.
This includes 3.38 GB of routed experts, 1.59 GB of shared experts,
1.81 GB of attention projections, 0.26 GB of routers, 0.40 GB of head
and 0.10 GB of dense MLP. At the Spark's 233.6 GB/s read
ceiling that is 32.3 ms. The routed experts are known only once the router
has run. Everything else is known ahead and is what the windows fetch.

A layer of the step runs about 570 µs. The two expert launches stream at
the memory ceiling for 260 to 330 µs. The folds run on the bus's flag
transport (`engine.collective_transport: "flag"`, which the template
sets): 29 µs for the attention fold's 16 KiB and 56 µs for the
feed-forward fold's 147 KiB, which is 455 KiB in and out of each rank's
200 Gb/s port. Of the 56 µs, about 30 is the wait for the peers' rows to
arrive. A fold on this transport polls a 16-byte flag while it waits and
reads nothing else, so the windows that fetch the next weights keep the
memory system to themselves. The two attention projections take
about 70 µs, mostly out of the cache, and the small kernels about 75.

Measured on four Sparks with `ergo_forward_check --graph-steps` (the graph
engine's replays, a 68-token code prompt, a different prompt per request,
the 3.25 bpw pack, the template's settings except its depth for each
request: the `flag` transport, FP8 key/value rows, the 4-bit draft pack
with its own head, one verify depth a batch from four options). The template names the draft model and the
scheduled verify depth (`engine.mtp_schedule`): a pass verifies the
pending token and the leading proposals that the draft's confidence backs,
then proposes the next seven tokens. The template models a pass as 46.3 ms
plus 9.5 ms a verify row, the schedule's two constants
(`mtp_schedule_base_ms` and `mtp_schedule_row_ms`). Tokens/s is the sum
over the live requests:

| live requests | no draft, ms a step | no draft, tokens/s | draft, tokens a pass | draft, ms a pass | draft, tokens/s |
|---|---|---|---|---|---|
| 1 | 39.2 | 25.5 | 4.25 | 96.9 | 43.9 |
| 2 | 56.1 | 35.7 | 7.98 | 152.5 | 52.4 |
| 4 | 78.8 | 50.8 | 14.83 | 215.4 | 68.8 |

Over HTTP one request of 400 tokens decodes at 42.1 tokens/s after a 0.38 s
prefill of its 65-token prompt, 40 tokens/s with the prefill in the time.
Two greedy requests decode at 54.8 tokens/s summed and four at 66.3,
which is 45.7 and 57.1 with prefill and queueing in the time. At
temperature 0.8 one request decodes at 36.8 to 41.6 tokens/s and four at
61 to 68 summed. Eight requests on the four slots finish at 52 to 54
tokens/s by the wall. The first text arrives after 0.4 s at one request
and 0.9 s at four. A 77,000-token prompt prefills in 162 s.

The draft's rows count the passes after the sixteenth of eighty, past the
ones that record a graph. The transcript is the plain decode's token for token at
every depth, and a verify row's logits are bitwise a single-row pass's.
Tokens a pass follow the text.

Prefill of a 1,024-token chunk takes 1.83 s (558 tokens/s) without the
draft and 1.86 s (551 tokens/s) with it. A process's first request takes
70 ms longer. A MoE layer's fold is in two
steps. A reduce-scatter gives each rank the whole sums of the tokens it
owns, one token's nine rows a stripe. The rank normalizes and combines
those tokens' routes, and the ranks then fold one row a token, where the
other ranks' rows are zero. Each rank sends 138 MB a layer that way. A
fold that gave every rank every route's rows sent 226 MB.

The folds are the largest single item of a chunk. The bus moves them in
segments of 64 stripes, and a segment of the reduce-scatter takes about
510 us. Its phases overlap. The kernel stages the outbound stripes in
groups and releases each group to the engine, so the first stripes leave
35 us into the segment while the rest are staged. All of a rank's lanes
post on one pace tick, 170 Gb/s into each port. The blocks that staged
fold each stripe as soon as its three rows have landed, and the proof
follows the last arrival by 10 us. A chunk's 8.7 GB a rank would cross in
0.41 s at that pace, and the folds take about 0.65 s.

A short prefill folds rows that fit two latency slots, up to 144 tokens on
the four-node template. Those folds run as stream collectives on the
latency transport, on the model's stream: a 1.1 MB fold takes 189 us on
the flag kernel. A 68-token prefill takes 380 ms (179 tokens/s).

### 7.1 Memory

The measurements in sections 7.1 and 7.2 used two CUDA graph executables
per shape. With per-request DSpark scheduling, Ergo now shares one
executable between the two replay events. A repeated shape waits for
its previous use of the collective buffers to finish. Different shapes
can still overlap. The four-slot templates record 16 scalar graphs,
3 full batches, 33 batches with variable verify depths and 12 tails for
steps that also prefill. The [v2 model card](model_cards/Ergo-EXL3-3.08bpw-v2.md)
describes the current memory budget.

A node has 123.1 GiB and the weights are 107.7 of them. The table follows
a node that runs only the server through a boot of the template: four
request slots, a 159,296-token pool, a 0.25 GiB prefix cache and the
decode graphs of the per-request schedule. Available is the kernel's
`MemAvailable`, the memory it will hand out.

| Step | Takes (GiB) | Available after (GiB) |
|---|---|---|
| The idle node | | 119.3 |
| The server before it loads the model: 1.05 of bus buffers, the CUDA runtime, the binary and its libraries | 2.0 | 117.3 |
| Weights | 107.7 | |
| Keys and values for 159,296 tokens: the full layers' FP8 rows and the draft's bf16 planes, 13.3 KiB a token | 2.0 | |
| Window rings of the sliding layers | 0.3 | |
| Activations, expert scratch and layer objects | 0.6 | |
| Draft weights and workspace | 0.8 | |
| Prefix cache | 0.2 | |
| 128 decode graphs and engine buffers | 3.0 | 2.7 |
| The driver's page records for all of that | 1.55 | 1.15 |

The server's memory plan is the seven model rows, 114.57 GiB. The start-up
check runs when the bus is up and passes when the plan and the page
records fit in the available memory it reads. It keeps no margin, and its
log line gives what the plan leaves. `engine.memory_headroom_gib` sets
memory aside for whatever else a node runs, and the template sets none.

The pool is the largest the head node accepted. That node also ran 0.6 GiB
of an operator's sessions, its available memory at the check moved between
116.65 and 116.94 GiB from boot to boot, and 159,296 tokens fit the lowest
of those. Its check leaves 0.67 GiB on the boot measured here and it had
0.62 GiB available at its lowest. The three nodes that run only the server
have 1.10 to 1.26 GiB by their checks, 1.21 to 1.27 GiB when they listen
and 0.98 to 1.18 GiB at their lowest under eight concurrent streams and a
77,000-token prompt. They accept a 201,472-token pool with the same
graphs. No part of the server is in swap on any node.

The page records are the driver's bookkeeping. It keeps a page array, a
descriptor and an IOMMU entry for every 4 KiB page it hands out, which
comes to 1.35 % of the memory: 0.70 GiB of page arrays, 0.63 GiB of kernel
slab and 0.22 GiB of IOMMU page tables for a 114.07 GiB plan.

`MemFree` reads 0.2 to 0.7 GiB above these figures. The kernel never
hands out the reserve of its low-memory zone (0.48 GiB,
`vm.lowmem_reserve_ratio`) or the pages under its watermarks, which it
raises by up to 0.44 GiB under fragmentation
(`vm.watermark_boost_factor`).

The load does not peak above the running footprint: the loader frees its
2.4 GiB pinned staging mirror before the caches are allocated.

A pass with the draft's block is about 2,000 kernel nodes and its graph
holds 26 to 31 MiB, half on the device and half on the host. The template
schedules a verify depth for each request from four options
(`engine.mtp_schedule_per_request`), which makes 104 graphs: 32 for the
slots at the block and at three reduced depths, 6 for the batch families
at the block and 66 for them at each total of verify rows. They take 2.87
GiB a node. A batch replays the graph of its total whatever depths its
requests take, so a family holds no graph of one reduced depth. A step
that also prefills runs its verify beside the prefill and replays only the
pick and draft tail, a graph of 2 MiB: 24 more, one for each batch family,
depth option and parity. The warm-up records all 128, the engine logs any
graph it records later, and none is recorded while serving. One depth for
the whole batch needs 56 of the large ones, 1.63 GiB, which leaves room
for a 262,144-token pool.

### 7.2 The 3.08 bpw pack

Its weights take 102.2 GiB a node where the 3.25 bpw pack's take 107.7, and
its resident image 99.8 GiB. The engine's states agree with Amazon's
implementation over the first sixteen layers of the 60-token prompt, the
change of the dense width at layer 7 among them: the reference reads 6
bits in layers 0 to 6 and 5 bits after, as the config says, all 960 rows
select the same eight experts, and each half-layer differs by 1.2e-3 to
3.6e-3 per row (median), the 3.25 pack's range. A forward at four ranks
gives the same 130 digests on every rank.

The measured template held a 481,280-token pool, a prefill chunk of 2,048 tokens,
a depth for each request with the 128 decode graphs, and a 1 GiB prefix
cache. A sampled request draws its drafts at half its own temperature and
follows the schedule (`engine.mtp_draft`, `engine.mtp_draft_temperature`,
`engine.mtp_schedule_drawn`). A request decoding alone takes a lookup
proposal for text that lies beyond the draft's window
(`engine.lookup_draft`). The plan is 114.09 GiB with 1.54 GiB of page records. The head
node's check leaves 0.7 to 1.2 GiB, by what else that node runs, and it
has about 1.3 GiB available while it serves. The other nodes have 1.5
GiB, and nothing of the server is in swap. A token of pool costs
13.4 KiB with its page records.

The pool stops short of 524,288 tokens to leave the head node that room,
and the 2,048-token chunk takes 10,240 tokens of it. The idle floor is the
chunk (`engine.prefill_idle_floor_tokens`), so a prompt that prefills
alone takes whole chunks: a chunk runs about 2.7 s, past the allowance the
3 s first-token target gives. While another request decodes the targets
size the chunk as before. With 1,024-token chunks a 524,288-token pool
boots and serves too, with 0.2 to 0.4 GiB available on the head node: 97
and 94 ms a pass and 75 to 76 tokens/s summed at four requests on one
boot, 105 ms and 66 on another.

The template's measured rows are in [benchmarks.md](benchmarks.md). Over
the five prompt classes the engine decodes at 32 to 53 tokens/s at one
request, 45 to 77 at two and 63 to 92 at four, against 25.2 without the
draft. A cold prompt prefills in 3.1 s at 2,048 tokens, 11.3 s at 8,192
and 45.6 s at 32,768. A pass takes 73 ms at an empty context, 87 ms at
32,768 tokens, 81 ms at 131,072 and 92 ms at 262,144, where a
262,144-token prompt prefills in 469 s. The quality set scores 152 of 164
on HumanEval, 295 of 300 on GSM8K and 100 of 100 on extraction. The twelve
HumanEval misses are answers cut at the 2,048-token cap while the model was
still thinking, and eleven of them are correct at the retry cap. With bf16
key/value rows in the same memory the decode rates are the same and the
pool seats 304,128 tokens.

At a 262,144-token pool the pack ran the whole test set of section 7.1: two
greedy requests decode at 57.2 tokens/s summed, one at temperature 0.8 at
40.5, eight requests on the four slots finish at 52 to 54 by the wall, and
a 77,000-token prompt prefills in 167 s. A request's text differs from the
3.25 pack's, and so does the share of the draft's proposals the target
accepts.

### 7.3 The activation exchange, measured

Four Sparks, the 3.08 bpw pack, `ergo_forward_check` on the graph engine
with the template's draft settings. Each row gives the exchange beside the
partial-row fold of section 3 on the same build.

| measurement | exchange | partial rows |
|---|---|---|
| prefill, 1,024-token chunk | 1,514 ms | 1,754 ms |
| prefill of 8,192 tokens, chunks of 1,024 | 666 tokens/s | 575 tokens/s |
| prefill of 8,192 tokens, chunks of 2,048 | 760 tokens/s | 645 tokens/s |
| prefill of 8,192 tokens, chunks of 4,096 | 808 tokens/s | 681 tokens/s |
| verify pass, 1 row | 43.0 ms | 41.1 ms |
| verify pass, 3 rows | 65.9 ms | 65.0 ms |
| verify pass, 6 rows | 90.2 ms | 94.0 ms |
| verify pass, 8 rows | 105 ms | 105 ms |
| plain step, four requests | 77.1 ms | 79.0 ms |

A traced prefill chunk spends 375 ms in the bulk exchanges where the
partial rows spend 601 ms. The down projections' rotation covers the whole
activation and takes 129 ms where it took 88 ms.

A recorded collective costs 21 to 27 us in a step however little it
carries, and the gather behind the up projections also waits out the
ranks' spread in finishing them. A one-row layer makes gathers of 30, 22
and 24 us where the fold took 55 us. A three-row layer makes 50, 26 and
27 us against 101 us. From six rows the exchange is ahead.

Over HTTP on the release build, one request at a time, greedy answers of
256 tokens: the three prompt classes whose text did not change between the
two placements ran passes 2.4 to 4.8 % shorter with the exchange (math
80.6 ms against 84.7 ms at 4.11 tokens a pass). Cold prompts of 6,081 and
24,082 tokens prefilled at 699 and 697 tokens/s against 608 and 607.

The longer chunk, on the build that batches the rotations: 8,192 tokens
prefill at 665, 761 and 825 tokens/s with chunks of 1,024, 2,048 and
4,096, and the same build with one batch and 64-row blocks alone reads
658, 759 and 811. The scratch of a 4,096-token chunk fell from 2.14 GiB
to 1.06 GiB a rank. Over HTTP, one cold prompt at a time, prompts of 6,081,
12,083 and 24,080 tokens prefill at 779, 788 and 781 tokens/s with the
template's 2,048-token chunk, against 701 with 1,024, and decode reads the
same in the five prompt classes.

Two forms were measured and left out. A two-exchange form for passes of
a few rows gathers the route rows' columns and skips the sums of squares:
it ran 38.2 to 38.3 ms a one-row step against 38.2 ms, and 67.1 to 68.0 ms
at three rows against 65.9 ms. A read-ahead of the routed down projections
beside the first gather ran 38.5 to 39.5 ms a one-row step against 38.5 ms
without it: the prefetch stream is already busy through that wait.

## 8. Status

The engine loads the packs, runs them at W = 1, 2 and 4 with every check
of section 6 passing, and serves the session surface the schedulers use
(paged caches, prefix snapshots, the NVMe tier, the graph engine).
`dgpp-serve` serves the model over HTTP.

The text side:

* The tokenizer is a SentencePiece-style BPE as `tokenizer.json` holds it:
  spaces become "▁", a stretch of text between added tokens is one word of
  the BPE, and a character outside the vocabulary becomes its bytes
  (`text/spm_bpe.hpp`). It encodes as Hugging Face tokenizers does and, for
  message text, as SentencePiece does on `tokenizer.model`.
* The chat format is `Label<ctrl0>...<ctrl100>` a turn. `text/ergo_prompt.hpp`
  builds what the checkpoint's `chat_template.jinja` renders, and the server
  refuses a checkpoint with another template. A prompt is control-token ids
  around text that is encoded as message text, so a message that spells
  `<ctrl2>` holds those characters and never the token.
* A reply opens inside its reasoning, which `<ctrl2>` closes. Each tool call
  is one JSON object between `<ctrl3>` and `<ctrl4>`, and `<ctrl100>` ends the
  turn. The server returns the reasoning as `reasoning_content` and the calls
  as `tool_calls`. `enable_thinking: false` closes the reasoning in the
  prompt.
* A call is masked as the model writes it. The body between `<ctrl3>` and
  `<ctrl4>` runs under a JSON schema built from the request's tools
  (`text/json_call_schema.hpp`): the name is one of theirs and the
  arguments follow that tool's parameters, with the declared keys, every
  required key and typed values. `tool_choice` `required`, a named
  function, `parallel_tool_calls: false` and strict tools are guarantees,
  and a turn of calls ends with `<ctrl100>`. The grammar takes the JSON the
  model writes by itself: with `tool_choice` `auto` five greedy requests
  gave the same reasoning, text and calls with the mask as without it, at
  the same 42 to 56 tokens/s.
* A JSON answer is guaranteed (`response_format` `json_object` and
  `json_schema`): the answer's grammar runs between the reasoning and the
  end of the turn. Beside tools the model may call, the turn is that
  answer or a turn of calls.

The draft model runs and is not tuned:

* The model card's block is eight proposals. A verify pass holds eight
  rows, the pending token among them, so the engine proposes seven.
* The schedule's two constants are 9.5 ms a verify row and 46.3 ms a
  pass. A base of 43.0 ms, which the shorter draft step suggests, makes the
  same depth choices on the code prompt and gives 42.5 against 42.1
  tokens/s there and 39.0 against 38.9 on the chat answer, so the template
  keeps its pair.
* A batched pass can verify each request's own depth
  (`engine.mtp_schedule_per_request`): the batch takes the draft rows of
  highest predicted survival across its requests, on the greedy picker and
  on the sampling picker `dgpp-serve` builds. In the table's form it gives
  58.0 tokens/s at two requests and 73.2 at four, against one depth a batch's
  52.4 and 68.8. On four different prompts it gives 65.5 against 46.5
  plain, and on two prompts at two requests 60.4 against 35.0. One depth
  for the whole batch verifies rows that fail: in one traced pass a
  request had all seven proposals accepted and its three neighbours none,
  and the batch verified three rows of each. The template turns the rule
  on and holds a 159,296-token pool beside its graphs (section 7.1). Over
  HTTP four greedy requests decode at 66.3 tokens/s summed against 59
  with one depth a batch, and four at temperature 0.8 at 61 to 68 against
  57 to 62. At one request the draft gives 42.1 against 25.6 on a code
  prompt and 38.9 on a chat answer.
* A sampled request drafts the block's argmax by the family's
  `engine.mtp_draft` default and follows the schedule. At temperature 0.8
  the draft gives 70.2 tokens/s against 46.4 plain at four requests. A
  sampled transcript depends on the draft, so one prompt at one request
  does not compare two drafts: three drafts gave 36 to 48 tokens/s there,
  each on its own text, against 25.4 plain.
* The 3.08 bpw template draws a sampled request's drafts from the block's
  distribution at half the request's temperature, and
  `engine.mtp_schedule_drawn` lets those draws follow the schedule. Without
  that key a drawn draft verifies the whole block every pass. The target
  accepts a draw more often than the argmax where its own distribution is
  spread. At temperature 1 and top_p 0.99, with the whole block verified
  over four prompts and four seeds, a pass commits 3.01 tokens against 2.82
  and the first draft passes 68 % of the time against 65 %. Draft
  temperatures of 1.0, 0.7 and 0.3 gave 2.96, 3.09 and 2.98 on one seed.
  The confidence head scores the argmax, and its prediction holds for the
  draws unscaled (0.70 predicted and 0.68 accepted at the first position),
  so the template sets `engine.mtp_schedule_sampled_scale` to 1. Served,
  sixteen 500-token answers on two boots a rule decode at 35.0 tokens/s
  against 34.6 one at a time and at 62.2 against 60.1 summed four at a
  time. The schedule mostly verifies positions the head is sure of, where
  a draw is the argmax, so the gain shows where passes run deep. Greedy
  requests are untouched.
* The draft reads the last 32,768 positions. Where an answer repeats text
  from further back, a file an agent read long ago, the draft cannot see
  what it has to propose. On a file repeated from 39,000 tokens back the
  target accepts 4.8 of the draft's 7 proposals a pass, against 7.0 of 7
  with the file inside the window. The 3.08 bpw template sets
  `engine.lookup_draft` for that case. A request decoding alone whose last
  eight tokens or more repeat earlier text takes the continuation of that
  text as its proposals when all of it lies beyond the window, and
  verifies the whole block. The target accepts 99 % of those proposals on
  the repeated file. In `ergo_forward_check` a greedy request that
  rewrites the file decodes at 62.5 tokens/s against 50.7. Served with
  reasoning on, where the rewrite is 1,400 of the reply's 3,600 tokens, it
  decodes at 47.3 against 44.4, and a sampled one at 49.6 against 41.5 on
  its own text. Inside the window the draft is the better proposer: in a
  replay of full-depth traces a lookup there commits 4 to 8 % fewer tokens
  a pass on diffs, tool calls and quotes, so the lookup stays out. A rewrite of a file inside the window, a 46,000-token prompt
  that asks for a summary and a short question decode as they do without
  the key, and the lookup feeds none of their passes. A draft with its
  window widened to the whole context recovers half of the loss (5.6 of
  7).
* A pass pays for the draft block and the tap sums whatever it verifies.
  The schedule values time at its own modeled rate from the two
  one-request constants, so at four requests its threshold sits above the
  break-even of a row.
* The engine records four verify depths (0, 2, 5 and 7 drafts) and the
  depth the schedule wants often lies between two of them. The templates
  take the one of the larger expected gain
  (`engine.mtp_schedule_best_option`) where the engine otherwise takes the
  next deeper one. On the 3.08 bpw pack at one request that gives 53.6
  against 53.2 tokens/s on the code prompt and 34.7 against 33.4 on the
  chat answer.
* The schedule takes the confidence head's word and has no feedback from
  what was accepted.
* With two or four live requests a step's time follows the text: rows that
  share experts stream them once. Over three prompts a plain step takes
  53.7 to 56.7 ms at two requests and 73.4 to 78.8 ms at four. A
  comparison of two settings at those counts needs the same tokens on both
  sides.
* The draft's planes are bf16 and are 5.0 KiB of a token's 13.3 KiB.
* Attention over a long context. A pass carries several rows of a
  request, the one it emits and the drafts it verifies, and they read the
  same keys. A full layer takes a request's rows through the keys together
  on the tensor cores (`engine.decode_attention_runs`,
  `kernels/sink_attn_rows.cu`): half a block's warps stage the next 32-token
  tile while the other half score the current one, so the keys cross the
  memory bus once a pass. A full layer's launch takes 0.10 ms at 32,768
  tokens and 0.69 ms at 262,144 for three rows, and 0.13 and 0.71 ms for
  eight. The bytes alone take 0.07 and 0.58 ms. A row that walks alone with
  scalar products takes 0.24 and 1.88 ms for three rows and 0.62 and
  4.85 ms for eight. Below about 2,000 tokens the shared walk costs 2 us a
  launch more.
* The shared walk's products are the ones a row computes alone. An FP8
  key's scale multiplies its score, and its value's scale multiplies the
  bf16-rounded probability: that product has 24 significant bits and enters
  the tensor core as three bf16 pieces that sum to it. The tensor core adds
  the products in its own order, so 0.12 % of a layer's outputs land one
  bf16 step away and a reply can differ where two tokens are nearly tied.
  A row's tiles sit in the splits it would have alone, so its result does
  not depend on the rows beside it, and draft and plain decoding give the
  same replies.
* The draft's attention reads up to its 32,768-token window in each of its
  five layers. Its block's rows take the same shared walk, with the splits
  cut over the rows' union since each row's window slides with it. At a
  full window that takes 5.9 ms off a pass.
* Prefill attention at a long context. A block takes 128 query vectors
  through each tile of keys, and four more warps stage the tiles a tile
  ahead. A launch of 1,024 rows at 65,536 tokens takes 12.6 ms a full layer,
  and the bytes alone take 9.2 ms.

Open levers, largest first:

* The exchange's collectives at a few rows (section 7.3). Three gathers a
  layer cost a one-row pass 21 us a layer more than the fold. A collective
  with a smaller fixed cost would help every family's decode step.
* The exchange's small kernels on other layouts. The four equal 2,048-column
  output shards now feed the branch merge directly. The up projection
  writes contiguous four-rank units directly. Mapped layouts still need
  a separate activation pack.
* A pass that skips the draft block when no row of the batch is worth
  verifying, a value of time floored at the plain rate for the live count,
  and acceptance feedback for text the confidence head misjudges. The tap
  sums and the draft's feature rows must still be stored on such a pass,
  since the draft attends over every position.
* The prefill folds' fixed parts. A segment spends 35 us before its first
  stripe leaves and about 60 us on its last stripe's flight, its proof and
  the next launch. A kernel that carried two segments would hide both.
* About one segment in eight runs 100 to 300 us long. The nodes' memory
  system slows GPU copies in bursts of about 3.5 ms on a 20 ms grid. A
  standalone copy kernel on an idle node shows the bursts and an arithmetic
  kernel does not. A rank whose staging lands in one posts late, and its
  three peers wait for it.
* The fabric drops and resends packets during a bulk fold: 27 to 40
  sequence errors across the four nodes in a 1,024-token prefill, one
  packet in 32,000. The switch has no flow control, and three nodes that
  fill a fourth's port with `ib_write_bw` lose one packet in 34,000
  ([measurements.md](measurements.md)), so this is the fabric's own rate.
  With the 2.1 ms acknowledgement timeout the losses cost a few
  milliseconds. Decode folds and short prefills lose none. A pace of
  31 Gb/s a queue pair is 1 % faster and loses up to twice as many. At
  33 Gb/s six queue pairs fill the port and the losses cost more than the
  pace gains. Stripes of four tokens lose seven to ten times as many, so
  the stripe stays at one token. With flow control on the switch the pace
  could rise to the port's rate, about 15 % less wire time a fold.
* A prefill chunk of 4,096 tokens (`engine.prefill_chunk_tokens`). The
  tool prefills 8,192 tokens at 665, 761 and 825 tokens/s with chunks of
  1,024, 2,048 and 4,096. Served with the idle floor at the chunk, prompts
  of 6,000 to 24,000 tokens read at 781 tokens/s with 2,048 and at 816 with
  4,096. The 3.08 bpw template takes 2,048, which costs 0.13 GiB a rank,
  10,240 tokens of pool. 4,096 costs 0.70 GiB a rank, 53,248 tokens of
  pool, and holds an arrival behind a chunk of about 5 s. Of that memory
  0.20 GiB per 1,024 rows is the walk's activations, 0.06 the draft's
  feature rows and 0.03 the dense layer's scratch.
* Where a 4,096-token chunk's 4.9 s go: the bulk exchange 28 %, the expert
  products 32 %, the dense products 11 %, the row rotations 11 %, the
  residual merges and norms 6 %, the router's dots 4.5 %. The exchange runs
  at about 88 % of the paced port. The expert products run at about
  55 TFLOPS where the dense products reach 75. The rotations move 120 GB a
  chunk at the memory system's rate. The router's dots do not use the
  tensor cores: its prefill form is bitwise its decode form, which a
  tensor-core product would end.
* Smaller rotation batches, to keep the rotated rows in the GPU's cache,
  lose: a 4,096-token chunk reads at 828, 816, 786, 755 and 719 tokens/s
  with 1, 4, 16, 32 and 64 batches. The launches cost more than the cache
  gives.
* A layer as two row blocks, one block's fold on the wire while the other
  computes, is 4 % slower than the one-block walk: the fold's copies and
  the experts share the memory system.
* The shared expert's up projection runs as 16 unsplit blocks inside the
  slot launch and sets that launch's length on the 2-bit layers.

### Whole-expert parallelism

Set `engine.expert_parallel` to `true` to distribute whole routed experts
across two, four or five ranks. In `ergo_forward_check` use `--expert-parallel`.
Leave `engine.ergo_activation_gather` off. The two placements require
different down-projection layouts.

At four ranks, each owns 64 contiguous experts with all 4,096 intermediate
values. The attention layers, dense MLP, shared expert, embeddings, output
head and DSpark draft keep their tensor-parallel slices. Each rank
normalizes, scales and combines its local routed results before the fold.
The fold carries two rows per token, the routed sum and the shared
expert's partial result. Ordinary TP carries nine. The embedding fold
sets the latency slot size at three rows per token. Routed work per rank
depends on which experts the router selects.

The grouped prefill kernels use 64- and 128-row tiles. Eight-bit weights
use 64-row tiles to fit the device's shared memory. The loader sets the
kernels' shared-memory attributes before starting the collectives.

The resident layouts use separate format numbers (1 for ordinary TP,
2 for activation exchange and 3 for EP). The automatic persistent NVMe
binding also distinguishes all three because the reductions can round
differently. An existing activation-exchange deployment gets a fresh
automatic binding on the first boot with this change.

### Five ranks with four tensor-parallel shards

With five nodes and `engine.expert_parallel` off, all five ranks take
tensor-parallel slices, including uneven K/V head counts of 2/2/2/1/1.
With it on, four ranks carry attention and all five own routed experts.

| Ranks | Routed experts per rank | Key/value heads per rank | Other state |
|---|---:|---:|---|
| 0–3 | 51 | 2 | Four-way slices of the dense and shared layers, embeddings, output head and DSpark draft |
| 4 | 52 | 0 | Replicated router and scales, block table, and draft vocabulary mapping when needed |

Rank 4 participates in the same collective sequence, contributing zeros
to the attention, shared and vocabulary operations. Rank 0 broadcasts
DSpark confidence scores so every rank picks the same verification depth.
Rank 4 tracks prefix block ownership and persists token IDs and metadata.
Its slab uses the same page numbering as the other ranks while skipping
their K/V payloads. Other models can have no paged K/V planes and still
need to persist their recurrent states.

The [five-node example](../deploy/cluster_ergo_exl3-3.23bpw_w5_ep.example.json)
sets four request slots, 524,288 FP8 K/V tokens and a 0.5 GiB prefix cache.
The NVMe tier is optional. The example uses automatic bus pacing. The
contributor exercised an open chain. Throughput on a closed five-node
ring remains unmeasured.
