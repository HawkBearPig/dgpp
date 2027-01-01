# Prefix reuse and memory sizing

The [tuning guide](optimizing_performance.md#prefix-caching) explains
how the prefix cache and KV pool share memory on a node. Use this page
to [read a deployment's capacity](#current-recipe-capacities),
[estimate the space for conversations and documents](#size-for-the-working-set)
or [measure reuse](#measuring-prefix-reuse). See the [configuration reference](configuration.md#prefix-caching)
for the settings and defaults that determine which snapshots DGPP keeps.

## Current recipe capacities

Each deployment's [memory plan](operations.md#memory-on-a-serving-node)
reports its snapshot size, slot count and actual allocation on each rank.
The model, number of nodes and draft settings affect the size of a slot.
For a running deployment, query rank 0 at the API address printed at startup.

```bash
curl -fsS http://127.0.0.1:18080/v1/metrics | jq '{
  snapshots: (.prefix_cache | {snapshot_bytes, slots, entries}),
  kv: (.scheduler | {pool_blocks_in_use, pool_blocks_total})
}'
```

For a fixed snapshot size, the arena can hold
`min(4096, floor(prefix_cache_gib * 2^30 / snapshot_bytes))` slots.
Once it reaches the slot limit, a larger budget buys no more entries.
[Inkling 2 with windowed storage](model_cards/Inkling-2-Mini.md#serving)
can split its budget between state slots and sliding histories. Use the
reported capacity for that configuration.

For scale, the following snapshot sizes come from the September 28, 2026
memory plans. They illustrate why a budget in GiB buys different amounts
of history on different deployments.

| Model | MiB per snapshot on one node | Two nodes, MiB per rank | Four nodes, MiB per rank |
|---|---:|---:|---:|
| Qwen3.8-Flash-Next | 110.317 | 55.263 | 27.735 |
| GLM-5.3-Flash | | 70.422 | 35.227 |
| GLM-4.7 | | | 0.010 |
| Full GLM-5.3 | | | 0.012 |
| DeepSeek-V4.1-Flash | | | 3.476 |

## Size for the working set

Estimate how many different points in the conversations you want to
resume. Multiply that slot count by the deployment's
[bytes per snapshot](#current-recipe-capacities) for the state budget
per rank. Check the KV pool separately. It must cover distinct cached
prefixes, private suffixes, new prompts and output reservations at the
same time. Complete blocks can be shared. Partial blocks may need copies.

### Agent conversations

A single agent turn can involve many model calls. Count how many calls
other agents make during a typical pause. In one five-agent workload,
each call left about three entries, including a final prompt snapshot,
an earlier snapshot and the end of the answer. For a similar pattern,
40 intervening calls would use about 120 slots plus room for active
requests. The number varies with the prompt structure and entry policy.
[Eviction priority](configuration.md#prefix-caching) also affects which
entries survive.

On October 21, 2026, an operator running Qwen3.8-Flash-Next NVFP4 on one
Spark reported the following results. Eviction followed use, so elapsed
time depended on how busy the other agents were.

| Snapshot budget | Slots | Observed retention of an idle session |
|---|---:|---|
| 6 GiB | 55 | Survived a five-minute pause but lost its prefix by ten minutes |
| 12 GiB | 111 | Survived ten minutes (34–39 other calls) but lost its prefix by twenty (72 calls) |

The larger arena left less memory for the mapped n-gram table. The OS
page cache fell from 16.4–16.9 to 10.5–11.0 GiB. Idle prefill slowed by
4–7% in that comparison, while loaded prefill and decode were unchanged.

### Shared documents

Allow one shared-document snapshot and up to two entries per question
(final prompt and completed answer), plus temporary slots for active
requests. For `D` documents with `V` retained questions each and `C` active
requests, a starting estimate is `D * (1 + 2 * V) + 2 * C` slots.

One document, five questions and two active requests give 15 slots.
Four documents, one question each and four active requests give 20.
The two cases need similar numbers of slots, but four unrelated
261,000-token documents cannot all remain in a 532,480-token pool.
Five questions over a single document can share most of its blocks.

### Measuring prefix reuse

In [response timings](openai-compatibility.md#completion-timings-dgpp-extension),
`cache_n` counts reused tokens and `prompt_n` counts newly computed
tokens. In `/v1/metrics`, `prefix_cache.hits` counts requests that attached
to an entry, even when the entry covered only a short opening.

- `prefix_cache.entries` counts saved states and `slots` gives the capacity.
  `evictions` counts evicted entries. `skipped_no_slot` and `skipped_no_block`
  count snapshots skipped for lack of a slot or KV blocks, respectively.
- `scheduler.pool_blocks_in_use` and `pool_blocks_total` measure physical
  occupancy. `prefix_cache.blocks_pinned` counts references across entries
  and can count a shared block more than once.
- The [cache miss log](operations.md#checking-that-the-world-is-healthy)
  identifies changes to tokens or the draft's lookahead token. Matching
  still depends on the request content at any cache size.

## Interrupted answers

Cancellation keeps an existing rolling snapshot only through the committed
token prefix. It takes no fresh snapshot, and keeps the retained entry in
memory without starting an NVMe spill, so live requests can reclaim its
blocks immediately. Earlier prompt snapshots keep their ordinary disk policy.

Keep the delivered content and reasoning in the history. Changed templates,
trimmed whitespace, retokenization or undelivered tokens can shorten the
match. With [`engine.prefix_partial_hits`](#hits-inside-an-entry) enabled,
the follow-up can reuse an entry between cuts if it matches the saved state.
With the setting off, the follow-up needs a matching cut. A position just
before the last delivered token may fall between cuts, so the follow-up may
have to use an earlier entry.

## Changed questions after a long document

For prompts at least four prefill chunks long, the cache keeps one earlier
regular chunk snapshot as well as the final reusable cut. With 2048-token
chunks, the earlier cut leaves 2048–4095 tokens to prefill (4096–8191 on
Qwen, whose chunks are 4096 tokens). A new question
after an unchanged document can attach there; an identical repeat can still
use the deeper cut. This requires an exact token-prefix match, a valid cut
in the new prompt, and, with MTP, the same token immediately after the cut.
Changes earlier in the document can still miss unless the family supports
[hits inside an entry](#hits-inside-an-entry). The policy does not discover
semantic document boundaries or cache every chunk.

The extra snapshot pins existing complete KV blocks by reference. Later
questions share those blocks and allocate their own suffix/answer blocks.
Short prompts keep the original policy; when slots are scarce the final
snapshot has priority. DeepSeek's bounded prefill keeps its original policy
because an additional snapshot would execute another decoder span. Exact
DeepSeek prefill supports the additional cut.

## The entry floor and the head cut

`engine.prefix_min_tokens` (`--prefix-min-tokens`) applies to every
snapshot, including those taken during generation and at the end of an
answer. Shorter prompts can reuse a matching entry without taking a slot.
Each saved state costs one slot regardless of its position. Under ordinary
least-recently-used eviction, a new probe can therefore displace a long
conversation.

In a replay of a single-Spark field log with 13 slots and no floor,
three 45-token requests after each turn displaced a 66K-token conversation
every time. With the floor enabled, the same 13 slots served the whole log
with two misses.

`engine.prefix_head_snapshots` (`--prefix-head-snapshots`)
adds an entry to a cold prefill where the conversation's opening ends: the
last role marker before the first user message, behind the tools and the
leading system messages in whichever order the template writes them. The
service finds it by rendering the same opening with another user message and
comparing the two prompts. A prompt without tools or a system prompt, or
one given as raw text, is cut at its first role marker past the start. When
the opening holds an earlier marker past the entry floor, such as the end of
the tools, that one gets an entry too, so a request with the same tools and
another system prompt still reuses the tools. The next conversation
under the same system prompt attaches there, and so does the turn after an
agent client compacted its history, which shares the system prompt and the
tool schemas with the conversation it replaced but nothing after them. In
the same field log those post-compaction turns prefilled 18K shared tokens
cold 24 times in 15 hours. The head cut obeys the floor, takes its slot
after the deepest cut and before the body cut, with the tools' entry last,
and is off on a family
whose prefill cannot take extra cuts (DeepSeek's bounded prefill).
`/v1/metrics` reports `min_tokens`, `head_cuts` and the `head_snapshots`
taken under `prefix_cache`.

## Fewer stops in long conversations

With prefix caching enabled, prefill normally stops at every eligible message
boundary. Each stop can require a separate forward pass. For conversations
with many short turns, set `engine.prefill_sparse_cuts` to `true` or use
`--prefill-sparse-cuts`. The default is `false`.

Sparse prefill keeps the last eligible message boundary and the stops for
tools, opening and document snapshots. It chooses those positions even if
the arena lacks a free slot. With a positive prefill budget, a request with
`prefix_cache: false` uses the same stops as a cold cached request, including
when the whole prompt fits in one tick. With a zero budget, an opt-out can
use plain prefill and skip these stops.

Lookup still checks all eligible cuts. A hit at a boundary that cold prefill
skips can change the suffix chunks and the greedy answer at a near tie.
Larger chunks can also increase the time between decode steps for other
chats. See [prefill scheduling](configuration.md#prefill-scheduling) for
latency controls. Check `prefix_cache.sparse_cuts_on` in `/v1/metrics` to
confirm the setting.

## Openings read once

When several text chats start with the same tools and system messages,
they can all miss the cache before the first prompt finishes. Set
`"prefix_shared_read": true` in the deployment's `engine` object to let one
request read a new opening while the others wait. They can reuse the
snapshot as soon as the reader reaches the end of the opening, even while
it is still processing the user's message. This saves work on bursts of
similar requests but can delay the first token of an individual request.

The default is off. The CLI switches are `--prefix-shared-read` and
`--no-prefix-shared-read`. The server requires `prefix_head_snapshots` and
a [prefill budget](configuration.md#prefill-scheduling) that resolves to a
positive value. The automatic default works on engines with chunked prefill.

The scheduler checks the following before asking a request to wait.

- The request uses the prefix cache, has a known opening and contains no
  images or video. Requests with `"prefix_cache": false` bypass sharing.
- The token IDs match through the aligned opening cut. When draft prefill
  consumes a lookahead token, the token immediately after the cut must also
  match. A request that can already attach at or beyond the cut starts
  under the usual admission rules.
- The reader can save a head snapshot at or above `prefix_min_tokens`.
  The deepest cut takes the first cache slot. If it is the opening or
  leaves no slot for the head, peers need not wait. When the opening
  coincides with the earlier [document cut](#changed-questions-after-a-long-document),
  one snapshot serves both purposes. DeepSeek's bounded prefill cannot
  save a head snapshot.

Each waiter keeps its place for an available request slot in arrival order.
KV blocks remain available to other requests, so a smaller request can
still start first under KV pressure. Cancellation of the reader or a missed
snapshot releases the wait. At each admission decision, the scheduler also
ends the wait if the server has computed at least the aligned opening length
times the number of request slots in prompt tokens since the wait began.
This includes the first shared prefill pass. All ranks use the same count.

Check `prefix_cache.shared_read_on` in `/v1/metrics` for the configured
setting. To confirm reuse, compare `usage.prompt_tokens_details.cached_tokens`
in the chat responses and the change in `scheduler.prompt_tokens_computed`
across the burst. See [Measuring prefix reuse](#measuring-prefix-reuse).

## Templates without a generation prompt

Most templates end a prompt with the assistant's role marker, and that
marker is where the prompt's deepest cut stands. Inkling 2's template ends
a prompt with its last message, and the model opens its turn with its own
marker. For such a family the service cuts one token before every change
of speaker, and at the last token of a prompt the model answers.

Those are the positions the cached state already stands at. A prompt's
prefill stores its state at the prompt's end. A finished answer's snapshot
stands one token before the next speaker's marker, because the token that
ends sampling is never fed. A repeated prompt therefore attaches at its
last token. The next turn attaches at the end of the previous prompt when
the client drops the reasoning from its history, and at the end of the
previous answer when the history returns the answer token for token.

A marker that continues the same speaker cuts at itself: the parts of a
system prompt, or the blocks of one answer. The head cut is therefore
where it is for every other template. A prompt that ends inside the
model's own block is continued, not answered, and takes no cut at its end.

## Answers that end inside a step

A decode step with a draft can commit several tokens at once. When the
draft also predicts the end of the turn and the tokens after it, the answer
ends on an earlier token of its last step, and the model's state has run a
few rows past the answer's end.

`engine.prefix_tail_snapshots` (`--prefix-tail-snapshots`) saves
the answer's entry at its last token all the same. The rows before that
position do not depend on the rows written after it, so the saved state is
the state a step that stopped there would have left. The next turn cuts at
the token that closed the answer and opens on the whole conversation so far.

On Amazon Ergo, without this snapshot the entry can end several tokens
before the next turn's cut. With `engine.prefix_partial_hits` enabled,
the next turn can still reuse that earlier entry in memory and read the
remaining tokens. With the setting off it may have to read the whole
answer again. `/v1/metrics` counts these snapshots as `tail_snapshots`
and reports the key as `tail_snapshots_on`. The op stream records each one
as `tail`.

An answer cut by its token limit can also leave a snapshot before the
next turn's cut because its last token is never fed to the target. The
same rules for reuse between cuts apply.

A turn that opens on a cached answer keeps the answer's rows as decoding
wrote them. A turn that reads the answer again computes them as prefill
rows. Decoding and prefill run different attention kernels, which add the
same terms in a different order, so the two sets of rows are close and not
equal. On Amazon Ergo the first token's top logprob moves by about 0.1, and
a greedy reply can take another branch at a near tie. A request that must
equal the same prompt computed cold sends `"prefix_cache": false`.

## Tool calls in the history

A reply's tool call returns to the server in the history of the next
request, as a name and an arguments object. Clients return the arguments in
their own spelling. Hermes Agent sorts the keys of every call. Other clients
keep the order and change the spacing or the escapes.

The prompt has to repeat the reply token for token for the next turn to
reuse it. With `engine.model_call_text` (`--model-call-text`) the
server remembers each call the model writes, keyed by the tool's name and
the value of its arguments. When a call in the history has the same name and
an equal value, the template receives the model's own text for it. Key order,
spacing and escapes do not matter. If the client changes a value, the
template formats the client's arguments. The server skips both storage
and lookup when a number would round to a different value in the key.
In that case the prompt keeps the client's original digits for that number.

The memory lives on rank 0, holds up to 8 MiB of calls and forgets the least
recently used first. A restart empties it. Amazon Ergo and NemoChonk
use this memory because their templates can write argument text verbatim.

## Hits inside an entry

`engine.prefix_partial_hits` (`--prefix-partial-hits`) lets a
prompt reuse the leading part of a longer cached entry. A prompt that shares
its first tokens with an entry and differs from it before any stored
position opens on the shared tokens and prefills only the rest. Clients that
change text in the middle of a long prompt send such prompts: a clock or a
session line inside the system prompt, retrieved notes placed ahead of the
history, an edited earlier message.

The request opens one token short of the point where the two prompts part.
With MTP the draft block's row before a position reads the token at that
position, so that token has to be shared as well. The request takes the
entry's complete KV blocks below the attach position by reference and its
own copy of the block the position falls in. At least one whole block must
be shared. When several entries offer the same position the shallowest one
is used, because an attached entry cannot be evicted while its request runs.
An entry that stands at one of the prompt's cuts is preferred when it is
just as deep.

A family can open inside an entry when the saved state consists of KV
rows alone. Other families, including those with recurrent or pooled
state, can use the same setting to open a whole entry between cuts.
For example, NemoChonk can reuse an answer when the template places a
tool result directly after it. The client must return the saved prefix
token for token, including reasoning, and the prompt must extend it.
An exact-repeat prompt endpoint is reserved for repeating that prompt.

If the MTP draft already consumed the next token, it must match too.
If the draft is one row behind, the new suffix provides that token. Each
reader copies the block containing the last draft row it needs to fill,
even if the target filled the block. An entry stored only on NVMe still
requires a matching cut.

A hit past the prompt's cuts prefills its suffix from the attach position, so the
suffix walks chunks the cold prefill would not have walked. A greedy answer
can then be worded differently from an earlier answer to the same prompt
where the generation passes a near tie. See
[Greedy transcripts and chunk shape](numerics.md#greedy-transcripts-and-chunk-shape).
Set the key to false to start suffix prefill only at the cold walk's cuts.
Under `prefix_cache`, `/v1/metrics` reports the setting as `partial_hits_on`.
Only hits inside longer entries increment `partial_hits`. Whole
entries reused between cuts count toward `hits` and appear as `off-cut`
in the server log.

## Speculative snapshot counters

MTP hop snapshots are captured before the exact sampled fallback runs. When
that fallback accepts additional tokens, it can pass an aligned position
whose snapshot was never taken. The engine reports the capture outcome
explicitly: the scheduler retains an unchanged older snapshot at its original
position, or keeps the slot empty if there was no previous snapshot. It does
not count either case as a new hop snapshot.

`prefix_cache.skipped_hop_fallback` counts those skipped captures;
`skipped_hop_mismatch` counts inconsistent outcomes or stored positions that
caused an optional snapshot to be dropped, with a warning. Prometheus exposes
them as `dgpp_prefix_cache_skipped_hop_fallback_total` and
`dgpp_prefix_cache_skipped_hop_mismatch_total`. A fallback skip is distinct
from `skipped_no_block`, which records pool pressure. If a hop replacement
runs out of pool blocks, the previous snapshot has also been released and
cannot become a close entry. Model-position checks and non-pool engine errors
still propagate.

## The NVMe cold tier

With `nvme_cache` enabled, the entries the arena evicts are kept on each
node's local NVMe and restored for a later matching request, so the arena's
slot count bounds what is hot, not what is remembered. A restored prefix
still needs room in the KV pool. [The cold tier](nvme-cache.md) describes
what is kept, how entries move, persistence across restarts, pins and the
bounds, and the [configuration reference](configuration.md#nvme-cache)
lists the keys. Automatic bindings change with the server build and settings.
Use `nvme_cache.reuse_binding` to select an existing compatible cache across
upgrades; [reuse across upgrades](nvme-cache.md#across-restarts) explains how
to find its binding and which checks still apply.
