# Tuning DGPP

Start with the [deployment template](../deploy/README.md) for your model,
weight format and node count. Use it as a baseline when comparing changes
on your own prompts.

| Controls | What you decide |
|---|---|
| [Output and reasoning](#output-and-reasoning) | How much room to give each answer and how the model uses it |
| [Sampling](#sampling) | How much variation to allow in the answers |
| [Context and admission](#context-and-admission) | How much conversation history fits and when to reserve space for answers |
| [Concurrency and queueing](#concurrency-and-queueing) | How many requests can run or wait together |
| [Prefix caching](#prefix-caching) | Which conversations can resume without rereading their history |
| [Prefill and streaming](#prefill-and-streaming) | How to share time between reading new prompts and generating answers |
| [Speculative decoding](#speculative-decoding) | How much work to spend proposing and checking several tokens at once |
| [Memory and precision](#memory-and-precision) | How much memory to leave for context and which changes can affect answers |
| [Applying and comparing changes](#applying-and-comparing-changes) | Which changes to keep for your workload |

**Request options** can change with each call. **Deployment settings**
apply to everyone using the server and take effect on restart. In this
guide, `engine.kv_capacity` means the `kv_capacity` field inside `engine`
in your local deployment JSON. Check the [configuration reference](configuration.md)
for accepted values, defaults and model restrictions. Templates can override
the defaults.

## Output and reasoning

In [Chat Completions](openai-compatibility.md#chat-completions), the client
can give a short tool call and a final report different output budgets
on the same server.

- **`max_completion_tokens`** (also accepted as `max_tokens`) sets an upper
  bound. A larger budget leaves room for more reasoning and a longer answer.
  The model can finish early. A smaller budget can cut off the answer or a
  tool call, even before the user sees any text.
- **`engine.default_max_tokens`** supplies the budget when the client omits
  the limit. DGPP caps that default at the space remaining after the prompt.
  An explicit chat limit takes precedence and must fit in full. Changing
  this default leaves calls that already send a limit unchanged.
- **`reasoning_effort`** asks the model to change how much reasoning it does.
  More effort can help with difficult tasks and take longer. Reasoning and
  the visible answer share the output budget. Effort and the requested token
  limit are separate choices. The [available levels](openai-compatibility.md#reasoning-settings)
  vary by model.

Compare answer quality, completion length and
`usage.completion_tokens_details.reasoning_tokens` on the same tasks.
Reasoning tokens count even when the client hides them.

For clients using [Responses](openai-compatibility.md#streamed-responses),
DGPP can fit an explicit `max_output_tokens` to the space left after
the input.

## Sampling

**`temperature`** and **`top_p`** are request options. A temperature of zero
picks the most likely next token. Higher temperatures give less likely
choices more weight. Lowering `top_p` limits sampling to a smaller set of
likely choices. The model's sampling defaults are available in
`/v1/models` under `sampling.defaults`.

The [penalty settings](configuration.md#sampling-penalties) change how
readily the model reuses tokens from the prompt and answer. Discouraging
repetition can add variety to prose, but it can also discourage necessary
repetition of names in code or fields in a tool call. A client can override
the deployment's penalties for individual tasks.

## Context and admission

**`engine.kv_capacity`** sets the size of the shared key/value (KV) cache
in tokens. DGPP uses this pool for active prompts, output reservations
and retained conversation history. A larger pool costs memory on every node.
It can hold a longer request up to the model's positional limit. Beyond
that point, extra capacity still lets more requests and histories coexist.
Some models support a separate [context extension](configuration.md#extended-context).

For large documents or tool histories, [`http.max_body_bytes`](operations.md#large-document-and-agent-requests)
limits the size of the upload before tokenization. A higher limit allows
larger messages and can increase host memory use during simultaneous
uploads. The model's token limit stays the same.

**`engine.admission`** determines when a request claims its share of the pool.

| Policy | What it reserves | Effect on requests |
|---|---|---|
| `full` | Prompt and full output budget up front | A request can wait longer to start or displace idle cached history. Once admitted it has space to finish within its budget. |
| `grow` | Prompt and an initial allowance, then more space as generation proceeds | More calls may start together. If growth exhausts the pool after reclaiming idle entries, DGPP can end the youngest request early. |

With `grow`, a larger **`engine.admission_window`** reduces how often DGPP
extends reservations and can leave more space tied up in unfinished calls.
Both policies enforce the individual request limit.

For parallel agents, count model calls that overlap. A coordinator waiting
for four specialists may have no active request, yet its history can still
occupy the pool. The [NemoChonk Nano example](model_cards/NemoChonk-Nano-95B-A7B-Preview.md#parallel-agent-capacity)
shows the effect of changing only the output budget.

## Concurrency and queueing

Each [capacity setting](configuration.md#request-capacity-and-memory)
applies at a different stage of a request.

| Setting | Effect of increasing it |
|---|---|
| `engine.max_connections` | More clients can keep HTTP connections open, including idle connections. The limit on active model requests stays the same. |
| `engine.queue_limit` | More requests can wait through a burst before DGPP refuses new work. Those clients may wait longer for an answer. |
| `engine.max_concurrency` | More requests can read prompts or generate together, provided their reservations fit. Sharing work can raise total throughput while slowing individual streams. More slots can also cost memory. |
| [`engine.admission_gather_ms`](configuration.md#prefill-scheduling) | An idle server waits longer to collect a batch. Requests arriving together can share more work, at the cost of an initial delay for a lone user. |

**`engine.decode_graph`** lets DGPP reuse a recorded sequence of GPU work.
On this path, **`engine.graph_batch_min_live`** sets the number of active
requests at which DGPP starts generating in batches. An earlier switch
can share more work across users, but a partly filled batch can waste
computation. See [graph execution and batching](configuration.md#graph-execution-and-batching).

For an interactive service, compare individual waits and the pace of each
stream. For a batch job, compare the time to finish the same set of requests.
The concurrency that gives the fastest batch can differ from the one users
prefer for chat.

## Prefix caching

A reusable prefix has two costs. A **snapshot** saves the model state
needed to resume at a point in the conversation. Its **KV blocks** hold
the history up to that point. Several snapshots can share the same blocks.

- **`engine.prefix_cache_gib`** budgets memory per node for snapshots. More
  slots let DGPP save more points where conversations can resume.
  The token pool still limits how much distinct history fits.
- **`engine.prefix_min_tokens`** sets the earliest point worth saving.
  Raising it can leave more slots for long histories. Short prompts can still
  reuse existing entries but have fewer opportunities to save their own.
- **`engine.prefix_head_snapshots`** spends an extra slot where supported
  to save the tools and system prompt that open a conversation, and a second
  one when the tools end past `prefix_min_tokens`. New conversations and
  rewritten ones resume there.
- **[`engine.prefix_shared_read`](prefix-cache.md#openings-read-once)** is
  off by default. Try it for bursts of text chats with the same long tools
  and system prompt. One reader can save the opening for the others during
  prefill. Compare the total prompt tokens computed and the first-token
  latency of the waiting requests to judge the trade-off for your workload.
- **`prompt_cache_key`** gives a request's entries priority during eviction
  within the [pinning budget](configuration.md#prefix-caching). A tool
  client can give priority to a long-lived conversation. Reuse still
  requires matching tokens. A request with **`prefix_cache: false`** skips
  both reading and saving entries.
- **`nvme_cache.enabled`** adds a [disk tier](nvme-cache.md) for evicted
  entries. Restoring history takes disk space and I/O on each node and
  needs free KV blocks. Compare restore time with the cost of reading the
  same prompt again.

For a document shared across many questions, keep the common text first
where the chat format allows. Different tokens near the beginning limit
how much later text can be reused. For agents, include the calls other
agents make while one is running tools. The [cache sizing guide](prefix-cache.md#size-for-the-working-set)
shows how to budget for both patterns. A useful measure is the fraction of
all input tokens reused across the job. Even a hit on every call can save
little work if only a short opening matches.

## Prefill and streaming

**Prefill** reads a prompt. **Decode** generates tokens after the first one.
DGPP can read prompts in chunks while other answers stream. Larger chunks
can finish a long prompt sooner. Smaller chunks give other requests more
frequent chances to make progress. Where supported, **`engine.prefill_chunk_tokens`**
sets the largest chunk the model can process in one pass. Increasing that
limit can require more memory. The scheduler may still choose smaller chunks.

### Tuning automatic prefill

DGPP measures how long chunks take and adjusts their size as the load
changes. The two latency targets influence how much time to spend
reading prompts before giving other requests a turn.

- **`engine.first_token_target_ms`** sets a target for the wait from arrival
  to first token, including queueing. A tighter target can shorten chunks
  to make room for arrivals. A long prompt may need more chunks to finish.
- **`engine.decode_gap_target_ms`** sets a target for the gap between
  generation steps that produce tokens. A tighter target favors smoother
  streams while a larger value gives competing prefill work more time.
- **`engine.prefill_budget_tokens`** and **`engine.prefill_idle_budget_tokens`**
  cap prompt work during generation and while idle. The budget is shared
  across prompts. With automatic sizing enabled, DGPP can use less than a
  positive cap. A higher **`engine.prefill_idle_floor_tokens`** lets a lone
  prompt keep larger chunks, which can increase the wait for a new arrival.

Both targets are soft. A running chunk finishes before the next scheduling
decision, and a request still needs a slot and KV space. See the
[prefill settings](configuration.md#prefill-scheduling) for fixed budgets
and the [scheduling metrics](operations.md#prefill-and-admission-metrics)
for actual waits and gaps.

### Sharing prompt work

**`engine.prefill_early_admission`** lets new text requests join work in
progress. A short prompt can start sooner while a long one gives up part of
its turn. **`engine.prefill_group`** lets compatible uncached prompts run
together. Grouping can speed up a burst of requests and can change the
answers to very short prompts through differences in rounding.

### Stream delivery

**`http.stream_flush`** controls how promptly the server sends tokens
already generated. `wake` can reduce delivery delay at the cost of more
CPU work and socket writes. [Streaming keep-alives](operations.md#streaming-keep-alives)
help keep a connection open during a wait. They leave generation speed
unchanged.

## Speculative decoding

**`engine.mtp`** enables multi-token prediction using the model's draft
layers. **`engine.dflash_model`** selects a separate drafter on supported
deployments. The main model checks the proposals. Successful drafts can
produce several tokens per step, while rejected proposals still cost time.
A separate drafter also needs memory.

A larger **`engine.mtp_depth`** proposes more tokens on models with variable
depth. **`engine.mtp_schedule`** lets supported deployments vary the number
checked per step. **`engine.lookup_draft`** can reuse text from earlier in
the same request, which can help when copying code. See the
[drafting options](configuration.md#speculative-decoding) for compatible
combinations.

Compare generation speed on your own mix of chat, code and tool calls,
both alone and at your usual concurrency. A higher acceptance rate can
come with longer steps. Draft settings change the proposals. The main
model still verifies them using the request's sampling settings.

## Memory and precision

The [startup memory plan](operations.md#memory-on-a-serving-node) shows what
fits on each node. The node with the least spare memory limits the deployment.
Increasing **`engine.memory_headroom_gib`** reserves more of that margin for
other uses and reduces what DGPP will accept at startup.

| Choice | Effect on memory and output |
|---|---|
| [Weight storage](configuration.md#weight-storage-and-placement) | On supported models, `engine.bf16_weights` can store eligible weights losslessly in `bf12`. Expanding them for prefill can cost time. Keeping both forms with `bf12+bf16` uses more memory and avoids that expansion. |
| [Weight precision](configuration.md#weight-storage-and-placement) | On supported Qwen models, `engine.dense_weights` can convert weights to FP8 at startup. This can save memory and speed up generation, but rounding can change the answer. |
| [Table placement](configuration.md#local-n-gram-tables) | On supported Qwen models, `engine.ngram_table` can read rows from disk with `mmap`. This frees memory for the model, but prompt processing can slow down when little memory remains for the OS page cache. |
| [KV storage](configuration.md#kv-formats) | A lower-precision `engine.kv_dtype` can reduce memory per token and change answers. The token count still comes from `engine.kv_capacity`. Some models require a specific format. |
| [Prompt processing](configuration.md#prefill-computation-and-precision) | `engine.prefill_activations` changes the precision of intermediate values on supported models. Faster prompt processing can come with changes to the answer, even when generation uses the same precision as before. |
| [Attention precision](configuration.md#attention-precision) | `engine.prefill_attention` and `engine.decode_attention` control computation on supported models. Changing how the cache is read can affect speed and accuracy independently of the memory used to store it. |

For precision changes, include long-context retrieval and correct tool
arguments in the comparison. The [model cards](model_cards/) describe
the choices tested for each checkpoint.

## Applying and comparing changes

Edit a [local copy of the template](getting-started.md#2-copy-a-deployment-template)
and [restart with the same config path](configuration.md#applying-a-changed-configuration).
For example, to try a half-second gap target, merge this fragment into
the deployment JSON, keeping the other fields in `engine`.

```json
{
  "engine": {
    "decode_gap_target_ms": 500
  }
}
```

For a single launch, passing `--knobs="--decode-gap-target-ms 500"` to
`scripts/dgpp-cluster up` overrides the file. Omit the override at the
next launch to restore the file setting. Check the active model, context
limits, reasoning options and scheduling policy at the server's API address.

```bash
base=http://127.0.0.1:18080
curl -fsS "$base/v1/models" | jq '.data[0] | {id, context, reasoning, sampling}'
curl -fsS "$base/v1/metrics" | jq '.service.admission'
```

Change one setting at a time and replay comparable requests. Keep the same
model, build, arrival pattern and client options except for the change under
test. Compare a fresh prompt with zero cached tokens separately from a
follow-up that reuses history. For a multi-turn task, include time spent
waiting for other calls and check that the task still completes correctly.

The [response timings](openai-compatibility.md#completion-timings-dgpp-extension)
separate prompt work from generation. For repeatable tests on an isolated
deployment, use [agent conversations](../scripts/serve_agentic_streams.py)
for multi-turn reuse or [mixed arrivals](../scripts/serve_admission_bench.py)
for scheduling with caching disabled. The [benchmark procedure](benchmarks.md#workload-and-timing)
reports engine decode tokens/s by concurrency and cold prefill seconds
separately. The service-level wall rate includes prefill and queueing.
