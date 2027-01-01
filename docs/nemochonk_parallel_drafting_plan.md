# Parallel drafting for NemoChonk Flash 422B

**Deferred on 2026-12-19 at dgpp `69d509d0`.** This is a proposal for a
future project. No NemoChonk DFlash2 checkpoint was trained, and the serving
configuration is unchanged. The only experiments so far were a CPU reference
for page selection and synthetic training workloads on the four GB10 nodes.

**Goal.** Improve sampled decode throughput on code, chat, tool calls and long
agent sessions while preserving the target distribution, native precision and
1,048,576-token context. The [original baseline](https://github.com/HawkBearPig/dgpp/blob/4552114f39c34422e97839e3ed9d42d220efba88/deploy/cluster_nemochonk-flash-422b-a24b-preview_mxfp4-bf16_w4.example.json)
used three sequential MTP proposals. For new comparisons use the
[current standard deployment](../deploy/cluster_nemochonk-flash-422b-a24b-preview_mxfp4-bf16_w4.example.json)
with up to seven sequential proposals for a single request. The main opportunity is to commit more tokens
per expensive target pass by proposing up to seven tokens in parallel.

**Agreed architecture.** Use **eight KV heads** and dynamically selected
distant context. Four KV heads are a comparison point only. Resolve the
eight-head serving memory budget before committing to a training run.

**Resource decision.** Prefer the four local Sparks. Budget about a week of
dedicated cluster time for one 100M-token run once the software works. No
cloud spend is planned. The biggest uncertainty is teacher generation time.

## Where to resume

1. Check for a compatible released drafter and turnkey training or serving
   support. Recheck the exact [Mistral checkpoint](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview/tree/5941d164b2d55751022d52304750b9878eafac29),
   tokenizer and [reference implementation](https://github.com/mistral/Mistral5-NemoChonk-Preview/tree/16916ca8d880553d3fa46e40715654c1b6d2f2c3).
   Evaluate a compatible release first if one exists.
2. Check the eight-head memory plan at full context on all four ranks.
   Measure what replacing MTP releases at peak load, including graphs and
   scratch. Confirm there is a viable deployment before generating the corpus.
3. Define and validate the target features on a small fixed set of prompts.
   Compare capture during speculative generation with a separate replay of
   the same token IDs. Measure overhead and storage throughput before scaling.
4. Verify a saved batch through the trainer, exported checkpoint and inference
   kernels. Check masks, selected pages, logits and selector scores.
5. Generate the corpus, release the teacher, then use all four nodes for
   data-parallel training. Save resumable shards and checkpoints. Evaluate
   at 10M, 25M, 50M and 100M tokens of data and after each pass. Extend the
   run only while held-out acceptance and end-to-end speed improve.
6. Integrate adaptive verification, profile the complete step, then run the
   final campaign once the implementation and deployment choices are settled.

## Proposed model

The [DFlash2 design](https://inco.ai/blog/dflash2/) predicts a block in one
bidirectional forward pass. A small selector conditions each candidate on
the preceding choice. In our review of 29 published configurations, 24 used
five layers and 22 used a 2,048-token sliding window. All 13 configured for
one million positions used windows of at most 4,096. Examples include
[Qwen4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/blob/main/config.json),
[GLM-5.3 Flash](https://huggingface.co/incoai/GLM-5.3-Flash-DFlash2/blob/main/config.json)
and [MiniMax M3.1 Flash](https://huggingface.co/RadixArk/Minimax-M3.1-Flash-Dflash2/blob/main/config.json).

| Component | Starting choice |
|---|---|
| Frozen teacher | Original packed experts, native activations and attention, configured FP8 sparse KV cache |
| Drafter | Five BF16 layers, width 5,632, feed-forward width 12,288 |
| Attention | 32 query heads, eight KV heads, head dimension 128 |
| Features | Five normalized target mixer inputs across early, middle and late layers |
| Block | One known anchor and seven masked positions, bidirectional within the block |
| Local convolutions | Two taps, groups of 16, around attention and MLP |
| Selector | Top 16 candidates per position, rank 256 |
| Vocabulary | All 262,144 tokens, reuse frozen BF16 embedding and independent output head |

### Serving budget for eight KV heads

With four-way tensor parallelism each rank owns eight query heads and two
KV heads. This gives four queries per KV head, matching the 32/8 layout in
the GLM-5.3 Flash and [Qwen3.8-27B](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2/blob/main/config.json)
drafters. The choice allows more KV capacity per query group for a small
increase in training time. Its effect on acceptance still needs measurement.

| KV heads | Trainable parameters | BF16 weights per rank | Draft KV per rank at 1M slots | Combined per rank |
|---|---:|---:|---:|---:|
| 4 (comparison) | 1.671B | 1.30 GiB | 2.50 GiB | 3.80 GiB |
| **8 (planned)** | 1.700B | 1.31 GiB | 5.00 GiB | 6.31 GiB |

These estimates use [dgpp's weight layout](../src/models/dflash2/dflash2.cpp)
and [BF16 draft KV planes](../src/models/dflash2/draft_planes.hpp). Rank zero
previously had about 3.7 GiB of device memory free. Replacing MTP could
recover about 2.3 GiB from its weights, vocabulary screen and cache plane.
That leaves about 6.0 GiB available against 6.31 GiB needed, a shortfall
of roughly **0.3 GiB before incremental graphs and scratch**. Check actual
peak use with the [memory planner](../src/models/nemochonk/forward.cpp).
Look for buffers with non-overlapping lifetimes and measure the effect of
resizing the separate prefix snapshot cache. If needed, evaluate paged
storage for distant draft KV with prefetch during verification. Account for
shared CPU and GPU memory on GB10. Preserve the target's full context,
precision and prefix restore behavior. A shorter attention window alone
does not shrink the allocated KV pool.

### Three ranks with a 262,144-token pool

The three-Spark template uses a 4,096-row prefill workspace and eight
request slots. The proposed 32/8 drafter keeps each group of four queries
with its KV head. The widest draft vocabulary slice holds 87,424 rows.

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

## Dynamic distant context

**Include distant context in the design from the start.** NemoChonk already
selects up to 2,048 causal positions across the full prefix in each sparse
target layer. Reuse those logical indices as a relevance signal. The recent
target features also encode earlier history. [HiDraft](https://arxiv.org/abs/2612.14420)
and [DSparse](https://arxiv.org/abs/2612.19852) motivate testing retrieval
and sharing a selection across the block. The benefit on NemoChonk is unknown.

Use one selection rule for training, capture and inference.

1. Through 4,096 committed positions, expose the entire prefix. Beyond that,
   keep the newest 2,048 positions and select up to 32 older 64-token pages.
2. Take index lists from a middle and a late sparse layer at the last
   committed query. Count each distinct older token once per layer as a vote
   for its logical page. Exclude invalid, future, rejected and recent positions.
3. Rank by votes, breaking ties toward newer pages. Fill unused slots with
   recent unselected older pages. Clip any overlap at the suffix boundary.
4. Share the chosen pages across all seven proposals. Preserve original
   positions and chronological order. Translate logical IDs through each
   request's page table on each rank. Keep the block's own mask separate.

The reference passed checks for duplicates, causal boundaries, ordering and
prefix lengths up to 1M. The device implementation and exact source layers
remain open. At eight KV heads a 4,096-position read set is about 20 MiB per
rank per request across five layers. Historical KV must remain addressable.
Compare against a contiguous 4,096-token control at equal read budget and
test 8K and 16K windows if the extra direct history might pay for itself.

## Capturing training features

Start with the [NemoChonk model notes](nemochonk_plan.md) and
[target forward pass](../src/models/nemochonk/forward.cpp). The 92 positions
are heterogeneous sublayers with three residual streams and learned readers.
Choose exact normalized mixer inputs and record sublayer IDs, branches,
normalization, precision and token offsets. Capture before any fused input
quantization and gather sequence shards in order. Verify the final readout
against the frozen output head and apply final normalization exactly once.

- Capture during prompt prefill and generation. Buffer speculative rows until
  verification decides which positions commit. Discard rejected rows, record
  each processed token once and handle the pending correction or bonus token
  when it next enters the target. Check the final token and EOS explicitly.
- Store exact token IDs, positions, document boundaries, assistant loss masks,
  five BF16 feature vectors, final teacher state and selected logical page IDs.
  Record model and tokenizer revisions, feature mapping, prompt format,
  sampling settings, reasoning effort and data provenance per shard.
- Use bounded asynchronous buffers and resumable writes. Compare a sample
  with non-speculative replay, including rejected drafts, restored prefixes,
  chunk boundaries and slot reuse. Keep replay available for audits and gaps.
- Reconstruct teacher logits in chunks from the frozen output head. Full FP32
  logits alone would occupy about 1.05 TB per million tokens.

Six BF16 vectors cost 67,584 bytes per captured token, or **6.76 TB for
100M tokens**. Up to 32 four-byte page IDs add about 13 GB. The shared
volume had about 27 TiB free at review time. Check available capacity again.
Estimated writes are 7–11 MB/s during decode and 108–149 MB/s during prefill.
Training needs approximately 304–406 MB/s aggregate reads. Stage contiguous
shards locally, prefetch and measure sustained throughput.

## Training data

Start with NVIDIA's [agentic and tool-use](https://huggingface.co/collections/nvidia/nemotron-agentic-and-tool-use)
and [chat and instruction-following](https://huggingface.co/collections/nvidia/nemotron-chat-and-instruction-following)
collections. The newer Agentic v4 tool-calling and Chat v4 chat splits
replace their older counterparts. Retain the distinct older splits below.
The proposed shares count **supervised assistant tokens**. Links pin the
dataset cards examined during planning.

| Share | NVIDIA Nemotron dataset | Splits or tasks |
|---:|---|---|
| 13% | [SFT-SWE-v3](https://huggingface.co/datasets/nvidia/Nemotron-SFT-SWE-v3/blob/baee4f13d369ce4d075ff32caca4c1f07df22c59/README.md) | train |
| 10% | [SFT-OpenCode-v1](https://huggingface.co/datasets/nvidia/Nemotron-SFT-OpenCode-v1/blob/556d5237acff203f3e1a0be49428634c3606cda2/README.md) | general, `agent_skills`, `bash_only_tool`, `question_tool` |
| 5% | [Terminal-Corpus](https://huggingface.co/datasets/nvidia/Nemotron-Terminal-Corpus/blob/67a3e039a1b07079c04dcf9d0d03fc5798e24fd9/README.md) | `dataset_adapters`, `skill_based_easy`, `skill_based_medium`, `skill_based_mixed` |
| 2% | [RL-Agentic-Terminal-Pivot-v1](https://huggingface.co/datasets/nvidia/Nemotron-RL-Agentic-Terminal-Pivot-v1/blob/fa49987e66b5e6aae580c4b25a72de5fe9a63b0e/README.md) | terminal decisions |
| 10% | [SFT-Competitive-Programming-v2](https://huggingface.co/datasets/nvidia/Nemotron-SFT-Competitive-Programming-v2/blob/ac78e380564369023cecdbdee77d54bdeb561f70/README.md) | `competitive_coding_python`, `competitive_coding_cpp`, exercism, `text_to_sql` |
| 12% | [SFT-Agentic-v4](https://huggingface.co/datasets/nvidia/Nemotron-SFT-Agentic-v4/blob/18b60c5a9925a85b6c45a6b6ca53e57a18701a51/README.md) | `tool_calling`, `knowledge_agent` |
| 6% | [SFT-Agentic-v2](https://huggingface.co/datasets/nvidia/Nemotron-SFT-Agentic-v2/blob/7c804833427f633ccd53b582dbf02525fd680f78/README.md) | `interactive_agent`, search |
| 4% | [RL-Agentic-Function-Calling-Pivot-v1](https://huggingface.co/datasets/nvidia/Nemotron-RL-Agentic-Function-Calling-Pivot-v1/blob/6a001bae8b0558031c346e815fbb54ed18b3b772/README.md) | function calling decisions |
| 3% | [RL-Agentic-Conversational-Tool-Use-Pivot-v1](https://huggingface.co/datasets/nvidia/Nemotron-RL-Agentic-Conversational-Tool-Use-Pivot-v1/blob/e73aa08741716fd0c37981f0809bb91473aab6ae/README.md) | conversational decisions |
| 10% | [SFT-Instruction-Following-Chat-v4](https://huggingface.co/datasets/nvidia/Nemotron-SFT-Instruction-Following-Chat-v4/blob/53cb67a8ecb33dc445f9f3a2d23460d02ec7c3c6/README.md) | chat, `multi_turn_instruction_following`, `instruction_following_for_response_length_control` |
| 5% | [SFT-Instruction-Following-Chat-v3](https://huggingface.co/datasets/nvidia/Nemotron-SFT-Instruction-Following-Chat-v3/blob/e75cb65e447778d136d0a64ecc08f33b200e5b4c/README.md) | `instruction_following` |
| 5% | [RL-Instruction-Following-Structured-Outputs-v2](https://huggingface.co/datasets/nvidia/Nemotron-RL-Instruction-Following-Structured-Outputs-v2/blob/269b4e6f148fbd302b76eadca87ecd6f9ad6a507/README.md) | direct generation, diversified tasks, tool extraction |
| 5% | [SFT-Math-v4](https://huggingface.co/datasets/nvidia/Nemotron-SFT-Math-v4/blob/6ff59db36a066c3382c1febb8d0b4a87d14320c6/README.md) | train |
| 5% | [SFT-Long-Context-Transduction-v1](https://huggingface.co/datasets/nvidia/Nemotron-SFT-Long-Context-Transduction-v1/blob/90fa9816dd6e9a6bdb123a73fc1a2ed6408783e0/README.md) | train |
| 5% | [SFT-Finance-Document-Grounded-Reasoning-v1](https://huggingface.co/datasets/nvidia/Nemotron-SFT-Finance-Document-Grounded-Reasoning-v1/blob/292812d664c918bcd2e9103a4b17ed6883ae8458/README.md) | train |

Split by repository, problem, trajectory, document and scenario before
expanding turns. Deduplicate across versions. Review source terms before use.
The [SWE v3.5 card](https://huggingface.co/datasets/nvidia/Nemotron-SFT-SWE-v3.5)
had inconsistent usage wording, so this mix uses SWE v3 and OpenCode.

Use the native Mistral template and tokenizer. Preserve the history, tool
schemas, call IDs, parallel calls and matching results. Respect assistant
turn masks and keep expected actions out of prompts. Regenerate the chosen
assistant turns with NemoChonk at representative reasoning efforts and
sampling settings. If a generated call changes, end the example or obtain
a matching result in a controlled simulator. Train on generated assistant
spans, including tool arguments and final answers. Track reasoning separately.

Vary length and distance to evidence within each domain. Retokenize with
Mistral. Synthetic transduction targets only reach about 131K tokens with
a different tokenizer. Include real long repository histories and tool
results. For long examples, run the full teacher prefix and retain the
recent and selected distant states with their true positions for each anchor.

## Training and export

Use an existing trainer where possible. [vLLM Speculators](https://github.com/vllm-project/speculators/blob/main/docs/user_guide/algorithms/dflash2.md)
has an [offline DFlash2 test](https://github.com/vllm-project/speculators/blob/main/tests/e2e/smoke/test_offline_training.py).
Its training objective is experimental. At review time, NeMo AutoModel's
[draft registry](https://github.com/NVIDIA-NeMo/Automodel/blob/main/nemo_automodel/components/speculative/dflash/registry.py)
and [offline feature checks](https://github.com/NVIDIA-NeMo/Automodel/blob/main/nemo_automodel/recipes/speculative_decoding/train_dflash.py)
would also need changes. Recheck upstream support when resuming.

- Add a feature adapter for NemoChonk's mixer reads and a matching sparse
  mask in training and serving. Choose a valid reserved mask token. Verify
  the anchor offset, position encoding, normalization and frozen table names.
- Start with full-vocabulary distillation and a selector cross-entropy loss
  on the actual top 16 when the label is present. Track candidate recall and
  accepted prefix length when the selector uses its own previous choice.
  Check chunked loss and gradients against a small dense reference.
- Use 8,192 packed tokens and up to 1,024 anchors per rank as a starting
  workload. Keep documents isolated. Four data-parallel workers give 32,768
  packed tokens per update, about 9,156 updates over three 100M-token passes.
  Keep long-range page selection independent of the packed training length.

## Time and hardware budget

### What was measured

A synthetic four-node test used PyTorch 2.15.0+cu132, BF16, NCCL gradient
synchronization and AdamW with FP32 master weights. Each run had one warmup
and five timed steps. It included the full vocabulary projections, selector,
backpropagation and optimizer. Random resident features and a fixed gathered
context approximated the attention work. Actual page selection, loading,
checkpointing and evaluation were outside the test.

| KV heads | Median synchronized update | Packed training tokens/s across four nodes | Peak allocated per GPU |
|---|---:|---:|---:|
| **8 (planned)** | 4.565 s | 7,178 | 44.33 GiB |
| 4 (comparison) | 4.442 s | 7,377 | 43.44 GiB |

These measurements establish approximate training cost. Acceptance,
convergence, inference speed and capture overhead remain unmeasured.

### What to budget

Assume 50M prompt tokens, 50M generated tokens and three training passes.
The [published Qwen3-8B training study](https://github.com/vllm-project/speculators/blob/main/docs/research/hyperparameter-tuning/verifier-precisions/dflash2-qwen3-8b-quantized-verifier-distillation-shangrilar.md)
used about 91M tokens. NemoChonk's required volume is still an open question.

| Phase | Assumed aggregate tokens/s | Four Sparks, separate replay | Four Sparks, capture adding 5% to teacher time |
|---|---:|---:|---:|
| Prompt prefill | 1,600–2,200 | 6.3–8.7 h | 6.6–9.1 h |
| Generate answers | 100–170 | 81.7–138.9 h | 85.8–145.8 h |
| Replay full corpus | 1,400–2,000 | 13.9–19.8 h | None |
| Train drafter | 4,500–6,000 | 13.9–18.5 h | 13.9–18.5 h |
| **Total** | | **4.8–7.7 days** | **4.4–7.2 days** |

Divide each phase's tokens by its aggregate rate. Multiply prefill and
generation time by one plus the measured capture overhead. Add any audit
fraction times the full replay cost. With a 5% overhead and no audit replay,
capture saves about 10–13 hours. Break-even is about 13–16% extra teacher
time. At 10% overhead the saving falls to about five hours.

This assumes sequential, uninterrupted use of all four nodes after the
software works. Allow additional time for implementation, checks, evaluation
and retries. The earlier RunPod alternative with four B200s for the teacher
and one H200 for training was estimated at 15–35 hours and $277–729 for
separate replay, excluding storage and transfers. Cloud rates were
hypothetical. Recheck [pricing](https://www.runpod.io/pricing) and measure a
matched workload before considering a rental.

## Serving and acceptance criteria

Reuse the [existing DFlash2 implementation](mtp.md), [drafter](../src/models/dflash2/drafter.cpp)
and [kernels](../src/kernels/dflash2.cu). Extend NemoChonk feature capture,
KV writes and rollback, prefix restore and graph scheduling. Preserve GDP
state and request ownership across rejection, slot reuse and early stops.

- Check greedy tokens against the plain target. For sampled verification,
  use the actual conditional proposal probabilities after selection and
  filtering, then the exact residual distribution on rejection. Check small
  enumerated distributions, RNG consistency and unsupported-request fallback.
- Adapt verification depth to survival and measured step cost. The current
  32-row budget accommodates four eight-row blocks or an average of four
  rows at eight concurrent requests. Count the correction or bonus once.
  At 60 ms per step, 70–80 single-stream tokens/s requires 4.2–4.8 committed
  tokens per step. This is a planning threshold.
- Profile attention gathers, vocabulary projection, selector, verification,
  rollback, collective wait and overlap. Evaluate the existing 2-bit draft
  screen with exact BF16 rescoring only after establishing full-head recall.
  Keep full target scoring. Treat [tree verification](nemochonk_tree_verification.md)
  as a separate experiment.
- Test fresh and restored prefixes at 2K, 8K, 32K, 128K, 256K, 512K and
  near 1M with generation room. Move a required identifier, schema or tool
  result farther back at fixed length. Report per-position survival, step
  latency, p95 and committed tokens by workload and concurrency.
- Ship only if the measured gains over adaptive MTP justify prefill,
  memory and latency costs. Follow [Workload and timing](benchmarks.md#workload-and-timing)
  for the final `scripts/serve_campaign.py run --config <template>` campaign.
  Record revision and binary hash, verify zero swap and zero cached tokens
  on cold probes, match operation streams, isolate the fabric and restore
  production once. Report engine decode tokens/s by concurrency and cold
  prefill seconds separately. Keep wall rate in the service-level table.
