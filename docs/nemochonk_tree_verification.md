# Tree verification for NemoChonk Flash

## Decision

Keep the adaptive chain unless multiple branches buy enough accepted
tokens to pay for the extra target rows. A [speculative tree](https://arxiv.org/abs/2305.09781)
can cover alternate continuations using the existing head. It needs no
new trained model. Producing the second candidate from the same logits
is cheap. Predicting its children requires separate inputs to the draft
model and work on a prefix that might never be used.

## Estimate the return before changing the kernels

Compare equal row budgets. At one request, the relevant rate is committed
tokens divided by total engine step time. Count the bonus or correction
token once. Include proposal generation, all target rows, projection,
communication, sampling, rollback and fallback time. For several requests,
use total committed tokens across all slots and the same elapsed engine
time. Keep cold prefill separate.

For baseline rate `R` tokens/s and proposed mean step time `T` ms, a
20% improvement needs `1.2 * R * T / 1000` tokens per step. An extra
leaf at the root can only help when the original first proposal fails.
Even a perfect leaf buys one more token on each such step. For instance,
if the first proposal fails once every five steps and the chain averages
2.5 tokens per step, the best possible gain from that leaf is 8% before
charging for the extra row. Deeper branches have more upside.

1. Start with one greedy request. Record the top two proposals, target
   decision, committed prefix and step cost. Keep reasoning, visible code,
   edits and prose separate. Estimate how often the second candidate
   rescues each depth.
2. Replay only rescued branches, serially from their parent snapshots.
   A trace of the original path cannot predict later tokens on a sibling.
   Compare the extra tokens with those from spending the same rows on
   the main chain. Charge every proposed node, including losing paths.
3. Measure extra experts, state traffic and collective time at each width.
   Budget 32 target rows across requests and eight rows per request
   in the current engine. At eight live requests the normal four rows
   per slot already occupy the entire graph. Test shrinking or disabling
   the tree under load.

## What parallel verification has to preserve

**Request and position ownership.** Supply a parent, depth, request and
physical scratch location for each node. Siblings share a logical
position. Only ancestors and the committed prefix are visible to the
query. The paged K/V and index append, causal scan, sparse top-k and
attention gather all need that mapping. Preserve logical order for ties.

**Recurrent state.** Each GDP layer must start a child from its parent's
FP32 matrix and BF16 convolution history. Forty layers and ten local
heads give `40 * (10 * 64 * 128 * 4 + 3 * 10 * 704 * 2)` bytes, or
14.11 MiB per stored node per rank. Existing linear snapshot buffers
can cover some storage. Siblings still add reads and writes. Measure
parent-indexed state updates before changing the cache layout.

**Sampling.** Greedy verification walks the child matching the target
argmax. For a simple exact sampled baseline, draw independently from
the target at the reached node. Follow a matching child or emit the
draw and end the step. This can forfeit the acceptance benefit of
coupling the target to the proposal. To retain that benefit, implement
and test a multi-proposal correction rule that accounts for each
conditional proposal and residual distribution. Applying the
[linear rejection rule](https://arxiv.org/abs/2211.17192) independently
to siblings and choosing a convenient winner can bias the output.

**Commit and rollback.** Install the winning path in both caches and
its final recurrent state in the slot. Release siblings. Carry grammar,
stop tokens, output limits and RNG consistently on all four ranks.
Validate each node against serial execution, including equal-depth
siblings, early EOS, slot reuse, page boundaries and restored prefixes.
Compare sampled frequencies against an enumerated small vocabulary
before measuring workload performance.
