# When should Hy4.1 read the selected expert weights?

**Keep the existing expert reader.** Moving the read to the start
of the gather saved 0.052 ms per speculative step with the exact
expert IDs supplied in advance. A new reader using the live router
also finished sooner. Across eight paired replies it delivered
66.811 decode tokens/s against 66.813 for the control. Both reached
about 200 GB/s per GPU on the fixed-volume measure, 85.5% of the
234 GB/s continuous-read reference.

The [previous experiment](hy41_expert_reads.md#why-the-sign-changed)
found a real improvement in expert time that cost twice as much in
the preceding operations. This experiment separates two operations
that had been measured together.

* The input projection produces a slice of the next activation.
  The router runs in parallel with it. The router selects experts
  and builds a table describing the work for each expert.
* The input gather exchanges those activation slices across four
  GPUs. The first expert calculation needs both the activation
  and the live table. A read of immutable weights needs only IDs.

All tests use one client on four GB10s, with adaptive depth-three
DFly speculation. Each step includes the actual target work,
239 exchanges, verification and the next draft. The intervention
applies at the 28 ordinary sliding-attention transitions. Both
studies use the native input projection and the Drain schedule.

## Move the same read across two boundaries

The [reader experiment](../tools/hy41/issue_oracle.cuh) changes
only the dependency that launches the native 16-block reader and
the source of its expert IDs. The three experimental schedules
take the first two expert IDs from a verified earlier reply.
Drain uses the current table. All four stage the same 672 bytes
per step. The input projection and gather never wait for the
reader. The expert products and their joins stay intact.

| Schedule | Reader can start when | Opportunity to overlap |
|---|---|---|
| Drain | The live route table is ready | The remaining gather and first expert grid |
| AtMixer | The residual update finishes | The projection, router and gather |
| AfterInput | The projection finishes | The gather, any remaining routing and the first expert grid |
| AfterGather | The gather finishes | The first expert grid |

Compare AtMixer with AfterInput to test starting during the
projection. Compare AfterInput with AfterGather to test starting
during the gather. These contrasts use identical descriptors and
completion edges. They measure the net effect of moving the read.
Moving its start also moves how it competes with the router and
the expert. The two contrasts cannot isolate a single hardware
resource.

### Did the GPU execute those schedules?

Use CUPTI start and end times on each GPU. Intersect the reader
grid's lifetime with each other grid, then average the intersections.
The four overlap columns share time. Adding them would count some
intervals twice. All entries are µs per site, with 4,816 observations
per schedule.

| Schedule | Overlap with projection | Router | Gather | Gate and up | Reader duration |
|---|---:|---:|---:|---:|---:|
| Drain | 0.06 | 0.00 | 11.33 | 15.69 | 29.26 |
| AtMixer | 26.80 | 28.18 | 10.41 | 0.00 | 37.78 |
| AfterInput | 0.00 | 0.57 | 16.96 | 6.47 | 25.44 |
| AfterGather | 0.00 | 0.00 | 0.00 | 30.82 | 32.08 |

AtMixer lengthened the projection and router grids by 4.38 and
5.43 µs relative to AfterInput. The expert read itself ran 12.34 µs
longer. AfterGather shortened the gather by 1.94 µs, but the first
expert grid took 12.47 µs longer than on AfterInput.

The independent time origin is the end of the value computation,
before the output projection, attention reduction and residual
update. Measured from there, AfterInput started the read 4.39 µs
earlier than Drain, finished it 8.21 µs earlier and reached the next
latent sum 0.49 µs earlier in this trace. The following comparisons
use separate boots without CUPTI.

### Charge both the producer and consumer

Measure from attention reduction entry through the next latent sum
entry on each GPU. This includes the residual update, the projection,
the router, the gather, and the next expert. Each row below gives
the change in µs per site against AfterInput in forward / reverse
order. Negative values save time. The projection interval includes
all work from reduction delivery to gather entry. Expert time
begins at gather exit.

| Placement | Reduction | Projection interval | Gather | Expert | Full interval |
|---|---:|---:|---:|---:|---:|
| AtMixer | −0.11 / −0.22 | +4.88 / +4.92 | +0.52 / +0.33 | −1.05 / −1.15 | +4.24 / +3.88 |
| AfterGather | −0.10 / +0.22 | +0.11 / +0.13 | −1.56 / −1.70 | +11.69 / +11.44 | +10.13 / +10.09 |

AfterInput beat each alternative in all eight paired sweeps and
at all 28 sites on average in both rotations. It also beat Drain
over this interval in all eight sweeps, by 1.71 / 1.52 µs on
average. Across the entire graph AfterInput saved 0.034 / 0.053 ms
against Drain and won seven of eight comparisons.

### Complete replies with recorded IDs

Run the four-way comparison twice, each time in a fresh process.
Each row pools eight complete cold replies. Decode covers the
engine's decode steps. Cold prefill is the median time in seconds.
The last column uses a constant 6,890.71 MB per GPU divided by
the engine step duration, as in the earlier
[distributed comparison](hy41_distributed.md). It measures
equal-work progress.

| Schedule | Decode tokens/s | Cold prefill s | Engine ms/step | Fixed MB/time GB/s per GPU |
|---|---:|---:|---:|---:|
| Drain | 66.777 | 0.20040 | 34.4776 | 199.86 |
| AtMixer | 66.686 | 0.20005 | 34.5247 | 199.59 |
| AfterInput | 66.879 | 0.20080 | 34.4253 | 200.16 |
| AfterGather | 66.397 | 0.20050 | 34.6750 | 198.72 |

AfterInput won seven of eight comparisons with Drain, and eight
of eight against both other placements. Its mean saving against
Drain was 0.009 ms in the first run and 0.095 ms in the second.
Keep both runs. The pooled saving of **0.052 ms** represents
roughly one percent of the five-millisecond difference from the
continuous-read reference, even with the exact IDs already known.

The difference between runs matters. In the slowest AfterInput
comparison the graph lost 0.197 ms. Of that, 0.028 ms was in
the changed intervals and 0.169 ms elsewhere. In the fastest,
the graph saved 0.191 ms, including 0.096 ms in the changed
intervals and 0.095 ms elsewhere. These are measured locations
of variation. They do not explain the cause of the variation.

### Where did the reads go?

Use a separate counter boot and pulse alignment on each GPU. The
following numbers are differences in L2 read misses against Drain,
in MB per site. Each cell gives the nominal change followed by the
same integral with boundaries moved by −5 and +5 µs.

| Placement | Sum delivery to gather entry | Gather | Gather exit through expert |
|---|---:|---:|---:|
| AtMixer | +1.770 / +1.513 / +2.044 | +0.265 / +0.592 / −0.209 | −1.956 / −1.991 / −1.784 |
| AfterInput | +0.189 / +0.149 / +0.282 | +0.452 / +0.379 / +0.430 | −0.585 / −0.443 / −0.688 |
| AfterGather | +0.021 / +0.083 / −0.107 | −1.104 / −0.880 / −1.281 | +1.137 / +0.879 / +1.419 |

The sample period was 20 µs. The gather itself averaged 13.73 µs
without sampling and 19.78 µs with sampling on Drain. These are
integrals over time using linear interpolation within each sample.
They include other readers and can spread traffic across the edges.
The positive value before the gather for AfterInput does not prove
that the reader issued before the projection finished. The CUPTI
measurements above directly test that ordering.

Across the entire step the expert intervals lost 15.87 MB on
AfterInput while the intervals between experts gained 15.60 MB.
The total changed by −0.13 MB out of 6,890.80 MB. Delaying the
reader until after the gather did the opposite, moving 32.54 MB
into the experts and adding 0.251 ms there. Total read misses
across all four schedules differed by less than 0.27 MB per step.

## Can the live router supply the IDs in time?

The [selection kernel](../src/kernels/moe.cu) writes 16 distinct
IDs in increasing order in each active row. The first two distinct
IDs in the union are therefore present among the first two of
each row. Any ID later in a row already has two smaller neighbors.
The [live reader](../tools/hy41/issue_direct.cuh) takes the minimum
of the row heads, then takes another minimum after advancing only
the rows that supplied that first ID. Ignore padded rows. Every
warp does this independently. This replaces the reader's dependence
on the full tile table. The actual experts still use that table.

| Case | Source of IDs | Reader released by |
|---|---|---|
| Drain | Original tile reader | Table |
| TableCopy | Replacement kernel, tile path | Table |
| FromIDs | Same kernel, sorted IDs | Table |
| AtSelect | Same kernel, sorted IDs | Selection |

All three replacements use one compiled function. TableCopy
measures the cost of that replacement on the existing path.
FromIDs adds the live ID calculation at the original release.
AtSelect changes only its incoming edge. All four use the same
programmatic edge type and port. Each requests the same 3,538,944
bytes in the same 16 blocks of 256 threads. There are no recorded
IDs or staging copies in this study.

### Where the head start comes from

Use the end of the residual mixer as a common origin within each
GPU. The four cases use the same mixer. All values here are µs
since that origin, except for the last column, which is a fraction
of reader grids.

| Case | Selection ends | Table starts | Table ends | Reader starts | Reader ends | Gather ends | Reader starts before table ends |
|---|---:|---:|---:|---:|---:|---:|---:|
| Drain | 26.91 | 27.25 | 30.03 | 30.36 | 59.98 | 41.79 | 3.01% |
| TableCopy | 26.87 | 27.20 | 29.95 | 30.29 | 60.35 | 41.41 | 2.78% |
| FromIDs | 26.86 | 27.19 | 29.95 | 30.29 | 59.55 | 41.74 | 3.09% |
| AtSelect | 26.89 | 28.07 | 31.73 | 28.19 | 56.28 | 42.25 | 100.00% |

The reader and table grids started just 0.11 µs apart on AtSelect.
Their programmatic dependencies allow a grid to launch before its
parent ends. The GPU waits for valid inputs inside the kernel.
These are grid timestamps. They cannot identify the first load
that actually reached memory.

Relative to FromIDs, AtSelect began the read 2.10 µs earlier and
finished 3.26 µs earlier. The table started 0.88 µs later and ran
0.90 µs longer. The gather ran 0.55 µs longer. Overlap with that
gather rose from 11.20 to 13.60 µs. Overlap with the first expert
grid fell from 15.84 to 12.18 µs. From the earlier origin at value
completion, AtSelect reached the next latent sum 0.64 µs earlier.

Did the slower table then hold up the actual expert? The gate
grid needs both the unpacked input and the table. In 4,816
observations per schedule, the table finished last in 0.042%
of FromIDs cases and 0.083% of AtSelect cases. Mean delay beyond
unpack, including zeros, rounded to 0.001 µs in both. The gate
started 0.42 / 0.40 µs after its later parent. These measurements
rule out a frequent wait for the table at this join. They leave
room for indirect effects of the competing reads on other work.

### Time the release independently of the new reader

The two rotations below compare the same speculative positions
on every arm. The first four columns use µs per site. The last
covers the entire GPU graph in ms per step. Each cell gives the
forward / reverse change. The interval starts on entry to the
attention sum, before the modified reads.

| Change | Projection interval | Gather | Expert | Interval incl. reduction | Graph |
|---|---:|---:|---:|---:|---:|
| TableCopy − Drain | +0.01 / −0.03 | +0.04 / +0.03 | +0.03 / +0.24 | +0.11 / +0.37 | +0.011 / +0.014 |
| FromIDs − TableCopy | −0.01 / +0.03 | −0.02 / +0.02 | −0.01 / −0.08 | +0.02 / −0.11 | +0.001 / +0.005 |
| AtSelect − FromIDs | +0.06 / +0.01 | +0.41 / +0.44 | −1.04 / −1.21 | −0.81 / −0.76 | −0.029 / −0.034 |
| AtSelect − Drain | +0.06 / +0.01 | +0.43 / +0.49 | −1.02 / −1.05 | −0.68 / −0.50 | −0.017 / −0.016 |

Against FromIDs, advancing the release shortened the expert
interval in all eight sweeps. The extra cost in the gather took
back part of the gain. Against Drain, AtSelect improved the full
local interval in all eight sweeps and the graph in four of eight.
In the reverse rotation, its graph changes were −0.115, +0.003,
+0.027 and +0.022 ms. Retain the first sweep along with the rest.
The mean alone gives an incomplete picture of this result.

### Check for a selective opportunity

Use the two within-reply rotations to choose between Drain and
AtSelect. For each combination of layer and speculative width,
choose AtSelect only if it improves the interval from attention
reduction entry through the next latent sum on average in both
rotations. Freeze that choice before scoring it on two independent
complete-reply runs. Compare with always using AtSelect. This
calculation combines measured intervals under uniform policies.
It can flag a pattern for a future mixed run. It cannot measure
interactions caused by changing schedules between sites.

The rule selected 38 of 84 combinations. It chose 11, 16 and 11
sites for widths two, three and four respectively, covering 568
of the 1,204 site visits per reply. The table gives changes
against Drain in ms/step. The estimate in the second column
applies the frozen rule. All other columns are measured.

| Complete-reply run | Estimated intervals with rule | Intervals with AtSelect everywhere | Rest of GPU graph | Total GPU graph | Engine |
|---|---:|---:|---:|---:|---:|
| First | −0.0118 | −0.0169 | +0.0122 | −0.0047 | −0.0070 |
| Second | −0.0066 | −0.0110 | +0.0190 | +0.0080 | +0.0087 |

In both runs the rule gave up part of the local gain. Across
both rotations and both whole-reply runs, AtSelect won 15 of 16
comparisons in the changed intervals. Across the whole GPU graph
it won nine of 16. In the second sweep of the second complete-reply
run, the graph cost an extra 0.075 ms. Of that, 0.008 ms came
from the changed intervals and 0.067 ms from the rest. This
identifies the location of the loss. It cannot distinguish an
indirect effect of the intervention from background variation.

### Complete replies with live IDs

Pool eight replies per case from the two independent runs and
keep the same definitions of decode, cold prefill and fixed volume.

| Schedule | Decode tokens/s | Cold prefill s | Engine ms/step | Fixed MB/time GB/s per GPU |
|---|---:|---:|---:|---:|
| Drain | 66.813 | 0.20050 | 34.4593 | 199.97 |
| TableCopy | 66.779 | 0.19965 | 34.4767 | 199.87 |
| FromIDs | 66.789 | 0.20060 | 34.4718 | 199.89 |
| AtSelect | 66.811 | 0.20055 | 34.4602 | 199.96 |

AtSelect beat Drain in six of eight engine comparisons with a
median saving of 0.0116 ms. One loss of 0.0767 ms was enough to
reverse the pooled result. AtSelect beat FromIDs in three of eight
and TableCopy in four of eight. Neither a reliable speedup nor a
precise zero effect follows from these eight pairs. Recomputing
the mean against Drain while leaving out each pair in turn gives
changes from −0.010 to +0.009 ms. The same check for AfterInput
with recorded IDs gives −0.088 to −0.033 ms.

### Did the live reader move traffic as intended?

AtSelect increased L2 read misses during the gather by 0.150 MB
per site. That change was +0.121 / +0.151 MB with the boundaries
shifted by −5 / +5 µs. The expert interval lost 0.201 MB per site
(−0.151 / −0.236), and the preceding interval gained 0.066 MB
(+0.055 / +0.089). All three directions held across the shifts.

Over a complete step AtSelect moved 5.74 MB out of expert
intervals and 5.84 MB into the intervals between experts. Total
read misses per GPU were 6,889.90 MB for Drain and 6,889.95 MB
for AtSelect. On the companion run without sampling, expert time
fell by 0.0272 ms, time between experts rose by 0.0075 ms, and
the remaining work including inter-step gaps rose by 0.0151 ms.
The net saving was 0.0046 ms. This is a separate GPU time measure
that includes the 42 gaps inside the reply.

## Where is the remaining difference concentrated?

Compare the two independent Drain controls against continuous
reads at 234 GB/s. Subtract the sampled L2 read misses divided
by that rate from the unsampled time. The result is an accounting
difference, sensitive to when reads cross an interval boundary.
The whole step was 5.071 / 5.109 ms above the reference in Sharing
and Direct. Of that, 2.866 / 2.912 ms fell between experts.
The opening covers the latent sum, output projection and output
gather. The last two columns use Direct, per opening.

| Transition | Count | Full gap ms/step, Sharing / Direct | Opening gap ms/step, Sharing / Direct | Opening µs/site | Opening miss MB/site |
|---|---:|---:|---:|---:|---:|
| Sliding, five exchanges | 28 | 1.599 / 1.635 | 0.068 / 0.077 | 47.83 | 10.55 |
| Indexed, five exchanges | 9 | 0.730 / 0.734 | 0.171 / 0.172 | 43.87 | 5.81 |
| Seven exchanges | 3 | 0.537 / 0.544 | 0.065 / 0.066 | 39.47 | 4.08 |

The 12 untouched transitions account for 1.277 ms of the
2.912 ms in Direct. Their openings alone account for 0.238 ms.
Each of those openings was already shorter than the average
sliding opening. The larger gap came from the lower volume
of reads inside the window. Simply shifting bytes into it would
improve that number even if the reply took longer.

The two CUPTI controls also agree on the ordering. The table
gives mean starts in µs relative to the end of the preceding
expert down projection. A negative value indicates overlap.

| Transition | Observations per trace | First output read, Sharing / Direct | First query read, Sharing / Direct | Output product end, Sharing / Direct |
|---|---:|---:|---:|---:|
| Sliding | 4,816 | −10.13 / −10.41 | −10.03 / −10.11 | 40.20 / 41.54 |
| Indexed | 1,548 | +3.24 / +3.25 | +33.55 / +34.30 | 33.05 / 33.80 |
| Seven exchanges | 516 | +3.20 / +3.19 | Absent | 32.02 / 31.95 |

At every sliding site both reads began before down finished.
At every indexed site the first output read followed ordered
accumulation, then the query read waited for the output product
and second output read. The three longer paths precede an Engram
lookup. The [forward pass](../src/models/hy41/forward.cpp) omits
the early query chain there. The [indexed experiment](hy41_indexed.md)
tests a fork at all nine sites and charges both neighboring
experts to the intervention.

## Reproduction and checks

Follow the [four-GPU procedure](hy41_residual_pair.md#reproduction-and-validation)
on the same checkpoint and deployment. Use the release build targets
`hy41_spec_fold` and `hy41_spec_fold_trace`. Set
`DGPP_HY41_ISSUE=sharing` for the three staged placements or
`DGPP_HY41_ISSUE=direct` for the live reader. Keep
`DGPP_HY41_BURST_STEPS=43` and `DGPP_HY41_INTERVAL_ALL=1`.
Use a fresh process for each of the six boots, then repeat the
unprofiled whole-reply boot once. Use the timing binary for both
complete-reply runs. Use the first as the companion to the counter
run. Keep the original run and the repeat separate when analyzing
variation across boots.

```bash
python3 tools/hy41/spec_issue_trace.py --reader-only "$trace" "$reference" "$wire"
for run in forward reverse whole whole2; do
  python3 tools/hy41/spec_interval.py --distributed "${!run}" \
    --reference "$reference" --wire "$wire" --audit "$audit" > "$run.report"
done
python3 tools/hy41/spec_interval.py --distributed "$sampled" --unsampled "$whole" \
  --reference "$reference" --wire "$wire" --audit "$audit" \
  --counters "$sampled"/pm{,12,13,14}.raw
# Direct only. Omit the last two arguments to freeze the selection before scoring.
python3 tools/hy41/spec_reader_sites.py forward.report reverse.report whole.report whole2.report
```

Use the [reader trace](../tools/hy41/spec_issue_trace.py) on one
clock per GPU. Each capture contains 472,922 kernel activities per
rank for Sharing and 470,514 for Direct. The extra 2,408 are the 28
observers in each of the 86 conditioning steps. Neither experiment
needs an offset between CUPTI and the internal exchange clock.
The [sweep report](../tools/hy41/spec_fold.py) splits GPU time into
the 28 disjoint windows and everything else. The
[selection report](../tools/hy41/spec_reader_sites.py) checks site
sums against those same windows and uses the actual positions per
width. One invocation may score multiple independent runs.

Both diagnostics used the primary checkout at
`a629f38ec83f09f49ba81f27b8e03bfd8fb46b9e` with local changes.
The table gives SHA-256 prefixes at build time.

| Experiment | Source manifest | Timing | CUPTI |
|---|---|---|---|
| Sharing | `b5b579f62d57f3d2` | `ac6eb330dca6c117` | `94250cc2179796ec` |
| Direct | `15c0d750f24bda13` | `3ed4633f300292ea` | `48fddc23ea220467` |

These two audits compared 5,037,312,000 16-bit words with zero
differences. All 41 expert lists matched the independent replay.
All 19,264 staged pairs in the four measured Sharing cases agreed
with the live lists. All 231,168 block choices in the three live
replacement cases agreed with the actual route tables.

All 204 requests in 14 boots had identical responses, no cached
prompt tokens, 62 prompt tokens computed, 99 engine decode tokens
and 43 steps. Attempts at successive draft depths were 43, 29
and 10 with 33, 17 and 6 accepted. All ranks had zero swap,
matching operation streams and the expected binary in every boot.
Thermal slowdown and software power cap counters held steady in
all eight unprofiled timing boots.

The native reader had identical machine code in the four builds.
The replacement reader matched across the two Direct builds,
including the dependency wait, two minimum reductions and two
128-bit weight loads in the loop. Both Direct binaries rebuilt
byte for byte. Reprocessing all eight timing runs preserved the
paired differences. The two CUPTI reports retained the same
overlap and lead measurements after adding the join and
transition breakdowns.

All results here are private diagnostics on the same short code
prompt. The observations on four cooperating GPUs share the same
steps, and repeated replies use the same sequence of routes.
This experiment measures variation across repeats of that work.
It provides no estimate of variation across prompts. No serving
default changed.
