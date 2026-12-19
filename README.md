# pstree

A from-scratch C++20 implementation of **PS-Tree** and **PSTDynamic**, the boolean-expression
matching design from ["Efficient Parallel Boolean Expression Matching"](https://doi.org/10.1145/3736756)
(Ji, Yao, Wang, Wei, Jacobsen — ACM Trans. Database Syst. 50, 4, Article 16, 2025).

This is the same research lineage as [a-tree](https://github.com/mrayva/a-tree) and
[be-tree](https://github.com/mrayva/be-tree) - the paper's own benchmarks report PSTDynamic
outperforming both on matching time, index construction time, and memory. No public source exists
for PS-Tree/PSTDynamic/PSTParallel (or their 2018 precursors PSTBloom/PSTHash) anywhere - this is
a full reimplementation from the paper's own pseudocode (Algorithms 1-7), not an adaptation of an
existing codebase.

## Status

**Phase 3 complete**: integrated into `mrayva/nats_sidecar` as a third pluggable matching engine
(`engine: pstree`) - see that repo's own README.md for the operator-support/limitations summary.
PSTParallel (Phase 4) remains deliberately not started - re-evaluated 2026-12-14 and still not
worth it for `nats_sidecar`; see "PSTParallel (Algorithm 7): why it is not implemented" below.

**A real, architectural scaling limitation was found via `nats_sidecar`'s own
`benchmarks/matching_engine_bench.cpp` benchmark, then FIXED (not just documented)**: the paper's
own design (`InsertPredicate` materializing coverage on every leaf a range predicate spans) made
`PSTDynamic::insertSubscription()` degrade toward O(leaf-count) per insertion - and O(group-size)
per matching event - whenever a subscription's *only* available predicate was a wide, unbounded
comparison (`price > X`) and many such subscriptions with independent thresholds shared a
dimension. Measured at K=10,000 synthetic subscriptions (30% of which were exactly this shape):
insert throughput fell to ~1.4% of a competing engine's, search throughput to ~15% - a real,
growing-with-K disadvantage, not a fixed constant-factor gap.

**Fixed by replacing the leaf-chain materialization with canonical ancestor markers** (see
`include/pstree/ps_tree.hpp`'s own file-level comment for the full derivation) - the classical
"canonical decomposition" technique for stabbing queries, generalized from a binary segment tree to
the multiway radix trie the value encoding already produces. Equality now uses a plain hashmap
(O(1), unaffected by any of this - it never had the scaling problem); range operators
(`>=`,`>`,`<=`,`<`,BETWEEN) now attach to O(depth) ancestor nodes instead of O(leaves-covered)
leaves - a small, per-attribute-type constant (16 for int64/double, <=128 for string) independent
of how many other predicates exist on that dimension. **This supersedes the paper's own Algorithms
1-3 for range operators specifically** - not a transcription anymore, a from-scratch fix for a real,
measured limitation of that design (equality and the overall PSTDynamic layer - access-predicate
selection, dimension-signature grouping - are unaffected and unchanged).

**Re-measured, and the search side needed two further fixes of its own** (see
`mrayva/nats_sidecar`'s own README, "K-scaling investigation" section, for the full derivation):
the insert-side fix above didn't touch `MatchEvent`'s own O(group-size)-per-event cost, which still
blew up at K=8000 single-attribute-degenerate subscriptions (`avg_match_us` 76.6µs, ~500x the K=1
baseline). Two follow-up match-time fixes - skipping a subscription's own access-predicate
re-verification once `matchPoint()`'s tree walk already proves it exactly (85d40ea), then inlining
the hot per-candidate fields directly into `LeafGroupState::groups` to avoid a cache-miss pointer
chase found via `perf annotate` (55dbd2b) - brought `avg_match_us` down to a measured 9.79µs
(~7.8x cumulative) and true sustained throughput up to ~620-635 rows/s at K=8000. Real, verified,
shipped - but still ~1,600x short of even a relaxed 1M rows/s bar for this specific workload shape;
not further pursued past this point without new direction.

**Phase 1 complete**: the PS-Tree index itself (`InsertPredicate`, `MatchPoint`,
`DeletePredicate` - originally a transcription of the paper's own Algorithms 1-3, now superseded
for range operators by the canonical-ancestor-marker redesign above), including strict `>`/`<`
support, domain-boundary edge cases, and a randomized property-based stress test (checked against
a brute-force oracle across dozens of seeds and thousands of operations each, plus an exhaustive
small-domain BETWEEN check) validating the whole insert/delete/match pipeline, not just the worked
examples.

**Phase 2 complete**: PSTDynamic (Algorithms 4-6 - `InsertSubscription`, `MatchEvent`,
`DeleteSubscription`), including the access-predicate selectivity heuristic, dimension-signature
(Bloom filter) grouping with real hysteresis on grow/shrink, the full Section 2.1 predicate
language (`<,<=,=,!=,>,>=`, BETWEEN, element-of/not-element-of) with its own evaluator, and a
randomized property-based stress test. Verified against the paper's own Fig. 3 worked example
(all 6 subscriptions - `SelectAccPred` reproduces the paper's own stated access-predicate choice
for every one of them, not just a plausible-looking one) and Section 5.3's event-matching
walkthrough.

Both phases are clean under ASan+UBSan with leak detection, in CI and via ad-hoc extended
multi-seed runs (60+ seeds, up to 3000 operations each) before being considered solid enough to
build on. PSTParallel (Algorithm 7, the multicore extension) is deliberately not started - see
"PSTParallel (Algorithm 7): why it is not implemented" below.

## PSTParallel (Algorithm 7): why it is not implemented

Re-evaluated 2026-12-14 against the paper's Algorithm 7 text and measurements from
`nats_sidecar`'s `benchmarks/matching_engine_bench.cpp`.

**What Algorithm 7 is**: a three-stage pipeline joined by busy-polling queues. A dispatcher
splits each event into its attribute-value pairs and routes each pair to the process queue that
owns that attribute; (un)subscriptions are routed by their access predicate's attribute. Process
threads own per-attribute trees: they apply inserts/deletes and, for an event pair, find the
leaf and collect dimension-signature-filtered candidates. Those go to match queues, whose
threads evaluate candidates in full, add hits to a shared `event.matchedSubs`, and count finished
attributes until the event is complete. A periodic load balancer moves whole attributes from the
slowest queue to the fastest, and shifts threads between the process and match stages.

**Not the big lift it was assumed to be**: `PSTDynamic` is already a set of per-attribute trees
keyed by access predicate, so the paper's partitioning maps directly onto it - the work would
mostly be the threading around it.

**Why it still does not pay off for `nats_sidecar`**:
- *Parallelism is capped by attribute count.* One event spreads over at most as many threads as
  it has attributes (2-10 in real schemas). If most subscriptions sit under one popular
  attribute, nearly all the work lands on one queue; the load balancer moves whole attributes
  and cannot split a hot one.
- *Handoffs cost more than the match.* Each event crosses at least three queues (plus one per
  attribute) and finishes on shared result state, while a realistic event's whole match takes
  about 0.6 us.
- *Cores are already used.* `nats_sidecar` matches different events concurrently (worker threads
  sharing one engine under a read lock, plus several instances in a queue group). Algorithm 7
  adds no capacity there - it repartitions the same cores into a fixed pipeline, and its
  polling loops keep idle threads at 100% CPU.
- *At high fan-out, publishing dominates.* Measured match cost scales with hits (synthetic
  workload, ~27% selectivity):

  | Subscriptions | Matches/event | Match time/event |
  |---:|---:|---:|
  | 1,000 | 264 | 3.7 us |
  | 10,000 | 2,721 | 55 us |
  | 100,000 | 27,104 | 0.93 ms |
  | 500,000 | 135,415 | 13.9 ms |

  That is about 35-100 ns per hit, against about 0.8 us to publish each resulting NATS message
  (measured output ceiling ~1.2M msgs/s) - matching is roughly 4-11% of the per-hit cost.

**The one idea worth borrowing**: routing subscription changes through the same per-attribute
queues gives each tree a single writer and no lock. In `nats_sidecar` a subscription change
takes an exclusive lock that briefly pauses every worker; at ~8 us per insert, a 100k-subscription
reload is ~0.8 s of exclusive-lock time in total (unmeasured as actual matching latency). If
reloads ever cause latency spikes, cheaper fixes come first: apply changes in small batches under
the lock, or build a new engine on the side and swap it in.

**Revisit if**: a deployment has hundreds of thousands of broad subscriptions, idle cores, and
per-event latency (not throughput) as the requirement. Even then, splitting one event's candidate
walk across a thread pool above a candidate-count threshold is a smaller first step than the
full pipeline.

## PS-Tree redesign: canonical ancestor markers (2026-08-27)

Supersedes Algorithms 1-3 for range operators (`>=`,`>`,`<=`,`<`,BETWEEN) - see
[`include/pstree/ps_tree.hpp`](include/pstree/ps_tree.hpp)'s own file-level comment for the full
derivation; equality and everything in PSTDynamic (access-predicate selection, dimension-signature
grouping, the Section 2.1 predicate evaluator) are unaffected. A few implementation-time findings
worth recording, beyond what an independent design review (which the redesign was validated
against before implementation) already caught:

- **BETWEEN's `lo==hi` case is a required base case, not an optimization**: the general LCA
  decomposition has no defined "first level where lo/hi digits differ" when they're equal - this
  is reachable in practice (`test_pst_dynamic_stress.cpp`'s random BETWEEN generator hits it,
  especially on boolean dimensions), not just a hypothetical edge case.
- **BETWEEN's `lcaLevel == depth-1` case needed its own handling, found only while implementing
  (not caught by the design review)**: when lo and hi diverge only at the LAST digit level, there
  is no deeper level to descend into for either branch - naively descending into "child loD" and
  running the same GE-style decomposition starting past the end of the key silently does nothing,
  losing lo's own inclusion entirely. The whole range collapses to one inclusive bounded marker at
  the shared ancestor node instead.
- **Buckets are never freed *inline* by `deletePredicate`, unlike an earlier draft of this design -
  but they ARE reclaimed, via a separate `PSTree::reclaim(pred)` call (2026-08-28).** PSTDynamic's
  own per-bucket group state (`LeafNode::userData`) is read and mutated by the *caller* strictly
  after `insertPredicate`/`deletePredicate` returns the bucket list - freeing a zero-counter bucket
  eagerly, inside the delete call itself, would leave that access reading freed memory. `reclaim()`
  re-walks the identical deterministic decomposition a second time, freeing any bucket that reached
  zero (checked at that point, not assumed) and pruning any `InnerNode` left with no children and no
  markers as a result, all the way back up to (not including) the root - `PSTDynamic::deleteSubscription`
  calls it once per low-level predicate, right after its own group-bookkeeping loop is done reading
  every leaf's `userData` for that delete, which is the earliest point it's safe. See
  `ps_tree.hpp`'s own file-level comment and doc comment on `reclaim()` for the full reasoning,
  and `tests/test_ps_tree.cpp`'s dedicated reclaim tests (zombie-bucket freeing, empty-InnerNode
  pruning back to an empty root, a shared bucket staying alive until its last reference is gone,
  BETWEEN's own lca/branch structure, idempotence) plus `test_random_stress.cpp`'s adversarial
  randomized walk (wide/overlapping ranges, reclaiming after every delete, asserting the tree
  structure - not just coverage - returns to an empty root once everything is drained).
- **`boundedMarkers`' linear scan is real, tracked residual debt**, not swept under "not reachable
  today": if many BETWEEN predicates ever shared the same LCA node, that node's scan would
  reintroduce an O(K)-shaped cost for that one operator specifically. Confirmed unreachable from
  `nats_sidecar`'s current dialect translation layer (no BETWEEN support there at all), so out of
  scope for this fix, but worth tracking if that ever changes.
- Verification: the existing worked-example and edge-case tests were re-derived (not just
  mechanically ported) against the new bucket model, `test_pst_dynamic.cpp`/
  `test_pst_dynamic_stress.cpp` needed **zero** changes (both exercise only `PSTDynamic`'s public
  API), and a new exhaustive small-domain BETWEEN test plus a direct complexity-regression test
  (a wide `>=` insertion's own touched-bucket count stays `O(depth)` regardless of how many other
  predicates already exist) were added - there was previously no test pinning the complexity claim
  itself, only functional correctness of a single insert. Clean under ASan+UBSan with leak
  detection, including a 10-seed ad-hoc confidence run beyond what's checked in.

## Design notes and deliberate deviations from the paper (original Algorithm 1-3 transcription -
superseded for range operators by the redesign above; equality's own PartitionLeafNodeEqual-style
handling and everything below about it is now historical)

This implementation transcribes the paper's pseudocode directly wherever it's given, but the
pseudocode has real gaps and at least one apparent transcription error, found by cross-checking
against the paper's own worked examples rather than assumed. See the top-of-file comments in
[`include/pstree/order_key.hpp`](include/pstree/order_key.hpp) for value-encoding detail unaffected
by the redesign; briefly, on the now-superseded original design:

- **Value-type element encoding** (Section 4.5) is generalized rather than copying the paper's own
  irregular per-type bit splits: every fixed-width numeric type (`int64_t`, `double`) is encoded
  via the standard order-preserving "sortable bit pattern" bijection (the same trick radix sort
  uses for signed integers and IEEE-754 floats), then uniformly chunked into 4-bit elements - one
  shared mechanism instead of a bespoke split per type.
- **The four operators the paper's own Algorithms 1 and 3 give pseudocode for** (`>=`, `=`, `<=`,
  `in`/BETWEEN) are implemented directly; strict `>`/`<` are supported too, via adjacent-key
  normalization (`>V` becomes `>=next(V)`) rather than separately-derived tree wiring, since every
  value type here has a well-defined discrete successor (`order_key.hpp`'s
  `nextElementKey`/`prevElementKey` - ordinary mixed-radix increment/decrement, generic across every
  codec).
- **`MatchPair` (Algorithm 2, line 8)**: the paper prints `GetLNode(currNode, ...)`; the surrounding
  prose and Algorithm 1's own identical two-step pattern both point to `GetLNode(iRNode, ...)`
  being correct instead - implemented that way.
- **`DeletePredicate` (Algorithm 3, line 19)**: the paper prints `if lNode.predCounter = 0`, an
  undefined variable - clearly meant to be `startNode`, the variable decremented on the previous
  line.
- **A real, deeper gap in both `PartitionLeafNodeLeft` and `PartitionLeafNodeEqual`**: neither
  function's literal pseudocode updates any node other than the one it's directly operating on when
  splitting a leaf - but `GetLNode`'s own search (invoked by an insertion at some OTHER, unrelated
  value) can permanently wire an already-existing node's `.l` link directly to a leaf that a LATER,
  completely unrelated insertion then splits, leaving that reference stale. Found in two stages:
  first by hand-tracing Section 4.4's own worked example (a `.e` self-alias on the SAME node going
  stale), then - after that fix still left a subtler case unhandled - by a randomized property test
  that found a second instance involving a WHOLLY UNRELATED node's `.l`, wired up by its own earlier
  insertion. Fixed generally, not case-by-case: every `LeafNode` tracks which `InnerNode`s currently
  point to it via `.l` (`l_refs`), so every split can correctly redirect every such reference to the
  new "rightward" piece - see `ps_tree.hpp`'s `setLeafL`/`redirectLeafLRefs` and file-level comment
  #3 for the full reasoning, including why every referrer is guaranteed to need the redirect (not
  just some of them).
- **Space merging is deferred**: the paper describes `MergeSpaces` (combining adjacent leaves that
  end up with equal predicate counters after a deletion) only as prose with a worked example -
  no pseudocode is given anywhere. `DeletePredicate` here does the well-specified part (decrementing
  counters) and leaves both merging and freeing zero-counter leaves as follow-up work - skipping
  them doesn't break `MatchPair`'s correctness, only forgoes a memory-compaction opportunity.
  (Historical note: this whole leaf-chain design, `MergeSpaces` included, is superseded by the
  canonical-ancestor-marker redesign above - there is no leaf chain or "adjacent leaves" concept
  left to merge. The live equivalent of this deferred item - freeing zero-`predCounter` buckets
  and pruning now-empty `InnerNode`s in the current bucket model - is fixed; see `PSTree::reclaim()`
  above, not this historical section.)

### PSTDynamic (Phase 2) - see `pst_dynamic.hpp`'s own file-level comment for full detail

- **Match-path layout.** An event's dimension signature is a plain 64-bit word (widths past 64
  bits would need ~2^62 subscriptions on one leaf; a general path remains), so nothing is zeroed
  per event - the old two-entry `std::optional<DimSig>` cache was 160 bytes of `rep stos` on every
  match. A dimension with no placed subscription is skipped by a count, not by reading its tree's
  root. Tree nodes hold their children and ge/le markers in `FlatDigitMap`s (sorted, contiguous,
  first two entries inline) instead of `std::map`s. The candidate list keeps each group's entries
  as a span and prefetches them while scanning: where those vectors sit on the heap decides
  whether the walk misses, and without the prefetch the node-layout change alone cost ~5% at high
  fan-out just by moving them. On nats_sidecar's pipeline bench these took +3.8% to +8.0% over the
  previous build, every workload.
- **Flat hash tables for the per-event lookups.** Each tree's equality buckets and each string
  dimension's intern table are probed once per event; both are `FlatHashMap`s
  (`flat_hash_map.hpp`: one slot array, power-of-two size at most half full, each slot's hash
  compared before its key, backward-shift deletion so no tombstones build up) instead of
  `std::unordered_map`s, and strings hash with a wyhash-style short-input hash instead of
  `std::hash`. The two `std::unordered_map`s had been ~21% of worker time with mixed
  subscriptions; on nats_sidecar's pipeline bench this took mixed workloads +3.5% to +10.7% and
  high fan-out +4.4%, with price-only workloads (no equality buckets or strings) at parity.
- **The access predicate is chosen by measured selectivity once events have been seen.** The
  paper's static operator ranking can't tell `price < 2` from `volume >= 1000`, and puts a
  4-valued equality ahead of a range that matches 0.1% of events - yet every subscription in the
  bucket an event reaches costs a full predicate check. PSTDynamic samples every event until 256
  have been (so the first estimates and reselection come after 256 events, not ~15,600), then one
  event in 61 per matching thread into a per-attribute ring of the last 1024 values, and estimates each
  predicate's match fraction (presence times the share of sampled values that satisfy it) from a
  sorted snapshot. Subscription literals can't stand in for the data: alert thresholds cluster at
  the tails. Once 256 events are sampled, `insertSubscription()` picks the predicate with the
  lowest estimate (exact ties - typically "no sample matched either" - fall back to the static
  ranking), and `reselectAccessPredicates()` moves already-stored subscriptions whose estimate
  improves by more than 20%. `reselectDue()` says when another pass is worthwhile (after 256
  sampled events, then each doubling, at least every 65,536). The caller runs it as a writer;
  `setStatsSampleInterval(0)` turns sampling off. On nats_sidecar's mixed-subscription pipeline
  bench this took matching from ~1.7 us to ~0.2 us per event.
- **Dimension signatures cover every dimension a subscription has a predicate on, including the
  access predicate's own dimension** - confirmed directly from Fig. 3's own worked example (S1/S2
  have predicates on `{attr1,attr2}`, signature `"110"`; not just the "other" dimension). The
  paper gives no pseudocode for the Bloom filter itself; this implementation uses standard
  Kirsch-Mitzenmacher double hashing and is verified against the worked example at the semantic
  level (which subscriptions land in the same vs. different groups), not by trying to reproduce
  its specific, hash-function-dependent bit strings.
- **Grow/shrink uses two deliberately-separated threshold functions, not the paper's one
  `thresholds[DimSigLen]` array reused for both directions** - reusing one array for both the grow
  check (`Algorithm 4`) and the shrink check (`Algorithm 6`, evaluated at whatever length growth
  just changed it to) risks immediate thrashing unless the thresholds happen to already have
  hysteresis built in, which the paper never specifies. This implementation grows at
  `capacity(len)` and only shrinks once **below** `capacity(len)/4`, giving real hysteresis by
  construction.
- **A real architectural gap found by the randomized stress test, not a hand-traced example this
  time**: PSTDynamic needs to attach its own per-leaf metadata (which subscriptions are grouped
  there) to PS-Tree leaves - but a leaf's identity isn't stable, the same way `predCounter` already
  isn't: a *later, wholly unrelated* subscription's insertion can split a leaf that an *earlier*
  subscription is already grouped under, and nothing propagated that grouping to the new piece.
  Fixed by extending `ps_tree.hpp` itself with a generic, opaque `LeafNode::userData` slot plus
  clone/destroy hooks supplied to `PSTree`'s constructor - `copyLeafNode()` clones `userData`
  exactly when it clones `predCounter`, so whatever PSTDynamic attaches automatically follows
  every split the same way the counter does. This keeps PS-Tree itself fully generic (it never
  interprets what's attached) while making the upper layer's metadata correctly survive a leaf
  split it has no way to observe directly.
- **`kElemOf`'s literal value list is deduplicated by encoded key before building tree
  predicates** - a repeated literal (e.g. `['ee','ee']`) would otherwise insert `kEq(V)` twice,
  returning the same leaf twice in the affected-leaf union and double-counting the subscription in
  its own group. Also caught by the randomized stress test (its random generator can produce
  duplicate literals), not anticipated in advance.
- **`kNe`/`kNotElemOf`, if selected as the (least-bad available) access predicate**, have no
  representable contiguous PS-Tree range at all - handled by inserting `>=` the dimension's
  minimum representable value, i.e. "matches every leaf": correct (never a false negative) but
  forgoes pruning, exactly the outcome Section 2.3's own selectivity ranking anticipates for these
  operators.
- **`list_valued` attributes are not supported** (nats_sidecar's `string_list`/`integer_list`) -
  the paper's model has no analog (an event attribute is always a single value, never a list) -
  real follow-up work for the `nats_sidecar` integration phase, not assumed solved.
- **`kIsNull`/`kIsNotNull` are not part of the paper's model at all** - added for a real caller's
  need (nats_sidecar's own "attribute is/is not present" predicates), evaluated on ABSENCE rather
  than a value comparison. `kIsNull` can never be a POSITIVE access predicate PLACED IN a
  dimension's tree - there is structurally no way to index "this dimension was absent", since
  `MatchEvent` only ever consults a dimension's tree for events that DO have it. A subscription
  whose every predicate is `kIsNull` (e.g. a bare `"discount is null"`) is still fully supported,
  though: `InsertSubscription` detects that shape and routes it to a small side-list instead,
  keyed by one of the subscription's own attributes and checked directly against whichever event
  attributes are absent - see `PSTDynamic::nullOnlySubsByTriggerAttr_` and
  `walkNullOnlySubscriptions` in `pst_dynamic.hpp`. Every predicate's attribute must be a schema dimension: `insertSubscription` rejects one
  that isn't (up front, before touching any state), because `matchEvent` drops event attributes
  outside the schema when it builds its indexed lookup array - a non-access predicate on one would
  be evaluated against "absent" even when the event carries it (a false match for `is null`, a
  false negative for everything else). This was only checked for the access predicate before. `kIsNotNull` CAN be indexed normally (falls
  back to "matches every leaf", which is exactly correct here, not just safe - see the code
  comment). A real, subtle bug found by extending the tests for this: a subscription's dimension
  signature must EXCLUDE any dimension used only via `kIsNull` - the signature's whole pruning
  contract assumes "this subscription needs dimension D" means "D must be present", which is
  backwards for `kIsNull` and would incorrectly prune out the exact events it's meant to match.

## Building

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Debug
cmake --build build
ctest --test-dir build --output-on-failure
```

Sanitizer build (ASan + UBSan, mirroring be-tree's own CI setup):

```bash
cmake -S . -B build-asan -G Ninja -DCMAKE_BUILD_TYPE=Debug \
  "-DCMAKE_CXX_FLAGS=-fsanitize=address,undefined -fno-omit-frame-pointer" \
  "-DCMAKE_EXE_LINKER_FLAGS=-fsanitize=address,undefined"
cmake --build build-asan
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \
  ctest --test-dir build-asan --output-on-failure
```

## TODO

- [x] PS-Tree core (`InsertPredicate`/`MatchPoint`/`DeletePredicate`), strict `>`/`<`, domain-edge
      cases, randomized stress testing.
- [x] Canonical-ancestor-marker redesign for range operators, fixing the O(leaf-count) wide-range
      insertion cost found via `nats_sidecar`'s benchmark - see the dedicated section above.
- [x] PSTDynamic (Algorithms 4-6): access-predicate selection, dimension-signature (Bloom filter)
      grouping, `InsertSubscription`/`MatchEvent`/`DeleteSubscription`, own predicate evaluator.
- [x] `nats_sidecar` integration as a third pluggable matching engine (`engine: pstree`) - see
      `mrayva/nats_sidecar`'s own README.md/`src/pstree_dialect.hpp` for the DNF-conversion layer
      that bridges PSTDynamic's pure-conjunction model to nats_sidecar's full AND/OR/NOT grammar.
      `list_valued` attribute support (below) stayed unaddressed by design - the integration
      instead rejects any expression referencing one at subscribe time, a real limitation not an
      omission (see nats_sidecar's own README for the full list, including `is null` alone as an
      unindexable access predicate).
- [ ] `list_valued` attribute support (nats_sidecar's `string_list`/`integer_list` - no direct
      analog in the paper's single-attribute-value-pair model) - not pursued; nats_sidecar's
      integration rejects these at subscribe time instead (see above).
- [ ] PSTParallel (Algorithm 7) - evaluated and deliberately not pursued for `nats_sidecar`; see
      "PSTParallel (Algorithm 7): why it is not implemented" above for the reasoning and the
      conditions under which to revisit.
- [ ] Zero-counter bucket reclamation (deferred, see the redesign section above for why eager
      freeing on decrement is unsafe as-is) - not a correctness requirement, but real memory growth
      under long-running insert/delete churn.
- [ ] `boundedMarkers`' linear scan (BETWEEN only) has no asymptotic guarantee - tracked residual
      debt, not currently reachable from `nats_sidecar`'s dialect layer (see the redesign section).
