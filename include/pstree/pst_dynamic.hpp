#pragma once

// PSTDynamic (paper Section 5, Algorithms 4-6, pages 16-19): the actual matching engine
// built on PS-Tree. One PS-Tree per dimension; each subscription's highest-selectivity
// predicate (its "access predicate") is inserted into that dimension's tree; subscriptions
// sharing a leaf are grouped by a Bloom-filter "dimension signature" over every dimension
// they have a predicate on (confirmed via Fig. 3's own worked example - the signature
// covers the access predicate's own dimension too, not just the "other" ones), pruning most
// candidates at the group level before the final per-subscription Match() (predicate.hpp).
//
// Deliberate design decisions the paper leaves unspecified (see also dim_sig.hpp's own
// comment for the Bloom filter itself):
//   - SelectAccPred uses the paper's own static selectivity ranking (Section 2.3:
//     "{=} > {in} > {in} > {<,<=,>,>=} > {!in} > {!=}" - i.e. kEq > kElemOf > kBetween >
//     {kLt,kLe,kGt,kGe} > kNotElemOf > kNe) as the primary key. Verified against Fig. 3's own
//     6 subscriptions: this ranking alone picks exactly the access predicates the paper
//     states it does for every one of them (see test_pst_dynamic.cpp) - none of Fig. 3's
//     subscriptions have two same-tier predicates, so the tie-break below is never consulted
//     there.
//   - Within the same tier, kElemOf/kNotElemOf break ties by real-world SELECTIVITY, not raw
//     value-list width: `vals.size() / observedValues.size()` for the predicate's own
//     dimension (see DimensionIndex::observedValues), smaller wins. A real, measured bug in
//     the paper's own literal "narrower list wins" heuristic: it conflates "few literals" with
//     "selective," which only holds when every candidate dimension has a similarly-sized real
//     domain. A subscription like `exchange in (1-4 values)` (a 19-value real domain) vs.
//     `symbol in (8-128 values)` (a ~12,000-value real domain) in the SAME subscription always
//     picked `exchange` under the old raw-width rule - indexing on a 19-value domain gives
//     almost no partitioning once subscription counts reach into the thousands, since nearly
//     every subscription becomes a per-event candidate regardless of which exchange value the
//     event carries. Normalizing by each dimension's own observed cardinality picks `symbol`
//     instead once enough data has been seen, since it covers a far smaller FRACTION of its
//     own (much larger) domain - measured on a real downstream benchmark
//     (nats_sidecar's K=4000-32000 exchange/symbol set-membership benchmark) at 70-135x
//     higher search throughput. `kBetween`'s own numeric-range width tie-break is untouched -
//     no comparable bug found there, not touched.
//   - Across tiers, one exception to the static ranking: kEq/kElemOf on a dimension whose
//     observed values are few enough that the literal(s) cover at least half of them (after
//     at least 16 predicates referenced it) rank just below kBetween, above the one-sided
//     ranges - see detail::isWeakEquality for the measured case (a two-valued `side`
//     attribute) and why the evidence threshold is needed.
//   - Because of the above, SelectAccPred is NO LONGER a pure, time-invariant function of the
//     subscription alone - `observedValues` grows as more subscriptions are inserted, so the
//     SAME subscription could select a different access predicate depending on insertion
//     order. This is fine for correctness (which predicate ends up "the" access predicate is
//     an internal indexing choice, not an observable one) but breaks the OLD invariant this
//     comment used to state ("DeleteSubscription must reselect the identical access predicate
//     InsertSubscription chose" via a second, later call to the same pure function) - fixed by
//     no longer recomputing at delete time at all: the selected index is computed once, at
//     insert time, and stored alongside the subscription (see `subscriptions_`'s value type)
//     for DeleteSubscription to read back directly.
//   - grow/shrinkThreshold: the paper's own Algorithm 4/6 pseudocode reuses ONE
//     `thresholds[DimSigLen]` array for BOTH the grow check (Algorithm 4, line 8:
//     `subNum >= thresholds[DimSigLen]`) and the shrink check (Algorithm 6, line 8:
//     `subNum <= thresholds[DimSigLen]`, evaluated at whatever DimSigLen currently IS,
//     which just became DimSigLen+1 if growth JUST happened) - reusing the exact same array
//     this way risks immediate thrashing (grow, then the very next delete immediately
//     shrinks back) unless the thresholds happen to be spaced with real hysteresis, which
//     the paper never specifies. This implementation uses two deliberately-separated
//     functions instead (grow at capacity(len), shrink only once BELOW capacity(len)/4),
//     giving genuine hysteresis by construction.
//   - kNe/kNotElemOf, if selected as the (least-bad available) access predicate, have no
//     representable contiguous PS-Tree range at all (this is Section 2.3's own stated
//     reason they rank lowest) - handled by inserting `>= <the dimension's minimum
//     representable value>`, i.e. "matches every leaf", correct (never a false negative)
//     but forgoes any pruning for that subscription - exactly the outcome the paper's own
//     selectivity reasoning anticipates for these operators, just made concrete instead of
//     left unhandled.
//   - kElemOf, if selected, has no single contiguous range either - inserted as one kEq per
//     literal value (a "disjunction of equalities"), all pointing at the same subscription;
//     DeleteSubscription mirrors this exactly (same per-value decomposition, so every
//     insert-side leaf is correctly found and decremented).
//
// list_valued attributes (nats_sidecar's string_list/integer_list) are NOT supported here -
// the paper's own model has no analog (an event attribute is always a single value, not a
// list) - flagged in the repo README as follow-up work, not assumed solved.

#include <algorithm>
#include <array>
#include <atomic>
#include <optional>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "pstree/dim_sig.hpp"
#include "pstree/flat_hash_map.hpp"
#include "pstree/order_key.hpp"
#include "pstree/predicate.hpp"
#include "pstree/ps_tree.hpp"

namespace pstree {

enum class ValueType { kBoolean, kInteger, kFloat, kString, kDecimal };

// String interning for PS-Tree indexing: this project's shared expression grammar (confirmed by
// reading be-tree's own parser.y directly - num_comp_value, the value type behind </<=/>/>=, is
// integer/float only, with no string alternative anywhere in the grammar) can NEVER produce an
// ordering predicate (kLt/kLe/kGt/kGe/kBetween) against a string-typed attribute - only
// kEq/kNe/kElemOf/kNotElemOf ever reach a string dimension. PS-Tree's per-dimension element
// encoding only needs to be ORDER-PRESERVING to support ordering predicates correctly; for
// equality/set-membership alone, any stable, collision-free (injective) mapping works. That's
// exactly what this table provides - real strings get interned to small int64_t ids, then flow
// through the existing Int64Codec (16 elements) instead of StringCodec (up to stringMaxLen
// elements, 32 in nats_sidecar's own configured usage) - the same mechanism already measured to
// explain most of pstree's own string-vs-integer matching-cost gap (nats_sidecar's
// diag_int_attrs.cpp/perf_search_loop experiment), now paid once per with_string()-equivalent
// event-population call instead of once per PS-Tree comparison, matching how a-tree's own
// strings.rs::StringTable already works.
//
// internForInsert/lookupForSearch are deliberately separate, not one function with a bool flag
// (this codebase's own convention - see e.g. applyLowLevel's `insert` bool being the one
// exception, kept only because it mirrors PSTree's own insert/delete pairing): a predicate's own
// literal value DEFINES the domain (an unseen literal must get a fresh id), while an event's
// live attribute value must NEVER be allowed to allocate one (a value no subscription ever
// referenced has to compare unequal to every real interned id, not silently collide with
// whatever id happens to be allocated next) - returning kSentinel on a lookup miss guarantees
// that, mirroring a-tree's own StringTable::get() (miss) vs get_or_update() (insert) split.
//
// Both are called from exactly two places, each ONCE per (subscription | event), not per
// comparison - PSTDynamic::insertSubscription interns every string-typed predicate value of a
// subscription up front (not just its chosen access predicate's - see that function's own
// comment for why this matters for predicate.hpp's own full-verification path, not just this
// file's PS-Tree indexing) and stores the ALREADY-INTERNED subscription; PSTDynamic::matchEvent
// interns every string-typed event attribute value up front and uses that interned copy for
// both the PS-Tree lookup below AND predicate.hpp's matchSubscription() full-verification call.
// Because of this, `encodeValue` below (used by both PS-Tree indexing and, indirectly by never
// needing special-casing, predicate.hpp's own comparisons - see that file for why it needs NO
// changes at all) always sees an already-interned std::int64_t for a kString dimension by the
// time it's called - never a raw std::string.
class StringInternTable {
public:
    // The smallest possible int64_t - matches minKeyFor's own existing "smallest representable
    // key" convention for kInteger, and can never collide with a real id (ids are allocated
    // starting at 0, monotonically increasing - see internForInsert).
    static constexpr std::int64_t kSentinel = std::numeric_limits<std::int64_t>::min();

    // Takes one reference on `s` (allocating an id on first use); each call must be paired with
    // one release() of the returned id - PSTDynamic does this per predicate value of every
    // stored subscription, so a string stays interned exactly as long as some stored
    // subscription references it.
    std::int64_t internForInsert(std::string_view s) {
        if (Entry* e = ids_.find(s)) {
            ++e->refs;
            return e->id;
        }
        const std::int64_t id = nextId_;
        byId_.emplace(id, std::string(s)); // first: if this throws, nothing has changed
        try {
            *ids_.tryEmplace(s).first = Entry{id, 1};
        } catch (...) {
            byId_.erase(id);
            throw;
        }
        ++nextId_;
        return id;
    }

    // Drops one reference; the string is forgotten once none remain. Its id is never handed out
    // again (ids come from a counter, not the table size), so an id some caller still holds
    // can never come to mean a different string - it simply matches nothing.
    void release(std::int64_t id) {
        auto byIt = byId_.find(id);
        if (byIt == byId_.end()) {
            throw std::logic_error("pstree: releasing an unknown interned string id - insert/delete bookkeeping bug");
        }
        Entry* e = ids_.find(byIt->second);
        if (e == nullptr) {
            throw std::logic_error("pstree: interned string id without its string - bookkeeping bug");
        }
        if (--e->refs == 0) {
            ids_.erase(byIt->second);
            byId_.erase(byIt);
        }
    }

    std::int64_t lookupForSearch(std::string_view s) const {
        // An empty table (no predicate references this dimension) returns before hashing.
        const Entry* e = ids_.find(s);
        return e != nullptr ? e->id : kSentinel;
    }

    // An event string's id, looked up straight from its bytes: for a caller building an event
    // that puts this std::int64_t in the pair in place of the string itself (see
    // PSTDynamic::stringInternTable()), so the string is never copied into the event. Matches
    // exactly as the string would - scanCandidates() takes the id as already looked up. A
    // string no stored predicate references gets a negative id (real ids are >= 0, so it equals
    // none of them, as kSentinel does) that carries the string's sample key, so measured
    // selectivity still tells such strings apart (sampleKey()). Valid until the next insert or
    // delete on the PSTDynamic owning this table.
    std::int64_t idForEvent(std::string_view s) const noexcept {
        const std::uint64_t h = detail::hashBytes(s.data(), s.size());
        if (const Entry* e = ids_.findHashed(s, h)) return e->id;
        return static_cast<std::int64_t>(sampleKeyOf(h) | kUnreferencedBit);
    }

    // A string's selectivity sample key, from its text or from an idForEvent() id below 0. The
    // same 63 bits either way, so a predicate literal and an event value for the same string
    // always agree.
    static std::uint64_t sampleKeyOf(std::string_view s) noexcept {
        return sampleKeyOf(detail::hashBytes(s.data(), s.size()));
    }
    static std::uint64_t sampleKeyOfUnreferenced(std::int64_t id) noexcept {
        return static_cast<std::uint64_t>(id) & ~kUnreferencedBit;
    }

    // The string interned as `id`, or nullptr if no stored predicate references it.
    const std::string* stringFor(std::int64_t id) const {
        auto it = byId_.find(id);
        return it == byId_.end() ? nullptr : &it->second;
    }

    // Distinct strings currently interned.
    std::size_t size() const noexcept { return ids_.size(); }

private:
    // Table lifetime matches one DimensionIndex's own lifetime (see AttrSchema::stringIntern
    // and PSTDynamic's constructor) - built fresh alongside each from-scratch tree rebuild, never
    // needing cross-rebuild consistency.
    struct Entry {
        std::int64_t id = 0;
        std::size_t refs = 0;
    };
    static constexpr std::uint64_t kUnreferencedBit = std::uint64_t{1} << 63;
    static std::uint64_t sampleKeyOf(std::uint64_t hash) noexcept { return hash >> 1; }
    // string -> id, probed by std::string_view once per event per string attribute
    // (lookupForSearch) - see flat_hash_map.hpp for why it isn't a std::unordered_map.
    FlatHashMap<std::string, Entry, StringBytesHash> ids_;
    // id -> its string, for release() and stringFor(); off the match path. Node-based, so the
    // pointer stringFor() returns stays valid while the string is interned.
    std::unordered_map<std::int64_t, std::string> byId_;
    std::int64_t nextId_ = 0;
};

struct AttrSchema {
    std::string name;
    ValueType type;
    std::size_t stringMaxLen = 64; // unused since string interning replaced StringCodec - kept
                                    // only so any external caller still passing it compiles;
                                    // remove once nats_sidecar's own kPstreeStringMaxLen is
                                    // retired.
    // Lazily allocated by DimensionIndex's constructor for kString attributes - see
    // StringInternTable's own comment. shared_ptr (not a value member) because AttrSchema gets
    // copied in places that must all observe the SAME table for a given dimension, not each get
    // their own.
    std::shared_ptr<StringInternTable> stringIntern;
    // Meaningful only when type == kDecimal: the ONE canonical scale every Int256 Value reaching
    // this dimension is already rescaled to, by whichever caller constructs it (event population,
    // or literal promotion in nats_sidecar's own dialect translation) - never carried per-value
    // (see int256.hpp's own comment for the size-budget reason). If two source columns feeding
    // this same logical attribute declare different scales, the caller must pick one canonical
    // scale wide enough for both and rescale every value up to it before it ever becomes a
    // pstree::Value - pstree's own comparison/encoding code never rescales and never sees a scale
    // at all, exactly like kInteger today.
    std::int32_t decimalScale = 0;
};

namespace detail {

inline KeyShape shapeFor(const AttrSchema& schema) {
    switch (schema.type) {
        case ValueType::kBoolean: return BoolCodec::shape();
        case ValueType::kInteger: return Int64Codec::shape();
        case ValueType::kFloat: return DoubleCodec::shape();
        case ValueType::kString: return Int64Codec::shape(); // interned id, see StringInternTable
        case ValueType::kDecimal: return Int256Codec::shape();
    }
    throw std::logic_error("pstree: unreachable ValueType in shapeFor");
}

// Encodes an already-processed Value into its ElementKey. For kString, `v` MUST already hold
// the interned std::int64_t id (see this file's own top comment for exactly where that
// interning happens - insertSubscription/matchEvent, never here) - this function itself no
// longer knows or cares whether a dimension is "logically" a string; once interned, kString and
// kInteger are representationally identical, sharing Int64Codec. For kDecimal, `v` MUST already
// hold an Int256 rescaled to schema.decimalScale (see AttrSchema::decimalScale's own comment) -
// this function doesn't rescale, it only encodes.
//
// Always inlined, with the Int64/Double encoders it calls: it runs once per event per walked
// dimension, and whether GCC inlined it on its own flipped with unrelated edits to
// scanCandidates() - out of line it cost ~8% of match time on the sidecar's msgpack bench
// (avg_match 0.039 -> 0.043 us); forcing only this level moved the call to DoubleCodec::encode.
PSTREE_ALWAYS_INLINE ElementKey encodeValue(const Value& v, const AttrSchema& schema) {
    switch (schema.type) {
        case ValueType::kBoolean: return BoolCodec::encode(std::get<bool>(v));
        case ValueType::kInteger:
        case ValueType::kString:
            return Int64Codec::encode(std::get<std::int64_t>(v));
        case ValueType::kFloat: return DoubleCodec::encode(std::get<double>(v));
        case ValueType::kDecimal: return Int256Codec::encode(std::get<Int256>(v));
    }
    throw std::logic_error("pstree: unreachable ValueType in encodeValue");
}

// Used for the kNe/kNotElemOf "matches every leaf" fallback (see file-level comment). A
// codec-level constant (the smallest representable key in the dimension's own keyspace), not
// tied to any real value - kString now shares kInteger's own int64_t keyspace (see
// StringInternTable), so it shares this same fallback with no string-specific logic needed.
inline ElementKey minKeyFor(const AttrSchema& schema) {
    switch (schema.type) {
        case ValueType::kBoolean: return BoolCodec::encode(false);
        case ValueType::kInteger:
        case ValueType::kString:
            return Int64Codec::encode(std::numeric_limits<std::int64_t>::min());
        case ValueType::kFloat: return DoubleCodec::encode(-std::numeric_limits<double>::infinity());
        case ValueType::kDecimal: {
            // All-zero-bits two's-complement minimum representable Int256 (limb[3]'s top bit
            // set, every other bit 0) - the same "smallest bit pattern the codec's own sign-flip
            // trick can produce" convention Int64Codec's own minKeyFor entry already relies on.
            Int256 minVal;
            minVal.limb = {0, 0, 0, std::uint64_t{1} << 63};
            return Int256Codec::encode(minVal);
        }
    }
    throw std::logic_error("pstree: unreachable ValueType in minKeyFor");
}

inline int opRank(CmpOp op) {
    switch (op) {
        case CmpOp::kEq: return 0;
        case CmpOp::kElemOf: return 1;
        case CmpOp::kBetween: return 2;
        case CmpOp::kLt:
        case CmpOp::kLe:
        case CmpOp::kGt:
        case CmpOp::kGe: return 3;
        case CmpOp::kNotElemOf: return 4;
        case CmpOp::kNe:
        case CmpOp::kIsNotNull: return 5; // same "matches everything" fallback tier as kNe
        case CmpOp::kIsNull: return 6;    // worse than kNe: has no PS-Tree range at all (see
                                          // buildLowLevel's own kIsNull case) - never wins this
                                          // ranking unless it's the only predicate present, in
                                          // which case insertSubscription routes around this
                                          // ranking entirely (see its own comment)
    }
    return 6;
}

// True iff, when `op` is the CHOSEN access predicate, PSTree::matchPoint() reaching this
// subscription's bucket is an EXACT proof of the predicate's own condition - i.e. it's safe for
// MatchEvent's hot loop to skip re-verifying it via matchSubscriptionIndexedSkippingAccessPredicate
// (predicate.hpp). Matches buildLowLevel's own switch exactly (pst_dynamic.hpp, further down):
// kLt/kLe/kEq/kGt/kGe/kBetween/kElemOf all insert a real, value-specific Op::kEq/kGe/kLe/kIn
// predicate there - reaching the resulting bucket genuinely proves the condition. kNe/kNotElemOf/
// kIsNotNull instead insert a "matches every leaf" catch-all (Op::kGe from the domain minimum -
// see buildLowLevel's own comment on those three cases), since a negation has no indexable narrow
// region at all: reaching that bucket proves nothing but "this dimension is present," and the
// real condition is ONLY ever checked by the full re-verification - skipping it for these three
// would silently turn "not X" into "matches everything," a real, caught regression
// (test_pst_dynamic.cpp's own kNotElemOf/kNe cases) during this function's own development.
// kIsNull can never be the chosen access predicate at all (selectAccPredIndex/insertSubscription
// reject it) - included here only so the switch stays exhaustive, never actually reached this way.
inline bool accessPredicateProvenExactlyByTreeMembership(CmpOp op) {
    switch (op) {
        case CmpOp::kEq:
        case CmpOp::kElemOf:
        case CmpOp::kBetween:
        case CmpOp::kLt:
        case CmpOp::kLe:
        case CmpOp::kGt:
        case CmpOp::kGe:
            return true;
        case CmpOp::kNotElemOf:
        case CmpOp::kNe:
        case CmpOp::kIsNotNull:
        case CmpOp::kIsNull:
            return false;
    }
    return false;
}

// Smaller = more selective. Only meaningful within the same rank tier (Section 2.3: "When
// the operators have the same values, we consider predicates with wider value sets to have
// lower selectivity"). Operators with no natural width always return 0 (a tie, falling
// through to subscription order).
//
// kElemOf/kNotElemOf's own case is normalized by `domainCardinality` - the number of DISTINCT
// values ever observed for this predicate's dimension, across every subscription inserted so
// far (see DimensionIndex::observedValues, fed by PSTDynamic::insertSubscription; the caller,
// PSTDynamic::selectAccPredIndex, looks this up and passes it in - kept out of this function
// so it stays a plain, dependency-free comparison helper). A real, measured bug in the
// paper's own literal "narrower list wins" rule: raw list width alone conflates "few
// literals" with "selective," which only holds when every candidate dimension has a
// similarly-sized real domain - see pst_dynamic.hpp's own file-level comment for the exact
// scenario (a low-cardinality dimension's narrow list always "winning" over a
// high-cardinality dimension's wider one, even though indexing on the low-cardinality one
// gives almost no partitioning at scale) and the measured fix (70-135x higher search
// throughput on a real downstream benchmark once corrected). `domainCardinality` is ignored
// for every other operator, including kBetween's own separate numeric-range width tie-break.
// Equality on a low-cardinality dimension is a poor access predicate despite ranking first:
// `side = "B"` on a two-valued `side` puts every such subscription in one of two buckets, so
// every event with that value makes ALL of them candidates for the full check - measured at
// ~6.5us/event on a 3000-subscription mixed workload where `price between ... and side = ...`
// subscriptions all indexed on `side`. kEq/kElemOf count as weak once the literal(s) cover at
// least kWeakEqualityFraction of the dimension's observed values - but only after at least
// kMinRefsForCardinality predicates have referenced the dimension, since the first few
// subscriptions on ANY dimension (even `symbol`, ~12,000 values) see a tiny observed
// cardinality, and the access predicate chosen at insert time is never revisited.
// selectAccPredIndex ranks a weak equality just after kBetween: a two-sided range is usually
// narrow, while a one-sided range (`price > 10`) can match nearly every event, so weak
// equality still beats those. Only which predicate gets indexed changes - never what matches.
inline constexpr double kWeakEqualityFraction = 0.5;
inline constexpr std::size_t kMinRefsForCardinality = 16;

inline bool isWeakEquality(const SubPredicate& p, std::size_t domainCardinality,
                           std::size_t predicateRefs) {
    if (p.op != CmpOp::kEq && p.op != CmpOp::kElemOf) return false;
    if (predicateRefs < kMinRefsForCardinality || domainCardinality == 0) return false;
    return static_cast<double>(p.vals.size()) / static_cast<double>(domainCardinality) >=
           kWeakEqualityFraction;
}

inline double widthTieBreak(const SubPredicate& p, std::size_t domainCardinality) {
    switch (p.op) {
        case CmpOp::kBetween:
            if (p.vals.size() == 2 && std::holds_alternative<std::int64_t>(p.vals[0]) &&
                std::holds_alternative<std::int64_t>(p.vals[1])) {
                return static_cast<double>(std::get<std::int64_t>(p.vals[1]) - std::get<std::int64_t>(p.vals[0]));
            }
            if (p.vals.size() == 2 && std::holds_alternative<double>(p.vals[0]) &&
                std::holds_alternative<double>(p.vals[1])) {
                return std::get<double>(p.vals[1]) - std::get<double>(p.vals[0]);
            }
            return 0.0;
        case CmpOp::kElemOf:
        case CmpOp::kNotElemOf:
            return static_cast<double>(p.vals.size()) /
                   static_cast<double>(std::max<std::size_t>(domainCardinality, 1));
        default:
            return 0.0;
    }
}

constexpr std::size_t kInitialDimSigLen = 4;

inline std::size_t growThreshold(std::size_t dimSigLen) {
    return std::size_t{4} << (dimSigLen - kInitialDimSigLen);
}
inline std::size_t shrinkThreshold(std::size_t dimSigLen) {
    return growThreshold(dimSigLen) / 4;
}

// Dimensions to hash into a subscription's dimension signature - every predicate's
// dimension EXCEPT kIsNull's. The signature's whole pruning contract (Algorithm 5, line 8:
// skip a group unless its signature's dimensions are all present in the event) assumes
// "this subscription needs dimension D" means "D must be PRESENT in the event to possibly
// match" - true for every real operator, but backwards for kIsNull, which is satisfied
// exactly when its dimension is ABSENT. Including a kIsNull dimension in the signature
// would make the pruning incorrectly reject the exact events kIsNull is meant to match
// (found by test_pst_dynamic.cpp/test_pst_dynamic_stress.cpp, not anticipated when kIsNull
// was first added). Omitting it only makes the signature LESS specific (more candidates
// pass the group-level prune), which is always safe - the final matchSubscription() call
// still re-verifies kIsNull correctly regardless. kIsNotNull is NOT excluded: it genuinely
// does require its dimension present, matching the signature's normal assumption.
inline std::vector<std::string> dimSigDimensions(const Subscription& sub) {
    std::vector<std::string> dims;
    dims.reserve(sub.predicates.size());
    for (auto& p : sub.predicates) {
        if (p.op != CmpOp::kIsNull) dims.push_back(p.attr);
    }
    return dims;
}

} // namespace detail

// selectAccPredIndex (Section 2.3's static heuristic, plus the observed-cardinality
// correction described in the file-level comment) lives as a private member function of
// PSTDynamic, not a free function here - it needs `dimensions_` to look up each candidate
// predicate's observed cardinality, which a free function in this position can't reach
// (DimensionIndex is a private nested type). See PSTDynamic::selectAccPredIndex below.

class PSTDynamic {
public:
    // Generous, fixed upper bound on schema size. Two independent things depend on it fitting
    // in a small range: matchEvent() builds its per-call `indexed` lookup array (see that
    // function's own comment) on the stack instead of via a heap allocation, and
    // SubPredicate::attrIndex (predicate.hpp) is a uint8_t, not a size_t, specifically so
    // adding it didn't grow SubPredicate's own size at all (see that field's own comment for
    // why that mattered - a real, measured throughput regression, isolated by testing the
    // heap-vs-stack array question SEPARATELY from the struct-size question: switching
    // matchEvent's `indexed` from std::vector to this fixed std::array did NOT recover the
    // regression on its own, but shrinking attrIndex from size_t to uint8_t did - the array
    // itself was kept anyway, since avoiding a per-event heap allocation is a real
    // improvement even though it wasn't the confirmed cause here). Enforced once, at
    // construction (below) - every real schema this project uses (2-10 attributes) sits far
    // under this bound; raise it (and attrIndex's own type, if it would no longer fit a
    // uint8_t) if a future one ever needs more.
    static constexpr std::size_t kMaxSchemaAttrs = 32;

    explicit PSTDynamic(std::vector<AttrSchema> schema) {
        if (schema.size() > kMaxSchemaAttrs) {
            throw std::invalid_argument(
                "pstree: schema has " + std::to_string(schema.size()) +
                " attributes, more than kMaxSchemaAttrs (" + std::to_string(kMaxSchemaAttrs) +
                ") - raise the bound in pst_dynamic.hpp if a real schema ever needs that many");
        }
        for (std::size_t i = 0; i < schema.size(); ++i) {
            AttrSchema& s = schema[i];
            std::string name = s.name;
            if (s.type == ValueType::kString && !s.stringIntern) {
                s.stringIntern = std::make_shared<StringInternTable>();
            }
            auto [it, inserted] = dimensions_.try_emplace(name, std::move(s), i);
            it->second.nameHash = DimSig::hashDim(it->first);
        }
        // Ordinal -> dimension, for the match path's schema-order walk (scanCandidates). Filled
        // after every emplace: unordered_map never moves its elements, so these stay valid.
        dimsByIndex_.assign(dimensions_.size(), nullptr);
        for (const auto& [name, dim] : dimensions_) dimsByIndex_[dim.index] = &dim;
    }

    // Section 2.3's static heuristic (operator-tier ranking), plus an observed-cardinality
    // correction within the kElemOf/kNotElemOf tier - see the file-level comment for the full
    // rationale and the measured real-world win. Public (not just an internal implementation
    // detail of InsertSubscription): side-effect-free given a subscription, and useful on its
    // own for a caller wanting to know which predicate would be chosen (e.g. testing - see
    // test_pst_dynamic.cpp's own Fig. 3 reproduction - or diagnostics/tuning).
    //
    // No longer a pure, time-invariant function of the subscription alone: `observedValues`
    // (below) changes as more subscriptions are inserted, so calling this twice for the same
    // subscription at two different points in time could return different answers. Called
    // EXACTLY ONCE per subscription by InsertSubscription itself - the result is stored in
    // StoredSubscription::accIdx and read back directly by DeleteSubscription, never
    // recomputed - so this method being callable repeatedly (e.g. from a test) never risks
    // insert/delete disagreeing about which predicate a given subscription actually used.
    std::size_t selectAccPredIndex(const Subscription& sub) const {
        if (sub.predicates.empty()) {
            throw std::invalid_argument("pstree: subscription " + std::to_string(sub.id) + " has no predicates");
        }
        auto cardinalityFor = [&](const SubPredicate& p) -> std::size_t {
            auto it = dimensions_.find(p.attr);
            return it == dimensions_.end() ? 0 : it->second.observedValues.size();
        };
        // opRank, except a weak equality (detail::isWeakEquality) ranks between kBetween (2)
        // and the one-sided ranges (3).
        auto rankOf = [&](const SubPredicate& p) -> double {
            auto it = dimensions_.find(p.attr);
            if (it != dimensions_.end() &&
                detail::isWeakEquality(p, it->second.observedValues.size(), it->second.predicateRefs)) {
                return 2.5;
            }
            return static_cast<double>(detail::opRank(p.op));
        };
        auto staticBetter = [&](std::size_t i, std::size_t best) {
            double rankBest = rankOf(sub.predicates[best]);
            double rankI = rankOf(sub.predicates[i]);
            return rankI < rankBest ||
                (rankI == rankBest &&
                 detail::widthTieBreak(sub.predicates[i], cardinalityFor(sub.predicates[i])) <
                 detail::widthTieBreak(sub.predicates[best], cardinalityFor(sub.predicates[best])));
        };
        // Measured selectivity first (see estimateMatchFraction): when every indexable
        // predicate has an estimate, index the one the fewest sampled events satisfy - the
        // static ranking can't tell `price < 2` from `volume >= 1000`, or a 4-valued equality
        // from a 0.1% range. Exact ties (typically "no sampled event matched either") fall back
        // to the static ranking, which prefers equality. Any predicate without an estimate
        // (too few sampled events yet, or a decimal dimension) means the static ranking alone.
        std::array<double, 8> estStorage;
        std::vector<double> estHeap;
        double* est = estStorage.data();
        if (sub.predicates.size() > estStorage.size()) {
            estHeap.resize(sub.predicates.size());
            est = estHeap.data();
        }
        bool measured = false;
        for (std::size_t i = 0; i < sub.predicates.size(); ++i) {
            const SubPredicate& p = sub.predicates[i];
            if (p.op == CmpOp::kIsNull) continue; // never an access predicate
            std::optional<double> e = estimateMatchFraction(p);
            if (!e) {
                measured = false;
                break;
            }
            est[i] = *e;
            measured = true;
        }
        std::size_t best = 0;
        if (measured) {
            while (sub.predicates[best].op == CmpOp::kIsNull) ++best; // measured => one exists
            for (std::size_t i = best + 1; i < sub.predicates.size(); ++i) {
                if (sub.predicates[i].op == CmpOp::kIsNull) continue;
                if (est[i] < est[best] || (est[i] == est[best] && staticBetter(i, best))) best = i;
            }
        } else {
            for (std::size_t i = 1; i < sub.predicates.size(); ++i) {
                if (staticBetter(i, best)) best = i;
            }
        }
        // kIsNull ranks worst specifically so it's only ever chosen when nothing else is
        // available (see opRank) - meaning every predicate in `sub` is kIsNull (any other op
        // always outranks it). This function itself still throws in that case: it promises to
        // return an ACCESS predicate index, and "X is null" has no representable PS-Tree range
        // to be one ("X is null" only matches events where X is absent, but MatchEvent never
        // consults X's own dimension tree for such events in the first place - there's no pair
        // to route through). insertSubscription no longer calls this function for that case at
        // all, though - it detects the identical all-kIsNull condition itself, BEFORE this
        // call, and routes those subscriptions to nullOnlySubsByTriggerAttr_'s side-list
        // instead, so a real caller's bare "X is null" subscription is now indexed successfully,
        // not rejected (see insertSubscription's own comment). This throw only still fires for
        // a caller invoking selectAccPredIndex directly (e.g. a test, or diagnostics/tuning code
        // - see this function's own top comment) on a subscription that would hit the same
        // condition.
        if (sub.predicates[best].op == CmpOp::kIsNull) {
            throw std::invalid_argument(
                "pstree: subscription " + std::to_string(sub.id) +
                " cannot be indexed - its best available access predicate is 'is null' on '" +
                sub.predicates[best].attr +
                "', which has no representable PS-Tree range (add at least one other, "
                "indexable predicate to this subscription)");
        }
        // Ordering predicates against a string-typed dimension have no valid meaning under
        // string interning (see StringInternTable's own comment: interned ids are NOT
        // order-preserving w.r.t. the original strings) used to be checked HERE, scoped only to
        // whichever predicate this function chose as the access predicate - too narrow: a
        // subscription's OTHER predicates never reach PS-Tree indexing at all (they're checked
        // via predicate.hpp's full-verification path instead), but string interning now applies
        // to ALL of a subscription's string-typed predicate values (see insertSubscription's own
        // comment for why), so an ordering op on a NON-access string predicate is equally
        // unsupported and needs the identical rejection. Moved to insertSubscription's own
        // interning loop instead, which walks every predicate (not just whichever one this
        // function ends up choosing) and runs even earlier, before any state mutation at all -
        // see that comment for the full rationale. Caught by test_pst_dynamic_stress.cpp's own
        // randomized fuzzing generating exactly this case (a non-access kLt on a string
        // dimension) once this file's random op generator started exercising it.
        return best;
    }

    // ---- Measured selectivity ----
    //
    // The static ranking above cannot see data: it ranks `price < 2` and `volume >= 1000` the
    // same, and puts a 4-valued equality ahead of a range only 0.1% of events satisfy. Every
    // candidate an access-predicate bucket admits costs a full predicate check, so indexing on
    // the predicate the fewest events satisfy is what matters. Thresholds people subscribe with
    // cluster at the tails of the distribution, so subscription literals can't stand in for the
    // data; events are sampled instead.
    //
    // The first kMinSampledEvents events, then one in statsSampleInterval() per matching thread,
    // have each schema attribute value recorded into its dimension's ring of the kStatSamples
    // most recent values (an order-preserving 64-bit key, or a hash for strings). insertSubscription() and
    // reselectAccessPredicates() snapshot the rings (sorted) at most once per
    // kStatsRefreshEvents newly sampled events, and estimateMatchFraction() reads that snapshot.
    // Subscriptions inserted before enough events were seen keep their static choice until a
    // caller runs reselectAccessPredicates() - reselectDue() says when that's worthwhile.
    // Which predicate gets indexed never changes what matches.
    static constexpr std::size_t kStatSamples = 1024;
    static constexpr std::uint64_t kMinSampledEvents = 256;
    static constexpr std::uint64_t kStatsRefreshEvents = 256;
    static constexpr std::uint64_t kMaxReselectGap = 65536;
    // reselectAccessPredicates() moves a subscription only when the new choice's estimate is
    // below this fraction of the current one's, so near-equal predicates don't flip-flop.
    static constexpr double kReselectGain = 0.8;
    // Prime, so it never aliases with a caller's own every-Nth-call sampling (nats_sidecar
    // times one search in 16): with 64, every sampled event would also be a timed one.
    static constexpr std::uint32_t kDefaultStatsSampleInterval = 61;

    // 0 disables sampling: every choice stays on the static ranking. Not thread-safe with
    // concurrent matching; set it before events flow.
    void setStatsSampleInterval(std::uint32_t interval) noexcept {
        statsSampleInterval_ = interval;
        const bool warm = sampledEvents_.n.load(std::memory_order_relaxed) < kMinSampledEvents;
        activeSampleInterval_.store(interval != 0 && warm ? 1 : interval, std::memory_order_relaxed);
    }
    std::uint32_t statsSampleInterval() const noexcept { return statsSampleInterval_; }
    std::uint64_t sampledEventCount() const noexcept { return sampledEvents_.n.load(std::memory_order_relaxed); }

    // Estimated fraction of events whose value reaches `p`'s tree bucket, from the last stats
    // snapshot: the fraction carrying p's attribute times the fraction of sampled values that
    // satisfy p (1 for the operators indexed as "matches every value": !=, not in, is not
    // null). A count of zero counts as half a sample, so a rarely-matching predicate still
    // compares above one on an attribute events never carry. nullopt when there are too few
    // sampled events, for decimal attributes, and for is null (never an access predicate).
    std::optional<double> estimateMatchFraction(const SubPredicate& p) const {
        if (statsSampledEvents_ < kMinSampledEvents || p.op == CmpOp::kIsNull) return std::nullopt;
        const DimensionIndex* dimPtr = nullptr;
        if (p.attrIndex < dimsByIndex_.size()) {
            dimPtr = dimsByIndex_[p.attrIndex];
        } else if (auto it = dimensions_.find(p.attr); it != dimensions_.end()) {
            dimPtr = &it->second;
        }
        if (dimPtr == nullptr || !dimPtr->samples) return std::nullopt;
        const DimensionIndex& dim = *dimPtr;
        const double present = dim.statsPresentFraction;
        const std::vector<std::uint64_t>& s = dim.statsSorted;
        if (s.empty()) return 0.0; // no sampled event carried this attribute
        const auto n = static_cast<double>(s.size());
        auto fraction = [&](std::size_t count) {
            return present * std::max(static_cast<double>(std::min(count, s.size())), 0.5) / n;
        };
        auto keyOf = [&](const Value& v) { return sampleKey(dim, v); };
        auto lower = [&](std::uint64_t k) { return static_cast<std::size_t>(std::lower_bound(s.begin(), s.end(), k) - s.begin()); };
        auto upper = [&](std::uint64_t k) { return static_cast<std::size_t>(std::upper_bound(s.begin(), s.end(), k) - s.begin()); };
        const bool ordered = dim.schema.type != ValueType::kString; // string keys are hashes
        switch (p.op) {
            case CmpOp::kNe:
            case CmpOp::kNotElemOf:
            case CmpOp::kIsNotNull:
                return present;
            case CmpOp::kEq:
            case CmpOp::kElemOf: {
                std::size_t count = 0;
                for (const Value& v : p.vals) {
                    auto k = keyOf(v);
                    if (!k) return std::nullopt;
                    count += upper(*k) - lower(*k);
                }
                return fraction(count);
            }
            case CmpOp::kLt:
            case CmpOp::kLe:
            case CmpOp::kGt:
            case CmpOp::kGe: {
                if (!ordered || p.vals.size() != 1) return std::nullopt;
                auto k = keyOf(p.vals[0]);
                if (!k) return std::nullopt;
                switch (p.op) {
                    case CmpOp::kLt: return fraction(lower(*k));
                    case CmpOp::kLe: return fraction(upper(*k));
                    case CmpOp::kGt: return fraction(s.size() - upper(*k));
                    default: return fraction(s.size() - lower(*k));
                }
            }
            case CmpOp::kBetween: {
                if (!ordered || p.vals.size() != 2) return std::nullopt;
                auto lo = keyOf(p.vals[0]);
                auto hi = keyOf(p.vals[1]);
                if (!lo || !hi) return std::nullopt;
                return fraction(*hi < *lo ? 0 : upper(*hi) - lower(*lo));
            }
            case CmpOp::kIsNull:
                break;
        }
        return std::nullopt;
    }

    // True once enough new events have been sampled since the last reselectAccessPredicates()
    // that running it again may pay off: after kMinSampledEvents, then each time the count
    // doubles, at least every kMaxReselectGap sampled events - and never while no stored
    // subscription has a second predicate to choose. Cheap; safe to call from matching threads.
    bool reselectDue() const noexcept {
        return multiPredicateSubs_ != 0 &&
               sampledEvents_.n.load(std::memory_order_relaxed) >=
               nextReselectAt_.load(std::memory_order_relaxed);
    }

    // Re-chooses every stored subscription's access predicate from fresh stats and moves the
    // ones whose estimate improves by more than kReselectGain. Returns how many moved. A
    // writer, like insertSubscription(): no concurrent matching.
    std::size_t reselectAccessPredicates() {
        refreshStats(/*force=*/true);
        const std::uint64_t sampled = statsSampledEvents_;
        nextReselectAt_.store(sampled + std::clamp<std::uint64_t>(sampled, kMinSampledEvents, kMaxReselectGap),
                              std::memory_order_relaxed);
        if (sampled < kMinSampledEvents) return 0;
        std::size_t moved = 0;
        for (auto& [id, stored] : subscriptions_) {
            if (stored.isNullOnly || stored.sub.predicates.size() == 1) continue; // nothing to choose
            const std::size_t idx = selectAccPredIndex(stored.sub);
            if (idx == stored.accIdx) continue;
            auto eNew = estimateMatchFraction(stored.sub.predicates[idx]);
            auto eCur = estimateMatchFraction(stored.sub.predicates[stored.accIdx]);
            if (!eNew || (eCur && *eNew >= kReselectGain * *eCur)) continue;
            removeFromTree(stored);
            stored.accIdx = idx;
            stored.accIdxSkippable =
                detail::accessPredicateProvenExactlyByTreeMembership(stored.sub.predicates[idx].op);
            placeInTree(&stored);
            ++moved;
        }
        return moved;
    }

    // The index of `subId`'s current access predicate, for tests and diagnostics.
    std::optional<std::size_t> accessPredicateIndex(std::uint64_t subId) const {
        auto it = subscriptions_.find(subId);
        if (it == subscriptions_.end() || it->second.isNullOnly) return std::nullopt;
        return it->second.accIdx;
    }

    // Algorithm 4, InsertSubscription.
    void insertSubscription(const Subscription& sub) {
        if (subscriptions_.count(sub.id) != 0) {
            throw std::invalid_argument("pstree: subscription id " + std::to_string(sub.id) + " already exists");
        }

        // Interned copy of the whole subscription, built ONCE here - every string-typed
        // predicate's own literal value gets replaced by its interned int64_t id (NOT just the
        // one that ends up chosen as this subscription's access predicate). This is what lets
        // predicate.hpp's full-verification path (matchSubscription/matchValue/
        // elemOfTypedContains, checked for every predicate OTHER than the access predicate) take
        // the cheap integer-comparison path too, with zero changes needed there - those
        // functions already dispatch generically on Value's actual variant alternative, so
        // feeding them an int64_t instead of a std::string for a "logically string" dimension is
        // enough on its own (found via `perf`: elemOfTypedContains's std::binary_search over
        // std::string values, real string memcmp included, was the single largest cost in the
        // whole profile for a two-string-predicate subscription shape like `exchange in (...)
        // and symbol in (...)` - the FIRST string-interning pass only sped up the ONE predicate
        // chosen as the access predicate, leaving this exact cost completely untouched).
        // The caller's own `sub` is never mutated - `vals` being `mutable` (predicate.hpp) is
        // for lazy comparison caches, not license to silently rewrite values the caller passed
        // in and might still hold a reference to.
        // Every predicate's attribute must be a schema dimension, checked BEFORE any state is
        // touched. An off-schema attribute can't be looked up in matchEvent()'s schema-indexed
        // event array (it is simply absent there - event attributes outside the schema are
        // dropped when that array is built), so a non-access predicate on one silently evaluated
        // against "absent": a false match for `is null`, and a false NEGATIVE for every other
        // operator even when the event carries the attribute. Previously only the chosen access
        // predicate's attribute was validated.
        //
        // Everything that can reject the subscription is checked in this loop, before the one
        // below takes any reference (string interning, observedValues) - so a rejected insert
        // never leaves a reference behind that no delete will ever release.
        if (sub.predicates.empty()) {
            throw std::invalid_argument("pstree: subscription " + std::to_string(sub.id) + " has no predicates");
        }
        for (const auto& pred : sub.predicates) {
            auto dimIt = dimensions_.find(pred.attr);
            if (dimIt == dimensions_.end()) {
                throw std::invalid_argument(
                    "pstree: subscription " + std::to_string(sub.id) +
                    " references attribute '" + pred.attr + "' which is not in the schema");
            }
            if (dimIt->second.schema.type != ValueType::kString) continue;
            // Ordering predicates against a string-typed dimension have no valid meaning under
            // interning (interned ids are NOT order-preserving w.r.t. the original strings - see
            // StringInternTable's own comment) - checked for EVERY predicate, not just whichever
            // one selectAccPredIndex later chooses, since non-access predicates get interned
            // too and go through predicate.hpp's full-verification path, which would otherwise
            // silently compare wrong (non-order-preserving) integers instead of the strings.
            switch (pred.op) {
                case CmpOp::kLt:
                case CmpOp::kLe:
                case CmpOp::kGt:
                case CmpOp::kGe:
                case CmpOp::kBetween:
                    throw std::invalid_argument(
                        "pstree: subscription " + std::to_string(sub.id) +
                        " has an ordering predicate (</<=/>/>=/between) on string-typed "
                        "attribute '" + pred.attr + "', which interned string ids do not "
                        "support");
                default:
                    break;
            }
            for (const auto& v : pred.vals) {
                if (!std::holds_alternative<std::string>(v)) {
                    throw std::invalid_argument(
                        "pstree: subscription " + std::to_string(sub.id) + " compares string-typed attribute '" +
                        pred.attr + "' against a non-string value");
                }
            }
        }

        Subscription interned = sub;
        // Predicates of `interned` whose references (takePredicateRefs) are held - released
        // again if anything below throws before the subscription is stored.
        std::size_t refsTaken = 0;
        auto releaseTaken = [&]() noexcept {
            for (std::size_t i = 0; i < refsTaken; ++i) {
                releasePredicateRefs(interned.predicates[i]);
            }
        };
        try {
        for (auto& pred : interned.predicates) {
            DimensionIndex& predDim = dimensions_.at(pred.attr); // validated above
            // Resolved from the SAME lookup already needed for interning/cardinality-tracking
            // below - no extra hashmap hit. See SubPredicate::attrIndex's own comment.
            pred.attrIndex = static_cast<std::uint8_t>(predDim.index);
            // Interns string literals and feeds every predicate's own (now-interned) literal
            // values into its dimension's observed-cardinality tracker BEFORE selecting this
            // subscription's own access predicate (see DimensionIndex::observedValues and
            // selectAccPredIndex's own comment) - including predicates that DON'T end up chosen
            // as the access predicate, so a wide-domain dimension's true cardinality becomes
            // visible even from subscriptions that (correctly) keep preferring some other,
            // still-more-selective predicate.
            takePredicateRefs(predDim, pred);
            ++refsTaken;

            // Builds this predicate's comparison cache NOW, single-threaded, before this
            // subscription is ever reachable by a concurrent matchEvent() call (the
            // subscriptions_.emplace below is what first makes it reachable) - see
            // ensurePredicateCachedForInsert's own comment in predicate.hpp for the real
            // thread-safety bug this fixes (a SIGSEGV reproduced with worker_threads>1: two
            // threads racing to lazily build/reset the SAME predicate's cache on their first
            // independent call into matchValue). Applied to EVERY predicate, not just this
            // subscription's eventual access predicate - matchValue's own full-verification
            // path evaluates every OTHER predicate too.
            ensurePredicateCachedForInsert(pred);
        }
        } catch (...) {
            releaseTaken();
            throw;
        }

        // A subscription whose EVERY predicate is kIsNull has no predicate any dimension's
        // PS-Tree can hold (see selectAccPredIndex's own comment for why - "matches on
        // absence" has no representable contiguous range, and this is the ONLY shape where
        // that predicate could even be selected as "best": any non-kIsNull predicate always
        // outranks kIsNull in opRank, so kIsNull only wins the selection when it's literally
        // the only kind of predicate present). Rather than reject these outright (the old
        // behavior - see git history / [[project_pstree_isnull_indexing_gap]]), route them to
        // a small side-list instead, keyed by one of their own kIsNull attributes (any single
        // one suffices - see walkNullOnlySubscriptions's own comment for why). `!empty()` guards
        // std::all_of's vacuous-true on an empty predicate list, which must still fall through
        // to selectAccPredIndex's own "no predicates" rejection below, not be silently accepted
        // as a null-only subscription with nothing to trigger on.
        bool allIsNull = !interned.predicates.empty() &&
            std::all_of(interned.predicates.begin(), interned.predicates.end(),
                        [](const SubPredicate& p) { return p.op == CmpOp::kIsNull; });
        std::size_t accIdx = 0;
        try {
            if (allIsNull) {
                subscriptions_.emplace(sub.id, StoredSubscription{interned, /*accIdx=*/0,
                                                                  /*accIdxSkippable=*/false, /*isNullOnly=*/true});
            } else {
                refreshStats(/*force=*/false);
                accIdx = selectAccPredIndex(interned);
            }
        } catch (...) {
            releaseTaken();
            throw;
        }
        // From here on the references belong to the stored subscription; deleteSubscription
        // releases them.
        if (allIsNull) {
            auto subIt = subscriptions_.find(sub.id);
            const StoredSubscription* subPtr = &subIt->second;
            const std::string& triggerAttr = subPtr->sub.predicates[0].attr;
            nullOnlySubsByTriggerAttr_[triggerAttr].push_back(subPtr);
            ++nullOnlySubCount_;
            return;
        }

        const SubPredicate& chosenAccPred = interned.predicates.at(accIdx);
        bool accIdxSkippable = detail::accessPredicateProvenExactlyByTreeMembership(chosenAccPred.op);

        // Stored BEFORE the leaf loop below, not after: reorganizeGroups() (triggered by
        // growth mid-loop) needs every currently-grouped subscription's own storage, including
        // this one, already in place. `subPtr` points directly into this map's own element
        // storage - safe to keep past this call and reuse from MatchEvent's hot loop below
        // (see LeafGroupState::groups' own comment): unordered_map guarantees references/
        // pointers to elements are never invalidated by insertion (only by erasing that same
        // element, which DeleteSubscription always does only after removing every `ids` entry
        // pointing at it - see there). `accIdx` is stored alongside the subscription, not
        // recomputed later, so DeleteSubscription reads back exactly what was chosen here even
        // though `observedValues` keeps changing afterward - see selectAccPredIndex's own
        // comment and the file-level comment for why recomputing at delete time would be wrong.
        // `sub.id` (not `interned.id`) as the map key/id, for clarity - both are identical since
        // `interned` is a straight copy of `sub` with only predicate VALUES rewritten.
        auto [subIt, subInserted] =
            subscriptions_.emplace(sub.id, StoredSubscription{std::move(interned), accIdx, accIdxSkippable});
        placeInTree(&subIt->second);
        if (subIt->second.sub.predicates.size() > 1) ++multiPredicateSubs_;
    }

    // Algorithm 5, MatchEvent. Restructured from the paper's own two-phase loop (collect
    // every leaf first, then process them) into one pass - each event attribute maps to a
    // DIFFERENT dimension's own PS-Tree, so there's no shared state between iterations the
    // separate phases could have been protecting; the result is identical either way.
    //
    // Implemented on top of scanCandidates()/walkCandidates() (see their own comments, just
    // above GroupEntry's definition) - a real perf finding (`perf annotate`, 2026-09, real
    // K=8000/high-fan-out benchmark) showed push_back()'s own inline capacity-check-and-grow was
    // ~82% of this whole function's self-time, not the expression evaluation itself - meaning a
    // caller that only needs a COUNT of matches (not which ones), such as
    // matchEventCount() below, can skip that cost entirely by supplying a different `visit`
    // to the SAME walk rather than paying for a vector it doesn't need. matchEvent() itself is
    // unchanged in behavior - still reserve()'s its result to scanCandidates()'s own
    // idUpperBound (an upper bound only - some candidates fail their predicate check, never
    // undershoots) so it never reallocates mid-scan.
    std::vector<std::uint64_t> matchEvent(const Event& event) const {
        InternedValues internedVals;
        std::array<const Value*, kMaxSchemaAttrs> indexedStorage; // scanCandidates initializes the used prefix
        std::span<const Value*> indexed;
        CandidateScan scan = scanCandidates(event, internedVals, indexedStorage, indexed);

        std::vector<std::uint64_t> matchingSubs;
        matchingSubs.reserve(scan.idUpperBound + nullOnlySubCount_);
        walkCandidates(scan, indexed, [&matchingSubs](std::uint64_t id) {
            matchingSubs.push_back(id);
        });
        walkNullOnlySubscriptions(event, [&matchingSubs](std::uint64_t id) {
            matchingSubs.push_back(id);
        });
        return matchingSubs;
    }

    // matchEvent() for an event given by attribute position (see IndexedEvent and
    // attributeIndex()): the same matches, without resolving each attribute name against the
    // schema. A pair whose index is outside the schema is ignored, as an off-schema name is.
    // Named apart from matchEvent() rather than overloaded, so a braced argument such as
    // matchEvent({}) stays unambiguous.
    std::vector<std::uint64_t> matchIndexedEvent(const IndexedEvent& event) const {
        InternedValues internedVals;
        std::array<const Value*, kMaxSchemaAttrs> indexedStorage;
        std::span<const Value*> indexed;
        CandidateScan scan = scanCandidates(event, internedVals, indexedStorage, indexed);

        std::vector<std::uint64_t> matchingSubs;
        matchingSubs.reserve(scan.idUpperBound + nullOnlySubCount_);
        walkCandidates(scan, indexed, [&matchingSubs](std::uint64_t id) {
            matchingSubs.push_back(id);
        });
        walkNullOnlySubscriptionsIndexed(indexed, [&matchingSubs](std::uint64_t id) {
            matchingSubs.push_back(id);
        });
        return matchingSubs;
    }

    // Same matching walk as matchEvent(), but invokes visit(id) once per match instead of
    // collecting into a vector - no std::vector<std::uint64_t> is ever built here, on either the
    // fast (access-predicate-only) or full-check path. Exists specifically for a caller (see
    // nats_sidecar's pstree_matching_engine::search_count()) that needs to translate/dedup
    // matched ids incrementally without ever materializing the raw match list matchEvent()
    // would otherwise have to build only to immediately discard - see matchEventCount() below
    // for the simplest such caller.
    template <typename Visit>
    void matchEventEach(const Event& event, Visit&& visit) const {
        InternedValues internedVals;
        std::array<const Value*, kMaxSchemaAttrs> indexedStorage; // scanCandidates initializes the used prefix
        std::span<const Value*> indexed;
        CandidateScan scan = scanCandidates(event, internedVals, indexedStorage, indexed);
        walkCandidates(scan, indexed, visit);
        walkNullOnlySubscriptions(event, visit);
    }

    // matchEventEach() for an IndexedEvent - see matchIndexedEvent().
    template <typename Visit>
    void matchIndexedEventEach(const IndexedEvent& event, Visit&& visit) const {
        InternedValues internedVals;
        std::array<const Value*, kMaxSchemaAttrs> indexedStorage;
        std::span<const Value*> indexed;
        CandidateScan scan = scanCandidates(event, internedVals, indexedStorage, indexed);
        walkCandidates(scan, indexed, visit);
        walkNullOnlySubscriptionsIndexed(indexed, visit);
    }

    // Convenience built on matchEventEach(): the number of matches for `event`, always exactly
    // matchEvent(event).size() (see this project's own differential test), without ever building
    // the vector matchEvent() would need to compute that same number.
    std::size_t matchEventCount(const Event& event) const {
        std::size_t count = 0;
        matchEventEach(event, [&count](std::uint64_t) { ++count; });
        return count;
    }

    // matchEventCount() for an IndexedEvent - see matchIndexedEvent().
    std::size_t matchIndexedEventCount(const IndexedEvent& event) const {
        std::size_t count = 0;
        matchIndexedEventEach(event, [&count](std::uint64_t) { ++count; });
        return count;
    }

    // The intern table of string attribute `index` (attributeIndex()), or nullptr if `index` is
    // outside the schema or not a string attribute. Its idForEvent() gives the value to put in
    // an event pair for that attribute in place of the string itself. The table lives as long as
    // this PSTDynamic.
    const StringInternTable* stringInternTable(std::size_t index) const noexcept {
        if (index >= dimsByIndex_.size()) return nullptr;
        const DimensionIndex& dim = *dimsByIndex_[index];
        return dim.schema.type == ValueType::kString ? dim.schema.stringIntern.get() : nullptr;
    }

    // The ordinal of attribute `name` in the schema this PSTDynamic was constructed with - its
    // position in that AttrSchema vector, fixed for the object's lifetime - for building an
    // IndexedEvent. nullopt if `name` is not in the schema.
    std::optional<std::size_t> attributeIndex(std::string_view name) const {
        auto it = dimensions_.find(std::string(name));
        if (it == dimensions_.end()) return std::nullopt;
        return it->second.index;
    }

    // Algorithm 6, DeleteSubscription.
    void deleteSubscription(std::uint64_t subId) {
        auto subIt = subscriptions_.find(subId);
        if (subIt == subscriptions_.end()) {
            throw std::invalid_argument("pstree: deleting unknown subscription id " + std::to_string(subId));
        }

        // Null-only subscriptions (see insertSubscription's own comment) never touched any
        // dimension's PS-Tree or dimSig grouping - just the side-list keyed by their trigger
        // attribute. Removed here directly, skipping every step below that assumes this
        // subscription actually has an access predicate placed in a tree.
        if (subIt->second.isNullOnly) {
            const std::string triggerAttr = subIt->second.sub.predicates[0].attr;
            auto bucketIt = nullOnlySubsByTriggerAttr_.find(triggerAttr);
            if (bucketIt == nullOnlySubsByTriggerAttr_.end()) {
                throw std::logic_error(
                    "pstree: null-only subscription's trigger bucket missing on delete - "
                    "insert/delete bookkeeping bug");
            }
            const StoredSubscription* target = &subIt->second;
            auto& bucket = bucketIt->second;
            auto entryIt = std::find(bucket.begin(), bucket.end(), target);
            if (entryIt == bucket.end()) {
                throw std::logic_error(
                    "pstree: null-only subscription missing from its own trigger bucket on delete");
            }
            bucket.erase(entryIt);
            if (bucket.empty()) nullOnlySubsByTriggerAttr_.erase(bucketIt);
            --nullOnlySubCount_;
            for (const auto& pred : subIt->second.sub.predicates) releasePredicateRefs(pred);
            subscriptions_.erase(subIt);
            return;
        }

        removeFromTree(subIt->second);
        if (subIt->second.sub.predicates.size() > 1) --multiPredicateSubs_;
        for (const auto& pred : subIt->second.sub.predicates) releasePredicateRefs(pred);
        subscriptions_.erase(subIt);
    }

    // Live-state sizes, for tests and memory diagnostics: distinct strings interned for
    // `attr` (0 for non-string attributes) and distinct literal values referenced on it by
    // stored subscriptions. Both drop back as subscriptions are deleted.
    std::size_t internedStringCount(const std::string& attr) const {
        const auto& dim = dimensions_.at(attr);
        return dim.schema.stringIntern ? dim.schema.stringIntern->size() : 0;
    }
    std::size_t observedValueCount(const std::string& attr) const {
        return dimensions_.at(attr).observedValues.size();
    }

private:
    // Attached directly to each PS-Tree leaf via LeafNode::userData (ps_tree.hpp's generic
    // escape hatch - see its file-level comment #4), NOT a side-table keyed by LeafNode*.
    // This matters for real correctness, not just convenience: a leaf a subscription is
    // already grouped under can be SPLIT into two by a LATER, wholly unrelated
    // subscription's own insertion (same as predCounter needing to be copied to the new
    // piece) - a LeafNode*-keyed side-table would silently leave the new piece with no
    // group state at all, exactly the bug a randomized stress test caught here (see
    // project history/README) before this design replaced the original side-table
    // approach. Attaching the state directly to the leaf means PSTree's own
    // copyLeafNode()/cloneUserData_ propagates it automatically on every split, the same
    // way predCounter already does.
    // Forward-declared: only a pointer is needed inside LeafGroupState below, defined in full
    // further down (see its own comment) - it's the value type of subscriptions_, paired with
    // the access-predicate index InsertSubscription chose for it.
    struct StoredSubscription;
    // Forward-declared for the same reason: LeafGroupState::groups needs the full GroupEntry type
    // (stored by value, not just a pointer, so its hot fields are contiguous - see its own
    // comment further down), but GroupEntry itself only needs a StoredSubscription* member, so
    // both can stay forward-declared here and fully defined together afterward.
    struct GroupEntry;

    struct LeafGroupState {
        std::size_t dimSigLen = detail::kInitialDimSigLen;
        std::size_t subNum = 0;
        // Each entry pairs a subscription's id (needed only for MatchEvent's own returned
        // result list) with a POINTER directly into subscriptions_'s own element storage -
        // deliberately not just an id, to avoid an unordered_map::at(id) hash lookup for every
        // single candidate MatchEvent's innermost loop visits. Confirmed via `perf annotate` to
        // matter in practice: that lookup was ~63% of MatchEvent's own self-time on a
        // many-thousand-subscription workload before this change (see nats_sidecar's own
        // matching-engine benchmark/README). Safe because unordered_map never invalidates
        // references/pointers to an element except by erasing that exact element - see
        // InsertSubscription's and DeleteSubscription's own comments for why the ordering
        // guarantees a pointer is never read here after its target is erased.
        //
        // Each entry is a GroupEntry (see its own comment): id + subPtr (for the multi-predicate
        // path) PLUS accIdx/accIdxSkippable/onlyPredicateIsAccess inlined directly here, so
        // MatchEvent's hot loop can decide whether it even needs to dereference subPtr at all
        // without first chasing a pointer into subscriptions_'s own scattered heap storage.
        std::unordered_map<DimSig, std::vector<GroupEntry>, DimSig::Hasher> groups;
    };

    static void destroyLeafGroupState(void* p) { delete static_cast<LeafGroupState*>(p); }

    struct DimensionIndex {
        DimensionIndex(AttrSchema s, std::size_t idx)
            : schema(std::move(s)), index(idx), tree(detail::shapeFor(schema), destroyLeafGroupState) {}
        AttrSchema schema;
        // This dimension's fixed ordinal among every attribute in the schema PSTDynamic was
        // constructed with (0-based, in the order the caller's own AttrSchema vector listed
        // them) - assigned once, at construction, never reassigned. Lets matchEvent() build a
        // plain array indexed by this value (see that function's own comment) instead of every
        // predicate-vs-candidate check doing a name-based lookup.
        std::size_t index;
        // DimSig::hashDim(name), computed once here - the match path builds every event's
        // signature from these instead of re-hashing attribute names per event (per leaf, before).
        std::uint64_t nameHash = 0;
        PSTree tree;
        // Distinct literal values referenced by ANY predicate (not just chosen access
        // predicates - see insertSubscription) of the subscriptions currently stored, each with
        // the number of references to it - used by selectAccPredIndex to normalize the
        // kElemOf/kNotElemOf width tie-break by real domain cardinality instead of raw list
        // width alone. Reference-counted rather than lifetime: a lifetime set grew without bound
        // under churn of ever-new literals (e.g. per-order ids), and tracking the live
        // population is what the selection heuristic needs anyway.
        std::unordered_map<ElementKey, std::uint32_t, ElementKey::Hasher> observedValues;
        // Predicates on this dimension (any operator, chosen as access predicate or not) of the
        // subscriptions currently stored. The evidence threshold for trusting a SMALL
        // observedValues as "this domain really is small" (see detail::isWeakEquality): the
        // first few subscriptions on any dimension see a tiny cardinality regardless.
        std::size_t predicateRefs = 0;
        // Measured selectivity (see the comment above kStatSamples): rings of the last
        // kStatSamples sampled events' values for this attribute and whether each event carried
        // it, written by matching threads (relaxed atomics, slot shared by every dimension;
        // null for decimal attributes, which aren't sampled). refreshStats() takes the sorted
        // snapshot of present values and the present fraction estimateMatchFraction() reads.
        std::unique_ptr<std::atomic<std::uint64_t>[]> samples =
            schema.type == ValueType::kDecimal ? nullptr
                                               : std::make_unique<std::atomic<std::uint64_t>[]>(kStatSamples);
        std::unique_ptr<std::atomic<bool>[]> samplePresent =
            schema.type == ValueType::kDecimal ? nullptr : std::make_unique<std::atomic<bool>[]>(kStatSamples);
        std::vector<std::uint64_t> statsSorted;
        double statsPresentFraction = 0.0;
        // Stored subscriptions whose access predicate is placed in `tree`; zero means a lookup
        // can produce no candidate, whatever buckets the tree still holds.
        std::size_t placedSubs = 0;
    };

    // Places a stored subscription's access predicate (subPtr->accIdx) in its dimension's tree
    // and groups it under every resulting leaf. insertSubscription() and
    // reselectAccessPredicates() share it; `subPtr` points into subscriptions_.
    void placeInTree(const StoredSubscription* subPtr) {
        const std::uint64_t id = subPtr->sub.id;
        const std::size_t accIdx = subPtr->accIdx;
        const SubPredicate& accPred = subPtr->sub.predicates.at(accIdx);
        DimensionIndex& dim = dimensions_.at(accPred.attr);
        std::vector<std::string> subDims = detail::dimSigDimensions(subPtr->sub);
        ++dim.placedSubs;

        auto lowLevel = buildLowLevel(dim, accPred);
        std::vector<LeafNode*> leafNodes = applyLowLevel(dim, lowLevel, /*insert=*/true);

        // GroupEntry mirrors accIdx/accIdxSkippable from the stored subscription - see its own
        // comment for why.
        bool onlyPredicateIsAccess = subPtr->sub.predicates.size() == 1;

        for (LeafNode* leaf : leafNodes) {
            LeafGroupState& state = groupStateFor(leaf);
            DimSig sig = calculateDimSig(subDims, state.dimSigLen);
            state.groups[sig].push_back(
                GroupEntry{id, subPtr, accIdx, subPtr->accIdxSkippable, onlyPredicateIsAccess});
            state.subNum += 1;
            if (state.subNum >= detail::growThreshold(state.dimSigLen)) {
                state.dimSigLen += 1;
                reorganizeGroups(state);
            }
        }
    }

    // Undoes placeInTree() for `stored` (its current accIdx), reclaiming emptied buckets.
    // Leaves the subscription itself, and its predicate references, in place.
    void removeFromTree(const StoredSubscription& stored) {
        const Subscription& sub = stored.sub;
        const std::uint64_t subId = sub.id;
        // Read back the index InsertSubscription chose and stored, rather than recomputing via
        // selectAccPredIndex() - see that function's own comment for why recomputing here could
        // now pick a DIFFERENT predicate than insert time did (observedValues keeps changing as
        // more subscriptions are inserted in between).
        std::size_t accIdx = stored.accIdx;
        const SubPredicate& accPred = sub.predicates.at(accIdx);
        DimensionIndex& dim = dimensions_.at(accPred.attr);

        auto lowLevel = buildLowLevel(dim, accPred);
        std::vector<LeafNode*> leafNodes = applyLowLevel(dim, lowLevel, /*insert=*/false);

        std::vector<std::string> subDims = detail::dimSigDimensions(sub);

        for (LeafNode* leaf : leafNodes) {
            if (leaf->userData == nullptr) {
                throw std::logic_error("pstree: leaf group state missing on delete - insert/delete bookkeeping bug");
            }
            LeafGroupState& state = *static_cast<LeafGroupState*>(leaf->userData);
            DimSig sig = calculateDimSig(subDims, state.dimSigLen);
            auto groupIt = state.groups.find(sig);
            if (groupIt == state.groups.end()) {
                throw std::logic_error("pstree: subscription's group missing on delete - insert/delete bookkeeping bug");
            }
            auto& ids = groupIt->second;
            auto idIt = std::find_if(ids.begin(), ids.end(),
                                      [subId](const auto& entry) { return entry.id == subId; });
            if (idIt == ids.end()) {
                throw std::logic_error("pstree: subscription id missing from its own group on delete");
            }
            ids.erase(idIt);
            if (ids.empty()) state.groups.erase(groupIt);
            state.subNum -= 1;
            if (state.dimSigLen > detail::kInitialDimSigLen &&
                state.subNum <= detail::shrinkThreshold(state.dimSigLen)) {
                state.dimSigLen -= 1;
                reorganizeGroups(state);
            }
        }

        // Space reclamation ("MergeSpaces" - see ps_tree.hpp's own file-level comment and this
        // repo's README "Space merging is deferred" note): now that every leaf's userData has
        // been fully read/updated above (the ONLY reason freeing had to wait - see reclaim()'s
        // own doc comment), it's safe to free any bucket that just dropped to a zero
        // predCounter, and to prune any InnerNode left with nothing in it as a result. Called
        // per low-level predicate, same as insert/delete themselves.
        for (auto& p : lowLevel) {
            dim.tree.reclaim(p);
        }
        --dim.placedSubs;
    }

    // Order-preserving 64-bit sample key for `v` on `dim` (strings: a hash, equality only).
    // nullopt for decimal attributes and for a value not of the attribute's type. A string
    // predicate literal is usually already interned (an int64 id) - resolved back to its text.
    static std::optional<std::uint64_t> sampleKey(const DimensionIndex& dim, const Value& v) {
        constexpr std::uint64_t kSign = std::uint64_t{1} << 63;
        switch (dim.schema.type) {
            case ValueType::kBoolean:
                if (auto* b = std::get_if<bool>(&v)) return *b ? 1 : 0;
                return std::nullopt;
            case ValueType::kInteger:
                if (auto* i = std::get_if<std::int64_t>(&v)) return static_cast<std::uint64_t>(*i) ^ kSign;
                return std::nullopt;
            case ValueType::kFloat:
                if (auto* d = std::get_if<double>(&v)) {
                    std::uint64_t bits;
                    std::memcpy(&bits, d, sizeof bits);
                    return (bits & kSign) ? ~bits : bits | kSign;
                }
                return std::nullopt;
            case ValueType::kString:
                if (auto* str = std::get_if<std::string>(&v)) return StringInternTable::sampleKeyOf(*str);
                if (auto* id = std::get_if<std::int64_t>(&v)) {
                    // Below 0: an event's unreferenced string (StringInternTable::idForEvent).
                    if (*id < 0) return StringInternTable::sampleKeyOfUnreferenced(*id);
                    const std::string* text = dim.schema.stringIntern->stringFor(*id);
                    if (text == nullptr) return std::nullopt;
                    return StringInternTable::sampleKeyOf(*text);
                }
                return std::nullopt;
            case ValueType::kDecimal:
                return std::nullopt;
        }
        return std::nullopt;
    }

    // Whether the calling thread samples this event (see the measured-selectivity comment). A
    // per-thread countdown, not a shared counter: no cache line bounces between matching
    // threads.
    bool takeStatsSample() const noexcept {
        static thread_local std::uint32_t countdown = 0;
        const std::uint32_t interval = activeSampleInterval_.load(std::memory_order_relaxed);
        if (interval == 0) return false;
        if (countdown == 0 || countdown >= interval) {
            countdown = interval - 1;
            return true;
        }
        --countdown;
        return false;
    }

    // Starts loading a candidate group's first entries while the scan goes on, so
    // walkCandidates() finds them in cache: groups sit wherever the heap put them, and that
    // miss was most of the walk's time at high fan-out.
    static void prefetchGroup(const std::vector<GroupEntry>& ids) noexcept {
#if defined(__GNUC__)
        __builtin_prefetch(ids.data());
#else
        (void)ids;
#endif
    }

    // An event's dimension signature wider than one word - see scanCandidates().
    [[gnu::noinline]] DimSig wideEventSig(std::span<const Value*> indexed, std::size_t dimSigLen) const {
        DimSig sig(dimSigLen);
        for (std::size_t i = 0; i < indexed.size(); ++i) {
            if (indexed[i] != nullptr) sig.addHash(dimsByIndex_[i]->nameHash);
        }
        return sig;
    }

    // Out of line: runs for one event in statsSampleInterval(), off the per-event path. Raw
    // values, before interning - a string no subscription references yet must still count (an
    // id from StringInternTable::idForEvent() carries that string's sample key).
    template <typename EventT>
    [[gnu::noinline]] void recordSampledEvent(const EventT& event) const noexcept {
        std::array<std::optional<std::uint64_t>, kMaxSchemaAttrs> keys{};
        for (const auto& pair : event) {
            const DimensionIndex* dimPtr = dimensionFor(pair);
            if (dimPtr != nullptr) keys[dimPtr->index] = sampleKey(*dimPtr, pair.val);
        }
        recordSample(std::span<const std::optional<std::uint64_t>>(keys.data(), dimensions_.size()));
    }

    // Writes one sampled event's values: slot `slot` of every dimension's ring, marked absent
    // for the attributes the event lacks. keys[i] is dimension i's sample key, if present.
    void recordSample(std::span<const std::optional<std::uint64_t>> keys) const noexcept {
        const std::uint64_t n = sampledEvents_.n.fetch_add(1, std::memory_order_relaxed);
        if (n + 1 == kMinSampledEvents) activeSampleInterval_.store(statsSampleInterval_, std::memory_order_relaxed);
        const std::size_t slot = static_cast<std::size_t>(n % kStatSamples);
        for (std::size_t i = 0; i < keys.size(); ++i) {
            const DimensionIndex& dim = *dimsByIndex_[i];
            if (!dim.samples) continue;
            if (keys[i]) dim.samples[slot].store(*keys[i], std::memory_order_relaxed);
            dim.samplePresent[slot].store(keys[i].has_value(), std::memory_order_relaxed);
        }
    }

    // Re-snapshots every dimension's sample ring (sorted) for estimateMatchFraction() - when
    // forced, or once kStatsRefreshEvents more events were sampled since the last snapshot.
    void refreshStats(bool force) {
        const std::uint64_t sampled = sampledEvents_.n.load(std::memory_order_relaxed);
        if (!force && sampled < statsSampledEvents_ + kStatsRefreshEvents) return;
        const auto n = static_cast<std::size_t>(std::min<std::uint64_t>(sampled, kStatSamples));
        for (auto& [name, dim] : dimensions_) {
            if (!dim.samples) continue;
            dim.statsSorted.clear();
            for (std::size_t i = 0; i < n; ++i) {
                if (dim.samplePresent[i].load(std::memory_order_relaxed)) {
                    dim.statsSorted.push_back(dim.samples[i].load(std::memory_order_relaxed));
                }
            }
            std::sort(dim.statsSorted.begin(), dim.statsSorted.end());
            dim.statsPresentFraction =
                n == 0 ? 0.0 : static_cast<double>(dim.statsSorted.size()) / static_cast<double>(n);
        }
        statsSampledEvents_ = sampled;
    }

    // Per predicate value of a stored subscription: one interned-string reference (string
    // dimensions; rewrites `pred.vals` to the ids) and one observedValues count, plus one
    // predicateRefs. All-or-nothing: on an exception nothing taken by this call stays taken.
    // releasePredicateRefs undoes exactly this, given the same (interned) predicate.
    void takePredicateRefs(DimensionIndex& dim, SubPredicate& pred) {
        std::size_t interned = 0;
        std::size_t counted = 0;
        try {
            if (dim.schema.type == ValueType::kString) {
                for (auto& v : pred.vals) {
                    v = Value(dim.schema.stringIntern->internForInsert(std::get<std::string>(v)));
                    ++interned;
                }
            }
            for (const auto& v : pred.vals) {
                ++dim.observedValues[detail::encodeValue(v, dim.schema)];
                ++counted;
            }
        } catch (...) {
            for (std::size_t i = 0; i < counted; ++i) dropObserved(dim, pred.vals[i]);
            for (std::size_t i = 0; i < interned; ++i) {
                dim.schema.stringIntern->release(std::get<std::int64_t>(pred.vals[i]));
            }
            throw;
        }
        ++dim.predicateRefs;
    }

    void releasePredicateRefs(const SubPredicate& pred) noexcept {
        DimensionIndex& dim = dimensions_.find(pred.attr)->second;
        --dim.predicateRefs;
        for (const auto& v : pred.vals) {
            dropObserved(dim, v);
            if (dim.schema.type == ValueType::kString) {
                dim.schema.stringIntern->release(std::get<std::int64_t>(v));
            }
        }
    }

    static void dropObserved(DimensionIndex& dim, const Value& v) noexcept {
        auto it = dim.observedValues.find(detail::encodeValue(v, dim.schema));
        if (it != dim.observedValues.end() && --it->second == 0) dim.observedValues.erase(it);
    }

    // Subscription storage, paired with the access-predicate index InsertSubscription chose for
    // it - see selectAccPredIndex's own comment for why this must be computed once and
    // remembered, not recomputed at delete time.
    struct StoredSubscription {
        Subscription sub;
        std::size_t accIdx;
        // Computed once at insert time (detail::accessPredicateProvenExactlyByTreeMembership on
        // the CHOSEN access predicate's own op) and cached here, same convention as accIdx itself
        // - see that function's own comment for exactly which operators this covers and why.
        bool accIdxSkippable;
        // True iff EVERY predicate in `sub` is kIsNull - meaning this subscription was never
        // placed in any dimension's PS-Tree at all (accIdx/accIdxSkippable are meaningless,
        // left at their default 0/false). See insertSubscription's own comment and
        // nullOnlySubsByTriggerAttr_ for the side-list mechanism these subscriptions use
        // instead.
        bool isNullOnly = false;
    };

    // One leaf-group's-worth of candidate info for MatchEvent's own hot loop, inlined directly
    // into LeafGroupState::groups (see that field's own comment) instead of just a bare
    // (id, StoredSubscription*) pair. Found via `perf annotate --symbol=PSTDynamic::matchEvent`
    // on a real K=8000 fleet trial (2026-09): once the access-predicate re-check itself was
    // skipped (see accIdxSkippable/matchSubscriptionIndexedSkippingAccessPredicate), the single
    // hottest instruction left in the whole function (80%+ of its self-time) was the READ of
    // `subPtr->accIdxSkippable` itself - a cache miss, not compute, since `subPtr` chases into
    // subscriptions_ (an unordered_map), whose entries sit scattered across the heap unrelated to
    // this vector's own iteration order. Duplicating accIdx/accIdxSkippable here (write-once, from
    // the SAME locals already used to build the StoredSubscription they mirror - never re-derived
    // from subPtr later, so there's no divergence risk) makes the common case - a single-predicate
    // subscription whose sole predicate IS the access predicate, exactly the shape wide-range
    // degenerate benchmarks use - a linear, cache-friendly scan with subPtr never touched at all.
    struct GroupEntry {
        std::uint64_t id;
        const StoredSubscription* subPtr; // only dereferenced on the multi-predicate path below
        std::size_t accIdx;
        bool accIdxSkippable;
        bool onlyPredicateIsAccess; // sub.predicates.size() == 1
    };

    // matchEvent()'s own pass 1 output (see that function's original comment, preserved below on
    // scanCandidates()) - factored out so matchEvent(), matchEventEach(), and matchEventCount()
    // can all share exactly one implementation of both passes via walkCandidates(), rather than
    // three near-identical copies that could silently drift apart over time. Stores POINTERS
    // into the live tree's own group storage (matching what candidateGroups already held inline
    // in matchEvent() before this refactor) - valid only for the lifetime of the matchEvent*
    // call that produced it, same as before.
    // Interned string values for one match call: at most one per schema dimension, constructed
    // only for the string attributes an event actually has. Raw storage on purpose - a
    // std::array<Value, kMaxSchemaAttrs> constructed and destroyed every Value on every event
    // (with the zero-fill it implies), which profiled as a large share of a cheap event's cost.
    class InternedValues {
    public:
        InternedValues() noexcept {}
        InternedValues(const InternedValues&) = delete;
        InternedValues& operator=(const InternedValues&) = delete;
        ~InternedValues() {
            for (std::size_t i = 0; i < count_; ++i) slot(i)->~Value();
        }
        const Value* emplace(std::int64_t internedId) {
            return ::new (static_cast<void*>(slot(count_++))) Value(internedId);
        }
        // Whether `v` is one of this object's slots (and not a value in the caller's event).
        bool owns(const Value* v) const noexcept {
            const auto p = reinterpret_cast<std::uintptr_t>(v);
            const auto begin = reinterpret_cast<std::uintptr_t>(storage_);
            return p >= begin && p < begin + sizeof storage_;
        }

    private:
        Value* slot(std::size_t i) { return reinterpret_cast<Value*>(storage_ + i * sizeof(Value)); }
        alignas(Value) unsigned char storage_[kMaxSchemaAttrs * sizeof(Value)];
        std::size_t count_ = 0;
    };

    struct CandidateScan {
        // Each group's entries as a span, taken while scanCandidates() already has the vector's
        // header in cache for its size - walkCandidates() then reads only the entries. Holding
        // the vector itself made the walk load that header again per group, a cache miss that
        // dominated its time at high fan-out.
        std::vector<std::span<const GroupEntry>> candidateGroups;
        std::size_t idUpperBound = 0;
    };

    // Interns `event` and walks each dimension's tree exactly once, collecting a pointer to
    // every candidate group whose groupSig survives the isSubsetOf check plus a running upper
    // bound on the total candidate id count - identical to matchEvent()'s own former first pass,
    // moved here verbatim. `internedEvent`/`indexedStorage`/`indexed` are all caller-owned
    // out-params, not returned by value or built as locals here: `indexed` holds pointers
    // (`&pair.val`) directly into `internedEvent`'s own Value objects, and both `indexed` itself
    // and `indexedStorage` (the array `indexed` is a span over) must all stay alive through
    // walkCandidates() below, which is called from a DIFFERENT function than this one
    // (matchEvent()/matchEventEach()) - if `internedEvent` were a local here instead, `indexed`
    // would be left dangling into a destroyed stack frame the moment this function returns, a
    // real bug this exact refactor introduced once already (caught by this project's own
    // existing test suite immediately, before being committed - see git history). Keeping all
    // three as the CALLER's own locals, passed in by reference, is what keeps their lifetimes
    // tied to the caller's own stack frame instead of this one.
    // The schema dimension an event pair refers to - by name for an Event, by ordinal for an
    // IndexedEvent - or nullptr for one outside the schema (ignored, not an error).
    const DimensionIndex* dimensionFor(const EventPair& pair) const {
        auto dimIt = dimensions_.find(pair.attr);
        return dimIt == dimensions_.end() ? nullptr : &dimIt->second;
    }
    const DimensionIndex* dimensionFor(const IndexedEventPair& pair) const {
        return pair.index < dimsByIndex_.size() ? dimsByIndex_[pair.index] : nullptr;
    }

    template <typename EventT>
    CandidateScan scanCandidates(const EventT& event,
                                  InternedValues& internedVals,
                                  std::array<const Value*, kMaxSchemaAttrs>& indexedStorage,
                                  std::span<const Value*>& indexed) const {
        // Pass 0 - resolve the event against the schema, once per event attribute:
        // indexed[i] is the Value for the attribute with ordinal i (DimensionIndex::index), or
        // nullptr if the event lacks it - see matchSubscriptionIndexed's own comment in
        // predicate.hpp for why this replaces a per-(predicate, candidate) name scan.
        // String-typed values are replaced by their interned id (lookupForSearch: read-only, a
        // value no subscription ever referenced maps to StringInternTable::kSentinel rather
        // than allocating - see that class's own comment), written into `internedVals[i]`;
        // every other type points straight at the caller's own event value. Used for BOTH the
        // per-dimension PS-Tree lookup below AND the full-verification re-check of candidate
        // subscriptions - see insertSubscription's own comment for why the STORED subscription
        // has every predicate interned too.
        //
        // All three out-params are the CALLER's locals (matchEvent()/matchEventEach()), not
        // locals here: `indexed` points into `internedVals`/`event`, and walkCandidates() reads
        // it after this function returns - a dangling-pointer bug this refactor's predecessor
        // introduced once already (caught by the test suite, see git history). Nothing here is
        // shared across calls or threads - see StringInternTable's own comment for why a shared
        // scratch buffer would reintroduce a real race.
        //
        // This used to deep-copy the whole event (every attribute name and string value) to
        // intern it in place, and look each attribute up by name twice; now it is one hash
        // lookup per event attribute and no allocation at all.
        //
        // An attribute repeated in the event: the last occurrence wins, for the tree walk as
        // well as the full check (the walk used to visit every occurrence, which could report a
        // single-predicate subscription twice). Attributes outside the schema are ignored -
        // no predicate can reference one (insertSubscription rejects that).
        // dimensions_.size() <= kMaxSchemaAttrs is a whole-lifetime invariant, enforced once in
        // the constructor - no runtime check needed on this per-event path.
        indexed = std::span<const Value*>(indexedStorage.data(), dimensions_.size());
        std::fill(indexed.begin(), indexed.end(), nullptr);
        // Measured selectivity: one event in statsSampleInterval() records its values.
        if (takeStatsSample()) [[unlikely]] recordSampledEvent(event);
        for (const auto& pair : event) {
            const DimensionIndex* dimPtr = dimensionFor(pair);
            if (dimPtr == nullptr) continue; // outside the schema - ignore, not an error
            const DimensionIndex& dim = *dimPtr;
            if (dim.schema.type == ValueType::kString) {
                // An int64 is an id the caller already looked up (StringInternTable::
                // idForEvent()), used as it is; a string is looked up here. A repeated attribute
                // overwrites its dimension's slot (last occurrence wins); a slot in internedVals
                // is overwritten in place, never re-emplaced, so at most one is ever constructed
                // per dimension - and the caller's own event is never written to.
                const Value*& slot = indexed[dim.index];
                if (const auto* given = std::get_if<std::int64_t>(&pair.val)) {
                    if (slot != nullptr && internedVals.owns(slot)) {
                        *const_cast<Value*>(slot) = Value(*given);
                    } else {
                        slot = &pair.val;
                    }
                    continue;
                }
                const std::int64_t id =
                    dim.schema.stringIntern->lookupForSearch(std::get<std::string>(pair.val));
                if (slot != nullptr && internedVals.owns(slot)) {
                    *const_cast<Value*>(slot) = Value(id);
                } else {
                    slot = internedVals.emplace(id);
                }
            } else {
                indexed[dim.index] = &pair.val;
            }
        }

        // The event's dimension signature depends only on which dimensions are present and on
        // the leaf's DimSigLen (= bit width) - built lazily, once per distinct width, from the
        // precomputed name hashes, and kept for the two most recently used widths (leaves under
        // one dimension's tree mostly share one, so this nearly always hits). A width fits one
        // 64-bit word unless a leaf holds ~2^62 subscriptions (growThreshold), so the cache is
        // plain words - it used to hold two std::optional<DimSig>, 160 bytes zeroed per event.
        // Wider signatures take wideEventSig(), built per leaf.
        std::uint64_t sigWord[2] = {0, 0};
        std::size_t sigLen[2] = {0, 0}; // 0: empty (widths start at kInitialDimSigLen)
        std::size_t sigNext = 0;
        auto eventSigWord = [&](std::size_t dimSigLen) -> std::uint64_t {
            if (sigLen[0] == dimSigLen) return sigWord[0];
            if (sigLen[1] == dimSigLen) return sigWord[1];
            std::uint64_t word = 0;
            for (std::size_t i = 0; i < indexed.size(); ++i) {
                if (indexed[i] != nullptr) word |= DimSig::wordForHash(dimsByIndex_[i]->nameHash, dimSigLen);
            }
            sigLen[sigNext] = dimSigLen;
            sigWord[sigNext] = word;
            sigNext ^= 1;
            return word;
        };

        // Walk each present dimension's tree exactly once (matchPoint() is a real tree
        // traversal, not free - doing this twice to get a size hint up front would cost far
        // more than the push_back()s it's meant to save), collecting a pointer to every
        // candidate group whose groupSig survives the isSubsetOf check, plus a running upper
        // bound on the total number of candidate ids across all of them (ids.size() is O(1)).
        // candidateGroups' own growth is unreserved but cheap: one entry per matching *group*,
        // not per candidate id, so it stays small even when the id-level fan-out is large.
        CandidateScan scan;
        for (std::size_t i = 0; i < indexed.size(); ++i) {
            if (indexed[i] == nullptr) continue;
            const DimensionIndex& dim = *dimsByIndex_[i];
            // No subscription is indexed on this dimension: nothing to encode or walk. Its value
            // stays in `indexed` for the full check and the event's dimension signature. A count
            // in the DimensionIndex already being read - PSTree::empty() would touch its root.
            if (dim.placedSubs == 0) continue;
            ElementKey key = detail::encodeValue(*indexed[i], dim.schema);
            // A point can be covered by several buckets at once (an equality bucket plus any
            // number of ancestor range markers along its path - see ps_tree.hpp's
            // canonical-decomposition redesign), not just one leaf.
            dim.tree.forEachMatchingLeaf(key, [&](LeafNode* leaf) {
                if (leaf->userData == nullptr) return; // no subscription ever attached to this bucket
                const LeafGroupState& state = *static_cast<LeafGroupState*>(leaf->userData);
                if (state.dimSigLen <= 64) [[likely]] {
                    const std::uint64_t eventSig = eventSigWord(state.dimSigLen);
                    for (auto& [groupSig, ids] : state.groups) {
                        if (!groupSig.isSubsetOfWord(eventSig)) continue; // group needs a dimension this event doesn't have
                        scan.candidateGroups.emplace_back(ids.data(), ids.size());
                        prefetchGroup(ids);
                        scan.idUpperBound += ids.size();
                    }
                    return;
                }
                const DimSig eventSig = wideEventSig(indexed, state.dimSigLen);
                for (auto& [groupSig, ids] : state.groups) {
                    if (!groupSig.isSubsetOf(eventSig)) continue;
                    scan.candidateGroups.emplace_back(ids.data(), ids.size());
                    prefetchGroup(ids);
                    scan.idUpperBound += ids.size();
                }
            });
        }
        return scan;
    }

    // matchEvent()'s own former second pass, generalized: invokes visit(id) once per confirmed
    // match instead of always push_back-ing into a result vector. matchEvent(), matchEventEach(),
    // and matchEventCount() all funnel through this ONE loop so the fast-path/full-check branch
    // logic (and any future fix to it) can never drift between them - see GroupEntry's and
    // matchSubscriptionIndexedSkippingAccessPredicate's own comments for what each branch means.
    template <typename Visit>
    void walkCandidates(const CandidateScan& scan, std::span<const Value*> indexed,
                         Visit&& visit) const {
        for (std::span<const GroupEntry> ids : scan.candidateGroups) {
            for (const GroupEntry& entry : ids) {
                // Fast path: a single-predicate subscription whose sole predicate IS the
                // (skippable) access predicate is fully proven by matchPoint()'s own tree
                // walk alone - reached with ZERO dereference into subPtr/subscriptions_ at
                // all (see GroupEntry's own comment for why that dereference was, until
                // this change, the single hottest instruction in this whole function).
                if (entry.accIdxSkippable && entry.onlyPredicateIsAccess) {
                    visit(entry.id);
                    continue;
                }
                // Otherwise fall back to the full per-predicate check, skipping only the
                // access predicate's own re-check when it's one of the operators
                // buildLowLevel gives a real, value-specific tree placement to
                // (accIdxSkippable). kNe/kNotElemOf/kIsNotNull instead get a "matches
                // every leaf" catch-all there, so reaching this leaf proves nothing about
                // them - the sentinel index (sub.predicates.size(), never a valid
                // predicate index) means "skip nothing," falling back to the full check.
                std::size_t skipIdx = entry.accIdxSkippable
                    ? entry.accIdx : entry.subPtr->sub.predicates.size();
                if (matchSubscriptionIndexedSkippingAccessPredicate(
                        indexed, entry.subPtr->sub, skipIdx)) {
                    visit(entry.id);
                }
            }
        }
    }

    // Returns this leaf's LeafGroupState, allocating one on first touch.
    static LeafGroupState& groupStateFor(LeafNode* leaf) {
        if (leaf->userData == nullptr) leaf->userData = new LeafGroupState();
        return *static_cast<LeafGroupState*>(leaf->userData);
    }

    // Builds the low-level pstree::Predicate list for one access predicate (usually one
    // entry; kElemOf produces one kEq per literal value - see file-level comment). Pure and
    // deterministic from `pred`/`dim.schema` alone - exactly what guarantees insert and delete
    // (and, for delete, the later reclaim() pass - see deleteSubscription) all agree on the
    // identical decomposition.
    // Precondition: an ordering op (kLt/kLe/kGt/kGe/kBetween) against a string-typed dimension
    // is already rejected earlier, at selectAccPredIndex time - see that function's own comment
    // for why the check has to happen there and not here (this runs after
    // insertSubscription has already registered the subscription in subscriptions_).
    static std::vector<Predicate> buildLowLevel(DimensionIndex& dim, const SubPredicate& pred) {
        std::vector<Predicate> lowLevel;
        switch (pred.op) {
            case CmpOp::kLt: {
                auto prev = prevElementKey(dim.tree.shape(), detail::encodeValue(pred.vals.at(0), dim.schema));
                if (prev) lowLevel.push_back({Op::kLe, *prev, {}});
                break;
            }
            case CmpOp::kLe:
                lowLevel.push_back({Op::kLe, detail::encodeValue(pred.vals.at(0), dim.schema), {}});
                break;
            case CmpOp::kEq:
                lowLevel.push_back({Op::kEq, detail::encodeValue(pred.vals.at(0), dim.schema), {}});
                break;
            case CmpOp::kGt: {
                auto next = nextElementKey(dim.tree.shape(), detail::encodeValue(pred.vals.at(0), dim.schema));
                if (next) lowLevel.push_back({Op::kGe, *next, {}});
                break;
            }
            case CmpOp::kGe:
                lowLevel.push_back({Op::kGe, detail::encodeValue(pred.vals.at(0), dim.schema), {}});
                break;
            case CmpOp::kBetween:
                lowLevel.push_back({Op::kIn, detail::encodeValue(pred.vals.at(0), dim.schema),
                                     detail::encodeValue(pred.vals.at(1), dim.schema)});
                break;
            case CmpOp::kElemOf: {
                // Deduplicate by encoded key: kElemOf's set semantics mean a repeated
                // literal (['ee','ee']) must behave identically to a single one (['ee']).
                // Skipping this would insert kEq(V) twice for the same V, returning the
                // SAME leaf twice in the union below - and since insertSubscription's own
                // caller loop groups every entry in that union, the subscription would get
                // added to its own group twice, double-counting it in every future match.
                // Caught by test_pst_dynamic_stress.cpp generating exactly this case.
                std::vector<ElementKey> seen;
                for (auto& v : pred.vals) {
                    ElementKey key = detail::encodeValue(v, dim.schema);
                    if (std::find(seen.begin(), seen.end(), key) != seen.end()) continue;
                    seen.push_back(key);
                    lowLevel.push_back({Op::kEq, key, {}});
                }
                break;
            }
            case CmpOp::kNe:
            case CmpOp::kNotElemOf:
            case CmpOp::kIsNotNull:
                // "X is not null" as an access predicate means exactly "X is present" -
                // which is precisely the condition under which MatchEvent ever consults
                // this dimension's tree in the first place (its own per-pair loop only
                // visits dimensions the event actually has). So "matches every leaf" is
                // not just a safe fallback here, it's the CORRECT indexing: every event
                // that reaches this tree already satisfies kIsNotNull by construction.
                lowLevel.push_back({Op::kGe, detail::minKeyFor(dim.schema), {}});
                break;
            case CmpOp::kIsNull:
                // The opposite direction has no indexable meaning at all: "X is null"
                // only matches events where X is ABSENT, but MatchEvent structurally never
                // consults X's own tree for such events (there's no pair to route through).
                // Rejected by insertSubscription/deleteSubscription before this function is
                // ever reached when kIsNull would be the chosen access predicate (see their
                // own doc comments) - reaching this case means that guard was bypassed.
                throw std::logic_error(
                    "pstree: kIsNull cannot be used as an access predicate - "
                    "this should have been rejected before reaching buildLowLevel");
        }
        return lowLevel;
    }

    // Applies a pre-built low-level predicate list (insert or delete) and unions the affected
    // leaves - split out from buildLowLevel so deleteSubscription can hold onto the same
    // `lowLevel` it applied here and pass it again to reclaim() afterward (see there for why
    // that has to happen as a distinct, later step, not folded into this one).
    static std::vector<LeafNode*> applyLowLevel(DimensionIndex& dim, const std::vector<Predicate>& lowLevel, bool insert) {
        std::vector<LeafNode*> all;
        for (auto& p : lowLevel) {
            auto leaves = insert ? dim.tree.insertPredicate(p) : dim.tree.deletePredicate(p);
            all.insert(all.end(), leaves.begin(), leaves.end());
        }
        return all;
    }

    // Re-hashes every currently-grouped subscription at the leaf's NEW dimSigLen and
    // rebuilds the group map from scratch. Not given as pseudocode by the paper at all
    // (ReorganizeGroups is referenced by name only) - this is the natural, only-sensible
    // implementation of what it must do given the rest of Algorithm 4/6's own description.
    void reorganizeGroups(LeafGroupState& state) {
        std::vector<GroupEntry> allSubs;
        for (auto& [sig, ids] : state.groups) {
            allSubs.insert(allSubs.end(), ids.begin(), ids.end());
        }
        state.groups.clear();
        // Every field GroupEntry carries (accIdx/accIdxSkippable/onlyPredicateIsAccess) was
        // already computed once at insert time and never changes - re-hashing by DimSig is a
        // pure regrouping, so entries are copied whole rather than recomputed.
        for (auto& entry : allSubs) {
            DimSig sig = calculateDimSig(detail::dimSigDimensions(entry.subPtr->sub), state.dimSigLen);
            state.groups[sig].push_back(entry);
        }
    }

    // Side-list for subscriptions whose every predicate is kIsNull (see insertSubscription's
    // own comment) - keyed by one of the subscription's own kIsNull attributes (its
    // predicates[0].attr, arbitrarily but deterministically - see
    // walkNullOnlySubscriptions for why any single one is a correct trigger). NOT restricted to
    // known schema dimensions: an attribute a real event might carry but that was never
    // declared in this PSTDynamic's own schema is still a perfectly valid thing to test
    // presence/absence of (predicate.hpp's matchSubscription already handles this via a raw
    // findAttr scan, independent of any schema) - so the key here is a bare attribute name, not
    // a dimensions_ lookup. Pointers are into subscriptions_'s own element storage, same safety
    // argument as GroupEntry::subPtr (unordered_map never invalidates a reference/pointer to an
    // element except by erasing that exact element, which deleteSubscription always does only
    // after removing this bucket's own entry first).
    std::unordered_map<std::string, std::vector<const StoredSubscription*>> nullOnlySubsByTriggerAttr_;
    // Total count across every bucket above - tracked separately rather than summed on demand
    // so matchEvent() can size its result vector's one reserve() call without walking every
    // bucket per event (see matchEvent's own comment).
    std::size_t nullOnlySubCount_ = 0;

    // Full check for every null-only subscription (see insertSubscription's own comment) whose
    // trigger attribute is absent from `event` - a linear scan over what's normally a tiny
    // side-list, not tree indexing, since there is no tree bucket that could represent "this
    // dimension is absent" for MatchEvent's normal per-event-attribute walk to land on.
    //
    // Checked against the RAW `event` parameter, not the interned/schema-indexed copy
    // scanCandidates() builds: a null-only subscription's full verification
    // (predicate.hpp's matchSubscription) never evaluates a VALUE for any of its predicates -
    // only presence, via a plain findAttr scan - so string interning (which only ever rewrites
    // VALUES) has nothing to contribute here, and reusing the raw event avoids this function
    // needing scanCandidates' internal state at all.
    //
    // Keying each subscription by only ONE of its (possibly several) kIsNull attributes is
    // still a correct trigger, not a heuristic: if that one attribute is PRESENT, the
    // subscription can never match regardless of any other attribute's presence (a single
    // kIsNull predicate failing fails the whole conjunction) - so skipping the bucket
    // entirely in that case loses nothing. If it's ABSENT, the subscription might still match,
    // and the full matchSubscription() call below re-checks every one of its predicates
    // (including the trigger one) to confirm.
    template <typename Visit>
    void walkNullOnlySubscriptions(const Event& event, Visit&& visit) const {
        for (const auto& [triggerAttr, bucket] : nullOnlySubsByTriggerAttr_) {
            if (findAttr(event, triggerAttr) != nullptr) continue; // trigger present - can never match
            for (const StoredSubscription* subPtr : bucket) {
                if (matchSubscription(event, subPtr->sub)) visit(subPtr->sub.id);
            }
        }
    }

    // walkNullOnlySubscriptions() for an IndexedEvent, checking presence in scanCandidates()'s
    // schema-indexed array instead of the raw event. Equivalent: a null-only subscription tests
    // only presence, and every one of its attributes is in the schema (insertSubscription
    // rejects any other), so "absent from the event" and "nullptr in `indexed`" are the same.
    // Every subscription in one bucket shares its trigger attribute (its first predicate's).
    template <typename Visit>
    void walkNullOnlySubscriptionsIndexed(std::span<const Value* const> indexed, Visit&& visit) const {
        for (const auto& [triggerAttr, bucket] : nullOnlySubsByTriggerAttr_) {
            if (bucket.empty()) continue;
            const std::uint8_t trigger = bucket.front()->sub.predicates[0].attrIndex;
            if (trigger < indexed.size() && indexed[trigger] != nullptr) continue; // present - can never match
            for (const StoredSubscription* subPtr : bucket) {
                if (matchSubscriptionIndexed(indexed, subPtr->sub)) visit(subPtr->sub.id);
            }
        }
    }

    std::unordered_map<std::string, DimensionIndex> dimensions_;
    // dimsByIndex_[d.index] == &d for every dimension (see the constructor).
    std::vector<const DimensionIndex*> dimsByIndex_;
    std::unordered_map<std::uint64_t, StoredSubscription> subscriptions_;

    // Measured selectivity - see the comment above kStatSamples.
    std::uint32_t statsSampleInterval_ = kDefaultStatsSampleInterval;
    // The interval takeStatsSample() applies: 1 until kMinSampledEvents events are sampled, so
    // estimates (and the first reselection) are ready after that many events instead of
    // statsSampleInterval() times as many - ~15,600 at the default, all matched on static
    // choices before - then statsSampleInterval(). Written once (by recordSample), read per
    // event in place of statsSampleInterval_, so warm-up adds nothing to the per-event check.
    mutable std::atomic<std::uint32_t> activeSampleInterval_{1};
    // The one counter matching threads write (once per sampled event), alone on its cache line
    // so those writes never invalidate the read-only state every match reads.
    struct alignas(64) SampleCounter {
        std::atomic<std::uint64_t> n{0};
    };
    mutable SampleCounter sampledEvents_;
    std::atomic<std::uint64_t> nextReselectAt_{kMinSampledEvents};
    std::uint64_t statsSampledEvents_ = 0; // sampledEvents_ at the last refreshStats()
    // Stored tree-indexed subscriptions with more than one predicate: the only ones a
    // reselection can move.
    std::size_t multiPredicateSubs_ = 0;
};

} // namespace pstree
