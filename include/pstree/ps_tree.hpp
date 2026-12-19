#pragma once

// PS-Tree (Predicate Space Tree) - originally a direct transcription of the paper's own
// Algorithms 1-3 (leaf-chain boundary partitioning: a range predicate materializes coverage
// on every leaf between its boundary and the domain's edge). That approach is SUPERSEDED here
// for range operators (kGe/kGt/kLe/kLt/kIn) - not a transcription of the paper anymore for
// those - because it has a real, measured scaling problem: inserting a wide, unbounded range
// predicate ("price >= X" with X near the low end of the domain) is O(number of leaves
// currently covered), which grows with how many OTHER predicates have already been inserted
// on the same dimension (more predicates -> a more finely-partitioned, longer leaf chain).
// Measured via mrayva/nats_sidecar's own matching-engine benchmark at K=10,000 synthetic
// subscriptions (30% of which are a bare "price > X" with no other predicate, forcing it to
// be the access predicate): insert throughput fell to ~1.4% of a competing engine's, search
// throughput to ~15% - both degrading far worse than linearly with K.
//
// REPLACEMENT DESIGN: canonical ancestor markers on the existing digit-trie (the classical
// "canonical decomposition" technique for stabbing queries - the multiway/radix
// generalization of a segment tree - applied to the same fixed-length ElementKey digit
// sequence order_key.hpp already produces, most-significant digit first).
//
//   - Equality (kEq) moves to a plain hashmap (ElementKey -> LeafNode*) - it never had the
//     scaling problem (a point predicate is already O(1)) and doesn't need any trie walk.
//   - Range operators attach to O(depth) ANCESTOR nodes instead of O(leaves-covered) leaves.
//     Each InnerNode gains `geMarkers`/`leMarkers` (sorted threshold -> bucket maps - since the
//     encoding is most-significant-digit-first, a digit strictly exceeding a threshold at an
//     earlier level guarantees `>=` regardless of deeper digits, which is exactly why an
//     intermediate-level marker is always a pure prefix/suffix range, never an arbitrary
//     interval) plus a small `boundedMarkers` vector for the one genuinely-bounded case (kIn's
//     single "gap between lo's and hi's subtrees" marker - see insertBetween()).
//   - InsertPredicate(">=V"): walk V's digit path from the root (creating InnerNodes as
//     needed). At every level except the last: if V[level]+1 < radix[level], get-or-create a
//     geMarkers bucket at threshold V[level]+1 on the current node (marks every sibling
//     strictly greater than V[level] as unconditionally covered) and descend into child
//     V[level] to keep refining the "still exactly matches V" case. At the last level:
//     get-or-create a geMarkers bucket at threshold V[depth-1] itself (inclusive - no deeper
//     level to refine further). "<=V" is the exact mirror (leMarkers, guarded by
//     `V[level] > 0` before computing threshold V[level]-1 - `threshold` is uint16_t, and
//     omitting this guard when V[level]==0 would underflow to 65535 and silently corrupt
//     leMarkers). kGt/kLt keep the existing next/prevElementKey normalization to an adjacent
//     key, then kGe/kLe, unchanged.
//   - InsertPredicate(BETWEEN[lo,hi], kIn): lo==hi is a REQUIRED base case (not an
//     optimization) routed to the same equality hashmap as kEq - if lo==hi there is no level
//     where their digits diverge, so "the first level where they differ" is undefined for the
//     general algorithm below. Otherwise: find `lcaLevel` (first level where lo/hi digits
//     diverge); levels before it just descend together (no marker - the whole range agrees on
//     that shared prefix). If lcaLevel is the LAST level (depth-1), there is no deeper level to
//     refine into at all, so the whole range collapses to ONE inclusive boundedMarkers entry
//     [lo[lcaLevel], hi[lcaLevel]] at the lca node itself (a distinct, necessary case from the
//     one below - descending into "child loD" here would create a node with nothing correct to
//     attach to it, since geFrom/leFrom would immediately be called with startLevel==depth and
//     do nothing). Otherwise (lcaLevel < depth-1): one boundedMarkers entry
//     [lo[lcaLevel]+1, hi[lcaLevel]-1] on the shared node (if non-empty) covers everything
//     strictly between lo's and hi's subtrees as a whole; lo's own branch (child lo[lcaLevel])
//     gets the same GE-style decomposition rooted one level deeper (bounded above by hi
//     automatically, since it's entirely inside the lca's lo-side child); hi's branch
//     (child hi[lcaLevel]) gets the LE-style decomposition, symmetrically.
//   - MatchPoint(val): hashmap lookup for exact equality, plus a walk of val's digit path
//     collecting every geMarkers entry with threshold <= val[level] and every leMarkers entry
//     with threshold >= val[level] (both a sorted prefix/suffix scan via upper_bound/
//     lower_bound, not a linear scan) and any boundedMarkers match (linear scan - see the
//     residual-debt note below) at every node visited; stops descending once p[val[level]]
//     doesn't exist (nothing deeper could apply on this exact path - no node was ever created
//     past a point unless some insertion's own path needed it, and this query isn't following
//     any such insertion's path past this point).
//   - DeletePredicate re-runs the identical deterministic walk to find the same buckets and
//     decrement predCounter, throwing (not silently underflowing an unsigned counter) if the
//     expected bucket or inner-node path doesn't exist - deleting a predicate that was never
//     inserted, or double-deleting one. Buckets are DELIBERATELY NOT freed when predCounter
//     reaches zero (unlike an earlier draft of this design, which tried to - see the note on
//     destroy() below for why that's unsafe): PSTDynamic's own per-bucket group state
//     (LeafNode::userData) needs to still be readable/mutable by the CALLER after
//     insertPredicate/deletePredicate returns, and a caller only reads/updates a bucket's
//     userData strictly after seeing it in the returned list - freeing a zero-counter bucket
//     eagerly, inside this call, would leave that access reading freed memory. A zero-counter
//     "zombie" bucket costs a small, bounded amount of memory (mirroring the ORIGINAL leaf-
//     chain design's own deferred "MergeSpaces" stance - see git history - just for a different
//     underlying reason) and is otherwise harmless: MatchEvent finds it via matchPoint() same as
//     any other bucket, and an empty/all-decremented userData structure naturally contributes
//     nothing to a match.
//
// Complexity after this redesign: range insert/delete is O(depth) - a small per-attribute-type
// constant (16 for int64/double, <=128 for string, 1 for bool - see order_key.hpp), independent
// of how many other predicates exist on that dimension. Point query is
// O(depth * log(markers per node) + result-size) instead of exactly O(1), but no longer grows
// with the number of previously-inserted predicates on the wide-range side. Equality stays O(1).
//
// RESIDUAL DEBT, not silently forgotten: `boundedMarkers`' linear scan (both at insert/delete,
// finding-or-creating a matching (lo,hi) pair, and at query time, checking which contain a
// point) is NOT asymptotically optimized - if many kIn/BETWEEN predicates ever shared the same
// lca node, that node's scan would reintroduce an O(K)-shaped cost for that one operator
// specifically. This is out of scope for the fix here because kIn/BETWEEN is (a) not the
// operator the benchmark above found expensive (bare "price > X" access predicates are kGe, not
// kIn) and (b) not reachable at all from mrayva/nats_sidecar's own dialect translation today
// (confirmed: no kBetween references in that repo's pstree_dialect.{hpp,cpp}). If kIn ever
// becomes reachable or performance-critical, this is the place that would need its own
// interval-augmented structure (the same canonical-decomposition idea, one level deeper).
//
// A node's child links and ge/le markers are FlatDigitMaps (below): sorted, contiguous, with the
// first two entries inside the node itself. They used to be std::maps - one heap allocation per
// entry, so the match walk took a cache miss for every marker it visited and every child it
// followed. Numeric dimensions have radix 16, so a node holds at most 16 of each.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <string_view>
#include <vector>

#include "pstree/flat_hash_map.hpp"
#include "pstree/order_key.hpp"

namespace pstree {

// kGe/kEq/kLe/kIn are the paper's own pseudocode operators. kGt/kLt are supported by
// normalizing to kGe/kLe at an adjacent key (order_key.hpp's nextElementKey/prevElementKey),
// exactly as before this redesign - that normalization was never part of the scaling problem
// and needed no changes.
enum class Op {
    kGe, // >=
    kGt, // >
    kEq, // ==
    kLt, // <
    kLe, // <=
    kIn, // BETWEEN [lo, hi], both endpoints inclusive
};

// A predicate-space "bucket": how many currently-inserted low-level Predicates cover this
// exact space, plus an opaque slot for an upper layer's own per-bucket data (PSTDynamic
// attaches its dimension-signature group state here - see pst_dynamic.hpp). Not interpreted
// by PSTree itself. Every bucket is owned by exactly ONE container slot (the equality hashmap,
// or one specific InnerNode's geMarkers/leMarkers/boundedMarkers entry) - unlike the original
// leaf-chain design, buckets are never split or aliased across multiple owners, so there is no
// "which node currently points at this" back-reference bookkeeping needed anymore.
struct LeafNode {
    std::uint64_t predCounter = 0;
    void* userData = nullptr;
};

// A sorted digit -> pointer map in one contiguous array: the first kInline entries live inside
// the map itself (so inside its InnerNode), more move to the heap. The subset of std::map's
// interface PSTree uses. Insertion and erase shift entries, so - unlike std::map - a reference
// or iterator is invalidated by any later insertion or erase in the same map; PSTree only ever
// holds one across changes to OTHER nodes' maps. Not copyable or movable (nodes never move).
template <typename T>
class FlatDigitMap {
public:
    using value_type = std::pair<std::uint16_t, T>;
    using iterator = value_type*;
    using const_iterator = const value_type*;

    FlatDigitMap() noexcept = default;
    FlatDigitMap(const FlatDigitMap&) = delete;
    FlatDigitMap& operator=(const FlatDigitMap&) = delete;
    ~FlatDigitMap() {
        if (data_ != inline_) delete[] data_;
    }

    bool empty() const noexcept { return size_ == 0; }
    std::size_t size() const noexcept { return size_; }
    iterator begin() noexcept { return data_; }
    iterator end() noexcept { return data_ + size_; }
    const_iterator begin() const noexcept { return data_; }
    const_iterator end() const noexcept { return data_ + size_; }

    // First entry with key >= k / key > k. Linear: a node holds at most a radix's worth of
    // entries (16 for numeric dimensions), and a scan of contiguous keys beats a binary search
    // at that size.
    const_iterator lower_bound(std::uint16_t k) const noexcept {
        const_iterator it = begin();
        while (it != end() && it->first < k) ++it;
        return it;
    }
    const_iterator upper_bound(std::uint16_t k) const noexcept {
        const_iterator it = begin();
        while (it != end() && it->first <= k) ++it;
        return it;
    }
    iterator lower_bound(std::uint16_t k) noexcept { return const_cast<iterator>(std::as_const(*this).lower_bound(k)); }

    const_iterator find(std::uint16_t k) const noexcept {
        const_iterator it = lower_bound(k);
        return (it != end() && it->first == k) ? it : end();
    }
    iterator find(std::uint16_t k) noexcept { return const_cast<iterator>(std::as_const(*this).find(k)); }

    // The value for `k`, value-initialized (nullptr) and inserted in order if absent.
    T& operator[](std::uint16_t k) {
        iterator it = lower_bound(k);
        if (it != end() && it->first == k) return it->second;
        const std::size_t at = static_cast<std::size_t>(it - begin());
        if (size_ == capacity_) grow();
        for (std::size_t i = size_; i > at; --i) data_[i] = data_[i - 1];
        data_[at] = value_type{k, T{}};
        ++size_;
        return data_[at].second;
    }

    iterator erase(iterator pos) noexcept {
        for (iterator it = pos; it + 1 != end(); ++it) *it = *(it + 1);
        --size_;
        return pos;
    }

private:
    static constexpr std::uint32_t kInline = 2;

    void grow() {
        const std::uint32_t cap = capacity_ * 2;
        auto* bigger = new value_type[cap];
        for (std::uint32_t i = 0; i < size_; ++i) bigger[i] = data_[i];
        if (data_ != inline_) delete[] data_;
        data_ = bigger;
        capacity_ = cap;
    }

    value_type* data_ = inline_;
    std::uint32_t size_ = 0;
    std::uint32_t capacity_ = kInline;
    value_type inline_[kInline];
};

struct InnerNode {
    FlatDigitMap<InnerNode*> p;                                                   // child nodes, by digit
    FlatDigitMap<LeafNode*> geMarkers;                                            // threshold -> bucket: "digit >= threshold" covers
    FlatDigitMap<LeafNode*> leMarkers;                                            // threshold -> bucket: "digit <= threshold" covers
    std::vector<std::tuple<std::uint16_t, std::uint16_t, LeafNode*>> boundedMarkers; // {lo, hi, bucket}: "lo <= digit <= hi" covers
};

// A predicate's single insertion/deletion unit: one attribute (handled by the caller, one
// PSTree per dimension), one operator, one or two values (kIn uses both vals0/vals1 as
// [lo, hi]; every other op uses vals0 only). Unchanged by this redesign.
struct Predicate {
    Op op;
    ElementKey vals0;
    ElementKey vals1; // only meaningful for Op::kIn
};

namespace detail {
struct ElementKeyHash {
    // Runs for every event dimension on the match path (the equality-bucket lookup in
    // forEachMatchingLeaf) - see ElementKey::digitHash() for why it is hand-rolled. (Before
    // that it was std::hash<std::string_view> over the digits' bytes, and before that a
    // digit-by-digit combine: a serial dependency chain over all 16 digits of a 64-bit value.)
    std::size_t operator()(const ElementKey& k) const noexcept { return k.digitHash(); }
};
} // namespace detail

class PSTree {
public:
    // Invoked when a bucket is freed (tree destruction only - see the file-level comment on
    // why buckets are never freed early, on decrement). Defaults to a no-op; a PSTree
    // constructed without one behaves exactly as if userData didn't exist at all.
    using DestroyUserData = std::function<void(void*)>;

    explicit PSTree(KeyShape shape, DestroyUserData destroyUserData = {})
        : shape_(std::move(shape)), destroyUserData_(std::move(destroyUserData)) {
        root_ = new InnerNode();
    }

    ~PSTree() { destroy(); }

    PSTree(const PSTree&) = delete;
    PSTree& operator=(const PSTree&) = delete;

    // Returns every bucket now covering `pred` (predCounter already incremented on each) -
    // see the file-level comment for the per-operator decomposition. kGt/kLt at the largest/
    // smallest representable value (no adjacent key to normalize to) correctly match nothing,
    // returning an empty vector without touching the tree.
    std::vector<LeafNode*> insertPredicate(const Predicate& pred) {
        switch (pred.op) {
            case Op::kEq:
                return {insertEq(pred.vals0)};
            case Op::kGe:
                return insertGe(pred.vals0);
            case Op::kGt: {
                auto next = nextElementKey(shape_, pred.vals0);
                if (!next) return {};
                return insertGe(*next);
            }
            case Op::kLe:
                return insertLe(pred.vals0);
            case Op::kLt: {
                auto prev = prevElementKey(shape_, pred.vals0);
                if (!prev) return {};
                return insertLe(*prev);
            }
            case Op::kIn:
                return insertBetween(pred.vals0, pred.vals1);
        }
        return {};
    }

    // Locates every bucket whose predicate space covers `val`.
    std::vector<LeafNode*> matchPoint(const ElementKey& val) const {
        std::vector<LeafNode*> results;
        forEachMatchingLeaf(val, [&results](LeafNode* leaf) { results.push_back(leaf); });
        return results;
    }

    // matchPoint() without the result vector: calls visit(leaf) for every covering bucket, in
    // the same order - the per-event match path uses this (one vector allocation per event
    // dimension saved).
    template <typename Visit>
    void forEachMatchingLeaf(const ElementKey& val, Visit&& visit) const {
        // No equality bucket at all - common for a dimension only ranges reference: skip
        // hashing the key for a lookup that cannot hit.
        if (LeafNode* const* eq = equality_.find(val)) visit(*eq);

        const InnerNode* node = root_;
        for (std::size_t level = 0; level < val.size() && node != nullptr; ++level) {
            std::uint16_t d = val[level];
            auto geEnd = node->geMarkers.upper_bound(d);
            for (auto it = node->geMarkers.begin(); it != geEnd; ++it) visit(it->second);
            auto leBegin = node->leMarkers.lower_bound(d);
            for (auto it = leBegin; it != node->leMarkers.end(); ++it) visit(it->second);
            for (auto& entry : node->boundedMarkers) {
                if (std::get<0>(entry) <= d && d <= std::get<1>(entry)) visit(std::get<2>(entry));
            }
            auto childIt = node->p.find(d);
            node = (childIt != node->p.end()) ? childIt->second : nullptr;
        }
    }

    // True when forEachMatchingLeaf() can visit nothing for any key: no equality bucket, and the
    // root has no child and no marker. Conservative - buckets deletePredicate() emptied but
    // reclaim() hasn't freed yet still count - so skipping a walk when this holds never
    // changes what a lookup reports.
    bool empty() const noexcept {
        return equality_.empty() && root_->p.empty() && root_->geMarkers.empty() &&
               root_->leMarkers.empty() && root_->boundedMarkers.empty();
    }

    // Decrements predCounter on every bucket `pred` covers (throwing, not silently
    // underflowing, if a bucket or inner-node path the deterministic decomposition expects to
    // find doesn't exist - deleting a predicate that was never inserted, or double-deleting
    // one). Returns every bucket touched, in the same shape insertPredicate would have
    // produced for the identical `pred`. Buckets are not freed here - see the file-level
    // comment; call reclaim() with the same `pred` once the caller is done reading every
    // returned bucket's userData, to actually free any that reached zero.
    std::vector<LeafNode*> deletePredicate(const Predicate& pred) {
        switch (pred.op) {
            case Op::kEq:
                return {deleteEq(pred.vals0)};
            case Op::kGe:
                return deleteGe(pred.vals0);
            case Op::kGt: {
                auto next = nextElementKey(shape_, pred.vals0);
                if (!next) return {};
                return deleteGe(*next);
            }
            case Op::kLe:
                return deleteLe(pred.vals0);
            case Op::kLt: {
                auto prev = prevElementKey(shape_, pred.vals0);
                if (!prev) return {};
                return deleteLe(*prev);
            }
            case Op::kIn:
                return deleteBetween(pred.vals0, pred.vals1);
        }
        return {};
    }

    // Frees every zero-predCounter bucket `pred`'s decomposition touches, and prunes any
    // InnerNode left with no children and no markers as a result (walking back up along the
    // same path) - the actual space-reclamation half of what deletePredicate defers. See the
    // file-level comment's "zombie bucket" note for why this MUST be a separate call, invoked
    // only once the caller is completely done reading every bucket deletePredicate returned
    // (its own userData in particular) for THIS predicate - calling it any earlier is exactly
    // the use-after-free deletePredicate itself avoids by not freeing inline.
    //
    // Deliberately tolerant, unlike deletePredicate: re-walks the identical deterministic path,
    // but a missing bucket/child along the way just means "nothing left to reclaim here" (already
    // freed by an earlier reclaim() call, e.g. a sibling predicate from the same kElemOf
    // decomposition sharing a path prefix), not an error - safe to call multiple times, or on a
    // predicate whose buckets never accumulated any zero-counter garbage in the first place.
    void reclaim(const Predicate& pred) {
        switch (pred.op) {
            case Op::kEq:
                reclaimEq(pred.vals0);
                return;
            case Op::kGe:
                reclaimGeTop(pred.vals0);
                return;
            case Op::kGt: {
                auto next = nextElementKey(shape_, pred.vals0);
                if (next) reclaimGeTop(*next);
                return;
            }
            case Op::kLe:
                reclaimLeTop(pred.vals0);
                return;
            case Op::kLt: {
                auto prev = prevElementKey(shape_, pred.vals0);
                if (prev) reclaimLeTop(*prev);
                return;
            }
            case Op::kIn:
                reclaimBetween(pred.vals0, pred.vals1);
                return;
        }
    }

    const KeyShape& shape() const { return shape_; }
    InnerNode* root() const { return root_; }

private:
    KeyShape shape_;
    InnerNode* root_;
    DestroyUserData destroyUserData_;
    // Probed once per event per walked dimension - see flat_hash_map.hpp for why it isn't a
    // std::unordered_map. An empty one (a dimension only ranges reference) skips the hash.
    FlatHashMap<ElementKey, LeafNode*, detail::ElementKeyHash> equality_;

    std::uint32_t levelRadix(std::size_t level) const { return shape_.radix.at(level); }
    static LeafNode* newBucket() { return new LeafNode(); }

    LeafNode* insertEq(const ElementKey& v) {
        LeafNode*& bucket = *equality_.tryEmplace(v).first;
        if (bucket == nullptr) bucket = newBucket();
        bucket->predCounter++;
        return bucket;
    }

    LeafNode* deleteEq(const ElementKey& v) {
        LeafNode** bucket = equality_.find(v);
        if (bucket == nullptr || (*bucket)->predCounter == 0) {
            throw std::logic_error(
                "pstree: DeletePredicate would underflow an equality bucket's predCounter - "
                "deleting a predicate that was never inserted, or double-deleting one");
        }
        (*bucket)->predCounter -= 1;
        return *bucket;
    }

    static LeafNode* decrementBucket(FlatDigitMap<LeafNode*>& markers, std::uint16_t threshold) {
        auto it = markers.find(threshold);
        if (it == markers.end() || it->second->predCounter == 0) {
            throw std::logic_error(
                "pstree: DeletePredicate would underflow a bucket's predCounter - deleting a "
                "predicate that was never inserted, or double-deleting one");
        }
        it->second->predCounter -= 1;
        return it->second;
    }

    // GE-style decomposition rooted at an arbitrary (node, level) - used both for a top-level
    // ">=V" (rooted at the tree's actual root, level 0) and for kIn's lo-branch (rooted one
    // level past the lca node). See the file-level comment for the per-level guard/threshold
    // derivation.
    std::vector<LeafNode*> geFrom(InnerNode* startNode, const ElementKey& v, std::size_t startLevel) {
        std::vector<LeafNode*> result;
        InnerNode* node = startNode;
        const std::size_t depth = v.size();
        for (std::size_t level = startLevel; level < depth; ++level) {
            std::uint16_t d = v[level];
            if (level == depth - 1) {
                LeafNode*& bucket = node->geMarkers[d];
                if (bucket == nullptr) bucket = newBucket();
                bucket->predCounter++;
                result.push_back(bucket);
            } else {
                if (static_cast<std::uint32_t>(d) + 1 < levelRadix(level)) {
                    LeafNode*& bucket = node->geMarkers[static_cast<std::uint16_t>(d + 1)];
                    if (bucket == nullptr) bucket = newBucket();
                    bucket->predCounter++;
                    result.push_back(bucket);
                }
                InnerNode*& child = node->p[d];
                if (child == nullptr) child = new InnerNode();
                node = child;
            }
        }
        return result;
    }

    // LE-style mirror of geFrom - guarded by `d > 0` (not `d + 1 < radix`), since it marks
    // siblings strictly LESS than d, and threshold is unsigned (d==0 has no valid "d-1").
    std::vector<LeafNode*> leFrom(InnerNode* startNode, const ElementKey& v, std::size_t startLevel) {
        std::vector<LeafNode*> result;
        InnerNode* node = startNode;
        const std::size_t depth = v.size();
        for (std::size_t level = startLevel; level < depth; ++level) {
            std::uint16_t d = v[level];
            if (level == depth - 1) {
                LeafNode*& bucket = node->leMarkers[d];
                if (bucket == nullptr) bucket = newBucket();
                bucket->predCounter++;
                result.push_back(bucket);
            } else {
                if (d > 0) {
                    LeafNode*& bucket = node->leMarkers[static_cast<std::uint16_t>(d - 1)];
                    if (bucket == nullptr) bucket = newBucket();
                    bucket->predCounter++;
                    result.push_back(bucket);
                }
                InnerNode*& child = node->p[d];
                if (child == nullptr) child = new InnerNode();
                node = child;
            }
        }
        return result;
    }

    // Delete-side mirrors of geFrom/leFrom: find (never create) the same path/buckets a
    // matching insert would have produced, decrementing instead of incrementing. Throws if the
    // deterministic walk expects a bucket or inner-node path that isn't there.
    std::vector<LeafNode*> geFromDelete(InnerNode* startNode, const ElementKey& v, std::size_t startLevel) {
        std::vector<LeafNode*> result;
        InnerNode* node = startNode;
        const std::size_t depth = v.size();
        for (std::size_t level = startLevel; level < depth; ++level) {
            std::uint16_t d = v[level];
            if (level == depth - 1) {
                result.push_back(decrementBucket(node->geMarkers, d));
            } else {
                if (static_cast<std::uint32_t>(d) + 1 < levelRadix(level)) {
                    result.push_back(decrementBucket(node->geMarkers, static_cast<std::uint16_t>(d + 1)));
                }
                auto it = node->p.find(d);
                if (it == node->p.end()) {
                    throw std::logic_error(
                        "pstree: DeletePredicate could not find the expected inner-node path - "
                        "deleting a predicate that was never inserted, or double-deleting one");
                }
                node = it->second;
            }
        }
        return result;
    }

    std::vector<LeafNode*> leFromDelete(InnerNode* startNode, const ElementKey& v, std::size_t startLevel) {
        std::vector<LeafNode*> result;
        InnerNode* node = startNode;
        const std::size_t depth = v.size();
        for (std::size_t level = startLevel; level < depth; ++level) {
            std::uint16_t d = v[level];
            if (level == depth - 1) {
                result.push_back(decrementBucket(node->leMarkers, d));
            } else {
                if (d > 0) {
                    result.push_back(decrementBucket(node->leMarkers, static_cast<std::uint16_t>(d - 1)));
                }
                auto it = node->p.find(d);
                if (it == node->p.end()) {
                    throw std::logic_error(
                        "pstree: DeletePredicate could not find the expected inner-node path - "
                        "deleting a predicate that was never inserted, or double-deleting one");
                }
                node = it->second;
            }
        }
        return result;
    }

    std::vector<LeafNode*> insertGe(const ElementKey& v) { return geFrom(root_, v, 0); }
    std::vector<LeafNode*> insertLe(const ElementKey& v) { return leFrom(root_, v, 0); }
    std::vector<LeafNode*> deleteGe(const ElementKey& v) { return geFromDelete(root_, v, 0); }
    std::vector<LeafNode*> deleteLe(const ElementKey& v) { return leFromDelete(root_, v, 0); }

    static LeafNode* getOrCreateBoundedBucket(InnerNode* node, std::uint16_t lo, std::uint16_t hi) {
        for (auto& entry : node->boundedMarkers) {
            if (std::get<0>(entry) == lo && std::get<1>(entry) == hi) return std::get<2>(entry);
        }
        LeafNode* bucket = newBucket();
        node->boundedMarkers.emplace_back(lo, hi, bucket);
        return bucket;
    }

    static LeafNode* decrementBoundedBucket(InnerNode* node, std::uint16_t lo, std::uint16_t hi) {
        for (auto& entry : node->boundedMarkers) {
            if (std::get<0>(entry) == lo && std::get<1>(entry) == hi) {
                LeafNode* bucket = std::get<2>(entry);
                if (bucket->predCounter == 0) {
                    throw std::logic_error(
                        "pstree: DeletePredicate would underflow a bounded bucket's predCounter - "
                        "deleting a predicate that was never inserted, or double-deleting one");
                }
                bucket->predCounter -= 1;
                return bucket;
            }
        }
        throw std::logic_error(
            "pstree: DeletePredicate could not find the expected bounded marker (kIn) - "
            "deleting a predicate that was never inserted, or double-deleting one");
    }

    // BETWEEN[lo,hi] (kIn) - see the file-level comment for the full derivation, including why
    // lo==hi and "lca is the last level" are both required (not optional) base cases.
    std::vector<LeafNode*> insertBetween(const ElementKey& lo, const ElementKey& hi) {
        if (lo == hi) return {insertEq(lo)};
        const std::size_t depth = lo.size();
        std::size_t lcaLevel = 0;
        while (lcaLevel < depth && lo[lcaLevel] == hi[lcaLevel]) ++lcaLevel;

        InnerNode* node = root_;
        for (std::size_t level = 0; level < lcaLevel; ++level) {
            InnerNode*& child = node->p[lo[level]];
            if (child == nullptr) child = new InnerNode();
            node = child;
        }

        std::uint16_t loD = lo[lcaLevel];
        std::uint16_t hiD = hi[lcaLevel]; // hiD > loD guaranteed: shared prefix through lcaLevel-1, lo < hi overall

        if (lcaLevel == depth - 1) {
            // No deeper level exists to refine "digit == loD"/"digit == hiD" further - the
            // whole range collapses to one inclusive bounded marker at the lca node itself.
            LeafNode* bucket = getOrCreateBoundedBucket(node, loD, hiD);
            bucket->predCounter++;
            return {bucket};
        }

        std::vector<LeafNode*> result;
        if (static_cast<std::uint32_t>(loD) + 1 <= static_cast<std::uint32_t>(hiD) - 1) {
            LeafNode* bucket = getOrCreateBoundedBucket(
                node, static_cast<std::uint16_t>(loD + 1), static_cast<std::uint16_t>(hiD - 1));
            bucket->predCounter++;
            result.push_back(bucket);
        }

        InnerNode*& loChild = node->p[loD];
        if (loChild == nullptr) loChild = new InnerNode();
        auto loResults = geFrom(loChild, lo, lcaLevel + 1);
        result.insert(result.end(), loResults.begin(), loResults.end());

        InnerNode*& hiChild = node->p[hiD];
        if (hiChild == nullptr) hiChild = new InnerNode();
        auto hiResults = leFrom(hiChild, hi, lcaLevel + 1);
        result.insert(result.end(), hiResults.begin(), hiResults.end());

        return result;
    }

    std::vector<LeafNode*> deleteBetween(const ElementKey& lo, const ElementKey& hi) {
        if (lo == hi) return {deleteEq(lo)};
        const std::size_t depth = lo.size();
        std::size_t lcaLevel = 0;
        while (lcaLevel < depth && lo[lcaLevel] == hi[lcaLevel]) ++lcaLevel;

        InnerNode* node = root_;
        for (std::size_t level = 0; level < lcaLevel; ++level) {
            auto it = node->p.find(lo[level]);
            if (it == node->p.end()) {
                throw std::logic_error(
                    "pstree: DeletePredicate could not find the expected inner-node path (kIn) - "
                    "deleting a predicate that was never inserted, or double-deleting one");
            }
            node = it->second;
        }

        std::uint16_t loD = lo[lcaLevel];
        std::uint16_t hiD = hi[lcaLevel];

        if (lcaLevel == depth - 1) {
            return {decrementBoundedBucket(node, loD, hiD)};
        }

        std::vector<LeafNode*> result;
        if (static_cast<std::uint32_t>(loD) + 1 <= static_cast<std::uint32_t>(hiD) - 1) {
            result.push_back(decrementBoundedBucket(
                node, static_cast<std::uint16_t>(loD + 1), static_cast<std::uint16_t>(hiD - 1)));
        }

        auto loIt = node->p.find(loD);
        if (loIt == node->p.end()) {
            throw std::logic_error(
                "pstree: DeletePredicate could not find the expected lo-branch path (kIn) - "
                "deleting a predicate that was never inserted, or double-deleting one");
        }
        auto loResults = geFromDelete(loIt->second, lo, lcaLevel + 1);
        result.insert(result.end(), loResults.begin(), loResults.end());

        auto hiIt = node->p.find(hiD);
        if (hiIt == node->p.end()) {
            throw std::logic_error(
                "pstree: DeletePredicate could not find the expected hi-branch path (kIn) - "
                "deleting a predicate that was never inserted, or double-deleting one");
        }
        auto hiResults = leFromDelete(hiIt->second, hi, lcaLevel + 1);
        result.insert(result.end(), hiResults.begin(), hiResults.end());

        return result;
    }

    // Frees `bucket` (calling destroyUserData_ first) and erases it from `markers` iff its
    // predCounter has reached zero - i.e. no predicate, from this delete or any other still-live
    // one, references it anymore. A missing threshold is silently ignored (see reclaim()'s own
    // tolerance note).
    void freeMarkerIfZero(FlatDigitMap<LeafNode*>& markers, std::uint16_t threshold) {
        auto it = markers.find(threshold);
        if (it == markers.end()) return;
        if (it->second->predCounter != 0) return;
        if (destroyUserData_) destroyUserData_(it->second->userData);
        delete it->second;
        markers.erase(it);
    }

    void freeBoundedMarkerIfZero(InnerNode* node, std::uint16_t lo, std::uint16_t hi) {
        for (auto it = node->boundedMarkers.begin(); it != node->boundedMarkers.end(); ++it) {
            if (std::get<0>(*it) != lo || std::get<1>(*it) != hi) continue;
            LeafNode* bucket = std::get<2>(*it);
            if (bucket->predCounter == 0) {
                if (destroyUserData_) destroyUserData_(bucket->userData);
                delete bucket;
                node->boundedMarkers.erase(it);
            }
            return;
        }
    }

    static bool nodeIsEmpty(const InnerNode* node) {
        return node->p.empty() && node->geMarkers.empty() && node->leMarkers.empty() &&
               node->boundedMarkers.empty();
    }

    void reclaimEq(const ElementKey& v) {
        LeafNode** bucket = equality_.find(v);
        if (bucket == nullptr || (*bucket)->predCounter != 0) return;
        LeafNode* doomed = *bucket;
        equality_.erase(v);
        if (destroyUserData_) destroyUserData_(doomed->userData);
        delete doomed;
    }

    // Mirrors geFrom's own top-down walk, but recurses to the deepest level FIRST so it can
    // prune a now-fully-empty child (no markers, no children of its own) on the way back up,
    // exactly like a normal post-order tree-node reclaim. Returns whether `node` itself ends up
    // empty afterward, so the CALLER (one level up, or reclaimGeTop for the root) can decide
    // whether the edge leading to `node` should be pruned too - root is never pruned (there is
    // no edge leading to it).
    bool reclaimGe(InnerNode* node, const ElementKey& v, std::size_t level) {
        const std::size_t depth = v.size();
        std::uint16_t d = v[level];
        if (level == depth - 1) {
            freeMarkerIfZero(node->geMarkers, d);
        } else {
            auto childIt = node->p.find(d);
            if (childIt != node->p.end()) {
                if (reclaimGe(childIt->second, v, level + 1)) {
                    delete childIt->second;
                    node->p.erase(childIt);
                }
            }
            if (static_cast<std::uint32_t>(d) + 1 < levelRadix(level)) {
                freeMarkerIfZero(node->geMarkers, static_cast<std::uint16_t>(d + 1));
            }
        }
        return nodeIsEmpty(node);
    }

    bool reclaimLe(InnerNode* node, const ElementKey& v, std::size_t level) {
        const std::size_t depth = v.size();
        std::uint16_t d = v[level];
        if (level == depth - 1) {
            freeMarkerIfZero(node->leMarkers, d);
        } else {
            auto childIt = node->p.find(d);
            if (childIt != node->p.end()) {
                if (reclaimLe(childIt->second, v, level + 1)) {
                    delete childIt->second;
                    node->p.erase(childIt);
                }
            }
            if (d > 0) {
                freeMarkerIfZero(node->leMarkers, static_cast<std::uint16_t>(d - 1));
            }
        }
        return nodeIsEmpty(node);
    }

    void reclaimGeTop(const ElementKey& v) { reclaimGe(root_, v, 0); }
    void reclaimLeTop(const ElementKey& v) { reclaimLe(root_, v, 0); }

    // BETWEEN's own mirror of reclaimGe/reclaimLe - see insertBetween/deleteBetween for the
    // lcaLevel derivation this follows exactly. `reclaimBetweenPrefix` walks the shared
    // lo[0..lcaLevel) descend-only prefix (no marker at those levels, same as insert/delete),
    // recursing to the lca node first so the prefix can be pruned bottom-up same as reclaimGe/Le.
    bool reclaimBetweenAtLca(InnerNode* node, const ElementKey& lo, const ElementKey& hi, std::size_t lcaLevel) {
        const std::size_t depth = lo.size();
        std::uint16_t loD = lo[lcaLevel];
        std::uint16_t hiD = hi[lcaLevel];

        if (lcaLevel == depth - 1) {
            freeBoundedMarkerIfZero(node, loD, hiD);
            return nodeIsEmpty(node);
        }

        if (static_cast<std::uint32_t>(loD) + 1 <= static_cast<std::uint32_t>(hiD) - 1) {
            freeBoundedMarkerIfZero(node, static_cast<std::uint16_t>(loD + 1), static_cast<std::uint16_t>(hiD - 1));
        }

        auto loIt = node->p.find(loD);
        if (loIt != node->p.end()) {
            if (reclaimGe(loIt->second, lo, lcaLevel + 1)) {
                delete loIt->second;
                node->p.erase(loIt);
            }
        }
        auto hiIt = node->p.find(hiD);
        if (hiIt != node->p.end()) {
            if (reclaimLe(hiIt->second, hi, lcaLevel + 1)) {
                delete hiIt->second;
                node->p.erase(hiIt);
            }
        }
        return nodeIsEmpty(node);
    }

    bool reclaimBetweenPrefix(InnerNode* node, const ElementKey& lo, const ElementKey& hi,
                               std::size_t level, std::size_t lcaLevel) {
        if (level == lcaLevel) {
            return reclaimBetweenAtLca(node, lo, hi, lcaLevel);
        }
        std::uint16_t d = lo[level]; // == hi[level] below lcaLevel, by lcaLevel's own definition
        auto childIt = node->p.find(d);
        if (childIt != node->p.end()) {
            if (reclaimBetweenPrefix(childIt->second, lo, hi, level + 1, lcaLevel)) {
                delete childIt->second;
                node->p.erase(childIt);
            }
        }
        return nodeIsEmpty(node);
    }

    void reclaimBetween(const ElementKey& lo, const ElementKey& hi) {
        if (lo == hi) {
            reclaimEq(lo);
            return;
        }
        const std::size_t depth = lo.size();
        std::size_t lcaLevel = 0;
        while (lcaLevel < depth && lo[lcaLevel] == hi[lcaLevel]) ++lcaLevel;
        reclaimBetweenPrefix(root_, lo, hi, 0, lcaLevel);
    }

    void destroy() {
        equality_.forEach([this](const ElementKey&, LeafNode* bucket) {
            if (destroyUserData_) destroyUserData_(bucket->userData);
            delete bucket;
        });
        equality_.clear();
        destroyInner(root_);
        root_ = nullptr;
    }

    void destroyInner(InnerNode* node) {
        if (node == nullptr) return;
        for (auto& [threshold, bucket] : node->geMarkers) {
            if (destroyUserData_) destroyUserData_(bucket->userData);
            delete bucket;
        }
        for (auto& [threshold, bucket] : node->leMarkers) {
            if (destroyUserData_) destroyUserData_(bucket->userData);
            delete bucket;
        }
        for (auto& entry : node->boundedMarkers) {
            if (destroyUserData_) destroyUserData_(std::get<2>(entry)->userData);
            delete std::get<2>(entry);
        }
        for (auto& [digit, child] : node->p) {
            destroyInner(child);
        }
        delete node;
    }
};

} // namespace pstree
