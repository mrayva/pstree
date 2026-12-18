// Randomized property-based test for PSTDynamic: a sequence of random insert/delete
// subscription operations (multiple predicates each, mixed types and operators), checked
// after every step against a brute-force oracle - directly evaluate every currently-active
// subscription against a random event via matchSubscription(), bypassing PSTDynamic's own
// indexing entirely. This is the same discipline that caught a real, deep bug in PS-Tree
// itself (see ps_tree.hpp's file-level comment #3 and the project's commit history) - the
// hand-picked Fig. 3 worked example alone would not have been enough to catch an analogous
// class of bug here either. Fixed seed for reproducibility.

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "pstree/pst_dynamic.hpp"

namespace {

int g_failures = 0;

void require(bool cond, const std::string& message) {
    if (!cond) {
        std::cerr << "FAIL: " << message << "\n";
        g_failures++;
    }
}

struct Dim {
    std::string name;
    pstree::ValueType type;
    std::int32_t decimalScale = 0; // meaningful only for type == kDecimal
};

std::vector<Dim> makeDims() {
    return {
        {"i0", pstree::ValueType::kInteger}, {"i1", pstree::ValueType::kInteger}, {"i2", pstree::ValueType::kInteger},
        {"f0", pstree::ValueType::kFloat}, {"f1", pstree::ValueType::kFloat},
        {"b0", pstree::ValueType::kBoolean},
        {"s0", pstree::ValueType::kString}, {"s1", pstree::ValueType::kString},
        // Deliberately skewed-cardinality pair (s_narrow: 5 real values, s_wide: 100) - mirrors
        // the shape of a real bug found via a downstream benchmark (see pst_dynamic.hpp's own
        // file-level comment): a subscription with kElemOf predicates on BOTH of these should
        // let selectAccPredIndex()'s observed-cardinality tie-break get meaningfully exercised
        // by this test's randomized insert/delete/match differential checking, not just by the
        // one hand-crafted regression test in test_pst_dynamic.cpp.
        {"s_narrow", pstree::ValueType::kString}, {"s_wide", pstree::ValueType::kString},
        // Native DECIMAL32/64/128/256 support: two dims with DIFFERENT canonical scales, folded
        // into the same randomized insert/delete/match differential every other type already
        // gets - a real bug in Int256Codec's multi-limb encoding, or in predicate.hpp's new
        // kDecimal dispatch, would show up here as a genuine mismatch against the brute-force
        // oracle, not something both sides could coincidentally share.
        {"d0", pstree::ValueType::kDecimal, 2}, {"d1", pstree::ValueType::kDecimal, 4},
    };
}

std::vector<pstree::AttrSchema> makeSchema(const std::vector<Dim>& dims) {
    std::vector<pstree::AttrSchema> schema;
    for (auto& d : dims) schema.push_back({d.name, d.type, 8, nullptr, d.decimalScale});
    return schema;
}

pstree::Value randomValue(const Dim& dim, std::mt19937& rng) {
    switch (dim.type) {
        case pstree::ValueType::kInteger: {
            std::uniform_int_distribution<std::int64_t> d(-20, 20);
            return pstree::Value(d(rng));
        }
        case pstree::ValueType::kFloat: {
            std::uniform_real_distribution<double> d(-20.0, 20.0);
            return pstree::Value(d(rng));
        }
        case pstree::ValueType::kBoolean: {
            std::uniform_int_distribution<int> d(0, 1);
            return pstree::Value(d(rng) == 1);
        }
        case pstree::ValueType::kString: {
            if (dim.name == "s_wide") {
                // 100 distinct values (vs. the 5-word pool everything else uses below) - see
                // makeDims()'s own comment for why this deliberately skewed pair exists.
                std::uniform_int_distribution<int> wd(0, 99);
                return pstree::Value("w" + std::to_string(wd(rng)));
            }
            std::uniform_int_distribution<int> d(0, 4);
            static const char* words[] = {"aa", "bb", "cc", "dd", "ee"};
            return pstree::Value(std::string(words[d(rng)]));
        }
        case pstree::ValueType::kDecimal: {
            // ~40% boundary values (min/max/zero/+-1 - the multi-limb-carry-heavy extremes),
            // ~60% ordinary small values sign-extended into all 4 limbs - a mix of both matters
            // here: boundaries alone would rarely produce interesting kBetween/ordering overlap
            // between two random values, and normal-range-only would never exercise the
            // multi-limb carry/borrow logic this type's own encoding uniquely has.
            std::uniform_int_distribution<int> pick(0, 9);
            pstree::Int256 v{};
            switch (pick(rng)) {
                case 0: v.limb = {0, 0, 0, std::uint64_t{1} << 63}; break; // min
                case 1: v.limb = {~std::uint64_t{0}, ~std::uint64_t{0}, ~std::uint64_t{0},
                                   std::uint64_t{0x7FFFFFFFFFFFFFFF}}; break; // max
                case 2: v.limb = {0, 0, 0, 0}; break; // zero
                case 3: v.limb = {1, 0, 0, 0}; break; // +1
                case 4: v.limb = {~std::uint64_t{0}, ~std::uint64_t{0}, ~std::uint64_t{0},
                                   ~std::uint64_t{0}}; break; // -1
                default: {
                    std::uniform_int_distribution<std::int64_t> d(-1000, 1000);
                    std::int64_t iv = d(rng);
                    std::uint64_t bits = static_cast<std::uint64_t>(iv);
                    std::uint64_t fill = (iv < 0) ? ~std::uint64_t{0} : std::uint64_t{0};
                    v.limb = {bits, fill, fill, fill};
                }
            }
            return pstree::Value(v);
        }
    }
    return pstree::Value(std::int64_t{0});
}

pstree::CmpOp randomOp(std::mt19937& rng) {
    std::uniform_int_distribution<int> d(0, 10); // includes kIsNull(9)/kIsNotNull(10)
    return static_cast<pstree::CmpOp>(d(rng));
}

pstree::SubPredicate randomPredicate(const Dim& dim, std::mt19937& rng) {
    pstree::CmpOp op = randomOp(rng);
    if (op == pstree::CmpOp::kBetween) {
        pstree::Value a = randomValue(dim, rng);
        pstree::Value b = randomValue(dim, rng);
        if (b < a) std::swap(a, b);
        return {dim.name, op, {a, b}};
    }
    if (op == pstree::CmpOp::kElemOf || op == pstree::CmpOp::kNotElemOf) {
        std::uniform_int_distribution<int> countDist(1, 3);
        std::vector<pstree::Value> vals;
        for (int i = 0; i < countDist(rng); ++i) vals.push_back(randomValue(dim, rng));
        return {dim.name, op, vals};
    }
    if (op == pstree::CmpOp::kIsNull || op == pstree::CmpOp::kIsNotNull) {
        return {dim.name, op, {}};
    }
    return {dim.name, op, {randomValue(dim, rng)}};
}

pstree::Subscription randomSubscription(std::uint64_t id, const std::vector<Dim>& dims, std::mt19937& rng) {
    std::vector<Dim> shuffled = dims;
    std::shuffle(shuffled.begin(), shuffled.end(), rng);
    std::uniform_int_distribution<std::size_t> countDist(1, 4);
    std::size_t count = std::min(countDist(rng), shuffled.size());
    pstree::Subscription sub;
    sub.id = id;
    for (std::size_t i = 0; i < count; ++i) {
        sub.predicates.push_back(randomPredicate(shuffled[i], rng));
    }
    return sub;
}

pstree::Event randomEvent(const std::vector<Dim>& dims, std::mt19937& rng) {
    pstree::Event event;
    for (auto& dim : dims) {
        // Each dimension present with 70% probability - a mix of full and partial events.
        if (rng() % 100 < 70) {
            event.push_back({dim.name, randomValue(dim, rng)});
        }
    }
    return event;
}

std::vector<std::uint64_t> bruteForceMatch(const pstree::Event& event, const std::vector<pstree::Subscription>& active) {
    std::vector<std::uint64_t> out;
    for (auto& sub : active) {
        if (pstree::matchSubscription(event, sub)) out.push_back(sub.id);
    }
    std::sort(out.begin(), out.end());
    return out;
}

// The same event by attribute position (PSTDynamic::attributeIndex()), for the IndexedEvent
// variants of matchEvent()/matchEventCount().
pstree::IndexedEvent toIndexed(const pstree::PSTDynamic& pstd, const pstree::Event& event) {
    pstree::IndexedEvent out;
    for (const auto& pair : event) {
        auto index = pstd.attributeIndex(pair.attr);
        require(index.has_value(), "every generated attribute is in the schema");
        if (index) out.push_back({*index, pair.val});
    }
    return out;
}

std::vector<std::uint64_t> sorted(std::vector<std::uint64_t> ids) {
    std::sort(ids.begin(), ids.end());
    return ids;
}

// The IndexedEvent variants must give exactly what the by-name overloads give, including for
// a pair outside the schema (ignored) and a repeated attribute (last occurrence wins) - two
// shapes the brute-force oracle itself doesn't model.
void checkIndexedAgrees(const pstree::PSTDynamic& pstd, const pstree::Event& event,
                        const std::vector<std::uint64_t>& byName, const std::vector<Dim>& dims,
                        std::mt19937& rng) {
    pstree::IndexedEvent indexed = toIndexed(pstd, event);
    require(sorted(pstd.matchIndexedEvent(indexed)) == byName, "IndexedEvent matchEvent diverged from by-name");
    require(pstd.matchIndexedEventCount(indexed) == byName.size(), "IndexedEvent matchEventCount diverged");

    pstree::IndexedEvent offSchema = indexed;
    offSchema.push_back({dims.size() + 3, pstree::Value(std::int64_t{1})});
    require(sorted(pstd.matchIndexedEvent(offSchema)) == byName, "an off-schema index must be ignored");

    if (!event.empty()) {
        pstree::Event repeated = event;
        const auto& first = event.front();
        auto dimIt = std::find_if(dims.begin(), dims.end(),
                                  [&](const Dim& d) { return d.name == first.attr; });
        repeated.push_back({first.attr, randomValue(*dimIt, rng)});
        require(sorted(pstd.matchIndexedEvent(toIndexed(pstd, repeated))) == sorted(pstd.matchEvent(repeated)),
                "a repeated attribute must resolve the same way by position as by name");
    }
}

void test_random_insert_delete_matches_brute_force() {
    constexpr int kOperations = 400;
    constexpr int kEventsPerCheck = 15;

    std::mt19937 rng(0xBADC0FFE);
    std::mt19937 indexedRng(0x1DE7ED);  // separate, so the oracle test's own sequence is unchanged
    auto dims = makeDims();
    pstree::PSTDynamic pstd(makeSchema(dims));
    std::vector<pstree::Subscription> active;
    std::uint64_t nextId = 1;

    for (int iter = 0; iter < kOperations; ++iter) {
        bool doInsert = active.empty() || (rng() % 100) < 70;
        if (doInsert) {
            auto sub = randomSubscription(nextId++, dims, rng);
            // A subscription whose every predicate happens to be kIsNull (possible now
            // that randomOp can generate one) is no longer rejected - it's indexed via the
            // null-only side-list instead (see pst_dynamic.hpp's insertSubscription). This
            // try/catch still matters here (unlike test_pst_dynamic_count.cpp's all-integer
            // schema) because `dims` includes string attributes: an ordering op
            // (</<=/>/>=/between) landing on a string dimension is still a real,
            // legitimately-rejected shape randomPredicate() can generate. Skip whatever
            // genuinely gets rejected rather than treat it as a test failure, the same way a
            // real caller validating its own subscriptions would.
            try {
                pstd.insertSubscription(sub);
            } catch (const std::invalid_argument&) {
                continue;
            }
            // The oracle's own copy is independent of PSTDynamic's internal (interned) one -
            // matchValue() now REQUIRES a predicate's cache be built before use (see
            // predicate.hpp's ensurePredicateCachedForInsert), so this copy needs the same
            // one-time build PSTDynamic already does internally for its own copy.
            for (auto& pred : sub.predicates) pstree::ensurePredicateCachedForInsert(pred);
            active.push_back(sub);
        } else {
            std::uniform_int_distribution<std::size_t> pick(0, active.size() - 1);
            std::size_t idx = pick(rng);
            pstd.deleteSubscription(active[idx].id);
            active.erase(active.begin() + idx);
        }

        for (int e = 0; e < kEventsPerCheck; ++e) {
            pstree::Event event = randomEvent(dims, rng);
            auto expected = bruteForceMatch(event, active);
            auto actual = pstd.matchEvent(event);
            std::sort(actual.begin(), actual.end());
            checkIndexedAgrees(pstd, event, actual, dims, indexedRng);
            if (expected != actual) {
                std::cerr << "MISMATCH at iter " << iter << ": expected " << expected.size()
                          << " matches, got " << actual.size() << "\n";
                std::cerr << "  expected ids:";
                for (auto id : expected) std::cerr << " " << id;
                std::cerr << "\n  actual ids:  ";
                for (auto id : actual) std::cerr << " " << id;
                std::cerr << "\n";
                require(false, "PSTDynamic result diverged from brute-force oracle");
                return;
            }
        }
    }

    // Drain everything, confirm nothing matches anymore anywhere.
    for (auto& sub : active) pstd.deleteSubscription(sub.id);
    for (int e = 0; e < 30; ++e) {
        pstree::Event event = randomEvent(dims, rng);
        require(pstd.matchEvent(event).empty(), "after deleting every subscription, nothing should match");
    }
}

} // namespace

int main() {
    test_random_insert_delete_matches_brute_force();

    if (g_failures > 0) {
        std::cerr << g_failures << " test(s) failed\n";
        return 1;
    }
    std::cout << "All pst_dynamic stress tests passed\n";
    return 0;
}
