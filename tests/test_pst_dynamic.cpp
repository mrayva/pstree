// PSTDynamic correctness tests. The main one is the paper's own Fig. 3 example (6
// subscriptions over 3 integer dimensions) plus Section 5.3's event-matching walkthrough -
// transcribed directly, including verifying SelectAccPred's own choice matches what the
// paper states for every one of the six subscriptions (not assumed - the paper's stated
// final answer, "only S4 matches", is independently re-derived by hand in the plan/commit
// history before being pinned here as a test). Grouping/dimension-signature internals are
// deliberately NOT white-box tested (PSTDynamic exposes no introspection for them, on
// purpose - they're an internal optimization) - every test here checks observable behavior
// (MatchEvent's actual output) instead, which is what the algorithm's public contract
// actually promises.

#include <algorithm>
#include <iostream>
#include <optional>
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

bool contains(const std::vector<std::uint64_t>& ids, std::uint64_t id) {
    return std::find(ids.begin(), ids.end(), id) != ids.end();
}

pstree::SubPredicate P(std::string attr, pstree::CmpOp op, std::vector<pstree::Value> vals) {
    return pstree::SubPredicate{std::move(attr), op, std::move(vals)};
}

std::vector<pstree::AttrSchema> fig3Schema() {
    return {
        {"attr1", pstree::ValueType::kInteger, 0},
        {"attr2", pstree::ValueType::kInteger, 0},
        {"attr3", pstree::ValueType::kInteger, 0},
    };
}

// Fig. 3's own six subscriptions, transcribed directly (page 17, re-read carefully after
// an initial misread of S5/S6 - see git history / session notes).
std::vector<pstree::Subscription> fig3Subscriptions() {
    using pstree::CmpOp;
    std::vector<pstree::Subscription> subs(6);
    subs[0] = {1, {P("attr1", CmpOp::kLt, {std::int64_t{0}}), P("attr2", CmpOp::kBetween, {std::int64_t{1}, std::int64_t{5}})}};
    subs[1] = {2, {P("attr1", CmpOp::kGt, {std::int64_t{8}}), P("attr2", CmpOp::kBetween, {std::int64_t{1}, std::int64_t{5}})}};
    subs[2] = {3, {P("attr2", CmpOp::kBetween, {std::int64_t{1}, std::int64_t{5}}), P("attr3", CmpOp::kLt, {std::int64_t{0}})}};
    subs[3] = {4, {P("attr2", CmpOp::kBetween, {std::int64_t{1}, std::int64_t{5}}), P("attr3", CmpOp::kGt, {std::int64_t{8}})}};
    subs[4] = {5, {P("attr1", CmpOp::kEq, {std::int64_t{2}}), P("attr2", CmpOp::kLt, {std::int64_t{1}}), P("attr3", CmpOp::kGt, {std::int64_t{8}})}};
    subs[5] = {6, {P("attr1", CmpOp::kLt, {std::int64_t{0}}), P("attr2", CmpOp::kGt, {std::int64_t{5}}), P("attr3", CmpOp::kEq, {std::int64_t{6}})}};
    return subs;
}

// "for S1, S2, S3 and S4, the predicate {attr2,in,[1,5]} is selected as the access
// predicate, while for S5 and S6, {attr1,=,2} and {attr3,=,6} are selected as the access
// predicate" (page 17 prose) - verified against selectAccPredIndex() directly, proving the
// static selectivity heuristic reproduces the paper's own stated choices exactly, not just
// SOME plausible-looking choice. selectAccPredIndex is now a PSTDynamic member (it needs
// per-dimension observed-cardinality state - see pst_dynamic.hpp's own comment) rather than a
// free function, but a fresh instance's own cardinality tracker is empty either way: none of
// Fig. 3's subscriptions have two same-tier predicates (kEq/kBetween/kLt/kGt are all
// different tiers here), so opRank alone decides for every one of them regardless - this test
// is unaffected by the cardinality-aware tie-break change.
// An event that repeats an attribute: the last occurrence wins, for the tree walk as well as the
// full predicate check. The walk used to visit every occurrence, so a single-predicate
// subscription (proven by the walk alone, no re-check) was reported once per matching
// occurrence - and a value matched only by an EARLIER occurrence was reported although the
// full check (last value) disagrees.
void test_repeated_event_attribute_last_occurrence_wins() {
    pstree::PSTDynamic pstd({{"price", pstree::ValueType::kFloat}, {"symbol", pstree::ValueType::kString}});
    pstd.insertSubscription({1, {P("price", pstree::CmpOp::kGt, {pstree::Value(10.0)})}});
    pstd.insertSubscription({2, {P("symbol", pstree::CmpOp::kEq, {pstree::Value(std::string("A"))})}});

    pstree::Event both_match = {{"price", pstree::Value(20.0)}, {"price", pstree::Value(30.0)},
                                {"symbol", pstree::Value(std::string("A"))},
                                {"symbol", pstree::Value(std::string("A"))}};
    auto m = pstd.matchEvent(both_match);
    require(std::count(m.begin(), m.end(), 1u) == 1, "repeated attribute: sub 1 reported exactly once");
    require(std::count(m.begin(), m.end(), 2u) == 1, "repeated string attribute: sub 2 reported exactly once");
    require(m.size() == 2, "repeated attribute: no duplicate ids");

    pstree::Event earlier_only = {{"price", pstree::Value(20.0)}, {"price", pstree::Value(5.0)},
                                  {"symbol", pstree::Value(std::string("A"))},
                                  {"symbol", pstree::Value(std::string("B"))}};
    m = pstd.matchEvent(earlier_only);
    require(m.empty(), "repeated attribute: only the last occurrence counts");
    require(pstd.matchEventCount(earlier_only) == 0, "matchEventCount agrees with matchEvent");
}

// The string intern table and observedValues track the subscriptions currently stored: churn
// through ever-new literals (per-order ids, say) must not grow them without bound, a rejected
// insert must not leave references behind, and a freed id must never come to match anything.
void test_intern_and_observed_values_shrink_on_delete() {
    using pstree::CmpOp;
    pstree::PSTDynamic pstd({{"order", pstree::ValueType::kString},
                             {"price", pstree::ValueType::kFloat},
                             {"flag", pstree::ValueType::kString}});
    auto str = [](const std::string& x) { return pstree::Value(x); };

    pstd.insertSubscription({1, {P("order", CmpOp::kEq, {str("keep")})}});
    for (int round = 0; round < 3; ++round) {
        for (std::uint64_t i = 0; i < 200; ++i) {
            std::string id = "o" + std::to_string(round) + "_" + std::to_string(i);
            pstd.insertSubscription({100 + i, {P("order", CmpOp::kElemOf, {str(id), str("shared")}),
                                               P("price", CmpOp::kGt, {static_cast<double>(i)})}});
        }
        require(pstd.internedStringCount("order") == 202, "churn: 200 unique + shared + keep while stored");
        for (std::uint64_t i = 0; i < 200; ++i) pstd.deleteSubscription(100 + i);
        require(pstd.internedStringCount("order") == 1, "churn: only 'keep' stays interned after delete");
        require(pstd.observedValueCount("order") == 1, "churn: only 'keep' stays observed after delete");
        require(pstd.observedValueCount("price") == 0, "churn: numeric observed values drop too");
    }

    // A freed string's id is never reused: re-inserting a different string, then matching an
    // event carrying the freed one, must not match.
    pstd.insertSubscription({2, {P("order", CmpOp::kEq, {str("fresh")})}});
    pstree::Event stale = {{"order", str("o0_5")}};
    require(pstd.matchEvent(stale).empty(), "freed string matches nothing");
    pstree::Event fresh = {{"order", str("fresh")}};
    auto m = pstd.matchEvent(fresh);
    require(m.size() == 1 && m[0] == 2, "re-interned string still matches its own subscription");
    pstree::Event keep = {{"order", str("keep")}};
    m = pstd.matchEvent(keep);
    require(m.size() == 1 && m[0] == 1, "surviving subscription unaffected by churn");

    // Rejected inserts leave no references: the first predicate's string would be interned
    // before the second one fails validation, if validation came after interning.
    std::size_t before = pstd.internedStringCount("order");
    bool threw = false;
    try {
        pstd.insertSubscription({3, {P("order", CmpOp::kEq, {str("rejected1")}),
                                     P("flag", CmpOp::kGt, {str("x")})}});
    } catch (const std::invalid_argument&) { threw = true; }
    require(threw, "ordering predicate on a string attribute rejected");
    threw = false;
    try {
        pstd.insertSubscription({4, {P("order", CmpOp::kEq, {str("rejected2")}),
                                     P("flag", CmpOp::kEq, {pstree::Value(std::int64_t{7})})}});
    } catch (const std::invalid_argument&) { threw = true; }
    require(threw, "non-string literal on a string attribute rejected as invalid_argument");
    require(pstd.internedStringCount("order") == before, "rejected inserts intern nothing");
    require(pstd.internedStringCount("flag") == 0, "rejected inserts intern nothing (2nd attr)");

    // Null-only subscriptions (side-list path) release their references too.
    pstd.insertSubscription({5, {P("flag", CmpOp::kIsNull, {})}});
    pstd.deleteSubscription(5);
    pstd.insertSubscription({6, {P("flag", CmpOp::kEq, {str("y")}), P("order", CmpOp::kIsNull, {})}});
    require(pstd.internedStringCount("flag") == 1, "flag literal interned while stored");
    pstd.deleteSubscription(6);
    require(pstd.internedStringCount("flag") == 0 && pstd.observedValueCount("flag") == 0,
            "flag literal released on delete");
}

void test_select_acc_pred_matches_paper() {
    pstree::PSTDynamic pstd(fig3Schema());
    auto subs = fig3Subscriptions();
    require(subs[0].predicates[pstd.selectAccPredIndex(subs[0])].attr == "attr2", "S1 access predicate should be on attr2");
    require(subs[1].predicates[pstd.selectAccPredIndex(subs[1])].attr == "attr2", "S2 access predicate should be on attr2");
    require(subs[2].predicates[pstd.selectAccPredIndex(subs[2])].attr == "attr2", "S3 access predicate should be on attr2");
    require(subs[3].predicates[pstd.selectAccPredIndex(subs[3])].attr == "attr2", "S4 access predicate should be on attr2");
    require(subs[4].predicates[pstd.selectAccPredIndex(subs[4])].attr == "attr1", "S5 access predicate should be on attr1 (the '=' predicate)");
    require(subs[5].predicates[pstd.selectAccPredIndex(subs[5])].attr == "attr3", "S6 access predicate should be on attr3 (the '=' predicate)");
}

// Regression test for a real bug found via `perf`-profiling a downstream benchmark
// (nats_sidecar's K=4000-32000 exchange/symbol set-membership benchmark - see
// pst_dynamic.hpp's own file-level comment for the full story): the paper's raw
// "narrower value list wins" tie-break conflates "few literals" with "selective," which is
// only true when every candidate dimension's REAL domain is similarly sized. A subscription
// referencing a low-cardinality dimension with few literals and a high-cardinality dimension
// with more literals always picked the low-cardinality one under the old rule - which indexes
// almost nothing once subscription counts scale up, since nearly every subscription becomes a
// per-event candidate regardless of which value the event carries.
//
// "narrow" and "wide" mirror the real bug's shape (19-value exchange vs. ~12,000-value
// symbol) at a scale a unit test can afford: 20 warm-up subscriptions teach the tracker that
// "wide" has a much larger real domain (40 distinct values) than "narrow" (2 distinct values,
// same 2 values every time) - then a subscription with a 2-literal "narrow" predicate and a
// 4-literal "wide" predicate should still prefer "wide", because 4/40 is a far smaller
// fraction of its own domain than 2/2 is of narrow's, even though 4 > 2 in raw literal count.
// Checked directly against selectAccPredIndex() (side-effect-free, doesn't require actually
// inserting `sub`) rather than reaching into any other internal state.
// Equality on a settled low-cardinality dimension (detail::isWeakEquality) ranks below a
// two-sided range but above a one-sided one; on a high-cardinality dimension, or before enough
// predicates have referenced the dimension, the paper's static ranking (kEq first) still holds.
void test_select_acc_pred_demotes_low_cardinality_equality() {
    using pstree::CmpOp;
    pstree::PSTDynamic pstd({{"side", pstree::ValueType::kString},
                             {"price", pstree::ValueType::kFloat},
                             {"symbol", pstree::ValueType::kString}});
    auto between = [](double lo) { return P("price", CmpOp::kBetween, {lo, lo + 1.0}); };

    // Before any evidence: kEq on `side` still wins over the range.
    pstree::Subscription early{1, {P("side", CmpOp::kEq, {std::string("B")}), between(10.0)}};
    require(early.predicates[pstd.selectAccPredIndex(early)].attr == "side",
            "with no evidence about side's domain, kEq keeps its static first rank");

    // 20 subscriptions over a two-valued `side` and a wide `symbol` domain.
    for (int i = 0; i < 20; ++i) {
        pstd.insertSubscription({100 + static_cast<std::uint64_t>(i),
                                 {P("side", CmpOp::kEq, {std::string(i % 2 ? "B" : "S")}),
                                  P("symbol", CmpOp::kEq, {std::string("S" + std::to_string(i))}),
                                  between(i * 10.0)}});
    }

    pstree::Subscription sideAndBetween{2, {P("side", CmpOp::kEq, {std::string("B")}), between(10.0)}};
    require(sideAndBetween.predicates[pstd.selectAccPredIndex(sideAndBetween)].attr == "price",
            "kEq on a settled two-valued dimension must lose to a two-sided range");

    pstree::Subscription sideAndGt{3, {P("side", CmpOp::kEq, {std::string("B")}),
                                       P("price", CmpOp::kGt, {10.0})}};
    require(sideAndGt.predicates[pstd.selectAccPredIndex(sideAndGt)].attr == "side",
            "weak kEq still beats a one-sided range (which may match nearly every event)");

    pstree::Subscription symbolAndBetween{4, {P("symbol", CmpOp::kEq, {std::string("S3")}), between(10.0)}};
    require(symbolAndBetween.predicates[pstd.selectAccPredIndex(symbolAndBetween)].attr == "symbol",
            "kEq on a high-cardinality dimension keeps its first rank");

    pstree::Subscription sideElemOf{5, {P("side", CmpOp::kElemOf, {std::string("B"), std::string("S")}),
                                        between(10.0)}};
    require(sideElemOf.predicates[pstd.selectAccPredIndex(sideElemOf)].attr == "price",
            "kElemOf covering the whole settled low-cardinality domain is weak too");

    // Indexing choice only - matching is unaffected (both access-predicate shapes coexist now).
    pstd.insertSubscription(sideAndBetween);
    pstd.insertSubscription(sideAndGt);
    pstree::Event e = {{"side", pstree::Value(std::string("B"))}, {"price", pstree::Value(10.5)}};
    auto m = pstd.matchEvent(e);
    require(std::count(m.begin(), m.end(), 2u) == 1 && std::count(m.begin(), m.end(), 3u) == 1,
            "both subscriptions still match their event exactly once");
    pstree::Event other = {{"side", pstree::Value(std::string("S"))}, {"price", pstree::Value(10.5)}};
    m = pstd.matchEvent(other);
    require(std::count(m.begin(), m.end(), 2u) == 0 && std::count(m.begin(), m.end(), 3u) == 0,
            "the non-indexed side predicate is still enforced");
}

void test_select_acc_pred_prefers_higher_cardinality_dimension() {
    using pstree::CmpOp;
    std::vector<pstree::AttrSchema> schema = {
        {"narrow", pstree::ValueType::kString, 8},
        {"wide", pstree::ValueType::kString, 8},
    };
    pstree::PSTDynamic pstd(schema);

    for (int i = 0; i < 20; ++i) {
        pstree::Subscription warmup{
            100 + static_cast<std::uint64_t>(i),
            {P("narrow", CmpOp::kElemOf, {std::string("a"), std::string("b")}),
             P("wide", CmpOp::kElemOf,
               {std::string("w" + std::to_string(i * 2)), std::string("w" + std::to_string(i * 2 + 1))})}};
        pstd.insertSubscription(warmup);
    }

    pstree::Subscription sub{1, {
        P("narrow", CmpOp::kElemOf, {std::string("a"), std::string("b")}),
        P("wide", CmpOp::kElemOf,
          {std::string("w0"), std::string("w1"), std::string("w2"), std::string("w3")}),
    }};
    std::size_t idx = pstd.selectAccPredIndex(sub);
    require(sub.predicates[idx].attr == "wide",
            "wide (40 observed distinct values, 4 literals here) should be preferred over "
            "narrow (2 observed distinct values, 2 literals) despite having MORE literals - "
            "the old raw-width rule would have picked narrow and gotten this backwards");
}

// Insert/delete symmetry under a changing cardinality signal: DeleteSubscription must remove
// exactly the leaf entries InsertSubscription added, even though `observedValues` (and
// therefore what selectAccPredIndex() would return if called again) has changed in between by
// the time delete happens - see pst_dynamic.hpp's own comment on why the chosen index is
// stored, not recomputed. Deliberately checks by RE-INSERTING the same subscription after
// deleting it and confirming it still behaves identically (wrong bookkeeping from a
// mismatched delete would either throw - see deleteSubscription's own logic_error checks - or
// leave stale leaf entries that would make the id "double count" - both are directly
// observable via matchEvent's own output, not internal state).
void test_delete_uses_stored_access_predicate_not_a_recomputed_one() {
    using pstree::CmpOp;
    std::vector<pstree::AttrSchema> schema = {
        {"narrow", pstree::ValueType::kString, 8},
        {"wide", pstree::ValueType::kString, 8},
    };
    pstree::PSTDynamic pstd(schema);

    // sub 1 is inserted FIRST, while both dimensions are still at cardinality 0 - the cold-start
    // fallback (ratio == raw width) applies, so with EQUAL literal counts (1 each) it's a tie,
    // falling through to first-in-subscription-order: "narrow" wins as sub 1's access predicate.
    pstree::Subscription sub1{1, {P("narrow", CmpOp::kElemOf, {std::string("a")}),
                                   P("wide", CmpOp::kElemOf, {std::string("w0")})}};
    pstd.insertSubscription(sub1);

    // Now grow "wide"'s observed cardinality far past "narrow"'s, entirely through OTHER
    // subscriptions - by the time sub 1 is deleted, selectAccPredIndex(sub1) would no longer
    // agree with what was chosen at its own insert time (it would now prefer "wide", since
    // narrow is still stuck at cardinality 1 as the only value ever used for it).
    for (int i = 0; i < 20; ++i) {
        pstree::Subscription warmup{200 + static_cast<std::uint64_t>(i),
                                     {P("wide", CmpOp::kElemOf, {std::string("w" + std::to_string(i + 1))})}};
        pstd.insertSubscription(warmup);
    }
    std::size_t recomputedIdx = pstd.selectAccPredIndex(sub1);
    require(sub1.predicates[recomputedIdx].attr == "wide",
            "sanity check on the test itself: by now selectAccPredIndex WOULD pick a different "
            "predicate than sub1's own original insert-time choice - if it didn't, this test "
            "wouldn't actually be exercising the insert/delete symmetry concern at all");

    // The real check: delete sub1, then confirm an event matching ONLY via "narrow" (the
    // predicate actually chosen at insert time) no longer matches it, cleanly, with no
    // exception and no leftover/duplicate entries. If DeleteSubscription had recomputed and
    // used "wide" instead, it would most likely throw (see deleteSubscription's own
    // "subscription's group missing on delete" check, since sub1 was never actually inserted
    // into wide's own tree) - caught here so a reintroduced bug fails this ONE check cleanly
    // instead of aborting the whole test binary.
    try {
        pstd.deleteSubscription(1);
    } catch (const std::exception& e) {
        require(false, std::string("deleteSubscription(1) threw - likely recomputed a different "
                                    "access predicate than insert time chose: ") + e.what());
        return;
    }
    pstree::Event ev = {{"narrow", pstree::Value(std::string("a"))}, {"wide", pstree::Value(std::string("w0"))}};
    auto matches = pstd.matchEvent(ev);
    require(std::find(matches.begin(), matches.end(), 1u) == matches.end(),
            "deleted subscription must not still match");

    // Re-insert the identical subscription and confirm it matches again cleanly - proves
    // delete's bookkeeping didn't leave the tree in a subtly corrupted state.
    pstd.insertSubscription(sub1);
    matches = pstd.matchEvent(ev);
    require(std::find(matches.begin(), matches.end(), 1u) != matches.end(),
            "re-inserted subscription must match again");
}

// Section 5.3: event {attr2:2, attr3:10} should match ONLY S4 - re-derived independently by
// hand (S1/S2/S5/S6 all require attr1, absent from this event, so none of them can match
// regardless of their other predicates; of the remaining S3/S4, only S4's attr3>8 holds for
// attr3=10). This is a stronger check than trusting the paper's own prose about which LEAF
// a value resolves to (that specific claim in the text looks like a typo - see README) -
// the FINAL answer ("S4 only") is what's actually pinned here.
void test_section_5_3_event_matching() {
    pstree::PSTDynamic pstd(fig3Schema());
    for (auto& sub : fig3Subscriptions()) pstd.insertSubscription(sub);

    pstree::Event event = {{"attr2", pstree::Value(std::int64_t{2})}, {"attr3", pstree::Value(std::int64_t{10})}};
    auto matches = pstd.matchEvent(event);
    require(matches.size() == 1, "exactly one subscription should match {attr2:2, attr3:10}");
    require(contains(matches, 4), "S4 should be the one that matches");
}

// Broader per-subscription coverage: an event tailored to match EACH subscription
// individually (and only that one, where the six are mutually exclusive enough to check),
// exercising every access-predicate dimension and every group at least once.
void test_individual_subscription_matches() {
    pstree::PSTDynamic pstd(fig3Schema());
    for (auto& sub : fig3Subscriptions()) pstd.insertSubscription(sub);

    // S1: attr1<0, attr2 in [1,5]. attr1=-1, attr2=3 -> only S1 (S2 needs attr1>8).
    {
        pstree::Event e = {{"attr1", pstree::Value(std::int64_t{-1})}, {"attr2", pstree::Value(std::int64_t{3})}};
        auto m = pstd.matchEvent(e);
        require(m.size() == 1 && contains(m, 1), "attr1=-1,attr2=3 should match only S1");
    }
    // S2: attr1>8, attr2 in [1,5]. attr1=9, attr2=3.
    {
        pstree::Event e = {{"attr1", pstree::Value(std::int64_t{9})}, {"attr2", pstree::Value(std::int64_t{3})}};
        auto m = pstd.matchEvent(e);
        require(m.size() == 1 && contains(m, 2), "attr1=9,attr2=3 should match only S2");
    }
    // S3: attr2 in [1,5], attr3<0. attr2=3, attr3=-1.
    {
        pstree::Event e = {{"attr2", pstree::Value(std::int64_t{3})}, {"attr3", pstree::Value(std::int64_t{-1})}};
        auto m = pstd.matchEvent(e);
        require(m.size() == 1 && contains(m, 3), "attr2=3,attr3=-1 should match only S3");
    }
    // S5: attr1=2, attr2<1, attr3>8.
    {
        pstree::Event e = {{"attr1", pstree::Value(std::int64_t{2})}, {"attr2", pstree::Value(std::int64_t{0})}, {"attr3", pstree::Value(std::int64_t{9})}};
        auto m = pstd.matchEvent(e);
        require(m.size() == 1 && contains(m, 5), "attr1=2,attr2=0,attr3=9 should match only S5");
    }
    // S6: attr1<0, attr2>5, attr3=6.
    {
        pstree::Event e = {{"attr1", pstree::Value(std::int64_t{-5})}, {"attr2", pstree::Value(std::int64_t{6})}, {"attr3", pstree::Value(std::int64_t{6})}};
        auto m = pstd.matchEvent(e);
        require(m.size() == 1 && contains(m, 6), "attr1=-5,attr2=6,attr3=6 should match only S6");
    }
    // No dimensions present at all -> nothing can match (every subscription needs at least
    // one attribute the event doesn't have).
    {
        pstree::Event e = {};
        auto m = pstd.matchEvent(e);
        require(m.empty(), "an empty event should match nothing");
    }
}

// Native DECIMAL32/64/128/256 support: kDecimal dimension coverage mirroring the per-type
// pattern every other ValueType already gets in this file - equality, all four ordering ops,
// kBetween, kElemOf/kNotElemOf. Values here are already-scaled Int256s (as if rescaled to this
// attribute's own AttrSchema::decimalScale by the caller - pstree itself never rescales, see
// that field's own comment), built from plain int64_t via sign-extension so the test stays
// readable without hand-writing 256-bit literals.
void test_decimal_predicates() {
    using pstree::CmpOp;
    auto dec = [](std::int64_t v) {
        pstree::Int256 r;
        std::uint64_t bits = static_cast<std::uint64_t>(v);
        std::uint64_t fill = (v < 0) ? ~std::uint64_t{0} : std::uint64_t{0};
        r.limb = {bits, fill, fill, fill};
        return r;
    };

    std::vector<pstree::AttrSchema> schema = {
        {"amount", pstree::ValueType::kDecimal, 0, nullptr, 2}, // canonical scale 2 (e.g. cents)
    };
    pstree::PSTDynamic pstd(schema);

    pstree::Subscription eq{1, {P("amount", CmpOp::kEq, {pstree::Value(dec(12345))})}};
    pstree::Subscription lt{2, {P("amount", CmpOp::kLt, {pstree::Value(dec(0))})}};
    pstree::Subscription le{3, {P("amount", CmpOp::kLe, {pstree::Value(dec(-100))})}};
    pstree::Subscription gt{4, {P("amount", CmpOp::kGt, {pstree::Value(dec(1000000))})}};
    pstree::Subscription ge{5, {P("amount", CmpOp::kGe, {pstree::Value(dec(1000000))})}};
    pstree::Subscription between{6, {P("amount", CmpOp::kBetween, {pstree::Value(dec(100)), pstree::Value(dec(200))})}};
    pstree::Subscription elemOf{7, {P("amount", CmpOp::kElemOf,
        {pstree::Value(dec(7)), pstree::Value(dec(9)), pstree::Value(dec(11))})}};
    pstree::Subscription notElemOf{8, {P("amount", CmpOp::kNotElemOf,
        {pstree::Value(dec(7)), pstree::Value(dec(9)), pstree::Value(dec(11))})}};

    for (auto* s : {&eq, &lt, &le, &gt, &ge, &between, &elemOf, &notElemOf}) pstd.insertSubscription(*s);

    auto matchAmount = [&](std::int64_t v) {
        pstree::Event e = {{"amount", pstree::Value(dec(v))}};
        return pstd.matchEvent(e);
    };

    { auto m = matchAmount(12345); require(contains(m, 1), "decimal eq matches 12345"); }
    { auto m = matchAmount(0); require(!contains(m, 1), "decimal eq should not match 0");
      require(!contains(m, 2), "decimal lt(0) is strict, should not match 0 itself"); }
    // Sign-boundary: values differing only in sign, equal magnitude - a real risk spot for a
    // fixed-point two's-complement encoding the way -0.0/+0.0 was for DoubleCodec.
    { auto m = matchAmount(-1); require(contains(m, 2), "decimal lt(0) matches -1 (sign boundary)"); }
    { auto m = matchAmount(1); require(!contains(m, 2), "decimal lt(0) should not match +1"); }
    { auto m = matchAmount(-100); require(contains(m, 3), "decimal le(-100) matches -100 itself"); }
    { auto m = matchAmount(-101); require(contains(m, 3), "decimal le(-100) matches -101"); }
    { auto m = matchAmount(-99); require(!contains(m, 3), "decimal le(-100) should not match -99"); }
    { auto m = matchAmount(1000001); require(contains(m, 4), "decimal gt(1000000) matches 1000001");
      require(contains(m, 5), "decimal ge(1000000) matches 1000001"); }
    { auto m = matchAmount(1000000); require(!contains(m, 4), "decimal gt(1000000) should not match itself");
      require(contains(m, 5), "decimal ge(1000000) matches itself"); }
    { auto m = matchAmount(150); require(contains(m, 6), "decimal between(100,200) matches 150"); }
    { auto m = matchAmount(99); require(!contains(m, 6), "decimal between(100,200) should not match 99"); }
    { auto m = matchAmount(201); require(!contains(m, 6), "decimal between(100,200) should not match 201"); }
    { auto m = matchAmount(9); require(contains(m, 7), "decimal elemOf matches 9");
      require(!contains(m, 8), "decimal notElemOf should not match 9"); }
    { auto m = matchAmount(10); require(!contains(m, 7), "decimal elemOf should not match 10");
      require(contains(m, 8), "decimal notElemOf matches 10"); }
}

// Delete lifecycle: deleting S4 should remove it from future matches without disturbing S3
// (which shares S4's access-predicate leaf and, plausibly, its dimension-signature group).
void test_delete_subscription() {
    pstree::PSTDynamic pstd(fig3Schema());
    for (auto& sub : fig3Subscriptions()) pstd.insertSubscription(sub);

    pstd.deleteSubscription(4);

    pstree::Event event = {{"attr2", pstree::Value(std::int64_t{2})}, {"attr3", pstree::Value(std::int64_t{10})}};
    auto matches = pstd.matchEvent(event);
    require(matches.empty(), "after deleting S4, {attr2:2,attr3:10} should match nothing");

    pstree::Event s3Event = {{"attr2", pstree::Value(std::int64_t{3})}, {"attr3", pstree::Value(std::int64_t{-1})}};
    auto s3Matches = pstd.matchEvent(s3Event);
    require(s3Matches.size() == 1 && contains(s3Matches, 3), "S3 should be unaffected by deleting S4");

    bool threw = false;
    try {
        pstd.deleteSubscription(4);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    require(threw, "deleting an already-deleted subscription id should throw");
}

// kElemOf as the (only, forced) access predicate: decomposed into one kEq per literal
// value, all pointing at the same subscription - verifies both directions (insert makes it
// findable via ANY of the listed values; delete removes it via all of them).
void test_elem_of_access_predicate() {
    std::vector<pstree::AttrSchema> schema = {{"color", pstree::ValueType::kString, 16}};
    pstree::PSTDynamic pstd(schema);
    pstree::Subscription sub{10, {pstree::SubPredicate{"color", pstree::CmpOp::kElemOf,
                                                        {std::string("red"), std::string("green"), std::string("blue")}}}};
    pstd.insertSubscription(sub);

    for (const std::string& color : {"red", "green", "blue"}) {
        pstree::Event e = {{"color", pstree::Value(color)}};
        auto m = pstd.matchEvent(e);
        require(m.size() == 1 && contains(m, 10), "color='" + color + "' should match the elem-of subscription");
    }
    pstree::Event miss = {{"color", pstree::Value(std::string("yellow"))}};
    require(pstd.matchEvent(miss).empty(), "color='yellow' should not match the elem-of subscription");

    pstd.deleteSubscription(10);
    for (const std::string& color : {"red", "green", "blue"}) {
        pstree::Event e = {{"color", pstree::Value(color)}};
        require(pstd.matchEvent(e).empty(), "after delete, color='" + color + "' should match nothing");
    }
}

// kNe as the (only, forced) access predicate: no representable contiguous range, so it
// falls back to "matches every leaf" (see pst_dynamic.hpp) - correctness (not pruning
// efficiency) is what's being checked here.
void test_ne_only_access_predicate_fallback() {
    std::vector<pstree::AttrSchema> schema = {{"status", pstree::ValueType::kInteger, 0}};
    pstree::PSTDynamic pstd(schema);
    pstree::Subscription sub{20, {pstree::SubPredicate{"status", pstree::CmpOp::kNe, {std::int64_t{5}}}}};
    pstd.insertSubscription(sub);

    require(pstd.matchEvent({{"status", pstree::Value(std::int64_t{1})}}).size() == 1, "status=1 (!=5) should match");
    require(pstd.matchEvent({{"status", pstree::Value(std::int64_t{5})}}).empty(), "status=5 should NOT match (!=5 fails)");
    require(pstd.matchEvent({{"status", pstree::Value(std::int64_t{-1000000})}}).size() == 1, "a far-below value should still match");
    require(pstd.matchEvent({{"status", pstree::Value(std::int64_t{1000000})}}).size() == 1, "a far-above value should still match");

    pstd.deleteSubscription(20);
    require(pstd.matchEvent({{"status", pstree::Value(std::int64_t{1})}}).empty(), "after delete, nothing should match");
}

// kIsNotNull as the (only, forced) access predicate: unlike kNe, this is actually the
// CORRECT indexing, not just a safe fallback - see pst_dynamic.hpp's own comment.
void test_is_not_null_only_access_predicate() {
    std::vector<pstree::AttrSchema> schema = {{"discount", pstree::ValueType::kInteger, 0}};
    pstree::PSTDynamic pstd(schema);
    pstree::Subscription sub{30, {pstree::SubPredicate{"discount", pstree::CmpOp::kIsNotNull, {}}}};
    pstd.insertSubscription(sub);

    require(pstd.matchEvent({{"discount", pstree::Value(std::int64_t{0})}}).size() == 1, "discount present (any value) should match");
    require(pstd.matchEvent({{"discount", pstree::Value(std::int64_t{-500})}}).size() == 1, "discount present (negative) should still match");
    require(pstd.matchEvent({}).empty(), "discount absent should not match 'is not null'");

    pstd.deleteSubscription(30);
    require(pstd.matchEvent({{"discount", pstree::Value(std::int64_t{0})}}).empty(), "after delete, nothing should match");
}

// kIsNull cannot be a POSITIVE access predicate in any dimension's PS-Tree (see
// pst_dynamic.hpp's own comment on selectAccPredIndex) - but a subscription whose ONLY
// predicate is "is null" is still fully indexable via the null-only side-list
// (PSTDynamic::nullOnlySubsByTriggerAttr_), not rejected. Covers insert, both matching
// outcomes (attribute absent vs. present), and delete actually removing it.
void test_is_null_only_predicate_indexed() {
    std::vector<pstree::AttrSchema> schema = {{"discount", pstree::ValueType::kInteger, 0}};
    pstree::PSTDynamic pstd(schema);
    pstree::Subscription sub{40, {pstree::SubPredicate{"discount", pstree::CmpOp::kIsNull, {}}}};
    pstd.insertSubscription(sub);

    require(pstd.matchEvent({}).size() == 1, "discount absent entirely should match 'discount is null'");
    require(pstd.matchEvent({{"discount", pstree::Value(std::int64_t{5})}}).empty(),
            "discount present should not match 'discount is null'");
    require(pstd.matchEvent({{"other", pstree::Value(std::int64_t{1})}}).size() == 1,
            "an unrelated attribute being present shouldn't stop 'discount is null' from matching");

    pstd.deleteSubscription(40);
    require(pstd.matchEvent({}).empty(), "after delete, nothing should match");
}

// A predicate on an attribute that is not in the schema is rejected up front, for every
// operator and in any position (not just as the access predicate). Previously a non-access
// off-schema predicate was evaluated against "absent" even when the event carried the attribute:
// `price = 50 and extra is null` falsely matched, `price = 50 and extra > 1` falsely missed.
void test_off_schema_predicate_rejected() {
    std::vector<pstree::AttrSchema> schema = {{"price", pstree::ValueType::kInteger, 0}};
    pstree::PSTDynamic pstd(schema);
    auto rejects = [&](std::uint64_t id, std::vector<pstree::SubPredicate> preds) {
        pstree::Subscription sub{id, pstree::PredicateList(std::move(preds))};
        try { pstd.insertSubscription(sub); } catch (const std::invalid_argument&) { return true; }
        return false;
    };
    require(rejects(41, {pstree::SubPredicate{"extra", pstree::CmpOp::kIsNull, {}}}),
            "bare off-schema 'is null' should be rejected");
    require(rejects(42, {pstree::SubPredicate{"price", pstree::CmpOp::kEq, {std::int64_t{50}}},
                         pstree::SubPredicate{"extra", pstree::CmpOp::kIsNull, {}}}),
            "non-access off-schema 'is null' should be rejected");
    require(rejects(43, {pstree::SubPredicate{"price", pstree::CmpOp::kEq, {std::int64_t{50}}},
                         pstree::SubPredicate{"extra", pstree::CmpOp::kGt, {std::int64_t{1}}}}),
            "non-access off-schema comparison should be rejected");
    require(pstd.matchEvent({{"price", pstree::Value(std::int64_t{50})}}).empty(),
            "a rejected insert must leave nothing registered");
}

// Multiple kIsNull predicates in the same subscription ("X is null and Y is null") - only
// keyed by ONE trigger attribute internally, but still requires EVERY one absent (a plain
// conjunction), proving the single-trigger optimization doesn't silently turn this into an OR.
void test_is_null_only_predicate_multiple_attributes() {
    std::vector<pstree::AttrSchema> schema = {
        {"x", pstree::ValueType::kInteger, 0},
        {"y", pstree::ValueType::kInteger, 0},
    };
    pstree::PSTDynamic pstd(schema);
    pstree::Subscription sub{42, {
        pstree::SubPredicate{"x", pstree::CmpOp::kIsNull, {}},
        pstree::SubPredicate{"y", pstree::CmpOp::kIsNull, {}},
    }};
    pstd.insertSubscription(sub);

    require(pstd.matchEvent({}).size() == 1, "both x and y absent should match");
    require(pstd.matchEvent({{"x", pstree::Value(std::int64_t{1})}}).empty(),
            "x present (y absent) should not match - conjunction, not disjunction");
    require(pstd.matchEvent({{"y", pstree::Value(std::int64_t{1})}}).empty(),
            "y present (x absent) should not match - conjunction, not disjunction");
    require(pstd.matchEvent({{"x", pstree::Value(std::int64_t{1})}, {"y", pstree::Value(std::int64_t{1})}}).empty(),
            "both present should not match");
}

// kIsNull alongside a normal, indexable predicate: the normal predicate becomes the access
// predicate (kIsNull always ranks worst), and kIsNull is evaluated correctly during the
// final per-subscription check - the realistic pattern ("price>100 and discount is null").
void test_is_null_with_indexable_predicate() {
    std::vector<pstree::AttrSchema> schema = {
        {"price", pstree::ValueType::kInteger, 0},
        {"discount", pstree::ValueType::kInteger, 0},
    };
    pstree::PSTDynamic pstd(schema);
    pstree::Subscription sub{50, {
        pstree::SubPredicate{"price", pstree::CmpOp::kGt, {std::int64_t{100}}},
        pstree::SubPredicate{"discount", pstree::CmpOp::kIsNull, {}},
    }};
    pstd.insertSubscription(sub);

    require(pstd.matchEvent({{"price", pstree::Value(std::int64_t{150})}}).size() == 1,
            "price>100 with discount absent entirely should match");
    require(pstd.matchEvent({{"price", pstree::Value(std::int64_t{150})}, {"discount", pstree::Value(std::int64_t{5})}}).empty(),
            "price>100 but discount present should not match");
    require(pstd.matchEvent({{"price", pstree::Value(std::int64_t{50})}}).empty(),
            "price<=100 should not match regardless of discount");

    pstd.deleteSubscription(50);
    require(pstd.matchEvent({{"price", pstree::Value(std::int64_t{150})}}).empty(), "after delete, nothing should match");
}

// Forces at least one group-reorganization (growing DimSigLen) by inserting more
// subscriptions on the same leaf than the initial threshold allows, then confirms every
// one of them - old and new - still matches/doesn't-match correctly, proving
// ReorganizeGroups preserves correctness across a real length change, not just leaves the
// group count unchanged.
void test_reorganize_groups_preserves_correctness() {
    std::vector<pstree::AttrSchema> schema = {
        {"acc", pstree::ValueType::kInteger, 0}, // shared access-predicate dimension, forces all subs onto one leaf
    };
    // Extra dimensions so different subscriptions get different dimension signatures,
    // exercising real group diversity within the one leaf being stressed.
    for (int i = 0; i < 10; ++i) {
        schema.push_back({"dim" + std::to_string(i), pstree::ValueType::kInteger, 0});
    }
    pstree::PSTDynamic pstd(schema);

    constexpr int kNumSubs = 40; // comfortably past the initial grow threshold (4)
    for (int i = 0; i < kNumSubs; ++i) {
        pstree::Subscription sub;
        sub.id = static_cast<std::uint64_t>(i + 1);
        sub.predicates.push_back(pstree::SubPredicate{"acc", pstree::CmpOp::kEq, {std::int64_t{0}}});
        // Each subscription also requires its own dedicated extra dimension, so it only
        // matches events that include that specific dimension too.
        sub.predicates.push_back(pstree::SubPredicate{"dim" + std::to_string(i % 10), pstree::CmpOp::kEq, {std::int64_t{i}}});
        pstd.insertSubscription(sub);
    }

    for (int i = 0; i < kNumSubs; ++i) {
        pstree::Event e = {{"acc", pstree::Value(std::int64_t{0})}, {"dim" + std::to_string(i % 10), pstree::Value(std::int64_t{i})}};
        auto m = pstd.matchEvent(e);
        require(m.size() == 1 && contains(m, static_cast<std::uint64_t>(i + 1)),
                "subscription " + std::to_string(i + 1) + " should match its own tailored event after reorganization");
    }

    // An event matching the access predicate but with the WRONG dim value for every
    // subscription should match nothing.
    pstree::Event none = {{"acc", pstree::Value(std::int64_t{0})}, {"dim0", pstree::Value(std::int64_t{-1})}};
    require(pstd.matchEvent(none).empty(), "an event satisfying the access predicate but no subscription's own extra predicate should match nothing");
}

// String interning (see pst_dynamic.hpp's StringInternTable): a string well past the OLD
// StringCodec truncation bound (formerly kPstreeStringMaxLen=32 in nats_sidecar's own usage,
// and this schema's own stringMaxLen field is now unused/ignored) must still match exactly -
// interning has no length limit at all, unlike the byte-per-element codec it replaced.
void test_string_interning_no_length_limit() {
    std::vector<pstree::AttrSchema> schema = {{"note", pstree::ValueType::kString, 16}};
    pstree::PSTDynamic pstd(schema);

    std::string longValue(200, 'x'); // far past the old 32-byte cap
    std::string longValueDiffTail = longValue.substr(0, 199) + "y"; // differs only in the last byte
    pstree::Subscription sub{1, {pstree::SubPredicate{"note", pstree::CmpOp::kEq, {longValue}}}};
    pstd.insertSubscription(sub);

    require(pstd.matchEvent({{"note", pstree::Value(longValue)}}).size() == 1,
            "a 200-byte string should match itself exactly");
    require(pstd.matchEvent({{"note", pstree::Value(longValueDiffTail)}}).empty(),
            "a 200-byte string differing only in its last byte must NOT match - the old "
            "codec would have silently confused these past its truncation bound, interning "
            "never does");
}

// Sentinel-miss guarantee at a scale where an id collision would be easy to introduce by
// accident (e.g. an off-by-one in id allocation starting the sentinel and the first real id
// at the same value): insert many distinct strings, then confirm a value NONE of them
// reference matches nothing, for several never-referenced probes, not just one.
void test_string_interning_sentinel_miss_at_scale() {
    std::vector<pstree::AttrSchema> schema = {{"tag", pstree::ValueType::kString, 16}};
    pstree::PSTDynamic pstd(schema);

    constexpr int kNumSubs = 500;
    for (int i = 0; i < kNumSubs; ++i) {
        pstree::Subscription sub;
        sub.id = static_cast<std::uint64_t>(i + 1);
        sub.predicates.push_back(
            pstree::SubPredicate{"tag", pstree::CmpOp::kEq, {std::string("tag-") + std::to_string(i)}});
        pstd.insertSubscription(sub);
    }

    for (int i = 0; i < kNumSubs; ++i) {
        auto m = pstd.matchEvent({{"tag", pstree::Value(std::string("tag-") + std::to_string(i))}});
        require(m.size() == 1 && contains(m, static_cast<std::uint64_t>(i + 1)),
                "tag-" + std::to_string(i) + " should match exactly subscription " + std::to_string(i + 1));
    }
    for (const std::string& probe : {"never-seen", "tag-", "tag-500", "TAG-0", ""}) {
        require(pstd.matchEvent({{"tag", pstree::Value(probe)}}).empty(),
                "never-referenced value '" + probe + "' must match nothing, not collide with a real id");
    }
}

// The ordering-op guardrail (see buildLowLevel's own comment): even though nats_sidecar's own
// shared grammar can never produce an ordering predicate against a string attribute (be-tree's
// parser.y's num_comp_value is integer/float only - confirmed by reading it directly), this
// locks in that invariant at pstree's own API boundary, in case a future caller ever
// constructs a SubPredicate directly, bypassing the dialect layer.
void test_string_ordering_predicate_rejected() {
    std::vector<pstree::AttrSchema> schema = {{"label", pstree::ValueType::kString, 16}};
    pstree::PSTDynamic pstd(schema);

    for (auto op : {pstree::CmpOp::kLt, pstree::CmpOp::kLe, pstree::CmpOp::kGt, pstree::CmpOp::kGe}) {
        pstree::Subscription sub{1, {pstree::SubPredicate{"label", op, {std::string("m")}}}};
        bool threw = false;
        try {
            pstd.insertSubscription(sub);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        require(threw, "an ordering predicate against a string attribute should be rejected");
    }

    pstree::Subscription betweenSub{
        2, {pstree::SubPredicate{"label", pstree::CmpOp::kBetween, {std::string("a"), std::string("z")}}}};
    bool threw = false;
    try {
        pstd.insertSubscription(betweenSub);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    require(threw, "a kBetween predicate against a string attribute should be rejected");
}

// Regression for a real bug caught by test_pst_dynamic_stress.cpp's own randomized fuzzing: the
// ordering-op-vs-string guardrail originally only checked whichever predicate selectAccPredIndex
// chose as the access predicate - too narrow, since string interning applies to ALL of a
// subscription's string-typed predicate values, not just the access predicate's. A NON-access
// ordering predicate on a string dimension would silently compare wrong (non-order-preserving)
// interned integers instead of being rejected. This subscription's "code" predicate (kEq, high
// selectivity) is always chosen as the access predicate over "label" (kLt, lower selectivity per
// opRank) - so without the fix, "label"'s kLt would slip through uncaught.
void test_string_ordering_predicate_rejected_when_not_the_access_predicate() {
    std::vector<pstree::AttrSchema> schema = {
        {"code", pstree::ValueType::kInteger, 0}, {"label", pstree::ValueType::kString, 16}};
    pstree::PSTDynamic pstd(schema);
    pstree::Subscription sub{1, {pstree::SubPredicate{"code", pstree::CmpOp::kEq, {std::int64_t{7}}},
                                  pstree::SubPredicate{"label", pstree::CmpOp::kLt, {std::string("m")}}}};
    bool threw = false;
    try {
        pstd.insertSubscription(sub);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    require(threw, "an ordering predicate on a NON-access string attribute should also be rejected");
}

// The actual point of interning the full-verification path (not just the access predicate's own
// PS-Tree indexing - see pst_dynamic.hpp's insertSubscription/matchEvent comments): a
// subscription with TWO string kElemOf predicates, where only one can be the access predicate,
// must still match/reject correctly via the OTHER one's full-verification check.
void test_two_string_elem_of_predicates_non_access_one_still_correct() {
    std::vector<pstree::AttrSchema> schema = {{"exchange", pstree::ValueType::kString, 16},
                                               {"symbol", pstree::ValueType::kString, 16}};
    pstree::PSTDynamic pstd(schema);
    // Both kElemOf, same tier - "exchange" (narrower list) loses the cardinality tie-break once
    // "symbol" has been observed with more distinct values, but either way, EXACTLY one becomes
    // the access predicate and the other is checked via full verification only.
    pstree::Subscription sub{
        1, {pstree::SubPredicate{"exchange", pstree::CmpOp::kElemOf,
                                  {std::string("A"), std::string("B")}},
            pstree::SubPredicate{"symbol", pstree::CmpOp::kElemOf,
                                  {std::string("AAPL"), std::string("MSFT")}}}};
    pstd.insertSubscription(sub);

    require(pstd.matchEvent({{"exchange", pstree::Value(std::string("A"))},
                             {"symbol", pstree::Value(std::string("AAPL"))}})
                .size() == 1,
            "exchange=A/symbol=AAPL should match (both predicates satisfied)");
    require(pstd.matchEvent({{"exchange", pstree::Value(std::string("A"))},
                             {"symbol", pstree::Value(std::string("GOOG"))}})
                .empty(),
            "exchange=A/symbol=GOOG should NOT match - symbol fails whichever predicate it is "
            "(access or full-verification)");
    require(pstd.matchEvent({{"exchange", pstree::Value(std::string("Z"))},
                             {"symbol", pstree::Value(std::string("AAPL"))}})
                .empty(),
            "exchange=Z/symbol=AAPL should NOT match - exchange fails whichever predicate it is "
            "(access or full-verification)");
}

// Regression for the findAttr-to-index optimization (matchSubscriptionIndexed, see
// predicate.hpp): a subscription's predicates and an event's own pairs can each list the SAME
// set of attributes in a DIFFERENT order from each other and from the schema's own declaration
// order - attrIndex is resolved from the SCHEMA's fixed ordinal, not from either side's own
// listing order, so this must not matter. Schema declares volume, price, symbol (that order);
// the subscription's predicates and the event's own pairs both use a scrambled, different order
// from the schema AND from each other.
void test_indexed_match_independent_of_attribute_order() {
    std::vector<pstree::AttrSchema> schema = {
        {"volume", pstree::ValueType::kInteger, 0},
        {"price", pstree::ValueType::kFloat, 0},
        {"symbol", pstree::ValueType::kString, 16},
    };
    pstree::PSTDynamic pstd(schema);
    // Predicates listed symbol, volume, price - none of these match the schema's own order.
    pstree::Subscription sub{
        1, {pstree::SubPredicate{"symbol", pstree::CmpOp::kEq, {std::string("AAPL")}},
            pstree::SubPredicate{"volume", pstree::CmpOp::kGe, {std::int64_t{100}}},
            pstree::SubPredicate{"price", pstree::CmpOp::kLe, {50.0}}}};
    pstd.insertSubscription(sub);

    // Event pairs listed price, symbol, volume - yet a THIRD order, different from both the
    // schema and the subscription's own predicate order.
    pstree::Event matching = {{"price", pstree::Value(25.0)},
                               {"symbol", pstree::Value(std::string("AAPL"))},
                               {"volume", pstree::Value(std::int64_t{200})}};
    require(pstd.matchEvent(matching).size() == 1, "all three predicates satisfied should match regardless of attribute order anywhere");

    pstree::Event nonMatching = {{"price", pstree::Value(25.0)},
                                  {"symbol", pstree::Value(std::string("MSFT"))},
                                  {"volume", pstree::Value(std::int64_t{200})}};
    require(pstd.matchEvent(nonMatching).empty(), "symbol mismatch should still correctly fail regardless of attribute order");
}

// Regression for matchSubscriptionIndexed's own "attribute absent from this event" path
// (indexed[i] == nullptr) - the indexed equivalent of findAttr() returning nullptr.
void test_indexed_match_missing_event_attribute() {
    std::vector<pstree::AttrSchema> schema = {
        {"volume", pstree::ValueType::kInteger, 0},
        {"symbol", pstree::ValueType::kString, 16},
    };
    pstree::PSTDynamic pstd(schema);
    pstree::Subscription sub{
        1, {pstree::SubPredicate{"volume", pstree::CmpOp::kGe, {std::int64_t{100}}},
            pstree::SubPredicate{"symbol", pstree::CmpOp::kEq, {std::string("AAPL")}}}};
    pstd.insertSubscription(sub);

    // Event has volume but not symbol at all - the subscription's symbol predicate must fail
    // the whole match, exactly like matchSubscription()'s own documented "absent attribute
    // always fails" rule.
    pstree::Event partial = {{"volume", pstree::Value(std::int64_t{500})}};
    require(pstd.matchEvent(partial).empty(), "an event missing an attribute a predicate needs should not match");
}

// Regression for kIsNull/kIsNotNull through matchSubscriptionIndexed specifically (both are
// intercepted before ever reaching matchValue, on both the name-based and indexed paths - this
// confirms the indexed path's own interception is correct, not just inherited by construction).
void test_indexed_match_is_null_is_not_null() {
    std::vector<pstree::AttrSchema> schema = {
        {"code", pstree::ValueType::kInteger, 0},
        {"discount", pstree::ValueType::kInteger, 0},
    };
    pstree::PSTDynamic pstd(schema);
    pstree::Subscription subNotNull{
        1, {pstree::SubPredicate{"code", pstree::CmpOp::kEq, {std::int64_t{1}}},
            pstree::SubPredicate{"discount", pstree::CmpOp::kIsNotNull, {}}}};
    pstd.insertSubscription(subNotNull);

    require(pstd.matchEvent({{"code", pstree::Value(std::int64_t{1})},
                             {"discount", pstree::Value(std::int64_t{5})}})
                .size() == 1,
            "code=1 with discount present should match kIsNotNull");
    require(pstd.matchEvent({{"code", pstree::Value(std::int64_t{1})}}).empty(),
            "code=1 with discount absent should NOT match kIsNotNull");
}

// Direct differential test between the two match functions themselves (predicate.hpp), isolated
// from PSTDynamic entirely - the most direct correctness guarantee for matchSubscriptionIndexed:
// for the SAME logical event/subscription, expressed both ways (name-based Event vs. an indexed
// array), the two functions must agree.
void test_match_subscription_indexed_agrees_with_name_based() {
    pstree::Subscription sub{
        1, {pstree::SubPredicate{"a", pstree::CmpOp::kGe, {std::int64_t{10}}},
            pstree::SubPredicate{"b", pstree::CmpOp::kEq, {std::string("x")}}}};
    for (auto& pred : sub.predicates) pstree::ensurePredicateCachedForInsert(pred);
    // Schema ordinal: a=0, b=1, c=2 (c unused by this subscription, present to exercise a
    // nullptr slot in `indexed` that this subscription never reads).
    sub.predicates[0].attrIndex = 0;
    sub.predicates[1].attrIndex = 1;

    auto check = [&](std::optional<std::int64_t> aVal, std::optional<std::string> bVal, bool expected,
                      const std::string& label) {
        pstree::Event event;
        std::vector<const pstree::Value*> indexed(3, nullptr);
        pstree::Value aStorage, bStorage;
        if (aVal) {
            aStorage = pstree::Value(*aVal);
            event.push_back({"a", aStorage});
            indexed[0] = &aStorage;
        }
        if (bVal) {
            bStorage = pstree::Value(*bVal);
            event.push_back({"b", bStorage});
            indexed[1] = &bStorage;
        }
        bool nameBased = pstree::matchSubscription(event, sub);
        bool indexBased = pstree::matchSubscriptionIndexed(indexed, sub);
        require(nameBased == indexBased, label + ": matchSubscription/matchSubscriptionIndexed disagreed");
        require(nameBased == expected, label + ": unexpected result");
    };

    check(15, std::string("x"), true, "both satisfied");
    check(5, std::string("x"), false, "a fails (below threshold)");
    check(15, std::string("y"), false, "b fails (wrong string)");
    check(std::nullopt, std::string("x"), false, "a absent from event entirely");
    check(15, std::nullopt, false, "b absent from event entirely");
}

// Direct unit test for matchSubscriptionIndexedSkippingAccessPredicate (predicate.hpp) - the
// Phase 3 optimization skipping a subscription's own access predicate at match time, since
// PSTree::matchPoint() already exactly proved it (see that function's own comment for the full
// argument, and PSTDynamic::detail::accessPredicateProvenExactlyByTreeMembership for exactly
// which operators this applies to). Confirms: (1) skipping index i truly ignores predicate i's
// own condition, even when the event's actual value would fail it - proving the skip is real, not
// accidentally still checking; (2) skipping the out-of-range sentinel (size()) behaves identically
// to the full matchSubscriptionIndexed check on every predicate; (3) a single-predicate
// subscription with its sole predicate skipped unconditionally returns true.
void test_match_subscription_indexed_skipping_access_predicate() {
    pstree::Subscription sub{
        1, {pstree::SubPredicate{"a", pstree::CmpOp::kGe, {std::int64_t{10}}},
            pstree::SubPredicate{"b", pstree::CmpOp::kEq, {std::string("x")}}}};
    for (auto& pred : sub.predicates) pstree::ensurePredicateCachedForInsert(pred);
    sub.predicates[0].attrIndex = 0;
    sub.predicates[1].attrIndex = 1;

    pstree::Value aFail(std::int64_t{5});   // fails "a >= 10"
    pstree::Value bFail(std::string("y"));  // fails "b == x"
    pstree::Value aPass(std::int64_t{15});
    pstree::Value bPass(std::string("x"));
    std::vector<const pstree::Value*> indexedBothFail{&aFail, &bFail};
    std::vector<const pstree::Value*> indexedBothPass{&aPass, &bPass};
    std::vector<const pstree::Value*> indexedAFailBPass{&aFail, &bPass};
    std::vector<const pstree::Value*> indexedAPassBFail{&aPass, &bFail};

    // Skipping index 0 (the failing "a") must still return true, since only "b" gets checked.
    require(pstree::matchSubscriptionIndexedSkippingAccessPredicate(indexedAFailBPass, sub, 0),
            "skipping a's own failing predicate must ignore it, b alone passes");
    // Skipping index 1 (the failing "b") must still return true, since only "a" gets checked.
    require(pstree::matchSubscriptionIndexedSkippingAccessPredicate(indexedAPassBFail, sub, 1),
            "skipping b's own failing predicate must ignore it, a alone passes");
    // Skipping a passing predicate changes nothing observable here - still true either way.
    require(pstree::matchSubscriptionIndexedSkippingAccessPredicate(indexedBothPass, sub, 0),
            "both pass regardless of which is skipped");

    // Sentinel (out-of-range index) must behave identically to the full check on every case.
    for (auto* indexed : {&indexedBothFail, &indexedBothPass, &indexedAFailBPass, &indexedAPassBFail}) {
        bool full = pstree::matchSubscriptionIndexed(*indexed, sub);
        bool skipNothing = pstree::matchSubscriptionIndexedSkippingAccessPredicate(
            *indexed, sub, sub.predicates.size());
        require(full == skipNothing, "sentinel skip-index must agree with the full check");
    }
    require(!pstree::matchSubscriptionIndexedSkippingAccessPredicate(indexedBothFail, sub, sub.predicates.size()),
            "sentinel skip-index with both predicates failing must still return false");

    // A single-predicate subscription with its sole (skipped) predicate must unconditionally
    // return true, regardless of the event's actual value on that attribute.
    pstree::Subscription single{2, {pstree::SubPredicate{"a", pstree::CmpOp::kGt, {std::int64_t{1000}}}}};
    for (auto& pred : single.predicates) pstree::ensurePredicateCachedForInsert(pred);
    single.predicates[0].attrIndex = 0;
    pstree::Value aWayBelow(std::int64_t{-999}); // would fail "a > 1000" if actually checked
    std::vector<const pstree::Value*> indexedSingle{&aWayBelow};
    require(pstree::matchSubscriptionIndexedSkippingAccessPredicate(indexedSingle, single, 0),
            "single-predicate subscription with its sole predicate skipped must return true unconditionally");
    require(!pstree::matchSubscriptionIndexed(indexedSingle, single),
            "sanity check: the FULL check on the same data must actually fail (proves the skip is doing real work)");
}

} // namespace

// A dimension no subscription is indexed on is never walked (its tree is empty), and a string
// dimension no predicate value references is never looked up - but the event's values on them
// must still reach the full check of subscriptions that use those dimensions in other
// predicates, and their presence must still count for `is null`.
void test_unindexed_dimensions_still_checked() {
    using pstree::CmpOp;
    pstree::PSTDynamic pstd({{"a", pstree::ValueType::kInteger},
                             {"b", pstree::ValueType::kFloat},
                             {"name", pstree::ValueType::kString},
                             {"tag", pstree::ValueType::kString}});
    // Indexed on a (equality ranks first); b, name and tag only take part in the full check.
    pstd.insertSubscription({1, {P("a", CmpOp::kEq, {std::int64_t{5}}), P("b", CmpOp::kGt, {3.0})}});
    pstd.insertSubscription({2, {P("a", CmpOp::kEq, {std::int64_t{5}}),
                                 P("name", CmpOp::kNe, {pstree::Value(std::string("x"))})}});
    // tag: no predicate value at all, so its intern table stays empty.
    pstd.insertSubscription({3, {P("a", CmpOp::kEq, {std::int64_t{5}}), P("tag", CmpOp::kIsNull, {})}});

    auto match = [&](pstree::Event e) {
        auto m = pstd.matchEvent(e);
        std::sort(m.begin(), m.end());
        return m;
    };
    using V = std::vector<std::uint64_t>;
    require(match({{"a", std::int64_t{5}}, {"b", 4.0}, {"name", std::string("y")}}) == V{1, 2, 3},
            "unindexed: all three match");
    require(match({{"a", std::int64_t{5}}, {"b", 2.0}, {"name", std::string("x")}}) == V{3},
            "unindexed: b and name values checked");
    require(match({{"a", std::int64_t{5}}, {"b", 4.0}, {"tag", std::string("t")}}) == V{1},
            "unindexed: tag present, sub 3 out; name absent, sub 2 out");
    require(match({{"a", std::int64_t{6}}, {"b", 4.0}}).empty(), "unindexed: a decides");

    pstree::IndexedEvent ie = {{0, pstree::Value(std::int64_t{5})}, {1, pstree::Value(4.0)},
                               {3, pstree::Value(std::string("t"))}};
    auto m = pstd.matchIndexedEvent(ie);
    require(m == V{1}, "unindexed: IndexedEvent agrees");
    require(pstd.matchIndexedEventCount(ie) == 1, "unindexed: count agrees");
}

// ---- Measured selectivity (estimateMatchFraction / reselectAccessPredicates) ----

// 1000 events: price = i/10 (0..99.9), vol = i % 10, sym = "S0".."S3" on even events only.
pstree::Event statsEvent(int i, bool symEveryEvent) {
    pstree::Event e = {{"price", static_cast<double>(i) / 10.0}, {"vol", std::int64_t{i % 10}}};
    if (symEveryEvent) {
        e.push_back({"sym", std::string("S") + std::to_string(i % 4)});
    } else if (i % 2 == 0) {
        e.push_back({"sym", std::string("S") + std::to_string((i / 2) % 4)});
    }
    return e;
}

std::vector<pstree::AttrSchema> statsSchema() {
    return {{"price", pstree::ValueType::kFloat},
            {"vol", pstree::ValueType::kInteger},
            {"sym", pstree::ValueType::kString}};
}

bool near(std::optional<double> v, double want, double tol = 0.005) {
    return v && *v > want - tol && *v < want + tol;
}

void test_measured_selectivity_estimates() {
    using pstree::CmpOp;
    pstree::PSTDynamic pstd(statsSchema());
    pstd.setStatsSampleInterval(1);
    require(!pstd.estimateMatchFraction(P("price", CmpOp::kGt, {90.0})), "stats: no estimate before events");
    for (int i = 0; i < 1000; ++i) pstd.matchEvent(statsEvent(i, false));
    require(pstd.sampledEventCount() == 1000, "stats: every event sampled at interval 1");
    require(!pstd.estimateMatchFraction(P("price", CmpOp::kGt, {90.0})), "stats: no estimate before a snapshot");
    require(pstd.reselectAccessPredicates() == 0, "stats: nothing stored, nothing moved");

    auto est = [&](pstree::SubPredicate p) { return pstd.estimateMatchFraction(p); };
    using S = std::string;
    require(near(est(P("price", CmpOp::kGt, {90.0})), 0.099), "stats: price > 90");
    require(near(est(P("price", CmpOp::kGe, {90.0})), 0.100), "stats: price >= 90");
    require(near(est(P("price", CmpOp::kLt, {5.0})), 0.050), "stats: price < 5");
    require(near(est(P("price", CmpOp::kLe, {5.0})), 0.051), "stats: price <= 5");
    require(near(est(P("price", CmpOp::kBetween, {10.0, 19.95})), 0.100), "stats: price between");
    require(near(est(P("price", CmpOp::kBetween, {20.0, 10.0})), 0.0005, 0.0001), "stats: empty between");
    require(near(est(P("vol", CmpOp::kEq, {std::int64_t{3}})), 0.1), "stats: vol = 3");
    require(near(est(P("vol", CmpOp::kElemOf, {std::int64_t{1}, std::int64_t{2}})), 0.2), "stats: vol in");
    require(near(est(P("vol", CmpOp::kNe, {std::int64_t{3}})), 1.0), "stats: != reaches every value");
    // sym: on half the events, four values; no subscription references any of them.
    require(near(est(P("sym", CmpOp::kEq, {pstree::Value(S("S1"))})), 0.125), "stats: unreferenced string");
    require(near(est(P("sym", CmpOp::kEq, {pstree::Value(S("none"))})), 0.0005, 0.0001),
            "stats: unseen string counts half a sample");
    require(near(est(P("sym", CmpOp::kIsNotNull, {})), 0.5), "stats: is not null = presence");
    require(!est(P("sym", CmpOp::kIsNull, {})), "stats: is null never estimated");
    require(!est(P("sym", CmpOp::kGt, {pstree::Value(S("S1"))})), "stats: no order on string hashes");

    // A literal interned after sampling resolves back to its text.
    pstd.insertSubscription({1, {P("sym", CmpOp::kEq, {pstree::Value(S("S2"))})}});
    pstree::SubPredicate interned = P("sym", CmpOp::kEq, {pstree::Value(std::int64_t{0})});
    require(near(est(interned), 0.125), "stats: interned literal resolves to its string");

    pstree::PSTDynamic off(statsSchema());
    off.setStatsSampleInterval(0);
    for (int i = 0; i < 1000; ++i) off.matchEvent(statsEvent(i, false));
    off.reselectAccessPredicates();
    require(off.sampledEventCount() == 0 && !off.estimateMatchFraction(P("price", CmpOp::kGt, {90.0})),
            "stats: interval 0 disables sampling");
}

void test_measured_selectivity_chooses_and_reselects() {
    using pstree::CmpOp;
    using S = std::string;
    pstree::PSTDynamic pstd(statsSchema());
    pstd.setStatsSampleInterval(1);
    // Static ranking: equality first, so sym (a quarter of events) is indexed.
    pstree::Subscription narrow{1, {P("sym", CmpOp::kEq, {pstree::Value(S("S1"))}), P("price", CmpOp::kGt, {99.0})}};
    // Two ranges of the same tier: static takes the first (55%); the second (50.5%) is only
    // slightly better, so reselection must leave it alone.
    pstree::Subscription close{2, {P("price", CmpOp::kGt, {45.0}), P("price", CmpOp::kLt, {50.5})}};
    pstd.insertSubscription(narrow);
    pstd.insertSubscription(close);
    require(pstd.accessPredicateIndex(1) == 0u && pstd.accessPredicateIndex(2) == 0u, "reselect: static choices");
    require(!pstd.reselectDue(), "reselect: not due before events");

    for (int i = 0; i < 1000; ++i) pstd.matchEvent(statsEvent(i, true));
    require(pstd.reselectDue(), "reselect: due after enough sampled events");
    {
        // Single-predicate subscriptions alone: nothing to choose, never due.
        pstree::PSTDynamic single(statsSchema());
        single.setStatsSampleInterval(1);
        single.insertSubscription({1, {P("price", CmpOp::kGt, {50.0})}});
        single.insertSubscription({2, narrow.predicates});
        single.deleteSubscription(2);
        for (int i = 0; i < 1000; ++i) single.matchEvent(statsEvent(i, true));
        require(!single.reselectDue(), "reselect: never due without a multi-predicate subscription");
        single.insertSubscription({3, narrow.predicates});
        require(single.reselectDue(), "reselect: due once one exists");
    }
    require(pstd.reselectAccessPredicates() == 1, "reselect: one subscription moved");
    require(pstd.accessPredicateIndex(1) == 1u, "reselect: sym = S1 -> price > 99");
    require(pstd.accessPredicateIndex(2) == 0u, "reselect: small gain does not move");
    require(!pstd.reselectDue(), "reselect: not due right after a pass");

    // Inserted now, the same shapes are chosen from the stats directly.
    pstd.insertSubscription({3, narrow.predicates});
    pstd.insertSubscription({4, close.predicates});
    require(pstd.accessPredicateIndex(3) == 1u && pstd.accessPredicateIndex(4) == 1u,
            "reselect: insert uses measured selectivity");

    std::vector<pstree::Subscription> subs = {narrow, close, {3, narrow.predicates}, {4, close.predicates}};
    for (auto& sub : subs) {
        for (auto& pred : sub.predicates) pstree::ensurePredicateCachedForInsert(pred);
    }
    auto check = [&](const std::string& what) {
        for (int i = 0; i < 1000; i += 7) {
            pstree::Event e = statsEvent(i, true);
            auto got = pstd.matchEvent(e);
            std::sort(got.begin(), got.end());
            std::vector<std::uint64_t> want;
            for (const auto& sub : subs) {
                if (pstree::matchSubscription(e, sub)) want.push_back(sub.id);
            }
            if (got != want) {
                require(false, what + ": event " + std::to_string(i));
                return;
            }
        }
    };
    check("reselect: matches unchanged");
    for (std::uint64_t id : {1, 2, 3, 4}) pstd.deleteSubscription(id);
    for (int i = 0; i < 1000; i += 7) {
        require(pstd.matchEvent(statsEvent(i, true)).empty(), "reselect: moved subscriptions deleted cleanly");
    }
}

// Random subscriptions over three dimensions with every operator, inserted before and while
// events flow, with reselection passes and deletes in between: the matches must always equal
// a brute-force check of every live subscription.
void test_measured_selectivity_differential() {
    using pstree::CmpOp;
    std::mt19937 rng(42);
    pstree::PSTDynamic pstd(statsSchema());
    pstd.setStatsSampleInterval(1);
    auto randPred = [&](int dim) -> pstree::SubPredicate {
        std::uniform_int_distribution<int> opPick(0, 5);
        int op = opPick(rng);
        if (dim == 0) {
            double a = std::uniform_real_distribution<double>(0, 100)(rng);
            double b = std::uniform_real_distribution<double>(0, 100)(rng);
            switch (op) {
                case 0: return P("price", CmpOp::kGt, {a});
                case 1: return P("price", CmpOp::kLt, {a});
                case 2: return P("price", CmpOp::kBetween, {std::min(a, b), std::max(a, b)});
                case 3: return P("price", CmpOp::kGe, {a});
                case 4: return P("price", CmpOp::kNe, {static_cast<double>(static_cast<int>(a)) / 10.0});
                default: return P("price", CmpOp::kLe, {a});
            }
        }
        if (dim == 1) {
            std::int64_t v = std::uniform_int_distribution<std::int64_t>(0, 9)(rng);
            switch (op) {
                case 0: return P("vol", CmpOp::kEq, {v});
                case 1: return P("vol", CmpOp::kNe, {v});
                case 2: return P("vol", CmpOp::kElemOf, {v, (v + 3) % 10});
                case 3: return P("vol", CmpOp::kNotElemOf, {v});
                case 4: return P("vol", CmpOp::kGt, {v});
                default: return P("vol", CmpOp::kIsNotNull, {});
            }
        }
        std::string v = "S" + std::to_string(std::uniform_int_distribution<int>(0, 5)(rng));
        switch (op) {
            case 0: case 1: return P("sym", CmpOp::kEq, {pstree::Value(v)});
            case 2: return P("sym", CmpOp::kNe, {pstree::Value(v)});
            case 3: return P("sym", CmpOp::kElemOf, {pstree::Value(v), pstree::Value(std::string("S9"))});
            case 4: return P("sym", CmpOp::kIsNull, {});
            default: return P("sym", CmpOp::kIsNotNull, {});
        }
    };
    std::vector<pstree::Subscription> live;
    std::uint64_t nextId = 1;
    auto addSubs = [&](int n) {
        for (int k = 0; k < n; ++k) {
            pstree::Subscription sub{nextId++, {}};
            int npred = std::uniform_int_distribution<int>(1, 3)(rng);
            for (int d = 0; d < npred; ++d) sub.predicates.push_back(randPred(std::uniform_int_distribution<int>(0, 2)(rng)));
            pstd.insertSubscription(sub);
            for (auto& pred : sub.predicates) pstree::ensurePredicateCachedForInsert(pred);
            live.push_back(sub);
        }
    };
    auto randEvent = [&]() {
        pstree::Event e;
        // Skewed: price mostly low, vol mostly small, sym often absent.
        double u = std::uniform_real_distribution<double>(0, 1)(rng);
        e.push_back({"price", 100.0 * u * u});
        if (rng() % 5 != 0) e.push_back({"vol", std::int64_t(std::min<int>(9, std::geometric_distribution<int>(0.4)(rng)))});
        if (rng() % 3 == 0) e.push_back({"sym", "S" + std::to_string(rng() % 6)});
        return e;
    };
    int mismatches = 0;
    auto runEvents = [&](int n) {
        for (int i = 0; i < n; ++i) {
            pstree::Event e = randEvent();
            auto got = pstd.matchEvent(e);
            std::sort(got.begin(), got.end());
            std::vector<std::uint64_t> want;
            for (const auto& sub : live) {
                if (pstree::matchSubscription(e, sub)) want.push_back(sub.id);
            }
            std::sort(want.begin(), want.end());
            if (got != want) ++mismatches;
        }
    };
    std::size_t moved = 0;
    addSubs(150);
    for (int round = 0; round < 6; ++round) {
        runEvents(600);
        moved += pstd.reselectAccessPredicates();
        runEvents(200);
        addSubs(40);
        for (int k = 0; k < 25 && !live.empty(); ++k) {
            std::size_t at = rng() % live.size();
            pstd.deleteSubscription(live[at].id);
            live.erase(live.begin() + static_cast<std::ptrdiff_t>(at));
        }
    }
    runEvents(500);
    require(mismatches == 0, "differential: " + std::to_string(mismatches) + " events mismatched");
    require(moved > 0, "differential: reselection moved some subscriptions");
    for (const auto& sub : live) pstd.deleteSubscription(sub.id);
    require(pstd.matchEvent(randEvent()).empty(), "differential: empty after deleting all");
}

// An IndexedEvent may carry a string attribute as its id from StringInternTable::idForEvent()
// instead of the string (nats_sidecar does, to skip copying each string into the event). Both
// forms - and an event mixing them, repeating the attribute - must match exactly as the string
// does, and must feed the same selectivity samples: two engines given the same subscriptions,
// one fed strings and one fed ids, must reach the same estimates and the same reselections.
void test_indexed_event_string_ids() {
    using pstree::CmpOp;
    std::mt19937 rng(7);
    // raw and ids sample every event, the same events in the same order; mix samples none.
    pstree::PSTDynamic raw(statsSchema()), ids(statsSchema()), mix(statsSchema());
    raw.setStatsSampleInterval(1);
    ids.setStatsSampleInterval(1);
    mix.setStatsSampleInterval(0);
    const std::size_t priceAt = *ids.attributeIndex("price"), volAt = *ids.attributeIndex("vol"),
                      symAt = *ids.attributeIndex("sym");
    require(ids.stringInternTable(symAt) != nullptr, "string ids: sym has an intern table");
    require(ids.stringInternTable(priceAt) == nullptr && ids.stringInternTable(volAt) == nullptr,
            "string ids: no intern table for a non-string attribute");
    require(ids.stringInternTable(99) == nullptr, "string ids: no intern table outside the schema");

    auto symPred = [&]() -> pstree::SubPredicate {
        std::string v = "S" + std::to_string(rng() % 8);
        switch (rng() % 5) {
            case 0: return P("sym", CmpOp::kNe, {pstree::Value(v)});
            case 1: return P("sym", CmpOp::kElemOf, {pstree::Value(v), pstree::Value(std::string("S9"))});
            case 2: return P("sym", CmpOp::kNotElemOf, {pstree::Value(v)});
            default: return P("sym", CmpOp::kEq, {pstree::Value(v)});
        }
    };
    std::vector<pstree::Subscription> live;
    for (std::uint64_t id = 1; id <= 200; ++id) {
        pstree::Subscription sub{id, {symPred()}};
        if (rng() % 2) sub.predicates.push_back(P("price", CmpOp::kGt, {static_cast<double>(rng() % 100)}));
        if (rng() % 3 == 0) sub.predicates.push_back(symPred());
        raw.insertSubscription(sub);
        ids.insertSubscription(sub);
        mix.insertSubscription(sub);
        for (auto& pred : sub.predicates) pstree::ensurePredicateCachedForInsert(pred);
        live.push_back(sub);
    }
    const pstree::StringInternTable& table = *ids.stringInternTable(symAt);
    const pstree::StringInternTable& mixTable = *mix.stringInternTable(symAt);
    require(table.idForEvent("never seen") < 0, "string ids: an unreferenced string gets an id below 0");

    int mismatches = 0;
    for (int i = 0; i < 4000; ++i) {
        const double price = static_cast<double>(rng() % 1000) / 10.0;
        // S0..S7 are referenced by some subscription, S10..S13 by none.
        const std::string sym = "S" + std::to_string(rng() % 2 ? rng() % 8 : 10 + rng() % 4);
        const bool hasSym = rng() % 4 != 0;
        pstree::Event named = {{"price", price}};
        if (hasSym) named.push_back({"sym", sym});
        std::vector<std::uint64_t> want;
        for (const auto& sub : live) {
            if (pstree::matchSubscription(named, sub)) want.push_back(sub.id);
        }
        std::sort(want.begin(), want.end());

        pstree::IndexedEvent asString = {{priceAt, price}};
        pstree::IndexedEvent asId = {{priceAt, price}};
        pstree::IndexedEvent mixed = {{priceAt, price}};
        if (hasSym) {
            asString.push_back({symAt, sym});
            asId.push_back({symAt, table.idForEvent(sym)});
            // Repeated, alternating forms: the last occurrence (`sym`) wins either way.
            if (i % 3 == 2) {
                mixed.push_back({symAt, mixTable.idForEvent("S5")});
                mixed.push_back({symAt, mixTable.idForEvent(sym)});
            } else if (i % 3 == 1) {
                mixed.push_back({symAt, std::string("S3")});
                mixed.push_back({symAt, mixTable.idForEvent("S4")});
                mixed.push_back({symAt, std::string("S12")});
                mixed.push_back({symAt, sym});
            } else {
                mixed.push_back({symAt, mixTable.idForEvent("S3")});
                mixed.push_back({symAt, std::string("S4")});
                mixed.push_back({symAt, mixTable.idForEvent("S12")});
                mixed.push_back({symAt, mixTable.idForEvent(sym)});
            }
        }
        auto check = [&](std::vector<std::uint64_t> got, std::size_t count) {
            std::sort(got.begin(), got.end());
            if (got != want || count != want.size()) ++mismatches;
        };
        check(raw.matchIndexedEvent(asString), raw.matchIndexedEventCount(asString));
        check(ids.matchIndexedEvent(asId), ids.matchIndexedEventCount(asId));
        const pstree::IndexedEvent before = mixed;
        check(mix.matchIndexedEvent(mixed), mix.matchIndexedEventCount(mixed));
        if (mixed.size() != before.size() || !std::equal(mixed.begin(), mixed.end(), before.begin(),
                [](const auto& a, const auto& b) { return a.index == b.index && a.val == b.val; })) {
            ++mismatches; // the caller's event must never be written to
        }
    }
    require(mismatches == 0, "string ids: " + std::to_string(mismatches) + " events mismatched");

    require(raw.sampledEventCount() == ids.sampledEventCount(), "string ids: same number of samples");
    require(raw.reselectAccessPredicates() == ids.reselectAccessPredicates(),
            "string ids: same reselections from the same samples");
    for (int k = 0; k < 14; ++k) {
        const std::string v = "S" + std::to_string(k);
        for (CmpOp op : {CmpOp::kEq, CmpOp::kNe, CmpOp::kIsNotNull}) {
            auto pred = op == CmpOp::kIsNotNull ? P("sym", op, {}) : P("sym", op, {pstree::Value(v)});
            auto a = raw.estimateMatchFraction(pred), b = ids.estimateMatchFraction(pred);
            require(a.has_value() && a == b, "string ids: same estimate for sym vs " + v);
        }
    }
    for (const auto& sub : live) {
        require(raw.accessPredicateIndex(sub.id) == ids.accessPredicateIndex(sub.id),
                "string ids: same access predicate for subscription " + std::to_string(sub.id));
    }
}

// At the default interval, the first kMinSampledEvents events are all sampled - the first
// reselection is due after that many events, not interval times as many - then one in the
// interval.
void test_measured_selectivity_warm_up() {
    using pstree::CmpOp;
    using S = std::string;
    pstree::PSTDynamic pstd(statsSchema());
    require(pstd.statsSampleInterval() == pstree::PSTDynamic::kDefaultStatsSampleInterval, "warm-up: default interval");
    pstd.insertSubscription({1, {P("sym", CmpOp::kEq, {pstree::Value(S("S1"))}), P("price", CmpOp::kGt, {99.0})}});
    const auto warm = static_cast<int>(pstree::PSTDynamic::kMinSampledEvents);
    for (int i = 0; i < warm - 1; ++i) pstd.matchEvent(statsEvent(i, true));
    require(pstd.sampledEventCount() == pstree::PSTDynamic::kMinSampledEvents - 1, "warm-up: every event sampled");
    require(!pstd.reselectDue(), "warm-up: not due one event early");
    pstd.matchEvent(statsEvent(warm - 1, true));
    require(pstd.reselectDue(), "warm-up: due after kMinSampledEvents events");
    require(pstd.reselectAccessPredicates() == 1 && pstd.accessPredicateIndex(1) == 1u,
            "warm-up: first pass moves sym = S1 -> price > 99");
    const int interval = static_cast<int>(pstd.statsSampleInterval());
    for (int i = 0; i < 10 * interval; ++i) pstd.matchEvent(statsEvent(i, true));
    const auto after = pstd.sampledEventCount() - pstree::PSTDynamic::kMinSampledEvents;
    require(after >= 9 && after <= 11, "warm-up over: one event in the interval, got " + std::to_string(after));

    pstree::PSTDynamic off(statsSchema());
    off.setStatsSampleInterval(0);
    for (int i = 0; i < 300; ++i) off.matchEvent(statsEvent(i, true));
    require(off.sampledEventCount() == 0, "warm-up: interval 0 still samples nothing");
}

int main() {
    test_indexed_event_string_ids();
    test_measured_selectivity_warm_up();
    test_measured_selectivity_estimates();
    test_measured_selectivity_chooses_and_reselects();
    test_measured_selectivity_differential();
    test_unindexed_dimensions_still_checked();
    test_select_acc_pred_matches_paper();
    test_select_acc_pred_prefers_higher_cardinality_dimension();
    test_delete_uses_stored_access_predicate_not_a_recomputed_one();
    test_section_5_3_event_matching();
    test_individual_subscription_matches();
    test_decimal_predicates();
    test_delete_subscription();
    test_elem_of_access_predicate();
    test_ne_only_access_predicate_fallback();
    test_is_not_null_only_access_predicate();
    test_is_null_only_predicate_indexed();
    test_off_schema_predicate_rejected();
    test_is_null_only_predicate_multiple_attributes();
    test_is_null_with_indexable_predicate();
    test_reorganize_groups_preserves_correctness();
    test_string_interning_no_length_limit();
    test_string_interning_sentinel_miss_at_scale();
    test_string_ordering_predicate_rejected();
    test_string_ordering_predicate_rejected_when_not_the_access_predicate();
    test_two_string_elem_of_predicates_non_access_one_still_correct();
    test_indexed_match_independent_of_attribute_order();
    test_indexed_match_missing_event_attribute();
    test_indexed_match_is_null_is_not_null();
    test_match_subscription_indexed_agrees_with_name_based();
    test_match_subscription_indexed_skipping_access_predicate();
    test_repeated_event_attribute_last_occurrence_wins();
    test_select_acc_pred_demotes_low_cardinality_equality();
    test_intern_and_observed_values_shrink_on_delete();

    if (g_failures > 0) {
        std::cerr << g_failures << " test(s) failed\n";
        return 1;
    }
    std::cout << "All pst_dynamic tests passed\n";
    return 0;
}
