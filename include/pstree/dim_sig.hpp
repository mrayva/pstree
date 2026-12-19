#pragma once

// Dimension signature (paper Section 5.1): "A group has a dimension signature, which is in
// fact a Bloom filter. A subscription is assigned to a group if that group's dimension
// signature is equal to the result when we create a Bloom filter on that subscription's
// dimensions." Per Fig. 3's own worked example (a subscription's signature covers EVERY
// dimension it has a predicate on, including its own access predicate's dimension, not just
// the "other" ones - confirmed there: S1/S2 have predicates on {attr1,attr2}, signature
// "110"; S5/S6 have predicates on all three dimensions, signature "111").
//
// The paper gives no pseudocode for the Bloom filter itself (hash count, bit width, or the
// thresholds[] growth schedule) - Fig. 3's own signatures ("110"/"011"/"111") are exact
// 3-bit presence vectors, which only look like real Bloom filter output because the example
// has exactly 3 dimensions and a 3-bit filter (no real hash collisions possible at that
// size) - not something a real hash function's output can be reproduced byte-for-byte from
// the paper alone. This implementation is therefore verified against the WORKED EXAMPLE at
// the semantic level (which subscriptions land in the same vs. different groups), not by
// trying to reproduce its literal bit strings - see test_pst_dynamic.cpp.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string_view>
#include <vector>

namespace pstree {

class DimSig {
public:
    explicit DimSig(std::size_t numBits)
        : numBits_(numBits), numWords_((numBits + 63) / 64) {
        if (numWords_ > kInlineWords) heap_.assign(numWords_, 0);
    }

    std::size_t numBits() const { return numBits_; }

    // The hash add() derives its bits from - exposed so a caller can compute it once per
    // dimension name and reuse it via addHash() (PSTDynamic does, for both the per-dimension
    // names it already knows at construction and every per-event signature it builds).
    static std::uint64_t hashDim(std::string_view dim) { return std::hash<std::string_view>{}(dim); }

    // Standard Kirsch-Mitzenmacher double hashing: two independent-enough hashes from one
    // std::hash call (split high/low), combined linearly for `kNumHashes` derived hash
    // functions - avoids computing kNumHashes genuinely independent hash functions.
    void add(std::string_view dim) { addHash(hashDim(dim)); }

    // Same bits as add(dim) for full == hashDim(dim).
    void addHash(std::uint64_t full) {
        std::uint32_t h1 = static_cast<std::uint32_t>(full);
        std::uint32_t h2 = static_cast<std::uint32_t>(full >> 32) | 1u; // odd, avoids h2=0 degenerating to one hash
        for (int i = 0; i < kNumHashes; ++i) {
            std::uint64_t combined = static_cast<std::uint64_t>(h1) + static_cast<std::uint64_t>(i) * h2;
            setBit(combined % numBits_);
        }
    }

    // The bits addHash(full) sets, as one word, for a signature of numBits <= 64 bits - lets a
    // caller build a one-word signature without constructing a DimSig.
    static std::uint64_t wordForHash(std::uint64_t full, std::size_t numBits) {
        std::uint32_t h1 = static_cast<std::uint32_t>(full);
        std::uint32_t h2 = static_cast<std::uint32_t>(full >> 32) | 1u;
        std::uint64_t word = 0;
        for (int i = 0; i < kNumHashes; ++i) {
            std::uint64_t combined = static_cast<std::uint64_t>(h1) + static_cast<std::uint64_t>(i) * h2;
            word |= std::uint64_t{1} << (combined % numBits);
        }
        return word;
    }

    // isSubsetOf() against a one-word signature (see wordForHash); this signature must be
    // numBits() <= 64 too.
    bool isSubsetOfWord(std::uint64_t other) const { return (inline_[0] & ~other) == 0; }

    // True iff every bit set in `this` is also set in `other` - i.e. `this` is a
    // (Bloom-filter-approximate) subset of `other`. Used both ways in this codebase: a
    // group's own dimension signature must be a subset of an event's (Algorithm 5, line 8),
    // and two DimSigs of the SAME length are compared for exact equality (operator==) to
    // decide whether a subscription belongs to an existing group.
    bool isSubsetOf(const DimSig& other) const {
        const std::uint64_t* mine = words();
        const std::uint64_t* theirs = other.words();
        std::size_t n = std::min(numWords_, other.numWords_);
        for (std::size_t i = 0; i < n; ++i) {
            if ((mine[i] & ~theirs[i]) != 0) return false;
        }
        // Any words beyond `other`'s length are implicitly all-zero on other's side - if
        // `this` has any bit set there, it can't be a subset.
        for (std::size_t i = n; i < numWords_; ++i) {
            if (mine[i] != 0) return false;
        }
        return true;
    }

    bool operator==(const DimSig& other) const {
        return numBits_ == other.numBits_ &&
               std::equal(words(), words() + numWords_, other.words());
    }

    struct Hasher {
        std::size_t operator()(const DimSig& sig) const {
            std::size_t h = sig.numBits_;
            const std::uint64_t* w = sig.words();
            for (std::size_t i = 0; i < sig.numWords_; ++i) {
                h ^= std::hash<std::uint64_t>{}(w[i]) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
            }
            return h;
        }
    };

private:
    static constexpr int kNumHashes = 2;
    // PSTDynamic uses DimSigLen itself as the bit width: 4 bits to start, +1 each time a
    // leaf's group count crosses growThreshold (pst_dynamic.hpp). Up to 256 bits fit inline,
    // so building one - once per event per distinct length on the match path - never touches
    // the heap in practice.
    static constexpr std::size_t kInlineWords = 4;

    const std::uint64_t* words() const { return numWords_ > kInlineWords ? heap_.data() : inline_.data(); }
    std::uint64_t* words() { return numWords_ > kInlineWords ? heap_.data() : inline_.data(); }

    void setBit(std::size_t bit) { words()[bit / 64] |= (std::uint64_t{1} << (bit % 64)); }

    std::size_t numBits_;
    std::size_t numWords_;
    std::array<std::uint64_t, kInlineWords> inline_{};
    std::vector<std::uint64_t> heap_; // only when numWords_ > kInlineWords
};

// Builds a signature covering every dimension in `dims`, at the given bit width - the
// per-subscription (or per-event) signature computation Algorithm 4/5/6 call
// CalculateDimSig.
template <typename DimRange>
DimSig calculateDimSig(const DimRange& dims, std::size_t numBits) {
    DimSig sig(numBits);
    for (const auto& dim : dims) {
        sig.add(dim);
    }
    return sig;
}

} // namespace pstree
