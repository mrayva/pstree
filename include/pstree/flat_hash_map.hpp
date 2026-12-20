#pragma once

// A small open-addressing hash map for the match path's per-event lookups: PSTree's
// equality buckets (ps_tree.hpp) and StringInternTable's string -> id map (pst_dynamic.hpp).
// Both used std::unordered_map, and both are probed once per event per dimension - together
// ~24% of worker time in nats_sidecar's mixed-subscription profile. A std::unordered_map
// lookup there pays a division by a prime to pick the bucket, a pointer chase to a separate
// node, and a full key compare. Here:
//   - slots sit in one array, sized to a power of two (a mask picks the slot) and kept at most
//     half full, so a probe usually ends at its first or second slot;
//   - each slot stores its key's full hash, compared before the key, so a probe that meets
//     another key almost never touches that key's bytes;
//   - an empty map answers find() without hashing at all.
// Linear probing with backward-shift deletion: no tombstones, so a map that sees inserts and
// erases for its whole life (subscriptions coming and going) never degrades.
//
// Not a general replacement: element addresses change when the map grows (callers keep no
// pointers into it), and iteration order is unspecified.

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string_view>
#include <utility>
#include <vector>

namespace pstree {

namespace detail {

#if defined(__SIZEOF_INT128__)
inline std::uint64_t flatMum(std::uint64_t a, std::uint64_t b) noexcept {
    const unsigned __int128 r = static_cast<unsigned __int128>(a) * b;
    return static_cast<std::uint64_t>(r) ^ static_cast<std::uint64_t>(r >> 64);
}
#else
inline std::uint64_t flatMum(std::uint64_t a, std::uint64_t b) noexcept {
    std::uint64_t h = (a ^ (b * 0x9e3779b97f4a7c15ULL)) * 0xbf58476d1ce4e5b9ULL;
    return h ^ (h >> 31);
}
#endif

inline std::uint64_t load64(const unsigned char* p) noexcept {
    std::uint64_t v;
    std::memcpy(&v, p, 8);
    return v;
}
inline std::uint64_t load32(const unsigned char* p) noexcept {
    std::uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}

// wyhash's short-input construction: up to 16 bytes are read as two (possibly overlapping)
// words with no loop and no zero-padding, then mixed by one 64x64->128 multiply. Event string
// values (tickers, exchange codes, enum-like labels) are almost always that short; longer ones
// take one multiply per 16 bytes, the last 16 overlapping. Replaces std::hash<std::string_view>
// (_Hash_bytes, a serial loop over 8-byte words) on the per-event interning lookup. Not seeded
// - neither was std::hash - so crafted collisions are no easier than before.
inline std::uint64_t hashBytes(const char* data, std::size_t n) noexcept {
    constexpr std::uint64_t k0 = 0xa0761d6478bd642fULL, k1 = 0xe7037ed1a0b428dbULL,
                            k2 = 0x8ebc6af09c88c6e3ULL;
    const auto* p = reinterpret_cast<const unsigned char*>(data);
    std::uint64_t a, b;
    if (n <= 16) {
        if (n >= 8) {
            a = load64(p);
            b = load64(p + n - 8);
        } else if (n >= 4) {
            a = (load32(p) << 32) | load32(p + n - 4);
            b = 0;
        } else if (n > 0) {
            a = (std::uint64_t{p[0]} << 16) | (std::uint64_t{p[n >> 1]} << 8) | p[n - 1];
            b = 0;
        } else {
            a = b = 0;
        }
    } else {
        std::uint64_t h = 0;
        std::size_t off = 0;
        for (; off + 16 < n; off += 16) h = flatMum(load64(p + off) ^ k0 ^ h, load64(p + off + 8) ^ k1);
        a = load64(p + n - 16) ^ h;
        b = load64(p + n - 8);
    }
    return flatMum(flatMum(a ^ k0, b ^ k1) ^ k2, static_cast<std::uint64_t>(n) ^ k1);
}

} // namespace detail

// Hash for std::string keys probed by std::string_view (heterogeneous lookup).
struct StringBytesHash {
    std::size_t operator()(std::string_view s) const noexcept {
        return static_cast<std::size_t>(detail::hashBytes(s.data(), s.size()));
    }
};

// K and V must be default-constructible and movable. Hash is called on keys and on whatever
// find()/tryEmplace() are probed with; Eq compares a stored key with a probe.
template <typename K, typename V, typename Hash, typename Eq = std::equal_to<>>
class FlatHashMap {
public:
    FlatHashMap() = default;
    FlatHashMap(FlatHashMap&&) noexcept = default;
    FlatHashMap& operator=(FlatHashMap&&) noexcept = default;
    FlatHashMap(const FlatHashMap&) = default;
    FlatHashMap& operator=(const FlatHashMap&) = default;

    bool empty() const noexcept { return size_ == 0; }
    std::size_t size() const noexcept { return size_; }

    // The value stored under a key equal to `probe`, or nullptr.
    template <typename P>
    V* find(const P& probe) noexcept {
        return const_cast<V*>(std::as_const(*this).find(probe));
    }
    template <typename P>
    const V* find(const P& probe) const noexcept {
        if (size_ == 0) return nullptr;
        return findHashed(probe, static_cast<std::uint64_t>(Hash{}(probe)));
    }

    // find() for a caller that already has Hash{}(probe) - computed once and used for more
    // than this lookup (StringInternTable::idForEvent).
    template <typename P>
    const V* findHashed(const P& probe, std::uint64_t hash) const noexcept {
        if (size_ == 0) return nullptr;
        const std::uint64_t tag = hash | (std::uint64_t{1} << 63);
        for (std::size_t i = tag & mask_;; i = (i + 1) & mask_) {
            const Slot& s = slots_[i];
            if (s.tag == 0) return nullptr;
            if (s.tag == tag && Eq{}(s.key, probe)) return &s.value;
        }
    }

    // The value stored under `key`, inserting a default-constructed one first if absent;
    // .second says whether it was inserted. The reference is valid until the next insert.
    template <typename P>
    std::pair<V*, bool> tryEmplace(const P& key) {
        if ((size_ + 1) * 2 > slots_.size()) grow();
        const std::uint64_t tag = tagOf(key);
        std::size_t i = tag & mask_;
        for (;; i = (i + 1) & mask_) {
            Slot& s = slots_[i];
            if (s.tag == 0) break;
            if (s.tag == tag && Eq{}(s.key, key)) return {&s.value, false};
        }
        Slot& s = slots_[i];
        s.key = K(key);
        s.value = V();
        s.tag = tag;
        ++size_;
        return {&s.value, true};
    }

    // Removes the entry equal to `probe`; returns whether there was one.
    template <typename P>
    bool erase(const P& probe) {
        if (size_ == 0) return false;
        const std::uint64_t tag = tagOf(probe);
        std::size_t i = tag & mask_;
        for (;; i = (i + 1) & mask_) {
            const Slot& s = slots_[i];
            if (s.tag == 0) return false;
            if (s.tag == tag && Eq{}(s.key, probe)) break;
        }
        // Backward-shift deletion: pull each later entry of the same probe run into the hole
        // when the hole lies on its path from its home slot, so lookups never need tombstones.
        for (std::size_t j = (i + 1) & mask_;; j = (j + 1) & mask_) {
            Slot& next = slots_[j];
            if (next.tag == 0) break;
            const std::size_t home = next.tag & mask_;
            // Moveable into hole i unless its home lies cyclically in (i, j].
            const bool homeInRange = (i <= j) ? (i < home && home <= j) : (i < home || home <= j);
            if (!homeInRange) {
                slots_[i] = std::move(next);
                i = j;
            }
        }
        slots_[i] = Slot{};
        --size_;
        return true;
    }

    // Calls f(key, value) for every entry, in unspecified order.
    template <typename F>
    void forEach(F&& f) {
        for (Slot& s : slots_) {
            if (s.tag != 0) f(static_cast<const K&>(s.key), s.value);
        }
    }

    void clear() noexcept {
        slots_.clear();
        slots_.shrink_to_fit();
        mask_ = 0;
        size_ = 0;
    }

private:
    struct Slot {
        std::uint64_t tag = 0; // the key's hash with the top bit forced on; 0 = empty
        K key{};
        V value{};
    };

    template <typename P>
    static std::uint64_t tagOf(const P& probe) noexcept {
        // The top bit, not the low one: the low bits pick the home slot.
        return static_cast<std::uint64_t>(Hash{}(probe)) | (std::uint64_t{1} << 63);
    }

    void grow() {
        std::vector<Slot> old = std::move(slots_);
        const std::size_t cap = old.empty() ? 8 : old.size() * 2;
        slots_ = std::vector<Slot>(cap);
        mask_ = cap - 1;
        for (Slot& s : old) {
            if (s.tag == 0) continue;
            std::size_t i = s.tag & mask_;
            while (slots_[i].tag != 0) i = (i + 1) & mask_;
            slots_[i] = std::move(s);
        }
    }

    std::vector<Slot> slots_;
    std::size_t mask_ = 0;
    std::size_t size_ = 0;
};

} // namespace pstree
