// Correctness tests for flat_hash_map.hpp: FlatHashMap must behave like std::unordered_map
// under any mix of inserts, lookups and erases - in particular backward-shift deletion, which
// moves entries between slots and is only exercised when probe runs are long and wrap past
// the end of the slot array, so one test uses a deliberately weak hash to force exactly that.

#include <cstdint>
#include <iostream>
#include <random>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

#include "pstree/flat_hash_map.hpp"
#include "pstree/ps_tree.hpp"

namespace {

int g_failures = 0;

void require(bool cond, const std::string& message) {
    if (!cond) {
        std::cerr << "FAIL: " << message << "\n";
        g_failures++;
    }
}

struct IdentityHash {
    std::size_t operator()(std::uint64_t v) const noexcept { return static_cast<std::size_t>(v); }
};
// Every key lands in one of 4 home slots: long runs, wrap-around, shifts on every erase.
struct WeakHash {
    std::size_t operator()(std::uint64_t v) const noexcept { return static_cast<std::size_t>(v % 4) + 5; }
};

template <typename Hash>
void randomized_against_unordered_map(const char* name, std::uint64_t keySpace, unsigned seed) {
    pstree::FlatHashMap<std::uint64_t, std::uint64_t, Hash> flat;
    std::unordered_map<std::uint64_t, std::uint64_t> ref;
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<std::uint64_t> key(0, keySpace - 1);
    for (int step = 0; step < 200000; ++step) {
        const std::uint64_t k = key(rng);
        switch (rng() % 3) {
            case 0: {
                auto [v, inserted] = flat.tryEmplace(k);
                require(inserted == (ref.count(k) == 0), std::string(name) + ": tryEmplace inserted flag");
                if (inserted) require(*v == 0, std::string(name) + ": a new value starts default-constructed");
                *v = k * 7 + 1;
                ref[k] = k * 7 + 1;
                break;
            }
            case 1:
                require(flat.erase(k) == (ref.erase(k) == 1), std::string(name) + ": erase result");
                break;
            default: {
                const std::uint64_t* v = flat.find(k);
                auto it = ref.find(k);
                require((v != nullptr) == (it != ref.end()), std::string(name) + ": find presence");
                if (v && it != ref.end()) require(*v == it->second, std::string(name) + ": find value");
            }
        }
        if (step % 997 == 0) {
            require(flat.size() == ref.size(), std::string(name) + ": size");
            std::size_t seen = 0;
            flat.forEach([&](const std::uint64_t& fk, std::uint64_t& fv) {
                ++seen;
                auto it = ref.find(fk);
                require(it != ref.end() && it->second == fv, std::string(name) + ": forEach entry");
            });
            require(seen == ref.size(), std::string(name) + ": forEach count");
        }
    }
    // Drain completely: every remaining key must still be findable right up to its erase.
    std::vector<std::uint64_t> keys;
    for (auto& [k, v] : ref) keys.push_back(k);
    for (std::uint64_t k : keys) {
        require(flat.find(k) != nullptr, std::string(name) + ": key findable before final erase");
        require(flat.erase(k), std::string(name) + ": final erase");
    }
    require(flat.empty(), std::string(name) + ": empty after draining");
    require(flat.find(std::uint64_t{1}) == nullptr, std::string(name) + ": find on emptied map");
}

void test_empty_map() {
    pstree::FlatHashMap<std::uint64_t, int, IdentityHash> m;
    require(m.empty() && m.size() == 0, "a new map is empty");
    require(m.find(std::uint64_t{3}) == nullptr, "find on a never-used map");
    require(!m.erase(std::uint64_t{3}), "erase on a never-used map");
    *m.tryEmplace(std::uint64_t{3}).first = 9;
    m.clear();
    require(m.empty() && m.find(std::uint64_t{3}) == nullptr, "clear() forgets everything");
    *m.tryEmplace(std::uint64_t{4}).first = 1;
    require(m.find(std::uint64_t{4}) && *m.find(std::uint64_t{4}) == 1, "usable again after clear()");
}

void test_string_keys_heterogeneous() {
    pstree::FlatHashMap<std::string, int, pstree::StringBytesHash> m;
    std::vector<std::string> words;
    for (int len = 0; len <= 40; ++len) {
        words.push_back(std::string(static_cast<std::size_t>(len), 'a'));
        if (len > 0) {
            std::string w(static_cast<std::size_t>(len), 'a');
            w.back() = 'b';
            words.push_back(w);
            w.back() = 'a';
            w.front() = 'b';
            words.push_back(w);
        }
    }
    for (std::size_t i = 0; i < words.size(); ++i) {
        auto [v, inserted] = m.tryEmplace(std::string_view(words[i]));
        if (inserted) *v = static_cast<int>(i);
    }
    std::set<std::string> distinct(words.begin(), words.end());
    require(m.size() == distinct.size(), "every distinct string inserted once");
    for (const std::string& w : distinct) {
        const int* v = m.find(std::string_view(w));
        require(v != nullptr && words[static_cast<std::size_t>(*v)] == w, "string_view probe finds '" + w + "'");
    }
    require(m.find(std::string_view("zzz")) == nullptr, "absent string not found");
}

void test_hash_bytes_spreads_every_length() {
    // Each length branch (0, 1-3, 4-7, 8-16, >16) must depend on every byte: flipping any one
    // byte of a string changes its hash.
    for (std::size_t len = 1; len <= 48; ++len) {
        std::string base(len, 'x');
        const std::uint64_t h = pstree::detail::hashBytes(base.data(), base.size());
        for (std::size_t i = 0; i < len; ++i) {
            std::string flipped = base;
            flipped[i] = 'y';
            require(pstree::detail::hashBytes(flipped.data(), flipped.size()) != h,
                    "hashBytes depends on byte " + std::to_string(i) + " of a " + std::to_string(len) + "-byte string");
        }
        std::string longer = base + '\0';
        require(pstree::detail::hashBytes(longer.data(), longer.size()) != h,
                "hashBytes tells a trailing NUL apart (length " + std::to_string(len) + ")");
    }
}

void test_element_key_buckets() {
    // The equality-bucket use: keys of 16 digits through PSTree's own hash.
    pstree::FlatHashMap<pstree::ElementKey, int, pstree::detail::ElementKeyHash> m;
    for (int i = 0; i < 1000; ++i) {
        pstree::ElementKey k(16);
        k[15] = static_cast<std::uint16_t>(i & 0xF);
        k[14] = static_cast<std::uint16_t>(i >> 4);
        *m.tryEmplace(k).first = i;
    }
    require(m.size() == 1000, "1000 distinct keys");
    for (int i = 0; i < 1000; i += 2) {
        pstree::ElementKey k(16);
        k[15] = static_cast<std::uint16_t>(i & 0xF);
        k[14] = static_cast<std::uint16_t>(i >> 4);
        require(m.erase(k), "erase an even key");
    }
    for (int i = 0; i < 1000; ++i) {
        pstree::ElementKey k(16);
        k[15] = static_cast<std::uint16_t>(i & 0xF);
        k[14] = static_cast<std::uint16_t>(i >> 4);
        const int* v = m.find(k);
        require((v != nullptr) == (i % 2 == 1), "only odd keys remain");
        if (v) require(*v == i, "value kept through neighbours' erases");
    }
}

} // namespace

int main() {
    test_empty_map();
    randomized_against_unordered_map<IdentityHash>("identity hash", 64, 1);
    randomized_against_unordered_map<IdentityHash>("identity hash, wide keys", 100000, 2);
    randomized_against_unordered_map<WeakHash>("weak hash", 48, 3);
    test_string_keys_heterogeneous();
    test_hash_bytes_spreads_every_length();
    test_element_key_buckets();
    if (g_failures != 0) {
        std::cerr << g_failures << " failure(s)\n";
        return 1;
    }
    std::cout << "test_flat_hash_map: all tests passed\n";
    return 0;
}
