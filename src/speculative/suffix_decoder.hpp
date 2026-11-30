#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace winfer {

// Lossless draftless Suffix Automaton / N-gram speculative drafter (ARCHITECTURE §9).
// Indexes bigram suffix occurrences in O(1) time and drafts the longest suffix match
// from prior prompt or generated context for exact batch verification (n <= 8).
class SuffixDecoder {
public:
    void reset();
    void append(int32_t token_id);
    void append_batch(const int32_t* ids, size_t n);

    // Proposes up to max_draft tokens following the current context suffix.
    // Returns empty if no suffix match of length >= min_match exists.
    std::vector<int32_t> propose(size_t max_draft = 7, size_t min_match = 2) const;

    size_t history_size() const { return history_.size(); }

private:
    static constexpr size_t kMaxCand = 8;
    struct OccList {
        std::array<uint32_t, kMaxCand> pos{};
        uint8_t count = 0;
        uint8_t next_slot = 0;
    };

    std::vector<int32_t> history_;
    std::unordered_map<uint64_t, OccList> bigrams_;

    static uint64_t pack_bigram(int32_t a, int32_t b) {
        return (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) |
               static_cast<uint64_t>(static_cast<uint32_t>(b));
    }
};

} // namespace winfer
