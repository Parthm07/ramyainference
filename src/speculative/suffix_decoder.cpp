#include "speculative/suffix_decoder.hpp"
#include <algorithm>

namespace winfer {

void SuffixDecoder::reset() {
    history_.clear();
    bigrams_.clear();
}

void SuffixDecoder::append(int32_t token_id) {
    const size_t n = history_.size();
    history_.push_back(token_id);
    if (n >= 1) {
        const uint64_t key = pack_bigram(history_[n - 1], token_id);
        OccList& ol = bigrams_[key];
        ol.pos[ol.next_slot] = static_cast<uint32_t>(n); // index of second token of bigram
        ol.next_slot = static_cast<uint8_t>((ol.next_slot + 1) % kMaxCand);
        if (ol.count < kMaxCand) ++ol.count;
    }
}

void SuffixDecoder::append_batch(const int32_t* ids, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        append(ids[i]);
    }
}

std::vector<int32_t> SuffixDecoder::propose(size_t max_draft, size_t min_match) const {
    const size_t n = history_.size();
    if (max_draft == 0 || n < 3 || min_match < 2) return {};

    const uint64_t key = pack_bigram(history_[n - 2], history_[n - 1]);
    auto it = bigrams_.find(key);
    if (it == bigrams_.end()) return {};

    const OccList& ol = it->second;
    size_t best_len = 0;
    uint32_t best_pos = 0;

    for (uint8_t i = 0; i < ol.count; ++i) {
        const uint32_t p = ol.pos[i];
        // Must leave at least 1 token after p to draft, and cannot match itself at p == n - 1
        if (p + 1 >= n) continue;

        size_t mlen = 2;
        const size_t max_back = (std::min)(size_t(24), (std::min)(static_cast<size_t>(p) + 1, n));
        while (mlen < max_back && history_[p - mlen] == history_[n - 1 - mlen]) {
            ++mlen;
        }
        if (mlen >= min_match && (mlen > best_len || (mlen == best_len && p > best_pos))) {
            best_len = mlen;
            best_pos = p;
        }
    }

    if (best_len < min_match) return {};

    // Draft up to min(max_draft, best_len + 2) continuation tokens starting at best_pos + 1,
    // without crossing into the suffix itself cleanly.
    const size_t avail = (n - 1) - best_pos;
    const size_t take = (std::min)(max_draft, (std::min)(avail, best_len + 2));
    std::vector<int32_t> draft;
    draft.reserve(take);
    for (size_t k = 0; k < take; ++k) {
        draft.push_back(history_[best_pos + 1 + k]);
    }
    return draft;
}

} // namespace winfer
