#include "core/sampling.hpp"

#include "kernels/ref_kernels.hpp" // sample_argmax_f32

#include <algorithm>
#include <cmath>

namespace winfer {

namespace {

uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

// Total order: higher logit first, lower token id breaks ties (deterministic across runs/threads).
bool cand_before(const std::pair<float, uint32_t>& a, const std::pair<float, uint32_t>& b) {
    return a.first > b.first || (a.first == b.first && a.second < b.second);
}

} // namespace

double Sampler::uniform(uint64_t seed, uint64_t pos) {
    const uint64_t r = splitmix64(splitmix64(seed) ^ (pos * 0xD1B54A32D192ED03ull));
    return static_cast<double>(r >> 11) * (1.0 / 9007199254740992.0); // 53 bits
}

uint32_t Sampler::sample(const float* logits, size_t n, uint64_t pos) {
    if (n == 0) return 0;
    if (p_.greedy()) return sample_argmax_f32(logits, n);

    // 1. Candidate set: top-k (or all tokens) by logit.
    const size_t k = (p_.top_k == 0 || p_.top_k >= n) ? n : p_.top_k;
    cand_.resize(n);
    for (size_t i = 0; i < n; ++i) cand_[i] = {logits[i], static_cast<uint32_t>(i)};
    if (k < n) {
        std::nth_element(cand_.begin(), cand_.begin() + static_cast<ptrdiff_t>(k), cand_.end(), cand_before);
        cand_.resize(k);
    }
    std::sort(cand_.begin(), cand_.end(), cand_before);

    // 2. Temperature softmax over candidates (double precision; max-subtracted).
    const double inv_t = 1.0 / static_cast<double>(p_.temperature);
    const double mx = static_cast<double>(cand_[0].first);
    prob_.resize(cand_.size());
    double sum = 0.0;
    for (size_t i = 0; i < cand_.size(); ++i) {
        prob_[i] = std::exp((static_cast<double>(cand_[i].first) - mx) * inv_t);
        sum += prob_[i];
    }
    for (double& v : prob_) v /= sum;

    // 3. min-p then top-p truncation (candidates are sorted by descending probability).
    size_t keep = prob_.size();
    if (p_.min_p > 0.0f) {
        const double thr = static_cast<double>(p_.min_p) * prob_[0];
        while (keep > 1 && prob_[keep - 1] < thr) --keep;
    }
    if (p_.top_p < 1.0f) {
        double cum = 0.0;
        for (size_t i = 0; i < keep; ++i) {
            cum += prob_[i];
            if (cum >= static_cast<double>(p_.top_p)) { keep = i + 1; break; }
        }
    }

    // 4. Inverse CDF with the position-keyed uniform.
    double total = 0.0;
    for (size_t i = 0; i < keep; ++i) total += prob_[i];
    const double u = uniform(p_.seed, pos) * total;
    double acc = 0.0;
    for (size_t i = 0; i < keep; ++i) {
        acc += prob_[i];
        if (u < acc) return cand_[i].second;
    }
    return cand_[keep - 1].second;
}

} // namespace winfer
