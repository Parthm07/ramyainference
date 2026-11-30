#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace winfer {

// Token sampling (ARCHITECTURE.md K12).
//
// The random draw for the token at sequence position `pos` is a pure function of (seed, pos), so
// the same logits always yield the same token. Speculative decoding stays lossless with sampling:
// the verifier runs this exact function on each verify row and accepts a draft token only if it
// equals what sequential decoding would have sampled at that position.
struct SamplerParams {
    float    temperature = 0.0f; // <= 0: greedy argmax (bit-identical to the greedy path)
    uint32_t top_k = 40;         // 0 = disabled
    float    top_p = 0.95f;      // >= 1 = disabled
    float    min_p = 0.05f;      // <= 0 = disabled; keeps p >= min_p * p_max
    uint64_t seed = 0;

    bool greedy() const { return temperature <= 0.0f; }
};

class Sampler {
public:
    explicit Sampler(const SamplerParams& p = {}) : p_(p) {}
    const SamplerParams& params() const { return p_; }

    // Samples the token for sequence position `pos` from `logits[0..n)`.
    uint32_t sample(const float* logits, size_t n, uint64_t pos);

    // Uniform double in [0, 1) derived only from (seed, pos).
    static double uniform(uint64_t seed, uint64_t pos);

private:
    SamplerParams p_;
    std::vector<std::pair<float, uint32_t>> cand_;
    std::vector<double> prob_;
};

} // namespace winfer
