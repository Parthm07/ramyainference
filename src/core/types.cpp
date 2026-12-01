#include "core/types.hpp"

#include <bit>
#include <cmath>

namespace winfer {

TypeTraits ggml_type_traits(GGMLType t) {
    switch (t) {
        case GGMLType::F32:     return {"F32",     1,   4};
        case GGMLType::F16:     return {"F16",     1,   2};
        case GGMLType::Q4_0:    return {"Q4_0",    32,  18};
        case GGMLType::Q4_1:    return {"Q4_1",    32,  20};
        case GGMLType::Q5_0:    return {"Q5_0",    32,  22};
        case GGMLType::Q5_1:    return {"Q5_1",    32,  24};
        case GGMLType::Q8_0:    return {"Q8_0",    32,  34};
        case GGMLType::Q8_1:    return {"Q8_1",    32,  36};
        case GGMLType::Q2_K:    return {"Q2_K",    256, 84};
        case GGMLType::Q3_K:    return {"Q3_K",    256, 110};
        case GGMLType::Q4_K:    return {"Q4_K",    256, 144};
        case GGMLType::Q5_K:    return {"Q5_K",    256, 176};
        case GGMLType::Q6_K:    return {"Q6_K",    256, 210};
        case GGMLType::Q8_K:    return {"Q8_K",    256, 292};
        case GGMLType::IQ2_XXS: return {"IQ2_XXS", 256, 66};
        case GGMLType::IQ2_XS:  return {"IQ2_XS",  256, 74};
        case GGMLType::IQ3_XXS: return {"IQ3_XXS", 256, 98};
        case GGMLType::IQ1_S:   return {"IQ1_S",   256, 50};
        case GGMLType::IQ4_NL:  return {"IQ4_NL",  32,  18};
        case GGMLType::IQ3_S:   return {"IQ3_S",   256, 110};
        case GGMLType::IQ2_S:   return {"IQ2_S",   256, 82};
        case GGMLType::IQ4_XS:  return {"IQ4_XS",  256, 136};
        case GGMLType::I8:      return {"I8",      1,   1};
        case GGMLType::I16:     return {"I16",     1,   2};
        case GGMLType::I32:     return {"I32",     1,   4};
        case GGMLType::I64:     return {"I64",     1,   8};
        case GGMLType::F64:     return {"F64",     1,   8};
        case GGMLType::IQ1_M:   return {"IQ1_M",   256, 56};
        case GGMLType::BF16:    return {"BF16",    1,   2};
        case GGMLType::TQ1_0:   return {"TQ1_0",   256, 54};
        case GGMLType::TQ2_0:   return {"TQ2_0",   256, 66};
        case GGMLType::MXFP4:   return {"MXFP4",   32,  17};
        case GGMLType::NVFP4:   return {"NVFP4",   64,  36};
        case GGMLType::PQ2_0:   return {"PQ2_0",   128, 34};
        case GGMLType::PTQ1_0:  return {"PTQ1_0",  128, 28};
        default:                return {"UNKNOWN", 1,   0};
    }
}

const char* ggml_type_name(GGMLType t) {
    return ggml_type_traits(t).name;
}

size_t ggml_row_bytes(GGMLType t, uint64_t cols) {
    const auto tr = ggml_type_traits(t);
    if (tr.block_bytes == 0 || tr.block_elems == 0) return 0;
    return static_cast<size_t>((cols / tr.block_elems) * tr.block_bytes);
}

size_t ggml_tensor_bytes(GGMLType t, const uint64_t* dims, uint32_t ndims) {
    if (ndims == 0) return 0;
    const auto tr = ggml_type_traits(t);
    if (tr.block_bytes == 0) return 0;
    uint64_t row_bytes = (dims[0] / tr.block_elems) * tr.block_bytes;
    uint64_t rows = 1;
    for (uint32_t i = 1; i < ndims; ++i) {
        rows *= dims[i];
    }
    return static_cast<size_t>(row_bytes * rows);
}

float fp16_to_fp32(uint16_t h) {
    const uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            // Subnormal FP16 -> normalized FP32
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x0400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    return std::bit_cast<float>(bits);
}

uint16_t fp32_to_fp16(float f) {
    const uint32_t x = std::bit_cast<uint32_t>(f);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127;
    const uint32_t mant = x & 0x007FFFFFu;
    if (((x >> 23) & 0xFFu) == 0xFFu) {
        return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    if (exp > 15) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (exp < -24) {
        return static_cast<uint16_t>(sign);
    }
    if (exp < -14) {
        uint32_t m = (0x00800000u | mant) >> static_cast<uint32_t>(-14 - exp + 13);
        return static_cast<uint16_t>(sign | m);
    }
    const uint32_t h_exp = static_cast<uint32_t>(exp + 15) << 10;
    const uint32_t round_bit = (mant & 0x00001000u) ? 1u : 0u;
    const uint32_t h_mant = (mant >> 13) + round_bit;
    return static_cast<uint16_t>(sign | (h_exp + h_mant));
}

float bf16_to_fp32(uint16_t b) {
    uint32_t bits = static_cast<uint32_t>(b) << 16;
    return std::bit_cast<float>(bits);
}

uint16_t fp32_to_bf16(float f) {
    const uint32_t x = std::bit_cast<uint32_t>(f);
    if ((x & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((x >> 16) | 0x0040u);
    }
    const uint32_t lsb = (x >> 16) & 1u;
    const uint32_t rounded = x + 0x7FFFu + lsb;
    return static_cast<uint16_t>(rounded >> 16);
}

float ue4m3_to_fp32_half(uint8_t x) {
    if (x == 0 || x == 0x7F) return 0.0f;
    const int exp = (x >> 3) & 0xF;
    const int man = x & 0x7;
    const float raw = (exp == 0)
        ? std::ldexp(static_cast<float>(man), -9)
        : std::ldexp(1.0f + static_cast<float>(man) / 8.0f, exp - 7);
    return raw * 0.5f;
}

} // namespace winfer
