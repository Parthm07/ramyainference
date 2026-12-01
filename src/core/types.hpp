#pragma once

#include <cstdint>
#include <cstddef>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>
#include <variant>
#include <optional>
#include <utility>

namespace winfer {

// Keep GGML type IDs aligned with upstream llama.cpp + PrismML PTQ extensions.
enum class GGMLType : uint32_t {
    F32     = 0,
    F16     = 1,
    Q4_0    = 2,
    Q4_1    = 3,
    Q5_0    = 6,
    Q5_1    = 7,
    Q8_0    = 8,
    Q8_1    = 9,
    Q2_K    = 10,
    Q3_K    = 11,
    Q4_K    = 12,
    Q5_K    = 13,
    Q6_K    = 14,
    Q8_K    = 15,
    IQ2_XXS = 16,
    IQ2_XS  = 17,
    IQ3_XXS = 18,
    IQ1_S   = 19,
    IQ4_NL  = 20,
    IQ3_S   = 21,
    IQ2_S   = 22,
    IQ4_XS  = 23,
    I8      = 24,
    I16     = 25,
    I32     = 26,
    I64     = 27,
    F64     = 28,
    IQ1_M   = 29,
    BF16    = 30,
    TQ1_0   = 34,
    TQ2_0   = 35,
    MXFP4   = 39,
    NVFP4   = 40, // check per loader; safetensors also uses F8_E4M3 / U8
    PQ2_0   = 142,
    PTQ1_0  = 143,
};

struct TypeTraits {
    const char* name;
    uint32_t block_elems;
    uint32_t block_bytes;
};

TypeTraits ggml_type_traits(GGMLType t);
const char* ggml_type_name(GGMLType t);
size_t ggml_row_bytes(GGMLType t, uint64_t cols);
size_t ggml_tensor_bytes(GGMLType t, const uint64_t* dims, uint32_t ndims);

// Exact PTQ1_0 block layout (28 bytes per 128 weights, [S67]):
// qs[0..15]: 16 bytes for weights 0..79 (stride 16, 5 base-3 trits/byte)
// qs[16..23]: 8 bytes for weights 80..119 (stride 8, 5 base-3 trits/byte)
// qh[0..1]: 2 bytes for weights 120..127 (stride 2, 4 base-3 trits/byte)
// d: IEEE FP16 scale
#pragma pack(push, 1)
struct BlockPTQ1_0 {
    uint8_t  qs[24];
    uint8_t  qh[2];
    uint16_t d;
};

struct BlockPQ2_0 {
    uint16_t d;      // FP16 group scale for 128 ternary weights (verified on Bonsai GGUF + beellama PR#169)
    uint8_t  qs[32]; // 4 codes/byte: u = (qs[j/4] >> (2*(j%4))) & 3; weight = (u - 1) * d
};

struct BlockQ8_0 {
    uint16_t d;
    int8_t   qs[32];
};

struct BlockQ4_0 {
    uint16_t d;
    uint8_t  qs[16];
};

struct BlockNVFP4 {
    uint8_t d[4];   // UE4M3 scales (1 per 16 elements)
    uint8_t qs[32]; // 64 packed 4-bit E2M1 weights
};
#pragma pack(pop)

static_assert(sizeof(BlockPTQ1_0) == 28, "BlockPTQ1_0 must be 28 bytes");
static_assert(sizeof(BlockPQ2_0)  == 34, "BlockPQ2_0 must be 34 bytes");
static_assert(sizeof(BlockQ8_0)   == 34, "BlockQ8_0 must be 34 bytes");
static_assert(sizeof(BlockQ4_0)   == 18, "BlockQ4_0 must be 18 bytes");
static_assert(sizeof(BlockNVFP4)  == 36, "BlockNVFP4 must be 36 bytes");

float fp16_to_fp32(uint16_t h);
uint16_t fp32_to_fp16(float f);
float bf16_to_fp32(uint16_t b);
uint16_t fp32_to_bf16(float f);
// Converts NVIDIA UE4M3 scale byte to FP32 * 0.5f (matching ggml_ue4m3_to_fp32 / kvalues_mxfp4 convention).
float ue4m3_to_fp32_half(uint8_t x);

enum class NumericsMode {
    FormatReference,
    Exact,
};

enum class PowerProfile {
    Performance,
    Balanced,
    Eco,
};

struct Error {
    std::string message;
};

inline Error fail(std::string msg) {
    return Error{std::move(msg)};
}

template <typename T>
class Result {
public:
    Result(T val) : v_(std::move(val)) {}
    Result(Error err) : v_(std::move(err)) {}

    bool has_value() const { return std::holds_alternative<T>(v_); }
    explicit operator bool() const { return has_value(); }

    T& value() & { return std::get<T>(v_); }
    const T& value() const& { return std::get<T>(v_); }
    T&& value() && { return std::get<T>(std::move(v_)); }

    T& operator*() & { return value(); }
    const T& operator*() const& { return value(); }
    T&& operator*() && { return std::move(*this).value(); }
    T* operator->() { return &value(); }
    const T* operator->() const { return &value(); }

    const Error& error() const { return std::get<Error>(v_); }

private:
    std::variant<T, Error> v_;
};

template <>
class Result<void> {
public:
    Result() = default;
    Result(Error err) : err_(std::move(err)) {}

    bool has_value() const { return !err_.has_value(); }
    explicit operator bool() const { return has_value(); }
    const Error& error() const { return *err_; }

private:
    std::optional<Error> err_;
};

inline uint64_t align_up(uint64_t v, uint64_t align) {
    return (v + align - 1) & ~(align - 1);
}

} // namespace winfer
