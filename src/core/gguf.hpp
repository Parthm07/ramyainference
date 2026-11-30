#pragma once

#include "core/types.hpp"
#include "core/json_min.hpp"
#include <array>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace winfer {

enum class GGUFValType : uint32_t {
    UINT8   = 0,
    INT8    = 1,
    UINT16  = 2,
    INT16   = 3,
    UINT32  = 4,
    INT32   = 5,
    FLOAT32 = 6,
    BOOL    = 7,
    STRING  = 8,
    ARRAY   = 9,
    UINT64  = 10,
    INT64   = 11,
    FLOAT64 = 12,
};

struct GGUFValue {
    GGUFValType type = GGUFValType::UINT32;
    uint64_t u64 = 0;
    int64_t  i64 = 0;
    double   f64 = 0.0;
    bool     b = false;
    std::string str;
    GGUFValType elem_type = GGUFValType::UINT8;
    std::vector<GGUFValue> arr;

    std::optional<uint64_t> as_u64() const;
    std::optional<int64_t>  as_i64() const;
    std::optional<double>   as_f64() const;
    std::optional<bool>     as_bool() const;
    const std::string*      as_str() const;
    JsonValue               to_json() const;
};

struct GGUFTensorInfo {
    std::string name;
    uint32_t ndims = 0;
    std::array<uint64_t, 4> dims{1, 1, 1, 1};
    GGMLType type = GGMLType::F32;
    uint64_t rel_offset = 0;  // relative to data_offset
    uint64_t file_offset = 0; // absolute byte offset in GGUF
    uint64_t byte_size = 0;
};

struct GGUFFile {
    std::wstring path;
    uint32_t version = 0;
    uint64_t tensor_count = 0;
    uint64_t kv_count = 0;
    uint64_t alignment = 32;
    uint64_t data_offset = 0;
    uint64_t file_bytes = 0;
    std::map<std::string, GGUFValue, std::less<>> kv;
    std::vector<GGUFTensorInfo> tensors;

    static Result<GGUFFile> open(const std::wstring& path, uint64_t header_offset = 0);

    const GGUFValue* find_kv(std::string_view key) const;
    std::optional<std::string> get_str(std::string_view key) const;
    std::optional<uint64_t> get_u64(std::string_view key) const;
    std::optional<double> get_f64(std::string_view key) const;
    const GGUFTensorInfo* find_tensor(std::string_view name) const;
    JsonValue metadata_as_json() const;
};

} // namespace winfer
