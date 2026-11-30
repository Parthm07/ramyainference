#pragma once

#include "core/types.hpp"
#include "core/json_min.hpp"
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace winfer {

struct SafetensorInfo {
    std::string name;
    std::string dtype; // BF16, F16, F32, F8_E4M3, U8, I8, ...
    std::vector<uint64_t> shape;
    uint64_t data_offset = 0; // absolute byte offset in shard file
    uint64_t byte_size = 0;
    std::wstring shard_path;
};

struct SafetensorsFile {
    std::wstring path;
    uint64_t header_bytes = 0;
    uint64_t file_bytes = 0;
    std::map<std::string, std::string, std::less<>> metadata;
    std::vector<SafetensorInfo> tensors;

    static Result<SafetensorsFile> open(const std::wstring& path);
    static Result<SafetensorsFile> open_index(const std::wstring& index_json_path);
};

} // namespace winfer
