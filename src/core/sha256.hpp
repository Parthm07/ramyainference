#pragma once

#include "core/types.hpp"
#include <array>
#include <cstdint>
#include <string>

namespace winfer {

using Sha256Digest = std::array<uint8_t, 32>;

class Sha256Hasher {
public:
    Sha256Hasher();
    ~Sha256Hasher();
    Sha256Hasher(const Sha256Hasher&) = delete;
    Sha256Hasher& operator=(const Sha256Hasher&) = delete;

    Result<void> init();
    Result<void> update(const void* data, size_t len);
    Result<Sha256Digest> finish();

private:
    void* alg_ = nullptr;
    void* hash_ = nullptr;
    std::vector<uint8_t> obj_buf_;
};

Result<Sha256Digest> sha256_file(const std::wstring& path);
std::string sha256_hex(const Sha256Digest& d);

} // namespace winfer
