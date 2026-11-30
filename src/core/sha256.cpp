#include "core/sha256.hpp"

#include <windows.h>
#include <bcrypt.h>
#include <cstdio>

namespace winfer {

Sha256Hasher::Sha256Hasher() = default;

Sha256Hasher::~Sha256Hasher() {
    if (hash_) {
        BCryptDestroyHash(static_cast<BCRYPT_HASH_HANDLE>(hash_));
        hash_ = nullptr;
    }
    if (alg_) {
        BCryptCloseAlgorithmProvider(static_cast<BCRYPT_ALG_HANDLE>(alg_), 0);
        alg_ = nullptr;
    }
}

Result<void> Sha256Hasher::init() {
    BCRYPT_ALG_HANDLE alg = nullptr;
    NTSTATUS st = BCryptOpenAlgorithmProvider(&alg, BCRYPT_SHA256_ALGORITHM, nullptr, 0);
    if (st < 0) {
        return fail("BCryptOpenAlgorithmProvider(SHA256) failed");
    }
    alg_ = alg;

    DWORD obj_len = 0;
    DWORD cb = 0;
    st = BCryptGetProperty(alg, BCRYPT_OBJECT_LENGTH, reinterpret_cast<PUCHAR>(&obj_len), sizeof(obj_len), &cb, 0);
    if (st < 0) {
        return fail("BCryptGetProperty(BCRYPT_OBJECT_LENGTH) failed");
    }
    obj_buf_.resize(obj_len);

    BCRYPT_HASH_HANDLE h = nullptr;
    st = BCryptCreateHash(alg, &h, obj_buf_.data(), obj_len, nullptr, 0, 0);
    if (st < 0) {
        return fail("BCryptCreateHash(SHA256) failed");
    }
    hash_ = h;
    return {};
}

Result<void> Sha256Hasher::update(const void* data, size_t len) {
    if (!hash_) return fail("Sha256Hasher not initialized");
    const uint8_t* p = static_cast<const uint8_t*>(data);
    while (len > 0) {
        ULONG chunk = static_cast<ULONG>(len > 0x40000000ull ? 0x40000000ull : len);
        NTSTATUS st = BCryptHashData(static_cast<BCRYPT_HASH_HANDLE>(hash_), const_cast<PUCHAR>(p), chunk, 0);
        if (st < 0) return fail("BCryptHashData failed");
        p += chunk;
        len -= chunk;
    }
    return {};
}

Result<Sha256Digest> Sha256Hasher::finish() {
    if (!hash_) return fail("Sha256Hasher not initialized");
    Sha256Digest out{};
    NTSTATUS st = BCryptFinishHash(static_cast<BCRYPT_HASH_HANDLE>(hash_), out.data(), static_cast<ULONG>(out.size()), 0);
    if (st < 0) return fail("BCryptFinishHash failed");
    return out;
}

Result<Sha256Digest> sha256_file(const std::wstring& path) {
    HANDLE h = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                           FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        return fail("Failed to open file for SHA-256");
    }
    Sha256Hasher hasher;
    if (auto r = hasher.init(); !r) {
        CloseHandle(h);
        return r.error();
    }
    std::vector<uint8_t> buf(4 * 1024 * 1024);
    DWORD got = 0;
    while (ReadFile(h, buf.data(), static_cast<DWORD>(buf.size()), &got, nullptr) && got > 0) {
        if (auto r = hasher.update(buf.data(), got); !r) {
            CloseHandle(h);
            return r.error();
        }
    }
    DWORD err = GetLastError();
    CloseHandle(h);
    if (err != ERROR_SUCCESS && err != ERROR_HANDLE_EOF) {
        return fail("ReadFile failed during SHA-256");
    }
    return hasher.finish();
}

std::string sha256_hex(const Sha256Digest& d) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string s;
    s.reserve(64);
    for (uint8_t b : d) {
        s.push_back(kHex[b >> 4]);
        s.push_back(kHex[b & 0xFu]);
    }
    return s;
}

} // namespace winfer
