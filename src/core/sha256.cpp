#include "core/sha256.hpp"

#include "platform/os.hpp"
#ifdef _WIN32
#include <bcrypt.h>
#endif
#include <cstdio>
#include <algorithm>
#include <cstring>

namespace winfer {

Sha256Hasher::Sha256Hasher() = default;

#ifndef _WIN32
// Portable SHA-256 (FIPS 180-4) for non-Windows builds; Windows uses BCrypt below.
namespace {
struct Sha256State {
    uint32_t h[8];
    uint64_t total = 0;
    uint8_t buf[64];
    size_t buf_len = 0;
};
constexpr uint32_t kK[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
inline uint32_t rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }
void compress(uint32_t h[8], const uint8_t* p) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = (uint32_t(p[4 * i]) << 24) | (uint32_t(p[4 * i + 1]) << 16) | (uint32_t(p[4 * i + 2]) << 8) | p[4 * i + 3];
    }
    for (int i = 16; i < 64; ++i) {
        const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
        const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
    for (int i = 0; i < 64; ++i) {
        const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
        const uint32_t ch = (e & f) ^ (~e & g);
        const uint32_t t1 = hh + S1 + ch + kK[i] + w[i];
        const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
        const uint32_t mj = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t t2 = S0 + mj;
        hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
}
} // namespace

Sha256Hasher::~Sha256Hasher() {
    delete static_cast<Sha256State*>(hash_);
    hash_ = nullptr;
}

Result<void> Sha256Hasher::init() {
    delete static_cast<Sha256State*>(hash_);
    auto* st = new Sha256State();
    const uint32_t iv[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    std::memcpy(st->h, iv, sizeof(iv));
    hash_ = st;
    return {};
}

Result<void> Sha256Hasher::update(const void* data, size_t len) {
    auto* st = static_cast<Sha256State*>(hash_);
    if (!st) return fail("Sha256Hasher not initialized");
    const uint8_t* p = static_cast<const uint8_t*>(data);
    st->total += len;
    if (st->buf_len > 0) {
        const size_t take = std::min(len, 64 - st->buf_len);
        std::memcpy(st->buf + st->buf_len, p, take);
        st->buf_len += take; p += take; len -= take;
        if (st->buf_len == 64) { compress(st->h, st->buf); st->buf_len = 0; }
    }
    while (len >= 64) { compress(st->h, p); p += 64; len -= 64; }
    if (len > 0) { std::memcpy(st->buf, p, len); st->buf_len = len; }
    return {};
}

Result<Sha256Digest> Sha256Hasher::finish() {
    auto* st = static_cast<Sha256State*>(hash_);
    if (!st) return fail("Sha256Hasher not initialized");
    const uint64_t bits = st->total * 8ull;
    uint8_t pad[72]{};
    pad[0] = 0x80;
    const size_t pad_len = (st->buf_len < 56) ? (56 - st->buf_len) : (120 - st->buf_len);
    uint8_t lenb[8];
    for (int i = 0; i < 8; ++i) lenb[i] = static_cast<uint8_t>(bits >> (56 - 8 * i));
    const uint64_t keep = st->total;
    (void)update(pad, pad_len);
    (void)update(lenb, 8);
    st->total = keep;
    Sha256Digest out{};
    for (int i = 0; i < 8; ++i) {
        out[4 * i] = static_cast<uint8_t>(st->h[i] >> 24);
        out[4 * i + 1] = static_cast<uint8_t>(st->h[i] >> 16);
        out[4 * i + 2] = static_cast<uint8_t>(st->h[i] >> 8);
        out[4 * i + 3] = static_cast<uint8_t>(st->h[i]);
    }
    return out;
}
#else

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
#endif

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
