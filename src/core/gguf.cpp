#include "core/gguf.hpp"

#include "platform/os.hpp"
#include <algorithm>
#include <cstring>

namespace winfer {

std::optional<uint64_t> GGUFValue::as_u64() const {
    switch (type) {
        case GGUFValType::UINT8:
        case GGUFValType::UINT16:
        case GGUFValType::UINT32:
        case GGUFValType::UINT64: return u64;
        case GGUFValType::INT8:
        case GGUFValType::INT16:
        case GGUFValType::INT32:
        case GGUFValType::INT64:  return i64 >= 0 ? std::optional<uint64_t>(static_cast<uint64_t>(i64)) : std::nullopt;
        default: return std::nullopt;
    }
}

std::optional<int64_t> GGUFValue::as_i64() const {
    switch (type) {
        case GGUFValType::INT8:
        case GGUFValType::INT16:
        case GGUFValType::INT32:
        case GGUFValType::INT64:  return i64;
        case GGUFValType::UINT8:
        case GGUFValType::UINT16:
        case GGUFValType::UINT32:
        case GGUFValType::UINT64: return static_cast<int64_t>(u64);
        default: return std::nullopt;
    }
}

std::optional<double> GGUFValue::as_f64() const {
    if (type == GGUFValType::FLOAT32 || type == GGUFValType::FLOAT64) return f64;
    if (auto v = as_i64()) return static_cast<double>(*v);
    return std::nullopt;
}

std::optional<bool> GGUFValue::as_bool() const {
    if (type == GGUFValType::BOOL) return b;
    return std::nullopt;
}

const std::string* GGUFValue::as_str() const {
    if (type == GGUFValType::STRING) return &str;
    return nullptr;
}

JsonValue GGUFValue::to_json() const {
    switch (type) {
        case GGUFValType::UINT8:
        case GGUFValType::UINT16:
        case GGUFValType::UINT32:
        case GGUFValType::UINT64:  return JsonValue{static_cast<int64_t>(u64)};
        case GGUFValType::INT8:
        case GGUFValType::INT16:
        case GGUFValType::INT32:
        case GGUFValType::INT64:   return JsonValue{i64};
        case GGUFValType::FLOAT32:
        case GGUFValType::FLOAT64: return JsonValue{f64};
        case GGUFValType::BOOL:    return JsonValue{b};
        case GGUFValType::STRING:  return JsonValue{str};
        case GGUFValType::ARRAY: {
            if (arr.size() > 256) {
                JsonObject summary;
                summary["__omitted_large_array"] = JsonValue{static_cast<int64_t>(arr.size())};
                return JsonValue{std::move(summary)};
            }
            JsonArray ja;
            ja.reserve(arr.size());
            for (const auto& el : arr) ja.push_back(el.to_json());
            return JsonValue{std::move(ja)};
        }
        default: return JsonValue{nullptr};
    }
}

namespace {

class BufferedReader {
public:
    explicit BufferedReader(HANDLE h, uint64_t file_size) : h_(h), file_size_(file_size) {
        buf_.resize(1024 * 1024);
    }

    uint64_t tell() const { return pos_; }

    Result<void> read_bytes(void* dst, size_t n) {
        uint8_t* out = static_cast<uint8_t*>(dst);
        while (n > 0) {
            if (buf_pos_ == buf_len_) {
                DWORD got = 0;
                if (!ReadFile(h_, buf_.data(), static_cast<DWORD>(buf_.size()), &got, nullptr)) {
                    return fail("ReadFile failed while parsing GGUF");
                }
                if (got == 0) return fail("Unexpected EOF while parsing GGUF");
                buf_pos_ = 0;
                buf_len_ = got;
            }
            size_t avail = buf_len_ - buf_pos_;
            size_t take = (std::min)(avail, n);
            std::memcpy(out, buf_.data() + buf_pos_, take);
            out += take;
            buf_pos_ += take;
            pos_ += take;
            n -= take;
        }
        return {};
    }

    template <typename T>
    Result<T> read_pod() {
        T val{};
        if (auto r = read_bytes(&val, sizeof(T)); !r) return r.error();
        return val;
    }

    Result<std::string> read_string() {
        auto len = read_pod<uint64_t>();
        if (!len) return len.error();
        if (*len > 64ull * 1024 * 1024 || pos_ + *len > file_size_) {
            return fail("GGUF string length out of bounds");
        }
        std::string s(*len, '\0');
        if (*len > 0) {
            if (auto r = read_bytes(s.data(), *len); !r) return r.error();
        }
        return s;
    }

    Result<GGUFValue> read_value(GGUFValType t) {
        GGUFValue v;
        v.type = t;
        switch (t) {
            case GGUFValType::UINT8: {
                auto x = read_pod<uint8_t>(); if (!x) return x.error();
                v.u64 = *x; return v;
            }
            case GGUFValType::INT8: {
                auto x = read_pod<int8_t>(); if (!x) return x.error();
                v.i64 = *x; return v;
            }
            case GGUFValType::UINT16: {
                auto x = read_pod<uint16_t>(); if (!x) return x.error();
                v.u64 = *x; return v;
            }
            case GGUFValType::INT16: {
                auto x = read_pod<int16_t>(); if (!x) return x.error();
                v.i64 = *x; return v;
            }
            case GGUFValType::UINT32: {
                auto x = read_pod<uint32_t>(); if (!x) return x.error();
                v.u64 = *x; return v;
            }
            case GGUFValType::INT32: {
                auto x = read_pod<int32_t>(); if (!x) return x.error();
                v.i64 = *x; return v;
            }
            case GGUFValType::FLOAT32: {
                auto x = read_pod<float>(); if (!x) return x.error();
                v.f64 = *x; return v;
            }
            case GGUFValType::BOOL: {
                auto x = read_pod<uint8_t>(); if (!x) return x.error();
                v.b = (*x != 0); return v;
            }
            case GGUFValType::STRING: {
                auto s = read_string(); if (!s) return s.error();
                v.str = std::move(*s); return v;
            }
            case GGUFValType::UINT64: {
                auto x = read_pod<uint64_t>(); if (!x) return x.error();
                v.u64 = *x; return v;
            }
            case GGUFValType::INT64: {
                auto x = read_pod<int64_t>(); if (!x) return x.error();
                v.i64 = *x; return v;
            }
            case GGUFValType::FLOAT64: {
                auto x = read_pod<double>(); if (!x) return x.error();
                v.f64 = *x; return v;
            }
            case GGUFValType::ARRAY: {
                auto et_raw = read_pod<uint32_t>(); if (!et_raw) return et_raw.error();
                auto n = read_pod<uint64_t>(); if (!n) return n.error();
                if (*n > 16ull * 1024 * 1024) return fail("GGUF array exceeds sanity limit");
                v.elem_type = static_cast<GGUFValType>(*et_raw);
                v.arr.reserve(static_cast<size_t>(*n));
                for (uint64_t i = 0; i < *n; ++i) {
                    auto el = read_value(v.elem_type);
                    if (!el) return el.error();
                    v.arr.push_back(std::move(*el));
                }
                return v;
            }
            default:
                return fail("Unsupported GGUF value type: " + std::to_string(static_cast<uint32_t>(t)));
        }
    }

private:
    HANDLE h_;
    uint64_t file_size_ = 0;
    uint64_t pos_ = 0;
    std::vector<uint8_t> buf_;
    size_t buf_pos_ = 0;
    size_t buf_len_ = 0;
};

} // namespace

Result<GGUFFile> GGUFFile::open(const std::wstring& path, uint64_t header_offset) {
    HANDLE h = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                           FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        return fail("Failed to open GGUF file");
    }
    LARGE_INTEGER fsz{};
    if (!GetFileSizeEx(h, &fsz) || static_cast<uint64_t>(fsz.QuadPart) < header_offset + 24) {
        CloseHandle(h);
        return fail("Invalid or empty GGUF file");
    }
    if (header_offset > 0) {
        LARGE_INTEGER off{};
        off.QuadPart = static_cast<LONGLONG>(header_offset);
        if (!SetFilePointerEx(h, off, nullptr, FILE_BEGIN)) {
            CloseHandle(h);
            return fail("SetFilePointerEx failed on GGUF header offset");
        }
    }

    GGUFFile gf;
    gf.path = path;
    gf.file_bytes = static_cast<uint64_t>(fsz.QuadPart) - header_offset;

    BufferedReader rd(h, gf.file_bytes);
    char magic[4]{};
    if (auto r = rd.read_bytes(magic, 4); !r) { CloseHandle(h); return r.error(); }
    if (std::memcmp(magic, "GGUF", 4) != 0) {
        CloseHandle(h);
        return fail("Not a GGUF file (bad magic)");
    }

    auto ver = rd.read_pod<uint32_t>();
    if (!ver) { CloseHandle(h); return ver.error(); }
    gf.version = *ver;
    if (gf.version < 2 || gf.version > 3) {
        CloseHandle(h);
        return fail("Unsupported GGUF version: " + std::to_string(gf.version));
    }

    auto nt = rd.read_pod<uint64_t>();
    auto nk = rd.read_pod<uint64_t>();
    if (!nt || !nk) { CloseHandle(h); return fail("Failed reading GGUF header counts"); }
    gf.tensor_count = *nt;
    gf.kv_count = *nk;

    for (uint64_t i = 0; i < gf.kv_count; ++i) {
        auto key = rd.read_string();
        if (!key) { CloseHandle(h); return key.error(); }
        auto vt_raw = rd.read_pod<uint32_t>();
        if (!vt_raw) { CloseHandle(h); return vt_raw.error(); }
        auto val = rd.read_value(static_cast<GGUFValType>(*vt_raw));
        if (!val) { CloseHandle(h); return val.error(); }
        gf.kv.insert_or_assign(std::move(*key), std::move(*val));
    }

    if (auto align_v = gf.get_u64("general.alignment")) {
        if (*align_v > 0 && (*align_v & (*align_v - 1)) == 0) {
            gf.alignment = *align_v;
        }
    }

    gf.tensors.reserve(static_cast<size_t>(gf.tensor_count));
    for (uint64_t i = 0; i < gf.tensor_count; ++i) {
        GGUFTensorInfo ti;
        auto name = rd.read_string();
        if (!name) { CloseHandle(h); return name.error(); }
        ti.name = std::move(*name);
        auto nd = rd.read_pod<uint32_t>();
        if (!nd || *nd == 0 || *nd > 4) {
            CloseHandle(h);
            return fail("Invalid tensor ndims in GGUF");
        }
        ti.ndims = *nd;
        for (uint32_t d = 0; d < ti.ndims; ++d) {
            auto dim = rd.read_pod<uint64_t>();
            if (!dim) { CloseHandle(h); return dim.error(); }
            ti.dims[d] = *dim;
        }
        auto tt = rd.read_pod<uint32_t>();
        auto off = rd.read_pod<uint64_t>();
        if (!tt || !off) { CloseHandle(h); return fail("Failed reading GGUF tensor info"); }
        ti.type = static_cast<GGMLType>(*tt);
        ti.rel_offset = *off;
        ti.byte_size = ggml_tensor_bytes(ti.type, ti.dims.data(), ti.ndims);
        gf.tensors.push_back(std::move(ti));
    }
    CloseHandle(h);

    gf.data_offset = align_up(rd.tell(), gf.alignment);
    for (auto& t : gf.tensors) {
        t.file_offset = gf.data_offset + t.rel_offset;
        if (t.byte_size == 0) {
            return fail("Unknown or zero-byte GGML tensor type for " + t.name +
                        " (type id " + std::to_string(static_cast<uint32_t>(t.type)) + ")");
        }
        if (header_offset == 0 && t.file_offset + t.byte_size > gf.file_bytes) {
            return fail("Tensor payload exceeds GGUF file size: " + t.name);
        }
    }
    return gf;
}

const GGUFValue* GGUFFile::find_kv(std::string_view key) const {
    auto it = kv.find(key);
    return it == kv.end() ? nullptr : &it->second;
}

std::optional<std::string> GGUFFile::get_str(std::string_view key) const {
    auto v = find_kv(key);
    if (!v) return std::nullopt;
    if (auto s = v->as_str()) return *s;
    return std::nullopt;
}

std::optional<uint64_t> GGUFFile::get_u64(std::string_view key) const {
    auto v = find_kv(key);
    return v ? v->as_u64() : std::nullopt;
}

std::optional<double> GGUFFile::get_f64(std::string_view key) const {
    auto v = find_kv(key);
    return v ? v->as_f64() : std::nullopt;
}

const GGUFTensorInfo* GGUFFile::find_tensor(std::string_view name) const {
    for (const auto& t : tensors) {
        if (t.name == name) return &t;
    }
    return nullptr;
}

JsonValue GGUFFile::metadata_as_json() const {
    JsonObject root;
    root["format"] = JsonValue{std::string("gguf")};
    root["version"] = JsonValue{static_cast<int64_t>(version)};
    root["alignment"] = JsonValue{static_cast<int64_t>(alignment)};
    root["data_offset"] = JsonValue{static_cast<int64_t>(data_offset)};
    JsonObject kvo;
    for (const auto& [k, v] : kv) {
        // Skip huge tokenizer vocabulary arrays in compact JSON manifest; keep architecture & hadamard keys.
        if (k.rfind("tokenizer.ggml.tokens", 0) == 0 ||
            k.rfind("tokenizer.ggml.merges", 0) == 0 ||
            k.rfind("tokenizer.ggml.scores", 0) == 0 ||
            k.rfind("tokenizer.ggml.token_type", 0) == 0) {
            continue;
        }
        kvo.insert_or_assign(k, v.to_json());
    }
    root["kv"] = JsonValue{std::move(kvo)};
    return JsonValue{std::move(root)};
}

} // namespace winfer
