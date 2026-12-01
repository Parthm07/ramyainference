#include "core/safetensors.hpp"

#include "platform/os.hpp"
#include <filesystem>
#include <set>

namespace winfer {

Result<SafetensorsFile> SafetensorsFile::open(const std::wstring& path) {
    HANDLE h = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                           FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        return fail("Failed to open safetensors file");
    }
    LARGE_INTEGER fsz{};
    if (!GetFileSizeEx(h, &fsz) || fsz.QuadPart < 8) {
        CloseHandle(h);
        return fail("Invalid safetensors file");
    }
    uint64_t hdr_len = 0;
    DWORD got = 0;
    if (!ReadFile(h, &hdr_len, sizeof(hdr_len), &got, nullptr) || got != 8) {
        CloseHandle(h);
        return fail("Failed reading safetensors header size");
    }
    if (hdr_len == 0 || hdr_len > 256ull * 1024 * 1024 || 8 + hdr_len > static_cast<uint64_t>(fsz.QuadPart)) {
        CloseHandle(h);
        return fail("Safetensors header size out of bounds");
    }
    std::string hdr_str(hdr_len, '\0');
    size_t off = 0;
    while (off < hdr_len) {
        DWORD chunk = static_cast<DWORD>((std::min)(hdr_len - off, size_t(64 * 1024 * 1024)));
        if (!ReadFile(h, hdr_str.data() + off, chunk, &got, nullptr) || got == 0) {
            CloseHandle(h);
            return fail("Failed reading safetensors header JSON");
        }
        off += got;
    }
    CloseHandle(h);

    auto jv = parse_json(hdr_str);
    if (!jv) return jv.error();
    auto obj = jv->as_object();
    if (!obj) return fail("Safetensors header is not a JSON object");

    SafetensorsFile sf;
    sf.path = path;
    sf.header_bytes = hdr_len;
    sf.file_bytes = static_cast<uint64_t>(fsz.QuadPart);
    const uint64_t data_base = 8 + hdr_len;

    for (const auto& [k, val] : *obj) {
        if (k == "__metadata__") {
            if (auto mo = val.as_object()) {
                for (const auto& [mk, mv] : *mo) {
                    if (auto ms = mv.as_string()) sf.metadata.insert_or_assign(mk, *ms);
                }
            }
            continue;
        }
        auto to = val.as_object();
        if (!to) return fail("Safetensor entry is not an object: " + k);
        auto dt = val.get("dtype");
        auto sh = val.get("shape");
        auto dof = val.get("data_offsets");
        if (!dt || !dt->as_string() || !sh || !sh->as_array() || !dof || !dof->as_array() || dof->as_array()->size() != 2) {
            return fail("Malformed safetensors tensor metadata: " + k);
        }
        SafetensorInfo info;
        info.name = k;
        info.dtype = *dt->as_string();
        info.shard_path = path;
        for (const auto& dim_v : *sh->as_array()) {
            auto dv = dim_v.as_int();
            if (!dv || *dv < 0) return fail("Negative shape dim in safetensors: " + k);
            info.shape.push_back(static_cast<uint64_t>(*dv));
        }
        auto b0 = (*dof->as_array())[0].as_int();
        auto b1 = (*dof->as_array())[1].as_int();
        if (!b0 || !b1 || *b0 < 0 || *b1 < *b0 || data_base + static_cast<uint64_t>(*b1) > sf.file_bytes) {
            return fail("Invalid data_offsets in safetensors: " + k);
        }
        info.data_offset = data_base + static_cast<uint64_t>(*b0);
        info.byte_size = static_cast<uint64_t>(*b1 - *b0);
        sf.tensors.push_back(std::move(info));
    }
    return sf;
}

Result<SafetensorsFile> SafetensorsFile::open_index(const std::wstring& index_json_path) {
    HANDLE h = CreateFileW(index_json_path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                           FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        return fail("Failed to open safetensors index JSON");
    }
    LARGE_INTEGER fsz{};
    if (!GetFileSizeEx(h, &fsz) || fsz.QuadPart <= 0 || fsz.QuadPart > 64 * 1024 * 1024) {
        CloseHandle(h);
        return fail("Invalid safetensors index JSON size");
    }
    std::string txt(static_cast<size_t>(fsz.QuadPart), '\0');
    DWORD got = 0;
    if (!ReadFile(h, txt.data(), static_cast<DWORD>(txt.size()), &got, nullptr) || got != txt.size()) {
        CloseHandle(h);
        return fail("Failed reading safetensors index JSON");
    }
    CloseHandle(h);

    auto jv = parse_json(txt);
    if (!jv) return jv.error();
    auto wm = jv->get("weight_map");
    if (!wm || !wm->as_object()) return fail("Missing weight_map in safetensors index");

    std::set<std::string> shards;
    for (const auto& [k, v] : *wm->as_object()) {
        if (auto s = v.as_string()) shards.insert(*s);
    }
    SafetensorsFile combined;
    combined.path = index_json_path;
    const auto parent = std::filesystem::path(index_json_path).parent_path();
    for (const auto& shard : shards) {
        auto shard_path = (parent / std::filesystem::path(shard)).wstring();
        auto sf = open(shard_path);
        if (!sf) return sf.error();
        combined.file_bytes += sf->file_bytes;
        for (auto& t : sf->tensors) combined.tensors.push_back(std::move(t));
    }
    return combined;
}

} // namespace winfer
