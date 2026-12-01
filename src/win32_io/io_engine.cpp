#include "win32_io/io_engine.hpp"

#include <windows.h>
#include <ioringapi.h>
#include <algorithm>
#include <cstring>
#include <numeric>

namespace winfer {

namespace {

struct IoRingApi {
    decltype(&::QueryIoRingCapabilities)   QueryIoRingCapabilities = nullptr;
    decltype(&::IsIoRingOpSupported)       IsIoRingOpSupported = nullptr;
    decltype(&::CreateIoRing)              CreateIoRing = nullptr;
    decltype(&::SubmitIoRing)              SubmitIoRing = nullptr;
    decltype(&::CloseIoRing)               CloseIoRing = nullptr;
    decltype(&::PopIoRingCompletion)       PopIoRingCompletion = nullptr;
    decltype(&::BuildIoRingReadFile)       BuildIoRingReadFile = nullptr;
    decltype(&::BuildIoRingWriteFile)      BuildIoRingWriteFile = nullptr;
    decltype(&::BuildIoRingFlushFile)      BuildIoRingFlushFile = nullptr;
    decltype(&::BuildIoRingRegisterBuffers) BuildIoRingRegisterBuffers = nullptr;
    bool loaded = false;

    void load() {
        if (loaded) return;
        loaded = true;
        HMODULE kb = GetModuleHandleW(L"kernelbase.dll");
        if (!kb) kb = LoadLibraryW(L"kernelbase.dll");
        if (!kb) return;
        QueryIoRingCapabilities    = reinterpret_cast<decltype(QueryIoRingCapabilities)>(GetProcAddress(kb, "QueryIoRingCapabilities"));
        IsIoRingOpSupported        = reinterpret_cast<decltype(IsIoRingOpSupported)>(GetProcAddress(kb, "IsIoRingOpSupported"));
        CreateIoRing               = reinterpret_cast<decltype(CreateIoRing)>(GetProcAddress(kb, "CreateIoRing"));
        SubmitIoRing               = reinterpret_cast<decltype(SubmitIoRing)>(GetProcAddress(kb, "SubmitIoRing"));
        CloseIoRing                = reinterpret_cast<decltype(CloseIoRing)>(GetProcAddress(kb, "CloseIoRing"));
        PopIoRingCompletion        = reinterpret_cast<decltype(PopIoRingCompletion)>(GetProcAddress(kb, "PopIoRingCompletion"));
        BuildIoRingReadFile        = reinterpret_cast<decltype(BuildIoRingReadFile)>(GetProcAddress(kb, "BuildIoRingReadFile"));
        BuildIoRingWriteFile       = reinterpret_cast<decltype(BuildIoRingWriteFile)>(GetProcAddress(kb, "BuildIoRingWriteFile"));
        BuildIoRingFlushFile       = reinterpret_cast<decltype(BuildIoRingFlushFile)>(GetProcAddress(kb, "BuildIoRingFlushFile"));
        BuildIoRingRegisterBuffers = reinterpret_cast<decltype(BuildIoRingRegisterBuffers)>(GetProcAddress(kb, "BuildIoRingRegisterBuffers"));
    }

    bool ok() const {
        return QueryIoRingCapabilities && CreateIoRing && SubmitIoRing && CloseIoRing &&
               PopIoRingCompletion && BuildIoRingReadFile;
    }
};

IoRingApi& ioring_api() {
    static IoRingApi api;
    api.load();
    return api;
}

bool is_aligned_ptr(const void* p, size_t a) {
    return (reinterpret_cast<uintptr_t>(p) & (a - 1)) == 0;
}

} // namespace

struct IoEngine::RingImpl {
    HIORING handle = nullptr;
    uint32_t sq_size = 0;
    std::vector<std::pair<void*, uint32_t>> registered_slabs;
};

IoEngine::~IoEngine() {
    shutdown();
}

Result<void> IoEngine::init(uint32_t sq_size, bool prefer_ioring) {
    shutdown();
    caps_ = IoCapabilities{};

    auto& api = ioring_api();
    if (prefer_ioring && api.ok()) {
        IORING_CAPABILITIES raw_caps{};
        if (SUCCEEDED(api.QueryIoRingCapabilities(&raw_caps))) {
            caps_.max_version = static_cast<uint32_t>(raw_caps.MaxVersion);
            caps_.max_sq = raw_caps.MaxSubmissionQueueSize;
            caps_.max_cq = raw_caps.MaxCompletionQueueSize;

            uint32_t sq = (std::min)(sq_size, (std::max)(16u, raw_caps.MaxSubmissionQueueSize));
            uint32_t cq = (std::min)(sq * 2u, raw_caps.MaxCompletionQueueSize);

            IORING_CREATE_FLAGS flags{};
            flags.Required = IORING_CREATE_REQUIRED_FLAGS_NONE;
            flags.Advisory = IORING_CREATE_SKIP_BUILDER_PARAM_CHECKS;

            HIORING h = nullptr;
            HRESULT hr = api.CreateIoRing(raw_caps.MaxVersion, flags, sq, cq, &h);
            if (FAILED(hr) && raw_caps.MaxVersion >= IORING_VERSION_2) {
                hr = api.CreateIoRing(IORING_VERSION_2, flags, sq, cq, &h);
            }
            if (FAILED(hr)) {
                hr = api.CreateIoRing(IORING_VERSION_1, flags, sq, cq, &h);
            }
            if (SUCCEEDED(hr) && h != nullptr) {
                ring_ = new RingImpl();
                ring_->handle = h;
                ring_->sq_size = sq;
                caps_.ioring_available = true;
                if (api.IsIoRingOpSupported) {
                    caps_.ioring_write_supported = api.IsIoRingOpSupported(h, IORING_OP_WRITE) != FALSE;
                    caps_.ioring_flush_supported = api.IsIoRingOpSupported(h, IORING_OP_FLUSH) != FALSE;
                }
            }
        }
    }
    return {};
}

void IoEngine::shutdown() {
    for (auto& f : files_) {
        if (f.h != INVALID_HANDLE_VALUE) {
            CloseHandle(f.h);
            f.h = INVALID_HANDLE_VALUE;
        }
    }
    files_.clear();
    if (ring_) {
        if (ring_->handle && ioring_api().CloseIoRing) {
            ioring_api().CloseIoRing(ring_->handle);
        }
        delete ring_;
        ring_ = nullptr;
    }
}

Result<int> IoEngine::open_file(const std::wstring& path, bool writable, bool buffered) {
    DWORD access = writable ? (GENERIC_READ | GENERIC_WRITE) : GENERIC_READ;
    DWORD share = writable ? FILE_SHARE_READ : (FILE_SHARE_READ | FILE_SHARE_WRITE);
    DWORD flags = buffered ? (FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS) : (FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED);
    HANDLE h = CreateFileW(path.c_str(), access, share, nullptr, OPEN_EXISTING, flags, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        return fail("CreateFileW(NO_BUFFERING|OVERLAPPED) failed with error " + std::to_string(GetLastError()));
    }
    LARGE_INTEGER fsz{};
    if (!GetFileSizeEx(h, &fsz)) {
        CloseHandle(h);
        return fail("GetFileSizeEx failed");
    }
    int fd = static_cast<int>(files_.size());
    files_.push_back(OpenHandle{h, writable, static_cast<uint64_t>(fsz.QuadPart)});
    return fd;
}

void IoEngine::close_file(int fd) {
    if (fd >= 0 && static_cast<size_t>(fd) < files_.size()) {
        if (files_[fd].h != INVALID_HANDLE_VALUE) {
            CloseHandle(files_[fd].h);
            files_[fd].h = INVALID_HANDLE_VALUE;
        }
    }
}

Result<uint64_t> IoEngine::file_size(int fd) const {
    if (fd < 0 || static_cast<size_t>(fd) >= files_.size() || files_[fd].h == INVALID_HANDLE_VALUE) {
        return fail("Invalid IoEngine fd");
    }
    return files_[fd].size;
}

Result<void> IoEngine::register_buffers(const std::vector<std::pair<void*, uint32_t>>& slabs) {
    if (!ring_ || !ring_->handle || !ioring_api().BuildIoRingRegisterBuffers || slabs.empty()) {
        return {};
    }
    std::vector<IORING_BUFFER_INFO> infos;
    infos.reserve(slabs.size());
    for (const auto& [ptr, sz] : slabs) {
        IORING_BUFFER_INFO bi{};
        bi.Address = ptr;
        bi.Length = sz;
        infos.push_back(bi);
    }
    HRESULT hr = ioring_api().BuildIoRingRegisterBuffers(
        ring_->handle, static_cast<UINT32>(infos.size()), infos.data(), 0xBEEF0001u);
    if (FAILED(hr)) return fail("BuildIoRingRegisterBuffers failed");

    UINT32 submitted = 0;
    hr = ioring_api().SubmitIoRing(ring_->handle, 1, INFINITE, &submitted);
    if (FAILED(hr)) return fail("SubmitIoRing(register_buffers) failed");

    IORING_CQE cqe{};
    hr = ioring_api().PopIoRingCompletion(ring_->handle, &cqe);
    if (FAILED(hr) || FAILED(cqe.ResultCode)) {
        return fail("IoRing buffer registration CQE failed");
    }
    ring_->registered_slabs = slabs;
    return {};
}

struct AsyncReadBatch::OvState {
    struct Slot {
        OVERLAPPED ov{};
        HANDLE evt = nullptr;
        bool active = false;
    };
    HANDLE file_h = INVALID_HANDLE_VALUE;
    std::vector<Slot> slots;
    ~OvState() {
        for (auto& s : slots) {
            if (s.active && file_h != INVALID_HANDLE_VALUE) CancelIoEx(file_h, &s.ov);
            if (s.evt) CloseHandle(s.evt);
        }
    }
};

AsyncReadBatch::~AsyncReadBatch() {
    delete ov;
    ov = nullptr;
}

Result<void> IoEngine::begin_read_batch(int fd, const std::vector<IoReadRequest>& requests,
                                        AsyncReadBatch& out, uint32_t max_qd) {
    if (out.active) return fail("AsyncReadBatch is already active");
    if (fd < 0 || static_cast<size_t>(fd) >= files_.size() || files_[fd].h == INVALID_HANDLE_VALUE) {
        return fail("Invalid fd in begin_read_batch");
    }
    if (requests.empty()) return {};
    for (const auto& r : requests) {
        if (!is_aligned_ptr(r.dst, kAlign) || (r.file_offset & (kAlign - 1)) != 0 || (r.bytes & (kAlign - 1)) != 0) {
            return fail("Unaligned read_batch request under FILE_FLAG_NO_BUFFERING");
        }
    }

    out.fd = fd;
    out.max_qd = max_qd;
    out.next_idx = 0;
    out.inflight = 0;
    out.sorted = requests;
    std::stable_sort(out.sorted.begin(), out.sorted.end(), [](const IoReadRequest& a, const IoReadRequest& b) {
        return static_cast<uint8_t>(a.priority) < static_cast<uint8_t>(b.priority);
    });

    HANDLE h = files_[fd].h;
    if (ring_ && ring_->handle && caps_.ioring_available) {
        auto& api = ioring_api();
        const size_t batch_cap = (std::max)(size_t(1), (std::min)(static_cast<size_t>(max_qd), static_cast<size_t>(ring_->sq_size)));
        const size_t n_sub = (std::min)(out.sorted.size(), batch_cap);
        for (size_t k = 0; k < n_sub; ++k) {
            const auto& req = out.sorted[k];
            HRESULT hr = api.BuildIoRingReadFile(
                ring_->handle,
                IoRingHandleRefFromHandle(h),
                IoRingBufferRefFromPointer(req.dst),
                req.bytes,
                req.file_offset,
                static_cast<UINT_PTR>(k),
                IOSQE_FLAGS_NONE);
            if (FAILED(hr)) {
                out.sorted.clear();
                return read_batch(fd, requests, max_qd);
            }
        }
        UINT32 submitted = 0;
        HRESULT hr = api.SubmitIoRing(ring_->handle, 0, 0, &submitted);
        if (FAILED(hr)) {
            out.sorted.clear();
            return fail("SubmitIoRing(begin_read_batch) failed");
        }
        out.using_ioring = true;
        out.next_idx = n_sub;
        out.inflight = n_sub;
        out.active = true;
        return {};
    }

    // Overlapped async fallback when IoRing is absent (Windows 10)
    const size_t qd = (std::max)(size_t(1), (std::min)(static_cast<size_t>(max_qd), size_t(64)));
    if (!out.ov) out.ov = new AsyncReadBatch::OvState();
    out.ov->file_h = h;
    if (out.ov->slots.size() < qd) {
        const size_t prev = out.ov->slots.size();
        out.ov->slots.resize(qd);
        for (size_t i = prev; i < qd; ++i) {
            out.ov->slots[i].evt = CreateEventW(nullptr, TRUE, FALSE, nullptr);
            if (!out.ov->slots[i].evt) {
                delete out.ov;
                out.ov = nullptr;
                return fail("CreateEventW failed");
            }
        }
    }
    out.using_ioring = false;
    out.active = true;
    for (size_t i = 0; i < qd && out.next_idx < out.sorted.size(); ++i) {
        auto& s = out.ov->slots[i];
        const auto& r = out.sorted[out.next_idx++];
        ResetEvent(s.evt);
        s.ov = OVERLAPPED{};
        s.ov.Offset = static_cast<DWORD>(r.file_offset & 0xFFFFFFFFull);
        s.ov.OffsetHigh = static_cast<DWORD>(r.file_offset >> 32);
        s.ov.hEvent = s.evt;
        DWORD got = 0;
        BOOL ok = ReadFile(h, r.dst, r.bytes, &got, &s.ov);
        if (ok) {
            bytes_read_.fetch_add(got, std::memory_order_relaxed);
            s.active = false;
        } else {
            DWORD err = GetLastError();
            if (err != ERROR_IO_PENDING) {
                out.active = false;
                return fail("Overlapped ReadFile failed with error " + std::to_string(err));
            }
            s.active = true;
            ++out.inflight;
        }
    }
    return {};
}

Result<void> IoEngine::finish_read_batch(AsyncReadBatch& batch) {
    if (!batch.active) return {};
    HANDLE h = files_[batch.fd].h;
    if (batch.using_ioring) {
        auto& api = ioring_api();
        const size_t batch_cap = (std::max)(size_t(1), (std::min)(static_cast<size_t>(batch.max_qd), static_cast<size_t>(ring_->sq_size)));
        for (;;) {
            while (batch.inflight > 0) {
                IORING_CQE cqe{};
                HRESULT hr = api.PopIoRingCompletion(ring_->handle, &cqe);
                if (hr == S_OK) {
                    if (FAILED(cqe.ResultCode)) {
                        batch.active = false;
                        return fail("IoRing read failed with HRESULT " + std::to_string(cqe.ResultCode));
                    }
                    bytes_read_.fetch_add(cqe.Information, std::memory_order_relaxed);
                    --batch.inflight;
                } else {
                    HRESULT shr = api.SubmitIoRing(ring_->handle, 1, INFINITE, nullptr);
                    if (FAILED(shr)) {
                        batch.active = false;
                        return fail("SubmitIoRing wait failed in finish_read_batch");
                    }
                }
            }
            if (batch.next_idx >= batch.sorted.size()) break;
            const size_t n_sub = (std::min)(batch.sorted.size() - batch.next_idx, batch_cap);
            for (size_t k = 0; k < n_sub; ++k) {
                const auto& req = batch.sorted[batch.next_idx + k];
                HRESULT hr = api.BuildIoRingReadFile(
                    ring_->handle,
                    IoRingHandleRefFromHandle(h),
                    IoRingBufferRefFromPointer(req.dst),
                    req.bytes,
                    req.file_offset,
                    static_cast<UINT_PTR>(batch.next_idx + k),
                    IOSQE_FLAGS_NONE);
                if (FAILED(hr)) {
                    std::vector<IoReadRequest> rem(batch.sorted.begin() + static_cast<ptrdiff_t>(batch.next_idx), batch.sorted.end());
                    batch.active = false;
                    return read_batch_overlapped(h, rem, batch.max_qd);
                }
            }
            UINT32 submitted = 0;
            HRESULT hr = api.SubmitIoRing(ring_->handle, static_cast<UINT32>(n_sub), INFINITE, &submitted);
            if (FAILED(hr)) {
                batch.active = false;
                return fail("SubmitIoRing(finish_read_batch) failed");
            }
            batch.next_idx += n_sub;
            batch.inflight = n_sub;
        }
        batch.active = false;
        return {};
    }

    auto* st = batch.ov;
    while (batch.next_idx < batch.sorted.size() || batch.inflight > 0) {
        for (auto& s : st->slots) {
            if (!s.active && batch.next_idx < batch.sorted.size()) {
                const auto& r = batch.sorted[batch.next_idx++];
                ResetEvent(s.evt);
                s.ov = OVERLAPPED{};
                s.ov.Offset = static_cast<DWORD>(r.file_offset & 0xFFFFFFFFull);
                s.ov.OffsetHigh = static_cast<DWORD>(r.file_offset >> 32);
                s.ov.hEvent = s.evt;
                DWORD got = 0;
                BOOL ok = ReadFile(h, r.dst, r.bytes, &got, &s.ov);
                if (ok) {
                    bytes_read_.fetch_add(got, std::memory_order_relaxed);
                } else {
                    DWORD err = GetLastError();
                    if (err != ERROR_IO_PENDING) {
                        batch.active = false;
                        return fail("Overlapped ReadFile failed with error " + std::to_string(err));
                    }
                    s.active = true;
                    ++batch.inflight;
                }
            }
        }
        if (batch.inflight == 0) continue;
        std::vector<HANDLE> wh;
        std::vector<size_t> ws;
        for (size_t i = 0; i < st->slots.size(); ++i) {
            if (st->slots[i].active) {
                wh.push_back(st->slots[i].evt);
                ws.push_back(i);
            }
        }
        DWORD w = WaitForMultipleObjects(static_cast<DWORD>(wh.size()), wh.data(), FALSE, INFINITE);
        if (w < WAIT_OBJECT_0 || w >= WAIT_OBJECT_0 + wh.size()) {
            batch.active = false;
            return fail("WaitForMultipleObjects failed");
        }
        size_t si = ws[w - WAIT_OBJECT_0];
        DWORD transferred = 0;
        if (!GetOverlappedResult(h, &st->slots[si].ov, &transferred, TRUE)) {
            DWORD err = GetLastError();
            batch.active = false;
            return fail("GetOverlappedResult failed: " + std::to_string(err));
        }
        bytes_read_.fetch_add(transferred, std::memory_order_relaxed);
        st->slots[si].active = false;
        --batch.inflight;
    }
    batch.active = false;
    return {};
}

Result<void> IoEngine::read_batch(int fd, const std::vector<IoReadRequest>& requests, uint32_t max_qd) {
    AsyncReadBatch b;
    if (auto r = begin_read_batch(fd, requests, b, max_qd); !r) return r;
    return finish_read_batch(b);
}

Result<void> IoEngine::read_batch_overlapped(void* handle, const std::vector<IoReadRequest>& reqs, uint32_t max_qd) {
    HANDLE h = static_cast<HANDLE>(handle);
    const size_t qd = (std::max)(size_t(1), (std::min)(static_cast<size_t>(max_qd), size_t(64)));

    struct Slot {
        OVERLAPPED ov{};
        HANDLE evt = nullptr;
        bool active = false;
        uint32_t expected_bytes = 0;
    };
    std::vector<Slot> slots(qd);
    for (auto& s : slots) {
        s.evt = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        if (!s.evt) {
            for (auto& x : slots) if (x.evt) CloseHandle(x.evt);
            return fail("CreateEventW failed");
        }
    }

    auto cleanup = [&]() {
        for (auto& s : slots) {
            if (s.active) CancelIoEx(h, &s.ov);
            if (s.evt) CloseHandle(s.evt);
        }
    };

    size_t next_req = 0;
    size_t inflight = 0;
    while (next_req < reqs.size() || inflight > 0) {
        for (auto& s : slots) {
            if (!s.active && next_req < reqs.size()) {
                const auto& r = reqs[next_req++];
                ResetEvent(s.evt);
                s.ov = OVERLAPPED{};
                s.ov.Offset = static_cast<DWORD>(r.file_offset & 0xFFFFFFFFull);
                s.ov.OffsetHigh = static_cast<DWORD>(r.file_offset >> 32);
                s.ov.hEvent = s.evt;
                s.expected_bytes = r.bytes;
                DWORD got = 0;
                BOOL ok = ReadFile(h, r.dst, r.bytes, &got, &s.ov);
                if (ok) {
                    bytes_read_.fetch_add(got, std::memory_order_relaxed);
                } else {
                    DWORD err = GetLastError();
                    if (err != ERROR_IO_PENDING) {
                        cleanup();
                        return fail("Overlapped ReadFile failed with error " + std::to_string(err));
                    }
                    s.active = true;
                    ++inflight;
                }
            }
        }
        if (inflight == 0) continue;

        std::vector<HANDLE> wait_handles;
        std::vector<size_t> wait_slots;
        for (size_t i = 0; i < slots.size(); ++i) {
            if (slots[i].active) {
                wait_handles.push_back(slots[i].evt);
                wait_slots.push_back(i);
            }
        }
        DWORD w = WaitForMultipleObjects(static_cast<DWORD>(wait_handles.size()), wait_handles.data(), FALSE, INFINITE);
        if (w < WAIT_OBJECT_0 || w >= WAIT_OBJECT_0 + wait_handles.size()) {
            cleanup();
            return fail("WaitForMultipleObjects failed");
        }
        size_t si = wait_slots[w - WAIT_OBJECT_0];
        DWORD transferred = 0;
        if (!GetOverlappedResult(h, &slots[si].ov, &transferred, TRUE)) {
            DWORD err = GetLastError();
            cleanup();
            return fail("GetOverlappedResult failed: " + std::to_string(err));
        }
        bytes_read_.fetch_add(transferred, std::memory_order_relaxed);
        slots[si].active = false;
        --inflight;
    }
    cleanup();
    return {};
}

Result<void> IoEngine::read_aligned(int fd, uint64_t offset, uint32_t bytes, void* aligned_dst) {
    IoReadRequest req{aligned_dst, offset, bytes, IoPriority::P0_Demand, 0};
    return read_batch(fd, {req}, 1);
}

Result<void> IoEngine::write_aligned(int fd, uint64_t offset, uint32_t bytes, const void* aligned_src, bool flush) {
    if (fd < 0 || static_cast<size_t>(fd) >= files_.size() || files_[fd].h == INVALID_HANDLE_VALUE || !files_[fd].writable) {
        return fail("Invalid writable fd in write_aligned");
    }
    if (!is_aligned_ptr(aligned_src, kAlign) || (offset & (kAlign - 1)) != 0 || (bytes & (kAlign - 1)) != 0) {
        return fail("Unaligned write_aligned request under FILE_FLAG_NO_BUFFERING");
    }
    HANDLE h = files_[fd].h;
    if (ring_ && ring_->handle && caps_.ioring_write_supported && ioring_api().BuildIoRingWriteFile) {
        auto& api = ioring_api();
        HRESULT hr = api.BuildIoRingWriteFile(
            ring_->handle,
            IoRingHandleRefFromHandle(h),
            IoRingBufferRefFromPointer(const_cast<void*>(aligned_src)),
            bytes, offset, FILE_WRITE_FLAGS_NONE, 0xBEEF0002u,
            flush && caps_.ioring_flush_supported ? IOSQE_FLAGS_DRAIN_PRECEDING_OPS : IOSQE_FLAGS_NONE);
        if (SUCCEEDED(hr)) {
            uint32_t expected = 1;
            if (flush && caps_.ioring_flush_supported && api.BuildIoRingFlushFile) {
                if (SUCCEEDED(api.BuildIoRingFlushFile(ring_->handle, IoRingHandleRefFromHandle(h),
                                                       FILE_FLUSH_DEFAULT, 0xBEEF0003u, IOSQE_FLAGS_NONE))) {
                    expected = 2;
                }
            }
            if (SUCCEEDED(api.SubmitIoRing(ring_->handle, expected, INFINITE, nullptr))) {
                for (uint32_t i = 0; i < expected; ++i) {
                    IORING_CQE cqe{};
                    if (FAILED(api.PopIoRingCompletion(ring_->handle, &cqe)) || FAILED(cqe.ResultCode)) {
                        return fail("IoRing write/flush failed");
                    }
                }
                bytes_written_.fetch_add(bytes, std::memory_order_relaxed);
                return {};
            }
        }
    }

    OVERLAPPED ov{};
    ov.Offset = static_cast<DWORD>(offset & 0xFFFFFFFFull);
    ov.OffsetHigh = static_cast<DWORD>(offset >> 32);
    ov.hEvent = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    if (!ov.hEvent) return fail("CreateEventW failed");
    DWORD written = 0;
    BOOL ok = WriteFile(h, aligned_src, bytes, &written, &ov);
    if (!ok) {
        if (GetLastError() != ERROR_IO_PENDING || !GetOverlappedResult(h, &ov, &written, TRUE)) {
            CloseHandle(ov.hEvent);
            return fail("Overlapped WriteFile failed");
        }
    }
    CloseHandle(ov.hEvent);
    if (flush) FlushFileBuffers(h);
    bytes_written_.fetch_add(written, std::memory_order_relaxed);
    return {};
}

Result<IoTuneProfile> IoEngine::tune_queue_depth(const std::wstring& test_file_path) {
    auto fd_r = open_file(test_file_path, false);
    if (!fd_r) return fd_r.error();
    int fd = *fd_r;
    auto sz_r = file_size(fd);
    if (!sz_r) { close_file(fd); return sz_r.error(); }
    const uint64_t fsz = *sz_r;

    const size_t total_buf_bytes = 64 * 1024 * 1024;
    void* slab = VirtualAlloc(nullptr, total_buf_bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    if (!slab) { close_file(fd); return fail("VirtualAlloc failed in tune_queue_depth"); }
    std::memset(slab, 0, total_buf_bytes);

    LARGE_INTEGER fq{};
    QueryPerformanceFrequency(&fq);
    const double inv_freq = 1.0 / static_cast<double>(fq.QuadPart);

    auto measure = [&](uint32_t block_bytes, uint32_t& best_qd, double& best_gbps) {
        const uint32_t total_reads = (std::max)(8u, (std::min)(128u, static_cast<uint32_t>((32ull * 1024 * 1024) / block_bytes)));
        struct Res { uint32_t qd; double gbps; };
        std::vector<Res> results;
        double peak = 0.0;
        for (uint32_t qd : {1u, 2u, 4u, 8u, 16u, 32u}) {
            if (block_bytes * qd > total_buf_bytes) continue;
            std::vector<IoReadRequest> reqs;
            reqs.reserve(total_reads);
            for (uint32_t i = 0; i < total_reads; ++i) {
                uint64_t off = (static_cast<uint64_t>(i) * block_bytes) % (std::max)(static_cast<uint64_t>(block_bytes), fsz - block_bytes);
                off &= ~(kAlign - 1ull);
                void* dst = static_cast<uint8_t*>(slab) + (static_cast<size_t>(i % qd) * block_bytes);
                reqs.push_back(IoReadRequest{dst, off, block_bytes, IoPriority::P0_Demand, i});
            }
            LARGE_INTEGER t0{}, t1{};
            QueryPerformanceCounter(&t0);
            auto r = read_batch(fd, reqs, qd);
            QueryPerformanceCounter(&t1);
            if (!r) continue;
            double sec = static_cast<double>(t1.QuadPart - t0.QuadPart) * inv_freq;
            double gbps = sec > 0.0 ? (static_cast<double>(total_reads) * block_bytes) / (sec * 1e9) : 0.0;
            results.push_back({qd, gbps});
            peak = (std::max)(peak, gbps);
        }
        best_gbps = peak;
        best_qd = 8;
        for (const auto& r : results) {
            if (r.gbps >= 0.95 * peak) {
                best_qd = r.qd;
                break;
            }
        }
    };

    IoTuneProfile prof{};
    if (fsz >= 128 * 1024)       measure(128 * 1024,  prof.qd_128k, prof.gbps_128k);
    if (fsz >= 1024 * 1024)      measure(1024 * 1024, prof.qd_1m,   prof.gbps_1m);
    if (fsz >= 4 * 1024 * 1024)  measure(4 * 1024 * 1024, prof.qd_4m, prof.gbps_4m);

    VirtualFree(slab, 0, MEM_RELEASE);
    close_file(fd);
    return prof;
}

} // namespace winfer
