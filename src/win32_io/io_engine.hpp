#pragma once

#include "core/types.hpp"
#include <atomic>
#include <cstdint>
#include <string>
#include <vector>

namespace winfer {

enum class IoPriority : uint8_t {
    P0_Demand     = 0,
    P1_Stream     = 1,
    P2_Speculative = 2,
    P3_Background = 3,
};

struct IoCapabilities {
    bool ioring_available = false;
    bool ioring_write_supported = false;
    bool ioring_flush_supported = false;
    uint32_t max_version = 0;
    uint32_t max_sq = 0;
    uint32_t max_cq = 0;
};

struct IoTuneProfile {
    uint32_t qd_128k = 8;
    uint32_t qd_1m   = 8;
    uint32_t qd_4m   = 4;
    double gbps_128k = 0.0;
    double gbps_1m   = 0.0;
    double gbps_4m   = 0.0;
};

struct IoReadRequest {
    void*    dst = nullptr;      // 4 KiB-aligned buffer
    uint64_t file_offset = 0;    // 4 KiB-aligned
    uint32_t bytes = 0;          // multiple of 4 KiB
    IoPriority priority = IoPriority::P0_Demand;
    uint64_t user_tag = 0;
};

struct AsyncReadBatch {
    int fd = -1;
    uint32_t max_qd = 24;
    bool active = false;
    bool using_ioring = false;
    std::vector<IoReadRequest> sorted;
    size_t next_idx = 0;
    size_t inflight = 0;
    struct OvState;
    OvState* ov = nullptr;

    AsyncReadBatch() = default;
    ~AsyncReadBatch();
    AsyncReadBatch(const AsyncReadBatch&) = delete;
    AsyncReadBatch& operator=(const AsyncReadBatch&) = delete;
};

class IoEngine {
public:
    static constexpr size_t kAlign = 4096;

    IoEngine() = default;
    ~IoEngine();
    IoEngine(const IoEngine&) = delete;
    IoEngine& operator=(const IoEngine&) = delete;

    Result<void> init(uint32_t sq_size = 256, bool prefer_ioring = true);
    void shutdown();

    IoCapabilities capabilities() const { return caps_; }

    // Opens a file with FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, or (buffered = true) FILE_FLAG_OVERLAPPED |
    // FILE_FLAG_RANDOM_ACCESS through the OS file cache. Requests stay 4 KiB-aligned either way.
    Result<int> open_file(const std::wstring& path, bool writable = false, bool buffered = false);
    void close_file(int fd);
    Result<uint64_t> file_size(int fd) const;

    // Registers an aligned arena buffer slab for IoRing zero-copy DMA.
    Result<void> register_buffers(const std::vector<std::pair<void*, uint32_t>>& slabs);

    // Executes a batch of aligned reads sorted by priority (P0 -> P3) with QD control.
    // All offsets, sizes, and destinations must be 4 KiB-aligned for unbuffered I/O.
    Result<void> read_batch(int fd, const std::vector<IoReadRequest>& requests, uint32_t max_qd = 16);

    // Non-blocking split async batch: begin_read_batch starts DMA immediately with wait_entries=0
    // (overlapping NVMe I/O with CPU compute); finish_read_batch waits for completion.
    Result<void> begin_read_batch(int fd, const std::vector<IoReadRequest>& requests,
                                  AsyncReadBatch& out, uint32_t max_qd = 24);
    Result<void> finish_read_batch(AsyncReadBatch& batch);

    // Convenience aligned single read (can handle unaligned tail via scratch aligned slab).
    Result<void> read_aligned(int fd, uint64_t offset, uint32_t bytes, void* aligned_dst);
    Result<void> write_aligned(int fd, uint64_t offset, uint32_t bytes, const void* aligned_src, bool flush = false);

    // Startup QD micro-tuner over an existing file (>= 16 MiB recommended, or any >= 4 MiB file).
    Result<IoTuneProfile> tune_queue_depth(const std::wstring& test_file_path);

    // TBW write ledger tracking
    uint64_t total_bytes_read() const { return bytes_read_.load(std::memory_order_relaxed); }
    uint64_t total_bytes_written() const { return bytes_written_.load(std::memory_order_relaxed); }
    void record_write_bytes(uint64_t n) { bytes_written_.fetch_add(n, std::memory_order_relaxed); }

private:
    struct OpenHandle {
        void* h = reinterpret_cast<void*>(static_cast<intptr_t>(-1));
        bool writable = false;
        uint64_t size = 0;
    };
    struct RingImpl;

    IoCapabilities caps_{};
    RingImpl* ring_ = nullptr;
    std::vector<OpenHandle> files_;
    std::atomic<uint64_t> bytes_read_{0};
    std::atomic<uint64_t> bytes_written_{0};

    Result<void> read_batch_overlapped(void* handle, const std::vector<IoReadRequest>& reqs, uint32_t max_qd);
};

} // namespace winfer
