// Linux implementation of IoEngine (the Windows one is io_engine.cpp; same header and semantics).
//
// Unbuffered handles use O_DIRECT (falling back to the page cache when the filesystem refuses it, e.g. 9p/drvfs);
// buffered handles go through the page cache with POSIX_FADV_RANDOM. Async batches run on a persistent pool of
// pread workers: a batch is split into `max_qd` tickets, each ticket claims requests in priority order from a
// shared index, and finish_read_batch lets the calling thread claim the remainder too.
#include "win32_io/io_engine.hpp"
#include "platform/posix_util.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <mutex>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>

namespace winfer {

namespace {

bool is_aligned_ptr(const void* p, size_t a) {
    return (reinterpret_cast<uintptr_t>(p) & (a - 1)) == 0;
}

struct PosixFile {
    int fd = -1;
    bool writable = false;
    uint64_t size = 0;
};

double now_sec() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

} // namespace

struct AsyncReadBatch::OvState {
    int fd = -1;
    const IoReadRequest* reqs = nullptr;
    size_t n = 0;
    std::atomic<size_t> next{0};
    std::atomic<size_t> done{0};
    std::atomic<int> refs{0};      // tickets queued or running; the batch is freed only at 0
    std::atomic<int> err{0};       // first errno seen
    std::atomic<uint64_t> bytes{0};
    std::mutex mu;
    std::condition_variable cv;

    // Claims and executes requests until none are left. Returns when this caller can claim nothing more.
    void drain() {
        for (;;) {
            const size_t i = next.fetch_add(1, std::memory_order_relaxed);
            if (i >= n) return;
            const IoReadRequest& r = reqs[i];
            size_t got = 0;
            while (got < r.bytes) {
                const ssize_t k = ::pread(fd, static_cast<uint8_t*>(r.dst) + got, r.bytes - got,
                                          static_cast<off_t>(r.file_offset + got));
                if (k < 0) {
                    if (errno == EINTR) continue;
                    int expected = 0;
                    err.compare_exchange_strong(expected, errno);
                    break;
                }
                if (k == 0) break; // EOF: the tail of the last 4 KiB block
                got += static_cast<size_t>(k);
            }
            bytes.fetch_add(got, std::memory_order_relaxed);
            if (done.fetch_add(1, std::memory_order_acq_rel) + 1 == n) {
                std::lock_guard<std::mutex> lk(mu);
                cv.notify_all();
            }
        }
    }
};

struct IoEngine::RingImpl {
    std::vector<std::thread> workers;
    std::deque<AsyncReadBatch::OvState*> tickets;
    std::mutex mu;
    std::condition_variable cv;
    bool stop = false;
    std::vector<PosixFile> pfiles;

    void worker() {
        for (;;) {
            AsyncReadBatch::OvState* b = nullptr;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] { return stop || !tickets.empty(); });
                if (stop && tickets.empty()) return;
                b = tickets.front();
                tickets.pop_front();
            }
            b->drain();
            // Decrement under the batch mutex: the owner frees the batch once it sees refs == 0 while holding the
            // same mutex, so this worker never touches it after releasing the lock.
            std::lock_guard<std::mutex> lk(b->mu);
            if (b->refs.fetch_sub(1, std::memory_order_acq_rel) == 1) b->cv.notify_all();
        }
    }
};

IoEngine::~IoEngine() {
    shutdown();
}

Result<void> IoEngine::init(uint32_t sq_size, bool /*prefer_ioring*/) {
    shutdown();
    caps_ = IoCapabilities{};
    caps_.max_sq = sq_size;
    caps_.max_cq = sq_size * 2;
    ring_ = new RingImpl();
    const unsigned hw = std::max(4u, std::thread::hardware_concurrency());
    const unsigned n_workers = std::min(32u, std::max(8u, hw * 2)); // NVMe wants deep queues; workers mostly sleep in pread
    for (unsigned i = 0; i < n_workers; ++i) ring_->workers.emplace_back(&RingImpl::worker, ring_);
    return {};
}

void IoEngine::shutdown() {
    if (ring_) {
        {
            std::lock_guard<std::mutex> lk(ring_->mu);
            ring_->stop = true;
        }
        ring_->cv.notify_all();
        for (auto& t : ring_->workers) if (t.joinable()) t.join();
        for (auto& f : ring_->pfiles) if (f.fd >= 0) ::close(f.fd);
        delete ring_;
        ring_ = nullptr;
    }
    files_.clear();
}

Result<int> IoEngine::open_file(const std::wstring& path, bool writable, bool buffered) {
    if (!ring_) {
        if (auto r = init(); !r) return r.error();
    }
    const std::string p = posix::path_utf8(path);
    const int base = O_CLOEXEC | (writable ? O_RDWR : O_RDONLY);
    int fd = -1;
    if (!buffered) fd = ::open(p.c_str(), base | O_DIRECT);
    if (fd < 0) {
        fd = ::open(p.c_str(), base);
        if (fd < 0) return fail("open(" + p + ") failed: " + std::strerror(errno));
        posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
    }
    struct stat st {};
    if (::fstat(fd, &st) != 0) {
        ::close(fd);
        return fail("fstat failed on " + p);
    }
    const int id = static_cast<int>(ring_->pfiles.size());
    ring_->pfiles.push_back(PosixFile{fd, writable, static_cast<uint64_t>(st.st_size)});
    files_.push_back(OpenHandle{reinterpret_cast<void*>(static_cast<intptr_t>(fd)), writable,
                                static_cast<uint64_t>(st.st_size)});
    return id;
}

void IoEngine::close_file(int fd) {
    if (!ring_ || fd < 0 || static_cast<size_t>(fd) >= ring_->pfiles.size()) return;
    if (ring_->pfiles[fd].fd >= 0) {
        ::close(ring_->pfiles[fd].fd);
        ring_->pfiles[fd].fd = -1;
        files_[fd].h = reinterpret_cast<void*>(static_cast<intptr_t>(-1));
    }
}

Result<uint64_t> IoEngine::file_size(int fd) const {
    if (!ring_ || fd < 0 || static_cast<size_t>(fd) >= ring_->pfiles.size() || ring_->pfiles[fd].fd < 0) {
        return fail("Invalid IoEngine fd");
    }
    return ring_->pfiles[fd].size;
}

Result<void> IoEngine::register_buffers(const std::vector<std::pair<void*, uint32_t>>&) {
    return {}; // no registration needed for pread
}

AsyncReadBatch::~AsyncReadBatch() {
    if (ov) {
        // Never free a batch a worker may still touch.
        std::unique_lock<std::mutex> lk(ov->mu);
        ov->cv.wait(lk, [&] { return ov->refs.load(std::memory_order_acquire) == 0; });
        lk.unlock();
        delete ov;
        ov = nullptr;
    }
}

Result<void> IoEngine::begin_read_batch(int fd, const std::vector<IoReadRequest>& requests,
                                        AsyncReadBatch& out, uint32_t max_qd) {
    if (out.active) return fail("AsyncReadBatch is already active");
    if (!ring_ || fd < 0 || static_cast<size_t>(fd) >= ring_->pfiles.size() || ring_->pfiles[fd].fd < 0) {
        return fail("Invalid fd in begin_read_batch");
    }
    if (requests.empty()) return {};
    for (const auto& r : requests) {
        if (!is_aligned_ptr(r.dst, kAlign) || (r.file_offset & (kAlign - 1)) != 0 || (r.bytes & (kAlign - 1)) != 0) {
            return fail("Unaligned read_batch request (O_DIRECT needs 4 KiB alignment)");
        }
    }
    if (out.ov) {
        // Reuse: wait out any stragglers from the previous batch first.
        std::unique_lock<std::mutex> lk(out.ov->mu);
        out.ov->cv.wait(lk, [&] { return out.ov->refs.load(std::memory_order_acquire) == 0; });
    } else {
        out.ov = new AsyncReadBatch::OvState();
    }
    out.fd = fd;
    out.max_qd = max_qd;
    out.sorted = requests;
    std::stable_sort(out.sorted.begin(), out.sorted.end(), [](const IoReadRequest& a, const IoReadRequest& b) {
        return static_cast<uint8_t>(a.priority) < static_cast<uint8_t>(b.priority);
    });
    auto* st = out.ov;
    st->fd = ring_->pfiles[fd].fd;
    st->reqs = out.sorted.data();
    st->n = out.sorted.size();
    st->next.store(0, std::memory_order_relaxed);
    st->done.store(0, std::memory_order_relaxed);
    st->err.store(0, std::memory_order_relaxed);
    st->bytes.store(0, std::memory_order_relaxed);

    const size_t n_tickets = std::max<size_t>(1, std::min<size_t>({static_cast<size_t>(max_qd), st->n, ring_->workers.size()}));
    st->refs.store(static_cast<int>(n_tickets), std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(ring_->mu);
        for (size_t i = 0; i < n_tickets; ++i) ring_->tickets.push_back(st);
    }
    if (n_tickets == 1) ring_->cv.notify_one(); else ring_->cv.notify_all();
    out.using_ioring = false;
    out.active = true;
    out.next_idx = 0;
    out.inflight = st->n;
    return {};
}

Result<void> IoEngine::finish_read_batch(AsyncReadBatch& batch) {
    if (!batch.active) return {};
    auto* st = batch.ov;
    st->drain(); // the caller helps instead of idling
    {
        std::unique_lock<std::mutex> lk(st->mu);
        st->cv.wait(lk, [&] {
            return st->done.load(std::memory_order_acquire) == st->n && st->refs.load(std::memory_order_acquire) == 0;
        });
    }
    batch.active = false;
    batch.inflight = 0;
    batch.next_idx = st->n;
    bytes_read_.fetch_add(st->bytes.load(std::memory_order_relaxed), std::memory_order_relaxed);
    if (const int e = st->err.load(); e != 0) return fail(std::string("pread failed: ") + std::strerror(e));
    return {};
}

Result<void> IoEngine::read_batch(int fd, const std::vector<IoReadRequest>& requests, uint32_t max_qd) {
    AsyncReadBatch b;
    if (auto r = begin_read_batch(fd, requests, b, max_qd); !r) return r;
    return finish_read_batch(b);
}

Result<void> IoEngine::read_batch_overlapped(void*, const std::vector<IoReadRequest>&, uint32_t) {
    return fail("read_batch_overlapped is Windows-only");
}

Result<void> IoEngine::read_aligned(int fd, uint64_t offset, uint32_t bytes, void* aligned_dst) {
    IoReadRequest req{aligned_dst, offset, bytes, IoPriority::P0_Demand, 0};
    return read_batch(fd, {req}, 1);
}

Result<void> IoEngine::write_aligned(int fd, uint64_t offset, uint32_t bytes, const void* aligned_src, bool flush) {
    if (!ring_ || fd < 0 || static_cast<size_t>(fd) >= ring_->pfiles.size() || ring_->pfiles[fd].fd < 0 ||
        !ring_->pfiles[fd].writable) {
        return fail("Invalid writable fd in write_aligned");
    }
    if (!is_aligned_ptr(aligned_src, kAlign) || (offset & (kAlign - 1)) != 0 || (bytes & (kAlign - 1)) != 0) {
        return fail("Unaligned write_aligned request");
    }
    const int h = ring_->pfiles[fd].fd;
    size_t done = 0;
    while (done < bytes) {
        const ssize_t k = ::pwrite(h, static_cast<const uint8_t*>(aligned_src) + done, bytes - done,
                                   static_cast<off_t>(offset + done));
        if (k < 0) {
            if (errno == EINTR) continue;
            return fail(std::string("pwrite failed: ") + std::strerror(errno));
        }
        done += static_cast<size_t>(k);
    }
    if (flush) ::fdatasync(h);
    bytes_written_.fetch_add(bytes, std::memory_order_relaxed);
    return {};
}

Result<IoTuneProfile> IoEngine::tune_queue_depth(const std::wstring& test_file_path) {
    auto fd_r = open_file(test_file_path, false);
    if (!fd_r) return fd_r.error();
    const int fd = *fd_r;
    auto sz_r = file_size(fd);
    if (!sz_r) { close_file(fd); return sz_r.error(); }
    const uint64_t fsz = *sz_r;

    const size_t total_buf_bytes = 64 * 1024 * 1024;
    void* slab = posix::map_anonymous(total_buf_bytes, false);
    if (!slab) { close_file(fd); return fail("mmap failed in tune_queue_depth"); }
    std::memset(slab, 0, total_buf_bytes);

    auto measure = [&](uint32_t block_bytes, uint32_t& best_qd, double& best_gbps) {
        const uint32_t total_reads = std::max(8u, std::min(128u, static_cast<uint32_t>((32ull * 1024 * 1024) / block_bytes)));
        struct Res { uint32_t qd; double gbps; };
        std::vector<Res> results;
        double peak = 0.0;
        for (uint32_t qd : {1u, 2u, 4u, 8u, 16u, 32u}) {
            if (static_cast<size_t>(block_bytes) * qd > total_buf_bytes) continue;
            std::vector<IoReadRequest> reqs;
            reqs.reserve(total_reads);
            for (uint32_t i = 0; i < total_reads; ++i) {
                uint64_t off = (static_cast<uint64_t>(i) * block_bytes) % std::max<uint64_t>(block_bytes, fsz - block_bytes);
                off &= ~(kAlign - 1ull);
                void* dst = static_cast<uint8_t*>(slab) + (static_cast<size_t>(i % qd) * block_bytes);
                reqs.push_back(IoReadRequest{dst, off, block_bytes, IoPriority::P0_Demand, i});
            }
            const double t0 = now_sec();
            auto r = read_batch(fd, reqs, qd);
            const double sec = now_sec() - t0;
            if (!r) continue;
            const double gbps = sec > 0.0 ? (static_cast<double>(total_reads) * block_bytes) / (sec * 1e9) : 0.0;
            results.push_back({qd, gbps});
            peak = std::max(peak, gbps);
        }
        best_gbps = peak;
        best_qd = 8;
        for (const auto& r : results) {
            if (r.gbps >= 0.95 * peak) { best_qd = r.qd; break; }
        }
    };

    IoTuneProfile prof{};
    if (fsz >= 128 * 1024)       measure(128 * 1024,  prof.qd_128k, prof.gbps_128k);
    if (fsz >= 1024 * 1024)      measure(1024 * 1024, prof.qd_1m,   prof.gbps_1m);
    if (fsz >= 4 * 1024 * 1024)  measure(4 * 1024 * 1024, prof.qd_4m, prof.gbps_4m);

    posix::unmap_anonymous(slab);
    close_file(fd);
    return prof;
}

} // namespace winfer
