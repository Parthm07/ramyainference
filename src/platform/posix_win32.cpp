// Win32-on-POSIX shim implementation (Linux build only). See platform/posix_win32.hpp.
#include "platform/posix_win32.hpp"
#include "platform/posix_util.hpp"

#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <mutex>
#include <string>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <thread>
#include <time.h>
#include <unistd.h>
#include <unordered_map>

namespace {

thread_local DWORD g_last_error = 0;

DWORD map_errno(int e) {
    switch (e) {
        case 0:      return ERROR_SUCCESS;
        case ENOENT: return ERROR_FILE_NOT_FOUND;
        case EACCES:
        case EPERM:  return ERROR_ACCESS_DENIED;
        default:     return static_cast<DWORD>(0x20000000u | static_cast<unsigned>(e));
    }
}
void set_err_from_errno() { g_last_error = map_errno(errno); }

// File HANDLEs are small integers (fds); mapping HANDLEs are heap objects tagged with a magic number.
constexpr uint64_t kMapMagic = 0x5249464d41504f42ull; // "RIFMAPOB"
struct MapObj {
    uint64_t magic = kMapMagic;
    int fd = -1;
    uint64_t size = 0;
    bool writable = false;
};

bool is_fd_handle(HANDLE h) {
    const uintptr_t v = reinterpret_cast<uintptr_t>(h);
    return h != INVALID_HANDLE_VALUE && v < (1u << 24);
}
int fd_of(HANDLE h) { return static_cast<int>(reinterpret_cast<intptr_t>(h)); }
HANDLE handle_of(int fd) { return reinterpret_cast<HANDLE>(static_cast<intptr_t>(fd)); }

// Sizes of live mmap regions so VirtualFree(MEM_RELEASE) / UnmapViewOfFile can munmap them.
std::mutex& region_mu() { static std::mutex m; return m; }
std::unordered_map<uintptr_t, size_t>& regions() { static std::unordered_map<uintptr_t, size_t> r; return r; }

void region_add(void* p, size_t n) {
    std::lock_guard<std::mutex> lk(region_mu());
    regions()[reinterpret_cast<uintptr_t>(p)] = n;
}
size_t region_take(const void* p) {
    std::lock_guard<std::mutex> lk(region_mu());
    auto it = regions().find(reinterpret_cast<uintptr_t>(p));
    if (it == regions().end()) return 0;
    const size_t n = it->second;
    regions().erase(it);
    return n;
}

int prot_of(DWORD protect) {
    switch (protect & 0xFFu) {
        case PAGE_NOACCESS:          return PROT_NONE;
        case PAGE_READONLY:          return PROT_READ;
        case PAGE_READWRITE:         return PROT_READ | PROT_WRITE;
        case PAGE_EXECUTE_READ:      return PROT_READ | PROT_EXEC;
        case PAGE_EXECUTE_READWRITE: return PROT_READ | PROT_WRITE | PROT_EXEC;
        default:                     return PROT_READ | PROT_WRITE;
    }
}

} // namespace

namespace winfer::posix {

std::string wide_to_utf8(const wchar_t* w, size_t n) {
    std::string out;
    out.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        uint32_t c = static_cast<uint32_t>(w[i]);
        if (c < 0x80) {
            out.push_back(static_cast<char>(c));
        } else if (c < 0x800) {
            out.push_back(static_cast<char>(0xC0 | (c >> 6)));
            out.push_back(static_cast<char>(0x80 | (c & 0x3F)));
        } else if (c < 0x10000) {
            out.push_back(static_cast<char>(0xE0 | (c >> 12)));
            out.push_back(static_cast<char>(0x80 | ((c >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (c & 0x3F)));
        } else {
            out.push_back(static_cast<char>(0xF0 | (c >> 18)));
            out.push_back(static_cast<char>(0x80 | ((c >> 12) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | ((c >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (c & 0x3F)));
        }
    }
    return out;
}

std::string wide_to_utf8(const wchar_t* w) {
    return w ? wide_to_utf8(w, std::wcslen(w)) : std::string();
}

std::wstring utf8_to_wide(const char* s, size_t n) {
    std::wstring out;
    out.reserve(n);
    size_t i = 0;
    while (i < n) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        uint32_t cp = 0;
        size_t len = 1;
        if (c < 0x80) { cp = c; }
        else if ((c >> 5) == 0x6 && i + 1 < n) { cp = ((c & 0x1Fu) << 6) | (s[i + 1] & 0x3F); len = 2; }
        else if ((c >> 4) == 0xE && i + 2 < n) { cp = ((c & 0x0Fu) << 12) | ((s[i + 1] & 0x3F) << 6) | (s[i + 2] & 0x3F); len = 3; }
        else if ((c >> 3) == 0x1E && i + 3 < n) {
            cp = ((c & 0x07u) << 18) | ((s[i + 1] & 0x3F) << 12) | ((s[i + 2] & 0x3F) << 6) | (s[i + 3] & 0x3F);
            len = 4;
        } else { cp = 0xFFFD; }
        out.push_back(static_cast<wchar_t>(cp));
        i += len;
    }
    return out;
}

std::string path_utf8(const wchar_t* w) {
    std::string p = wide_to_utf8(w);
    for (char& c : p) if (c == '\\') c = '/';
    return p;
}

void* map_anonymous(size_t bytes, bool huge_hint) {
    void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) return nullptr;
#ifdef MADV_HUGEPAGE
    if (huge_hint && bytes >= (2u << 20)) madvise(p, bytes, MADV_HUGEPAGE); // transparent huge pages: fewer TLB misses
#endif
    region_add(p, bytes);
    return p;
}

bool unmap_anonymous(void* p) {
    const size_t n = region_take(p);
    if (n == 0) return false;
    return munmap(p, n) == 0;
}

} // namespace winfer::posix

using winfer::posix::path_utf8;

DWORD GetLastError() { return g_last_error; }
void SetLastError(DWORD e) { g_last_error = e; }

HANDLE CreateFileW(LPCWSTR path, DWORD access, DWORD /*share*/, void* /*sa*/, DWORD disposition, DWORD flags,
                   HANDLE /*tmpl*/) {
    int oflags = O_CLOEXEC;
    const bool rd = (access & GENERIC_READ) != 0;
    const bool wr = (access & GENERIC_WRITE) != 0;
    oflags |= (rd && wr) ? O_RDWR : (wr ? O_WRONLY : O_RDONLY);
    switch (disposition) {
        case CREATE_NEW:        oflags |= O_CREAT | O_EXCL; break;
        case CREATE_ALWAYS:     oflags |= O_CREAT | O_TRUNC; break;
        case OPEN_ALWAYS:       oflags |= O_CREAT; break;
        case TRUNCATE_EXISTING: oflags |= O_TRUNC; break;
        default: break;
    }
    const std::string p = path_utf8(path);
    const int fd = ::open(p.c_str(), oflags, 0644);
    if (fd < 0) { set_err_from_errno(); return INVALID_HANDLE_VALUE; }
    if (flags & FILE_FLAG_SEQUENTIAL_SCAN) posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
    if (flags & FILE_FLAG_RANDOM_ACCESS) posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
    g_last_error = ERROR_SUCCESS;
    return handle_of(fd);
}

BOOL ReadFile(HANDLE h, void* buf, DWORD n, DWORD* got, void* /*overlapped*/) {
    if (!is_fd_handle(h)) { g_last_error = ERROR_ACCESS_DENIED; return FALSE; }
    size_t done = 0;
    auto* p = static_cast<uint8_t*>(buf);
    while (done < n) {
        const ssize_t r = ::read(fd_of(h), p + done, n - done);
        if (r < 0) {
            if (errno == EINTR) continue;
            set_err_from_errno();
            if (got) *got = static_cast<DWORD>(done);
            return FALSE;
        }
        if (r == 0) break;
        done += static_cast<size_t>(r);
    }
    if (got) *got = static_cast<DWORD>(done);
    g_last_error = (done == 0 && n > 0) ? ERROR_HANDLE_EOF : ERROR_SUCCESS;
    return TRUE;
}

BOOL WriteFile(HANDLE h, const void* buf, DWORD n, DWORD* written, void* /*overlapped*/) {
    if (!is_fd_handle(h)) { g_last_error = ERROR_ACCESS_DENIED; return FALSE; }
    size_t done = 0;
    const auto* p = static_cast<const uint8_t*>(buf);
    while (done < n) {
        const ssize_t r = ::write(fd_of(h), p + done, n - done);
        if (r < 0) {
            if (errno == EINTR) continue;
            set_err_from_errno();
            if (written) *written = static_cast<DWORD>(done);
            return FALSE;
        }
        done += static_cast<size_t>(r);
    }
    if (written) *written = static_cast<DWORD>(done);
    g_last_error = ERROR_SUCCESS;
    return TRUE;
}

BOOL SetFilePointerEx(HANDLE h, LARGE_INTEGER dist, LARGE_INTEGER* new_pos, DWORD method) {
    if (!is_fd_handle(h)) { g_last_error = ERROR_ACCESS_DENIED; return FALSE; }
    const int whence = method == FILE_END ? SEEK_END : (method == FILE_CURRENT ? SEEK_CUR : SEEK_SET);
    const off_t r = ::lseek(fd_of(h), static_cast<off_t>(dist.QuadPart), whence);
    if (r < 0) { set_err_from_errno(); return FALSE; }
    if (new_pos) new_pos->QuadPart = static_cast<LONGLONG>(r);
    g_last_error = ERROR_SUCCESS;
    return TRUE;
}

BOOL GetFileSizeEx(HANDLE h, LARGE_INTEGER* size) {
    struct stat st {};
    if (!is_fd_handle(h) || ::fstat(fd_of(h), &st) != 0) { set_err_from_errno(); return FALSE; }
    size->QuadPart = static_cast<LONGLONG>(st.st_size);
    g_last_error = ERROR_SUCCESS;
    return TRUE;
}

BOOL SetEndOfFile(HANDLE h) {
    if (!is_fd_handle(h)) return FALSE;
    const off_t cur = ::lseek(fd_of(h), 0, SEEK_CUR);
    if (cur < 0 || ::ftruncate(fd_of(h), cur) != 0) { set_err_from_errno(); return FALSE; }
    g_last_error = ERROR_SUCCESS;
    return TRUE;
}

BOOL FlushFileBuffers(HANDLE h) {
    if (!is_fd_handle(h)) return FALSE;
    return ::fsync(fd_of(h)) == 0 ? TRUE : FALSE;
}

BOOL CloseHandle(HANDLE h) {
    if (h == nullptr || h == INVALID_HANDLE_VALUE) return FALSE;
    if (is_fd_handle(h)) return ::close(fd_of(h)) == 0 ? TRUE : FALSE;
    auto* m = static_cast<MapObj*>(h);
    if (m->magic != kMapMagic) return FALSE;
    if (m->fd >= 0) ::close(m->fd);
    m->magic = 0;
    delete m;
    return TRUE;
}

BOOL DeleteFileW(LPCWSTR path) {
    if (::unlink(path_utf8(path).c_str()) != 0) { set_err_from_errno(); return FALSE; }
    g_last_error = ERROR_SUCCESS;
    return TRUE;
}

BOOL MoveFileExW(LPCWSTR from, LPCWSTR to, DWORD /*flags*/) {
    // POSIX rename() atomically replaces an existing destination, matching MOVEFILE_REPLACE_EXISTING.
    if (::rename(path_utf8(from).c_str(), path_utf8(to).c_str()) != 0) { set_err_from_errno(); return FALSE; }
    g_last_error = ERROR_SUCCESS;
    return TRUE;
}

DWORD GetFileAttributesW(LPCWSTR path) {
    struct stat st {};
    if (::stat(path_utf8(path).c_str(), &st) != 0) { set_err_from_errno(); return INVALID_FILE_ATTRIBUTES; }
    return S_ISDIR(st.st_mode) ? FILE_ATTRIBUTE_DIRECTORY : FILE_ATTRIBUTE_NORMAL;
}

BOOL CopyFileW(LPCWSTR from, LPCWSTR to, BOOL fail_if_exists) {
    const int in = ::open(path_utf8(from).c_str(), O_RDONLY | O_CLOEXEC);
    if (in < 0) { set_err_from_errno(); return FALSE; }
    const int out = ::open(path_utf8(to).c_str(), O_WRONLY | O_CREAT | O_CLOEXEC | (fail_if_exists ? O_EXCL : O_TRUNC), 0644);
    if (out < 0) { set_err_from_errno(); ::close(in); return FALSE; }
    std::string buf(4u << 20, '\0');
    bool ok = true;
    for (;;) {
        const ssize_t r = ::read(in, buf.data(), buf.size());
        if (r < 0) { if (errno == EINTR) continue; ok = false; break; }
        if (r == 0) break;
        ssize_t off = 0;
        while (off < r) {
            const ssize_t w = ::write(out, buf.data() + off, static_cast<size_t>(r - off));
            if (w < 0) { if (errno == EINTR) continue; ok = false; break; }
            off += w;
        }
        if (!ok) break;
    }
    if (!ok) set_err_from_errno();
    ::close(in);
    ::close(out);
    return ok ? TRUE : FALSE;
}

BOOL GetProcessTimes(HANDLE, FILETIME* creation, FILETIME* exit_t, FILETIME* kernel, FILETIME* user) {
    rusage ru{};
    if (getrusage(RUSAGE_SELF, &ru) != 0) return FALSE;
    auto put = [](FILETIME* ft, uint64_t v) {
        if (!ft) return;
        ft->dwLowDateTime = static_cast<DWORD>(v & 0xFFFFFFFFull);
        ft->dwHighDateTime = static_cast<DWORD>(v >> 32);
    };
    auto hns = [](const timeval& tv) { return static_cast<uint64_t>(tv.tv_sec) * 10000000ull + static_cast<uint64_t>(tv.tv_usec) * 10ull; };
    put(creation, 0);
    put(exit_t, 0);
    put(kernel, hns(ru.ru_stime));
    put(user, hns(ru.ru_utime));
    return TRUE;
}

HANDLE CreateFileMappingW(HANDLE file, void* /*sa*/, DWORD protect, DWORD size_hi, DWORD size_lo, LPCWSTR /*name*/) {
    if (!is_fd_handle(file)) { g_last_error = ERROR_ACCESS_DENIED; return nullptr; }
    uint64_t size = (static_cast<uint64_t>(size_hi) << 32) | size_lo;
    if (size == 0) {
        struct stat st {};
        if (::fstat(fd_of(file), &st) != 0) { set_err_from_errno(); return nullptr; }
        size = static_cast<uint64_t>(st.st_size);
    }
    const int dfd = ::dup(fd_of(file));
    if (dfd < 0) { set_err_from_errno(); return nullptr; }
    auto* m = new MapObj();
    m->fd = dfd;
    m->size = size;
    m->writable = (protect & 0xFFu) == PAGE_READWRITE;
    return m;
}

LPVOID MapViewOfFile(HANDLE mapping, DWORD access, DWORD off_hi, DWORD off_lo, SIZE_T bytes) {
    auto* m = static_cast<MapObj*>(mapping);
    if (!m || m->magic != kMapMagic) { g_last_error = ERROR_ACCESS_DENIED; return nullptr; }
    const uint64_t off = (static_cast<uint64_t>(off_hi) << 32) | off_lo;
    const size_t len = bytes ? bytes : static_cast<size_t>(m->size - off);
    const int prot = (access & FILE_MAP_WRITE) ? (PROT_READ | PROT_WRITE) : PROT_READ;
    void* p = ::mmap(nullptr, len, prot, MAP_SHARED, m->fd, static_cast<off_t>(off));
    if (p == MAP_FAILED) { set_err_from_errno(); return nullptr; }
    region_add(p, len);
    return p;
}

BOOL UnmapViewOfFile(LPCVOID base) {
    const size_t n = region_take(base);
    if (n == 0) return FALSE;
    return ::munmap(const_cast<void*>(base), n) == 0 ? TRUE : FALSE;
}

LPVOID VirtualAlloc(LPVOID addr, SIZE_T size, DWORD type, DWORD protect) {
    if (addr != nullptr) {
        // Commit inside an existing reservation: make it accessible again.
        if (type & MEM_COMMIT) {
            if (::mprotect(addr, size, prot_of(protect)) != 0) { set_err_from_errno(); return nullptr; }
            return addr;
        }
        g_last_error = ERROR_ACCESS_DENIED;
        return nullptr;
    }
    if (type & MEM_LARGE_PAGES) {
        void* p = ::mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB, -1, 0);
        if (p == MAP_FAILED) { set_err_from_errno(); return nullptr; }
        region_add(p, size);
        return p;
    }
    const int prot = (type & MEM_COMMIT) ? prot_of(protect) : PROT_NONE;
    void* p = ::mmap(nullptr, size, prot, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (p == MAP_FAILED) { set_err_from_errno(); return nullptr; }
#ifdef MADV_HUGEPAGE
    if (size >= (2u << 20)) ::madvise(p, size, MADV_HUGEPAGE);
#endif
    region_add(p, size);
    g_last_error = ERROR_SUCCESS;
    return p;
}

BOOL VirtualFree(LPVOID addr, SIZE_T size, DWORD type) {
    if (!addr) return FALSE;
    if (type & MEM_RELEASE) {
        const size_t n = region_take(addr);
        if (n == 0) { g_last_error = ERROR_ACCESS_DENIED; return FALSE; }
        return ::munmap(addr, n) == 0 ? TRUE : FALSE;
    }
    if (type & MEM_DECOMMIT) {
        // Return the physical pages to the OS (the range reads back as zeros if touched again).
        return ::madvise(addr, size, MADV_DONTNEED) == 0 ? TRUE : FALSE;
    }
    return FALSE;
}

BOOL VirtualProtect(LPVOID addr, SIZE_T size, DWORD new_protect, DWORD* old_protect) {
    if (old_protect) *old_protect = PAGE_READWRITE;
    if (::mprotect(addr, size, prot_of(new_protect)) != 0) { set_err_from_errno(); return FALSE; }
    return TRUE;
}

BOOL VirtualLock(LPVOID addr, SIZE_T size) { return ::mlock(addr, size) == 0 ? TRUE : FALSE; }
BOOL VirtualUnlock(LPVOID addr, SIZE_T size) { return ::munlock(addr, size) == 0 ? TRUE : FALSE; }

BOOL QueryPerformanceCounter(LARGE_INTEGER* c) {
    timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    c->QuadPart = static_cast<LONGLONG>(ts.tv_sec) * 1000000000ll + ts.tv_nsec;
    return TRUE;
}

BOOL QueryPerformanceFrequency(LARGE_INTEGER* f) {
    f->QuadPart = 1000000000ll;
    return TRUE;
}

void Sleep(DWORD ms) { std::this_thread::sleep_for(std::chrono::milliseconds(ms)); }

ULONGLONG GetTickCount64() {
    timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<ULONGLONG>(ts.tv_sec) * 1000ull + static_cast<ULONGLONG>(ts.tv_nsec / 1000000);
}

HANDLE GetCurrentProcess() { return reinterpret_cast<HANDLE>(static_cast<intptr_t>(-1)); }

BOOL K32GetProcessMemoryInfo(HANDLE /*process*/, PROCESS_MEMORY_COUNTERS* pmc, DWORD cb) {
    if (!pmc || cb < sizeof(PROCESS_MEMORY_COUNTERS)) return FALSE;
    std::memset(pmc, 0, cb);
    pmc->cb = cb;
    // Faults: minflt (field 10) + majflt (field 12) of /proc/self/stat.
    if (FILE* f = std::fopen("/proc/self/stat", "r")) {
        char buf[1024]{};
        const size_t n = std::fread(buf, 1, sizeof(buf) - 1, f);
        std::fclose(f);
        buf[n] = 0;
        const char* p = std::strrchr(buf, ')');
        if (p) {
            unsigned long long v[16]{};
            char st = 0;
            // after ") ": state ppid pgrp session tty tpgid flags minflt cminflt majflt
            if (std::sscanf(p + 2, "%c %llu %llu %llu %llu %llu %llu %llu %llu %llu", &st, &v[0], &v[1], &v[2], &v[3],
                            &v[4], &v[5], &v[6], &v[7], &v[8]) == 10) {
                pmc->PageFaultCount = static_cast<DWORD>(v[6] + v[8]);
            }
        }
    }
    if (FILE* f = std::fopen("/proc/self/status", "r")) {
        char line[256];
        while (std::fgets(line, sizeof(line), f)) {
            unsigned long long kb = 0;
            if (std::sscanf(line, "VmRSS: %llu kB", &kb) == 1) pmc->WorkingSetSize = kb * 1024ull;
            else if (std::sscanf(line, "VmHWM: %llu kB", &kb) == 1) pmc->PeakWorkingSetSize = kb * 1024ull;
            else if (std::sscanf(line, "RssAnon: %llu kB", &kb) == 1) pmc->PagefileUsage = kb * 1024ull;
        }
        std::fclose(f);
    }
    pmc->PeakPagefileUsage = pmc->PagefileUsage;
    if (cb >= sizeof(PROCESS_MEMORY_COUNTERS_EX)) {
        static_cast<PROCESS_MEMORY_COUNTERS_EX*>(pmc)->PrivateUsage = pmc->PagefileUsage;
    }
    return TRUE;
}

int MultiByteToWideChar(UINT /*cp*/, DWORD /*flags*/, const char* src, int src_len, wchar_t* dst, int dst_len) {
    const size_t n = src_len < 0 ? std::strlen(src) + 1 : static_cast<size_t>(src_len);
    const std::wstring w = winfer::posix::utf8_to_wide(src, n);
    if (!dst || dst_len == 0) return static_cast<int>(w.size());
    const size_t k = std::min(w.size(), static_cast<size_t>(dst_len));
    std::memcpy(dst, w.data(), k * sizeof(wchar_t));
    return static_cast<int>(k);
}

int WideCharToMultiByte(UINT /*cp*/, DWORD /*flags*/, const wchar_t* src, int src_len, char* dst, int dst_len,
                        const char* /*default_char*/, BOOL* used_default) {
    if (used_default) *used_default = FALSE;
    const size_t n = src_len < 0 ? std::wcslen(src) + 1 : static_cast<size_t>(src_len);
    const std::string s = winfer::posix::wide_to_utf8(src, n);
    if (!dst || dst_len == 0) return static_cast<int>(s.size());
    const size_t k = std::min(s.size(), static_cast<size_t>(dst_len));
    std::memcpy(dst, s.data(), k);
    return static_cast<int>(k);
}
