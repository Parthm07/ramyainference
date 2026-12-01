#pragma once

// Win32-on-POSIX shim (Linux build only; see platform/os.hpp). Implements only what the engine uses:
// synchronous file I/O, file mappings, VirtualAlloc/Free/Protect/Lock, QPC, Sleep, process memory counters and
// UTF-8 <-> wide conversion. HANDLEs for files are file descriptors; mapping handles are heap objects.
// Async/unbuffered I/O, thread parking, topology, the memory governor and the JIT arena have native Linux code
// paths and do not go through this shim.
#ifdef _WIN32
#error "posix_win32.hpp is for non-Windows builds only"
#endif

#include <cstddef>
#include <cstdint>
#include <x86intrin.h>

using HANDLE = void*;
using HMODULE = void*;
using PVOID = void*;
using LPVOID = void*;
using LPCVOID = const void*;
using BOOL = int;
using BYTE = uint8_t;
using WORD = uint16_t;
using DWORD = uint32_t;
using UINT = uint32_t;
using UINT32 = uint32_t;
using ULONG = uint32_t;
using LONG = int32_t;
using LONGLONG = int64_t;
using ULONGLONG = uint64_t;
using SIZE_T = size_t;
using ULONG_PTR = uintptr_t;
using UINT_PTR = uintptr_t;
using WCHAR = wchar_t;
using LPCWSTR = const wchar_t*;
using LPWSTR = wchar_t*;
using LPCSTR = const char*;
using LPSTR = char*;
using PUCHAR = unsigned char*;
using NTSTATUS = int32_t;
using HRESULT = int32_t;

union LARGE_INTEGER {
    struct { DWORD LowPart; LONG HighPart; } u;
    LONGLONG QuadPart;
};

#ifndef WINAPI
#define WINAPI
#endif
#ifndef TRUE
#define TRUE 1
#endif
#ifndef FALSE
#define FALSE 0
#endif

#define INVALID_HANDLE_VALUE (reinterpret_cast<HANDLE>(static_cast<intptr_t>(-1)))
#define INVALID_FILE_ATTRIBUTES (static_cast<DWORD>(0xFFFFFFFFu))
#define INFINITE 0xFFFFFFFFu

#define GENERIC_READ  0x80000000u
#define GENERIC_WRITE 0x40000000u
#define DELETE        0x00010000u
#define SYNCHRONIZE   0x00100000u
#define FILE_SHARE_READ   0x1u
#define FILE_SHARE_WRITE  0x2u
#define FILE_SHARE_DELETE 0x4u
#define CREATE_NEW        1u
#define CREATE_ALWAYS     2u
#define OPEN_EXISTING     3u
#define OPEN_ALWAYS       4u
#define TRUNCATE_EXISTING 5u
#define FILE_ATTRIBUTE_NORMAL     0x00000080u
#define FILE_ATTRIBUTE_DIRECTORY  0x00000010u
#define FILE_FLAG_WRITE_THROUGH   0x80000000u
#define FILE_FLAG_OVERLAPPED      0x40000000u
#define FILE_FLAG_NO_BUFFERING    0x20000000u
#define FILE_FLAG_RANDOM_ACCESS   0x10000000u
#define FILE_FLAG_SEQUENTIAL_SCAN 0x08000000u
#define FILE_BEGIN   0u
#define FILE_CURRENT 1u
#define FILE_END     2u
#define MOVEFILE_REPLACE_EXISTING 0x1u
#define MOVEFILE_WRITE_THROUGH    0x8u

#define ERROR_SUCCESS        0u
#define ERROR_FILE_NOT_FOUND 2u
#define ERROR_ACCESS_DENIED  5u
#define ERROR_HANDLE_EOF     38u
#define ERROR_IO_PENDING     997u

#define MEM_COMMIT      0x00001000u
#define MEM_RESERVE     0x00002000u
#define MEM_DECOMMIT    0x00004000u
#define MEM_RELEASE     0x00008000u
#define MEM_LARGE_PAGES 0x20000000u
#define PAGE_NOACCESS          0x01u
#define PAGE_READONLY          0x02u
#define PAGE_READWRITE         0x04u
#define PAGE_EXECUTE_READ      0x20u
#define PAGE_EXECUTE_READWRITE 0x40u
#define FILE_MAP_READ  0x0004u
#define FILE_MAP_WRITE 0x0002u

#define CP_UTF8 65001u

struct FILETIME {
    DWORD dwLowDateTime;
    DWORD dwHighDateTime;
};

struct PROCESS_MEMORY_COUNTERS {
    DWORD cb;
    DWORD PageFaultCount;
    SIZE_T PeakWorkingSetSize;
    SIZE_T WorkingSetSize;
    SIZE_T QuotaPeakPagedPoolUsage;
    SIZE_T QuotaPagedPoolUsage;
    SIZE_T QuotaPeakNonPagedPoolUsage;
    SIZE_T QuotaNonPagedPoolUsage;
    SIZE_T PagefileUsage;
    SIZE_T PeakPagefileUsage;
};
struct PROCESS_MEMORY_COUNTERS_EX : PROCESS_MEMORY_COUNTERS {
    SIZE_T PrivateUsage;
};

DWORD GetLastError();
void SetLastError(DWORD e);

HANDLE CreateFileW(LPCWSTR path, DWORD access, DWORD share, void* sa, DWORD disposition, DWORD flags, HANDLE tmpl);
BOOL ReadFile(HANDLE h, void* buf, DWORD n, DWORD* got, void* overlapped);
BOOL WriteFile(HANDLE h, const void* buf, DWORD n, DWORD* written, void* overlapped);
BOOL SetFilePointerEx(HANDLE h, LARGE_INTEGER dist, LARGE_INTEGER* new_pos, DWORD method);
BOOL GetFileSizeEx(HANDLE h, LARGE_INTEGER* size);
BOOL SetEndOfFile(HANDLE h);
BOOL FlushFileBuffers(HANDLE h);
BOOL CloseHandle(HANDLE h);
BOOL DeleteFileW(LPCWSTR path);
BOOL MoveFileExW(LPCWSTR from, LPCWSTR to, DWORD flags);
DWORD GetFileAttributesW(LPCWSTR path);
BOOL CopyFileW(LPCWSTR from, LPCWSTR to, BOOL fail_if_exists);
// Process CPU times in 100 ns units (creation/exit are zero; kernel = system time, user = user time).
BOOL GetProcessTimes(HANDLE process, FILETIME* creation, FILETIME* exit_t, FILETIME* kernel, FILETIME* user);

HANDLE CreateFileMappingW(HANDLE file, void* sa, DWORD protect, DWORD size_hi, DWORD size_lo, LPCWSTR name);
LPVOID MapViewOfFile(HANDLE mapping, DWORD access, DWORD off_hi, DWORD off_lo, SIZE_T bytes);
BOOL UnmapViewOfFile(LPCVOID base);

LPVOID VirtualAlloc(LPVOID addr, SIZE_T size, DWORD type, DWORD protect);
BOOL VirtualFree(LPVOID addr, SIZE_T size, DWORD type);
BOOL VirtualProtect(LPVOID addr, SIZE_T size, DWORD new_protect, DWORD* old_protect);
BOOL VirtualLock(LPVOID addr, SIZE_T size);
BOOL VirtualUnlock(LPVOID addr, SIZE_T size);

BOOL QueryPerformanceCounter(LARGE_INTEGER* c);
BOOL QueryPerformanceFrequency(LARGE_INTEGER* f);
void Sleep(DWORD ms);
ULONGLONG GetTickCount64();

HANDLE GetCurrentProcess();
BOOL K32GetProcessMemoryInfo(HANDLE process, PROCESS_MEMORY_COUNTERS* pmc, DWORD cb);
inline BOOL GetProcessMemoryInfo(HANDLE process, PROCESS_MEMORY_COUNTERS* pmc, DWORD cb) {
    return K32GetProcessMemoryInfo(process, pmc, cb);
}

int MultiByteToWideChar(UINT cp, DWORD flags, const char* src, int src_len, wchar_t* dst, int dst_len);
int WideCharToMultiByte(UINT cp, DWORD flags, const wchar_t* src, int src_len, char* dst, int dst_len,
                        const char* default_char, BOOL* used_default);
