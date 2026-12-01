#pragma once

// Helpers for the native Linux code paths (not part of the Win32 shim surface).
#ifndef _WIN32
#include <cstddef>
#include <cwchar>
#include <string>

namespace winfer::posix {

std::string wide_to_utf8(const wchar_t* w, size_t n);
std::string wide_to_utf8(const wchar_t* w);
inline std::string wide_to_utf8(const std::wstring& w) { return wide_to_utf8(w.data(), w.size()); }
std::wstring utf8_to_wide(const char* s, size_t n);

// File-system path from a wide Windows-style path: UTF-8, with '\\' separators turned into '/'.
std::string path_utf8(const wchar_t* w);
inline std::string path_utf8(const std::wstring& w) { return path_utf8(w.c_str()); }

// Anonymous RW mapping tracked by the shim's region table (so VirtualFree(MEM_RELEASE) can release it too).
// huge_hint requests transparent huge pages for regions >= 2 MiB.
void* map_anonymous(size_t bytes, bool huge_hint);
bool unmap_anonymous(void* p);

} // namespace winfer::posix
#endif
