#pragma once

// Single OS include for the engine. On Windows this is <windows.h> (+ psapi); everywhere else it is a small
// Win32-on-POSIX shim that implements only the subset of the API this code base uses, so the Windows code paths
// stay byte-for-byte the same while Linux (Colab, cloud GPUs) builds from the same sources.
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#include <intrin.h>
#else
#include "platform/posix_win32.hpp"
#endif
