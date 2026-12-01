cmake_minimum_required(VERSION 3.24)
project(ramyainference LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT WIN32)
    message(FATAL_ERROR "ramyainference v1 targets Windows 11 x64 first.")
endif()

add_compile_definitions(
    WIN32_LEAN_AND_MEAN
    NOMINMAX
    _CRT_SECURE_NO_WARNINGS
)

# Base binary stays SSE4.2-compatible; hot paths use CPUID + runtime Xbyak JIT (AVX2/VNNI/AVX-512).
if(MSVC)
    add_compile_options(/W4 /permissive- /EHsc /utf-8 /bigobj)
    add_compile_options($<$<CONFIG:Release>:/Oi> $<$<CONFIG:Release>:/Ot>)
endif()

add_library(xxhash STATIC third_party/xxhash/xxhash.c)
target_include_directories(xxhash PUBLIC third_party/xxhash)

add_library(winfer_core STATIC
    src/core/types.cpp
    src/core/sha256.cpp
    src/core/gguf.cpp
    src/core/json_min.cpp
    src/core/safetensors.cpp
    src/core/thread_pool.cpp
    src/core/sampling.cpp
    src/core/packed_format.cpp
    src/win32_io/io_engine.cpp
    src/memory_gov/memory_gov.cpp
    src/jit_x86/cpu_probe.cpp
    src/jit_x86/jit_arena.cpp
    src/jit_x86/jit_kernels.cpp
    src/kernels/ref_kernels.cpp
    src/kernels/kquant.cpp
    src/core/moe_cache.cpp
    src/kernels/nvfp4.cpp
    src/tokenizer/tokenizer.cpp
    src/models/qwen3.cpp
    src/models/qwen35.cpp
    src/models/inkling2.cpp
    src/speculative/suffix_decoder.cpp
    src/gpu_vk/vk_backend.cpp
)
target_compile_definitions(winfer_core PUBLIC XXH_STATIC_LINKING_ONLY)
target_include_directories(winfer_core PUBLIC src)
target_include_directories(winfer_core SYSTEM PUBLIC
    third_party/xbyak
    third_party/xxhash
)
target_link_libraries(winfer_core PUBLIC
    xxhash
    kernel32
    advapi32
    bcrypt
    dxgi
    synchronization
    psapi
)

add_executable(ramyainfer src/app/main.cpp src/app/server.cpp)
target_link_libraries(ramyainfer PRIVATE winfer_core ws2_32)

add_executable(test_slice1 tests/test_slice1.cpp)
target_link_libraries(test_slice1 PRIVATE winfer_core)

add_executable(test_slice2_kernels tests/test_slice2_kernels.cpp)
target_link_libraries(test_slice2_kernels PRIVATE winfer_core)

add_executable(test_slice2 tests/test_slice2.cpp)
target_link_libraries(test_slice2 PRIVATE winfer_core)

add_executable(test_slice3_kernels tests/test_slice3_kernels.cpp)
target_link_libraries(test_slice3_kernels PRIVATE winfer_core)

add_executable(test_slice3 tests/test_slice3.cpp)
target_link_libraries(test_slice3 PRIVATE winfer_core)

add_executable(test_inkling2 tests/test_inkling2.cpp)
target_link_libraries(test_inkling2 PRIVATE winfer_core)

add_executable(test_slice4 tests/test_slice4.cpp)
target_link_libraries(test_slice4 PRIVATE winfer_core)
