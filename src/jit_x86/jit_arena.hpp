#pragma once

#include "core/types.hpp"
#include <cstdint>
#include <cstddef>

namespace winfer {

// W^X JIT code arena: VirtualAlloc RW -> emit -> VirtualProtect RX -> FlushInstructionCache
// Optionally registers entry points with Control Flow Guard if active.
class JitCodeArena {
public:
    JitCodeArena() = default;
    ~JitCodeArena();
    JitCodeArena(const JitCodeArena&) = delete;
    JitCodeArena& operator=(const JitCodeArena&) = delete;

    Result<void> init(size_t capacity_bytes = 4 * 1024 * 1024);
    void shutdown();

    // Copies emitted machine code into an executable RX slot, flushes I-cache, returns fn pointer.
    Result<const void*> finalize_code(const uint8_t* code, size_t bytes, size_t align = 64);

    size_t used_bytes() const { return offset_; }
    size_t capacity_bytes() const { return capacity_; }

private:
    uint8_t* base_ = nullptr;
    size_t capacity_ = 0;
    size_t offset_ = 0;
};

// Smoke-test emitter: generates an AVX2+FMA dot product `float fn(const float* a, const float* b, size_t n)`
// or scalar fallback if AVX2 is absent, proving end-to-end Xbyak W^X codegen works on this host.
Result<const void*> emit_dot_f32_smoke_kernel(JitCodeArena& arena, bool use_avx2);

} // namespace winfer
