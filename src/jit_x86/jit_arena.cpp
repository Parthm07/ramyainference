#include "jit_x86/jit_arena.hpp"

#include "platform/os.hpp"
#include <xbyak.h>
#include <cstring>

namespace winfer {

#ifdef _WIN32
namespace {
using SetProcessValidCallTargetsFn = BOOL(WINAPI*)(HANDLE, PVOID, SIZE_T, ULONG, PCFG_CALL_TARGET_INFO);

void register_cfg_target(void* arena_base, size_t arena_size, size_t entry_offset) {
    static auto fn = reinterpret_cast<SetProcessValidCallTargetsFn>(
        GetProcAddress(GetModuleHandleW(L"kernelbase.dll"), "SetProcessValidCallTargets"));
    if (!fn) return;
    CFG_CALL_TARGET_INFO info{};
    info.Offset = entry_offset;
    info.Flags = CFG_CALL_TARGET_VALID;
    fn(GetCurrentProcess(), arena_base, arena_size, 1, &info);
}
} // namespace
#else
namespace {
void register_cfg_target(void*, size_t, size_t) {}

// Every JIT kernel is emitted for the Windows x64 calling convention (args in rcx/rdx/r8/r9, args 5+ on the
// stack above 32 bytes of shadow space, rsi/rdi/xmm6-15 callee-saved). On System V hosts (Linux) each finalized
// kernel is entered through this adapter instead of being rewritten. All kernel signatures take <= 7
// integer/pointer arguments and no floating-point arguments, so a fixed 7-argument shuffle is exact. The
// Win64 callee-saved set is a superset of System V's, so register preservation needs nothing more.
struct SysVToWin64Thunk : Xbyak::CodeGenerator {
    explicit SysVToWin64Thunk(const void* target) : Xbyak::CodeGenerator(256) {
        using namespace Xbyak;
        // Entry: rsp % 16 == 8. 72 bytes keeps the call site 16-byte aligned:
        // [rsp+0..31] shadow space, [rsp+32] arg5, [rsp+40] arg6, [rsp+48] arg7.
        sub(rsp, 72);
        mov(ptr[rsp + 32], r8);
        mov(ptr[rsp + 40], r9);
        mov(rax, ptr[rsp + 72 + 8]); // SysV arg7 (first stack argument)
        mov(ptr[rsp + 48], rax);
        mov(r9, rcx);
        mov(r8, rdx);
        mov(rdx, rsi);
        mov(rcx, rdi);
        mov(rax, reinterpret_cast<uint64_t>(target));
        call(rax);
        add(rsp, 72);
        ret();
    }
};
} // namespace
#endif

JitCodeArena::~JitCodeArena() {
    shutdown();
}

Result<void> JitCodeArena::init(size_t capacity_bytes) {
    shutdown();
    capacity_ = align_up(capacity_bytes, 4096);
    void* p = VirtualAlloc(nullptr, capacity_, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    if (!p) {
        return fail("VirtualAlloc RW failed for JitCodeArena");
    }
    base_ = static_cast<uint8_t*>(p);
    offset_ = 0;
    return {};
}

void JitCodeArena::shutdown() {
    if (base_) {
        VirtualFree(base_, 0, MEM_RELEASE);
        base_ = nullptr;
    }
    capacity_ = 0;
    offset_ = 0;
}

Result<const void*> JitCodeArena::finalize_code(const uint8_t* code, size_t bytes, size_t align) {
    if (!base_) return fail("JitCodeArena not initialized");
    // Align each finalized emit to at least a 4 KiB page boundary so W^X is strictly
    // one-way (RW -> RX) and already-RX pages are never made writable again.
    const size_t page_align = (std::max)(align, size_t(4096));
    const size_t aligned_off = align_up(offset_, page_align);
    const size_t protect_len = align_up(bytes, 4096);
    if (aligned_off + protect_len > capacity_) {
        return fail("JitCodeArena out of space");
    }
#ifdef _WIN32
    std::memcpy(base_ + aligned_off, code, bytes);
    DWORD old_prot = 0;
    if (!VirtualProtect(base_ + aligned_off, protect_len, PAGE_EXECUTE_READ, &old_prot)) {
        return fail("VirtualProtect(RX) failed");
    }
    FlushInstructionCache(GetCurrentProcess(), base_ + aligned_off, bytes);
    register_cfg_target(base_, capacity_, aligned_off);
    offset_ = aligned_off + protect_len;
    return base_ + aligned_off;
#else
    // Kernel and its System V adapter share one W^X page run: [kernel][pad to 64][thunk].
    const uint8_t* kernel_addr = base_ + aligned_off;
    SysVToWin64Thunk thunk(kernel_addr);
    const size_t thunk_off = align_up(bytes, 64);
    const size_t total = thunk_off + thunk.getSize();
    const size_t prot_len = align_up(total, 4096);
    if (aligned_off + prot_len > capacity_) {
        return fail("JitCodeArena out of space");
    }
    std::memcpy(base_ + aligned_off, code, bytes);
    std::memcpy(base_ + aligned_off + thunk_off, thunk.getCode(), thunk.getSize());
    DWORD old_prot = 0;
    if (!VirtualProtect(base_ + aligned_off, prot_len, PAGE_EXECUTE_READ, &old_prot)) {
        return fail("mprotect(RX) failed");
    }
    __builtin___clear_cache(reinterpret_cast<char*>(base_ + aligned_off), reinterpret_cast<char*>(base_ + aligned_off + total));
    offset_ = aligned_off + prot_len;
    return base_ + aligned_off + thunk_off;
#endif
}

namespace {

// Windows x64 ABI: rcx = a, rdx = b, r8 = n (number of floats), returns xmm0 = sum
struct DotF32Gen : Xbyak::CodeGenerator {
    explicit DotF32Gen(bool use_avx2) : Xbyak::CodeGenerator(4096) {
        using namespace Xbyak;
        if (use_avx2) {
            vxorps(ymm0, ymm0, ymm0);
            vxorps(ymm1, ymm1, ymm1);
            cmp(r8, 8);
            jb("tail_check");

            L("loop8");
            vmovups(ymm2, ptr[rcx]);
            vmovups(ymm3, ptr[rdx]);
            vfmadd231ps(ymm0, ymm2, ymm3);
            add(rcx, 32);
            add(rdx, 32);
            sub(r8, 8);
            cmp(r8, 8);
            jae("loop8");

            // Horizontal sum of ymm0 -> xmm0
            vextractf128(xmm2, ymm0, 1);
            vaddps(xmm0, xmm0, xmm2);
            vhaddps(xmm0, xmm0, xmm0);
            vhaddps(xmm0, xmm0, xmm0);
            vzeroupper();
            jmp("tail_check");
        } else {
            xorps(xmm0, xmm0);
        }

        L("tail_check");
        test(r8, r8);
        jz("done");
        L("loop1");
        movss(xmm2, ptr[rcx]);
        mulss(xmm2, ptr[rdx]);
        addss(xmm0, xmm2);
        add(rcx, 4);
        add(rdx, 4);
        dec(r8);
        jnz("loop1");

        L("done");
        ret();
    }
};

} // namespace

Result<const void*> emit_dot_f32_smoke_kernel(JitCodeArena& arena, bool use_avx2) {
    DotF32Gen gen(use_avx2);
    return arena.finalize_code(gen.getCode(), gen.getSize());
}

} // namespace winfer
