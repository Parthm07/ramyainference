# ARCHITECTURE.md — Phase 2: System Architecture Specification

**Status:** Phase 2 specification synced with `RESEARCH.md` and primary sources; awaiting `D1`–`D9` confirmation before Slice 1 implementation.
**Reads with:** `RESEARCH.md` (source tags [S#] refer to its Section 9).
**Working name:** `winfer` (placeholder; rename freely).

---

## 0. Goals, non-goals, layering

**Goals:** lossless (vs the loaded checkpoint's reference numerics) inference of ≤ 40B models on Windows 11 PCs from 8 GB RAM / 0 VRAM upward. The desktop must stay responsive. The engine must reach ≥ 90% of the physical roofline per tier (RESEARCH §5) and beat llama.cpp on prefill, decode, warm TTFT and low-RAM stability.

**Non-goals (v1):** training; models > 40B; multi-GPU tensor parallelism; Linux/macOS (the code stays portable where cheap); kernel-mode drivers; Python at runtime.

```
┌──────────────────────────────────────────────────────────────────────────┐
│ server/  OpenAI + Anthropic HTTP (SSE) · MCP · CLI                        │
├──────────────────────────────────────────────────────────────────────────┤
│ core/scheduler  sessions · batching · speculation controller             │
├──────────────┬───────────────┬────────────────┬──────────────────────────┤
│ models/      │ speculate/    │ kv_store/      │ tokenizer/ (BPE, Jinja)   │
│ graph IR +   │ drafters,     │ paged KV, radix│                           │
│ family plug- │ verifier, RNG │ prefix, snap-  │                           │
│ ins          │               │ shots, spill   │                           │
├──────────────┴───────────────┴────────────────┴──────────────────────────┤
│ core/planner  placement (tiers) · kernel choice · step programs          │
├───────────────┬───────────────┬──────────────┬──────────────┬────────────┤
│ jit_x86/      │ kernels/      │ gpu_vulkan/  │ gpu_cuda/    │ gpu_d3d12/ │
│ Xbyak emitters│ ref + specs   │ iGPU + dGPU  │ NVIDIA dGPU  │ DStorage   │
├───────────────┴───────────────┴──────────────┴──────────────┴────────────┤
│ memory_gov/ budgets · arenas · pressure   │ win32_io/ IoRing · DStorage   │
├──────────────────────────────────────────────────────────────────────────┤
│ platform probe · auto-tuner · telemetry (ETW / PDH / DXGI / NVML)         │
└──────────────────────────────────────────────────────────────────────────┘
```

---

## 1. Numerics contract (what "lossless" means, per checkpoint type)

The directive forbids any hidden precision loss. The engine therefore declares, for every loaded tensor, a **storage precision** and a **compute recipe**, and prints them as a *precision manifest* at load time (also exposed at `GET /v1/engine/manifest`).

| Checkpoint type | Reference implementation (differential oracle) | Default compute recipe ("format-reference") | `--numerics=exact` |
|---|---|---|---|
| BF16/FP16 safetensors | HF Transformers, FP32 compute | BF16 weights, FP32 accumulate, FP32 norms/softmax, BF16 KV | same |
| FP8 (block-scaled) | vendor reference (dequant → BF16 matmul) | FP8 weights, FP32 accumulate | same |
| GGUF integer types (Q8_0, Q4_K…, Q2_0, PTQ1_0, PQ2_0) | upstream llama.cpp CPU (`-dev none`); PrismML fork for PTQ1_0/PQ2_0 | weights as stored; **activations requantized to 8-bit blocks exactly as the reference CPU path does** (that is the format's de-facto semantics) | FP32 activations (multiplication-free add/sub for ternary [S35], dequant-to-FP32 otherwise) |
| NVFP4 / MXFP8 (modelopt, Inkling) | Thinking Machines reference / vLLM (MoE bitwise-equal given same inputs [S19]) | **same activation quantization as the reference** (W4A4 / W8A8); skipping it would *deviate* | not offered (the checkpoint is defined as W4A4) |
| KV cache | as above | **BF16**, never quantized unless the user opts in (labelled "lossy") | FP32 KV optional |

**Hard rules (enforced in code, tested in CI):**
1. No routed expert is ever skipped, and top-k is never reduced (the router output is asserted against a reference router in debug builds).
2. No layer is downgraded at load. The planner can only *move* tensors between tiers, never re-encode them, except by a **lossless, bijective** repack (§6), which is checked by inverse transform.
3. Sampling parameters are applied exactly as requested. Model-card recommended defaults are used **only** when the request omits them, and the response reports the effective values. Where GGUF metadata and the official model card conflict (e.g., Bonsai 2.5 `min_p = 0.05` in GGUF vs `0` in whitepaper [S10][S62]), surface a load warning and require an explicit choice or user profile rather than silently picking.
4. Context is never truncated or summarised. If a request exceeds the model's maximum context, it is rejected with an error.
5. **Batch- and thread-invariant decode family:** a token's logits are bit-identical whether computed alone, inside an n-token verify, or with any thread count (§12.4).
6. **Exact family numerics traps:** Qwen3.8/Bonsai uses zero-centered RMSNorm `x * (1 + w)`, `attn * sigmoid(gate)` output gating, and `RMSNormGated(silu)` before gating [S63]; Inkling uses FP32 `SoftcappedSwiGLU` `softcap(gate, 4.0) * sigmoid(gate) * softcap(up, 25.0)` (sigmoid sees raw `gate`) and FP32 non-FMA cross-pass controllers [S19][S65].

---

## 2. Repository layout

```
winfer/
├─ src/
│  ├─ core/          types, tensor views, config/GGUF/safetensors metadata, graph IR,
│  │                 planner, step-program builder, scheduler, sessions, errors, logging
│  ├─ win32_io/      IoRing engine, overlapped+IOCP fallback, aligned slabs, file registry,
│  │                 DirectStorage wrapper (dstorage.dll, dynamic load)
│  ├─ memory_gov/    budget governor (§4), arenas (large/4K/offerable), pressure monitor,
│  │                 VRAM budget (DXGI + VK_EXT_memory_budget), commit accounting
│  ├─ jit_x86/       CPUID/XCR0 probe, Xbyak emitters, W^X code arena, kernel cache,
│  │                 step-program glue emitter
│  ├─ kernels/       kernel specs + scalar golden reference kernels (C++), shared by tests
│  ├─ gpu_vulkan/    device/queues, memory (host-import, budget), pipelines, SPIR-V blobs
│  ├─ gpu_cuda/      driver API (nvcuda.dll dynamic), cubin+PTX blobs, graphs, pinned rings
│  ├─ gpu_d3d12/     device for DirectStorage destinations, shared heaps/fences for interop
│  ├─ models/        family plug-ins: qwen3, qwen3moe, qwen35 (hybrid), qwen35moe,
│  │                 prism_hadamard (Bonsai), inkling2_loop
│  ├─ speculate/     drafters (mtp, dspark, dflash, suffix, draft_model), verifier
│  │                 (chain/tree, exact-match/rejection), Philox RNG, cost model
│  ├─ kv_store/      paged KV, block tables, radix prefix index, spill files,
│  │                 snapshot store (§13), cold-KV streamer
│  ├─ tokenizer/     byte-level BPE, tokenizer.json loader, mini-Jinja chat templates,
│  │                 tool-call parsers
│  ├─ server/        Winsock+IOCP HTTP/1.1, SSE, OpenAI/Anthropic routes, MCP (stdio +
│  │                 streamable HTTP), auth token, rate limits
│  ├─ telemetry/     TraceLogging ETW provider, PDH, NVML (dynamic), /metrics, TBW ledger
│  └─ app/           winfer.exe entry, CLI, config file, power profiles
├─ shaders/          GLSL/Slang sources → SPIR-V (build time); CUDA .cu → cubin/PTX (build time)
├─ tools/            winfer-pack (also built into exe), reference-dump scripts (Python,
│                    OFFLINE ONLY, never shipped), trace analyzers
├─ tests/            unit, kernel-vs-golden, differential (logits/hidden states), fault
│                    injection (memory pressure, crash-during-pack), spec ON/OFF bit-exact
├─ bench/            harness, llama.cpp runner, telemetry collectors, report generator
└─ third_party/      xbyak (BSD-3), xxHash (BSD-2), Vulkan headers, DirectStorage headers
```

**Binary budget (target ≤ 25 MB):** exe ~4–8 MB (JIT means few precompiled CPU variants); SPIR-V ~1–2 MB compressed; CUDA cubins for sm_86/89/120 + PTX ~6–10 MB (optional component); `dstorage.dll` + `dstoragecore.dll` redistributables. Vulkan and CUDA are loaded dynamically, so the exe runs on machines without them.

---

## 3. Process, threads, idle behaviour

| Thread group | Placement (CPU Sets [S47]) | Duty | QoS |
|---|---|---|---|
| Compute pool (N_c) | one per physical P-core (highest `EfficiencyClass`); SMT siblings off by default (tuner may enable for prefill) | all CPU kernels | High; in Eco, N_c − 2 |
| I/O workers (1–2) | E-cores (or lowest class) | IoRing submit/complete, DirectStorage, spill/snapshot writes | EcoQoS when idle-prefetching or writing snapshots; normal on demand reads |
| GPU submitter (0–1) | E-core | command buffers / CUDA graph launches, fences | normal |
| Server (1–2) | E-cores | IOCP sockets, tokenize/detokenize, SSE | normal |
| Governor (1) | any | waits on memory/VRAM events + 250 ms timer | EcoQoS |

**Barrier:** per-op phase barrier on a cache-line-padded atomic counter. Waiters spin with `pause` (or `tpause`/`umwait` where WAITPKG exists) for a tuned window (Performance 200 µs, Balanced 50 µs, Eco 0), then call `WaitOnAddress`. When the step program ends and no request is queued, all pool threads block on `WaitOnAddress`. **Measured idle CPU must be ~0%** (bench gate).

**Work split:** rows (output channels) are split statically by thread; a row's dot product is never split across threads (needed for batch/thread invariance). Attention decode splits over **fixed 256-token KV chunks**, combined in chunk-index order.

---

## 4. Memory Budget Governor

### 4.1 Inputs
- `GlobalMemoryStatusEx` (AvailPhys, TotalPhys), `GetPerformanceInfo` (CommitTotal, CommitLimit), process `PrivateWorkingSetSize`.
- `CreateMemoryResourceNotification(Low/High)` handles (system-wide; hold steady when neither is signalled [S46]).
- GPU: `IDXGIAdapter3::QueryVideoMemoryInfo` + `RegisterVideoMemoryBudgetChangeNotificationEvent` [S48]; `VK_EXT_memory_budget`; NVML (dedicated usage) to detect NVIDIA sysmem fallback [S49].
- Power: AC/DC and battery saver notifications (`RegisterPowerSettingNotification`).

### 4.2 Budgets
```
H_ram   = max(1.25 GB, 0.10 × TotalPhys)                 // desktop headroom, never touched
                                                          // (user-settable 1.0–1.5 GB on 8 GB PCs)
B_ram   = min(0.90 × AvailPhys_start + Own_start, AvailPhys_now + Own_now − H_ram)
          (8 GB PC ⇒ ≈ 3.5–4.5 GB; 32 GB ⇒ ≈ 22–26 GB)
H_vram  = 1.0 GB if the adapter drives a display, else 0.5 GB
B_vram  = min(DXGI.Budget, DedicatedVideoMemory) − H_vram − ctx_overhead
Commit  : CommitTotal + planned ≤ CommitLimit − 1 GB      // never force pagefile growth
```
All engine memory is allocated through `memory_gov` arenas; nothing else may call `VirtualAlloc`/`malloc` for large buffers (a CI lint enforces this).

### 4.3 Arenas (fallback ladder, tried once at startup)
1. **Hot arena, large pages** (`VirtualAlloc(MEM_RESERVE|MEM_COMMIT|MEM_LARGE_PAGES)`): only if SeLockMemoryPrivilege is present [S45]. One attempt, sized to the plan. On failure, go to step 2 **without retry**.
2. **Hot arena, 4 KiB pages + working-set floor:** `SetProcessWorkingSetSizeEx(min = hot size, QUOTA_LIMITS_HARDWS_MIN_ENABLE)`, then touch the pages. `VirtualLock` only small critical sets (KV window, GDN states, staging slabs).
3. **Cache arenas (offerable):** expert cache, RAM prefix cache, extra KV window. Idle cache regions are given back with `OfferVirtualMemory` and reclaimed with `ReclaimVirtualMemory`. The OS can drop offered pages under pressure without paging them out; the engine treats a lost page as a cache miss.
4. **Streaming only:** if even the minimal hot set does not fit, the plan degrades to full streaming (correct, slower) instead of failing.

### 4.4 State machine
```
          ┌────────┐  probe+tune   ┌──────┐  plan fits   ┌──────┐
 start ──►│ PROBE  ├──────────────►│ PLAN ├─────────────►│ LOAD │
          └────────┘               └──┬───┘              └──┬───┘
                                      │ re-plan             │ arenas ready
                                      │                     ▼
   ┌───────────┐  Avail>H+2δ for 10s ┌─┴──────┐ ◄────── ┌────────┐
   │ RECOVER   ├────────────────────►│ STEADY │         │ IDLE   │ (no requests T_idle:
   └─────▲─────┘                     └─┬───▲──┘ ───────►│ TRIM   │  offer caches, park threads)
         │                 Low notif.  │   │ Avail>H+δ  └────────┘
         │                 or Avail<H+δ▼   │
         │                           ┌─────┴──┐
         │                           │ TIGHT  │ freeze cache growth; prefetch = demand-only
         │                           └─┬──────┘
         │                Avail < H    ▼
         │                           ┌────────┐ shed in order (each step re-checks):
         ├───────────────────────────┤  SHED  │ 1 prefetch slabs 2 RAM prefix cache
         │                           └─┬──────┘ 3 cold expert-cache LRU 4 KV window → min
         │     Avail < H/2 or          ▼          (sinks + 2K recent) 5 demote hot layers
         │     commit near limit     ┌───────────┐  to streamed
         └───────────────────────────┤ EMERGENCY │ pause at next op boundary; drop all caches;
                                     └───────────┘ minimal streaming plan; resume; never crash
```
Hysteresis δ = max(256 MB, 0.02 × TotalPhys). Each transition is logged to ETW and visible at `/metrics`. VRAM follows the same machine with `B_vram`; when the DXGI budget drops, VRAM-tier tensors are demoted (copy back is unnecessary because every tensor has a RAM or NVMe home).

### 4.5 Placement planner (runs in PLAN and on re-plan)
Greedy by *bytes-saved-per-byte*: each tensor group has an access rate per token (1.0 for dense layers, EMA hit share for experts, 1.0 × context share for KV) and a cost per tier. Fill VRAM → locked RAM → offerable RAM; the rest stays on NVMe. Deterministic for identical inputs (tie-break by tensor id).

---

## 5. Storage and I/O (`win32_io`)

- **Open mode:** `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED`; all offsets, sizes and buffers are 4 KiB-aligned. This avoids Standby-list pollution on 8 GB PCs.
- **IoRing engine** (build ≥ 22000; writes and flush need 22H2+ [S43][S43b]): one ring per I/O thread; SQ 256–1024 entries; registered buffers (2 MiB staging slabs from the hot arena) and registered handles. Fallback: overlapped `ReadFile`/`WriteFile` + IOCP.
- **Request classes:** P0 demand (compute is waiting) › P1 deterministic next-layer stream › P2 speculative (expert look-ahead, draft-driven) › P3 background (snapshot writes, cache warm). Strict priority; P2/P3 only use measured idle bandwidth; per-class in-flight caps.
- **Queue-depth tuning:** startup test of 128 KiB / 1 MiB / 4 MiB reads at QD 1–64; choose the smallest QD reaching 95% of peak per size (Gen3/4/5 differ).
- **Extents:** dense weights stream as 1–4 MiB extents in execution order; each MoE expert is **one contiguous extent** (one read per expert, as in [S39]); KV spill extents are 1 MiB, layer-major (§13).
- **GPU path:** DirectStorage queue → D3D12 shared buffer → imported by CUDA (`cudaImportExternalMemory` [S50]) or Vulkan (`VK_KHR_external_memory_win32`); shared fence ↔ external semaphore. Data still passes through system-memory staging [S44], so the planner counts it against RAM bandwidth.
- **Write discipline (SSD wear):** no per-token writes. Writes happen only for (a) KV spill when context exceeds the RAM window (once per page, ≥ 1 MiB extents), (b) snapshots at coarse boundaries (§13), (c) one-time packing. Every written byte is counted in a persistent **TBW ledger** shown in `/metrics`.

---

## 6. `.packed` weight format (binary specification v1)

### 6.1 Principles
- **Lossless and bijective:** the same codes and scales as the source, only re-ordered (and optionally re-encoded by a proven-lossless codec, §6.4). `unpack(pack(x)) == x` byte-for-byte is verified during conversion.
- **ISA-neutral CPU layout:** 8-row panels × K-blocks (AVX2 consumes one panel; AVX-512 two panels as two streams). GPU tiers re-tile in VRAM at upload time from the same bytes, so there is no second file.
- **Streaming-friendly:** scales stored next to their block; tensors grouped by layer in execution order; experts bundled (gate, up, down, scales) in one extent.

### 6.2 Layout
```
offset 0        source bytes OR [sidecar] 4 KiB prologue "WPKS"
...             payload groups (each aligned to 4 KiB; 2 MiB when large-page eligible)
end − N         directory, string table, metadata blob
end − 4096      FOOTER (fixed 4 KiB)
```
The **footer at the end** is what makes in-place conversion possible (the source header region is left untouched until the final commit).

```c
struct WpkFooter {                // last 4096 bytes of file, little-endian
  char     magic[8];              // "WPK1FOOT"
  uint16_t ver_major, ver_minor;  // 1, 0
  uint32_t flags;                 // b0 inplace, b1 has_exp4_codec, b2 hadamard_folded_model
  uint64_t file_bytes;
  uint64_t dir_off, dir_bytes;    // array of WpkTensor
  uint64_t str_off, str_bytes;    // UTF-8 names
  uint64_t meta_off, meta_bytes;  // canonical JSON: config + GGUF KV (incl. prism.hadamard.*)
  uint64_t group_off; uint32_t n_groups, n_tensors;
  uint8_t  source_sha256[32];     // digest of the ORIGINAL file (or shard list in meta)
  uint8_t  pack_profile[16];      // panel geometry + codec set used
  uint32_t page_align;            // 4096 or 2 MiB
  uint8_t  reserved[3936];
  uint64_t footer_xxh3;           // XXH3-64 of bytes [0, 4088)
};

struct WpkTensor {                // 128 bytes
  uint32_t name_off, name_len;
  uint16_t kind;                  // WEIGHT, EXPERT_BUNDLE, NORM, BIAS, HADAMARD_SIGNS, ...
  uint16_t src_type;              // GGML type id (e.g. 142 PQ2_0, 143 PTQ1_0) or ST dtype
  uint16_t pack_type;             // P_ROWPANEL8, P_EXPERT_BUNDLE, P_BF16_EXP4, P_IDENTITY ...
  uint16_t ndim;
  uint64_t shape[4];
  uint32_t layer, expert;         // expert = 0xFFFFFFFF for dense
  uint32_t group_id, tier_hint;
  uint64_t off, bytes;            // payload in this file
  uint64_t src_off, src_bytes;    // where the bytes came from (verification, unpack)
  uint64_t xxh3_lo, xxh3_hi;      // XXH3-128 of payload
  uint32_t panel_rows, kblock;    // 8, 128 (ternary scale group) etc.
  uint32_t flags;                 // HADAMARD_FOLDED, NEEDS_INV_HADAMARD_EMBED, ...
};
```

### 6.3 Conversion modes
- **Sidecar (default when disk is plentiful):** write `model.packed` next to the source, verify, keep the source. `--delete-source-after-verify` is optional.
- **`--pack-inplace` (atomic, chunked, crash-safe):**
  1. Full read of the source → `source_sha256`; free-space check for the scratch need (= largest *layer group*, e.g. ~0.5 GB for one MoE layer's experts); journal file `model.wpkj` created.
  2. For each layer group *g*: read the original bytes of *g* → write them to the journal (write-through + flush) → compute the packed bytes → overwrite the same byte range in the source (unbuffered, write-through) → flush → mark *g* done in the journal (flush).
  3. Append directory, metadata and footer; flush.
  4. **Verify:** stream-unpack the whole file in memory and hash it; it must equal `source_sha256`. On mismatch, restore every group from journal/unpack and abort with the original file intact.
  5. Rename `model.gguf → model.packed` (`SetFileInformationByHandle(FileRenameInfoEx, POSIX semantics)`), delete the journal.
  On a crash at any point, the next start sees the journal and either completes or rolls back that group. Disk overhead never exceeds one layer group. One-time write volume = model size (logged to the TBW ledger). `winfer unpack` restores a byte-identical GGUF/safetensors.

### 6.4 Optional lossless codec `P_BF16_EXP4` (R&D, decision D7)
For BF16 tensors only: per 4 KiB tile, a 15-entry exponent codebook + escape; each weight becomes 4-bit exponent code + sign + 7-bit mantissa (12 bits), and escapes are listed per tile and patched after a `vpshufb`/`vpermb` table decode. Enabled per tensor **only if** the escape rate is < 0.1% and `decode == original` bit-for-bit (checked at pack time). Expected size 75% of BF16 (DFloat11 reaches ~70% with Huffman [S37]).

---

## 7. Model graph IR and family plug-ins

- **IR op kinds:** `Embed(row-fetch)`, `InvHadamardEmbed(signs, block)`, `RMSNorm{standard | zero-centered | unweighted}`, `Hadamard(block, signs, gdn_v_perm?)`, `Linear(fmt)`, `Attn{full | sliding(w) | gated-output(sigmoid) | rel-bias+sink+L2clip(q,k,r)+V_rmsnorm+log_scale, rope(partial)}`, `GDN{recurrent | chunked}`, `ShortConv(k)`, `DynamicShortConv(k)`, `MLP{swiglu | softcapped_swiglu(gate_cap, up_cap, raw_sigmoid)}`, `MoE{router softmax|sigmoid, topk, shared, route_scale}`, `LoopRegion{start, end, passes, restart_from_prelude, per_pass_caches}`, `MessageRead`, `GatedController(rank, fp32-no-fma)`, `BlockResidual(bank ≤ 4, rms_query_mix)`, `LMHead(softcap)`, `Drafter{MTP(nextn) | DSpark(block+markov_rnn) | DFlash}`.
- **Plug-ins:** `qwen3`, `qwen3moe`, `qwen35` (Qwen3.5/3.6/3.8, layer types read from `layer_types`, zero-centered RMSNorm + `attn*sigmoid(gate)` + `RMSNormGated(silu)`), `qwen35moe`, `prism_hadamard` (adds Hadamard ops when `prism.hadamard.*` metadata is present, incl. `InvHadamardEmbed` on `token_embd`, tied-output support for v2, and `gdn_v_grouped` permutation; **refuses to load** if metadata is missing but types indicate Bonsai), `inkling2_loop`.
- **Future-proofing (Qwen 4):** new architectures are added as a plug-in that maps config fields to existing IR ops. Unknown fields stop loading with a clear message instead of guessing.
- **Load-time graph checks:** every folded weight is consumed through its Hadamard op [S16][S17], `token_embd` inverse is applied on lookup (incl. MTP path), every op has a kernel for the chosen tier, and the precision manifest is complete.
- **Step programs:** for each (phase ∈ {prefill-chunk, decode, verify-n}, n-bucket) the planner emits a flat array of pre-bound kernel calls. `jit_x86` turns it into straight-line glue code with immediate arguments (the llm.asm idea [S42] generalised), so dispatch overhead per op is a direct call.

---

## 8. CPU kernels (`jit_x86` + `kernels`)

**ISA tiers (CPUID + XCR0 check):** AVX2+FMA+F16C (floor) → AVX-VNNI (+ AVX-VNNI-INT8 `vpdpbssd`) → AVX-512 (F/BW/VL/VNNI/VBMI/BF16) → AVX10.2 (Nova Lake [S51]) → AMX (optional). One golden scalar reference per kernel (in `kernels/ref`) for tests.

**Code generation:** Xbyak into a W^X code arena (`VirtualAlloc` RW → emit → `VirtualProtect` RX → `FlushInstructionCache`). If the exe is built with Control Flow Guard, JIT entry points are registered with `SetProcessValidCallTargets`.

| ID | Kernel | Key design points |
|---|---|---|
| K1 | Decode GEMV, all formats (Q8_0, Q4_K, Q6_K, Q2_0, PTQ1_0 base-3, PQ2_0, NVFP4, MXFP8, BF16, BF16-EXP4) | one sequential stream per thread over its row panels; tuned `prefetchnta` distance; activations in registers; **gate/up panels interleaved so SwiGLU is fused** (only the intermediate is written); per-row full-K reduction in fixed order |
| K2 | Multi-vector GEMV (verify, n ≤ 8) | same K-order per row as K1 (batch invariance); weights read once for n activation vectors |
| K3 | Prefill GEMM (n ≥ 16) | register-tiled VNNI/AVX-512/AMX micro-kernels; K-blocking to L2; ternary: in-register trit → int8 expansion; its reduction order may differ from K1/K2 |
| K4 | PTQ1_0 trit decode | **exact 28-byte block**: `qs[24]` (5 base-3 digits/byte = 120 trits), `qh[2]` (4 digits/byte = 8 trits), little-endian FP16 scale; decode `((code * 3) >> 8) - 1`. Use the "multiply by 3, take the high bits" fixed-point trick used by TQ1_0 [S36], or a 243-entry table + `vpermb` on VBMI. The reference CPU kernel feeds **Q8_0** activations, not Q8_K; the `--numerics=exact` path skips requantization. Auto-tuned against a 2-bit repack (decision D3). |
| K5 | Ternary alt paths | LUT (T-MAC-style [S33]) and masked add/sub (FairyFuse-style [S35]) variants; the tuner picks per shape and mode |
| K6 | FWHT-1024 fused | Forward: `(gdn_v_perm?)` → RMSNorm → sign flip → 10-stage in-L1 butterfly → exact 2⁻⁵ scaling → (format-reference) 8-bit quantize, one pass, memoised per `(activation, rotation)`; Inverse (`token_embd`): 10-stage butterfly → exact 2⁻⁵ → sign flip |
| K7 | NVFP4/MXFP8 | 16-entry `vpshufb` FP4→int8 (×2), `vpdpbssd`/`vpdpbusd`, E4M3×E4M3 scale product in FP32; reference activation quantization |
| K8 | Attention | prefill: FlashAttention-2 style 64×64 tiles, online softmax in FP32; decode/verify: split over fixed 256-token chunks, all query heads of a KV head together (6 on Qwen3.8, 3 on Inkling), n verify rows per KV read; variants: causal, sliding, sigmoid output gate, partial RoPE 64/256, Inkling rel-bias + sink + L2-clip (Q/K/R) + V-RMSNorm + log scaling |
| K9 | Gated DeltaNet | decode: per head, 64 KiB FP32 state in L2, rank-1 updates (`g = -exp(A_log)*softplus(a+dt_bias)`, `beta = sigmoid(b)`, L2-norm q/k, `q *= 1/√128`, FP32 `RMSNormGated(silu)`); prefill: chunk-64 WY/UT form [S32] on VNNI/FP32 GEMMs; **deferred-commit replay** (§12.3). Bonsai `gdn_v_grouped=1`: permute `ssm_out` from `[hd,nk,rep]=[128,16,3]` to `[hd,rep,nk]=[128,3,16]` before the sign flip and blockwise Hadamard. |
| K10 | ShortConv / DynamicShortConv, RMSNorm, SoftcappedSwiGLU, router, BlockResidual | fused where adjacent; Inkling `SoftcappedSwiGLU` = `tanh(gate/4)*4 * sigmoid(gate) * tanh(up/25)*25` in FP32; router top-k with index tie-break; BlockResidual RMS-normed dot-product mix |
| K11 | Inkling controller | FP32, **explicit `vmulps` + `vaddps`, never FMA** (matches the reference [S19]); reads tensor dtype (`BF16`/`FP32`) from header |
| K12 | Sampling | temperature → top-k (SIMD radix select on float bits over 248K vocab) → softmax on candidates → top-p → min-p → inverse-CDF with position-keyed Philox `u`; the same function is used by the exact-match verifier |

**Auto-tuner output** (cached at `%LOCALAPPDATA%\winfer\profile-<cpu-signature>.bin`): per op shape → variant, prefetch distance, threads, SMT, panel order. It is re-run when the CPU signature, microcode or BIOS memory speed changes.

---

## 9. GPU backends

### 9.1 Vulkan (first GPU backend: Intel/AMD iGPU and all dGPUs)
- SPIR-V compiled at build time and embedded; shape specialisation via specialisation constants; pipeline cache on disk.
- Extensions used when present: `VK_KHR_cooperative_matrix`, `VK_KHR_shader_integer_dot_product`, 8/16-bit storage, `VK_EXT_memory_budget`, timeline semaphores, `VK_KHR_external_memory_win32` + `external_semaphore_win32` (DirectStorage interop), **`VK_EXT_external_memory_host`** (UMA zero-copy: the iGPU reads weights straight from the engine's RAM arena, so there is no duplicate copy on 8 GB laptops).
- **TDR safety:** every dispatch is sized to finish well under the Windows GPU timeout (target < 50 ms per submit; prefill chunk size comes from the tuner). TDR is never disabled.

### 9.2 CUDA (NVIDIA peak path)
- Driver API through dynamic `nvcuda.dll`; precompiled cubins (sm_86/89/120) + PTX for forward compatibility.
- Decode: CUDA Graph per step program; per-layer fused kernels (RMSNorm → FWHT → GEMV → epilogue; QKV → RoPE → KV append). Grid-wide persistent megakernels are limited to one layer at a time to respect WDDM scheduling.
- Tensor cores: INT8 IMMA; FP8 on sm_89+; FP4 on Blackwell consumer parts for Inkling's NVFP4 experts.
- Host↔device: pinned (`cuMemHostAlloc`, write-combined for uploads) double-buffered rings on a separate stream. **No managed memory on the hot path.** Never allocate past `B_vram`; NVML + DXGI cross-check to detect the sysmem fallback spill [S49] and warn the user.

### 9.3 D3D12
DirectStorage destinations and shared heaps for interop. A D3D12 compute backend is **not** in the first slices (fallback only if a Vulkan driver proves unusable).

### 9.4 Heterogeneous policy
- **UMA laptops (CPU + iGPU share DRAM):** split by **phase**: iGPU runs prefill chunks (compute-bound; the measured iGPU prefill anchor is 236 tok/s for Bonsai [S10]), CPU runs decode unless the tuner measures the iGPU faster. Never run both on the same bandwidth-bound decode step. With several sessions: iGPU prefills session B while the CPU decodes session A.
- **dGPU + CPU:** "compute where the weights are". Hot layers/experts run on the GPU, cold experts run on the CPU from RAM; only activations cross PCIe (KB per token). Example: one 4.27 MiB expert costs ~65 µs on the CPU at 65 GB/s vs ~170 µs to upload at 25 GB/s.

---

## 10. MoE 4-tier scheduler

| Tier | Holds | Executes on |
|---|---|---|
| T0 | router, norms, shared expert, tiny tensors (L2-resident) | CPU or GPU |
| T1 | hottest experts + dense layers (VRAM) | GPU |
| T2 | warm experts (locked/offerable RAM) | CPU |
| T3 | all experts (`.packed` on NVMe) | fetched to T2 (or T1 via DirectStorage) on miss |

- **Score:** recency-weighted EMA of use per (layer, expert) (half-life ~256 tokens). Static frequency priors are weak under domain shift [S40], so recency dominates.
- **Admission:** on use; prefetched experts enter the cache only if used [S39]. **Migration** between T1/T2 happens in the background with hysteresis, using idle bandwidth only.
- **Decode step:** router → split the chosen experts by tier → issue T3 reads immediately (P0) → GPU computes T1 experts, CPU computes T2 experts and then T3 experts as they land → sum in **expert-index order** (deterministic).
- **Prefill with experts on NVMe:** phase-aware (Tideway-style [S41]): process large chunks (e.g. 2,048 tokens) layer by layer, streaming each layer's experts **once per chunk** sequentially instead of per-token random reads.
- **Look-ahead (item 20):** next-layer router pre-evaluation and draft-driven hints are P2 requests on idle bandwidth only. Value is measured in Slice 5; published evidence says it is small unless recall is high [S40].
- **Speculation depth for MoE** comes from the live union-cost model (RESEARCH §5.6): usually n ≤ 2–4 on CPU.

---

## 11. Inkling 2 Mini loop executor

- **Resources per pass:** `kv[layer][pass]` and `conv[layer][pass][0..3]` (48 KV + 48 × 4 conv caches: static `k_sconv`/`v_sconv` or dynamic `k/v_conv_proj` on global layers 5/11/17/23, plus `attn_sconv`/`mlp_sconv` [S19][S65]); global-layer KV caches are paged (32 KiB/token in total); sliding KV caches are rings of 1024 tokens (160 MiB fixed); conv tail rings (`6,656` channels × `3` slots per pass ≈ 1.8 MiB/seq in BF16).
- **Loop-resident weights:** all 24-layer attention/gate/rel/sink weights (`1.29 GB`, core 12 layers = `12 × 53.78 MB = 645.4 MB`), routers (`14.2 MB`), controllers (`56.6 MB` BF16), message queries, and LM head (`0.93 GB`) — **`2.29 GB` total** — are pinned in T1/T2, never streamed.
- **Pass-aware expert ring buffer:** experts fetched for core layer *l* in pass 1 stay pinned until pass 3 of that layer has routed (≤ 12 × 8 × 4.27 MiB ≈ 410 MiB worst case out of ~`1.36 GB` Profile A expert cache), then the ones not reused are released. Router traces in Slice 5 decide whether this is worth the RAM on Profile A (savings range: 24 → 8 … 22.5 expert loads per core layer, RESEARCH §1.5).
- **Pass structure:** block boundaries at layers 0, 6, 12, 18 append pre-layer states to `block_states`; passes 2–3 restart from the prelude output (block bank reset); messages are read from the previous pass's two core blocks; controllers merge in FP32 without FMA; sliding-window layers use three separate Q/K/V inputs in later passes [S19][S65].
- **Drafter:** hidden states captured at applications 5, 23, 41, 48; block size 8; Markov RNN head (`rank 256`); serve depth chosen by the cost model (vLLM uses 7 [S19]).

---

## 12. Speculation subsystem

### 12.1 Drafters
| Drafter | Used for | Notes |
|---|---|---|
| MTP (1 layer) | Qwen3.5/3.6/3.8, Bonsai 2.5 `-mtp` | prompt pass pipelined one chunk behind the trunk (RESEARCH §3.4) |
| DSpark block (3–6 layers) | Inkling 2 Mini; Bonsai v1 | confidence-scheduled depth [S23] |
| DFlash block diffusion | any model with a published DFlash head | best on GPU [S24] |
| Suffix tree (session + global) | every model | SuffixDecoding-style adaptive depth [S27]; zero model cost; RAM-bounded, persisted with snapshots |
| Draft model | Qwen3 family (0.6B → larger) | same tokenizer |

### 12.2 Controller
Per round: choose drafter(s) and n by expected gain = τ(α̂, n) / cost(n), with α̂ an online EMA per drafter and context type, and cost(n) from the tier model (dense: ~flat; MoE: expert-union; long context: KV read once per round). Chains on CPU; trees (PCTree-style [S25]) on GPU.

### 12.3 State rollback per layer kind
| Layer kind | Rollback |
|---|---|
| Full / global attention | truncate block table to accepted length (O(1)) |
| Sliding window (Inkling) | ring head moves back; overwritten slots for rejected tokens are restored from a (n × window-slot) shadow ring |
| Short conv / GDN conv | (k − 1 + n)-entry tail ring |
| Gated DeltaNet | **deferred-commit replay:** verify runs on a scratch copy of each head's 64 KiB state (never written); `(k, v, α, β)` of each draft row are kept; the next round first replays the m + 1 committed rows onto the stored state, then continues. One state read + one write per round; no snapshot planes (RESEARCH §3.2) |

### 12.4 Bit-exactness (`speculate=ON` ≡ `OFF`)
1. **Batch/thread invariance** of the decode family (K1, K2, K8 decode, K9 decode, K10, K12): fixed per-row reduction order, fixed KV-chunk partition, no reductions split by thread count [S55].
2. **Exact-match verify (default, D2):** `u_pos = Philox4x32(seed, pos)`; the target token at each position is `InvCDF(transformed p_target, u_pos)`; a draft token is accepted only if equal. Output is token-for-token identical to non-speculative decoding at any temperature.
3. `rejection` mode (opt-in): standard speculative sampling; same distribution, not the same samples.
4. **CI gate:** 1,000 prompts × {greedy, T = 0.7, T = 1.0} × {spec off, MTP, suffix, DSpark}: outputs must be byte-identical.

---

## 13. KV store and snapshot store

### 13.1 Paged KV
- Logical block = **16 tokens**, allocated on demand; per-sequence block tables; refcounted pages; copy-on-write only for the last partial block.
- Physical layout: **layer-major**. For each full/global attention layer, pages are grouped into 1 MiB extents (Qwen3.8: 256 tokens × 4 KiB). Decode streams layer *l*'s extents one layer-group ahead of compute.
- **Residency (exact attention):** every page is read every decode step (RESEARCH C14). Keep the newest pages in RAM (they are still being appended), stream older extents sequentially. Spill writes happen once per page in 1 MiB extents. Spill files are rings reused within a session and deleted at session end unless promoted into a snapshot (by reference, no re-write).
- **Prefix index:** radix tree over 16-token block hashes `h_i = XXH3-128(h_{i−1} ‖ tokens_i)`, scoped by model digest + numerics mode + KV dtype.

### 13.2 Hybrid-model state checkpoints
Gated DeltaNet state (147 MiB for 27B) is only valid at the exact position it was taken. Checkpoints are written at: end of each prefill (= message boundary, the common agent/chat reuse point; llama.cpp's server does the same [S61]), explicit session save/pause, and at most every 32K tokens during very long prefills. Resume = nearest checkpoint ≤ match point, then recompute the gap.

### 13.3 On-disk snapshot store
```
%LOCALAPPDATA%\winfer\snap\<model-digest>\
   packs\NNNNNN.wkv      append-only 64 MiB pack files (KV extents, state blobs)
   index.log             append-only records {object-hash → pack, offset, len, refcnt, atime}
   quota.json            user quota (default 20 GB; range 5–200 GB), eviction stats
```
- **Content-addressed:** identical blocks are stored once across sessions (fewer writes).
- **Crash consistency:** data appended and flushed first, index record appended last; torn records are ignored at startup.
- **Eviction:** LRU by pack (cold packs whose live data < 50% are compacted only when the quota requires it; compaction writes count in the TBW ledger).
- **Write budget:** optional daily write cap (default off; 10 GB/day suggested on small SSDs). Writes never happen per token.

---

## 14. Pipelines (overlap diagrams)

### 14.1 Decode, Profile A, Bonsai 27B PTQ1_0 (4.25 GB hot set incl. 4K KV/state and the 239 MB MTP block; ~2.1 GB streamed per round)
```
time ─────────────────────────────────────────────────────────────────────────►
NVMe (IoRing, P1) │█ L39-47 █│█ L48-55 █│█ L56-63 █│        │█ L39-47 (next round) █
E-core I/O        │ submit/complete; slabs recycled after use; QD from tuner          │
P-cores           │ L0..L38 + LM head (RAM) █████████│ L39-47 ██│ L48-55 ██│ L56-63 ██│ sample/verify
                  └─ stream starts one layer-group ahead; compute never waits if
                     NVMe time ≤ remaining compute time (else NVMe-bound, as roofline says)
Spec (MTP, n=4)   one round = 4 rows share every byte read above → ≈2.5 tokens/round
```

### 14.2 MoE decode with tiers (Profile C, Qwen3.6-35B-A3B)
```
router(l) ─► {T1 experts}──GPU GEMVs──────────┐
          ├► {T2 experts}──CPU GEMVs──────────┤─► Σ in expert-index order ─► layer l+1
          └► {T3 misses}──IoRing P0 ─► CPU ───┘
             (P2: next-layer hint prefetch only if NVMe idle)
```

### 14.3 Speculative round on a hybrid model
```
[replay m+1 committed rows onto GDN state, write state once]
   → drafter proposes n−1 tokens (MTP / suffix / DSpark)
   → target verify n rows: GDN on scratch state, attention reads KV once,
     weights read once (MoE: expert union)
   → exact-match accept m (+1 target token) → truncate KV block table → next round
```

### 14.4 Long-context decode (cold KV streaming)
```
NVMe   │ KV ext L3 │ KV ext L7 │ KV ext L11 │ ...        (one attention layer ahead)
cores  │ GDN L0-2  │ ATTN L3 (RAM pages + streamed) │ GDN L4-6 │ ATTN L7 ... │
```
The three GDN layers between attention layers give natural slack to prefetch the next attention layer's KV.

---

## 15. Server and API

- **Transport:** own HTTP/1.1 on Winsock + IOCP (avoids http.sys URL-ACL setup), bound to `127.0.0.1` by default; optional bearer token; CORS off unless enabled.
- **Routes:** OpenAI `/v1/chat/completions`, `/v1/completions`, `/v1/models`; Anthropic `/v1/messages`; SSE streaming; tool/function calling; `/v1/engine/manifest` (precision manifest), `/metrics`, `/v1/engine/status`.
- **MCP:** stdio and streamable-HTTP transports; tools: `generate`, `chat`, `list_models`, `load_model`, `engine_status`, `snapshot_save/restore`.
- **Tokenizer/templates:** byte-level BPE from `tokenizer.json`; a small Jinja-subset engine for chat templates, tested against HF's rendering for every supported model; per-model tool-call parsers.
- **Sessions:** prefix-cache aware; a request's effective sampling parameters are echoed in the response.

---

## 16. Power and thermal profiles

| Knob | Performance | Balanced | Eco / Battery / Quiet |
|---|---|---|---|
| Compute threads | all P-cores | all P-cores | P-cores − 2 (min 2) |
| Spin window | 200 µs | 50 µs | 0 (sleep immediately) |
| I/O threads QoS | normal | EcoQoS when not on demand path | EcoQoS always |
| Prefetch (P2/P3) | on | on | demand + P1 only |
| iGPU prefill | on | on | on (finishes sooner, then idles) |
| Speculation depth | cost-model max | cost-model | cost-model capped (fewer wasted rows) |
Auto-switch to Eco on battery saver (configurable). Idle: all pools parked, 0% CPU, 0% GPU.

---

## 17. Telemetry and benchmark harness hooks (Phase 4)
- **ETW (TraceLogging) events:** token timing, per-op time, I/O bytes by class, governor transitions, VRAM budget changes, spec acceptance.
- **Counters:** private working set, standby-list impact (Memory\Standby Cache counters before/after), hard faults/s, commit, NVMe read/write bytes (TBW ledger), CPU/GPU idle %, power (where available).
- **`bench/`:** runs winfer and upstream llama.cpp on identical files and settings (min_p, temperature, threads, context), collects the counters above, and writes a report with raw data. Prefill 512 / 8K / 32K / 128K, decode, warm-resume TTFT, low-RAM stress (a ballast process holding RAM), idle %, Eco vs Performance energy.

---

## 18. Phase 3 slice gates (mapped to this architecture)

| Slice | Contents | Gate (all automated) |
|---|---|---|
| 1 | win32_io (IoRing + fallback), memory_gov (budgets, arenas, state machine, fault injection), thread pool + barriers, GGUF/safetensors loaders, `.packed` sidecar + in-place (crash tests), Xbyak harness | 1,000 kill-during-pack trials restore or complete; idle CPU ~0%; governor keeps AvailPhys ≥ H under a ballast stress test; byte-identical unpack |
| 2 | K1–K3, K8, K10, K12 on AVX2/VNNI/AVX-512; Qwen3 0.6B/4B end-to-end; batch invariance; BF16-EXP4 study | per-layer cosine > 0.9999 vs HF FP32; 256-token greedy parity; decode family bit-identical for n = 1…8 and 1…N threads |
| 3 | K4–K6, K9 (+ replay), MTP, Hadamard runtime, profiles; Bonsai 2.5 & Qwen3.8 27B | logits vs PrismML fork CPU / llama.cpp b11556+ within contract; spec ON/OFF byte-identical; prefill MTP overhead < 5% |
| 4 | Vulkan (iGPU+dGPU), CUDA, DirectStorage, hetero policy | GPU vs CPU logits within contract; no allocation past B_vram; no TDR in 24 h soak |
| 5 | MoE scheduler, loop executor, DSpark, look-ahead; Inkling 2 Mini, Qwen3.6-35B-A3B, Qwen3-30B-A3B | MoE outputs bitwise vs reference given same inputs (as vLLM reports [S19]); router traces collected; ring-buffer value measured |
| 6 | paged KV, spill, snapshot store, cold-KV streaming to 1M, HTTP/MCP server | 1M-token run on 8 GB PC completes without paging; resume TTFT within 10% of restore roofline; TBW ledger matches OS counters |

---

## 19. Decisions (`D1`–`D9`, recommended defaults ready for sign-off)
- **D1** numerics default: **format-reference** (recommended; matches each checkpoint's official math) vs exact-activation everywhere (`--numerics=exact`).
- **D2** verify default: **exact-match** (recommended; `speculate=ON ≡ OFF` bit-identical) vs `rejection` (opt-in, higher acceptance at temperature > 0).
- **D3** PTQ1_0: **keep base-3** (recommended for CPU/NVMe tiers; 1.75 bpw) vs repack to 2-bit (VRAM auto-tuner option).
- **D4** large pages: **optional elevated helper, off by default** (recommended; falls back seamlessly to 4 KiB + working-set floor) vs never.
- **D5** GPU order: **Vulkan → CUDA → (D3D12 fallback)** (recommended; Vulkan unlocks laptop iGPUs + all dGPUs first).
- **D6** KV default: **BF16 (lossless)**, quantized KV only as an explicitly labelled lossy opt-in (recommended).
- **D7** fund **BF16-EXP4 lossless codec study** in Slice 2 (recommended; targets Inkling's `3.51 GB/tok` BF16 attention + LM head).
- **D8** snapshot quota default **20 GB** and optional daily SSD write cap (recommended; off by default, zero per-token writes).
- **D9** working name **`winfer`** and install/cache path **`%LOCALAPPDATA%\winfer\`** (recommended placeholder; easy to rename before release).

## 20. Risk register (architecture-level)
| Risk | Mitigation |
|---|---|
| Batch invariance costs decode speed | invariance is per-row order only; GEMV is bandwidth-bound, so the cost is expected to be near zero; measured in Slice 2 |
| Exact-match verify acceptance at high T | expose `rejection` mode; report acceptance per mode |
| `OfferVirtualMemory` semantics vary by Windows build | treat offered pages as cache only; checksum on reclaim (tile hash) |
| Vulkan driver differences (iGPU) | per-vendor tuner entries; CPU fallback always available |
| CFG/ACG policies blocking JIT on managed PCs | detect at startup; fall back to the precompiled AVX2 kernels in the exe |
| Unknown Qwen 4 architecture | plug-in model; graceful refusal for unknown ops |
| In-place pack on a failing disk | full verify before commit; journal; `unpack` tool |
