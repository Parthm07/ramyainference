# ramyainference (`winfer`) — User & Developer Guide

This guide walks through building, testing, packing models, running inference, benchmarking hardware limits, and choosing the right runtime options on **Windows 10/11 x64**.

---

## 1. System Requirements

- **OS:** Windows 11 x64 (recommended for native kernel `IoRing` unbuffered async I/O) or Windows 10 x64 (automatic overlapped Win32 fallback).
- **CPU:** Any x86-64 processor with `AVX2 + FMA + F16C` (Intel 4th Gen+ / AMD Ryzen 1000+). Hybrid `AVX-VNNI` CPUs (Intel 12th Gen+) unlock `vpdpbusd` JIT kernels automatically.
- **RAM:** At least `8 GiB` system RAM (`MemoryGovernor` dynamically probes free physical memory `B_ram` and reserves desktop headroom `H_ram`).
- **Build Tools:** Visual Studio 2022 or VS 2022 Build Tools (`MSVC` x64), `CMake >= 3.24`, and `Ninja`.

---

## 2. Building from Source

Dependencies (`third_party/xbyak` and `third_party/xxhash`) are bundled directly in the repository.

```powershell
# Clone the repo
git clone https://github.com/suyashkrishangarg/ramyainference.git
cd ramyainference

# Initialize MSVC x64 environment, configure Ninja Release build, and compile
cmd /c "call `"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat`" && cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build"
```

If you use **Visual Studio 2022 Community**, replace `BuildTools` in the `vcvars64.bat` path with `Community`.

Built binaries placed in `build/`:
- `ramyainfer.exe` — Main CLI executable (`probe`, `inspect`, `pack`, `unpack`, `bench-io`, `bench-hw`, `run`, `bench`, `serve`)
- `test_slice1.exe` — Core systems & crash-safety verification suite (expects `models\Qwen3-0.6B-Q8_0.gguf` for Gates 5–6)
- `test_slice2_kernels.exe` — Tokenizer, JIT math (`AVX-VNNI` & non-VNNI `AVX2`), attention, and norm verification suite
- `test_slice2.exe` — End-to-end 28-layer Qwen3 parity, batch invariance, and lossless speculation suite
- `test_slice3_kernels.exe` — `PQ2_0`/`Q4_0`/K-quant/`NVFP4` bit-exact JIT parity, FWHT Hadamard, & Inkling2 tokenizer suite
- `test_slice3.exe` — Synthetic + (`--real`) end-to-end Qwen3.5, Bonsai 27B (`PQ2_0`/`PTQ1_0`), MoE & prefix reuse suites
- `test_inkling2.exe` — End-to-end `inkling2_loop` (SWA/Full/ShortConv/loop×3/NVFP4/Q5_K/Q8_0 MoE) suite
- `test_slice4.exe` — Zero-SDK Vulkan GPU SPIR-V (`F32` + `Q8_0 P_ROWPANEL8` + chunked + benchmark) suite

---

## 3. Verifying Your Machine First

Run `probe` and `bench-hw` to inspect what `ramyainfer` sees on your PC:

```powershell
.\build\ramyainfer.exe probe
.\build\ramyainfer.exe bench-hw
```

- **`probe`** prints your CPU ISA tier, P-core / E-core count, usable RAM budget (`B_ram`), DXGI GPU VRAM (`B_vram`), Windows Large Pages privilege status, and `IoRing` capability.
- **`bench-hw`** measures real hardware ceilings on your computer: barrier wakeup latency, raw multi-core DRAM read bandwidth (GB/s), `Q8_0` GEMV streaming rate, `4P` vs `4P+4E` dynamic burst scaling, and prefill GEMM `GOP/s`.

You can also benchmark raw unbuffered `IoRing` NVMe read throughput against any large file (`>= 256 MiB`):

```powershell
.\build\ramyainfer.exe bench-io C:\path\to\large_model.gguf
```

---

## 4. Preparing Models (`.gguf` → `.packed`)

**Supported architectures:** `qwen3` (dense Qwen3), `qwen35` (Qwen3.5 Gated DeltaNet hybrids, incl. Ternary Bonsai with Prism Hadamard and MTP), `qwen3moe` (Qwen3 MoE), `qwen35moe` (Qwen3.5/3.6 hybrid DeltaNet+MoE, e.g. `Qwen3.6-35B-A3B`), `inkling2`, `inkling2_loop` (`Inkling-2-Mini`).
**Supported weight formats:** `Q8_0`, `Q4_0`, `Q4_K`, `Q5_K`, `Q6_K`, `NVFP4`, `PQ2_0`, `PTQ1_0`, `F32`/`BF16`. Other formats (e.g. `IQ*`, `Q2_K`, `Q3_K`) are not supported yet.

> `.packed` files must be created with the sidecar `pack` (not `--inplace`) for `PTQ1_0`, K-quant and mixture-of-experts models, because their panels are re-laid-out losslessly at a slightly different size. `unpack` always restores the original GGUF byte for byte.

### Inspect a GGUF, Safetensors, or `.packed` file
```powershell
.\build\ramyainfer.exe inspect models\Qwen3-0.6B-Q8_0.gguf
```

### Pack into SoA `.packed` (`P_ROWPANEL8`)
`P_ROWPANEL8` repacks 8 rows together in Structure-of-Arrays layout so CPU SIMD kernels stream contiguous cachelines with zero gather overhead:

```powershell
# Option A: Create a sibling .packed file (keeps original .gguf untouched)
.\build\ramyainfer.exe pack models\Qwen3-0.6B-Q8_0.gguf

# Option B: Pack in place on tight disk space (crash-safe journal + rollback)
.\build\ramyainfer.exe pack --inplace models\Qwen3-0.6B-Q8_0.gguf

# Unpack back to an exact byte-identical GGUF (verified by embedded SHA-256)
.\build\ramyainfer.exe unpack models\Qwen3-0.6B-Q8_0.packed restored.gguf
```

> **Format note (2026-12-01):** PQ2_0 (Ternary Bonsai) panels now use the bit-plane layout `P_ROWPANEL8_PQ2PL`. A Bonsai `.packed` created before that is rejected at load; delete it and run `pack` again (≈1 minute for the 27B).

> **Note:** If you pass a `.gguf` straight to `run` or `bench`, `ramyainfer` will automatically generate the sibling `.packed` file once and reuse it on every subsequent launch.

---

## 5. Running Inference (`run`)

```powershell
.\build\ramyainfer.exe run -m models\Qwen3-0.6B-Q8_0.packed [options]
```

### CLI Options for `run`

| Flag | Default | Description |
| :--- | :--- | :--- |
| `-m`, `--model <path>` | *(required)* | Path to `.packed` or `.gguf` model |
| `-p`, `--prompt <text>` | `"Hello"` | Prompt string to evaluate (UTF-8) |
| `-n`, `--n-predict <N>` | `128` | Maximum tokens to generate |
| `-t`, `--threads <N>` | `0` | `0` = auto hybrid P-core + standby E-core dynamic stealing *(recommended)*; `N > 0` = fixed worker count |
| `--ctx <N>` | `4096` | KV cache context capacity (capped at model max) |
| `--isa <tier>` | `auto` | Force JIT ISA tier: `auto`, `avx_vnni`, `avx2`, or `scalar` |
| `--speculate` | off | Enable lossless `SuffixDecoding` multi-token verification |
| `--temp <T>` | `0` | Sampling temperature (`0` = greedy). `qwen35` models |
| `--top-k <K>` / `--top-p <P>` / `--min-p <M>` | `40` / `0.95` / `0.05` | Candidate truncation when `--temp > 0` |
| `--seed <S>` | `0` | Sampling seed. The draw for each position depends only on `(seed, position)`, so `--speculate` output is identical to non-speculative output even when sampling |
| `--mem-mode <m>` | `auto` | `qwen35`: `ram`, `hybrid` (pin prefix, map the rest) or `stream` (IoRing double-buffered) |
| `--gpu <mode>` | `auto` | Vulkan compute prefill policy: `auto` (offload dGPUs; benchmark UMA vs CPU), `vk` (force Vulkan), `off` (pure CPU) |
| `--moe-cache-mb <N>` / `--moe-cache-slots <N>` | `0` (Auto) | Override dual-class `MoEExpertCache` budget (MiB) or exact slot count |
| `--no-moe-spec` | prefetch on | Disable async `IoRing` next-layer expert prefetch |
| `--generic` | off | Force generic `Qwen35Model` engine for dense `Q8_0` `qwen3` models |
| `--no-mtp` / `--mtp-steps <N>` | MTP on, `3` | `qwen35` models with a NextN head: disable MTP drafting or change draft depth |
| `--profile` | off | Print per-stage latency breakdown (`qkv`, `attn`, `o`, `ffn`, `lmhead`, MoE hit stats) to `stderr` |

### Example: Lossless Speculative Acceleration
When editing code, transforming JSON/tables, or summarizing provided text, turn on `--speculate`. Output tokens are guaranteed **bit-identical** to running without `--speculate`:

```powershell
.\build\ramyainfer.exe run -m models\Qwen3-0.6B-Q8_0.packed -n 128 --speculate -p "<|im_start|>user`nRefactor struct Foo keeping field names unchanged...<|im_end|>`n<|im_start|>assistant`n"
```

---

## 6. Benchmarking (`bench`)

Measure exact model load, prefill (`pp`), and decode (`tg`) speed:

```powershell
.\build\ramyainfer.exe bench -m models\Qwen3-0.6B-Q8_0.packed -p 512 -n 128 -r 3 -t 0 --profile
```

### CLI Options for `bench`

| Flag | Default | Description |
| :--- | :--- | :--- |
| `-m`, `--model <path>` | *(required)* | Path to `.packed` or `.gguf` model |
| `-p <N>` | `512` | Prompt tokens per run (`pp`) |
| `-n <N>` | `128` | Generated tokens per run (`tg`) |
| `-r <N>` | `3` | Number of timed repetitions (after 1 warmup pass) |
| `-t <N>` | `0` | Thread policy (`0` = auto P+E hybrid, `N` = fixed count) |
| `--ctx <N>` | `4096` | Allocated KV context capacity (auto-raised to `p + n + 64` if smaller) |
| `--isa <tier>` | `auto` | `auto`, `avx_vnni`, `avx2`, `scalar` |
| `--mem-mode <m>` | `auto` | `ram`, `hybrid`, or `stream` |
| `--gpu <mode>` | `auto` | `auto`, `vk`, or `off` |
| `--moe-cache-mb <N>` / `--no-moe-spec` | `0`, prefetch on | Configure MoE cache budget or disable speculative look-ahead prefetch |
| `--profile` | off | Show stage-by-stage timing averages and MoE hit/spec rates |

### Comparing Non-VNNI (`AVX2`) vs `AVX-VNNI` on the Same CPU
```powershell
.\build\ramyainfer.exe bench -m models\Qwen3-0.6B-Q8_0.packed --isa avx2 -p 512 -n 128 -r 3
.\build\ramyainfer.exe bench -m models\Qwen3-0.6B-Q8_0.packed --isa avx_vnni -p 512 -n 128 -r 3
```

---

## 7. Running the Automated Verification Suites

If `models\Qwen3-0.6B-Q8_0.gguf` (plus Bonsai / Qwen3.5 models for `--real`) are placed in `models\`:

```powershell
.\build\test_slice1.exe          # Hardware probe, 0% idle CPU, IoRing, MemoryGovernor, .packed SHA-256, 1000 crash trials
.\build\test_slice2_kernels.exe  # Tokenizer, Q8 quant, AVX-VNNI & AVX2 bit-exact GEMM/GEMV, GQA=2/4 attn, norms
.\build\test_slice2.exe          # 60-tok parity vs llama.cpp, 0.000e+00 logit invariance, SuffixDecoding, 1024 ctx
.\build\test_slice3_kernels.exe  # PQ2_0, Q4_0, Q4_K/Q5_K/Q6_K, NVFP4 JIT parity, FWHT-1024, Inkling2 tokenizer
.\build\test_slice3.exe --real   # Qwen3.5, MoE cache/routing, prefix reuse & Bonsai 27B (PQ2_0/PTQ1_0) parity
.\build\test_inkling2.exe        # Inkling2 looped SWA/Full + ShortConv + NVFP4/Q5_K/Q8_0 + MoECache parity
.\build\test_slice4.exe          # Zero-SDK Vulkan SPIR-V (F32 + Q8_0 P_ROWPANEL8 + chunked + GPU vs CPU bench)
```

---

## 8. Performance Tuning Tips on Windows

1. **Keep `-t 0` (Auto Hybrid Mode):** On Intel 12th–14th Gen / Core Ultra laptops, 4 P-cores alone cannot saturate dual-channel DDR5 fill buffers (`~52 GB/s`). `-t 0` keeps E-cores asleep at `0.000%` idle CPU between prompts while recruiting them dynamically with a P-core tail cutoff during large projections (`56–58 GB/s` DRAM streaming and hybrid `4P+4E` prefill).
2. **Plug in AC power for sustained runs:** Thin-and-light `45W` laptops throttle clocks after several seconds of heavy AVX prefill (`pp2048`) if running on battery or silent/eco thermal profiles.
3. **Optional `2 MiB` Windows Large Pages (`SeLockMemoryPrivilege`):** Standard 4 KiB arenas (`hot_4k_hard_ws_min`) work for all standard users out of the box. If you grant "Lock pages in memory" (`secpol.msc`) to your Windows account and reboot, `MemoryGovernor` automatically upgrades weight allocations to `MEM_LARGE_PAGES` (`hot_large_pages`), cutting TLB misses across large models.

---

## 9. OpenAI-compatible HTTP server (`serve`)

```powershell
.\build\ramyainfer.exe serve -m models\Qwen3.5-4B-Q4_K_M.packed --port 8080 --ctx 8192 --speculate
```

| Endpoint | Notes |
| :--- | :--- |
| `GET /health`, `GET /v1/models` | liveness and model id (`--alias` to rename) |
| `POST /v1/completions` | `prompt`, `max_tokens`, `temperature`, `top_p`, `top_k`, `min_p`, `seed`, `stop`, `stream` |
| `POST /v1/chat/completions` | `messages` (ChatML template), same sampling fields, `enable_thinking: false` (or `chat_template_kwargs.enable_thinking`) to skip Qwen thinking |

Requests are served one at a time. `stream: true` returns Server-Sent Events ending with `data: [DONE]`. With `--speculate`, outputs are identical to non-speculative decoding (also when sampling). Binds to `127.0.0.1` by default; pass `--host 0.0.0.0` only on trusted networks (there is no authentication).
