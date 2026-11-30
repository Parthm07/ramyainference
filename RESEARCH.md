# RESEARCH.md — Phase 1: Verified Model Internals, 2025–2026 Techniques, Windows Edge Cases, Physics Roofline

**Project:** Windows-first, ≤ 40B, lossless inference engine (C++20 + runtime x86-64 JIT + Vulkan/D3D12/CUDA)
**Phase:** 1 of 4 (research only, no implementation code)
**Date of research:** 30 Nov 2026
**Companion files:** `ARCHITECTURE.md` (Phase 2), `roofline.py` (re-runs every number in Section 5)

Source tags like **[S12]** point to the numbered list in Section 9. Claims marked **UNVERIFIED** could not be confirmed from a primary source and must be read from the checkpoint at load time, never hard-coded.

---

## 0. Executive summary

### 0.1 What is confirmed
1. **All named target models exist** and are public as of 30 Nov 2026: Qwen3 (0.6B–32B, 30B-A3B), Qwen3.6-35B-A3B, Qwen3.8-27B (released Aug 2026, built on the Qwen3.5 hybrid architecture) [S2–S5], Ternary Bonsai 2.5 27B (PrismML, 24 Nov 2026) [S9–S11], Inkling 2 Mini (Thinking Machines, 20 Nov 2026) [S19–S21]. **Qwen 4 27B** was only announced (22 Sep 2026); no weights, config or license are public yet [S8].
2. **My parameter count for Qwen3.8-27B, built from `config.json` alone, matches PrismML's published split exactly:** backbone 24.351 B (Prism: 24.35 B) and embedding + LM head 2.543 B (Prism: 2.54 B). So the layer formulas used in the roofline are correct.
3. **The KV footprint stated in the directive is correct:** Qwen3.8/Bonsai 27B = **64 KiB/token** (16 full-attention layers × 4 KV heads × 256 dim × K,V × BF16); Qwen3-32B = **256 KiB/token**.

### 0.2 Corrections to the directive (these change the design)

| # | Directive said | Verified fact | Design consequence |
|---|---|---|---|
| C1 | Bonsai 2.5 uses "g128 blockwise Hadamard" | **g128 is the *scale group*.** The GGUF itself self-describes the rotation: `prism.hadamard.block_size=1024`, `transform=normalized-sylvester-walsh-hadamard`, `axis=input-last-dimension`, `sign_mode=explicit`, 401 folded weight names, sign widths `[5120,6144,17408]`, 28,672 sign values, `gdn_v_grouped=true` [S62]. The transform is `R = (1/√1024) H_1024 S`; `token_embd.weight` uses the inverse (FWHT then sign flip). PrismML does not publish the block size in its prose [S10][S11]. | FWHT kernel must be **1024-point** (10 butterfly stages), not 128. 1024 FP32 = 4 KiB, so it stays in L1 but not in registers. Block size, signs and the `gdn_v_grouped` flag must be **read from GGUF metadata, never hard-coded**. For GDN `ssm_out`, permute the tiled `[hd,nk,rep]=[128,16,3]` layout to grouped `[hd,rep,nk]=[128,3,16]` before the sign flip and blockwise transform [S62]. |
| C2 | Hadamard is an "inverse rotation fused into norm" | The rotation is **folded into the stored weights offline**; the runtime must apply the **matching forward transform + sign flip to the activation before every folded matmul**, and the **inverse after the token-embedding lookup** (also in the MTP embedding path) [S16][S17]. llama.cpp builds before b11556 load the file silently and output garbage [S10][S12]. | One FWHT per distinct (activation, rotation) pair, memoised: Q/K/V share one, gate/up share one. Load-time **graph check: every folded weight must be fed through its transform**, or loading fails (same safeguard as [S16]). A known upstream bug: a fused up+gate path skipped the rotation [S17]. Our planner must forbid that fusion unless the FWHT is inside it. |
| C3 | `PTQ1_0` ≈ 5.93 GB | Confirmed and now byte-exact: **5.994 GB** for the base file (the model card rounds to 5.93 GB), **5.70 GB of weights read per decode token** (LM head included, embedding row fetched separately); GGML type id **143**, group 128, **28 bytes per block = `qs[24] + qh[2] + FP16 scale`**. The 24 `qs` bytes hold 5 base-3 trits each (120 trits); the 2 `qh` bytes hold 4 trits each (8 trits) [S67]. `PQ2_0` is type id **142** (2-bit slot per trit, 2.125 bpw) [S16][S18]. | Base-3 decode needs a different SIMD path from 2-bit codes. See decision **D3** (in-register base-3 decode vs. lossless load-time repack to 2-bit, which costs +21% bandwidth). |
| C4 | Bonsai 2.5 has "built-in MTP heads" | Confirmed for the **`*-mtp.gguf` variants only**: one extra block `blk.64` with 8 `Q4_0` matrices + norms, **239 MB on disk**; the `-mtp` file is 6.232 GB [S62]. Recommended at 3 drafts per pass on NVIDIA [S10][S11]. The *earlier* Ternary Bonsai 27B shipped a **6-layer DSpark drafter** (τ ≈ 3.7 at k = 4) [S13]. | The MTP head adds a pass over the prompt: **prefill is 9–23% slower** with drafting on (NVIDIA) [S10]. Its weights add 0.24 GB, not 0.8 GB (GGML type 2 is Q4_0, not F16). We must schedule the MTP prompt pass off the critical path (Section 3.4). |
| C5 | Inkling: "gated rank-64 cross-pass residual controller" | Confirmed, with exact maths [S19]: `h = W_down·[rms(input), rms(message)]`, `out = (1−tanh(W_forget·h))·input + tanh(W_gain·h)·message`, computed **in FP32 without FMA contraction** in the reference. There are **4 messages per core layer (q, k, v, mlp input)**. Each pass **restarts from the prelude output** ("a reset, not a recurrence") [S21]. | The merge must reproduce the reference rounding: no FMA in that kernel. |
| C6 | Inkling: standard attention with "per-pass KV" | **No RoPE.** Positions come from a learned relative-bias bank (d_rel 16, extent 1024), log scaling beyond 8192, causal short convolutions (k = 4), and sliding windows. There are **20 sliding-window layers (1024) + 4 global layers (5, 11, 17, 23)**. **48 KV caches and 48 conv-state caches** [S19][S20][S21]. | Only **8 of the 48 caches grow with context** (global layers 5, 23, and 11, 17 × 3 passes): **32 KiB/token**. The other 40 are fixed at 1024 tokens (**160 MiB total**). Long context is cheap on Inkling. |
| C7 | Inkling experts "zero precision cheats" | The checkpoint **is** NVFP4 (layers 0–19) and MXFP8 (layers 20–23) **with activation quantization in the reference** [S19][S21]. Attention, embeddings and LM head are BF16. | "Lossless vs checkpoint" here **requires** the same NVFP4/MXFP8 activation quantization. Skipping it would *deviate* from the reference. See the numerics contract in ARCHITECTURE §1. |
| C8 | Inkling: "DSpark parallel speculator" | Shipped as `mtp.safetensors`: a **3-layer block drafter, block size 8, Markov RNN head of rank 256**, reading target hidden states at **layer applications 5, 23, 41, 48** [S20][S21]. vLLM serves it with 7 speculative tokens and probabilistic draft sampling [S19]. It **requires the default 3 passes** [S19]. | This matches the DSpark design (a parallel backbone plus a light sequential head) [S23][S66]. |
| C9 | "≥ 50 TPS where hardware allows" | The physics in Section 5 shows **≥ 50 TPS is impossible on Profile A for any 27B-class model**. On Profile B it is reached directly only by Qwen3 ≤ 1.7B; Qwen3-4B Q4 and the A3B MoEs land at ~40–55 depending on draft acceptance (borderline). It is easy on Profile C for anything that fits VRAM. | Targets are stated per profile as "% of roofline", not one global TPS number. |
| C10 | MoE + speculative lookahead = big win | On bandwidth-bound hardware, **verifying n draft tokens reads the union of their experts**. For Qwen3.6-35B-A3B, n = 4 reads ~30 experts per layer instead of 8, so verification costs ~2× a normal step. Predicted gain ≈ 1.3×; **measured MTP gain on 35B-A3B was 1.20×, vs 1.76–1.84× on dense 27B** on the same machine [S31]. | Speculation depth must be **chosen per model by cost model**: shallow (n ≤ 2–4) for MoE, deep for dense/ternary. |
| C11 | Hybrid models: no special speculation note | Speculation on Gated DeltaNet requires **recurrent-state rollback**. llama.cpp keeps **a full state copy per draft position** [S28]; early MTP on Qwen3.5-27B was *net negative* because of checkpoint cost [S29]; snapshots cost ~1 GB VRAM on 27B [S30]. | We use **deferred-commit replay** (Section 3.2): no per-position snapshots, one state read + write per verify round. |
| C12 | `MEM_LARGE_PAGES` always | Large pages need **SeLockMemoryPrivilege**, which normal users do not hold. An admin must grant "Lock pages in memory" and the user must log on again [S45]. Allocation can be slow or fail on a fragmented long-running desktop [S45]. | Large pages are an **opportunistic tier**: try once at startup, never retry in a loop, and fall back to 4 KiB + working-set floor (ARCHITECTURE §4). |
| C13 | DirectStorage DMA NVMe → VRAM, bypassing RAM | DirectStorage on PC keeps **two staging buffers, one in system memory and one in an upload heap** [S44]. So data still passes through system memory; what it removes is CPU copy work and the file cache. | Plan PCIe and RAM bandwidth with this transit included. |
| C14 | Keep "recent window + high-attention sink pages" of KV in RAM, stream "cold" pages | Under **exact** attention, *every* KV page is read on *every* decode step. Attention scores do not make any page cheaper to skip, unless we drop pages, which is lossy. | Residency choice does not reduce traffic; only the *fraction* held in fast memory does. Keep the newest pages resident (they are still being written) and stream older pages sequentially, one layer-group ahead. KV spill to NVMe is written once per page in ≥ 1 MiB extents, never per token. |

### 0.3 New techniques found that go beyond the 23-item baseline
1. **Deferred-commit DeltaNet replay** for lossless speculation on hybrid models (our design; related "tape replay" proposal in llama.cpp [S28]).
2. **Batch-invariant kernels** so `speculate=ON` and `OFF` are **bit-identical**. The main cause of output differences between batch sizes is reduction-order changes, not floating-point randomness [S55].
3. **Exact-match verification with position-keyed RNG.** This gives sample-for-sample identical output with speculation on or off, even at temperature > 0 (Section 3.3).
4. **Lossless BF16 exponent coding** (DFloat11 shows BF16 exponents carry ~2.6 bits of entropy, so ~70% of the size is possible, bit-exact [S37]). This helps BF16 tensors that dominate some models: **Inkling's BF16 attention is 2.58 GB of its 5.49 GB per-token traffic (plus 0.93 GB LM head).** It is an R&D track (decision D7).
5. **Semi-autoregressive / block drafters** (DSpark [S23], DFlash [S24], PCTree trees for them [S25], ReaDy state-conditioned drafting for hybrid models [S26]), plus **SuffixDecoding** (model-free suffix trees, up to 5.3× on agentic workloads [S27]) as the N-gram/suffix cache tier.
6. **Multiplication-free ternary kernels** (masked add/sub on packed weights, FairyFuse [S35]) as a third option next to LUT (T-MAC [S33], bitnet.cpp TL [S34]) and int8-expansion + VNNI.
7. **Input-embedding table stays on NVMe.** Decode reads only one row per token (~10 KB). This frees **2.5 GB** (BF16 Qwen3.8) or **0.28 GB** (Bonsai ternary) of the 8 GB budget.

---

## 1. Verified model internals

### 1.1 Qwen3 dense family (0.6B–32B) and Qwen3-30B-A3B
Standard pre-norm decoder: GQA attention with QK-RMSNorm, RoPE, SwiGLU MLP, RMSNorm. Config values used:

| Model | hidden | layers | Q/KV heads | head dim | FFN | vocab | tied | KV/token (BF16) |
|---|---|---|---|---|---|---|---|---|
| Qwen3-0.6B | 1024 | 28 | 16/8 | 128 | 3072 | 151,936 | yes | 112 KiB |
| Qwen3-1.7B | 2048 | 28 | 16/8 | 128 | 6144 | 151,936 | yes | 112 KiB |
| Qwen3-4B | 2560 | 36 | 32/8 | 128 | 9728 | 151,936 | yes | 144 KiB |
| Qwen3-8B | 4096 | 36 | 32/8 | 128 | 12288 | 151,936 | no | 144 KiB |
| Qwen3-14B | 5120 | 40 | 40/8 | 128 | 17408 | 151,936 | no | 160 KiB |
| Qwen3-32B [S7] | 5120 | 64 | 64/8 | 128 | 25600 | 151,936 | no | 256 KiB |
| Qwen3-30B-A3B [S6] | 2048 | 48 | 32/4 | 128 | experts: 128, top-8, 768 each; no shared | 151,936 | no | 96 KiB |

*0.6B–14B values are from the published Qwen3 configs (April 2025); 32B and 30B-A3B were re-fetched for this report.* Qwen3 has **no native MTP head**. Speculation uses a same-tokenizer draft model (e.g. 0.6B → 8B/14B/32B), SuffixDecoding, or third-party EAGLE-3/DFlash heads when present.

### 1.2 Qwen3.8-27B (Qwen3.5 hybrid architecture)
Qwen3.8-27B is Apache 2.0, 262,144 native context, extensible toward 1M [S3]. It is a multimodal checkpoint (`Qwen3_5ForConditionalGeneration`): the text model is 26.89 B and the vision tower adds ~0.47 B, for 27.36 B total. This report scopes text-only inference. `config.json` [S2]:

| Field | Value |
|---|---|
| hidden_size | 5120 |
| layers | 64 = **16 × (3 × Gated DeltaNet → FFN, 1 × Gated Attention → FFN)**; full attention at 0-indexed layers 3, 7, …, 63 [S1][S2] |
| Gated DeltaNet | 16 QK heads, **48 V heads**, head dim 128 (k and v), causal conv kernel 4 |
| Gated attention | 24 Q heads, **4 KV heads**, head dim **256**, `attn_output_gate = true` (Q projection doubled to carry the gate) |
| RoPE | `partial_rotary_factor = 0.25` (64 of 256 dims), `rope_theta = 1e7` |
| FFN | SwiGLU, 17,408 |
| vocab | 248,320 (padded), untied embedding/LM head |
| MTP | `mtp_num_hidden_layers = 1` |
| dtype | BF16 |

**Derived (roofline.py):** GDN layer 115.8 M, attention layer 104.9 M, MLP 267.4 M params. Backbone 24.351 B; embedding + head 2.543 B. Decode reads **25.62 B weights/token** (backbone + LM head).

**Recurrent state per sequence (derived):** 48 GDN layers × 48 heads × 128 × 128 × FP32 = **144 MiB** + conv tails ≈ **146.8 MiB**. Plain decode reads and writes this state every token (~294 MiB of traffic, ~5% of Bonsai's weight traffic) unless kept cache-resident per head (one 128×128 FP32 head state = 64 KiB, which fits in L2).

**Gated DeltaNet maths (exact, from HF `Qwen3_5` modelling code [S63]):**
- Projections: `in_proj_qkv` `[10240,5120]`, `in_proj_z` `[6144,5120]`, `in_proj_b`/`in_proj_a` `[48,5120]`, `conv1d` `[10240,1,4]`, `A_log`/`dt_bias` `[48]`, `out_proj` `[5120,6144]`, `norm` `[128]`.
- `beta = sigmoid(b)`.
- `g = -exp(A_log.float()) * softplus(a.float() + dt_bias)` (computed in FP32).
- q/k are L2-normalized per head with `eps=1e-6`; q is then scaled by `head_dim^-0.5` (1/√128).
- **Recurrent decode:** `S ← S * exp(g)`; `kv_mem = Sᵀ k`; `delta = (v − kv_mem) * beta`; `S ← S + k ⊗ delta`; `o = Sᵀ q`.
- **Prefill:** chunkwise WY/UT form, chunk size 64 [S32], with q/key folded by cumulative decay. The chunked and recurrent paths must agree within the documented tolerance; for bit-exact verify, use the same path for accepted rows as for plain decode.
- **Output:** per-head `RMSNormGated(o, z)` first normalizes in FP32, then multiplies by `silu(z)`; `out_proj` follows. `norm.weight` is zero-centered.
- **Exactness traps:** the main RMSNorm is zero-centered, `x * (1 + weight)`, with weights initialized at zero; the full-attention output gate is `attn * sigmoid(gate)` even though `output_gate_type` says `"swish"`; `RMSNormGated` hardcodes SiLU and normalizes before gating.

**MTP path (verified in HF/vLLM [S63][S64]):** `mtp.fc` `[5120,10240]` consumes `concat([pre_fc_norm_embedding(embed(next_token)), pre_fc_norm_hidden(hidden)])`, then one full-attention decoder layer (`mtp.layers.0.*`, same shapes as a full-attention layer), `mtp.norm` (zero-centered), and the shared `lm_head`. It predicts one token, not a block.

**Critical tensor shapes (text model; 1,199 tensors in 18 shards, 55,562,855,904 bytes) [S63]:**

| Tensor | Shape | Notes |
|---|---|---|
| `model.language_model.embed_tokens.weight` | `[248320, 5120]` | BF16, untied |
| `model.language_model.layers.0.linear_attn.in_proj_qkv.weight` | `[10240, 5120]` | q/k 2048 each + v 6144 |
| `...linear_attn.in_proj_z.weight` | `[6144, 5120]` | gate for `RMSNormGated` |
| `...linear_attn.conv1d.weight` | `[10240, 1, 4]` | depthwise, k=4 |
| `...linear_attn.A_log`, `dt_bias` | `[48]` | one per value head |
| `...linear_attn.out_proj.weight` | `[5120, 6144]` | |
| `...layers.3.self_attn.q_proj.weight` | `[12288, 5120]` | 24 heads × 256 × 2 (query + gate) |
| `...self_attn.k_proj.weight`, `v_proj.weight` | `[1024, 5120]` | 4 KV heads × 256 |
| `...self_attn.o_proj.weight` | `[5120, 6144]` | |
| `lm_head.weight` | `[248320, 5120]` | BF16, untied |
| `mtp.fc.weight` | `[5120, 10240]` | MTP only |
| `mtp.layers.0.self_attn.q_proj.weight` | `[12288, 5120]` | MTP full-attention layer |

### 1.3 Ternary Bonsai 2.5 27B (PrismML)
| Item | Verified value | Source |
|---|---|---|
| Base | Qwen3.8-27B, architecture unchanged | [S9][S10][S11] |
| Parameters | 24.35 B language (64 blocks) + 2.54 B embedding/LM head + 0.47 B vision = 27.36 B | [S10][S11] |
| Weights | {−1, 0, +1}, **one FP16 scale per 128 weights**, all language weights ternary including embeddings and LM head; norms and scales higher precision | [S10][S13] |
| Rotation | Blockwise Hadamard folded into stored weights; **block 1024**, normalized Sylvester–Walsh–Hadamard, explicit ±1 signs, 401 folded weights, sign widths `[5120,6144,17408]`, 28,672 sign values, `gdn_v_grouped=1`; `token_embd` uses the inverse | [S62] |
| Packings | `PTQ1_0` **5.994 GB** base / **6.232 GB** `-mtp` (card rounds base to 5.93 GB; type 143, exact 28-byte block) · `PQ2_0` **7.253 GB** (type 142, 2-bit slots) · `Q2_0` **7.673 GB** (group 64) | [S10][S11][S16][S58][S62] |
| MTP | separate `*-mtp.gguf` files; one `blk.64` with 8 `Q4_0` matrices + norms, **239 MB on disk**; KL(on vs off) = 5.2 × 10⁻⁵ on H200 in the released runtime; our exact-match verifier (§3.3) is designed to make ON/OFF token-identical, subject to the batch-invariance proof. | [S10][S62] |
| Sampling (thinking) | temperature 1.0, top_p 0.95, top_k 20; **min_p conflict: GGUF metadata says 0.05, whitepaper recommends 0**. Surface the discrepancy and require an explicit value; do not silently choose. | [S10][S62] |

**Exact PTQ1_0 block (28 bytes per 128 weights, 1.75 raw bpw) [S67]:** `uint8 qs[24]; uint8 qh[2]; fp16 d`. The 24 `qs` bytes hold 5 base-3 digits each (120 trits) in two stages: 16 bytes for elements 0–79 with stride 16, then 8 bytes for elements 80–119 with stride 8. The 2 `qh` bytes hold 4 digits each (8 trits, stride 2). Decode: `((code * 3) >> 8) - 1`; encode: `(ternary_code * 256 + 242) / 243`, where `ternary_code = trit + 1`. This is bijective for already-ternary weights whose group scales are exactly representable in FP16; rows not divisible by 128 fall back to Q4_0/F16 in the converter. Type 143 is not yet in upstream llama.cpp; the loader needs the PTQ1_0 patch [S67].
**Base-3 decode precedent:** llama.cpp's `TQ1_0` uses the same "3⁵ = 243 < 256 → 5 trits per byte" idea and has an AVX2 path [S36]. PTQ1_0 is a distinct 28-byte block; do not reuse TQ1_0's 32-byte layout.

**Measured baselines (what we must beat):**

| Device | Decode (tok/s) | +MTP | Prefill (tok/s) | Source |
|---|---|---|---|---|
| RTX 4090 (PTQ1_0) | 111 | 204 (1.83×) | ~2,800–3,450 | [S10] |
| RTX 5090 (PTQ1_0) | 174 | 305 (1.75×); 312 with the testing kernels | ~3,850–4,200 | [S10] |
| Core Ultra laptop, SYCL iGPU (PTQ1_0) | 11.1 | 23.1–24.5 (2.1–2.2×) | 236 | [S10][S11] |
| RTX 5060 Ti 16 GB (PTQ1_0, beellama) | 42.4 | — | 171–357 | [S16] |

**Roofline check:** RTX 4090 at 90% of 1,008 GB/s over 5.70 GB/token gives **~159 tok/s** without speculation. llama.cpp reaches 111 (~70% of that ceiling). **Headroom: ~1.4× before speculation.**

### 1.4 Qwen3.6-35B-A3B (hybrid MoE) [S5]
hidden 2048; 40 layers = 10 × (3 GDN + 1 full attention); GDN 16 QK / 32 V heads × 128; attention 16 Q / **2 KV** heads × 256; **256 experts, top-8, expert FFN 512, plus one shared expert (512)**; vocab 248,320; 1 MTP layer; 262,144 context.
**Derived:** 34.66 B total (matches llama-bench's "34.66 B" for Qwen3.5-35B-A3B, which has the same architecture [S56]); per token reads 1.94 B dense + 1.01 B routed; **KV 20 KiB/token**; DeltaNet state 61.4 MiB.

### 1.5 Inkling 2 Mini (Thinking Machines) — verified config [S20], vLLM implementation notes [S19], forensics [S21]

| Field | Value |
|---|---|
| Layers | 24 physical: prelude 0–5 (×1), **core 6–17 (×3, shared weights)**, coda 18–23 (×1) → **48 layer applications** |
| hidden | 2304; attention 24 Q / 8 KV heads, head dim 128; no q/o bias |
| Attention | 20 sliding (window 1024) + 4 global (5, 11, 17, 23); relative-bias attention with sigmoid output gate (`gate_attn`) and sink; **no RoPE** (d_rel 16, rel_extent 1024, log scaling floor 8192, α 0.1); L2 clip on Q/K (≈22.63) and R (8.0), unweighted RMSNorm on V |
| Short conv | **4 per layer** (kernel 4): `k_sconv`, `v_sconv` (**dynamic** input-dependent taps via `k/v_conv_proj` on global layers 5/11/17/23), plus `attn_sconv` and `mlp_sconv`; **48 per-pass conv-state caches** [S19][S65] |
| Block attention residual | block boundaries at layers 0, 6, 12, 18 append pre-layer state to bank (≤ 4 blocks); RMS-normed dot-product queries read it — 3 rows (`Q, K, V`) before global layers 5/11/17/23 (saved as `attn_queries.{4,10,16,22}` because layer 0 omits it), 1 row elsewhere [S65] |
| Cross-pass messages | from pass 2 on: 4 messages per core layer (q, k, v, mlp) read from the previous pass's two blocks; rank-64 gated controller (formula in C5). Zeroing the gates raises PPL 6.53 → 13.29 [S21] |
| MoE | **128 experts, top-8, no shared expert, expert FFN 1152**; sigmoid router with bias, route scale 8, FP32 softcapped SwiGLU: `softcap(gate, 4.0) * sigmoid(gate) * softcap(up, 25.0)` (sigmoid sees the **raw** gate) |
| Precision | experts NVFP4 (0–19), MXFP8 (20–23); attention/embeddings BF16; modelopt NVFP4 |
| Vocab / head | 201,024 padded (200,058 real); final logit softcap 30; EOS 200006 |
| Context | `model_max_length` 1,048,576 |
| Drafter | 3 layers (2 local, 1 global), FFN 9216, **block 8**, Markov head `rnn_hidden` rank 256, taps at applications 5, 23, 41, 48 |

**Critical tensor shapes (1,244 tensors in the single checkpoint, 19,525,870,752 bytes) [S65]:**

| Tensor | Shape / dtype | Notes |
|---|---|---|
| `model.llm.embed_tokens.weight` | `[201024, 2304]` BF16 | untied |
| `model.llm.layers.0.attn.wq_du.weight` | `[3072, 2304]` BF16 | 24 heads × 128, q only |
| `...attn.gate_attn.weight` | `[3072, 2304]` BF16 | sigmoid output gate |
| `...attn.attn_sink_proj.weight` | `[24, 2304]` BF16 | per-head attention sink |
| `...attn.q_l2_clip.scale`, `rel_l2_clip.scale` | `[24, 128]`, `[24, 16]` BF16 | learned L2 clip scales |
| `...attn.wk_dv.weight`, `wv_dv.weight` | `[1024, 2304]` BF16 | 8 KV heads × 128 |
| `...attn.wo_ud.weight` | `[2304, 3072]` BF16 | |
| `...attn.wr_du.weight` | `[384, 2304]` BF16 | 24 × 16 relative-bias logits |
| `...attn.rel_logits_proj.proj` | `[16, 1024]` BF16 | distance projection |
| `...attn.k_sconv.weight`, `v_sconv.weight` | `[1024, 1, 4]` BF16 | dynamic short conv on K/V |
| `...attn_sconv.weight`, `mlp_sconv.weight` | `[2304, 1, 4]` BF16 | static short convs |
| `...controllers.{attn,k,v,mlp}.down_weight` | `[64, 4608]` BF16 | loop layers 6–17 only; rank 64 |
| `...controllers.{attn,k,v,mlp}.gain_weight`, `forget_weight` | `[2304, 64]` BF16 | loop layers 6–17 only (HF init uses FP32; checkpoint stores BF16 — read dtype from header, compute in FP32 without FMA) |
| `...mlp.gate.weight`, `mlp.gate.bias` | `[128, 2304]` BF16, `[128]` F32 | router |
| `...mlp.experts.w13_weight` (layers 0–19) | `[128, 2304, 1152]` U8 | NVFP4, two values/byte |
| `...mlp.experts.w13_weight_scale` (0–19) | `[128, 2304, 144]` F8_E4M3 | one E4M3 scale per 16 |
| `...mlp.experts.w2_weight` (0–19) | `[128, 2304, 576]` U8 | NVFP4 |
| `...mlp.experts.w2_weight_scale` (0–19) | `[128, 2304, 72]` F8_E4M3 | one E4M3 scale per 16 |
| `...mlp.experts.w13_weight` (20–23) | `[128, 2304, 2304]` F8_E4M3 | MXFP8, one byte/value |
| `...mlp.experts.w13_weight_scale` (20–23) | `[128, 2304, 72]` U8 | E8M0, one scale per 32 |
| `...mlp.experts.w2_weight` (20–23) | `[128, 2304, 1152]` F8_E4M3 | MXFP8 |
| `...mlp.experts.w2_weight_scale` (20–23) | `[128, 2304, 36]` U8 | E8M0, one scale per 32 |
| `model.llm.attn_res.attn_queries.{0..22}` | `[2304]`, or `[3,2304]` at 4/10/16/22 | F32; 3-query boundaries before each global layer |
| `model.llm.attn_res.mlp_queries.{0..23}` | `[2304]` F32 | one per layer |
| `mtp.layers.{0,1,2}.self_attn.q_proj.weight` | `[3072, 2304]` BF16 | 24 heads × 128, q only |
| `mtp.layers.{0,1,2}.self_attn.{k,v}_proj.weight` | `[1024, 2304]` BF16 | 8 KV heads × 128 |
| `mtp.layers.{0,1,2}.self_attn.{k,v}_proj_ctx.weight` | `[1024, 2304]` BF16 | context K/V taps |
| `mtp.markov_head.markov_w1.weight` | `[201024, 256]` BF16 | vocabulary-rank embedding |
| `mtp.markov_head.rnn_proj.weight`, `.bias` | `[768, 5120]`, `[768]` BF16 | gate/candidate/markov split, rank 256 |
| `mtp.markov_head.hidden_out.weight`, `.bias` | `[2304, 256]`, `[2304]` BF16 | |
| `mtp.mask_embed`, `mtp.norm.weight` | `[2304]` BF16 | block slots 1–7 share `mask_embed` |

**Derived:** expert = 3 × 2304 × 1152 = 7.96 M params; all experts = 24.46 B (matches the 24.4612 B in [S21]). Per-expert bytes: NVFP4 4.27 MiB, MXFP8 7.83 MiB. Full checkpoint 19.526 GB; text-only 18.889 GB; vision 0.637 GB.
**Decode traffic per token: 5.49 GB** = experts 1.84 + **BF16 attention (incl. `gate_attn`, `wr_du`, sink) 2.58** (re-read on each of 48 applications) + LM head 0.93 + routers & controllers 0.14.
**Loop ring buffer value:** if all 3 passes pick the same experts, unique core experts per layer = 8; if they are independent, ~22.5 (of 24 applications). This is the range of SSD savings the ring buffer can deliver on Profile A. **The real overlap is unknown and must be measured from router traces in Slice 5.**

### 1.6 Qwen 4 27B
Announced at Apsara (22 Sep 2026) as the open-weights tier. **No architecture, config, license or date published** [S8]. Qwen4-Max is listed as released on 16 Nov 2026 [S57]; no Qwen4 27B weights are listed. Design consequence: **the model graph must be data-driven from `config.json`/GGUF metadata**, with layer kinds as plug-ins (ARCHITECTURE §7).

### 1.7 Engines named in the directive
- **Strata:** real open-source MoE engine (Niko1221). Three tiers (VRAM/RAM/NVMe), dynamic expert caching, predicts experts 1–2 tokens ahead [S38]. A Transformers re-implementation of SSD expert streaming came within 6% of Strata's decode speed [S39].
- **llm.asm:** pure NASM Qwen3-0.6B engine in a ~14 KB Linux ELF, AVX2/FMA/F16C only, Q8_0. Reported **+18% to +36% over llama.cpp CPU** (126.8 tok/s at 40 threads), with 64/64 exact greedy tokens vs PyTorch FP32 [S42]. Its lesson: on tiny models, fixed per-op dispatch overhead dominates, and a shape-specialised flat program wins. Its weakness: no batched GEMM (weak prefill), Linux only, one model family.
- **Related 2026 research worth tracking:** Tideway (phase-aware tiering for MoE on consumer devices) [S41]. Kernel-managed tiering found page-cache admission gave 1.09–1.10× decode at ample capacity, while a pinned arena was 1.09–1.11× faster than the page-cache path; realistic router look-ahead advice (64.7% recall) gained only 0.3% [S40]. **Lesson for us:** look-ahead prefetch helps only with high recall. Draft-token-driven look-ahead (item 20) must be measured, not assumed.

---

## 2. Speculative decoding landscape (2025–2026)

| Method | Type | Key fact | Fit for us |
|---|---|---|---|
| Native MTP (Qwen3.5+/Bonsai 2.5) | 1-layer head, autoregressive | Bonsai 2.5: 1.5–1.8× on NVIDIA, 2.1–2.2× on SYCL iGPU [S10] | Default for Qwen3.8/Bonsai |
| EAGLE-3 | AR draft head trained with training-time test | Baseline that newer methods beat [S23][S24] | Use if a head exists |
| DFlash (ICML 2026) | Block-diffusion drafter, one pass per block | Up to 6.1× on Qwen3-8B, ~2.5× over EAGLE-3 [S24] | Good for compute-rich GPU; draft cost ~flat in block size |
| DSpark (DeepSeek, Jul 2026) | Parallel backbone + light sequential (Markov/RNN) head + confidence-scheduled verification | Fixes "suffix decay" of pure parallel drafters [S23] | Inkling's drafter; confidence scheduler is useful on bandwidth-bound CPU |
| PCTree | Tree decoding for semi-AR drafters | Avoids losing the rest of a block on an early miss [S25] | Tree verification on GPU |
| ReaDy | Drafter reads the **recurrent state** of hybrid linear-attention models | Beats DSpark on Qwen3.8-27B on B200 [S26] | Later research track for Qwen3.8/Bonsai |
| SuffixDecoding | Model-free suffix trees over prompt + history | Up to 5.3× on agentic workloads; adaptive depth [S27] | Our N-gram/suffix tier (item 19), zero model cost |

**Tree vs chain on CPU:** a tree of m nodes costs m verification rows. On a bandwidth-bound CPU, rows are almost free for dense models up to the point where compute takes over (n ≈ 4–8 for 27B on 8 P-cores; Section 5.6). For MoE, every extra row may pull new experts. So trees are a **GPU / dense-model** feature, and CPU-MoE uses short chains.

---

## 3. Design research findings

### 3.1 Why speculation helps dense models but barely helps MoE on bandwidth-bound hardware
See roofline Section 5.6. For Qwen3.6-35B-A3B, n = 4 verification touches ~30.5 unique experts per layer (independent-routing upper bound), so a verify step costs **1.96×** a normal step. With per-token acceptance α = 0.75 the gain is **1.39×** at best. For the dense 27B the same α gives **2.49×**. Measured on Strix Halo: dense Qwen3.6-27B MTP n = 3: 1.84×; Qwen3.6-35B-A3B MTP n = 2: 1.20× [S31]. **The model agrees with measurement.**

### 3.2 Lossless speculation on Gated DeltaNet: deferred-commit replay (our design)
Problem: after verifying n draft tokens, only the first m are accepted. The recurrent state must equal the state after exactly m tokens.
- **llama.cpp today:** widens the cache to (1 + n) full state planes, one copy per draft position [S28] → n × 144 MiB for 27B. Measured to make MTP a net loss early on [S29]; ~1 GB VRAM on 27B [S30].
- **Our method:**
  1. During verify, each head's state S₀ (64 KiB) is loaded into L1/L2. The n tokens are run through it **in scratch**, producing outputs; **S₀ in memory is not written.** The per-token inputs `(k, v, α, β)` are kept: ≈ 24 KiB per token per layer for 27B, ~1.2 MiB per token in total.
  2. After acceptance (m accepted + 1 bonus token), the next verify round starts by **re-applying those m+1 known-good updates to S₀ in registers** before processing new drafts. Only then is the state written back, **once per round**.
  3. Conv tails (k = 4) are kept as a 3 + n ring per layer.
- **Cost:** one state read + one write per round, the same as a single plain decode step. Extra compute is (m+1) rank-1 updates per head (~2·d_k·d_v flops), which is negligible. **Memory: no snapshot planes.**
- Full-attention KV of rejected tokens: truncate the block table (O(1)).
- A llama.cpp PR proposes a similar "tape replay" [S28]. Our version fuses the replay into the next verify, which avoids the extra state pass.

### 3.3 Bit-exact `speculate=ON` vs `OFF` (directive hard gate)
Two separate problems:
1. **Numerical:** a batched verify of n rows must give each row the **same bits** as a single-row decode. Main cause of differences: kernels change their reduction split with batch size [S55]. **Rule:** every kernel that touches a token's row (GEMM/GEMV, attention, RMSNorm, softmax, GDN update) uses a **reduction order that does not depend on n**. Example: the K-dimension split is fixed per (layer shape, ISA), never derived from batch size or thread count; split-K attention partitions over keys are fixed by block index, not by thread count. Cost: slightly less peak performance on prefill [S55]. Prefill kernels may use a different, faster order because prefill is not compared row-by-row with decode. **But the first decode token after prefill must come from the decode kernel family** so that greedy parity holds.
2. **Sampling:** standard speculative rejection sampling keeps the *distribution* but produces *different samples* from non-speculative sampling with the same seed. To get identical samples:
   - The RNG draw is keyed by `(seed, absolute position)`: `u_pos = Philox(seed, pos)`.
   - Non-speculative mode samples `t_pos = InvCDF(p_target(·|prefix), u_pos)` after the configured temperature/top-k/top-p/min-p transforms.
   - **Exact-match verify:** compute the same `t_pos` from the verified logits and accept the draft only if it equals `t_pos`. The first mismatch position takes `t_pos` as its bonus token.
   - Result: output is **token-for-token identical** to non-speculative decoding at any temperature. The cost is lower acceptance than rejection sampling at high temperature (acceptance probability becomes p_target(draft) instead of min(1, p/q)). At temperature 0 the two coincide.
   - A `rejection` mode (higher τ, distribution-exact but not sample-identical) is offered as an explicit opt-in. Decision **D2**.

### 3.4 MTP prompt pass
Bonsai's MTP head needs its own pass over the prompt: prefill is 9–23% slower with drafting on [S10]. The MTP layer needs hidden states of the last layer, so it cannot run in parallel with the trunk for the same chunk. It **can** run on chunk *i* while the trunk processes chunk *i+1*: a one-layer pipeline lag on a different core group, or on the iGPU. Expected prefill overhead on our engine: < 5% (to be measured).

### 3.5 Ternary kernel options (Bonsai) — three families
| Family | How | Strength | Weakness |
|---|---|---|---|
| int8 expansion + VNNI | Decode trits to int8 {−1, 0, 1} in registers, `vpdpbusd`/`vpdpbssd` with int8 activations | Fastest prefill; one code path for PTQ1_0/PQ2_0/Q2_0 | Needs 8-bit activation quantization (see numerics contract) |
| LUT (T-MAC [S33], bitnet.cpp TL [S34]) | Precompute partial sums of activation groups; index by weight pattern (`vpshufb` / `vpermi2b`) | Few ops per weight on decode | Base-3 PTQ1_0 doesn't map to bit-plane tables; tables cost L1 and must be rebuilt per activation vector |
| Multiplication-free masked add/sub (FairyFuse [S35]) | Add/subtract activations by weight sign masks | Works with **FP32 activations** (exact path); no tables | ~1 add per weight per lane; on 4-P-core laptops decode may become compute-bound |

A 2025 study found that 2-bit bitnet.cpp inference was **slower than state-of-the-art 4-bit inference on CPUs** in their tests [S58b]. So the real gains come from layout + prefetch + fusion, not just from the format. **Plan:** JIT all three families, let the startup auto-tuner pick per (layer shape, ISA, mode).

### 3.6 NVFP4 / MXFP8 on CPU (Inkling)
E2M1 values ×2 are the integers {0, 1, 2, 3, 4, 6, 8, 12}. A 16-entry `vpshufb` table maps FP4 codes to int8 exactly. If the reference quantizes activations to NVFP4 too, each 16-element block dot product is an **exact small-integer sum**; multiplying by the product of two E4M3 scales is exact in FP32 (8-bit mantissas). The only rounding is FP32 accumulation across blocks, which is controlled by the batch-invariance rule. `vpdpbssd` (AVX-VNNI-INT8, signed × signed) avoids the u8 offset trick where available; otherwise use the bias-corrected `vpdpbusd`.

### 3.7 Lossless compression of BF16 tensors
DFloat11: Huffman-coded BF16 exponents, ~70% of the size, bit-identical outputs, with a GPU decode kernel [S37]. On a bandwidth-bound decode this converts directly to speed **if decode runs at memory speed**. Huffman is slow on CPU SIMD. **Our proposal (R&D, decision D7):** a fixed-length **4-bit exponent code + escape list** per 4 KiB tile, decoded by a 16-entry `vpshufb`/`vpermb` table. Size: 12 bits/weight (75%) when > 99.9% of exponents fall in the top-15 codebook, with escapes patched after decode. **Must be validated** by measuring exponent histograms per tensor in Slice 2. Targets: Inkling attention/LM head (3.51 GB/token of BF16, or 3.65 GB/token incl. routers+gates), Qwen3 BF16 checkpoints, BF16 KV pages (exponent spread of KV is unmeasured; do not promise).

### 3.8 Draft-driven expert prefetch (item 20) — reality check
Kernel-tiering research found that realistic router look-ahead (64.7% recall) gives **~0.3%**, and perfect one-layer advice ~5% [S40]. The HF/Strata streaming work saw benefit from reading **one guessed expert per layer only while the SSD would otherwise be idle** [S39]. **Design rule:** prefetch is strictly lower priority than demand reads, bounded by an idle-bandwidth budget, and admitted to cache **only if used** [S39]. The gain is measured in Slice 5, not assumed.

---

## 4. Windows low-level research

| Topic | Finding | Engine rule |
|---|---|---|
| **IoRing** | Available since Windows build 22000 (`CreateIoRing`, `BuildIoRingReadFile`, registered buffers/handles, `IsIoRingOpSupported`) [S43]. **Write and flush ops were added in Windows 11 22H2** (`BuildIoRingWriteFile`, `BuildIoRingFlushFile`) [S43b]. Capabilities and queue sizes come from `QueryIoRingCapabilities` [S43]. | Probe version and ops at startup; fall back to overlapped `ReadFile` + IOCP on older builds. Snapshot writes use IoRing write when supported. |
| **Unbuffered I/O** | `FILE_FLAG_NO_BUFFERING` avoids the cache manager (and Standby-list pollution); it requires sector-aligned offsets, sizes and buffer addresses. | All `.packed` tensors and KV pages are 4 KiB-aligned (2 MiB for large-page arenas). Buffers come from page-aligned arenas. |
| **DirectStorage** | 1.3 added `EnqueueRequests` with D3D12 fence sync; 1.4 (preview, Mar 2026) adds Zstd CPU/GPU decompression [S44]. Destinations: system memory or D3D12 buffers; internally staging buffers in system memory and upload heaps; buffered IO is incompatible with BypassIO [S44]. | Use for GPU tiers (expert/KV pages to VRAM). Keep weights uncompressed (or our lossless format) because GDeflate/Zstd gain little on quantized weights. *Measure* RAM transit. |
| **CUDA interop** | CUDA can import D3D12/Vulkan memory via `cudaImportExternalMemory` using shared NT handles [S50]. | DirectStorage writes into a shared D3D12 buffer; CUDA maps it; sync via shared fence (external semaphore). |
| **Large pages** | Need SeLockMemoryPrivilege via policy; non-pageable; must be physically contiguous; allocation may be slow or fail on fragmented memory; "avoid repeated large-page allocations" [S45]. | Try once at startup for the hot arena; on failure use 4 KiB pages + `SetProcessWorkingSetSizeEx` hard minimum + `VirtualLock` for small hot sets. **Never retry in a loop.** |
| **Memory pressure** | `CreateMemoryResourceNotification` (Low/High) is system-wide; between the two states the app should hold steady [S46]. Old New Thing notes it reports system-wide memory, not job limits [S46]. | The governor waits on both handles plus a 250 ms poll of `GlobalMemoryStatusEx`/`GetPerformanceInfo` (commit charge). |
| **Hybrid CPUs** | `GetSystemCpuSetInformation` gives `EfficiencyClass`, parked flags, etc.; `SetThreadSelectedCpuSets` pins threads [S47]. EcoQoS via `SetThreadInformation(ThreadPowerThrottling)`: "longer battery life, reduced heat and fan noise" for non-foreground work [S47]. | Compute pool on the highest efficiency class; I/O and snapshot threads on E-cores with EcoQoS; Eco profile caps the compute pool. |
| **VRAM budget** | `IDXGIAdapter3::QueryVideoMemoryInfo` returns Budget/CurrentUsage; budget changes can be signalled to an event; over-budget apps may be frozen intermittently [S48]. | The GPU budget = min(DXGI Budget, total VRAM − DWM reserve). Re-plan on the budget-change event. |
| **NVIDIA sysmem fallback** | Since driver 536.40, CUDA allocations that overflow VRAM **silently spill to shared system memory** ("5–10× slowdown, no error") unless the user sets *Prefer No Sysmem Fallback* [S49]. Under WDDM, `cudaMalloc` goes through the OS memory manager, which may relocate data [S49]. | Never allocate past the DXGI budget. Detect spill: compare `CurrentUsage` vs dedicated VRAM and NVML; time a probe kernel; warn the user. |
| **ISA landscape** | Intel client CPUs since Alder Lake have AVX-VNNI (256-bit) but **no AVX-512**. **Nova Lake (Core Ultra Series 4) brings AVX10.2 / AVX-512 on P- and E-cores** [S51]. AMD Zen 4/5 have AVX-512; Zen 5 desktop (Ryzen 9000) executes it at full 512-bit width [S51]. AMX is server-only today. | JIT tiers: AVX2 → AVX-VNNI (± VNNI-INT8) → AVX-512 VNNI/VBMI → AVX10.2. AMX path is optional. |
| **UMA iGPU bandwidth** | Panther Lake: LPDDR5X up to 9600 MT/s on the 12-Xe3 parts (153.6 GB/s theoretical on 128-bit) [S52]. Strix Halo: 256-bit LPDDR5X-8000, ~215 of 256 GB/s measured [S53]. Typical dual-channel DDR5-5600: 89.6 GB/s theoretical, **~65 GB/s practical** [S54]. | CPU and iGPU **share** this bandwidth. Co-execution on the *same* bandwidth-bound decode step brings nothing; split by phase (iGPU prefill, CPU decode) or by bound (compute-heavy vs bandwidth-heavy ops). |

---

## 5. Physics roofline and resource matrix

All numbers come from `roofline.py` (attached). **Rooflines are ceilings, not promises.** Assumptions:

| Profile | RAM bandwidth (achievable) | NVMe (large-block read) | Engine RAM budget | GPU |
|---|---|---|---|---|
| **A-low** | 35 GB/s (single-channel DDR5-5600) | 3.2 GB/s (Gen3/DRAM-less Gen4) | 4.25 GB | iGPU only |
| **A-typ** | 65 GB/s (dual-channel DDR5-5600/LPDDR5-6400) | 6.0 GB/s (Gen4) | 4.25 GB | iGPU only |
| **B** | 65 GB/s | 6.0 GB/s | 25 GB | none |
| **C-4060** | 65 GB/s | 6.0 GB/s | 25 GB | 272 GB/s × 0.88, 6.7 GB usable |
| **C-4090** | 65 GB/s | 6.0 GB/s | 25 GB | 1,008 GB/s × 0.90, 22.7 GB usable |
| **C-5090** | 65 GB/s | 6.0 GB/s | 25 GB | 1,792 GB/s × 0.90, 30.7 GB usable |

VRAM "usable" = total − 1.0 GB DWM/desktop reserve − ~0.3 GB context. The 4.25 GB budget on 8 GB PCs follows the directive: Windows uses ~3.0–4.5 GB, and ≥ 1.0–1.5 GB headroom is reserved.

### 5.1 Bytes read per decoded token (weights only)
| Model / format | GB/token |
|---|---|
| Qwen3-0.6B Q8_0 | 0.63 |
| Qwen3-4B Q4_K_M / Q8_0 | 2.44 / 4.27 |
| Qwen3-8B Q4_K_M | 4.59 |
| Qwen3-14B Q4_K_M | 8.48 |
| Qwen3-32B Q4_K_M / BF16 | 19.39 / 63.97 |
| **Ternary Bonsai 2.5 27B PTQ1_0 / PQ2_0** | **5.70 / 6.90** |
| Qwen3.8-27B Q4_K_M / FP8 / BF16 | 15.53 / 26.42 / 51.24 |
| Qwen3.6-35B-A3B Q4_K_M / Q8_0 / BF16 | 1.79 / 3.13 / 5.89 |
| Qwen3-30B-A3B Q4_K_M / Q8_0 / BF16 | 1.84 / 3.23 / 6.08 |
| **Inkling 2 Mini (native NVFP4/MXFP8 + BF16)** | **5.49** (experts 1.84, attention 2.58, LM head 0.93, routers+gates 0.14) |

### 5.2 Decode roofline, batch 1, no speculation, ~4K context (tok/s)
Includes KV reads and 2 × DeltaNet state traffic for 27B hybrids. † = part of the weights streams from NVMe every token.

| Model (GB/token) | A-low | A-typ | B | C-4060 | C-4090 | C-5090 |
|---|---|---|---|---|---|---|
| Qwen3-0.6B Q8_0 (0.63) | 55 | 103 | 103 | 378 | 1,433 | 2,547 |
| Qwen3-4B Q4_K_M (2.44) | 14 | 27 | 27 | 98 | 372 | 661 |
| Qwen3-4B Q8_0 (4.27) | 8.1† | 15† | 15 | 56 | 212 | 377 |
| Qwen3-8B Q4_K_M (4.59) | 7.1† | 13† | 14 | 52 | 198 | 352 |
| **Bonsai 2.5 27B PTQ1_0 (5.70)** | **1.6†** | **3.0†** | **10** | **38** | **144** | **257** |
| Qwen3.8-27B Q4_K_M (15.53) | 0.27† | 0.51† | 4.0 | 5.8 | 56 | 100 |
| Qwen3.8-27B FP8 (26.42) | 0.14† | 0.26† | 2.2† | 2.9 | 11 | 60 |
| Qwen3.8-27B BF16 (51.24) | 0.07† | 0.13† | 0.22† | 0.30† | 1.4† | 2.9 |
| Qwen3-32B Q4_K_M (19.39) | 0.21† | 0.40† | 3.4 | 4.5 | 47 | 83 |

Cross-check: a dense 32B at ~19 GB/token on DDR5-5600 was measured at **3.54 tok/s** with llama.cpp [S54]; our roofline gives 3.4.

### 5.2a Profile A residency check (Bonsai 2.5 27B, corrected MTP size)
The base `PTQ1_0` file is **5.994 GB** (tensor payload **5.983 GB**) and the `-mtp` file is **6.232 GB**, so the weights alone exceed the **4.25 GB** engine budget on an 8 GB Windows PC. Profile A therefore runs Bonsai as a **windowed streaming model**, not a resident model:

| Item | Bytes |
|---|---:|
| Base weights (decode set, LM head included) | 5.705 GB |
| MTP block `blk.64` (8 × Q4_0 + norms) | 0.239 GB |
| KV at 4K (64 KiB/token) | 0.268 GB |
| GDN recurrent state + conv tails | 0.154 GB |
| **Total working set at 4K** | **6.366 GB** |
| Engine budget | 4.250 GB |
| **Streamed per round at 4K** | **≈ 2.1–2.2 GB** |

At 32K the KV alone is 2.15 GB. Giving it a 1 GiB RAM window and streaming the rest still costs ≈1.1 GB of KV plus ≈2.9 GB of weights (≈4.0 GB total) per token, so both policies land in the same ~1.5–2 tok/s band. The earlier ~0.8 GB MTP estimate overstated the short-context deficit by ≈0.56 GB; the corrected deficit is ~2.1 GB, and **short-context Bonsai on Profile A is viable at ~3 tok/s raw / ~6–8 tok/s with MTP**, not "does not fit". Long context remains NVMe-bound, as Section 5.5 shows.

### 5.3 MoE on Profile A (8 GB) with a RAM expert cache (Q4_K_M)
Dense part pinned; input-embedding table left on NVMe; 0.6 GB reserved for KV window, state and staging.

| Model [profile] | dense GB/token | routed GB/token | expert cache | hit 40% | hit 60% | hit 80% |
|---|---|---|---|---|---|---|
| Qwen3.6-35B-A3B [A-low] | 1.18 | 0.61 | 2.5 GB | 8.7 | 13 | 18 |
| Qwen3.6-35B-A3B [A-typ] | 1.18 | 0.61 | 2.5 GB | 16 | 25 | 34 |
| Qwen3-30B-A3B [A-low] | 0.75 | 1.10 | 2.9 GB | 4.9 | 7.3 | 15 |
| Qwen3-30B-A3B [A-typ] | 0.75 | 1.10 | 2.9 GB | 9.1 | 14 | 27 |

The expert cache holds ~13–15% of all experts. Real hit rates must be measured from router traces (Slice 5).

### 5.4 Inkling 2 Mini decode
Resident non-expert set (attention + routers + controllers + LM head, BF16): **2.29 GB**; all experts: **15.67 GB**.

| Profile | Placement | tok/s roofline |
|---|---|---|
| A-low | 1.4 GB RAM expert cache (9%) + NVMe; hit 40–80% | 5.8–6.2 |
| A-typ | same | 11 |
| B | everything in RAM | 12 |
| C-4060 | dense set + 28% of experts in VRAM, CPU runs cold experts (≈62% of expert traffic on GPU, assumed) | 32 |
| C-4090 | all in VRAM | 165 |
| C-5090 | all in VRAM | 294 |

### 5.5 Context memory (lossless BF16 KV)
| Context | Qwen3.8/Bonsai 27B (64 KiB/tok) | Qwen3-32B (256 KiB/tok) | Qwen3.6-35B-A3B (20 KiB/tok) | Inkling 2 Mini (32 KiB/tok + 160 MiB) |
|---|---|---|---|---|
| 8K | 0.50 GiB | 2.00 GiB | 0.16 GiB | 0.41 GiB |
| 32K | 2.00 GiB | 8.00 GiB | 0.62 GiB | 1.16 GiB |
| 128K | 8.00 GiB | 32.0 GiB | 2.50 GiB | 4.16 GiB |
| 256K | 16.0 GiB | 64.0 GiB | 5.00 GiB | 8.16 GiB |
| 1M | 64.0 GiB | 256 GiB | 20.0 GiB | 32.2 GiB |

**Exact attention must read every cached key/value for every new token.** So long context costs decode speed in direct proportion. Bonsai 2.5 27B PTQ1_0, KV read per token:

| Context | KV GiB/token | Profile A (1 GiB KV window in RAM, rest NVMe) | Profile B (RAM) | RTX 4090 |
|---|---|---|---|---|
| 32K | 2.00 | 1.6 tok/s | 8.3 | 116 |
| 128K | 8.00 | 0.58 | 4.5 | 63 |
| 262K | 16.00 | 0.32 | 2.8 | does not fit → hybrid |
| 1M | 64.00 | 0.09 | 0.12 | does not fit → hybrid |

**Plain conclusion:** "any context" on 8 GB is achievable **without loss and without crashes**, but at 1M tokens a decode step must stream 64 GiB, so it runs at ~0.1 tok/s on any consumer machine. Speculation divides this cost by τ, because one verify reads the KV once for n query rows (GQA already shares each KV read across 6 query heads on Qwen3.8).

### 5.6 Speculation economics (bandwidth-bound)
τ = (1 − αⁿ)/(1 − α) accepted tokens per verify of n rows.

| Model | n | unique experts/layer | verify cost | gain α=0.60 | α=0.75 | α=0.85 |
|---|---|---|---|---|---|---|
| Qwen3.6-35B-A3B | 2 | 15.8 | 1.33× | 1.20× | 1.31× | 1.39× |
| Qwen3.6-35B-A3B | 4 | 30.5 | 1.96× | 1.11× | 1.39× | 1.62× |
| Qwen3.6-35B-A3B | 8 | 57.4 | 3.11× | 0.79× | 1.16× | 1.56× |
| Qwen3-30B-A3B | 2 | 15.5 | 1.56× | 1.03× | 1.12× | 1.19× |
| Qwen3-30B-A3B | 4 | 29.1 | 2.57× | 0.85× | 1.06× | 1.24× |
| Dense 27B / Bonsai (CPU) | 2 | – | ≈1.05× | 1.52× | 1.67× | 1.76× |
| Dense 27B / Bonsai (CPU) | 4 | – | ≈1.10× | 1.98× | 2.49× | 2.90× |
| Dense 27B / Bonsai (CPU) | 8 | – | ≈1.30× | 1.89× | 2.77× | 3.73× |

The MoE union figures are *upper bounds* (independent routing). Real routing is correlated across neighbouring tokens, so real costs are lower. **Measure** this in Slice 5.

### 5.7 Prefill (compute) roofline, dense 27B
INT8 ops per token ≈ 2 × 25.6 B = 51 G. Peak rates are **assumptions** from public port counts and must be replaced by the startup micro-benchmark:
- 8 P-core Intel desktop, AVX-VNNI 256-bit: ~4.6 TOPS peak → **~54 tok/s** at 60% efficiency.
- 16-core Zen 5 desktop, AVX-512 VNNI: ~20 TOPS → **~240 tok/s**.
- 4P + 4E laptop: ~2.9 TOPS → **~34 tok/s**.
- Measured anchor: Core Ultra laptop iGPU via SYCL, Bonsai 27B, **236 tok/s** prefill [S10]. So on 8 GB laptops **the iGPU is the prefill engine**, as the directive expects.

### 5.8 Warm-context resume (snapshot restore vs recompute), Qwen3.8/Bonsai 27B
| Prefix | KV + DeltaNet state | restore @ 6 GB/s | recompute @ 60 tok/s (CPU) | recompute @ 3,000 tok/s (RTX 4090) |
|---|---|---|---|---|
| 8K | 0.64 GiB | 0.12 s | 137 s | 2.7 s |
| 32K | 2.14 GiB | 0.38 s | 546 s | 10.9 s |
| 128K | 8.14 GiB | 1.46 s | 2,185 s | 43.7 s |

Persistent prefix snapshots are the **largest single TTFT win** on CPU-only machines (two to three orders of magnitude).

### 5.9 SSD wear from snapshots (writes only; reads cause negligible wear)
- 10 GB/day → 3.6 TB/year → 0.6% of a 600 TBW drive per year.
- 40 GB/day → 14.6 TB/year → 2.4%/year.
- 100 GB/day → 36.5 TB/year → 6.1%/year.
Content addressing (no rewrite of identical prefixes) and the quota keep real usage at the low end. **Zero per-token writes** is a hard rule.

### 5.10 Realistic targets per profile (engine at ~90% of roofline, lossless speculation where it pays)

| Model | A-typ (8 GB) | B (32 GB CPU) | C-4090 | Current llama.cpp reference |
|---|---|---|---|---|
| Qwen3-0.6B Q8_0 | ~90 | ~90 | 1,000+ (launch-bound: needs megakernel) | llm.asm beats llama.cpp CPU by 18–36% [S42] |
| Qwen3-4B Q4_K_M (+0.6B draft or suffix cache) | ~35–55 | ~35–55 | 500+ | — |
| **Bonsai 2.5 27B PTQ1_0** | **~6–8** (MTP; NVMe-bound, 4K context) | **~24–26** (MTP, ≤8K context) | **~300–350** (MTP, 4K context) | 4090: 111 → 204 w/ MTP [S10] |
| Qwen3.8-27B Q4_K_M | ~1 | ~9 (MTP) | ~120 (MTP) | — |
| Qwen3.6-35B-A3B Q4_K_M | ~20–30 | ~40–45 | ~250–400 (fits 24 GB tightly; launch-latency bound) | 3.5-35B-A3B on RTX 5090: ~214 [S59] |
| Inkling 2 Mini | ~10 | ~11–22 (DSpark gain on CPU unmeasured) | ~150–300 | vLLM GB200 data only [S19] |

Method: 0.9 × roofline × measured-or-modelled speculation gain (dense: n = 4, α = 0.75 → 2.49×; MoE: n = 2, α = 0.75 → 1.31×). MoE on a dGPU at batch 1 is limited by kernel-launch latency of many small expert GEMVs, not by bandwidth, so its target sits well below the bandwidth roofline. The measured Bonsai MTP gain on an RTX 4090 is lower (111 → 204 = 1.84×); the table's 300–350 is a 90%-roofline *target* for our verifier, not a measured result.

**Where ≥ 50 TPS is physically possible:** Qwen3 ≤ 1.7B on A-typ and B directly; Qwen3-4B Q4 and A3B MoE Q4 on B only with high acceptance (borderline, ~40–55); every model that fits VRAM on C-4090/5090; **Bonsai on a premium 16–32 GB UMA laptop** (LPDDR5X-9600 at ~120 GB/s achievable → ~20 tok/s raw → ~45–50 with MTP; borderline). **Not possible:** any 27B-class model on Profile A, or dense 27B Q4+ on Profile B.

---

## 6. Competitive notes (what each competitor optimises)
- **llama.cpp (+ PrismML fork):** broadest format support; CPU path with Q8 activation requantization; recent MTP, hybrid rollback via full state planes [S28]; Bonsai Hadamard runtime since b11556 [S10]. Gaps we exploit: rollback cost, generic (not shape-specialised) dispatch, mmap page-cache thrash when experts don't fit RAM [S39], no persistent DeltaNet snapshots, no budget governor.
- **Strata:** MoE tiering + speculation on a consumer GPU [S38]. Gaps: GPU-centric; no CPU-only 8 GB story; ternary/looped support not documented.
- **vLLM / ExLlamaV2:** datacenter/GPU-first; vLLM had day-0 Inkling support with per-pass caches and fused controller kernels [S19]. Comparison must run in each engine's supported environment; this will be documented per benchmark.

---

## 7. Risks and open questions

| Risk | Impact | Mitigation |
|---|---|---|
| Bonsai Hadamard block size/signs only community-verified | Garbage output | Read from GGUF; differential test vs PrismML fork CPU (`-dev none`) and llama.cpp b11556+ |
| PTQ1_0 exact byte layout (PR #29672) not yet read | Loader bug | Verify against reference dequant on 10⁶ random blocks before kernel work |
| Inkling relative-bias attention + block residual reads are unusual | Kernel complexity | Port from the reference code; vLLM states MoE is bitwise-equal given the same inputs, attention within backend noise [S19] |
| Batch-invariant kernels cost speed | Lower prefill peak | Invariance needed only on the decode/verify family; prefill keeps fast orders |
| Exact-match verify lowers τ at high temperature | Smaller speedup | Offer `rejection` mode as an opt-in (D2) |
| Large pages unavailable for most users | More TLB misses | 4 KiB fallback; 2 MiB only where privilege is granted; measure loss (expected small for streaming GEMV) |
| iGPU and CPU share DRAM bandwidth | Co-execution may give nothing on decode | Split by phase, not by layer, on bandwidth-bound steps |
| 1M context on consumer hardware | ~0.1 tok/s | State this to users; offer opt-in KV quantization *only* as an explicitly labelled lossy mode |

---

## 8. Decisions requested before Phase 3 (D1–D7 here; D8–D9 in ARCHITECTURE.md §19)

- **D1 — Numerics contract.** Default activation handling per format: (a) *format-reference* (reproduce each checkpoint's reference numerics: NVFP4 activation quantization for Inkling; llama.cpp-style 8-bit activation blocks for GGUF integer types; BF16/FP32 for BF16 checkpoints), or (b) *exact-activation everywhere* (FP32 activations for all weight types; slower prefill). **Recommended: (a) as default, with (b) as `--numerics=exact`, both gated by differential tests.**
- **D2 — Speculative verify mode default:** `exact-match` (bit-identical to non-speculative at any temperature) vs `rejection` (higher τ, distribution-exact). **Recommended: exact-match by default.**
- **D3 — PTQ1_0 handling:** keep base-3 (1.75 bpw, decode in registers) vs lossless load-time repack to 2-bit slots (+21% bytes, simpler kernels). **Recommended: keep base-3 for decode-bound tiers; auto-tuner may choose 2-bit for VRAM tiers.**
- **D4 — Large pages:** offer an optional one-time elevated helper that grants "Lock pages in memory" (requires re-login), or never request elevation. **Recommended: optional, off by default.**
- **D5 — GPU backend order:** Vulkan first (iGPU + all dGPUs), CUDA second (NVIDIA peak), D3D12 for DirectStorage + interop only. **Recommended as stated.**
- **D6 — KV default:** BF16 (lossless) with quantized KV only as an explicitly labelled opt-in. **Recommended as stated.**
- **D7 — Lossless exponent coding of BF16 tensors:** fund as an R&D track in Slice 2 (measure histograms first). **Recommended.**
- **D8–D9:** snapshot quota/write cap (`20 GB` default, daily write cap optional off) and product name/paths (`winfer` placeholder); see `ARCHITECTURE.md §19`.

---

## 9. Sources
- [S1] Qwen3.5-27B model card — https://huggingface.co/unsloth/Qwen3.5-27B ; layout mirror https://huggingface.co/EQUITY-14/Qwen3.5-27B
- [S2] Qwen3.8-27B config.json — https://huggingface.co/Qwen/Qwen3.8-27B/raw/main/config.json
- [S3] LM Studio Qwen3.8-27B — https://lmstudio.ai/models/qwen3.8 ; https://lmstudio.ai/models/qwen/qwen3.8-27b
- [S4] Alibaba Cloud Model Studio qwen3.8-27b — https://www.alibabacloud.com/help/en/model-studio/qwen3-8-27b
- [S5] Qwen3.6-35B-A3B config.json — https://huggingface.co/Qwen/Qwen3.6-35B-A3B/raw/main/config.json
- [S6] Qwen3-30B-A3B config.json — https://huggingface.co/Qwen/Qwen3-30B-A3B/raw/main/config.json
- [S7] Qwen3-32B config.json — https://huggingface.co/Qwen/Qwen3-32B/raw/main/config.json
- [S8] Qwen 4 27B status — https://www.yottalabs.ai/post/qwen-4-27b-release-date-specs-hardware-what-is-known-2026
- [S9] PrismML: Ternary Bonsai 2.5 27B announcement — https://prismml.com/news/bonsai-2-5-27b
- [S10] HF card: prism-ml/Ternary-Bonsai-2.5-27B-GGUF — https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF
- [S11] PrismML docs: Bonsai 2.5 27B — https://docs.prismml.com/models/bonsai-2-5-27b
- [S12] PrismML docs: formats — https://docs.prismml.com/download/formats.md
- [S13] HF card: prism-ml/Ternary-Bonsai-27B-gguf (v1, DSpark drafter) — https://huggingface.co/prism-ml/Ternary-Bonsai-27B-gguf
- [S14] llama.cpp PR #29600 (Prism Hadamard runtime; 1024-wide blocks comment) — https://github.com/ggml-org/llama.cpp/pull/29600
- [S15] spark-pulse-engine PR #11 (block 1024, fixed ±1 signs) — https://github.com/kharkevich-engineering-lab/spark-pulse-engine/pull/11
- [S16] beellama.cpp PR #169 (types 142/143, base-3 packing, MTP numbers) — https://github.com/Anbeeld/beellama.cpp/pull/169
- [S17] ik_llama.cpp PR #2691 (fused up+gate Hadamard bug) — https://github.com/ikawrakow/ik_llama.cpp/pull/2691
- [S18] llama.cpp issue #29058 — https://github.com/ggml-org/llama.cpp/issues/29058
- [S19] vLLM blog: Inkling 2 Mini day-0 — https://vllm.ai/blog/2026-11-20-inkling2-mini
- [S20] Inkling 2 Mini config.json — https://huggingface.co/thinkingmachines/Inkling-2-Mini/raw/main/config.json
- [S21] inkling2-loop-forensics — https://github.com/sky-is-green/inkling2-loop-forensics
- [S22] MarkTechPost / VentureBeat on Inkling 2 Mini — https://www.marktechpost.com/2026/11/21/thinking-machines-inkling-2-mini-looped-transformer/
- [S23] DSpark (arXiv 2607.05147) — https://arxiv.org/pdf/2607.05147
- [S24] DFlash (arXiv 2602.06036, ICML 2026) — https://arxiv.org/abs/2602.06036
- [S25] PCTree (arXiv 2608.02123) — https://arxiv.org/pdf/2608.02123
- [S26] ReaDy (arXiv 2610.20503) — https://arxiv.org/pdf/2610.20503
- [S27] SuffixDecoding (arXiv 2411.04975, NeurIPS 2025) — https://arxiv.org/abs/2411.04975
- [S28] llama.cpp PR #29763 (tape replay; full state planes today) — https://github.com/ggml-org/llama.cpp/pull/29763
- [S29] Qwen3.5-27B MTP in llama.cpp (net negative from checkpoints) — https://github.com/NodeNestor/qwen3.5-27b-mtp-llamacpp
- [S30] llama.cpp PR #29618 (--cpu-mtp; ~1 GB snapshots) — https://github.com/ggml-org/llama.cpp/pull/29618
- [S31] Strix Halo MTP measurements — https://slb350.github.io/strix-benchmarks/
- [S32] Gated Delta Networks (ICLR 2025, arXiv 2412.06464) — https://arxiv.org/abs/2412.06464
- [S33] T-MAC (arXiv 2407.00088) — https://arxiv.org/abs/2407.00088
- [S34] Bitnet.cpp (arXiv 2502.11880) — https://arxiv.org/abs/2502.11880
- [S35] FairyFuse (arXiv 2604.20913) — https://arxiv.org/html/2604.20913
- [S36] llama.cpp PR #8151 (TQ1_0/TQ2_0) — https://github.com/ggml-org/llama.cpp/pull/8151
- [S37] DFloat11 (arXiv 2504.11651, NeurIPS 2025) — https://arxiv.org/abs/2504.11651
- [S38] Strata — https://stratallm.org/ ; deep dive https://note.com/hokuto_tech/n/n49959666c631
- [S39] HF blog: MoE expert streaming — https://huggingface.co/blog/moe-expert-streaming
- [S40] Kernel-managed tiering for MoE (arXiv 2608.12103) — https://arxiv.org/abs/2608.12103
- [S41] Tideway (arXiv 2611.14848) — https://arxiv.org/pdf/2611.14848
- [S42] llm.asm — https://github.com/robang74/llm.asm ; https://github.com/alesha-pro/llm.asm
- [S43] ioringapi.h — https://learn.microsoft.com/en-us/windows/win32/api/ioringapi/ ; [S43b] One Year to I/O Ring — https://windows-internals.com/one-year-to-i-o-ring-what-changed/
- [S44] DirectStorage 1.3 — https://devblogs.microsoft.com/directx/directstorage-1-3-is-now-available ; 1.4 — https://devblogs.microsoft.com/directx/?p=13133 ; Developer guidance — https://github.com/microsoft/DirectStorage/blob/main/Docs/DeveloperGuidance.md ; BypassIO note — https://devblogs.microsoft.com/directx/?p=7803
- [S45] Large-page support — https://learn.microsoft.com/en-us/windows/win32/memory/large-page-support ; Old New Thing — https://devblogs.microsoft.com/oldnewthing/20110128-00/?p=11643
- [S46] CreateMemoryResourceNotification — https://learn.microsoft.com/en-us/windows/win32/api/memoryapi/nf-memoryapi-creatememoryresourcenotification ; Old New Thing (2025) — https://devblogs.microsoft.com/oldnewthing/20251229-00/?p=111927
- [S47] CPU Sets — https://learn.microsoft.com/en-us/windows/win32/procthread/cpu-sets ; SetThreadInformation / EcoQoS — https://learn.microsoft.com/windows/win32/api/processthreadsapi/nf-processthreadsapi-setthreadinformation
- [S48] QueryVideoMemoryInfo — https://learn.microsoft.com/en-us/windows/win32/api/dxgi1_4/nf-dxgi1_4-idxgiadapter3-queryvideomemoryinfo ; DXGI 1.4 budget — https://msdn.microsoft.com/en-us/windows/desktop/mt427784
- [S49] NVIDIA sysmem fallback — https://runaihome.com/blog/shared-gpu-memory-slow-local-ai-sysmem-fallback-fix-2026/ ; https://forums.developer.nvidia.com/t/cudamalloc-with-sysmem-fallback/347791
- [S50] CUDA external resource interop — https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__EXTRES__INTEROP.html
- [S51] Nova Lake AVX-512/AVX10.2 — https://www.techpowerup.com/350572/ ; https://phoronix.com/news/Nova-Lake-Does-AVX10.2-APX
- [S52] Panther Lake memory configs — https://www.pcworld.com/article/2928765/panther-lake-unveiled-a-deep-dive-into-intels-next-gen-laptop-cpu.html ; bandwidth table — https://community.frame.work/t/slow-llm-performance-on-framework-13-pro-358h/84361
- [S53] Strix Halo ~215/256 GB/s — https://community.frame.work/t/amd-strix-halo-ryzen-ai-max-395-gpu-llm-performance-tests/72521
- [S54] DDR5-5600 ~65 GB/s, dense 32B 3.54 tok/s — https://github.com/ggml-org/llama.cpp/issues/19480
- [S55] Defeating Nondeterminism in LLM Inference (Thinking Machines) — https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/
- [S56] Qwen3.5-35B-A3B llama-bench (34.66 B params) — https://community.amperecomputing.com/t/qwen3-5-35b-a3b-benchmarks-on-ampereone/3336
- [S57] Qwen (Wikipedia, release timeline) — https://en.wikipedia.org/wiki/Qwen
- [S58] Bonsai 2 27B (1.76 bpw) — https://prismml.com/news/bonsai-2-27b ; [S58b] CPU 2-bit vs 4-bit study (arXiv 2508.06753) — https://arxiv.org/pdf/2508.06753v1
- [S59] Qwen3.6-35B-A3B on RTX 5090 (Qwen3.5-35B-A3B at 214 t/s) — https://zenn.dev/toki_mwc/articles/rtx5090-qwen36-35b-a3b-llmacpp-bench?locale=en
- [S60] Bonsai 2.5 MTP head stored as `blk.64.nextn` — https://huggingface.co/nakakennnn/Ternary-Bonsai-2.5-27B-vllm
- [S61] Tandem (arXiv 2610.26660): llama.cpp server saves hybrid state at user-message boundaries and near prompt end (~50 MiB per checkpoint on the model studied) — https://arxiv.org/pdf/2610.26660
- [S62] Bonsai 2.5 GGUF metadata (`prism.hadamard.*`, `gdn_v_grouped`, `blk.64` tensor types/sizes), 866-tensor inventory — https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF
- [S63] Qwen3.8-27B checkpoint (`config.json`, 18-shard safetensors index, tensor headers) and HF `Qwen3_5` reference modelling code — https://huggingface.co/Qwen/Qwen3.8-27B ; https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_5/modeling_qwen3_5.py
- [S64] vLLM Qwen3.5 MTP implementation — https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/qwen3_5_mtp.py
- [S65] Inkling 2 Mini checkpoint header (`model-00001-of-00001.safetensors`, `mtp.safetensors`) — https://huggingface.co/thinkingmachines/Inkling-2-Mini
- [S66] llama.cpp DSpark/DSpark-block implementation (`src/models/dspark.cpp`, `dflash.cpp`, PR #32218) — https://github.com/ggml-org/llama.cpp/pull/32218
- [S67] llama.cpp PTQ1_0 format and CPU kernel, PR #29672; CUDA kernel PR #29676 — https://github.com/ggml-org/llama.cpp/pull/29672 ; https://github.com/ggml-org/llama.cpp/pull/29676
- Kitguru on Zen 5 full-width AVX-512 (part of [S51]) — https://www.kitguru.net/?p=708832
