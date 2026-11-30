#!/usr/bin/env python3
"""Physics roofline for the Windows-first <=40B inference engine (Phase 1).

Every number printed here is derived from model config values (fetched from
Hugging Face / model cards, see RESEARCH.md section 1) and from hardware
assumptions stated in HW below. Nothing is measured; these are upper bounds
(rooflines) and planning targets, not benchmark claims.
"""
from dataclasses import dataclass, field
from math import inf

GB = 1e9
GiB = 1024**3
MiB = 1024**2
KiB = 1024

# ---------------------------------------------------------------- formats
# bits per weight including block scales
BPW = {
    "BF16": 16.0,
    "FP8": 8.0 + 32 / 128,          # E4M3 + one fp32 scale per 128 (block FP8)
    "Q8_0": 8.5,                    # llama.cpp: 32 int8 + fp16 scale
    "Q4_K_M": 4.85,                 # observed average of Q4_K/Q6_K mix (Qwen3.8-27B Q4_K_M = 16.10 GB)
    "PTQ1_0": 1.75,                 # 128 trits: qs[24] + qh[2] + fp16 scale = 28 B / 128
    "PQ2_0": 2.125,                 # 128 x 2-bit + fp16 scale
    "NVFP4": 4.5,                   # E2M1 + E4M3 scale per 16
    "MXFP8": 8.25,                  # E4M3 + E8M0 scale per 32
}

# Exact Bonsai 2.5 accounting from the 866-tensor GGUF inventory
# (research_sources/bonsai_mtp_tensors.json).  The config-based estimate above
# ignores the 456 FP32 tensors that stay unquantized, so use these byte counts
# for every Bonsai row instead of params * BPW.
BONSAI_PTQ1_FILE   = 5_993_834_848      # base PTQ1_0 GGUF, file bytes
BONSAI_PTQ1_TENSORS= 5_982_713_856      # tensor data, bytes
BONSAI_PTQ1_DECODE = 5_704_596_576      # all tensors - token_embd + one 1,120 B row
BONSAI_PQ2_DECODE  = 6_904_709_367      # same tensor map at 2.125 bpw; PQ2_0 file 7.253 GB
BONSAI_MTP_BYTES   =   238_984_096      # blk.64 (8 x Q4_0 + norms), 6.232 GB -mtp file

def bonsai_decode_bytes(fmt):
    return BONSAI_PTQ1_DECODE if fmt == "PTQ1_0" else BONSAI_PQ2_DECODE

def gbytes(params, fmt):
    return params * BPW[fmt] / 8


# ---------------------------------------------------------------- models
@dataclass
class Dense:
    name: str
    h: int; L: int; q: int; kv: int; hd: int; ff: int; V: int; tied: bool
    def per_layer_attn(self):
        return self.h * self.q * self.hd + 2 * self.h * self.kv * self.hd + self.q * self.hd * self.h
    def per_layer_mlp(self):
        return 3 * self.h * self.ff
    def backbone(self):
        return self.L * (self.per_layer_attn() + self.per_layer_mlp())
    def embed(self):
        return self.V * self.h
    def total(self):
        return self.backbone() + self.embed() * (1 if self.tied else 2)
    def read_per_token(self):           # weights touched per decode token
        return self.backbone() + self.embed()   # LM head read fully; embedding = 1 row
    def kv_bytes_per_token(self, eb=2):
        return self.L * 2 * self.kv * self.hd * eb
    def recurrent_state_bytes(self):
        return 0


@dataclass
class Hybrid:   # Qwen3.5/3.6/3.8 dense hybrid (Gated DeltaNet + gated full attention)
    name: str
    h: int; L: int; full_every: int
    lk: int; lv: int; dk: int; dv: int; conv: int
    q: int; kv: int; hd: int; gate: bool
    ff: int; V: int; tied: bool
    def n_full(self): return self.L // self.full_every
    def n_lin(self): return self.L - self.n_full()
    def gdn_layer(self):
        qkvz = self.h * (2 * self.lk * self.dk + 2 * self.lv * self.dv)
        ba = self.h * 2 * self.lv
        out = self.lv * self.dv * self.h
        return qkvz + ba + out
    def attn_layer(self):
        qo = self.h * self.q * self.hd * (2 if self.gate else 1)
        return qo + 2 * self.h * self.kv * self.hd + self.q * self.hd * self.h
    def mlp_layer(self):
        return 3 * self.h * self.ff
    def backbone(self):
        return self.n_lin() * self.gdn_layer() + self.n_full() * self.attn_layer() + self.L * self.mlp_layer()
    def embed(self): return self.V * self.h
    def total(self): return self.backbone() + self.embed() * (1 if self.tied else 2)
    def read_per_token(self): return self.backbone() + self.embed()
    def kv_bytes_per_token(self, eb=2):
        return self.n_full() * 2 * self.kv * self.hd * eb
    def recurrent_state_bytes(self):
        s = self.n_lin() * self.lv * self.dk * self.dv * 4          # fp32 state
        conv_ch = 2 * self.lk * self.dk + self.lv * self.dv
        c = self.n_lin() * conv_ch * (self.conv - 1) * 2             # bf16 conv tail
        return s + c


@dataclass
class HybridMoE(Hybrid):
    E: int = 0; topk: int = 0; eff: int = 0; shared_ff: int = 0
    def mlp_layer(self):   # not used directly
        return 0
    def expert(self): return 3 * self.h * self.eff
    def shared(self): return 3 * self.h * self.shared_ff
    def router(self): return self.h * self.E
    def dense_part(self):
        return (self.n_lin() * self.gdn_layer() + self.n_full() * self.attn_layer()
                + self.L * (self.shared() + self.router()))
    def experts_total(self): return self.L * self.E * self.expert()
    def total(self): return self.dense_part() + self.experts_total() + 2 * self.embed()
    def active_routed(self): return self.L * self.topk * self.expert()
    def read_per_token_dense(self): return self.dense_part() + self.embed()


@dataclass
class MoE(Dense):
    E: int = 0; topk: int = 0; eff: int = 0
    def expert(self): return 3 * self.h * self.eff
    def dense_part(self): return self.L * (self.per_layer_attn() + self.h * self.E)
    def experts_total(self): return self.L * self.E * self.expert()
    def total(self): return self.dense_part() + self.experts_total() + 2 * self.embed()
    def active_routed(self): return self.L * self.topk * self.expert()
    def read_per_token_dense(self): return self.dense_part() + self.embed()


qwen3 = [
    Dense("Qwen3-0.6B", 1024, 28, 16, 8, 128, 3072, 151936, True),
    Dense("Qwen3-1.7B", 2048, 28, 16, 8, 128, 6144, 151936, True),
    Dense("Qwen3-4B",   2560, 36, 32, 8, 128, 9728, 151936, True),
    Dense("Qwen3-8B",   4096, 36, 32, 8, 128, 12288, 151936, False),
    Dense("Qwen3-14B",  5120, 40, 40, 8, 128, 17408, 151936, False),
    Dense("Qwen3-32B",  5120, 64, 64, 8, 128, 25600, 151936, False),
]
q38 = Hybrid("Qwen3.8-27B", 5120, 64, 4, 16, 48, 128, 128, 4, 24, 4, 256, True, 17408, 248320, False)
q36moe = HybridMoE("Qwen3.6-35B-A3B", 2048, 40, 4, 16, 32, 128, 128, 4, 16, 2, 256, True, 0, 248320, False,
                   E=256, topk=8, eff=512, shared_ff=512)
q3moe = MoE("Qwen3-30B-A3B", 2048, 48, 32, 4, 128, 0, 151936, False, E=128, topk=8, eff=768)


# ---------------------------------------------------------------- Inkling 2 Mini
class Inkling:
    h = 2304; L = 24; q = 24; kv = 8; hd = 128; E = 128; topk = 8; eff = 1152
    V = 201024; window = 1024; d_rel = 16; gate_rank = 64
    prelude = range(0, 6); core = range(6, 18); coda = range(18, 24); passes = 3
    global_layers = {5, 11, 17, 23}
    def expert(self): return 3 * self.h * self.eff
    def attn(self):
        # wq_du + gate_attn + wk_dv + wv_dv + wo_ud + wr_du + attn_sink_proj
        return (self.h * self.q * self.hd * 2
                + 2 * self.h * self.kv * self.hd
                + self.q * self.hd * self.h
                + self.h * (self.q * self.d_rel)
                + self.h * self.q)
    def router(self): return self.h * self.E
    def core_controllers_bytes(self):
        # 12 core layers x 4 controllers (q, k, v, mlp), BF16 checkpoint weights
        per_ctrl = self.gate_rank * (2 * self.h) + 2 * (self.h * self.gate_rank)
        return len(self.core) * 4 * per_ctrl * 2
    def applications(self):
        apps = []
        for l in self.prelude: apps.append(l)
        for _ in range(self.passes):
            for l in self.core: apps.append(l)
        for l in self.coda: apps.append(l)
        return apps
    def expert_fmt(self, l): return "NVFP4" if l <= 19 else "MXFP8"
    def decode_bytes(self, expert_reuse_across_passes=False):
        apps = self.applications()
        b_exp = sum(self.topk * gbytes(self.expert(), self.expert_fmt(l)) for l in apps)
        b_att = len(apps) * self.attn() * 2
        b_head = self.V * self.h * 2
        b_gates = len(apps) * self.router() * 2 + (self.passes - 1) * self.core_controllers_bytes()
        return b_exp, b_att, b_head, b_gates
    def kv_caches(self):
        g = s = 0
        for l in self.applications():
            if l in self.global_layers: g += 1
            else: s += 1
        return g, s
    def kv_bytes_per_token_global(self):
        g, _ = self.kv_caches()
        return g * 2 * self.kv * self.hd * 2
    def kv_fixed_sliding(self):
        _, s = self.kv_caches()
        return s * self.window * 2 * self.kv * self.hd * 2

ink = Inkling()


# ---------------------------------------------------------------- hardware
@dataclass
class HW:
    name: str
    dram_bw: float          # achievable GB/s (CPU read)
    ssd_bw: float           # achievable GB/s, large-block reads
    budget: float           # bytes of RAM the engine may hold (weights+KV+buffers)
    gpu_bw: float = 0.0     # achievable GB/s VRAM
    vram_budget: float = 0.0
    pcie_bw: float = 0.0

profiles = [
    HW("A-low  (8GB, 1ch DDR5-5600, Gen3-class SSD)", 35, 3.2, 4.25 * GB),
    HW("A-typ  (8GB, 2ch DDR5-5600/LPDDR5-6400, Gen4)", 65, 6.0, 4.25 * GB),
    HW("B      (32GB 2ch DDR5-5600, no dGPU)", 65, 6.0, 25.0 * GB),
    HW("C-4060 (32GB + RTX 4060 8GB)", 65, 6.0, 25.0 * GB, 272 * 0.88, 6.7 * GB, 13),
    HW("C-4090 (32GB + RTX 4090 24GB)", 65, 6.0, 25.0 * GB, 1008 * 0.90, 22.7 * GB, 25),
    HW("C-5090 (32GB + RTX 5090 32GB)", 65, 6.0, 25.0 * GB, 1792 * 0.90, 30.7 * GB, 50),
]


def decode_tps_dense(read_bytes, hw: HW, resident_bytes_ram_cap=None):
    """Bandwidth roofline for batch-1 decode with tiered placement.
    Placement: GPU VRAM first (if any), then RAM, remainder streamed from SSD.
    Tiers run concurrently (pipelined); SSD reads also cost a DRAM write+read."""
    rem = read_bytes
    t_gpu = t_ram = t_ssd = 0.0
    if hw.gpu_bw:
        g = min(rem, hw.vram_budget)
        t_gpu = g / (hw.gpu_bw * GB)
        rem -= g
    r = min(rem, hw.budget if resident_bytes_ram_cap is None else resident_bytes_ram_cap)
    rem -= r
    t_ram = (r + 2 * rem) / (hw.dram_bw * GB)
    t_ssd = rem / (hw.ssd_bw * GB)
    # GPU and CPU work on different layers in sequence for one token -> times add
    # for the GPU/CPU split; SSD streaming overlaps with CPU compute.
    t = t_gpu + max(t_ram, t_ssd)
    return 1 / t, dict(gpu=t_gpu, ram=t_ram, ssd=t_ssd, spill=rem)


def fmt_tps(x):
    if x >= 100: return f"{x:,.0f}"
    if x >= 10: return f"{x:.0f}"
    if x >= 1: return f"{x:.1f}"
    return f"{x:.2f}"


def main():
    out = []
    P = out.append

    P("## A. Parameter accounting (derived from config.json)\n")
    P("| Model | total params | read/token (decode) | KV per token (BF16) | recurrent state |")
    P("|---|---|---|---|---|")
    for m in qwen3:
        P(f"| {m.name} | {m.total()/1e9:.2f} B | {m.read_per_token()/1e9:.2f} B | "
          f"{m.kv_bytes_per_token()/KiB:.0f} KiB | – |")
    P(f"| {q38.name} | {q38.total()/1e9:.2f} B (backbone {q38.backbone()/1e9:.2f} B) | "
      f"{q38.read_per_token()/1e9:.2f} B | {q38.kv_bytes_per_token()/KiB:.0f} KiB | "
      f"{q38.recurrent_state_bytes()/MiB:.1f} MiB |")
    P(f"| {q36moe.name} | {q36moe.total()/1e9:.2f} B | dense {q36moe.read_per_token_dense()/1e9:.2f} B + routed "
      f"{q36moe.active_routed()/1e9:.2f} B | {q36moe.kv_bytes_per_token()/KiB:.0f} KiB | "
      f"{q36moe.recurrent_state_bytes()/MiB:.1f} MiB |")
    P(f"| {q3moe.name} | {q3moe.total()/1e9:.2f} B | dense {q3moe.read_per_token_dense()/1e9:.2f} B + routed "
      f"{q3moe.active_routed()/1e9:.2f} B | {q3moe.kv_bytes_per_token()/KiB:.0f} KiB | – |")
    g, s = ink.kv_caches()
    P(f"| Inkling 2 Mini (text) | experts {24*128*ink.expert()/1e9:.2f} B + attn {24*ink.attn()/1e9:.3f} B + "
      f"emb/head {2*ink.V*ink.h/1e9:.2f} B | {len(ink.applications())} layer applications | "
      f"{ink.kv_bytes_per_token_global()/KiB:.0f} KiB global ({g} caches) + {ink.kv_fixed_sliding()/MiB:.0f} MiB "
      f"fixed sliding ({s} caches × 1024) | conv states (small) |")
    P("")

    P("### Qwen3.8-27B cross-check against Prism's published split\n")
    P(f"- backbone computed: {q38.backbone()/1e9:.3f} B (Prism card: 24.35 B)")
    P(f"- embedding + LM head computed: {2*q38.embed()/1e9:.3f} B (Prism card: 2.54 B)")
    P(f"- GDN layer {q38.gdn_layer()/1e6:.1f} M, attention layer {q38.attn_layer()/1e6:.1f} M, MLP {q38.mlp_layer()/1e6:.1f} M")
    P(f"- PTQ1_0 exact: file {BONSAI_PTQ1_FILE/GB:.2f} GB, tensor data {BONSAI_PTQ1_TENSORS/GB:.3f} GB, "
      f"decode read {BONSAI_PTQ1_DECODE/GB:.3f} GB (embedding row only)")
    P(f"- MTP block 64: {BONSAI_MTP_BYTES/GB:.3f} GB (8 Q4_0 matrices + norms); -mtp file 6.232 GB")
    P("")

    # ---- bytes per decode token by format
    P("## B. Bytes that must be read per decoded token (weights only, batch 1)\n")
    P("| Model / format | GB per token |")
    P("|---|---|")
    rows = []
    for m in qwen3:
        for f in ("BF16", "Q8_0", "Q4_K_M"):
            rows.append((f"{m.name} {f}", gbytes(m.read_per_token(), f)))
    for f in ("BF16", "FP8", "Q8_0", "Q4_K_M", "PQ2_0", "PTQ1_0"):
        if f in ("PQ2_0", "PTQ1_0"):
            rows.append((f"Ternary Bonsai 2.5 27B {f}", bonsai_decode_bytes(f)))
        else:
            rows.append((f"Qwen3.8-27B {f}", gbytes(q38.read_per_token(), f)))
    for f in ("BF16", "Q8_0", "Q4_K_M"):
        rows.append((f"Qwen3.6-35B-A3B {f}", gbytes(q36moe.read_per_token_dense() + q36moe.active_routed(), f)))
        rows.append((f"Qwen3-30B-A3B {f}", gbytes(q3moe.read_per_token_dense() + q3moe.active_routed(), f)))
    be, ba, bh, bg = ink.decode_bytes()
    rows.append(("Inkling 2 Mini (native NVFP4/MXFP8 experts, BF16 attn+head)", be + ba + bh + bg))
    for lbl, b in rows:
        P(f"| {lbl} | {b/GB:.2f} |")
    P(f"\nInkling split: experts {be/GB:.2f} GB, attention {ba/GB:.2f} GB, LM head {bh/GB:.2f} GB, routers+gates {bg/GB:.2f} GB.\n")

    # ---- decode roofline matrix
    P("## C. Decode roofline (tok/s, batch 1, no speculation, ctx ≈ 4K)\n")
    cases = [
        ("Qwen3-0.6B Q8_0", gbytes(qwen3[0].read_per_token(), "Q8_0")),
        ("Qwen3-4B Q8_0", gbytes(qwen3[2].read_per_token(), "Q8_0")),
        ("Qwen3-4B Q4_K_M", gbytes(qwen3[2].read_per_token(), "Q4_K_M")),
        ("Qwen3-8B Q4_K_M", gbytes(qwen3[3].read_per_token(), "Q4_K_M")),
        ("Bonsai 2.5 27B PTQ1_0", BONSAI_PTQ1_DECODE),
        ("Qwen3.8-27B Q4_K_M", gbytes(q38.read_per_token(), "Q4_K_M")),
        ("Qwen3.8-27B FP8", gbytes(q38.read_per_token(), "FP8")),
        ("Qwen3.8-27B BF16", gbytes(q38.read_per_token(), "BF16")),
        ("Qwen3-32B Q4_K_M", gbytes(qwen3[5].read_per_token(), "Q4_K_M")),
    ]
    hdr = "| Model | " + " | ".join(p.name.split("(")[0].strip() for p in profiles) + " |"
    P(hdr)
    P("|---|" + "---|" * len(profiles))
    for lbl, b in cases:
        # add KV for 4K context + DeltaNet state traffic where relevant
        extra = 0
        if "27B" in lbl or "Bonsai" in lbl:
            extra = q38.kv_bytes_per_token() * 4096 + 2 * q38.recurrent_state_bytes()
        cells = []
        for hw in profiles:
            tps, d = decode_tps_dense(b + extra, hw)
            mark = "†" if d["spill"] > 0 else ""
            cells.append(fmt_tps(tps) + mark)
        P(f"| {lbl} ({b/GB:.2f} GB) | " + " | ".join(cells) + " |")
    P("\n† = part of the weights must stream from NVMe every token on that profile.\n")

    # ---- MoE decode with expert cache on Profile A
    P("## D. MoE decode on Profile A (8 GB) with a RAM expert cache\n")
    P("Model: dense part pinned in RAM; experts cached LRU in the remaining budget; misses streamed.")
    P("hit-rate is the free variable (published traces put realistic LRU hit-rates for 10–25% cache "
      "fractions roughly in the 40–75% range; we show the spread).\n")
    P("| Model (Q4_K_M) | dense GB/token | routed GB/token | budget left for experts | hit 40% | hit 60% | hit 80% |")
    P("|---|---|---|---|---|---|---|")
    for m in (q36moe, q3moe):
        d = gbytes(m.read_per_token_dense(), "Q4_K_M")
        r = gbytes(m.active_routed(), "Q4_K_M")
        for hw in profiles[:2]:
            # input-embedding table is NOT kept in RAM (1 row fetched per token from NVMe);
            # 0.6 GB reserved for KV window, DeltaNet state, activations, I/O staging
            left = hw.budget - d - 0.6 * GB
            cells = []
            for hit in (0.4, 0.6, 0.8):
                miss = r * (1 - hit)
                t_ram = (d + r * hit + 2 * miss) / (hw.dram_bw * GB)
                t_ssd = miss / (hw.ssd_bw * GB)
                cells.append(fmt_tps(1 / max(t_ram, t_ssd)))
            P(f"| {m.name} [{hw.name.split('(')[0].strip()}] | {d/GB:.2f} | {r/GB:.2f} | {left/GB:.1f} GB | " + " | ".join(cells) + " |")
    P("")

    # ---- Inkling
    P("## E. Inkling 2 Mini decode\n")
    tot = be + ba + bh + bg
    exp_bytes_nvfp4 = gbytes(ink.expert(), "NVFP4")
    exp_bytes_mx = gbytes(ink.expert(), "MXFP8")
    resident_dense = (ink.L * ink.attn() * 2 + ink.L * ink.router() * 2
                      + ink.V * ink.h * 2 + ink.core_controllers_bytes())   # attn+gates+rel+sink+routers+controllers+LM head, BF16
    experts_all = 20 * 128 * exp_bytes_nvfp4 + 4 * 128 * exp_bytes_mx
    P(f"Resident non-expert set (attention + routers + controllers + LM head, BF16): {resident_dense/GB:.2f} GB; "
      f"all experts: {experts_all/GB:.2f} GB.\n")
    P("| Profile | where experts live | expert hit-rate | roofline tok/s |")
    P("|---|---|---|---|")
    for hw in profiles:
        if hw.gpu_bw and hw.vram_budget > resident_dense + experts_all:
            P(f"| {hw.name} | all in VRAM | 100% | {fmt_tps(hw.gpu_bw*GB/tot)} |")
            continue
        if hw.budget > resident_dense + experts_all + 0.6 * GB and not hw.gpu_bw:
            P(f"| {hw.name} | all in RAM | 100% | {fmt_tps(hw.dram_bw*GB/tot)} |")
            continue
        if hw.gpu_bw:
            # dense set + hottest experts in VRAM, rest of experts in RAM (fits in 25 GB)
            vram_exp = max(0.0, hw.vram_budget - resident_dense)
            frac = min(1.0, vram_exp / experts_all)
            hot = min(1.0, frac * 2.2)   # skewed popularity: assumed hit share ≈ 2.2× capacity share (capped)
            t = (ba + bh + bg + be * hot) / (hw.gpu_bw * GB) + be * (1 - hot) / (hw.dram_bw * GB)
            P(f"| {hw.name} | {frac*100:.0f}% of experts in VRAM, rest in RAM (CPU computes cold experts) | "
              f"≈{hot*100:.0f}% of expert traffic on GPU (assumed) | {fmt_tps(1/t)} |")
            continue
        left = hw.budget - resident_dense - 0.6 * GB
        for hit in (0.4, 0.6, 0.8):
            uniq = be / 3 * (1 + 0.5)            # midpoint of 1x..~2.8x unique expert bytes across passes
            miss = uniq * (1 - hit)
            t_ram = (tot + miss) / (hw.dram_bw * GB)
            t_ssd = miss / (hw.ssd_bw * GB)
            P(f"| {hw.name} | {left/GB:.1f} GB RAM expert cache ({left/experts_all*100:.0f}% of experts) + NVMe | "
              f"{hit*100:.0f}% | {fmt_tps(1/max(t_ram, t_ssd))} |")
    P(f"\nPer-expert size: NVFP4 {exp_bytes_nvfp4/MiB:.2f} MiB, MXFP8 {gbytes(ink.expert(),'MXFP8')/MiB:.2f} MiB.")
    for overlap, lbl in ((1.0, "passes pick identical experts"), (0.0, "passes pick independent experts")):
        uniq_core = 8 if overlap == 1.0 else 128 * (1 - (1 - 8 / 128) ** 3)
        P(f"- unique core experts per layer per token if {lbl}: {uniq_core:.1f} (vs 24 expert applications)")
    P("")

    # ---- speculation physics
    P("## F. Speculative verification cost: dense vs MoE (bandwidth-bound regime)\n")
    P("Verifying n = k+1 tokens reads dense weights once, but MoE layers read the *union* of experts "
      "chosen by the n tokens. Upper bound with independent routing: E·(1−(1−topk/E)^n).\n")
    P("Expected tokens per verify for a chain of k = n−1 drafts with per-token acceptance α: "
      "τ = (1−αⁿ)/(1−α) (includes the bonus token). Speedup = τ / verify-cost.\n")
    P("| Model | n verified | unique experts/layer | verify cost vs 1 token | speedup α=0.60 | α=0.75 | α=0.85 |")
    P("|---|---|---|---|---|---|---|")
    tau = lambda a, n: (1 - a ** n) / (1 - a)
    for m in (q36moe, q3moe):
        dense = m.read_per_token_dense()
        routed1 = m.active_routed()
        for n in (2, 4, 8):
            u = m.E * (1 - (1 - m.topk / m.E) ** n)
            cost = (dense + routed1 * u / m.topk) / (dense + routed1)
            P(f"| {m.name} | {n} | {u:.1f} | {cost:.2f}× | " +
              " | ".join(f"{tau(a, n)/cost:.2f}×" for a in (0.6, 0.75, 0.85)) + " |")
    for n, cost in ((2, 1.05), (4, 1.10), (8, 1.30)):
        P(f"| Qwen3.8-27B / Bonsai (dense, CPU) | {n} | – | ≈{cost:.2f}× (assumed; compute grows with n) | " +
          " | ".join(f"{tau(a, n)/cost:.2f}×" for a in (0.6, 0.75, 0.85)) + " |")
    P("")

    # ---- context memory
    P("## G. Context memory (lossless BF16 KV)\n")
    P("| Context | Qwen3.8/Bonsai 27B (64 KiB/tok) | Qwen3-32B full attn (256 KiB/tok) | Qwen3.6-35B-A3B (20 KiB/tok) | Inkling 2 Mini (32 KiB/tok + 160 MiB) |")
    P("|---|---|---|---|---|")
    for ctx in (8_192, 32_768, 131_072, 262_144, 1_048_576):
        a = q38.kv_bytes_per_token() * ctx
        b = qwen3[5].kv_bytes_per_token() * ctx
        c = q36moe.kv_bytes_per_token() * ctx
        d = ink.kv_bytes_per_token_global() * ctx + ink.kv_fixed_sliding()
        P(f"| {ctx:,} | {a/GiB:.2f} GiB | {b/GiB:.2f} GiB | {c/GiB:.2f} GiB | {d/GiB:.2f} GiB |")
    P("")
    P("Decode-time KV read per token (exact attention must touch every cached key/value):\n")
    P("| Context | 27B hybrid KV GiB/token | Profile A (KV from NVMe beyond RAM window) | Profile B (RAM) | RTX 4090 (VRAM, if it fits) |")
    P("|---|---|---|---|---|")
    w = BONSAI_PTQ1_DECODE
    st_ctx = q38.recurrent_state_bytes()
    for ctx in (32_768, 131_072, 262_144, 1_048_576):
        kv = q38.kv_bytes_per_token() * ctx
        # Profile A (4.25 GB): up to 1.0 GiB KV window + state/staging (~0.25 GB) in RAM; remainder streamed at 6 GB/s
        in_ram = min(kv, 1.0 * GiB)
        ram_for_w = max(0.0, 4.25 * GB - in_ram - st_ctx - 0.1 * GB)
        spill_w = max(0.0, w - ram_for_w)
        spill_kv = kv - in_ram
        t_a = max((w + kv + spill_w + spill_kv) / (65 * GB), (spill_w + spill_kv) / (6.0 * GB))
        spill_b = max(0.0, kv + w - 25.0 * GB)
        t_b = (min(kv + w, 25.0 * GB) + 2 * spill_b) / (65 * GB)
        if spill_b > 0:
            t_b = max(t_b, spill_b / (6.0 * GB))
        fits = (w + kv) < 22.7 * GB
        t_c = (w + kv) / (1008 * 0.9 * GB) if fits else inf
        P(f"| {ctx:,} | {kv/GiB:.2f} | {fmt_tps(1/t_a)} tok/s | {fmt_tps(1/t_b)} tok/s | "
          f"{fmt_tps(1/t_c) + ' tok/s' if fits else 'does not fit → hybrid'} |")
    P("")

    # ---- warm resume
    P("## H. Warm-context resume: restore snapshot vs recompute prefill (Qwen3.8/Bonsai 27B)\n")
    P("| Prefix | KV + DeltaNet state bytes | restore @ 6 GB/s NVMe | recompute @ 60 tok/s (CPU) | recompute @ 3,000 tok/s (RTX 4090) |")
    P("|---|---|---|---|---|")
    st = q38.recurrent_state_bytes()
    for ctx in (8_192, 32_768, 131_072):
        b = q38.kv_bytes_per_token() * ctx + st
        P(f"| {ctx:,} | {b/GiB:.2f} GiB | {b/(6*GB):.2f} s | {ctx/60:,.0f} s | {ctx/3000:.1f} s |")
    P("")

    # ---- TBW
    P("## I. SSD wear from snapshots (writes only)\n")
    for per_day in (10, 40, 100):
        tb_year = per_day * 365 / 1000
        P(f"- {per_day} GB/day of snapshot writes → {tb_year:.1f} TB/year → {tb_year/600*100:.1f}% of a 600 TBW (1 TB TLC) drive per year")
    P("")

    # ---- prefill compute
    P("## J. Prefill (compute) roofline, dense 27B, 2·N_active FLOP-equivalent ops per token\n")
    ops = 2 * q38.read_per_token()
    cpus = [
        ("8 P-core Intel client, AVX-VNNI 256-bit (2×vpdpbusd/cycle @4.5 GHz)", 8 * 2 * 64 * 4.5e9),
        ("16-core Zen 5 desktop, AVX-512 VNNI (2×512-bit/cycle @5.0 GHz)", 16 * 2 * 128 * 5.0e9),
        ("4 P + 4 E laptop, AVX-VNNI (@3.8 GHz P, E-cores ≈ 0.5×)", (4 + 2) * 2 * 64 * 3.8e9),
    ]
    for lbl, peak in cpus:
        P(f"- {lbl}: peak {peak/1e12:.1f} INT8 TOPS → at 60% efficiency ≈ {0.6*peak/ops:,.0f} tok/s prefill")
    P("")
    return "\n".join(out)


if __name__ == "__main__":
    print(main())
