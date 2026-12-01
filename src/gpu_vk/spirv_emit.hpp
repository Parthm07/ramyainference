#pragma once

#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <vector>

namespace winfer::vk {

// Strongly-typed SPIR-V 1.0 in-memory compute shader emitter (Zero Vulkan SDK / glslang dependency).
class SpirvEmitter {
public:
    static constexpr uint32_t kMagic = 0x07230203u;
    static constexpr uint32_t kVersion1_0 = 0x00010000u;

    enum SpvOp : uint16_t {
        OpExtInstImport = 11,
        OpExtInst = 12,
        OpMemoryModel = 14,
        OpEntryPoint = 15,
        OpExecutionMode = 16,
        OpCapability = 17,
        OpTypeVoid = 19,
        OpTypeBool = 20,
        OpTypeInt = 21,
        OpTypeFloat = 22,
        OpTypeVector = 23,
        OpTypeRuntimeArray = 29,
        OpTypeStruct = 30,
        OpTypePointer = 32,
        OpTypeFunction = 33,
        OpConstant = 43,
        OpFunction = 54,
        OpFunctionEnd = 56,
        OpVariable = 59,
        OpLoad = 61,
        OpStore = 62,
        OpAccessChain = 65,
        OpDecorate = 71,
        OpMemberDecorate = 72,
        OpCompositeExtract = 81,
        OpConvertSToF = 111,
        OpBitcast = 124,
        OpIAdd = 128,
        OpFAdd = 129,
        OpISub = 130,
        OpIMul = 132,
        OpFMul = 133,
        OpUDiv = 134,
        OpUMod = 137,
        OpFOrdLessThan = 184,
        OpIEqual = 170,
        OpUGreaterThan = 172,
        OpULessThan = 176,
        OpShiftRightLogical = 194,
        OpShiftRightArithmetic = 195,
        OpShiftLeftLogical = 196,
        OpBitwiseOr = 197,
        OpBitwiseAnd = 199,
        OpLoopMerge = 246,
        OpSelectionMerge = 247,
        OpLabel = 248,
        OpBranch = 249,
        OpBranchConditional = 250,
        OpReturn = 253,
    };

    uint32_t new_id() { return next_id_++; }

    void push_str(std::vector<uint32_t>& dst, const char* s) {
        const size_t len = std::strlen(s) + 1;
        const size_t words = (len + 3) / 4;
        const size_t off = dst.size();
        dst.resize(off + words, 0);
        std::memcpy(dst.data() + off, s, len);
    }

    void emit_to(std::vector<uint32_t>& dst, SpvOp op, std::initializer_list<uint32_t> args) {
        const uint32_t wc = static_cast<uint32_t>(args.size() + 1);
        dst.push_back((wc << 16) | static_cast<uint32_t>(op));
        for (uint32_t a : args) dst.push_back(a);
    }

    void emit_str_inst(std::vector<uint32_t>& dst, SpvOp op, std::initializer_list<uint32_t> prefix,
                       const char* str, std::initializer_list<uint32_t> suffix = {}) {
        std::vector<uint32_t> tmp;
        for (uint32_t a : prefix) tmp.push_back(a);
        push_str(tmp, str);
        for (uint32_t a : suffix) tmp.push_back(a);
        dst.push_back((static_cast<uint32_t>(tmp.size() + 1) << 16) | static_cast<uint32_t>(op));
        dst.insert(dst.end(), tmp.begin(), tmp.end());
    }

    void decorate(uint32_t id, uint32_t dec, std::initializer_list<uint32_t> vals = {}) {
        const uint32_t wc = static_cast<uint32_t>(vals.size() + 3);
        sec_dec_.push_back((wc << 16) | OpDecorate);
        sec_dec_.push_back(id);
        sec_dec_.push_back(dec);
        for (uint32_t v : vals) sec_dec_.push_back(v);
    }

    void member_decorate(uint32_t st_id, uint32_t member, uint32_t dec, uint32_t val) {
        emit_to(sec_dec_, OpMemberDecorate, {st_id, member, dec, val});
    }

    uint32_t const_u32(uint32_t t_u32, uint32_t v) {
        const uint32_t id = new_id();
        emit_to(sec_types_, OpConstant, {t_u32, id, v});
        return id;
    }

    std::vector<uint32_t> finalize() const {
        std::vector<uint32_t> out;
        out.reserve(32 + sec_pre_.size() + sec_dec_.size() + sec_types_.size() + sec_fn_.size());
        out.push_back(kMagic);
        out.push_back(kVersion1_0);
        out.push_back(0x0057494Eu); // 'WIN' generator magic
        out.push_back(next_id_);
        out.push_back(0);
        out.insert(out.end(), sec_pre_.begin(), sec_pre_.end());
        out.insert(out.end(), sec_dec_.begin(), sec_dec_.end());
        out.insert(out.end(), sec_types_.begin(), sec_types_.end());
        out.insert(out.end(), sec_fn_.begin(), sec_fn_.end());
        return out;
    }

    std::vector<uint32_t> sec_pre_;
    std::vector<uint32_t> sec_dec_;
    std::vector<uint32_t> sec_types_;
    std::vector<uint32_t> sec_fn_;
    uint32_t next_id_ = 1;
};

// Emits SPIR-V 1.0 compute kernel for Y[M, N] = X[M, K] * W[N, K]^T (F32 row-major, push {M, N, K}).
inline std::vector<uint32_t> build_spv_matmul_f32(uint32_t wg_x = 16, uint32_t wg_y = 16) {
    SpirvEmitter s;
    const uint32_t ext_glsl = s.new_id();
    const uint32_t main_id = s.new_id();
    const uint32_t gid_var = s.new_id();

    s.emit_to(s.sec_pre_, SpirvEmitter::OpCapability, {1}); // Shader
    s.emit_str_inst(s.sec_pre_, SpirvEmitter::OpExtInstImport, {ext_glsl}, "GLSL.std.450");
    s.emit_to(s.sec_pre_, SpirvEmitter::OpMemoryModel, {0, 1}); // Logical GLSL450
    s.emit_str_inst(s.sec_pre_, SpirvEmitter::OpEntryPoint, {5, main_id}, "main", {gid_var}); // GLCompute
    s.emit_to(s.sec_pre_, SpirvEmitter::OpExecutionMode, {main_id, 17, wg_x, wg_y, 1}); // LocalSize

    const uint32_t t_void = s.new_id(); s.emit_to(s.sec_types_, SpirvEmitter::OpTypeVoid, {t_void});
    const uint32_t t_bool = s.new_id(); s.emit_to(s.sec_types_, SpirvEmitter::OpTypeBool, {t_bool});
    const uint32_t t_u32  = s.new_id(); s.emit_to(s.sec_types_, SpirvEmitter::OpTypeInt, {t_u32, 32, 0});
    const uint32_t t_f32  = s.new_id(); s.emit_to(s.sec_types_, SpirvEmitter::OpTypeFloat, {t_f32, 32});
    const uint32_t t_vu3  = s.new_id(); s.emit_to(s.sec_types_, SpirvEmitter::OpTypeVector, {t_vu3, t_u32, 3});
    const uint32_t t_fn   = s.new_id(); s.emit_to(s.sec_types_, SpirvEmitter::OpTypeFunction, {t_fn, t_void});

    const uint32_t t_p_in_vu3 = s.new_id(); s.emit_to(s.sec_types_, SpirvEmitter::OpTypePointer, {t_p_in_vu3, 1, t_vu3});
    const uint32_t t_p_f_u32  = s.new_id(); s.emit_to(s.sec_types_, SpirvEmitter::OpTypePointer, {t_p_f_u32, 7, t_u32});
    const uint32_t t_p_f_f32  = s.new_id(); s.emit_to(s.sec_types_, SpirvEmitter::OpTypePointer, {t_p_f_f32, 7, t_f32});
    const uint32_t t_p_u_f32  = s.new_id(); s.emit_to(s.sec_types_, SpirvEmitter::OpTypePointer, {t_p_u_f32, 2, t_f32});
    const uint32_t t_p_pc_u32 = s.new_id(); s.emit_to(s.sec_types_, SpirvEmitter::OpTypePointer, {t_p_pc_u32, 9, t_u32});

    // SSBO f32 runtime array struct (Vulkan 1.0 Uniform BufferBlock)
    const uint32_t t_rta_f32 = s.new_id(); s.emit_to(s.sec_types_, SpirvEmitter::OpTypeRuntimeArray, {t_rta_f32, t_f32});
    s.decorate(t_rta_f32, 6, {4}); // ArrayStride 4
    const uint32_t t_buf_f32 = s.new_id(); s.emit_to(s.sec_types_, SpirvEmitter::OpTypeStruct, {t_buf_f32, t_rta_f32});
    s.decorate(t_buf_f32, 3); // BufferBlock
    s.member_decorate(t_buf_f32, 0, 35, 0); // Offset 0
    const uint32_t t_p_buf_f32 = s.new_id(); s.emit_to(s.sec_types_, SpirvEmitter::OpTypePointer, {t_p_buf_f32, 2, t_buf_f32});

    // Push constant struct { uint M, N, K }
    const uint32_t t_pc = s.new_id(); s.emit_to(s.sec_types_, SpirvEmitter::OpTypeStruct, {t_pc, t_u32, t_u32, t_u32});
    s.decorate(t_pc, 2); // Block
    s.member_decorate(t_pc, 0, 35, 0);
    s.member_decorate(t_pc, 1, 35, 4);
    s.member_decorate(t_pc, 2, 35, 8);
    const uint32_t t_p_pc = s.new_id(); s.emit_to(s.sec_types_, SpirvEmitter::OpTypePointer, {t_p_pc, 9, t_pc});

    const uint32_t c_0 = s.const_u32(t_u32, 0);
    const uint32_t c_1 = s.const_u32(t_u32, 1);
    const uint32_t c_2 = s.const_u32(t_u32, 2);
    const uint32_t c_f0 = s.const_u32(t_f32, 0);

    // Variables
    s.emit_to(s.sec_types_, SpirvEmitter::OpVariable, {t_p_in_vu3, gid_var, 1});
    s.decorate(gid_var, 11, {28}); // BuiltIn GlobalInvocationId

    auto make_ssbo = [&](uint32_t bind) {
        const uint32_t v = s.new_id();
        s.emit_to(s.sec_types_, SpirvEmitter::OpVariable, {t_p_buf_f32, v, 2});
        s.decorate(v, 34, {0}); // DescriptorSet 0
        s.decorate(v, 33, {bind}); // Binding
        return v;
    };
    const uint32_t v_X = make_ssbo(0);
    const uint32_t v_W = make_ssbo(1);
    const uint32_t v_Y = make_ssbo(2);
    const uint32_t v_pc = s.new_id(); s.emit_to(s.sec_types_, SpirvEmitter::OpVariable, {t_p_pc, v_pc, 9});

    // main()
    s.emit_to(s.sec_fn_, SpirvEmitter::OpFunction, {t_void, main_id, 0, t_fn});
    const uint32_t l_entry = s.new_id();
    s.emit_to(s.sec_fn_, SpirvEmitter::OpLabel, {l_entry});
    const uint32_t var_k = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpVariable, {t_p_f_u32, var_k, 7});
    const uint32_t var_acc = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpVariable, {t_p_f_f32, var_acc, 7});

    auto load_pc = [&](uint32_t idx) {
        const uint32_t p = s.new_id(), v = s.new_id();
        s.emit_to(s.sec_fn_, SpirvEmitter::OpAccessChain, {t_p_pc_u32, p, v_pc, idx});
        s.emit_to(s.sec_fn_, SpirvEmitter::OpLoad, {t_u32, v, p});
        return v;
    };
    const uint32_t M = load_pc(c_0), N = load_pc(c_1), K = load_pc(c_2);

    const uint32_t gid = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpLoad, {t_vu3, gid, gid_var});
    const uint32_t col = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpCompositeExtract, {t_u32, col, gid, 0});
    const uint32_t row = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpCompositeExtract, {t_u32, row, gid, 1});

    const uint32_t b_col = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpULessThan, {t_bool, b_col, col, N});
    const uint32_t b_row = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpULessThan, {t_bool, b_row, row, M});
    const uint32_t l_chk_row = s.new_id(), l_body = s.new_id(), l_exit = s.new_id();
    s.emit_to(s.sec_fn_, SpirvEmitter::OpSelectionMerge, {l_exit, 0});
    s.emit_to(s.sec_fn_, SpirvEmitter::OpBranchConditional, {b_col, l_chk_row, l_exit});
    s.emit_to(s.sec_fn_, SpirvEmitter::OpLabel, {l_chk_row});
    s.emit_to(s.sec_fn_, SpirvEmitter::OpSelectionMerge, {l_exit, 0}); // nested inside outer exit cleanly via separate merge
    // Wait: two selection merges cannot share the same merge block in strict SPIR-V validator!
    // Give inner selection its own clean merge block l_inner_end!
    s.sec_fn_.resize(s.sec_fn_.size() - 3);
    const uint32_t l_inner_end = s.new_id();
    s.emit_to(s.sec_fn_, SpirvEmitter::OpSelectionMerge, {l_inner_end, 0});
    s.emit_to(s.sec_fn_, SpirvEmitter::OpBranchConditional, {b_row, l_body, l_inner_end});

    s.emit_to(s.sec_fn_, SpirvEmitter::OpLabel, {l_body});
    const uint32_t x_base = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpIMul, {t_u32, x_base, row, K});
    const uint32_t w_base = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpIMul, {t_u32, w_base, col, K});
    s.emit_to(s.sec_fn_, SpirvEmitter::OpStore, {var_k, c_0});
    s.emit_to(s.sec_fn_, SpirvEmitter::OpStore, {var_acc, c_f0});

    const uint32_t l_lp_hdr = s.new_id(), l_lp_body = s.new_id(), l_lp_cont = s.new_id(), l_lp_end = s.new_id();
    s.emit_to(s.sec_fn_, SpirvEmitter::OpBranch, {l_lp_hdr});
    s.emit_to(s.sec_fn_, SpirvEmitter::OpLabel, {l_lp_hdr});
    const uint32_t k_cur = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpLoad, {t_u32, k_cur, var_k});
    const uint32_t k_cond = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpULessThan, {t_bool, k_cond, k_cur, K});
    s.emit_to(s.sec_fn_, SpirvEmitter::OpLoopMerge, {l_lp_end, l_lp_cont, 0});
    s.emit_to(s.sec_fn_, SpirvEmitter::OpBranchConditional, {k_cond, l_lp_body, l_lp_end});

    s.emit_to(s.sec_fn_, SpirvEmitter::OpLabel, {l_lp_body});
    const uint32_t xi = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpIAdd, {t_u32, xi, x_base, k_cur});
    const uint32_t wi = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpIAdd, {t_u32, wi, w_base, k_cur});
    const uint32_t px = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpAccessChain, {t_p_u_f32, px, v_X, c_0, xi});
    const uint32_t pw = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpAccessChain, {t_p_u_f32, pw, v_W, c_0, wi});
    const uint32_t vx = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpLoad, {t_f32, vx, px});
    const uint32_t vw = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpLoad, {t_f32, vw, pw});
    const uint32_t acc0 = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpLoad, {t_f32, acc0, var_acc});
    const uint32_t acc1 = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpExtInst, {t_f32, acc1, ext_glsl, 50, vx, vw, acc0}); // Fma
    s.emit_to(s.sec_fn_, SpirvEmitter::OpStore, {var_acc, acc1});
    s.emit_to(s.sec_fn_, SpirvEmitter::OpBranch, {l_lp_cont});

    s.emit_to(s.sec_fn_, SpirvEmitter::OpLabel, {l_lp_cont});
    const uint32_t k_nxt = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpIAdd, {t_u32, k_nxt, k_cur, c_1});
    s.emit_to(s.sec_fn_, SpirvEmitter::OpStore, {var_k, k_nxt});
    s.emit_to(s.sec_fn_, SpirvEmitter::OpBranch, {l_lp_hdr});

    s.emit_to(s.sec_fn_, SpirvEmitter::OpLabel, {l_lp_end});
    const uint32_t y_base = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpIMul, {t_u32, y_base, row, N});
    const uint32_t yi = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpIAdd, {t_u32, yi, y_base, col});
    const uint32_t py = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpAccessChain, {t_p_u_f32, py, v_Y, c_0, yi});
    const uint32_t yv = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpLoad, {t_f32, yv, var_acc});
    s.emit_to(s.sec_fn_, SpirvEmitter::OpStore, {py, yv});

    s.emit_to(s.sec_fn_, SpirvEmitter::OpBranch, {l_inner_end});
    s.emit_to(s.sec_fn_, SpirvEmitter::OpLabel, {l_inner_end});
    s.emit_to(s.sec_fn_, SpirvEmitter::OpBranch, {l_exit});
    s.emit_to(s.sec_fn_, SpirvEmitter::OpLabel, {l_exit});
    s.emit_to(s.sec_fn_, SpirvEmitter::OpReturn, {});
    s.emit_to(s.sec_fn_, SpirvEmitter::OpFunctionEnd, {});
    return s.finalize();
}

// Emits SPIR-V 1.0 compute kernel for Y[M, N] = X[M, K] * W_q8_panel8^T.
// Uses coalesced 32-bit SSBO reads matching P_ROWPANEL8 SoA Q8_0 layout:
//   Per panel (8 rows, tail N&7 rows for last panel), per kb (K/32):
//     uint16_t ds[lanes];          // FP16 scales
//     uint8_t  qs[lanes][32];      // (int8_t)w ^ 0x80  (i.e. w = int32(u8) - 128)
// Push constants: { uint M, uint N, uint n_kb } (where K = n_kb * 32).
// Note: W_q8_panel8 SSBO byte size must be padded up to a multiple of 4 bytes.
inline std::vector<uint32_t> build_spv_matmul_q8_0_panel8(uint32_t wg_x = 16, uint32_t wg_y = 4) {
    SpirvEmitter s;
    const uint32_t ext_glsl = s.new_id();
    const uint32_t main_id = s.new_id();
    const uint32_t gid_var = s.new_id();

    s.emit_to(s.sec_pre_, SpirvEmitter::OpCapability, {1}); // Shader
    s.emit_str_inst(s.sec_pre_, SpirvEmitter::OpExtInstImport, {ext_glsl}, "GLSL.std.450");
    s.emit_to(s.sec_pre_, SpirvEmitter::OpMemoryModel, {0, 1});
    s.emit_str_inst(s.sec_pre_, SpirvEmitter::OpEntryPoint, {5, main_id}, "main", {gid_var});
    s.emit_to(s.sec_pre_, SpirvEmitter::OpExecutionMode, {main_id, 17, wg_x, wg_y, 1});

    const uint32_t t_void = s.new_id(); s.emit_to(s.sec_types_, SpirvEmitter::OpTypeVoid, {t_void});
    const uint32_t t_bool = s.new_id(); s.emit_to(s.sec_types_, SpirvEmitter::OpTypeBool, {t_bool});
    const uint32_t t_u32  = s.new_id(); s.emit_to(s.sec_types_, SpirvEmitter::OpTypeInt, {t_u32, 32, 0});
    const uint32_t t_i32  = s.new_id(); s.emit_to(s.sec_types_, SpirvEmitter::OpTypeInt, {t_i32, 32, 1});
    const uint32_t t_f32  = s.new_id(); s.emit_to(s.sec_types_, SpirvEmitter::OpTypeFloat, {t_f32, 32});
    const uint32_t t_vu3  = s.new_id(); s.emit_to(s.sec_types_, SpirvEmitter::OpTypeVector, {t_vu3, t_u32, 3});
    const uint32_t t_vf2  = s.new_id(); s.emit_to(s.sec_types_, SpirvEmitter::OpTypeVector, {t_vf2, t_f32, 2});
    const uint32_t t_fn   = s.new_id(); s.emit_to(s.sec_types_, SpirvEmitter::OpTypeFunction, {t_fn, t_void});

    const uint32_t t_p_in_vu3 = s.new_id(); s.emit_to(s.sec_types_, SpirvEmitter::OpTypePointer, {t_p_in_vu3, 1, t_vu3});
    const uint32_t t_p_f_u32  = s.new_id(); s.emit_to(s.sec_types_, SpirvEmitter::OpTypePointer, {t_p_f_u32, 7, t_u32});
    const uint32_t t_p_f_f32  = s.new_id(); s.emit_to(s.sec_types_, SpirvEmitter::OpTypePointer, {t_p_f_f32, 7, t_f32});
    const uint32_t t_p_u_f32  = s.new_id(); s.emit_to(s.sec_types_, SpirvEmitter::OpTypePointer, {t_p_u_f32, 2, t_f32});
    const uint32_t t_p_u_u32  = s.new_id(); s.emit_to(s.sec_types_, SpirvEmitter::OpTypePointer, {t_p_u_u32, 2, t_u32});
    const uint32_t t_p_pc_u32 = s.new_id(); s.emit_to(s.sec_types_, SpirvEmitter::OpTypePointer, {t_p_pc_u32, 9, t_u32});

    const uint32_t t_rta_f32 = s.new_id(); s.emit_to(s.sec_types_, SpirvEmitter::OpTypeRuntimeArray, {t_rta_f32, t_f32});
    s.decorate(t_rta_f32, 6, {4});
    const uint32_t t_buf_f32 = s.new_id(); s.emit_to(s.sec_types_, SpirvEmitter::OpTypeStruct, {t_buf_f32, t_rta_f32});
    s.decorate(t_buf_f32, 3); s.member_decorate(t_buf_f32, 0, 35, 0);
    const uint32_t t_p_buf_f32 = s.new_id(); s.emit_to(s.sec_types_, SpirvEmitter::OpTypePointer, {t_p_buf_f32, 2, t_buf_f32});

    const uint32_t t_rta_u32 = s.new_id(); s.emit_to(s.sec_types_, SpirvEmitter::OpTypeRuntimeArray, {t_rta_u32, t_u32});
    s.decorate(t_rta_u32, 6, {4});
    const uint32_t t_buf_u32 = s.new_id(); s.emit_to(s.sec_types_, SpirvEmitter::OpTypeStruct, {t_buf_u32, t_rta_u32});
    s.decorate(t_buf_u32, 3); s.member_decorate(t_buf_u32, 0, 35, 0);
    const uint32_t t_p_buf_u32 = s.new_id(); s.emit_to(s.sec_types_, SpirvEmitter::OpTypePointer, {t_p_buf_u32, 2, t_buf_u32});

    const uint32_t t_pc = s.new_id(); s.emit_to(s.sec_types_, SpirvEmitter::OpTypeStruct, {t_pc, t_u32, t_u32, t_u32});
    s.decorate(t_pc, 2);
    s.member_decorate(t_pc, 0, 35, 0);
    s.member_decorate(t_pc, 1, 35, 4);
    s.member_decorate(t_pc, 2, 35, 8);
    const uint32_t t_p_pc = s.new_id(); s.emit_to(s.sec_types_, SpirvEmitter::OpTypePointer, {t_p_pc, 9, t_pc});

    const uint32_t c_0 = s.const_u32(t_u32, 0);
    const uint32_t c_1 = s.const_u32(t_u32, 1);
    const uint32_t c_2 = s.const_u32(t_u32, 2);
    const uint32_t c_3 = s.const_u32(t_u32, 3);
    const uint32_t c_5 = s.const_u32(t_u32, 5);
    const uint32_t c_7 = s.const_u32(t_u32, 7);
    const uint32_t c_8 = s.const_u32(t_u32, 8);
    const uint32_t c_16 = s.const_u32(t_u32, 16);
    const uint32_t c_32 = s.const_u32(t_u32, 32);
    const uint32_t c_34 = s.const_u32(t_u32, 34);
    const uint32_t c_272 = s.const_u32(t_u32, 272);
    const uint32_t c_0xff = s.const_u32(t_u32, 0xFFu);
    const uint32_t c_0xffff = s.const_u32(t_u32, 0xFFFFu);
    const uint32_t c_i128 = s.const_u32(t_i32, 128);
    const uint32_t c_f0 = s.const_u32(t_f32, 0);

    s.emit_to(s.sec_types_, SpirvEmitter::OpVariable, {t_p_in_vu3, gid_var, 1});
    s.decorate(gid_var, 11, {28});

    auto make_ssbo = [&](uint32_t p_type, uint32_t bind) {
        const uint32_t v = s.new_id();
        s.emit_to(s.sec_types_, SpirvEmitter::OpVariable, {p_type, v, 2});
        s.decorate(v, 34, {0});
        s.decorate(v, 33, {bind});
        return v;
    };
    const uint32_t v_X = make_ssbo(t_p_buf_f32, 0);
    const uint32_t v_W = make_ssbo(t_p_buf_u32, 1);
    const uint32_t v_Y = make_ssbo(t_p_buf_f32, 2);
    const uint32_t v_pc = s.new_id(); s.emit_to(s.sec_types_, SpirvEmitter::OpVariable, {t_p_pc, v_pc, 9});

    s.emit_to(s.sec_fn_, SpirvEmitter::OpFunction, {t_void, main_id, 0, t_fn});
    const uint32_t l_entry = s.new_id();
    s.emit_to(s.sec_fn_, SpirvEmitter::OpLabel, {l_entry});
    // Universal SPIR-V rule: ALL Function-storage variables must live in the entry block.
    const uint32_t var_kb    = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpVariable, {t_p_f_u32, var_kb, 7});
    const uint32_t var_p     = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpVariable, {t_p_f_u32, var_p, 7});
    const uint32_t var_lanes = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpVariable, {t_p_f_u32, var_lanes, 7});
    const uint32_t var_acc   = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpVariable, {t_p_f_f32, var_acc, 7});
    const uint32_t var_bsum  = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpVariable, {t_p_f_f32, var_bsum, 7});

    auto load_pc = [&](uint32_t idx) {
        const uint32_t p = s.new_id(), v = s.new_id();
        s.emit_to(s.sec_fn_, SpirvEmitter::OpAccessChain, {t_p_pc_u32, p, v_pc, idx});
        s.emit_to(s.sec_fn_, SpirvEmitter::OpLoad, {t_u32, v, p});
        return v;
    };
    const uint32_t M = load_pc(c_0), N = load_pc(c_1), n_kb = load_pc(c_2);

    const uint32_t gid = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpLoad, {t_vu3, gid, gid_var});
    const uint32_t col = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpCompositeExtract, {t_u32, col, gid, 0});
    const uint32_t row = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpCompositeExtract, {t_u32, row, gid, 1});

    const uint32_t b_col = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpULessThan, {t_bool, b_col, col, N});
    const uint32_t b_row = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpULessThan, {t_bool, b_row, row, M});
    const uint32_t l_chk_row = s.new_id(), l_body = s.new_id(), l_inner_end = s.new_id(), l_exit = s.new_id();
    s.emit_to(s.sec_fn_, SpirvEmitter::OpSelectionMerge, {l_exit, 0});
    s.emit_to(s.sec_fn_, SpirvEmitter::OpBranchConditional, {b_col, l_chk_row, l_exit});
    s.emit_to(s.sec_fn_, SpirvEmitter::OpLabel, {l_chk_row});
    s.emit_to(s.sec_fn_, SpirvEmitter::OpSelectionMerge, {l_inner_end, 0});
    s.emit_to(s.sec_fn_, SpirvEmitter::OpBranchConditional, {b_row, l_body, l_inner_end});

    s.emit_to(s.sec_fn_, SpirvEmitter::OpLabel, {l_body});
    const uint32_t K = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpIMul, {t_u32, K, n_kb, c_32});
    const uint32_t x_row_base = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpIMul, {t_u32, x_row_base, row, K});

    const uint32_t panel = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpShiftRightLogical, {t_u32, panel, col, c_3});
    const uint32_t lane = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpBitwiseAnd, {t_u32, lane, col, c_7});
    const uint32_t n_full_p = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpShiftRightLogical, {t_u32, n_full_p, N, c_3});
    const uint32_t in_full = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpULessThan, {t_bool, in_full, panel, n_full_p});
    const uint32_t tail_lanes = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpBitwiseAnd, {t_u32, tail_lanes, N, c_7});
    const uint32_t l_lfull = s.new_id(), l_ltail = s.new_id(), l_lafter = s.new_id();
    s.emit_to(s.sec_fn_, SpirvEmitter::OpSelectionMerge, {l_lafter, 0});
    s.emit_to(s.sec_fn_, SpirvEmitter::OpBranchConditional, {in_full, l_lfull, l_ltail});
    s.emit_to(s.sec_fn_, SpirvEmitter::OpLabel, {l_lfull});
    s.emit_to(s.sec_fn_, SpirvEmitter::OpStore, {var_lanes, c_8});
    s.emit_to(s.sec_fn_, SpirvEmitter::OpBranch, {l_lafter});
    s.emit_to(s.sec_fn_, SpirvEmitter::OpLabel, {l_ltail});
    s.emit_to(s.sec_fn_, SpirvEmitter::OpStore, {var_lanes, tail_lanes});
    s.emit_to(s.sec_fn_, SpirvEmitter::OpBranch, {l_lafter});
    s.emit_to(s.sec_fn_, SpirvEmitter::OpLabel, {l_lafter});
    const uint32_t lanes = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpLoad, {t_u32, lanes, var_lanes});

    // Panel start in bytes: panel * n_kb * 272; per-kb stride: lanes * 34; lane scale offset: lane * 2;
    // lane qs offset within kb: lanes * 2 + lane * 32.
    const uint32_t p_kb_bytes = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpIMul, {t_u32, p_kb_bytes, panel, c_272});
    const uint32_t panel_byte0 = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpIMul, {t_u32, panel_byte0, p_kb_bytes, n_kb});
    const uint32_t kb_stride = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpIMul, {t_u32, kb_stride, lanes, c_34});
    const uint32_t d_in_kb = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpShiftLeftLogical, {t_u32, d_in_kb, lane, c_1});
    const uint32_t ds_bytes = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpShiftLeftLogical, {t_u32, ds_bytes, lanes, c_1});
    const uint32_t l_qoff = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpShiftLeftLogical, {t_u32, l_qoff, lane, c_5});
    const uint32_t qs_in_kb = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpIAdd, {t_u32, qs_in_kb, ds_bytes, l_qoff});

    s.emit_to(s.sec_fn_, SpirvEmitter::OpStore, {var_kb, c_0});
    s.emit_to(s.sec_fn_, SpirvEmitter::OpStore, {var_acc, c_f0});

    const uint32_t l_kb_hdr = s.new_id(), l_kb_body = s.new_id(), l_kb_cont = s.new_id(), l_kb_end = s.new_id();
    s.emit_to(s.sec_fn_, SpirvEmitter::OpBranch, {l_kb_hdr});
    s.emit_to(s.sec_fn_, SpirvEmitter::OpLabel, {l_kb_hdr});
    const uint32_t kb = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpLoad, {t_u32, kb, var_kb});
    const uint32_t kb_cond = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpULessThan, {t_bool, kb_cond, kb, n_kb});
    s.emit_to(s.sec_fn_, SpirvEmitter::OpLoopMerge, {l_kb_end, l_kb_cont, 0});
    s.emit_to(s.sec_fn_, SpirvEmitter::OpBranchConditional, {kb_cond, l_kb_body, l_kb_end});

    s.emit_to(s.sec_fn_, SpirvEmitter::OpLabel, {l_kb_body});
    const uint32_t kb_off = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpIMul, {t_u32, kb_off, kb, kb_stride});
    const uint32_t kp_byte = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpIAdd, {t_u32, kp_byte, panel_byte0, kb_off});
    const uint32_t d_byte = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpIAdd, {t_u32, d_byte, kp_byte, d_in_kb});
    const uint32_t w0_idx = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpShiftRightLogical, {t_u32, w0_idx, d_byte, c_2});
    const uint32_t pw0 = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpAccessChain, {t_p_u_u32, pw0, v_W, c_0, w0_idx});
    const uint32_t w0 = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpLoad, {t_u32, w0, pw0});
    const uint32_t b_rem = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpBitwiseAnd, {t_u32, b_rem, d_byte, c_3});
    const uint32_t d_sh = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpShiftLeftLogical, {t_u32, d_sh, b_rem, c_3}); // 0 or 16
    const uint32_t w0_sh = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpShiftRightLogical, {t_u32, w0_sh, w0, d_sh});
    const uint32_t d_u16 = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpBitwiseAnd, {t_u32, d_u16, w0_sh, c_0xffff});
    const uint32_t d_vf2 = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpExtInst, {t_vf2, d_vf2, ext_glsl, 62, d_u16}); // UnpackHalf2x16
    const uint32_t d_f32 = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpCompositeExtract, {t_f32, d_f32, d_vf2, 0});

    const uint32_t qs_byte0 = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpIAdd, {t_u32, qs_byte0, kp_byte, qs_in_kb});
    const uint32_t k_blk_base = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpShiftLeftLogical, {t_u32, k_blk_base, kb, c_5});
    const uint32_t x_blk_base = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpIAdd, {t_u32, x_blk_base, x_row_base, k_blk_base});

    // Inner loop over 16 byte-pairs (p = 0..15): qs_byte0 is always 2-byte aligned,
    // so both bytes (2*p, 2*p+1) always reside inside one single 32-bit word.
    s.emit_to(s.sec_fn_, SpirvEmitter::OpStore, {var_p, c_0});
    s.emit_to(s.sec_fn_, SpirvEmitter::OpStore, {var_bsum, c_f0});
    const uint32_t l_q_hdr = s.new_id(), l_q_body = s.new_id(), l_q_cont = s.new_id(), l_q_end = s.new_id();
    s.emit_to(s.sec_fn_, SpirvEmitter::OpBranch, {l_q_hdr});
    s.emit_to(s.sec_fn_, SpirvEmitter::OpLabel, {l_q_hdr});
    const uint32_t p = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpLoad, {t_u32, p, var_p});
    const uint32_t p_cond = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpULessThan, {t_bool, p_cond, p, c_16});
    s.emit_to(s.sec_fn_, SpirvEmitter::OpLoopMerge, {l_q_end, l_q_cont, 0});
    s.emit_to(s.sec_fn_, SpirvEmitter::OpBranchConditional, {p_cond, l_q_body, l_q_end});

    s.emit_to(s.sec_fn_, SpirvEmitter::OpLabel, {l_q_body});
    const uint32_t q_off = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpShiftLeftLogical, {t_u32, q_off, p, c_1});
    const uint32_t qb = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpIAdd, {t_u32, qb, qs_byte0, q_off});
    const uint32_t qw_idx = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpShiftRightLogical, {t_u32, qw_idx, qb, c_2});
    const uint32_t pqw = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpAccessChain, {t_p_u_u32, pqw, v_W, c_0, qw_idx});
    const uint32_t qw = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpLoad, {t_u32, qw, pqw});
    const uint32_t q_rem = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpBitwiseAnd, {t_u32, q_rem, qb, c_3});
    const uint32_t sh0 = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpShiftLeftLogical, {t_u32, sh0, q_rem, c_3}); // 0 or 16
    const uint32_t sh1 = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpIAdd, {t_u32, sh1, sh0, c_8});             // 8 or 24

    // Extract two XOR-0x80 unsigned bytes and convert to signed [-128..127] float weights
    const uint32_t u0_s = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpShiftRightLogical, {t_u32, u0_s, qw, sh0});
    const uint32_t u0 = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpBitwiseAnd, {t_u32, u0, u0_s, c_0xff});
    const uint32_t u0_i = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpBitcast, {t_i32, u0_i, u0});
    const uint32_t w0_i = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpISub, {t_i32, w0_i, u0_i, c_i128});
    const uint32_t w0_f = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpConvertSToF, {t_f32, w0_f, w0_i});

    const uint32_t u1_s = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpShiftRightLogical, {t_u32, u1_s, qw, sh1});
    const uint32_t u1 = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpBitwiseAnd, {t_u32, u1, u1_s, c_0xff});
    const uint32_t u1_i = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpBitcast, {t_i32, u1_i, u1});
    const uint32_t w1_i = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpISub, {t_i32, w1_i, u1_i, c_i128});
    const uint32_t w1_f = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpConvertSToF, {t_f32, w1_f, w1_i});

    const uint32_t xi0 = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpIAdd, {t_u32, xi0, x_blk_base, q_off});
    const uint32_t xi1 = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpIAdd, {t_u32, xi1, xi0, c_1});
    const uint32_t px0 = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpAccessChain, {t_p_u_f32, px0, v_X, c_0, xi0});
    const uint32_t px1 = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpAccessChain, {t_p_u_f32, px1, v_X, c_0, xi1});
    const uint32_t vx0 = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpLoad, {t_f32, vx0, px0});
    const uint32_t vx1 = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpLoad, {t_f32, vx1, px1});
    const uint32_t b0 = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpLoad, {t_f32, b0, var_bsum});
    const uint32_t b1 = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpExtInst, {t_f32, b1, ext_glsl, 50, w0_f, vx0, b0});
    const uint32_t b2 = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpExtInst, {t_f32, b2, ext_glsl, 50, w1_f, vx1, b1});
    s.emit_to(s.sec_fn_, SpirvEmitter::OpStore, {var_bsum, b2});
    s.emit_to(s.sec_fn_, SpirvEmitter::OpBranch, {l_q_cont});

    s.emit_to(s.sec_fn_, SpirvEmitter::OpLabel, {l_q_cont});
    const uint32_t p_nxt = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpIAdd, {t_u32, p_nxt, p, c_1});
    s.emit_to(s.sec_fn_, SpirvEmitter::OpStore, {var_p, p_nxt});
    s.emit_to(s.sec_fn_, SpirvEmitter::OpBranch, {l_q_hdr});

    s.emit_to(s.sec_fn_, SpirvEmitter::OpLabel, {l_q_end});
    const uint32_t bfin = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpLoad, {t_f32, bfin, var_bsum});
    const uint32_t acc0 = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpLoad, {t_f32, acc0, var_acc});
    const uint32_t acc1 = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpExtInst, {t_f32, acc1, ext_glsl, 50, d_f32, bfin, acc0});
    s.emit_to(s.sec_fn_, SpirvEmitter::OpStore, {var_acc, acc1});
    s.emit_to(s.sec_fn_, SpirvEmitter::OpBranch, {l_kb_cont});

    s.emit_to(s.sec_fn_, SpirvEmitter::OpLabel, {l_kb_cont});
    const uint32_t kb_nxt = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpIAdd, {t_u32, kb_nxt, kb, c_1});
    s.emit_to(s.sec_fn_, SpirvEmitter::OpStore, {var_kb, kb_nxt});
    s.emit_to(s.sec_fn_, SpirvEmitter::OpBranch, {l_kb_hdr});

    s.emit_to(s.sec_fn_, SpirvEmitter::OpLabel, {l_kb_end});
    const uint32_t y_base = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpIMul, {t_u32, y_base, row, N});
    const uint32_t yi = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpIAdd, {t_u32, yi, y_base, col});
    const uint32_t py = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpAccessChain, {t_p_u_f32, py, v_Y, c_0, yi});
    const uint32_t yv = s.new_id(); s.emit_to(s.sec_fn_, SpirvEmitter::OpLoad, {t_f32, yv, var_acc});
    s.emit_to(s.sec_fn_, SpirvEmitter::OpStore, {py, yv});

    s.emit_to(s.sec_fn_, SpirvEmitter::OpBranch, {l_inner_end});
    s.emit_to(s.sec_fn_, SpirvEmitter::OpLabel, {l_inner_end});
    s.emit_to(s.sec_fn_, SpirvEmitter::OpBranch, {l_exit});
    s.emit_to(s.sec_fn_, SpirvEmitter::OpLabel, {l_exit});
    s.emit_to(s.sec_fn_, SpirvEmitter::OpReturn, {});
    s.emit_to(s.sec_fn_, SpirvEmitter::OpFunctionEnd, {});
    return s.finalize();
}

} // namespace winfer::vk
