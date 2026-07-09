#include "ppl_helper.h"
static data_type_t __ppl_get_dtype(int type) {
  data_type_t __dtype[] = {DT_FP32,    DT_FP32,    DT_FP16,  DT_BFP16,
    DT_FP8E5M2, DT_FP8E4M3, DT_FP20,  DT_TF32,
    DT_INT32,   DT_UINT32,  DT_INT16, DT_UINT16,
    DT_INT8,    DT_UINT8,   DT_INT4,  DT_UINT4};
  return __dtype[type];
}

typedef struct {
    dim4 shape;
    dim4 stride;
    global_addr_t addr;
    data_type_t dtype;
    int mode;
    int align_mode;
    int size;
    int offset;
    bool unsigned_flag;
    bool default_stride;
} __ppl_tensor_info;

void main_kernel_inner(global_addr_t v1, global_addr_t v2, global_addr_t v3, global_addr_t v4, global_addr_t v5) {
  __ppl_tensor_info v8 = {.shape = {1 ,16, 1, 16}, .stride = {0}, .addr = v3, .dtype = DT_FP16, .mode = 2, .align_mode = 0, .size = 512, .unsigned_flag = 0, .default_stride = true};
  __ppl_tensor_info v10 = {.shape = {1 ,8, 1, 16}, .stride = {0}, .addr = v5, .dtype = DT_FP16, .mode = 2, .align_mode = 0, .size = 256, .unsigned_flag = 0, .default_stride = true};
  __ppl_tensor_info v7 = {.shape = {1 ,16, 1, 16}, .stride = {0}, .addr = v2, .dtype = DT_FP16, .mode = 2, .align_mode = 0, .size = 512, .unsigned_flag = 0, .default_stride = true};
  __ppl_tensor_info v9 = {.shape = {1 ,16, 1, 16}, .stride = {0}, .addr = v4, .dtype = DT_FP16, .mode = 2, .align_mode = 0, .size = 512, .unsigned_flag = 0, .default_stride = true};
  __ppl_tensor_info v6 = {.shape = {1 ,8, 1, 16}, .stride = {0}, .addr = v1, .dtype = DT_FP16, .mode = 2, .align_mode = 0, .size = 256, .unsigned_flag = 0, .default_stride = true};
  __ppl_tensor_info X_shared = {.shape = { 1, 8, 1, 16}, .stride = {0}, .addr = 82432, .dtype = DT_FP16, .mode = 2, .align_mode = 1, .size = 4, .unsigned_flag = 0, .default_stride = false};
  tpu_aligned_stride(&X_shared.stride, 0, &X_shared.shape, DT_FP16);
  __ppl_tensor_info W_gate_shared = {.shape = { 1, 16, 1, 16}, .stride = {0}, .addr = 245760, .dtype = DT_FP16, .mode = 2, .align_mode = 1, .size = 8, .unsigned_flag = 0, .default_stride = false};
  tpu_aligned_stride(&W_gate_shared.stride, 0, &W_gate_shared.shape, DT_FP16);
  __ppl_tensor_info W_up_shared = {.shape = { 1, 16, 1, 16}, .stride = {0}, .addr = 229376, .dtype = DT_FP16, .mode = 2, .align_mode = 1, .size = 8, .unsigned_flag = 0, .default_stride = false};
  tpu_aligned_stride(&W_up_shared.stride, 0, &W_up_shared.shape, DT_FP16);
  __ppl_tensor_info W_down_shared = {.shape = { 1, 16, 1, 16}, .stride = {0}, .addr = 212992, .dtype = DT_FP16, .mode = 2, .align_mode = 1, .size = 8, .unsigned_flag = 0, .default_stride = false};
  tpu_aligned_stride(&W_down_shared.stride, 0, &W_down_shared.shape, DT_FP16);
  __ppl_tensor_info gate = {.shape = { 1, 8, 1, 16}, .stride = {0}, .addr = 196608, .dtype = DT_FP32, .mode = 2, .align_mode = 1, .size = 8, .unsigned_flag = 0, .default_stride = false};
  tpu_aligned_stride(&gate.stride, 0, &gate.shape, DT_FP32);
  __ppl_tensor_info up = {.shape = { 1, 8, 1, 16}, .stride = {0}, .addr = 180224, .dtype = DT_FP32, .mode = 2, .align_mode = 1, .size = 8, .unsigned_flag = 0, .default_stride = false};
  tpu_aligned_stride(&up.stride, 0, &up.shape, DT_FP32);
  __ppl_tensor_info out_accum = {.shape = { 1, 8, 1, 16}, .stride = {0}, .addr = 163840, .dtype = DT_FP32, .mode = 2, .align_mode = 1, .size = 8, .unsigned_flag = 0, .default_stride = false};
  tpu_aligned_stride(&out_accum.stride, 0, &out_accum.shape, DT_FP32);
  __ppl_tensor_info neg_gate = {.shape = { 1, 8, 1, 16}, .stride = {0}, .addr = 147456, .dtype = DT_FP32, .mode = 2, .align_mode = 1, .size = 8, .unsigned_flag = 0, .default_stride = false};
  tpu_aligned_stride(&neg_gate.stride, 0, &neg_gate.shape, DT_FP32);
  __ppl_tensor_info exp_out = {.shape = { 1, 8, 1, 16}, .stride = {0}, .addr = 131072, .dtype = DT_FP32, .mode = 2, .align_mode = 1, .size = 8, .unsigned_flag = 0, .default_stride = false};
  tpu_aligned_stride(&exp_out.stride, 0, &exp_out.shape, DT_FP32);
  __ppl_tensor_info exp_scratch = {.shape = { 1, 8, 1, 16}, .stride = {0}, .addr = 114688, .dtype = DT_FP32, .mode = 2, .align_mode = 1, .size = 8, .unsigned_flag = 0, .default_stride = false};
  tpu_aligned_stride(&exp_scratch.stride, 0, &exp_scratch.shape, DT_FP32);
  __ppl_tensor_info exp_coeff = {.shape = { 1, 64, 1, 32}, .stride = {0}, .addr = 49152, .dtype = DT_FP32, .mode = 2, .align_mode = 1, .size = 128, .unsigned_flag = 0, .default_stride = false};
  tpu_aligned_stride(&exp_coeff.stride, 0, &exp_coeff.shape, DT_FP32);
  __ppl_tensor_info exp_table = {.shape = { 1, 64, 1, 192}, .stride = {0}, .addr = 0, .dtype = DT_FP32, .mode = 2, .align_mode = 1, .size = 768, .unsigned_flag = 0, .default_stride = false};
  tpu_aligned_stride(&exp_table.stride, 0, &exp_table.shape, DT_FP32);
  __ppl_tensor_info denom = {.shape = { 1, 8, 1, 16}, .stride = {0}, .addr = 98304, .dtype = DT_FP32, .mode = 2, .align_mode = 1, .size = 8, .unsigned_flag = 0, .default_stride = false};
  tpu_aligned_stride(&denom.stride, 0, &denom.shape, DT_FP32);
  __ppl_tensor_info silu_out = {.shape = { 1, 8, 1, 16}, .stride = {0}, .addr = 81920, .dtype = DT_FP32, .mode = 2, .align_mode = 1, .size = 8, .unsigned_flag = 0, .default_stride = false};
  tpu_aligned_stride(&silu_out.stride, 0, &silu_out.shape, DT_FP32);
  __ppl_tensor_info act = {.shape = { 1, 8, 1, 16}, .stride = {0}, .addr = 65536, .dtype = DT_FP32, .mode = 2, .align_mode = 1, .size = 8, .unsigned_flag = 0, .default_stride = false};
  tpu_aligned_stride(&act.stride, 0, &act.shape, DT_FP32);
  __ppl_tensor_info act_cast = {.shape = { 1, 8, 1, 16}, .stride = {0}, .addr = 66048, .dtype = DT_FP16, .mode = 2, .align_mode = 1, .size = 4, .unsigned_flag = 0, .default_stride = false};
  tpu_aligned_stride(&act_cast.stride, 0, &act_cast.shape, DT_FP16);
  __ppl_tensor_info out_cast = {.shape = { 1, 8, 1, 16}, .stride = {0}, .addr = 57344, .dtype = DT_FP16, .mode = 2, .align_mode = 1, .size = 4, .unsigned_flag = 0, .default_stride = false};
  tpu_aligned_stride(&out_cast.stride, 0, &out_cast.shape, DT_FP16);
  __ppl_tensor_info X = {.shape = {1, 8, 1, 16}, .stride = {128, 16, 16, 1} , .addr = v6.addr + ((0) * 16+(0) * 1 ) * 2, .dtype = DT_FP16, .mode = 2, .size = 1, .offset = ((0) * 16+(0) * 1 ) * 2, .unsigned_flag = 0, .default_stride = false};
  __ppl_tensor_info X_shared_1 = {.shape = {1, 8, 1, 16}, .stride = X_shared.stride, .addr = X_shared.addr, .dtype = DT_FP16, .mode = 0, .size = 1, .offset = 0, .unsigned_flag = 0, .default_stride = X_shared.default_stride};
  tpu_gdma_cpy_S2L(X_shared_1.addr, X.addr, &X_shared_1.shape, (X_shared_1.default_stride ? NULL : &X_shared_1.stride), (X.default_stride ? NULL : &X.stride), DT_FP16);
  __ppl_tensor_info W_gate = {.shape = {1, 16, 1, 16}, .stride = {256, 16, 16, 1} , .addr = v7.addr + ((0) * 16+(0) * 1 ) * 2, .dtype = DT_FP16, .mode = 2, .size = 1, .offset = ((0) * 16+(0) * 1 ) * 2, .unsigned_flag = 0, .default_stride = false};
  __ppl_tensor_info W_gate_shared_1 = {.shape = {1, 16, 1, 16}, .stride = W_gate_shared.stride, .addr = W_gate_shared.addr, .dtype = DT_FP16, .mode = 0, .size = 1, .offset = 0, .unsigned_flag = 0, .default_stride = W_gate_shared.default_stride};
  tpu_gdma_cpy_S2L(W_gate_shared_1.addr, W_gate.addr, &W_gate_shared_1.shape, (W_gate_shared_1.default_stride ? NULL : &W_gate_shared_1.stride), (W_gate.default_stride ? NULL : &W_gate.stride), DT_FP16);
  __ppl_tensor_info W_up = {.shape = {1, 16, 1, 16}, .stride = {256, 16, 16, 1} , .addr = v8.addr + ((0) * 16+(0) * 1 ) * 2, .dtype = DT_FP16, .mode = 2, .size = 1, .offset = ((0) * 16+(0) * 1 ) * 2, .unsigned_flag = 0, .default_stride = false};
  __ppl_tensor_info W_up_shared_1 = {.shape = {1, 16, 1, 16}, .stride = W_up_shared.stride, .addr = W_up_shared.addr, .dtype = DT_FP16, .mode = 0, .size = 1, .offset = 0, .unsigned_flag = 0, .default_stride = W_up_shared.default_stride};
  tpu_gdma_cpy_S2L(W_up_shared_1.addr, W_up.addr, &W_up_shared_1.shape, (W_up_shared_1.default_stride ? NULL : &W_up_shared_1.stride), (W_up.default_stride ? NULL : &W_up.stride), DT_FP16);
  __ppl_tensor_info W_down = {.shape = {1, 16, 1, 16}, .stride = {256, 16, 16, 1} , .addr = v9.addr + ((0) * 16+(0) * 1 ) * 2, .dtype = DT_FP16, .mode = 2, .size = 1, .offset = ((0) * 16+(0) * 1 ) * 2, .unsigned_flag = 0, .default_stride = false};
  __ppl_tensor_info W_down_shared_1 = {.shape = {1, 16, 1, 16}, .stride = W_down_shared.stride, .addr = W_down_shared.addr, .dtype = DT_FP16, .mode = 0, .size = 1, .offset = 0, .unsigned_flag = 0, .default_stride = W_down_shared.default_stride};
  tpu_gdma_cpy_S2L(W_down_shared_1.addr, W_down.addr, &W_down_shared_1.shape, (W_down_shared_1.default_stride ? NULL : &W_down_shared_1.stride), (W_down.default_stride ? NULL : &W_down.stride), DT_FP16);
  {
  scalar_t gate_scalar_f32 = {.f32 = 0.000000e+00f};
  tpu_bdc_set_C(gate.addr, gate_scalar_f32, &gate.shape, (gate.default_stride ? NULL : &gate.stride), DT_FP32);
  }
  {
  scalar_t up_scalar_f32 = {.f32 = 0.000000e+00f};
  tpu_bdc_set_C(up.addr, up_scalar_f32, &up.shape, (up.default_stride ? NULL : &up.stride), DT_FP32);
  }
  {
  scalar_t out_accum_scalar_f32 = {.f32 = 0.000000e+00f};
  tpu_bdc_set_C(out_accum.addr, out_accum_scalar_f32, &out_accum.shape, (out_accum.default_stride ? NULL : &out_accum.stride), DT_FP32);
  }
  tpu_bdc_fp_mm_R_trans(gate.addr, X_shared.addr, W_gate_shared.addr, 8, 16, 16, DT_FP32, DT_FP16);
  tpu_bdc_fp_mm_R_trans(up.addr, X_shared.addr, W_up_shared.addr, 8, 16, 16, DT_FP32, DT_FP16);
  tpu_bdc_fp_mul_C( neg_gate.addr, gate.addr, (scalar_t){.f32 = -1}, &neg_gate.shape, (neg_gate.default_stride ? NULL : &neg_gate.stride), (gate.default_stride ? NULL : &gate.stride), DT_FP32);
  {
  scalar_t exp_scratch_scalar_f32 = {.f32 = 8.872000e+01f};
  tpu_bdc_set_C(exp_scratch.addr, exp_scratch_scalar_f32, &exp_scratch.shape, (exp_scratch.default_stride ? NULL : &exp_scratch.stride), DT_FP32);
  }
  tpu_bdc_load_fp32_exp_coeff(exp_coeff.addr);
  tpu_bdc_load_fp32_exp_table(exp_table.addr);
  tpu_bdc_fp32_exp(exp_out.addr, exp_out.addr, exp_scratch.addr, gate.addr, exp_coeff.addr, exp_table.addr, &exp_out.shape);
  tpu_bdc_fp_add_C( denom.addr, exp_out.addr, (scalar_t){.f32 = 1}, &denom.shape, (denom.default_stride ? NULL : &denom.stride), (exp_out.default_stride ? NULL : &exp_out.stride), DT_FP32);
  tpu_bdc_fp_div( silu_out.addr, gate.addr, denom.addr, &silu_out.shape, (silu_out.default_stride ? NULL : &silu_out.stride), (gate.default_stride ? NULL : &gate.stride), (denom.default_stride ? NULL : &denom.stride), DT_FP32);
  tpu_bdc_fp_mul( act.addr, silu_out.addr, up.addr, &act.shape, (act.default_stride ? NULL : &act.stride), (silu_out.default_stride ? NULL : &silu_out.stride), (up.default_stride ? NULL : &up.stride), DT_FP32);
  {
  scalar_t neg_gate_scalar_f32 = {.f32 = 6.550000e+04f};
  tpu_bdc_set_C(neg_gate.addr, neg_gate_scalar_f32, &neg_gate.shape, (neg_gate.default_stride ? NULL : &neg_gate.stride), DT_FP32);
  }
  {
  scalar_t neg_gate_scalar_f32 = {.f32 = -6.550000e+04f};
  tpu_bdc_set_C(neg_gate.addr, neg_gate_scalar_f32, &neg_gate.shape, (neg_gate.default_stride ? NULL : &neg_gate.stride), DT_FP32);
  }
  __ppl_tensor_info act_1 = {.shape = {1, 8, 1, 16}, .stride = act.stride, .addr = act.addr, .dtype = DT_FP32, .mode = 0, .size = 1, .offset = 0, .unsigned_flag = 0, .default_stride = act.default_stride};
  __ppl_tensor_info act_cast_1 = {.shape = {1, 8, 1, 16}, .stride = act_cast.stride, .addr = act_cast.addr, .dtype = DT_FP16, .mode = 0, .size = 1, .offset = 0, .unsigned_flag = 0, .default_stride = act_cast.default_stride};
  tpu_bdc_cast(act_cast_1.addr, act_1.addr, &act_cast_1.shape, (act_cast_1.default_stride ? NULL : &act_cast_1.stride), (act_1.default_stride ? NULL : &act_1.stride), DT_FP16, DT_FP32, RM_HALF_TO_EVEN);
  tpu_bdc_fp_mm_R_trans(out_accum.addr, act_cast.addr, W_down_shared.addr, 8, 16, 16, DT_FP32, DT_FP16);
  __ppl_tensor_info out_accum_1 = {.shape = {1, 8, 1, 16}, .stride = out_accum.stride, .addr = out_accum.addr, .dtype = DT_FP32, .mode = 0, .size = 1, .offset = 0, .unsigned_flag = 0, .default_stride = out_accum.default_stride};
  __ppl_tensor_info out_cast_1 = {.shape = {1, 8, 1, 16}, .stride = out_cast.stride, .addr = out_cast.addr, .dtype = DT_FP16, .mode = 0, .size = 1, .offset = 0, .unsigned_flag = 0, .default_stride = out_cast.default_stride};
  tpu_bdc_cast(out_cast_1.addr, out_accum_1.addr, &out_cast_1.shape, (out_cast_1.default_stride ? NULL : &out_cast_1.stride), (out_accum_1.default_stride ? NULL : &out_accum_1.stride), DT_FP16, DT_FP32, RM_HALF_TO_EVEN);
  __ppl_tensor_info out_cast_2 = {.shape = {1, 8, 1, 16}, .stride = out_cast.stride, .addr = out_cast.addr, .dtype = DT_FP16, .mode = 0, .size = 1, .offset = 0, .unsigned_flag = 0, .default_stride = out_cast.default_stride};
  __ppl_tensor_info Output = {.shape = {1, 8, 1, 16}, .stride = {128, 16, 16, 1} , .addr = v10.addr + ((0) * 16+(0) * 1 ) * 2, .dtype = DT_FP16, .mode = 2, .size = 1, .offset = ((0) * 16+(0) * 1 ) * 2, .unsigned_flag = 0, .default_stride = false};
  tpu_gdma_cpy_L2S(Output.addr, out_cast_2.addr, &Output.shape, (Output.default_stride ? NULL : &Output.stride), (out_cast_2.default_stride ? NULL : &out_cast_2.stride), DT_FP16);
}

typedef struct {
  global_addr_t v1;
  global_addr_t v2;
  global_addr_t v3;
  global_addr_t v4;
  global_addr_t v5;
} tpu_kernel_api_main_inner_args_t;
int main_kernel(const void * args) {
  tpu_kernel_api_main_inner_args_t *api = (tpu_kernel_api_main_inner_args_t*)args;
  tpu_initialize();
  main_kernel_inner(api->v1,
    api->v2,
    api->v3,
    api->v4,
    api->v5);
  tpu_poll();
  return 0;
}
TPUKERNEL_FUNC_REGISTER(main_kernel)
