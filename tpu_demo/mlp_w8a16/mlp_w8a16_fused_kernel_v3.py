# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Fused fp16 MLP kernel v3 — block_N = intermediate (no D-tile, no N-tile loop).

Key insight (thanks to Xuewen):
  Make block_N = intermediate so the entire intermediate dimension fits in one
  tile. This eliminates ALL D-tile and N-tile looping — gate, up, SiLU, and
  down projections all happen in a single kernel launch with purely serial
  K-accumulation.

Compared to v2 (grid-level D-tile + serial N-loop):
  - No D-tile grid → no redundant gate+up computation
  - No N-tile loop → simpler buffer layout, fewer DMA ops
  - block_N = intermediate → gate+up gemm outputs fit in local SRAM

Compared to v1 (grid-level D-tile only):
  - Same D-tile redundancy bug, but v3 eliminates it entirely

Compatible with: intermediate ≤ SRAM / (block_M + 1) * sizeof(fp32)
                 hidden ≤ block_K_max (=128, hardware limit)

Architecture:
  Grid = (M_tiles,), is_cpu=True (single-core serial for now)
  Phase 1: gemm X @ W_gate.T → gate (fp32)
  Phase 2: gemm X @ W_up.T → up (fp32)
  Phase 3: SiLU(gate) via fp32_exp + div → multiply with up
  Phase 4: gemm act @ W_down.T → output (fp32)
  Phase 5: cast fp32→fp16, store to global
"""

import tilelang.language as T


def mlp_w8a16_dq_forward(M, hidden, intermediate, dtype="float16"):
    """Generate a v3 fused MLP kernel with block_N = intermediate.

    Parameters
    ----------
    M : int
        Batch/sequence dimension.
    hidden : int
        Input and output feature dimension.
    intermediate : int
        Intermediate MLP dimension (must fit in SRAM as block_N).
    dtype : str
        Data type for activations and weights (default "float16").
    """
    accum_dtype = "float32"

    def kernel_func(block_M, block_N, num_stages, threads):
        del num_stages, threads
        assert M % block_M == 0, f"M={M} must be divisible by block_M={block_M}"
        assert intermediate == block_N, (
            f"block_N ({block_N}) must equal intermediate ({intermediate}) "
            f"for v3 single-tile strategy"
        )

        @T.prim_func
        def main_kernel_inner(
            X: T.Tensor((M, hidden), dtype),
            W_gate: T.Tensor((intermediate, hidden), dtype),
            W_up: T.Tensor((intermediate, hidden), dtype),
            W_down: T.Tensor((hidden, intermediate), dtype),
            Output: T.Tensor((M, hidden), dtype),
        ):
            with T.Kernel(T.ceildiv(M, block_M), is_cpu=True) as (by,):
                # --- Shared memory buffers ---
                # Activations: X tile
                X_shared = T.alloc_shared((block_M, hidden), dtype)

                # Weights: loaded once, each is (block_N × hidden) or (hidden × block_N)
                W_gate_shared = T.alloc_shared((block_N, hidden), dtype)
                W_up_shared = T.alloc_shared((block_N, hidden), dtype)
                W_down_shared = T.alloc_shared((hidden, block_N), dtype)

                # GEMM accumulators: gate, up, output
                gate = T.alloc_shared((block_M, block_N), accum_dtype)
                up = T.alloc_shared((block_M, block_N), accum_dtype)
                out_accum = T.alloc_shared((block_M, hidden), accum_dtype)

                # SiLU work buffers
                neg_gate = T.alloc_shared((block_M, block_N), accum_dtype)
                exp_out = T.alloc_shared((block_M, block_N), accum_dtype)
                exp_scratch = T.alloc_shared((block_M, block_N), accum_dtype)
                exp_coeff = T.alloc_shared((64, 32), accum_dtype)
                exp_table = T.alloc_shared((64, 192), accum_dtype)
                denom = T.alloc_shared((block_M, block_N), accum_dtype)
                silu_out = T.alloc_shared((block_M, block_N), accum_dtype)
                act = T.alloc_shared((block_M, block_N), accum_dtype)

                # Down GEMM: cast intermediate from fp32 → fp16
                act_cast = T.alloc_shared((block_M, block_N), dtype)
                # Output cast: fp32 → fp16
                out_cast = T.alloc_shared((block_M, hidden), dtype)

                # --- Load data into shared memory ---
                T.ppl_copy(X[by * block_M, 0], X_shared)
                T.ppl_copy(W_gate[0, 0], W_gate_shared)
                T.ppl_copy(W_up[0, 0], W_up_shared)
                T.ppl_copy(W_down[0, 0], W_down_shared)

                # --- Initialize accumulators ---
                T.ppl_fill(gate, T.float32(0))
                T.ppl_fill(up, T.float32(0))
                T.ppl_fill(out_accum, T.float32(0))

                # --- Phase 1 & 2: gate = X @ W_gate^T, up = X @ W_up^T ---
                T.ppl_gemm(X_shared, W_gate_shared, gate, transpose_B=True)
                T.ppl_gemm(X_shared, W_up_shared, up, transpose_B=True)

                # --- Phase 3: SiLU(gate) * up ---
                # Step 1: neg_gate = -gate
                T.ppl_mul_C(neg_gate, gate, T.float32(-1.0))
                # Step 2: clamp neg_gate ≤ 88.72 (fp32 overflow guard)
                T.ppl_fill(exp_scratch, T.float32(88.72))
                T.ppl_min(neg_gate, neg_gate, exp_scratch)
                # Step 3: exp_out = exp(-gate) via fp32_exp2
                T.ppl_exp2(exp_out, exp_scratch, gate, exp_coeff, exp_table)
                # Step 4: denom = exp(-gate) + 1
                T.ppl_add_C(denom, exp_out, T.float32(1.0))
                # Step 5: silu_out = gate / denom = silu(gate)
                T.ppl_div(silu_out, gate, denom)
                # Step 6: act = silu(gate) * up
                T.ppl_mul(act, silu_out, up)

                # Step 7: clamp to fp16 range [-65500, 65500]
                T.ppl_fill(neg_gate, T.float32(65500.0))
                T.ppl_min(exp_scratch, act, neg_gate)
                T.ppl_fill(neg_gate, T.float32(-65500.0))
                T.ppl_max(act, exp_scratch, neg_gate)

                # Cast act (fp32) → act_cast (fp16)
                T.ppl_copy(act, act_cast)

                # --- Phase 4: output = act_cast @ W_down^T ---
                T.ppl_gemm(act_cast, W_down_shared, out_accum, transpose_B=True)

                # --- Phase 5: cast fp32 → fp16, store to global ---
                T.ppl_copy(out_accum, out_cast)
                T.ppl_copy(out_cast, Output[by * block_M, 0])

        return main_kernel_inner

    def kernel(block_M, block_N, num_stages, threads):
        return kernel_func(block_M, block_N, num_stages, threads)

    return kernel


def ref_program(x, gate_w, up_w, down_w):
    """Reference PyTorch implementation for correctness verification."""
    gate = torch.matmul(x.float(), gate_w.T.float())
    up = torch.matmul(x.float(), up_w.T.float())
    import torch.nn.functional as F
    act = (F.silu(gate) * up).clamp(-65500.0, 65500.0).half()
    return torch.matmul(act.float(), down_w.T.float()).half()


# ============================================================
# Self-test (run: python mlp_w8a16_fused_kernel_v3.py)
# ============================================================
if __name__ == "__main__":
    import tilelang
    import torch

    M = 8
    hidden = 16
    intermediate = 16
    block_M = 8
    block_N = 16
    num_stages = 0
    threads = 16
    dtype = "float16"
    ATOL = 1e-2
    RTOL = 1e-2

    kernel = tilelang.compile(
        mlp_w8a16_dq_forward(
            M=M,
            hidden=hidden,
            intermediate=intermediate,
            dtype=dtype,
        )(block_M, block_N, num_stages, threads),
        out_idx=-1,
        target="tpu",
        mode="cmodel",
    )

    torch.manual_seed(0)
    x = (torch.randn(M, hidden, dtype=torch.float16) * 0.02).contiguous()
    gate_w = (torch.randn(intermediate, hidden, dtype=torch.float16) * 0.05).contiguous()
    up_w = (torch.randn(intermediate, hidden, dtype=torch.float16) * 0.05).contiguous()
    down_w = (torch.randn(hidden, intermediate, dtype=torch.float16) * 0.05).contiguous()
    out = torch.zeros(M, hidden, dtype=torch.float16)

    kernel(x, gate_w, up_w, down_w, out)
    print("output:")
    print(out)

    ref = ref_program(x, gate_w, up_w, down_w)
    print("ref:")
    print(ref)

    diff = ref.float() - out.float()
    max_diff = torch.max(torch.abs(diff))
    avg_diff = torch.mean(torch.abs(diff))

    print("\n=== Difference Analysis ===")
    print(f"max diff: {max_diff}")
    print(f"avg diff: {avg_diff}")
    print("check close:")
    print(torch.allclose(out.float(), ref.float(), atol=ATOL, rtol=RTOL))
