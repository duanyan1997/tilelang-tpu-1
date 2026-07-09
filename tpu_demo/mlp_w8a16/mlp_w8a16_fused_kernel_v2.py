# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Fused W8A16 MLP kernel v2 — D-tile redundancy eliminated.

Key difference from v1:
  v1: Grid = (D_tiles, M_tiles). Each grid block redundantly computes full
      gate+up+SiLU, causing D_tiles× redundant GEMMs. Fast for small models
      but 6.6× slower than PPL for DSv3 (8 D-tiles).

  v2: Grid = (M_tiles,). Gate+up+SiLU computed ONCE for all N-tiles and
      stored to an intermediate Act buffer (global memory). Down projection
      then loops over D-tiles serially, reading from the Act buffer.
      Eliminates redundant gate+up computation entirely.

Tradeoff:
  - Extra global memory traffic for Act buffer (M × intermediate × 2 bytes).
    For DSv3 (M=1,I=2752): ~5.5KB — negligible.
  - D-tiles serial (inner loop) instead of in grid, but gate+up runs once
    instead of D_tiles times — net win for D_tiles ≥ 2.

SiLU steps (12): backup → negate → upper-bound clamp → exp → add → div → mul → min/max clamp.
"""

import tilelang.language as T


def mlp_w8a16_fused_kernel_v2(
    M, hidden, intermediate,
    block_M=32, block_N=128, block_K=128, block_D=128,
    dtype="float16",
):
    """Generate a fused MLP kernel v2 (no D-tile redundancy).

    Computes: Output[M, hidden] = down(silu(gate(x)) * up(x))

    The caller must provide an Act buffer of shape (M, intermediate) in fp16
    for intermediate storage between the gate/up/SiLU and down phases.

    Parameters
    ----------
    M : int
        Batch/sequence dimension.
    hidden : int
        Input and output feature dimension.
    intermediate : int
        Intermediate MLP dimension.
    block_M : int
        Tile size for M dimension. Default 32.
    block_N : int
        Tile size for intermediate (N) dimension. Default 128.
    block_K : int
        Tile size for K accumulation dimension. Default 128.
    block_D : int
        Tile size for output hidden (D) dimension. Must equal block_N.
    dtype : str
        Data type for activations and weights. Default "float16".
    """
    assert block_D == block_N, (
        "block_D must equal block_N for W_shared buffer reuse. "
        f"Got block_D={block_D}, block_N={block_N}"
    )

    accum_dtype = "float32"
    M_tiles = T.ceildiv(M, block_M)
    N_tiles = T.ceildiv(intermediate, block_N)
    K_tiles = T.ceildiv(hidden, block_K)
    D_tiles = T.ceildiv(hidden, block_D)

    @T.prim_func
    def main_kernel_inner(
        X: T.Tensor((M, hidden), dtype),
        W_gate: T.Tensor((intermediate, hidden), dtype),
        W_up: T.Tensor((intermediate, hidden), dtype),
        W_down: T.Tensor((hidden, intermediate), dtype),
        Act: T.Tensor((M, intermediate), dtype),
        Output: T.Tensor((M, hidden), dtype),
    ):
        # Grid: M-tile only (no D-tile at grid level → no redundancy).
        with T.Kernel(M_tiles, is_cpu=True) as (by,):

            # --- Activation tile (block_M × block_K, fp16) ---
            A_shared = T.alloc_shared((block_M, block_K), dtype)

            # --- Weight tile (block_N × block_K, fp16) — shared by gate/up/down ---
            W_shared = T.alloc_shared((block_N, block_K), dtype)

            # --- Gate / Up accumulators (per N-tile) ---
            gate_accum = T.alloc_shared((block_M, block_N), accum_dtype)
            up_accum = T.alloc_shared((block_M, block_N), accum_dtype)

            # --- GEMM / SiLU / down scratch ---
            C_temp = T.alloc_shared((block_M, block_N), accum_dtype)

            # --- SiLU: exp work buffers ---
            exp_work0 = T.alloc_shared((block_M, block_N), accum_dtype)
            exp_work1 = T.alloc_shared((block_M, block_N), accum_dtype)
            exp_coeff = T.alloc_shared((64, 32), accum_dtype)
            exp_table = T.alloc_shared((64, 192), accum_dtype)

            # --- Down accumulation buffer (reuses gate_accum after Phase 1) ---
            down_accum = T.alloc_shared((block_M, block_D), accum_dtype)

            # ============================================================
            # Phase 1: gate+up+SiLU → Act buffer (computed ONCE).
            # ============================================================
            for n_tile in T.serial(N_tiles):
                T.ppl_fill(gate_accum, T.float32(0))
                T.ppl_fill(up_accum, T.float32(0))

                # K-dimension accumulation for gate and up
                for k_tile in T.serial(K_tiles):
                    T.ppl_copy(X[by * block_M, k_tile * block_K], A_shared)

                    # Gate: gate_accum += A @ W_gate^T
                    T.ppl_copy(W_gate[n_tile * block_N, k_tile * block_K], W_shared)
                    T.ppl_gemm(A_shared, W_shared, C_temp, transpose_B=True)
                    T.ppl_add(gate_accum, gate_accum, C_temp)

                    # Up: up_accum += A @ W_up^T
                    T.ppl_copy(W_up[n_tile * block_N, k_tile * block_K], W_shared)
                    T.ppl_gemm(A_shared, W_shared, C_temp, transpose_B=True)
                    T.ppl_add(up_accum, up_accum, C_temp)

                # =============================================
                # SiLU(gate_accum) * up_accum (on-NPU, local)
                # =============================================
                # Step 1: Backup gate → C_temp
                T.ppl_copy(gate_accum, C_temp)
                # Step 2: exp_work0 = -gate
                T.ppl_mul_C(exp_work0, gate_accum, T.float32(-1.0))
                # Step 2b: Clamp -gate to 88.72 = ln(FLT_MAX) to prevent fp32 overflow
                T.ppl_fill(exp_work1, T.float32(88.72))
                T.ppl_min(exp_work0, exp_work0, exp_work1)
                # Step 3: exp_work0 = exp(-gate)
                T.ppl_exp2(exp_work0, exp_work1, gate_accum, exp_coeff, exp_table)
                # Step 4: exp_work1 = exp(-gate) + 1
                T.ppl_add_C(exp_work1, exp_work0, T.float32(1.0))
                # Step 5: gate_accum = gate / (exp(-gate) + 1) = silu(gate)
                T.ppl_div(gate_accum, C_temp, exp_work1)
                # Step 6: C_temp = silu(gate) * up
                T.ppl_mul(C_temp, gate_accum, up_accum)

                # Step 7: Clamp to fp16 representable range [-65500, 65500]
                fp16_max = T.float32(65500.0)
                T.ppl_fill(exp_work0, fp16_max)
                T.ppl_min(exp_work1, C_temp, exp_work0)
                T.ppl_fill(exp_work0, T.float32(-65500.0))
                T.ppl_max(C_temp, exp_work1, exp_work0)

                # Store to Act buffer (fp32 → fp16 via A_shared)
                T.ppl_copy(C_temp, A_shared)
                T.ppl_copy(A_shared, Act[by * block_M, n_tile * block_N])

            # ============================================================
            # Phase 2: Down projection (D-tile serial loop).
            # Reads pre-computed Act from global memory.
            # ============================================================
            for d_tile in T.serial(D_tiles):
                T.ppl_fill(down_accum, T.float32(0))

                for n_tile in T.serial(N_tiles):
                    # Load pre-computed SiLU(gate)*up for this N-tile
                    T.ppl_copy(Act[by * block_M, n_tile * block_N], A_shared)
                    # Load W_down slice for this D-tile, N-tile
                    T.ppl_copy(
                        W_down[d_tile * block_D, n_tile * block_N], W_shared)
                    T.ppl_gemm(A_shared, W_shared, C_temp, transpose_B=True)
                    T.ppl_add(down_accum, down_accum, C_temp)

                # Cast and store output
                # Reuse A_shared (free after N-tile loop) as fp16 output buffer
                T.ppl_copy(down_accum, A_shared)
                T.ppl_copy(A_shared, Output[by * block_M, d_tile * block_D])

    return main_kernel_inner
