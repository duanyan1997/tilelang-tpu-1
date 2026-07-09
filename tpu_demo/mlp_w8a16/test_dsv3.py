# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""DeepSeek-V3 Dense MLP dimensions — cmodel + pcie verification."""

import os, sys, time
import torch
from tpu_demo.mlp_w8a16.torch_ref import dequant_weight, mlp_w8a16_dq_forward_ref
from tpu_demo.mlp_w8a16.mlp_w8a16_fused_kernel import mlp_w8a16_fused_kernel
import tilelang


def test_dsv3(name, M, hidden, intermediate, mode="cmodel", blocksize=128):
    print(f"\n{'='*60}")
    print(f"DSv3 {name}: M={M} hidden={hidden} intermediate={intermediate} mode={mode}")
    print(f"{'='*60}")

    torch.manual_seed(42)
    x = torch.randn(M, hidden).half() * 0.02  # Smaller scale for deeper net

    gate_w = torch.randint(-128, 128, (intermediate, hidden), dtype=torch.int8)
    up_w = torch.randint(-128, 128, (intermediate, hidden), dtype=torch.int8)
    down_w = torch.randint(-128, 128, (hidden, intermediate), dtype=torch.int8)

    gate_s = (torch.rand((intermediate+127)//128, (hidden+127)//128).half() + 0.5) * 0.05
    up_s = (torch.rand((intermediate+127)//128, (hidden+127)//128).half() + 0.5) * 0.05
    down_s = (torch.rand((hidden+127)//128, (intermediate+127)//128).half() + 0.5) * 0.05

    print("Dequantizing weights...")
    gate_w_fp16 = dequant_weight(gate_w, gate_s, blocksize)
    up_w_fp16 = dequant_weight(up_w, up_s, blocksize)
    down_w_fp16 = dequant_weight(down_w, down_s, blocksize)

    block_M = min(32, M)  # support block_M=32 after buffer optimizations
    block_N = min(128, intermediate)
    block_K = min(128, hidden)
    block_D = block_N

    n_tiles = (intermediate + block_N - 1) // block_N
    k_tiles = (hidden + block_K - 1) // block_K
    d_tiles = (hidden + block_D - 1) // block_D
    print(f"Tiles: N={n_tiles} K={k_tiles} D={d_tiles} (total ops ~{n_tiles*k_tiles*d_tiles})")

    print("Compiling kernel...")
    t0 = time.time()
    kernel = tilelang.compile(
        mlp_w8a16_fused_kernel(M, hidden, intermediate,
            block_M=block_M, block_N=block_N, block_K=block_K, block_D=block_D),
        out_idx=-1, target="tpu", mode=mode,
    )
    compile_time = time.time() - t0
    print(f"Compile time: {compile_time:.1f}s")

    output = torch.zeros(M, hidden).half()
    print("Running kernel...")
    t0 = time.time()
    kernel(x, gate_w_fp16, up_w_fp16, down_w_fp16, output)
    tpu_time = time.time() - t0
    print(f"TPU time: {tpu_time*1000:.1f} ms")

    print("Computing reference (fp16-matched)...")
    t0 = time.time()
    # Use fp16 GEMM reference to match kernel's fp16 compute path.
    # The kernel does: fp16 x @ fp16 W^T with fp32 accum → fp32 SiLU → fp16 clamp → fp16 GEMM.
    gw_fp16 = dequant_weight(gate_w, gate_s, blocksize)
    uw_fp16 = dequant_weight(up_w, up_s, blocksize)
    dw_fp16 = dequant_weight(down_w, down_s, blocksize)
    gate_fp16 = torch.matmul(x, gw_fp16.T)
    up_fp16 = torch.matmul(x, uw_fp16.T)
    act_fp16 = (torch.nn.functional.silu(gate_fp16.float()) * up_fp16.float())
    act_fp16 = act_fp16.clamp(-65500.0, 65500.0).half()
    ref = torch.matmul(act_fp16, dw_fp16.T)
    ref_time = time.time() - t0

    out_f32, ref_f32 = output.float(), ref.float()
    max_diff = (out_f32 - ref_f32).abs().max().item()
    avg_diff = (out_f32 - ref_f32).abs().mean().item()
    inf_n = torch.isinf(output).sum().item()
    nan_n = torch.isnan(output).sum().item()

    print(f"Output[0,:6]: {output[0,:6]}")
    print(f"Ref[0,:6]:    {ref[0,:6]}")
    print(f"Max diff: {max_diff:.6f}  Avg diff: {avg_diff:.6f}  INF={inf_n} NaN={nan_n}")
    passed = inf_n == 0 and nan_n == 0 and max_diff < 128.0
    print(f"PASS: {passed}")
    return passed


# 运行入口已统一到 run_mlp.py
# 用法:
#   python run_mlp.py --mode cmodel --preset dsv3    # DSv3 尺寸测试
# 本文件保留 test_dsv3 函数，供 run_mlp.py import 使用
