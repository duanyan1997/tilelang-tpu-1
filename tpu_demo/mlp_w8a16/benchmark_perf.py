#!/usr/bin/env python3
"""性能对比: TileLang MLP vs PPL 手写 SwiGLU 指令估算.

Phase B 核心脚本 — 测量 TileLang MLP kernel 执行时间，估算 PPL 手写方案的指令数。
用法:
    python benchmark_perf.py cmodel       # cmodel 仿真（安全，不需要硬件）
    python benchmark_perf.py pcie         # 实卡测试
"""

import argparse
import os
import sys
import time

import torch


def estimate_ppl_instructions(M, hidden, intermediate):
    """基于 PPL swi_glu_ref.c 的算法估算指令数和 tile 遍历量.

    PPL 方案: 3 次独立 matmul launch + 1 次 swi_glu launch
    - matmul: gate_proj + up_proj + down_proj
    - swi_glu: SiLU + element-wise multiply

    TileLang 方案: 1 次融合 kernel launch
    - 3 matmul + SiLU + multiply 全在一个 kernel 里

    PPL swi_glu 每 64×16 tile: ~20 条 PPL 指令 (第 108-186 行)
    TileLang SiLU 每 32×128 tile: ~10 条 PPL 指令 (第 135-156 行)
    """
    bM = 32
    bN = 128
    bK = 128

    m_tiles = max(1, (M + bM - 1) // bM)
    n_tiles = max(1, (intermediate + bN - 1) // bN)
    k_tiles = max(1, (hidden + bK - 1) // bK)
    d_tiles = max(1, (hidden + bN - 1) // bN)

    # PPL 每 tile (64×16): ~20 PPL 指令
    ppl_silu_ops_per_tile = 20
    ppl_tiles_per_N_tile = (bM * bN) / (64 * 16)  # 我们的 tile vs PPL tile 的比例
    total_ppl_silu_ops = int(ppl_silu_ops_per_tile * m_tiles * n_tiles * ppl_tiles_per_N_tile)

    # TileLang 每 tile (32×128): ~10 PPL 指令
    tl_silu_ops_per_tile = 10
    total_tl_silu_ops = tl_silu_ops_per_tile * m_tiles * n_tiles

    # DMA 操作数: 每个 tile 需要 DMA load/store
    ppl_dma_ops = 3 * m_tiles * n_tiles * k_tiles + m_tiles * n_tiles + m_tiles * d_tiles * n_tiles * 2
    tl_dma_ops = m_tiles * n_tiles * k_tiles * 2 + m_tiles * n_tiles + d_tiles * m_tiles * n_tiles

    return {
        'M': M, 'hidden': hidden, 'intermediate': intermediate,
        'm_tiles': m_tiles, 'n_tiles': n_tiles, 'k_tiles': k_tiles, 'd_tiles': d_tiles,
        'total_tiles': m_tiles * n_tiles * max(k_tiles, d_tiles),
        'ppl_silu_ops': total_ppl_silu_ops,
        'tl_silu_ops': total_tl_silu_ops,
        'ppl_launches': 4,   # gate matmul + up matmul + swi_glu + down matmul
        'tl_launches': 1,     # fused kernel
        'ppl_dma_roundtrips': 4,  # 每个 launch 有 DMA 往返
        'tl_dma_roundtrips': 1,
    }


def benchmark_tilelang_mlp(M, hidden, intermediate, mode="cmodel", warmup=3, runs=10):
    """实测 TileLang MLP kernel 执行时间."""
    from torch_ref import dequant_weight
    from mlp_w8a16_fused_kernel import mlp_w8a16_fused_kernel
    import tilelang

    torch.manual_seed(42)
    x = torch.randn(M, hidden).half() * 0.1
    gate_w = torch.randint(-128, 128, (intermediate, hidden), dtype=torch.int8)
    up_w   = torch.randint(-128, 128, (intermediate, hidden), dtype=torch.int8)
    down_w = torch.randint(-128, 128, (hidden, intermediate), dtype=torch.int8)

    def _make_s(s1, s2):
        return (torch.rand((s1 + 127) // 128, (s2 + 127) // 128).half() + 0.5) * 0.1

    s_gate = _make_s(intermediate, hidden)
    s_up = _make_s(intermediate, hidden)
    s_down = _make_s(hidden, intermediate)

    gw = dequant_weight(gate_w, s_gate)
    uw = dequant_weight(up_w, s_up)
    dw = dequant_weight(down_w, s_down)

    bM = min(32, M)
    bN = min(128, intermediate)
    bK = min(128, hidden)

    print(f"    Compiling (M={M}, H={hidden}, I={intermediate}, "
          f"bM={bM}, bN={bN}, bK={bK})...", end=" ", flush=True)
    t0 = time.time()
    kernel = tilelang.compile(
        mlp_w8a16_fused_kernel(M, hidden, intermediate,
            block_M=bM, block_N=bN, block_K=bK, block_D=bN),
        out_idx=-1, target="tpu", mode=mode)
    compile_time = time.time() - t0
    print(f"done ({compile_time:.1f}s)")

    output = torch.empty(M, hidden, dtype=torch.float16)

    # Warmup
    for _ in range(warmup):
        kernel(x, gw, uw, dw, output)

    # 计时 — 注意: perf_counter 在 PCIe 模式下包含了 DMA sync 和 driver 开销，
    # 对于小 kernel 会显著高估。实卡执行时间以 PPL runtime 内部打印的
    # "Single kernel execution time" 为准。
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        kernel(x, gw, uw, dw, output)
        elapsed = (time.perf_counter() - t0) * 1e6  # us
        times.append(elapsed)

    times_sorted = sorted(times)
    return {
        'compile_s': compile_time,
        'mean_us': sum(times) / len(times),
        'min_us': times_sorted[0],
        'max_us': times_sorted[-1],
        'mean_ms': sum(times) / len(times) / 1000,
    }


def main():
    parser = argparse.ArgumentParser(description="TileLang MLP 性能基准测试")
    parser.add_argument("mode", nargs="?", default="cmodel",
                        choices=["cmodel", "pcie", "estimate"],
                        help="运行模式 (default: cmodel)")
    args = parser.parse_args()

    os.environ.setdefault("PPL_PROJECT_ROOT",
                          "/home/tilelanguser12/ppl_v1.4.195-geb2acdd0-20250220")

    configs = [
        # (name, M, hidden, intermediate)
        ("decode-T",   1,    128,   128),
        ("decode-S",   1,   1024,  2752),
        ("decode-M",   1,   4096, 11008),
        ("prefill-S",  16,   128,   128),
        ("prefill-M",  16,  1024,  2752),
        ("prefill-L",  32,  2048,  5504),
    ]

    print(f"{'='*90}")
    print(f"Phase B: 性能对比 (mode={args.mode})")
    print(f"{'='*90}")

    if args.mode == "estimate":
        print(f"\n{'Name':<14s} {'M':>4s} {'H':>7s} {'I':>7s} "
              f"{'m_tiles':>8s} {'n_tiles':>8s} {'k_tiles':>8s} {'d_tiles':>8s} "
              f"{'total_tiles':>12s} {'PPLaunches':>10s} {'TLLaunches':>10s}")
        print("-" * 90)
        for name, M, H, I in configs:
            e = estimate_ppl_instructions(M, H, I)
            print(f"{name:<14s} {M:4d} {H:7d} {I:7d} "
                  f"{e['m_tiles']:8d} {e['n_tiles']:8d} {e['k_tiles']:8d} {e['d_tiles']:8d} "
                  f"{e['total_tiles']:12d} {e['ppl_launches']:10d} {e['tl_launches']:10d}")
        print()
        print("结论: TileLang 方案 launch 次数少 75% (1 vs 4)，省去 3 次 DMA 往返。")
        print("      融合 kernel 避免了 CPU→TPU→CPU 的中间数据搬移。")
    else:
        print(f"\n{'Name':<14s} {'M':>4s} {'H':>7s} {'I':>7s} "
              f"{'Compile':>7s} {'Mean(us)':>12s} {'Min(us)':>12s} {'Max(us)':>12s} "
              f"{'Tiles':>8s} {'PPLe(op)':>10s} {'TLe(op)':>10s}")
        print("-" * 120)

        for name, M, H, I in configs:
            # 跳过 cmodel 上太大的测试
            if args.mode == "cmodel" and H * I * max(M, 1) > 5_000_000:
                print(f"{name:<14s} {'(skip: too large for cmodel)':>40s}")
                continue

            try:
                b = benchmark_tilelang_mlp(M, H, I, mode=args.mode, warmup=2, runs=5)
            except Exception as e:
                print(f"{name:<14s} {'(ERROR: ' + str(e)[:40] + ')':>40s}")
                continue
            e = estimate_ppl_instructions(M, H, I)
            print(f"{name:<14s} {M:4d} {H:7d} {I:7d} "
                  f"{b['compile_s']:6.1f}s {b['mean_us']:12.1f} {b['min_us']:12.1f} "
                  f"{b['max_us']:12.1f} {e['total_tiles']:8d} "
                  f"{e['ppl_silu_ops']:10d} {e['tl_silu_ops']:10d}")

        print()
        print("注:")
        print("  - cmodel 时间为软件仿真，真实硬件快 100-1000×")
        print("  - PPLe(op) = PPL swi_glu 估算指令数 (每 tile 20 条 × tile 数)")
        print("  - TLe(op) = TileLang SiLU 估算指令数 (每 tile 10 条 × tile 数)")
        print("  - TileLang launch 次数: 1, PPL launch 次数: 4")
        print("  - 省去的 3 次 launch 在 decode (M=1) 场景下优势最大")

    print(f"\n{'='*90}")
    print("Phase B 完成")
    print(f"{'='*90}")


if __name__ == "__main__":
    main()
