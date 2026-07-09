#!/usr/bin/env python3
"""Performance benchmark for MLP v2 kernel (D-tile redundancy eliminated).

Compares TileLang MLP v2 against:
  - TileLang MLP v1 (original, D-tile redundant)
  - PPL estimate (3 × matmul + swi_glu)

Usage:
    PPL_PROJECT_ROOT=... PYTHONPATH=... python benchmark_perf_v2.py pcie
    PPL_PROJECT_ROOT=... PYTHONPATH=... python benchmark_perf_v2.py cmodel
"""

import argparse
import os
import sys
import time

import torch

# Allow import from local dir (torch_ref etc) and project root (tilelang)
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))


def make_matmul_kernel(M, K, N, bM, bN, bK):
    """Factory for dimension-matched matmul benchmark kernel."""
    import tilelang.language as T

    @T.prim_func
    def mk(A: T.Tensor((M, K), "float16"),
           B: T.Tensor((K, N), "float16"),
           C: T.Tensor((M, N), "float16")):
        with T.Kernel(T.ceildiv(N, bN), T.ceildiv(M, bM), is_cpu=True) as (bx, by):
            As = T.alloc_shared((bM, bK), "float16")
            Bs = T.alloc_shared((bK, bN), "float16")
            Ca = T.alloc_shared((bM, bN), "float32")
            T.ppl_fill(Ca, T.float32(0))
            for k in T.serial(T.ceildiv(K, bK)):
                T.ppl_copy(A[by * bM, k * bK], As)
                T.ppl_copy(B[k * bK, bx * bN], Bs)
                T.ppl_gemm(As, Bs, Ca)
            T.ppl_copy(Ca, C[by * bM, bx * bN])
    return mk


def bench_matmul(name, M, K, N, mode="pcie", warmup=5, runs=10):
    """Benchmark single matmul kernel. Returns min time in microseconds."""
    import tilelang

    bM = min(32, M)
    bN = min(128, N)
    bK = min(128, K)

    torch.manual_seed(42)
    A = torch.randn(M, K).half() * 0.1
    B = torch.randn(K, N).half() * 0.1
    C = torch.empty(M, N, dtype=torch.float16)

    print(f"  Matmul {name}: M={M} K={K} N={N}  [{bM},{bN},{bK}]", flush=True)
    kernel = tilelang.compile(
        make_matmul_kernel(M, K, N, bM, bN, bK),
        out_idx=-1, target="tpu", mode=mode)

    for _ in range(warmup):
        kernel(A, B, C)

    # time with perf_counter (includes driver overhead for pcie mode)
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        kernel(A, B, C)
        times.append((time.perf_counter() - t0) * 1e6)

    min_us = min(times)
    return min_us


def bench_mlp_v1(name, M, hidden, intermediate, mode="pcie", warmup=5, runs=10):
    """Benchmark v1 (original) MLP kernel."""
    import tilelang
    from torch_ref import dequant_weight
    from mlp_w8a16_fused_kernel import mlp_w8a16_fused_kernel

    torch.manual_seed(42)
    x = torch.randn(M, hidden).half() * 0.1
    gate_w = torch.randint(-128, 128, (intermediate, hidden), dtype=torch.int8)
    up_w = torch.randint(-128, 128, (intermediate, hidden), dtype=torch.int8)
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

    D_tiles = (hidden + bN - 1) // bN
    M_tiles = (M + bM - 1) // bM
    N_tiles = (intermediate + bN - 1) // bN
    K_tiles = (hidden + bK - 1) // bK

    print(f"  MLP v1  {name}: M={M} H={hidden} I={intermediate} "
          f"D={D_tiles} M={M_tiles} N={N_tiles} K={K_tiles}", flush=True)

    t0 = time.time()
    kernel = tilelang.compile(
        mlp_w8a16_fused_kernel(M, hidden, intermediate,
            block_M=bM, block_N=bN, block_K=bK, block_D=bN),
        out_idx=-1, target="tpu", mode=mode)
    compile_s = time.time() - t0

    output = torch.empty(M, hidden, dtype=torch.float16)
    for _ in range(warmup):
        kernel(x, gw, uw, dw, output)

    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        kernel(x, gw, uw, dw, output)
        times.append((time.perf_counter() - t0) * 1e6)

    min_us = min(times)
    print(f"    compile={compile_s:.1f}s  min={min_us:.0f}us", flush=True)
    return min_us


def bench_mlp_v2(name, M, hidden, intermediate, mode="pcie", warmup=5, runs=10):
    """Benchmark v2 (restructured, no D-tile redundancy) MLP kernel."""
    import tilelang
    from torch_ref import dequant_weight
    from mlp_w8a16_fused_kernel_v2 import mlp_w8a16_fused_kernel_v2

    torch.manual_seed(42)
    x = torch.randn(M, hidden).half() * 0.1
    gate_w = torch.randint(-128, 128, (intermediate, hidden), dtype=torch.int8)
    up_w = torch.randint(-128, 128, (intermediate, hidden), dtype=torch.int8)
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

    D_tiles = (hidden + bN - 1) // bN
    M_tiles = (M + bM - 1) // bM
    N_tiles = (intermediate + bN - 1) // bN
    K_tiles = (hidden + bK - 1) // bK

    # v2 requires an Act buffer for intermediate storage
    act_buffer = torch.empty(M, intermediate, dtype=torch.float16)

    print(f"  MLP v2  {name}: M={M} H={hidden} I={intermediate} "
          f"D={D_tiles} M={M_tiles} N={N_tiles} K={K_tiles} "
          f"Act={act_buffer.numel()*2}B", flush=True)

    t0 = time.time()
    kernel = tilelang.compile(
        mlp_w8a16_fused_kernel_v2(M, hidden, intermediate,
            block_M=bM, block_N=bN, block_K=bK, block_D=bN),
        out_idx=-1, target="tpu", mode=mode)
    compile_s = time.time() - t0

    output = torch.empty(M, hidden, dtype=torch.float16)
    for _ in range(warmup):
        kernel(x, gw, uw, dw, act_buffer, output)

    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        kernel(x, gw, uw, dw, act_buffer, output)
        times.append((time.perf_counter() - t0) * 1e6)

    min_us = min(times)
    print(f"    compile={compile_s:.1f}s  min={min_us:.0f}us", flush=True)
    return min_us, kernel, x, gw, uw, dw, act_buffer


def estimate_ppl_mlp(gate_matmul_us, up_matmul_us, down_matmul_us):
    """Estimate PPL MLP as 3 × matmul + swi_glu(≈20% of matmul)."""
    # PPL: gate matmul + up matmul + swi_glu + down matmul
    # swi_glu ~= 20% of a matmul (empirical estimate from PPL code)
    swi_glu_us = 0.20 * gate_matmul_us
    total = gate_matmul_us + up_matmul_us + swi_glu_us + down_matmul_us
    return total


def main():
    parser = argparse.ArgumentParser(description="MLP v2 Performance Benchmark")
    parser.add_argument("mode", nargs="?", default="cmodel",
                        choices=["cmodel", "pcie"],
                        help="Execution mode (default: cmodel)")
    args = parser.parse_args()

    os.environ.setdefault("PPL_PROJECT_ROOT",
        "/home/tilelanguser12/ppl_v1.4.195-geb2acdd0-20250220")

    # Configs: (name, M, hidden, intermediate)
    configs = [
        ("Tiny",     4,    128,   128),
        ("Stage2",  16,    256,   128),
        ("Stage3",  16,    256,   256),
        ("DSv3-q",   1,   1024,  2752),
    ]

    print("=" * 95)
    print(f"MLP v2 Performance Benchmark (mode={args.mode})")
    print("=" * 95)

    # Phase 0: Run matmul benchmarks for PPL proxy
    print("\n--- Matmul Benchmarks (PPL proxy) ---")
    matmul_times = {}
    for name, M, H, I in configs:
        # Gate/up matmul: (M, H) @ (H, I)^T → (M, I)
        gate_us = bench_matmul(f"{name}-gate", M, H, I, mode=args.mode)
        matmul_times[f"{name}-gate"] = gate_us
        # Down matmul: (M, I) @ (I, H)^T → (M, H)
        down_us = bench_matmul(f"{name}-down", M, I, H, mode=args.mode)
        matmul_times[f"{name}-down"] = down_us

    # Phase 1: MLP benchmarks
    print("\n--- MLP Benchmarks ---")
    results = []

    for name, M, H, I in configs:
        print(f"\n{'='*60}")
        print(f"Config: {name}  M={M} Hidden={H} Intermediate={I}")
        print(f"{'='*60}")

        # v1 benchmark
        v1_us = bench_mlp_v1(name, M, H, I, mode=args.mode)

        # v2 benchmark
        v2_us, v2_kernel, x, gw, uw, dw, act = bench_mlp_v2(
            name, M, H, I, mode=args.mode)

        # PPL estimate
        gate_us = matmul_times[f"{name}-gate"]
        down_us = matmul_times[f"{name}-down"]
        ppl_us = estimate_ppl_mlp(gate_us, gate_us, down_us)

        D_tiles = (H + min(128, H) - 1) // min(128, H)
        results.append({
            'name': name, 'M': M, 'H': H, 'I': I,
            'D_tiles': D_tiles,
            'v1_us': v1_us, 'v2_us': v2_us,
            'gate_us': gate_us, 'down_us': down_us,
            'ppl_us': ppl_us,
        })

    # Phase 2: Summary
    print("\n" + "=" * 95)
    print("SUMMARY: TileLang MLP v2 vs v1 vs PPL")
    print("=" * 95)

    header = (f"{'Config':<10s} {'D':>3s} "
              f"{'v1(us)':>10s} {'v2(us)':>10s} {'PPL(us)':>10s} "
              f"{'v2/v1':>8s} {'v2/PPL':>8s} {'Notes':>20s}")
    print(header)
    print("-" * 95)

    for r in results:
        v2_v1 = f"{r['v2_us']/r['v1_us']:.1f}x" if r['v1_us'] > 0 else "N/A"
        v2_ppl = f"{r['ppl_us']/r['v2_us']:.2f}x" if r['v2_us'] > 0 else "N/A"
        notes = ""
        if r['D_tiles'] <= 2:
            notes = "small model ✅"
        else:
            notes = f"D={r['D_tiles']} no redundancy"

        print(f"{r['name']:<10s} {r['D_tiles']:3d} "
              f"{r['v1_us']:10.0f} {r['v2_us']:10.0f} {r['ppl_us']:10.0f} "
              f"{v2_v1:>8s} {v2_ppl:>8s} {notes:>20s}")

    print()
    print("Notes:")
    print("  - v1: Original fused kernel (D-tile grid, redundant gate+up)")
    print("  - v2: Restructured kernel (gate+up once, D-tile inner loop)")
    print("  - PPL: 3× matmul + swi_glu estimate (matmul from TileLang proxy)")
    print("  - v2/PPL > 1.0 = TileLang faster than PPL")
    print("  - PerfCounter includes PCIe driver sync (~200us overhead for small kernels)")
    print("  - For accurate timing, refer to PPL runtime 'Average execution time' output")

    print(f"\n{'='*95}")
    print("Benchmark complete.")
    print(f"{'='*95}")


if __name__ == "__main__":
    main()
