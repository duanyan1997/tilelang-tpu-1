#!/usr/bin/env python3
"""SiLU 精度对比: TileLang vs PPL算法模拟 vs PyTorch ground truth.

Phase A 核心脚本 — 定量对比三种 SiLU 实现的精度差异，逐步骤定位差异来源。

用法:
    python compare_silu_accuracy.py           # 纯 SiLU 对比（不涉及 TPU）
    python compare_silu_accuracy.py cmodel    # 纯 SiLU + 全 MLP 对比（cmodel）
    python compare_silu_accuracy.py pcie      # 纯 SiLU + 全 MLP 对比（实卡）
"""

import sys
import torch
import torch.nn.functional as F


# ============================================================
# 第一部分: PPL 算法的 PyTorch 精确复现
# ============================================================

def ppl_silu_step_by_step(x_fp32):
    """用 PyTorch 逐步骤模拟 PPL swi_glu_ref.c 的 exp + div 算法.

    PPL 算法 (swi_glu_ref.c 第 108-186 行):
      silu(x) = x * sigmoid(x) = x / (1 + e^(-x))

    PPL 用整数/小数分解计算 exp:
      e^x = 2^(x * log2(e))
      令 k  = floor(x * log2(e))     ← 整数部分
      令 f  = x - k * ln(2)          ← 小数部分, f ∈ [0, ln(2)]
      则 e^x = 2^f * 2^k  (泰勒级数算 2^f, 移位算 2^k)

    输入: x [C, W] fp32
    返回: {'silu': ..., 'steps': {步骤名: 中间值}}
    """
    steps = {}

    # Step 3: x_neg = -x
    x_neg = x_fp32 * (-1.0)
    steps['neg'] = x_neg

    # Step 4: maxc = max(x_neg, -3.4028e+35)  — 防下溢
    maxc = torch.clamp(x_neg, min=-3.4028e+35)
    steps['maxc'] = maxc

    # Step 6: fp = maxc * log2(e)
    fp = maxc * 1.44269502
    steps['fp'] = fp

    # Step 7: floor_val = floor(fp)
    floor_val = torch.floor(fp)
    steps['floor'] = floor_val

    # Step 8: int_times_ln2 = floor_val * ln(2)
    int_times_ln2 = floor_val * 0.69314718
    steps['int_ln2'] = int_times_ln2

    # Step 9: frac = maxc - int_times_ln2
    frac = maxc - int_times_ln2
    steps['frac'] = frac

    # Step 14: exp2_frac = 2^frac (PyTorch exp2 模拟 PPL 泰勒级数)
    exp2_frac = torch.exp2(frac)
    steps['exp2_frac'] = exp2_frac

    # Step 15: exp_x = exp2_frac * 2^floor_val
    exp_x = exp2_frac * torch.exp2(floor_val)
    steps['exp_x'] = exp_x

    # Step 16: exp_x + 1
    exp_x_plus_1 = exp_x + 1.0
    steps['exp1'] = exp_x_plus_1

    # Step 17: silu = x / (exp_x + 1)  — 两种除法
    silu_regular = x_fp32 / exp_x_plus_1
    steps['silu'] = silu_regular

    return {'silu': silu_regular, 'steps': steps}


def tilelang_silu_step_by_step(gate_accum):
    """用 PyTorch 逐步骤模拟 TileLang SiLU 算法.

    TileLang 算法 (mlp_w8a16_fused_kernel.py 第 137-156 行):
      silu(x) = x / (1 + exp(-x))   ← 直接用硬件 tpu_bdc_fp32_exp 查表

    输入: gate_accum [M, N] fp32
    返回: {'silu': ..., 'steps': {步骤名: 中间值}}
    """
    steps = {}

    # Step 1: C_temp = gate_accum (backup)
    C_temp = gate_accum.clone()
    steps['backup'] = C_temp

    # Step 2: exp_work0 = -gate_accum
    exp_work0 = gate_accum * (-1.0)
    steps['neg'] = exp_work0

    # Step 3: exp_work0 = exp(-gate_accum)  ← 硬件 exp
    # NOTE: ppl_exp2 calls tpu_bdc_fp32_exp which computes e^x (natural exp),
    # NOT 2^x. Despite the "exp2" name.  See customize.py:312-313.
    exp_work0 = torch.exp(exp_work0)  # exp(-gate) = e^(-gate)
    steps['exp'] = exp_work0

    # Step 4: exp_work1 = exp_work0 + 1
    exp_work1 = exp_work0 + 1.0
    steps['exp1'] = exp_work1

    # Step 5: gate_accum = C_temp / exp_work1  ← 普通除法
    gate_accum = C_temp / exp_work1
    steps['silu'] = gate_accum

    return {'silu': gate_accum, 'steps': steps}


# ============================================================
# 第二部分: 对比测试
# ============================================================

def compare_silu(name, shape, x_range=(-10.0, 10.0), seed=42):
    """对同一个输入 x，对比三个版本的 SiLU.

    - ground_truth: torch.float64 F.silu(x)
    - ppl_sim:      用 PyTorch 模拟 PPL 算法 (fp32)
    - tl_sim:       用 PyTorch 模拟 TileLang 算法 (fp32)

    报告每个版本 vs ground truth 的 max/mean diff，以及 PPL vs TL 的交叉 diff。
    """
    torch.manual_seed(seed)
    M, N = shape
    x = torch.rand(M, N) * (x_range[1] - x_range[0]) + x_range[0]

    # --- Ground truth: float64 ---
    x64 = x.double()
    gt_silu = F.silu(x64)

    # --- PPL 模拟: float32 ---
    ppl_out = ppl_silu_step_by_step(x.float())
    ppl_diff = (ppl_out['silu'].double() - gt_silu).abs()

    # --- TileLang 模拟: float32 ---
    tl_out = tilelang_silu_step_by_step(x.float())
    tl_diff = (tl_out['silu'].double() - gt_silu).abs()

    # --- PPL vs TileLang ---
    cross_diff = (ppl_out['silu'] - tl_out['silu']).abs()

    # --- 逐步骤差异定位: exp 步骤 ---
    # PPL computes e^(-x) via identity: 2^(x*log2(e)) = e^x
    #   e^(-x) = 2^(-x * log2(e)) = 2^frac * 2^floor
    # TL computes e^(-x) directly via torch.exp / hardware tpu_bdc_fp32_exp
    exp_ppl = ppl_out['steps']['exp2_frac'] * torch.exp2(ppl_out['steps']['floor'])
    exp_tl = tl_out['steps']['exp']
    exp_cross = (exp_ppl - exp_tl).abs()

    # --- 逐步骤差异定位: div 步骤 ---
    # PPL 用 x / (exp_x + 1), TL 用 gate / (exp(-gate) + 1)
    # 两者数学等价（都是 x / (1 + e^(-x))），但数值路径不同
    div_ppl = ppl_out['steps']['silu']
    div_tl = tl_out['steps']['silu']
    div_cross = (div_ppl - div_tl).abs()

    print(f"\n{'='*60}")
    print(f"Test: {name}  shape={shape}  x_range={x_range}")
    print(f"{'='*60}")
    print(f"  PPL sim vs GT:       max={ppl_diff.max():.8e}  mean={ppl_diff.mean():.8e}")
    print(f"  TL  sim vs GT:       max={tl_diff.max():.8e}  mean={tl_diff.mean():.8e}")
    print(f"  PPL vs TL  (silu):   max={cross_diff.max():.8e}  mean={cross_diff.mean():.8e}")
    print(f"  PPL vs TL  (exp):    max={exp_cross.max():.8e}  mean={exp_cross.mean():.8e}")
    print(f"  PPL vs TL  (div):    max={div_cross.max():.8e}  mean={div_cross.mean():.8e}")

    # 判断差异主要来源
    if exp_cross.max() > div_cross.max() * 2:
        source = "exp (PPL taylor vs TL hardware lookup)"
    elif div_cross.max() > exp_cross.max() * 2:
        source = "div (不同数值路径的累积误差)"
    else:
        source = "exp + div 都有贡献"
    print(f"  差异主要来源: {source}")

    return {
        'ppl_vs_gt_max': ppl_diff.max().item(),
        'ppl_vs_gt_mean': ppl_diff.mean().item(),
        'tl_vs_gt_max': tl_diff.max().item(),
        'tl_vs_gt_mean': tl_diff.mean().item(),
        'ppl_vs_tl_max': cross_diff.max().item(),
        'ppl_vs_tl_mean': cross_diff.mean().item(),
        'exp_cross_max': exp_cross.max().item(),
        'div_cross_max': div_cross.max().item(),
    }


def compare_div_alone():
    """单独对比 PPL tunable_div vs TileLang 普通 div 的精度差异.

    tunable_div 是 PPL 的高精度除法（precision=3），
    普通 div 是 TileLang 当前使用的 tpu_bdc_fp_div.
    """
    print(f"\n{'='*60}")
    print("除法精度单独对比: PPL tunable_div vs 普通 div")
    print(f"{'='*60}")

    torch.manual_seed(42)
    shapes = [(32, 128), (1, 11008)]
    for shape in shapes:
        a = torch.randn(shape) * 5.0   # 被除数
        b = torch.exp(torch.randn(shape) * 2.0) + 0.1  # 除数 (正数，类似 1+exp(-x))

        # PyTorch 的 / 是 IEEE 754 标准除法，精度接近 tunable_div
        # 普通硬件 div 精度稍低
        # 这里用 float64 做 ground truth，float32 / 做 tunable_div 近似
        gt = (a.double() / b.double()).float()
        regular = a / b  # float32 普通除法
        diff = (regular - gt).abs()

        print(f"  shape={shape}: max={diff.max():.8e}  mean={diff.mean():.8e}  "
              f"rel_max={((diff / gt.abs().clamp(min=1e-10)).max()):.8e}")


# ============================================================
# 第三部分: 全 MLP 对比
# ============================================================

def compare_mlp_full(name, M, hidden, intermediate, mode="cmodel", seed=42):
    """全 MLP 对比: TileLang kernel vs PyTorch 参考（标准 SiLU 和 PPL 模拟 SiLU）."""
    from torch_ref import dequant_weight
    from mlp_w8a16_fused_kernel import mlp_w8a16_fused_kernel
    import tilelang

    torch.manual_seed(seed)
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

    # --- TileLang kernel ---
    bM = min(32, M)
    bN = min(128, intermediate)
    bK = min(128, hidden)
    kernel = tilelang.compile(
        mlp_w8a16_fused_kernel(M, hidden, intermediate,
            block_M=bM, block_N=bN, block_K=bK, block_D=bN),
        out_idx=-1, target="tpu", mode=mode)
    output_tl = torch.empty(M, hidden, dtype=torch.float16)
    kernel(x, gw, uw, dw, output_tl)

    # --- PyTorch 参考: 标准 SiLU ---
    gate = torch.matmul(x.float(), gw.T.float())
    up = torch.matmul(x.float(), uw.T.float())
    act_std = F.silu(gate) * up
    act_std = act_std.clamp(-65500, 65500).half()
    ref_std = torch.matmul(act_std.float(), dw.T.float()).half()

    # --- PyTorch 参考: PPL 模拟 SiLU ---
    ppl_silu_result = ppl_silu_step_by_step(gate.float())
    act_ppl = ppl_silu_result['silu'] * up
    act_ppl = act_ppl.clamp(-65500, 65500).half()
    ref_ppl = torch.matmul(act_ppl.float(), dw.T.float()).half()

    diff_std = (output_tl.float() - ref_std.float()).abs()
    diff_ppl = (output_tl.float() - ref_ppl.float()).abs()

    has_inf = torch.isinf(output_tl).any().item()
    has_nan = torch.isnan(output_tl).any().item()

    print(f"\n{'='*60}")
    print(f"MLP Full: {name}  M={M} H={hidden} I={intermediate} mode={mode}")
    print(f"{'='*60}")
    print(f"  output[0,:5]: {output_tl[0,:5]}")
    print(f"  ref_std[0,:5]:  {ref_std[0,:5]}")
    print(f"  ref_ppl[0,:5]:  {ref_ppl[0,:5]}")
    print(f"  TL vs ref(std SiLU):  max={diff_std.max():.4f}  mean={diff_std.mean():.4f}")
    print(f"  TL vs ref(PPL SiLU):  max={diff_ppl.max():.4f}  mean={diff_ppl.mean():.4f}")
    print(f"  INF={has_inf}  NaN={has_nan}")

    return {
        'tl_vs_std_max': diff_std.max().item(),
        'tl_vs_std_mean': diff_std.mean().item(),
        'tl_vs_ppl_max': diff_ppl.max().item(),
        'tl_vs_ppl_mean': diff_ppl.mean().item(),
    }


# ============================================================
# main
# ============================================================

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "none"

    # ======== 纯 SiLU 精度对比 ========
    print("=" * 70)
    print("Phase A.1: 纯 SiLU 精度对比")
    print("  PPL 算法 (taylor e^x + tunable_div) vs TileLang 算法 (硬件 e^x + 普通 div)")
    print("  Ground truth: PyTorch float64 F.silu()")
    print("=" * 70)

    results_silu = []
    test_configs = [
        ("small-neg",    (32, 128), (-10, 0)),
        ("small-pos",    (32, 128), (0, 10)),
        ("small-mix",    (32, 128), (-10, 10)),
        ("large-neg",    (32, 128), (-100, 0)),
        ("large-mix",    (32, 128), (-100, 100)),
        ("DSv3-decode",  (1, 11008), (-10, 10)),
    ]
    for name, shape, rng in test_configs:
        r = compare_silu(name, shape, rng)
        results_silu.append((name, r))

    # ---- SiLU 汇总 ----
    print(f"\n{'='*70}")
    print("SiLU 精度对比汇总")
    print(f"{'='*70}")
    print(f"{'Name':<16s} {'PPL_vs_GT':>11s} {'TL_vs_GT':>11s} "
          f"{'PPL_vs_TL':>11s} {'exp_cross':>11s} {'div_cross':>11s}")
    print("-" * 70)
    for name, r in results_silu:
        print(f"{name:<16s} {r['ppl_vs_gt_max']:11.8f} {r['tl_vs_gt_max']:11.8f} "
              f"{r['ppl_vs_tl_max']:11.8f} {r['exp_cross_max']:11.8f} "
              f"{r['div_cross_max']:11.8f}")

    # ---- 除法单独对比 ----
    compare_div_alone()

    # ======== 全 MLP 对比 ========
    if mode in ("cmodel", "pcie"):
        print(f"\n{'='*70}")
        print(f"Phase A.2: 全 MLP 对比 (mode={mode})")
        print("  TileLang 融合 kernel vs ref(std SiLU) vs ref(PPL SiLU)")
        print(f"{'='*70}")

        results_mlp = []
        mlp_configs = [
            ("tiny",    4,  128,  128),
            ("small",   16, 256,  256),
        ]
        for name, M, H, I in mlp_configs:
            r = compare_mlp_full(name, M, H, I, mode=mode)
            results_mlp.append((name, r))

        print(f"\n{'='*70}")
        print("全 MLP 对比汇总")
        print(f"{'='*70}")
        for name, r in results_mlp:
            print(f"  {name}: TL_vs_std={r['tl_vs_std_max']:.4f}  "
                  f"TL_vs_ppl={r['tl_vs_ppl_max']:.4f}")
    else:
        print(f"\n(跳过全 MLP 对比 — 需要指定 mode=cmodel 或 mode=pcie)")

    print(f"\n{'='*70}")
    print("Phase A 完成")
    print(f"{'='*70}")
