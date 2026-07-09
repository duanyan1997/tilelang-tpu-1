#!/usr/bin/env python3
"""W8A16 融合 MLP Kernel — 统一运行入口。

所有测试都从这里启动，不需要改任何 .py 文件里的参数。

用法:
    # === cmodel 仿真（不需要硬件） ===
    python run_mlp.py --mode cmodel --preset all        # 跑全部 5 个 cmodel 测试
    python run_mlp.py --mode cmodel --preset quick      # 快速冒烟（2 个）
    python run_mlp.py --mode cmodel --preset decode     # decode 场景
    python run_mlp.py --mode cmodel --preset dsv3       # DSv3 尺寸编译测试
    python run_mlp.py --mode cmodel -M 4 -H 128 -I 128  # 自定义参数

    # === PCIe 实卡 ===
    python run_mlp.py --mode pcie --preset all          # 跑全部 4 个实卡测试
    python run_mlp.py --mode pcie --preset quick        # 快速验证（2 个）
    python run_mlp.py --mode pcie -M 1 -H 64 -I 64      # 自定义参数
"""
import argparse
import os
import sys

# 确保能找到项目模块
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


# ============================================================
# 预设测试组合 — 匹配老测试文件里的 stage 定义
# ============================================================
PRESETS = {
    # ---- cmodel 预设（5 stages，来自 test_mlp_w8a16_fused_cmodel.py）----
    "quick": [
        ("Stage1-tiny",      4,  128, 128),
        ("Stage2-multi-K",   16, 256, 128),
    ],
    "all": [
        ("Stage1-tiny",      4,  128, 128),
        ("Stage2-multi-K",   16, 256, 128),
        ("Stage3-multi-N",   32, 128, 256),
        ("Stage4-multi-NK",  16, 256, 256),
        ("Stage5-large",     32, 256, 256),
    ],
    "decode": [
        ("decode-1", 1, 64,  64),
        ("decode-2", 1, 128, 128),
        ("decode-3", 1, 256, 256),
    ],

    # ---- PCIe 实卡预设（4 stages，来自 test_mlp_w8a16_fused_hardware.py）----
    "pcie": [
        ("HW-Stage1-decode", 1,  64,  64),
        ("HW-Stage2-small",  4,  128, 128),
        ("HW-Stage3-medium", 16, 256, 256),
        ("HW-Stage4-multi",  16, 256, 128),
    ],

    # ---- DSv3 尺寸预设（来自 test_dsv3.py）----
    "dsv3": [
        ("DSv3-quarter", 1, 1024, 2752),
    ],
    "dsv3-half": [
        ("DSv3-half", 1, 2048, 5504),
    ],
}


def main():
    parser = argparse.ArgumentParser(
        description="W8A16 融合 MLP Kernel — 统一运行入口",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python run_mlp.py --mode cmodel --preset all
  python run_mlp.py --mode cmodel --preset quick
  python run_mlp.py --mode cmodel --preset dsv3
  python run_mlp.py --mode pcie  --preset pcie
  python run_mlp.py --mode cmodel -M 4 -H 128 -I 128
  python run_mlp.py --mode pcie  -M 1 -H 64  -I 64
        """,
    )
    parser.add_argument("--mode", choices=["cmodel", "pcie"], default="cmodel",
                        help="cmodel=仿真, pcie=实卡 (default: cmodel)")
    parser.add_argument("-M", type=int, default=None,
                        help="batch/token 数")
    parser.add_argument("--hidden", "-H", type=int, default=None,
                        help="隐藏维度")
    parser.add_argument("--intermediate", "-I", type=int, default=None,
                        help="MLP 中间维度")
    parser.add_argument("--preset",
                        choices=["quick", "all", "decode", "pcie", "dsv3", "dsv3-half"],
                        help="预设测试组合")
    parser.add_argument("--seed", type=int, default=42,
                        help="随机种子 (default: 42)")

    args = parser.parse_args()

    # ---- 环境检查 ----
    if args.mode == "pcie":
        if not os.environ.get("PPL_PROJECT_ROOT"):
            ppl_path = "/home/tilelanguser12/ppl_v1.4.195-geb2acdd0-20250220"
            os.environ["PPL_PROJECT_ROOT"] = ppl_path
            print(f"[env] PPL_PROJECT_ROOT -> {ppl_path}")

    # ---- 收集测试列表 ----
    tests = []
    if args.preset:
        tests = PRESETS[args.preset]
        print(f"预设: {args.preset} ({len(tests)} 个测试), mode={args.mode}")
    else:
        # 自定义参数
        M = args.M if args.M is not None else 4
        H = args.hidden if args.hidden is not None else 128
        I = args.intermediate if args.intermediate is not None else 128
        tests = [(f"M={M},H={H},I={I}", M, H, I)]
        print(f"自定义测试, mode={args.mode}")

    # ---- 运行 ----
    all_pass = True
    for name, M, H, I in tests:
        # 根据模式选择测试函数
        if args.mode == "cmodel":
            from test_mlp_w8a16_fused_cmodel import test_fused_mlp
            ok = test_fused_mlp(name, M=M, hidden=H, intermediate=I)
        else:
            from test_mlp_w8a16_fused_hardware import test_fused_mlp_hw
            ok = test_fused_mlp_hw(name, M=M, hidden=H, intermediate=I)

        if not ok:
            all_pass = False
            # cmodel Stage1 失败直接停
            if args.mode == "cmodel" and name == "Stage1-tiny":
                print("\n!!! STAGE 1 FAILED — stopping !!!")
                sys.exit(1)

    # ---- DSv3 额外测试 ----
    if args.preset in ("dsv3", "dsv3-half"):
        from test_dsv3 import test_dsv3
        for name, M, H, I in tests:
            ok = test_dsv3(name, M=M, hidden=H, intermediate=I, mode=args.mode)
            if not ok:
                all_pass = False

    # ---- 汇总 ----
    print()
    if all_pass:
        print(f"{'='*60}")
        print(f"ALL TESTS PASSED  (mode={args.mode}, preset={args.preset or 'custom'})")
        print(f"{'='*60}")
    else:
        print(f"{'='*60}")
        print(f"SOME TESTS FAILED  (mode={args.mode}, preset={args.preset or 'custom'})")
        print(f"{'='*60}")
        sys.exit(1)


if __name__ == "__main__":
    main()
