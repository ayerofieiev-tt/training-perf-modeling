#!/usr/bin/env python3
"""
TT Training Performance Analysis Tool
=====================================
Interactive analysis tool for TT-Train team performance planning.

Usage:
    python tt_training_analyzer.py                    # Run all examples
    python tt_training_analyzer.py --model llama7b    # Analyze specific model
    python tt_training_analyzer.py --custom           # Interactive custom config

Based on:
- Perf_Modeling_Data__Wormhole.csv / Blackhole.csv
- Performance_Models_for_Operations (tt-metal)
- Matrix_Engine specifications
"""

import argparse
import sys
from tt_perf_calculator import (
    # Hardware
    HardwareSpec, WORMHOLE_N150, WORMHOLE_N300, WORMHOLE_GALAXY,
    BLACKHOLE_CHIP, BLACKHOLE_GALAXY,
    # Models
    TransformerConfig, LLAMA_7B, LLAMA_70B, QWEN_7B, DEEPSEEK_MOE_16B,
    # Training
    TrainingConfig, MathFidelity, DataType,
    # Calculators
    TTPerformanceCalculator, TransformerPerfCalculator,
    # Types
    BottleneckType,
)

# Additional model configurations relevant to TT-Train
LLAMA_1B = TransformerConfig(
    name="LLaMA-1B",
    num_layers=22,
    hidden_dim=2048,
    ffn_dim=5632,
    num_heads=16,
    num_kv_heads=16,
    head_dim=128,
    vocab_size=32000,
)

LLAMA_3B = TransformerConfig(
    name="LLaMA-3B",
    num_layers=26,
    hidden_dim=3200,
    ffn_dim=8640,
    num_heads=32,
    num_kv_heads=32,
    head_dim=100,
    vocab_size=32000,
)

QWEN_1_5B = TransformerConfig(
    name="Qwen-1.5B",
    num_layers=28,
    hidden_dim=1536,
    ffn_dim=8960,
    num_heads=12,
    num_kv_heads=12,
    head_dim=128,
    vocab_size=151936,
)

# MoE configurations for Galaxy experiments
MOE_1B_ACTIVE = TransformerConfig(
    name="MoE-1B-Active (8 experts)",
    num_layers=24,
    hidden_dim=2048,
    ffn_dim=2048,
    num_heads=16,
    num_kv_heads=16,
    head_dim=128,
    vocab_size=32000,
    num_experts=8,
    experts_per_token=2,
)

MOE_1B_ACTIVE_64E = TransformerConfig(
    name="MoE-1B-Active (64 experts)",
    num_layers=24,
    hidden_dim=2048,
    ffn_dim=512,  # Smaller per expert
    num_heads=16,
    num_kv_heads=16,
    head_dim=128,
    vocab_size=32000,
    num_experts=64,
    experts_per_token=8,
)

ALL_MODELS = {
    'llama1b': LLAMA_1B,
    'llama3b': LLAMA_3B,
    'llama7b': LLAMA_7B,
    'llama70b': LLAMA_70B,
    'qwen1.5b': QWEN_1_5B,
    'qwen7b': QWEN_7B,
    'deepseek-moe': DEEPSEEK_MOE_16B,
    'moe-1b-8e': MOE_1B_ACTIVE,
    'moe-1b-64e': MOE_1B_ACTIVE_64E,
}

ALL_HARDWARE = {
    'n150': WORMHOLE_N150,
    'n300': WORMHOLE_N300,
    'wh-galaxy': WORMHOLE_GALAXY,
    'bh': BLACKHOLE_CHIP,
    'bh-galaxy': BLACKHOLE_GALAXY,
}


def print_header(title: str, char: str = "="):
    """Print formatted header."""
    print(f"\n{char * 70}")
    print(f" {title}")
    print(f"{char * 70}")


def analyze_matmul_sweep(hw: HardwareSpec, fidelity: MathFidelity = MathFidelity.HiFi4):
    """Analyze matmul performance across different sizes."""
    print_header(f"MATMUL SWEEP: {hw.name} ({fidelity.name})")
    
    calc = TTPerformanceCalculator(hw)
    
    print(f"\nPeak TFLOPs: {hw.tflops_per_chip(fidelity):.1f}")
    print(f"Critical Intensity: {hw.critical_intensity(fidelity):.0f} FLOPs/byte")
    print()
    
    # Sweep batch sizes for typical FFN dimensions
    print("FFN-like operations (K=4096, N=11008) - varying batch (M):")
    print("-" * 70)
    print(f"{'Batch':>8} {'Tokens':>10} {'TFLOPs':>10} {'Util%':>10} {'Intensity':>12} {'Bound':>12}")
    print("-" * 70)
    
    K, N = 4096, 11008
    for batch_tokens in [32, 64, 128, 256, 512, 1024, 2048, 4096, 8192]:
        result = calc.matmul(batch_tokens, K, N, fidelity=fidelity)
        print(f"{batch_tokens:>8} {batch_tokens:>10} {result.achieved_tflops:>10.1f} "
              f"{result.compute_utilization_pct:>9.1f}% {result.arithmetic_intensity:>12.1f} "
              f"{result.bottleneck.value:>12}")
    
    # Minimum batch to be compute-bound
    crit_int = hw.critical_intensity(fidelity)
    print(f"\n💡 To be compute-bound, need batch > ~{int(crit_int)} tokens")
    print(f"   (at critical intensity = {crit_int:.0f} FLOPs/byte)")


def analyze_attention_scaling(hw: HardwareSpec, hidden_dim: int = 4096, num_heads: int = 32):
    """Analyze attention complexity scaling with sequence length."""
    print_header(f"ATTENTION SCALING: {hw.name}")
    
    calc = TTPerformanceCalculator(hw)
    
    print(f"\nModel: D={hidden_dim}, H={num_heads}")
    print(f"Rule: Attention FLOPs dominate when T > 8×D = {8*hidden_dim}")
    print()
    
    print("Attention operations (batch=4) vs sequence length:")
    print("-" * 70)
    print(f"{'Seq Len':>10} {'QK TFLOPs':>12} {'QK Time':>12} {'Softmax':>12} {'Total':>12}")
    print("-" * 70)
    
    batch = 4
    for seq_len in [512, 1024, 2048, 4096, 8192, 16384, 32768]:
        # Q @ K^T: [B, H, T, d] @ [B, H, d, T] -> [B, H, T, T]
        head_dim = hidden_dim // num_heads
        qk_flops = 2 * batch * num_heads * seq_len * seq_len * head_dim
        qk_result = calc.matmul(seq_len, head_dim, seq_len, batch_size=batch*num_heads)
        
        # Softmax
        softmax_result = calc.softmax(batch, seq_len, num_heads)
        
        total_time_ms = (qk_result.theoretical_time_ns + softmax_result.theoretical_time_ns) / 1e6
        
        print(f"{seq_len:>10} {qk_flops/1e12:>12.3f} {qk_result.theoretical_time_ns/1e6:>11.3f}ms "
              f"{softmax_result.theoretical_time_ns/1e6:>11.3f}ms {total_time_ms:>11.3f}ms")
    
    print(f"\n⚠️  Attention is O(T²) - scales quadratically with sequence length!")


def analyze_memory_requirements(model: TransformerConfig, train: TrainingConfig, hw: HardwareSpec):
    """Detailed memory analysis."""
    print_header(f"MEMORY ANALYSIS: {model.name} on {hw.name}")
    
    perf = TransformerPerfCalculator(hw, model, train)
    memory = perf.estimate_memory_bytes()
    
    # ZeRO stages
    total_params = model.total_params
    param_bytes = train.dtype.value
    
    # Memory per device under different ZeRO stages
    dp = train.dp_size
    
    zero0_gb = (total_params * param_bytes + total_params * param_bytes + total_params * 12) / 1e9
    zero1_gb = (total_params * param_bytes + total_params * param_bytes + total_params * 12 / dp) / 1e9
    zero2_gb = (total_params * param_bytes + total_params * param_bytes / dp + total_params * 12 / dp) / 1e9
    zero3_gb = (total_params * param_bytes + total_params * param_bytes + total_params * 12) / dp / 1e9
    
    dram_per_chip = hw.dram_gb_per_chip * (hw.chips_per_galaxy if hw.chips_per_galaxy > 1 else 1)
    
    print(f"\nModel Parameters: {model.total_params:,} ({model.total_params/1e9:.2f}B)")
    print(f"Active Parameters: {model.active_params:,} ({model.active_params/1e9:.2f}B)")
    print(f"Data Parallel Size: {dp}")
    print(f"Available DRAM: {dram_per_chip:.0f} GB")
    print()
    
    print("Memory per device (weights + gradients + optimizer):")
    print("-" * 50)
    fits_marker = lambda gb: "✓" if gb < dram_per_chip else "✗"
    print(f"  ZeRO-0 (baseline):    {zero0_gb:>8.2f} GB  {fits_marker(zero0_gb)}")
    print(f"  ZeRO-1 (opt sharded): {zero1_gb:>8.2f} GB  {fits_marker(zero1_gb)}")
    print(f"  ZeRO-2 (+grad shard): {zero2_gb:>8.2f} GB  {fits_marker(zero2_gb)}")
    print(f"  ZeRO-3 (full shard):  {zero3_gb:>8.2f} GB  {fits_marker(zero3_gb)}")
    
    # Activation memory
    act_gb = memory['activations'] / 1e9
    print(f"\nActivation Memory: {act_gb:.2f} GB")
    print(f"  (with recomputation: ~{act_gb/4:.2f} GB)")
    
    # L1 overflow check for embedding
    embed_bytes = model.vocab_size * model.hidden_dim * param_bytes
    embed_mb = embed_bytes / 1e6
    l1_per_core_mb = hw.sram_mb_per_core
    
    print(f"\n🔍 L1 OVERFLOW CHECK:")
    print(f"   Embedding projection: {embed_mb:.1f} MB")
    print(f"   L1 per core: {l1_per_core_mb} MB")
    if embed_mb > l1_per_core_mb * 10:  # Rough heuristic
        print(f"   ⚠️  WARNING: Large vocab ({model.vocab_size}) may cause L1 overflow!")
        print(f"      Consider vocab sharding or reduced batch for backward pass.")


def analyze_parallelism_tradeoffs(model: TransformerConfig, hw: HardwareSpec):
    """Analyze different parallelism strategies."""
    print_header(f"PARALLELISM ANALYSIS: {model.name} on {hw.name}")
    
    print(f"\nModel: {model.total_params/1e9:.2f}B params")
    print(f"Hardware: {hw.name}")
    
    if hw.chips_per_galaxy == 1:
        print("\n⚠️  Single chip - limited parallelism options")
        print("   Consider: Gradient accumulation, Activation checkpointing")
        return
    
    num_chips = hw.chips_per_galaxy
    print(f"Total chips: {num_chips}")
    print()
    
    print("Parallelism configurations and estimated efficiency:")
    print("-" * 70)
    print(f"{'DP':>4} {'TP':>4} {'PP':>4} {'Chips':>6} {'Comm Cost':>12} {'Efficiency':>12}")
    print("-" * 70)
    
    configs = [
        (32, 1, 1),   # Pure DP
        (16, 2, 1),   # Light TP
        (8, 4, 1),    # Medium TP
        (4, 8, 1),    # Heavy TP
        (8, 2, 2),    # TP + PP
        (4, 4, 2),    # Balanced
        (4, 2, 4),    # Heavy PP
        (2, 8, 2),    # TP focused + PP
    ]
    
    for dp, tp, pp in configs:
        if dp * tp * pp != num_chips:
            continue
        
        # Estimate communication overhead
        # DP: AllReduce gradients - high volume, async
        # TP: AllGather/ReduceScatter per layer - latency sensitive
        # PP: Point-to-point - pipeline bubbles
        
        # Rough efficiency model
        tp_penalty = 1.0 if tp <= 8 else 0.8  # TP beyond 8 is expensive
        pp_penalty = 1.0 - 0.05 * (pp - 1)  # ~5% bubble per PP stage
        dp_bonus = 1.0  # DP is efficient with large batches
        
        efficiency = dp_bonus * tp_penalty * pp_penalty
        
        # Communication pattern description
        if tp > 1 and pp > 1:
            comm = "TP+PP heavy"
        elif tp > 4:
            comm = "TP heavy"
        elif pp > 2:
            comm = "PP heavy"
        else:
            comm = "Balanced"
        
        print(f"{dp:>4} {tp:>4} {pp:>4} {dp*tp*pp:>6} {comm:>12} {efficiency*100:>11.0f}%")
    
    print()
    print("💡 Recommendations:")
    print("   - TP ≤ 8 is efficient within node (NVLink/NoC)")
    print("   - PP adds ~5% overhead per stage due to bubbles")
    print("   - Maximize DP for training with large global batch")


def analyze_moe_efficiency(model: TransformerConfig, hw: HardwareSpec):
    """Analyze MoE-specific performance characteristics."""
    if not model.is_moe:
        print(f"\n{model.name} is not a MoE model")
        return
    
    print_header(f"MoE ANALYSIS: {model.name}")
    
    E = model.num_experts
    k = model.experts_per_token
    
    print(f"\nMoE Configuration:")
    print(f"  Total Experts: {E}")
    print(f"  Active per token: {k}")
    print(f"  Sparsity: {k/E*100:.1f}%")
    print()
    
    print(f"Parameter Efficiency:")
    print(f"  Total Params: {model.total_params/1e9:.2f}B")
    print(f"  Active Params: {model.active_params/1e9:.2f}B")
    print(f"  Params ratio: {model.active_params/model.total_params*100:.1f}%")
    print()
    
    # Expert parallelism analysis
    print(f"Expert Parallelism Options (on {hw.name}):")
    chips = hw.chips_per_galaxy if hw.chips_per_galaxy > 1 else 1
    
    for ep in [1, 2, 4, 8, 16, 32, 64]:
        if ep > E or ep > chips:
            continue
        experts_per_device = E // ep
        tokens_per_expert = 1.0 / k  # Assuming uniform routing
        
        # AllToAll communication for expert dispatch
        all2all_factor = (ep - 1) / ep
        
        print(f"  EP={ep:>2}: {experts_per_device} experts/device, "
              f"AllToAll factor: {all2all_factor:.2f}")
    
    print()
    print("💡 MoE Training Considerations:")
    print("   - Load balancing loss to prevent expert collapse")
    print("   - AllToAll communication scales with EP size")
    print("   - Expert capacity factor affects memory vs accuracy")


def run_full_analysis():
    """Run comprehensive analysis for TT-Train planning."""
    print_header("TT-TRAIN PERFORMANCE ANALYSIS SUITE", "█")
    
    # 1. Hardware comparison
    print_header("1. HARDWARE SPECIFICATIONS")
    print(f"\n{'Config':<20} {'Cores':>8} {'TFLOPs':>12} {'TFLOPs':>12} {'DRAM':>10} {'BW':>10}")
    print(f"{'':20} {'':>8} {'(LoFi)':>12} {'(HiFi4)':>12} {'(GB)':>10} {'(GB/s)':>10}")
    print("-" * 80)
    
    for name, hw in ALL_HARDWARE.items():
        cores = hw.tensix_cores_per_chip * max(1, hw.chips_per_galaxy)
        tflops_lofi = hw.tflops_per_chip(MathFidelity.LoFi) * max(1, hw.chips_per_galaxy)
        tflops_hifi = hw.tflops_per_chip(MathFidelity.HiFi4) * max(1, hw.chips_per_galaxy)
        dram = hw.dram_gb_per_chip * max(1, hw.chips_per_galaxy)
        bw = hw.dram_bw_gb_s * max(1, hw.chips_per_galaxy)
        
        print(f"{hw.name:<20} {cores:>8} {tflops_lofi:>12.1f} {tflops_hifi:>12.1f} "
              f"{dram:>10.0f} {bw:>10.0f}")
    
    # 2. Model comparison
    print_header("2. MODEL SPECIFICATIONS")
    print(f"\n{'Model':<25} {'Params':>12} {'Active':>12} {'Layers':>8} {'D':>8} {'MoE':>6}")
    print("-" * 80)
    
    for name, model in ALL_MODELS.items():
        moe_str = f"{model.num_experts}E" if model.is_moe else "Dense"
        print(f"{model.name:<25} {model.total_params/1e9:>11.2f}B {model.active_params/1e9:>11.2f}B "
              f"{model.num_layers:>8} {model.hidden_dim:>8} {moe_str:>6}")
    
    # 3. Training scenario comparisons
    print_header("3. TRAINING THROUGHPUT ESTIMATES")
    
    scenarios = [
        ("LLaMA-1B on n150", LLAMA_1B, WORMHOLE_N150, 
         TrainingConfig(micro_batch_size=8, seq_length=2048, grad_accum_steps=4)),
        ("LLaMA-7B on n300", LLAMA_7B, WORMHOLE_N300,
         TrainingConfig(micro_batch_size=2, seq_length=2048, grad_accum_steps=8)),
        ("LLaMA-7B on WH Galaxy", LLAMA_7B, WORMHOLE_GALAXY,
         TrainingConfig(micro_batch_size=4, seq_length=2048, grad_accum_steps=8, dp_size=4, tp_size=8)),
        ("Qwen-7B on n150 (large vocab)", QWEN_7B, WORMHOLE_N150,
         TrainingConfig(micro_batch_size=1, seq_length=2048, grad_accum_steps=8)),
        ("MoE-1B on WH Galaxy", MOE_1B_ACTIVE_64E, WORMHOLE_GALAXY,
         TrainingConfig(micro_batch_size=8, seq_length=4096, grad_accum_steps=4, dp_size=8, tp_size=4,
                       fidelity=MathFidelity.HiFi2, dtype=DataType.BFLOAT8_B)),
    ]
    
    print(f"\n{'Scenario':<30} {'Tokens/s':>12} {'Time/step':>12} {'MFU':>8} {'TFLOPs':>10}")
    print("-" * 80)
    
    for name, model, hw, train in scenarios:
        perf = TransformerPerfCalculator(hw, model, train)
        throughput = perf.estimate_throughput()
        
        print(f"{name:<30} {throughput['tokens_per_sec']:>12,.0f} "
              f"{throughput['time_per_step_ms']:>11.0f}ms "
              f"{throughput['assumed_mfu']*100:>7.0f}% "
              f"{throughput['achieved_tflops']:>10.1f}")
    
    # 4. Detailed analysis for key scenarios
    print_header("4. DETAILED MATMUL ANALYSIS")
    analyze_matmul_sweep(WORMHOLE_N150, MathFidelity.HiFi4)
    
    print_header("5. ATTENTION SCALING ANALYSIS")
    analyze_attention_scaling(WORMHOLE_N150)
    
    print_header("6. MEMORY ANALYSIS - Qwen-7B")
    analyze_memory_requirements(
        QWEN_7B, 
        TrainingConfig(micro_batch_size=2, seq_length=2048, dp_size=1),
        WORMHOLE_N150
    )
    
    print_header("7. PARALLELISM STRATEGIES - LLaMA-7B on Galaxy")
    analyze_parallelism_tradeoffs(LLAMA_7B, WORMHOLE_GALAXY)
    
    print_header("8. MoE EFFICIENCY ANALYSIS")
    analyze_moe_efficiency(DEEPSEEK_MOE_16B, WORMHOLE_GALAXY)
    
    # Summary
    print_header("SUMMARY & RECOMMENDATIONS", "█")
    print("""
Key Findings:
-------------
1. COMPUTE vs MEMORY BOUND:
   - Critical intensity on WH (HiFi4): ~256 FLOPs/byte
   - Need batch > 256 tokens for large matmuls to be compute-bound
   - Small batch sizes (< 64) will be DRAM-bound

2. ATTENTION SCALING:
   - O(T²) complexity - dominates at long sequences (T > 8×D)
   - Flash Attention critical for sequences > 4K

3. MEMORY PRESSURE POINTS:
   - Large vocab models (Qwen: 152K) risk L1 overflow on backward
   - ZeRO-3 or model sharding needed for 7B+ models on single chip
   
4. MoE EFFICIENCY:
   - 64 experts with 8 active = 12.5% parameter utilization per token
   - AllToAll communication scales with expert parallelism
   - Consider starting with smaller expert counts for prototyping

5. PARALLELISM RECOMMENDATIONS:
   - TP ≤ 8 within chip/node for efficiency
   - Maximize DP for large batch training
   - PP adds ~5% bubble overhead per stage

Team Action Items:
------------------
- [ ] Profile actual matmul utilization vs theoretical
- [ ] Benchmark Flash Attention once FP32 accum unblocked in LLK
- [ ] Test Qwen backward pass L1 overflow hypothesis
- [ ] Experiment with MoE configurations on Galaxy
""")


def main():
    parser = argparse.ArgumentParser(description="TT Training Performance Analyzer")
    parser.add_argument('--model', choices=list(ALL_MODELS.keys()), help='Model to analyze')
    parser.add_argument('--hw', choices=list(ALL_HARDWARE.keys()), default='n150', 
                       help='Hardware configuration')
    parser.add_argument('--batch', type=int, default=4, help='Micro batch size')
    parser.add_argument('--seq', type=int, default=2048, help='Sequence length')
    parser.add_argument('--full', action='store_true', help='Run full analysis suite')
    parser.add_argument('--matmul-sweep', action='store_true', help='Run matmul sweep analysis')
    parser.add_argument('--attention', action='store_true', help='Run attention scaling analysis')
    
    args = parser.parse_args()
    
    if args.full or len(sys.argv) == 1:
        run_full_analysis()
        return
    
    hw = ALL_HARDWARE[args.hw]
    
    if args.matmul_sweep:
        analyze_matmul_sweep(hw)
        return
    
    if args.attention:
        analyze_attention_scaling(hw)
        return
    
    if args.model:
        model = ALL_MODELS[args.model]
        train = TrainingConfig(
            micro_batch_size=args.batch,
            seq_length=args.seq,
            grad_accum_steps=4,
        )
        
        perf = TransformerPerfCalculator(hw, model, train)
        print(perf.summary())
        
        analyze_memory_requirements(model, train, hw)
        
        if model.is_moe:
            analyze_moe_efficiency(model, hw)


if __name__ == "__main__":
    main()
