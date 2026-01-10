# TT Performance Calculator Report

## Overview

This report documents the roofline performance estimation framework for Tenstorrent Wormhole and Blackhole hardware, including multi-pod cluster topology modeling.

## Files Provided

| File | Description |
|------|-------------|
| `tt_perf_calculator.py` | Core roofline calculator, operation models, transformer training estimation |
| `tt_training_analyzer.py` | Interactive analysis tool with model comparisons |
| `tt_cluster_topology.py` | **NEW** Multi-pod cluster topology with hierarchical bandwidth modeling |

---

## Cluster Topology Calculator

### Your Configuration: 9 Pods × 4 Galaxies × 32 Chips

```
HIERARCHY:
  Pods:              9 (3×3 grid)
  Galaxies/Pod:      4 (2×2 forming 8×16 chip mesh)
  Chips/Galaxy:      32 (8×4)
  
TOTALS:
  Total Chips:       1,152
  Tensix Cores:      92,160
  
COMPUTE:
  Peak TFLOPs (LoFi):  377,487
  Peak TFLOPs (HiFi4): 94,372
  
MEMORY:
  Total DRAM:        13.5 TB
  DRAM Bandwidth:    331.8 TB/s
```

### Network Bandwidth Tiers

| Tier | Scope | Bandwidth | Latency | Use For |
|------|-------|-----------|---------|---------|
| Intra-Chip (NoC) | Within chip | 332 GB/s | ~50ns | Local data movement |
| Intra-Galaxy (Eth) | 32 chips | 400 GB/s/chip | ~760ns | TP communication |
| Intra-Pod (X/Y) | 4 galaxies | 800 GB/s/link | ~800ns | PP, EP communication |
| Inter-Pod (Z) | 9 pods | 192 GB/s/link | ~2μs | DP AllReduce |

### Optimal Parallelism Mapping

```
TENSOR PARALLEL (TP):    → Intra-Galaxy    (highest bandwidth)
PIPELINE PARALLEL (PP):  → Intra-Pod       (8×16 mesh links)
EXPERT PARALLEL (EP):    → Intra-Pod       (AllToAll intensive)
DATA PARALLEL (DP):      → Inter-Pod       (most tolerant of latency)
```

### Parallelism Strategy Comparison (LLaMA-70B)

| DP | TP | PP | Devices | Time(ms) | Tokens/s | MFU% | Notes |
|----|----|----|---------|----------|----------|------|-------|
| 36 | 8 | 1 | 288 | 82,335 | 25,073 | 12.5% | Best: Max DP, no PP |
| 9 | 16 | 2 | 288 | 83,043 | 24,859 | 12.4% | TP spans 2 galaxies |
| 9 | 8 | 4 | 288 | 84,482 | 24,436 | 12.2% | Baseline config |
| 9 | 4 | 8 | 288 | 87,214 | 23,670 | 11.8% | More PP, less TP |
| 1 | 128 | 1 | 128 | 188,098 | 11,149 | 5.6% | Single pod |

**Key Insight**: Minimize PP when possible - the bubble overhead (7-8%) hurts throughput more than Z-link bandwidth.

### Bandwidth Sensitivity Analysis

| Z-Link BW | Time(ms) | Tokens/s | MFU% |
|-----------|----------|----------|------|
| 24 GB/s | 25,702 | 22,948 | 11.4% |
| 48 GB/s | 25,630 | 23,013 | 11.5% |
| 96 GB/s | 25,593 | 23,046 | 11.5% |
| 192 GB/s | 25,575 | 23,062 | 11.5% |
| 384 GB/s | 25,566 | 23,070 | 11.5% |

**Key Insight**: Inter-pod bandwidth has diminishing returns beyond ~100 GB/s for this workload because DP AllReduce overlaps with backward pass computation.

---

## Usage Examples

### Analyze Your Cluster

```python
from tt_cluster_topology import *

# Your 9-pod cluster is pre-defined
print(WH_CLUSTER_9POD.summary())

# Analyze training
parallelism = ParallelismConfig(dp_size=9, tp_size=8, pp_size=4)
mapping = TopologyAwareMapping(
    tp_level=CommunicationTier.INTRA_GALAXY,
    pp_level=CommunicationTier.INTRA_POD,
    dp_level=CommunicationTier.INTER_POD,
)
config = ClusterTrainingConfig(
    model=LLAMA_70B,
    parallelism=parallelism,
    mapping=mapping,
    micro_batch_size=2,
    seq_length=4096,
    grad_accum_steps=16,
)
calc = ClusterTrainingCalculator(WH_CLUSTER_9POD, config)
print(calc.summary())
```

### Create Custom Cluster

```python
# Custom Z-link spec (e.g., upgrading to 800G)
fast_z_link = LinkSpec(
    name="800G Z-Link",
    bandwidth_gb_s=96,
    latency_us=1.5,
    num_links=4,
    bidirectional=True,
)

# Custom cluster
my_cluster = ClusterSpec(
    name="My Cluster",
    pod_spec=WH_POD_4GALAXY_8x16,
    num_pods=9,
    z_link_spec=fast_z_link,
)
```

### Compare Configurations

```python
# Compare different Z-link bandwidths
clusters = [WH_CLUSTER_9POD_LOWBW, WH_CLUSTER_9POD, WH_CLUSTER_9POD_HIGHBW]
for c in clusters:
    calc = ClusterTrainingCalculator(c, config)
    timing = calc.estimate_total_step_time()
    print(f"{c.name}: {timing['tokens_per_sec']:,.0f} tok/s, {timing['mfu']*100:.1f}% MFU")
```

---

## Matmul Performance Analysis

### Batch Size Impact on Utilization

For FFN-like operations (K=4096, N=11008):

| Batch (M) | TFLOPs | Utilization | Intensity | Bottleneck |
|-----------|--------|-------------|-----------|------------|
| 32 | 9.1 | 12.4% | 31.7 | DRAM |
| 64 | 18.0 | 24.5% | 62.7 | DRAM |
| 128 | 35.3 | 47.9% | 122.7 | DRAM |
| 256 | 67.9 | 92.1% | 235.8 | BOTH |
| 512 | 73.7 | 100.0% | 437.0 | COMPUTE |
| 1024+ | 73.7 | 100.0% | 762.5+ | COMPUTE |

**Recommendation**: Target batch sizes ≥ 256 tokens for compute-bound matmuls.

### Utilization Formula (from tt-metal)

```python
ideal_cycles = (M × K × N × 2) / (num_cores × 4096) × fidelity_multiplier

# Where:
# - 4096 = mul-adds per cycle (8×16 × 16×16 matrix engine)
# - fidelity_multiplier = {LoFi: 1, HiFi2: 2, HiFi3: 3, HiFi4: 4}

utilization = ideal_cycles / actual_cycles
```

## Attention Scaling (O(T²))

Attention computational cost scales quadratically with sequence length:

| Seq Length | QK TFLOPs | Total Time (ms) | Notes |
|------------|-----------|-----------------|-------|
| 512 | 0.009 | 0.76 | Negligible |
| 2048 | 0.137 | 11.42 | Standard training |
| 4096 | 0.550 | 45.21 | Long context |
| 8192 | 2.199 | 179.90 | Very long |
| 16384 | 8.796 | 717.71 | Attention dominates |
| 32768 | 35.184 | 2867.07 | Critical threshold |

**Rule**: Attention FLOPs dominate when T > 8×D (e.g., T > 32K for D=4096)

**Implication**: Flash Attention is critical for sequences > 4K tokens.

## Memory Requirements

### ZeRO Stages (7B model, single device)

| ZeRO Stage | Formula | Memory (GB) | Fits n150? |
|------------|---------|-------------|------------|
| ZeRO-0 | 16Ψ | 123.5 | ✗ |
| ZeRO-1 | (4 + 12/N_dp)Ψ | 123.5 | ✗ |
| ZeRO-2 | (2 + 14/N_dp)Ψ | 123.5 | ✗ |
| ZeRO-3 | 16Ψ/N_dp | 123.5/N_dp | ✓ with DP≥12 |

Where Ψ = number of parameters (7.72B for Qwen-7B)

### L1 Overflow Risk

**Warning for Qwen-7B**:
- Vocab size: 151,936
- Embedding projection: 151,936 × 4096 × 2 bytes = **1,244.7 MB**
- L1 SRAM per core: 1.5 MB

This causes L1 overflow on backward pass! Solutions:
1. Vocab sharding across cores
2. Reduced batch size for embedding backward
3. Activation checkpointing at embedding layer

## MoE Configuration Analysis

### DeepSeek-MoE-16B

| Metric | Value |
|--------|-------|
| Total Params | 16.40B |
| Active Params | 2.34B |
| Experts | 64 |
| Active/token | 6 |
| Sparsity | 9.4% |
| Parameter utilization | 14.3% |

### Expert Parallelism Trade-offs

| EP | Experts/device | AllToAll Factor | Notes |
|----|----------------|-----------------|-------|
| 1 | 64 | 0.00 | No communication |
| 8 | 8 | 0.88 | Typical setup |
| 32 | 2 | 0.97 | Maximum distribution |

## Parallelism Recommendations

### For 32-chip Wormhole Galaxy

| DP | TP | PP | Efficiency | Use Case |
|----|----|----|------------|----------|
| 32 | 1 | 1 | 100% | Large batch, small model |
| 4 | 8 | 1 | 100% | 7B model, standard |
| 4 | 4 | 2 | 95% | 13B+ model |
| 2 | 8 | 2 | 95% | 70B model |

**Guidelines**:
- **TP ≤ 8**: Efficient within NoC domain
- **PP overhead**: ~5% bubble per stage
- **DP**: Maximize for large batch training

## Training Throughput Estimates

At 40% MFU (typical for training):

| Scenario | Tokens/sec | Time/step | TFLOPs |
|----------|------------|-----------|--------|
| LLaMA-1B on n150 | 3,555 | 18.4s | 29.5 |
| LLaMA-7B on n300 | 1,222 | 26.8s | 52.4 |
| LLaMA-7B on Galaxy | 12,220 | 21.5s | 131.1 |
| MoE-1B on Galaxy | 471,570 | 2.2s | 524.3 |

## Files Provided

1. **tt_perf_calculator.py**: Core calculator with hardware specs, roofline models, and operation-level performance estimation

2. **tt_training_analyzer.py**: Interactive analysis tool with:
   - Hardware comparison
   - Matmul sweep analysis
   - Attention scaling analysis
   - Memory requirement analysis
   - Parallelism strategy evaluation
   - MoE efficiency analysis

## Usage Examples

```bash
# Full analysis suite
python tt_training_analyzer.py --full

# Analyze specific model
python tt_training_analyzer.py --model llama7b --hw n150

# Matmul sweep analysis
python tt_training_analyzer.py --matmul-sweep --hw wh-galaxy

# Attention scaling analysis  
python tt_training_analyzer.py --attention --hw n150
```

## Action Items for TT-Train Team

- [ ] **Benchmark actual matmul utilization** vs theoretical using tt-perf-report
- [ ] **Profile Flash Attention** once FP32 accumulation is unblocked in LLK
- [ ] **Test Qwen backward pass** L1 overflow hypothesis
- [ ] **Experiment with MoE configurations** (8/64 experts) on Galaxy
- [ ] **Validate training regression** against expected throughput
- [ ] **Document CoreGrid 7×8 anomaly** (sometimes faster than full grid)

---

*Generated by TT Performance Calculator*  
*Based on Perf_Modeling_Data__Wormhole.csv, Perf_Modeling_Data__Blackhole.csv, Performance_Models_for_Operations*
