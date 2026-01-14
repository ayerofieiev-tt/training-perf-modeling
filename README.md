# TT Training Performance Calculator

Performance modeling for Tenstorrent training clusters. Estimate throughput, communication costs, and MFU for distributed training scenarios.

## Quick Start

```bash
# Run the calculator with example outputs
python3 tt_cluster_topology.py
```

**Easiest way - use pre-configured runs:**
```python
from tt_cluster_topology import load_run, list_runs

# See available run configurations
print(list_runs())

# Load and analyze a run
cluster, config, calc = load_run("llama_70b_bh_9pod_default")
print(calc.summary())
```

**Custom configuration:**
```python
from tt_cluster_topology import get_cluster, get_model
from tt_cluster_topology import ClusterTrainingConfig, ClusterTrainingCalculator
from tt_cluster_topology import ParallelismConfig, TopologyAwareMapping
from tt_cluster_topology import MemoryOptimizations, Optimizer

# Get cluster and model from configs
cluster = get_cluster("bh_9pod")
model = get_model("llama_70b")

# Configure parallelism
parallelism = ParallelismConfig(dp_size=144, tp_size=8, pp_size=1)

# Run analysis with full options
config = ClusterTrainingConfig(
    model=model,
    parallelism=parallelism,
    mapping=TopologyAwareMapping(),
    micro_batch_size=4,
    seq_length=4096,
    grad_accum_steps=1,
    optimizer=Optimizer.ADAMW,
    memory_opts=MemoryOptimizations(
        flash_attention=True,
        gradient_checkpointing=False,
    ),
)
calc = ClusterTrainingCalculator(cluster, config)
print(calc.summary())
```

## Available Configurations

### Clusters

| ID | Name | Chips | TFLOPs (HiFi4) | Notes |
|----|------|-------|----------------|-------|
| `wh_1pod` | Single WH Pod | 128 | 10,486 | 1 Pod (4 Galaxies) |
| `wh_9pod` | 9-Pod Wormhole | 1,152 | 94,372 | 1 Superpod (9 Pods) |
| `bh_1pod` | Single BH Pod | 128 | 24,773 | 1 Pod (4 Galaxies) |
| `bh_9pod` | 9-Pod Blackhole | 1,152 | 222,953 | 1 Superpod (9 Pods) |
| `bh_16pod` | 16-Pod Blackhole | 2,048 | 396,361 | 16 Pods |
| `bh_4superpod` | 4-SuperPod Cluster | 4,608 | 891,814 | 4 Superpods (36 Pods, 144 Galaxies) |

### Models

| ID | Name | Params | Type |
|----|------|--------|------|
| `llama_7b` | LLaMA-7B | 6.7B | Dense |
| `llama_70b` | LLaMA-70B | 78.4B | Dense |
| `llama_405b` | LLaMA-405B | 469.3B | Dense |
| `mixtral_8x7b` | Mixtral-8x7B | 47.5B | MoE (8 experts) |
| `deepseek_moe_16b` | DeepSeek-MoE | 16.4B | MoE (64 experts) |

See all available configurations:
```python
cfg = get_config()
print(cfg.list_clusters())
print(cfg.list_models())
```

## Python API

### Core Functions

```python
from tt_cluster_topology import (
    # Run configuration (recommended)
    load_run,             # Load complete run config from configs/runs/
    list_runs,            # List available run configurations
    
    # Manual configuration
    get_config,           # Get the ConfigLoader instance
    get_cluster,          # Get ClusterSpec by ID
    get_model,            # Get TransformerConfig by ID
    
    # Analysis utilities
    compare_clusters,     # Compare training across clusters
    compare_parallelism_strategies,  # Compare DP/TP/PP configs
)
```

### Training Analysis

```python
from tt_cluster_topology import (
    ClusterTrainingConfig,
    ClusterTrainingCalculator,
    ParallelismConfig,
    TopologyAwareMapping,
    CommunicationTier,
    MathFidelity,
    DataType,
    MemoryOptimizations,
    Optimizer,
    PrecisionConfig,
)

# 1. Set up cluster and model
cluster = get_cluster("bh_9pod")
model = get_model("llama_70b")

# 2. Configure parallelism strategy
parallelism = ParallelismConfig(
    dp_size=144,  # Data parallel
    tp_size=8,    # Tensor parallel
    pp_size=1,    # Pipeline parallel
    ep_size=1,    # Expert parallel (for MoE)
    zero_stage=0, # ZeRO optimization level
)

# 3. Configure topology mapping (optional - uses smart defaults)
mapping = TopologyAwareMapping(
    tp_level=CommunicationTier.INTRA_GALAXY,  # TP within galaxy (fast)
    pp_level=CommunicationTier.INTRA_POD,     # PP across galaxies
    dp_level=CommunicationTier.INTER_POD,     # DP across pods (slower)
)

# 4. Configure memory optimizations
memory_opts = MemoryOptimizations(
    flash_attention=True,           # O(N) vs O(N²) memory
    gradient_checkpointing=False,   # Trade compute for memory
    checkpoint_ratio=1.0,           # Fraction of layers
    zero_stage=0,                   # ZeRO stage
)

# 5. Create training config
config = ClusterTrainingConfig(
    model=model,
    parallelism=parallelism,
    mapping=mapping,
    micro_batch_size=4,
    seq_length=4096,
    grad_accum_steps=1,
    fidelity=MathFidelity.HiFi4,
    dtype=DataType.BFLOAT16,
    optimizer=Optimizer.ADAMW,
    memory_opts=memory_opts,
)

# 6. Run analysis
calc = ClusterTrainingCalculator(cluster, config)

# Get detailed summary with operation breakdown
print(calc.summary())

# Or get raw metrics
timing = calc.estimate_total_step_time()
print(f"Tokens/sec: {timing['tokens_per_sec']:,.0f}")
print(f"MFU: {timing['mfu']*100:.1f}%")

# Access detailed compute breakdown
compute = timing['compute_breakdown']
for op_name, op_data in compute['ops'].items():
    print(f"  {op_name}: {op_data['time_us']/1000:.1f}ms ({op_data['pct']:.1f}%)")
```

### Comparing Configurations

```python
from tt_cluster_topology import compare_parallelism_strategies, compare_clusters

# Compare parallelism strategies on one cluster
cluster = get_cluster("bh_9pod")
model = get_model("llama_70b")

print(compare_parallelism_strategies(
    cluster,
    model,
    strategies=[
        (9, 8, 4, 1),   # (DP, TP, PP, EP)
        (36, 8, 1, 1),  # More DP, no PP
        (18, 8, 2, 1),  # Balanced
        (9, 16, 2, 1),  # More TP
    ]
))

# Compare across clusters
parallelism = ParallelismConfig(dp_size=9, tp_size=8, pp_size=4)
print(compare_clusters(
    ["wh_9pod", "bh_9pod", "bh_16pod"],
    "llama_70b",
    parallelism,
))
```

### Inspecting Hardware

```python
cfg = get_config()

# Get cluster details
cluster = cfg.get_cluster("bh_9pod")
print(cluster.summary())

# Access hierarchy
print(f"Total chips: {cluster.total_chips}")
print(f"Total cores: {cluster.total_tensix_cores}")
print(f"DRAM: {cluster.total_dram_gb} GB")
print(f"Peak TFLOPs: {cluster.tflops(MathFidelity.HiFi4)}")

# Access pod/galaxy/chip specs
pod = cluster.pod_spec
galaxy = pod.galaxy_spec
chip = galaxy.chip_spec
print(f"Chip: {chip.name}, {chip.tensix_cores_per_chip} cores @ {chip.clock_ghz} GHz")
```

## Configuration Files

All hardware/cluster/model specs are defined in `configs/`:

```
configs/
├── hardware.json   # Chip and galaxy definitions
├── links.json      # Network link specifications
├── clusters.json   # Pod and cluster configurations
└── models.json     # Transformer model definitions
```

### Adding a New Cluster

1. **Add chip spec** (if new) to `configs/hardware.json`:
```json
{
  "chips": {
    "my_chip": {
      "name": "My Chip",
      "tensix_cores_per_chip": 100,
      "clock_ghz": 1.5,
      "dram_gb_per_chip": 48,
      "dram_bw_gb_s": 800,
      "sram_mb_per_core": 1.5,
      "eth_bw_gb_s_per_chip": 600
    }
  }
}
```

2. **Add galaxy spec** (if new) to `configs/hardware.json`:
```json
{
  "galaxies": {
    "my_galaxy": {
      "name": "My Galaxy",
      "chip": "my_chip",
      "chips_per_galaxy": 32,
      "internal_fabric_bw_tb_s": 20.0
    }
  }
}
```

3. **Add link specs** (if new) to `configs/links.json`:
```json
{
  "links": {
    "my_xy_link": {
      "name": "My XY Link",
      "bandwidth_gb_s": 100,
      "latency_us": 0.5,
      "num_links": 8,
      "bidirectional": true
    }
  }
}
```

4. **Add pod and cluster** to `configs/clusters.json`:
```json
{
  "pods": {
    "my_pod": {
      "name": "My Pod",
      "galaxy": "my_galaxy",
      "galaxies_per_pod": 4,
      "xy_link": "my_xy_link"
    }
  },
  "clusters": {
    "my_cluster": {
      "name": "My 4-Pod Cluster",
      "pod": "my_pod",
      "num_pods": 4,
      "z_link": "z_800g",
      "pod_grid": [2, 2, 1]
    }
  }
}
```

5. **Use it**:
```python
cluster = get_cluster("my_cluster")
print(cluster.summary())
```

### Run Configs (Model + Cluster Specific)

Each run config is a complete training setup file in `configs/runs/`:

```
configs/runs/
├── llama_70b_bh_9pod_default.json
├── llama_70b_bh_9pod_long_context.json
├── llama_70b_bh_9pod_muon.json
├── llama_7b_wh_1pod_fast.json
├── llama_405b_bh_16pod_zero3.json
└── mixtral_8x7b_bh_9pod_ep.json
```

**Use it:**
```python
from tt_cluster_topology import load_run, list_runs

# See available runs
print(list_runs())

# Load and analyze a run
cluster, config, calc = load_run("llama_70b_bh_9pod_default")
print(calc.summary())
```

**Create your own run config** - `configs/runs/my_run.json`:
```json
{
  "name": "My Custom Run",
  "description": "Description of this training setup",
  
  "cluster": "bh_9pod",
  "model": "llama_70b",
  
  "parallelism": {
    "dp": 144,
    "tp": 8,
    "pp": 1,
    "ep": 1
  },
  
  "training": {
    "micro_batch_size": 4,
    "seq_length": 4096,
    "grad_accum_steps": 1
  },
  
  "optimizer": "adamw",
  
  "precision": {
    "weights": "bfloat16",
    "activations": "bfloat16",
    "gradients": "bfloat16",
    "optimizer_states": "float32",
    "master_weights": true,
    "stochastic_rounding": true
  },
  
  "memory_opts": {
    "gradient_checkpointing": false,
    "flash_attention": true,
    "zero_stage": 0
  },
  
  "notes": "Optional notes about this config"
}
```

**Available preset runs:**

| Run ID | Model | Cluster | Config |
|--------|-------|---------|--------|
| `llama_70b_bh_9pod_default` | LLaMA-70B | BH 9-Pod | DP=144, TP=8, seq=4K |
| `llama_70b_bh_9pod_long_context` | LLaMA-70B | BH 9-Pod | DP=36, TP=32, seq=32K, Ckpt |
| `llama_70b_bh_9pod_muon` | LLaMA-70B | BH 9-Pod | Muon optimizer |
| `llama_7b_wh_1pod_fast` | LLaMA-7B | WH 1-Pod | Fast iteration |
| `llama_405b_bh_16pod_zero3` | LLaMA-405B | BH 16-Pod | ZeRO-3, Ckpt |
| `mixtral_8x7b_bh_9pod_ep` | Mixtral-8x7B | BH 9-Pod | EP=8 for MoE |

### Adding a New Model

Add to `configs/models.json`:
```json
{
  "models": {
    "my_model": {
      "name": "My-Model-30B",
      "num_layers": 48,
      "hidden_dim": 6144,
      "ffn_dim": 16384,
      "num_heads": 48,
      "num_kv_heads": 8,
      "head_dim": 128,
      "vocab_size": 128000,
      "num_experts": null,
      "experts_per_token": null
    }
  }
}
```

For MoE models, set `num_experts` and `experts_per_token`.

## Cluster Topology Hierarchy

```
Cluster (multiple Superpods, e.g., 12 Superpods)
└── Superpod (9 pods in all-to-all)
    └── Pod (2×2 Galaxies = 4 Galaxies as 8×16 big-mesh)
        └── Galaxy (32 chips in 8×4 2D mesh/torus)
            └── Chip (e.g., 140 Tensix cores)
```

See [CLUSTER_TOPOLOGY.md](CLUSTER_TOPOLOGY.md) for formal definitions and references.

**Communication Tiers** (fastest to slowest):
1. `INTRA_CHIP` - NoC within chip (~50ns latency)
2. `INTRA_GALAXY` - Ethernet within galaxy (~760ns)
3. `INTRA_POD` - X/Y links between galaxies (~800ns)
4. `INTER_POD` - Z links between pods within Superpod (~2μs)
5. `INTER_SUPERPOD` - Z links between Superpods at cluster level (~2-3μs)

**Parallelism Mapping** (recommended):
- **TP** → `INTRA_GALAXY` (latency-sensitive, keep within galaxy)
- **PP** → `INTRA_POD` (moderate communication)
- **DP** → `INTER_POD` (within Superpod) or `INTER_SUPERPOD` (across Superpods)
- **EP** → `INTRA_POD` (AllToAll for expert dispatch)

## Optimizer & Precision Configuration

### Supported Optimizers

```python
from tt_perf_calculator import Optimizer, TrainingConfig

# Available optimizers with memory characteristics:
# - SGD:       4 bytes/param (momentum only)
# - ADAMW:     8 bytes/param (m + v states)
# - MUON:      8 bytes/param (momentum + orthogonalization)
# - ADAFACTOR: 2 bytes/param (factored states)

train = TrainingConfig(
    micro_batch_size=4,
    seq_length=4096,
    optimizer=Optimizer.ADAMW,  # or SGD, MUON, ADAFACTOR
)
```

### Precision Configuration

TT hardware typically uses BF16 with stochastic rounding for accuracy:

```python
from tt_perf_calculator import PrecisionConfig, DataType

# Typical TT config: BF16 compute + FP32 master weights + stochastic rounding
precision = PrecisionConfig(
    weights=DataType.BFLOAT16,
    activations=DataType.BFLOAT16,
    gradients=DataType.BFLOAT16,
    optimizer_states=DataType.FLOAT32,
    master_weights=True,           # Keep FP32 copy for accuracy
    stochastic_rounding=True,      # TT specialty
    matmul_accumulator=DataType.FLOAT32,
)

train = TrainingConfig(
    micro_batch_size=4,
    seq_length=4096,
    precision=precision,
)
```

### Memory Optimizations

```python
from tt_perf_calculator import MemoryOptimizations

mem_opts = MemoryOptimizations(
    # Gradient checkpointing (activation recomputation)
    gradient_checkpointing=True,   # Trade compute for memory
    checkpoint_ratio=1.0,          # Fraction of layers to checkpoint
    
    # Flash Attention
    flash_attention=True,          # O(N) vs O(N²) memory for attention
    
    # ZeRO optimizations
    zero_stage=1,                  # 0=none, 1=optimizer, 2=+grads, 3=+params
    
    # CPU offloading
    cpu_offload_optimizer=False,
    cpu_offload_params=False,
)

train = TrainingConfig(
    micro_batch_size=4,
    seq_length=4096,
    memory_opts=mem_opts,
)
```

### Memory Impact Examples

| Config | Optimizer Mem | Activation Mem | Notes |
|--------|---------------|----------------|-------|
| AdamW baseline | 8 bytes/param | O(N²) attention | Default |
| SGD | 4 bytes/param | - | 50% less optimizer mem |
| AdaFactor | 2 bytes/param | - | 75% less optimizer mem |
| Flash Attention | - | O(N) attention | 97% less at 32K seq |
| Grad Checkpoint | - | ~70% reduction | +33% FLOPs |
| ZeRO-3 | /DP | /DP | Shards everything |

## Output Metrics

| Metric | Description |
|--------|-------------|
| `tokens_per_sec` | Training throughput |
| `achieved_tflops` | Effective compute |
| `mfu` | Model FLOPS Utilization (achieved / peak) |
| `total_ms` | Time per training step |
| `compute_us` | Pure compute time |
| `dp_comm_us` | Data parallel AllReduce time |
| `tp_comm_us` | Tensor parallel communication |
| `pp_comm_us` | Pipeline parallel communication |
| `bubble_us` | Pipeline bubble overhead |

## Detailed Timing Breakdown

The calculator provides operation-level timing breakdown using `TTPerformanceCalculator` roofline models:

```
TIMING BREAKDOWN:
  Compute:              6545.10 ms ( 99.0%)
    [Optimizations: FlashAttn, GradCkpt]
    ├─ Attention:       2194.74 ms ( 33.5% of compute)
    │    ├─ QKV+O proj:   1363.48 ms ( 20.8%) [COMPUTE]
    │    ├─ Attn scores:   415.63 ms (  6.4%) [DRAM] ⚡
    │    ├─ Attn @ V:      415.63 ms (  6.4%)
    │    └─ Softmax:     (fused into FlashAttention)
    ├─ FFN/MLP:         3579.14 ms ( 54.7% of compute) [COMPUTE]
    ├─ LayerNorm:        503.35 ms (  7.7% of compute) [DRAM, 512 GB/s]
    └─ Optimizer:        267.87 ms (  4.1% of compute) [ADAMW]
  Communication:         225.20 ms (  3.4%)
    ...
```

### Bottleneck Types

Each operation shows its bottleneck classification:

| Bottleneck | Meaning |
|------------|---------|
| `[COMPUTE]` | Compute-bound (large matmuls, efficient) |
| `[DRAM]` | Memory-bound (softmax, layernorm, small ops) |
| `[BOTH]` | Both compute and memory bound (>65% each) |

### Optimizations Tracked

| Optimization | Effect on Timing |
|--------------|------------------|
| **FlashAttn** ⚡ | ~20% speedup on attention, softmax fused |
| **GradCkpt** | +33% compute time (recomputation overhead) |
| **ZeRO** | Reduced optimizer memory, may add communication |

### Key Insights from Breakdown

- **FFN dominates** (~55-70% of compute) for standard sequence lengths
- **Attention dominates** (~60%+) for long sequences (O(T²) scaling)
- **QKV projections** are the main attention cost (compute-bound matmuls)
- **LayerNorm/Softmax** are memory-bound but small fraction
- **Optimizer step** is memory-bound and typically <5%

## Files

| File | Purpose |
|------|---------|
| `tt_cluster_topology.py` | **Main entry point** - cluster perf calculator |
| `tt_perf_calculator.py` | Op-level performance models (matmul, softmax, etc.) |
| `tt_calculator.py` | Simplified config-based calculator |
| `tt_training_analyzer.py` | Interactive analysis CLI |
| `configs/` | JSON configuration files |
| `configs/runs/` | Model+cluster specific run configs |

## Example Session

```python
>>> from tt_cluster_topology import load_run, list_runs, get_config

# What runs are available?
>>> list_runs()
{'llama_70b_bh_9pod_default': 'LLaMA-70B on BH 9-Pod (Default)',
 'llama_70b_bh_9pod_long_context': 'LLaMA-70B on BH 9-Pod (32K Context)',
 'mixtral_8x7b_bh_9pod_ep': 'Mixtral-8x7B on BH 9-Pod (Expert Parallel)',
 ...}

# Load and analyze a pre-configured run
>>> cluster, config, calc = load_run("llama_70b_bh_9pod_default")
>>> print(calc.summary())
======================================================================
CLUSTER TRAINING ANALYSIS
======================================================================
...
TIMING BREAKDOWN:
  Compute:              6545.10 ms ( 99.0%)
    [Optimizations: FlashAttn]
    ├─ Attention:       2194.74 ms ( 33.5% of compute)
    │    ├─ QKV+O proj:   1363.48 ms ( 20.8%) [COMPUTE]
    │    ├─ Attn scores:   415.63 ms (  6.4%) [DRAM] ⚡
    │    ...
    ├─ FFN/MLP:         3579.14 ms ( 54.7% of compute) [COMPUTE]
    ...
THROUGHPUT:
  Tokens/sec:                357,029
  MFU:                         75.3%
======================================================================

# Or build a custom config
>>> from tt_cluster_topology import *
>>> cluster = get_cluster("bh_9pod")
>>> model = get_model("llama_70b")
>>> p = ParallelismConfig(dp_size=144, tp_size=8, pp_size=1)
>>> config = ClusterTrainingConfig(
...     model=model,
...     parallelism=p,
...     mapping=TopologyAwareMapping(),
...     memory_opts=MemoryOptimizations(flash_attention=True),
... )
>>> calc = ClusterTrainingCalculator(cluster, config)
>>> t = calc.estimate_total_step_time()
>>> print(f"{t['tokens_per_sec']:,.0f} tokens/sec, MFU={t['mfu']*100:.1f}%")
357,029 tokens/sec, MFU=75.3%
```
