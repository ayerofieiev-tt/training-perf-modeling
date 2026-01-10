#!/usr/bin/env python3
"""
TT Performance Calculator
=========================
Roofline performance estimation for Tenstorrent Wormhole and Blackhole hardware.

Based on:
- Perf_Modeling_Data__Wormhole.csv
- Perf_Modeling_Data__Blackhole.csv
- Performance_Models_for_Operations
- Matrix_Engine specifications
- Matrix_Multiply_FLOPS benchmarks

Author: TT-Train Team
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, Dict, List, Tuple
import math


# =============================================================================
# ENUMS AND CONSTANTS
# =============================================================================

class MathFidelity(Enum):
    """Math fidelity levels affecting compute throughput."""
    LoFi = 1    # 1 cycle per tile operation
    HiFi2 = 2   # 2 cycles per tile operation
    HiFi3 = 3   # 3 cycles per tile operation  
    HiFi4 = 4   # 4 cycles per tile operation


class DataType(Enum):
    """Supported data types with their byte sizes."""
    BFLOAT16 = 2
    FLOAT16 = 2
    FLOAT32 = 4
    BFLOAT8_B = 1
    BFLOAT4_B = 0.5
    INT8 = 1
    INT32 = 4


class BottleneckType(Enum):
    """Classification of operation bottleneck."""
    COMPUTE = "COMPUTE"
    DRAM = "DRAM"
    NOC = "NOC"
    L1_CAPACITY = "L1_CAPACITY"
    BOTH = "BOTH"      # Both compute and memory bound (>65% each)
    SLOW = "SLOW"      # Neither bound (<65% both) - needs optimization
    HOST = "HOST"


class Optimizer(Enum):
    """
    Optimizer types with their memory characteristics.
    
    Memory per parameter:
    - SGD: momentum only = 4 bytes (FP32)
    - AdamW: m + v states = 8 bytes (2× FP32)
    - Muon: momentum + orthogonal state = 8 bytes (2× FP32)
    - AdaFactor: row/col stats = ~2 bytes (factored)
    """
    SGD = "sgd"
    ADAM = "adam"
    ADAMW = "adamw"
    MUON = "muon"          # Momentum + orthogonalization
    ADAFACTOR = "adafactor"  # Memory-efficient
    
    @property
    def bytes_per_param(self) -> float:
        """Optimizer state memory per parameter."""
        return {
            Optimizer.SGD: 4,        # momentum (FP32)
            Optimizer.ADAM: 8,       # m + v (2× FP32)
            Optimizer.ADAMW: 8,      # m + v (2× FP32)
            Optimizer.MUON: 8,       # momentum + orthog state
            Optimizer.ADAFACTOR: 2,  # factored (approximate)
        }[self]
    
    @property
    def extra_flops_ratio(self) -> float:
        """Extra FLOPs for optimizer step relative to gradient size."""
        return {
            Optimizer.SGD: 2,        # momentum update + param update
            Optimizer.ADAM: 10,      # m, v updates, bias correction, param update
            Optimizer.ADAMW: 10,
            Optimizer.MUON: 15,      # includes orthogonalization
            Optimizer.ADAFACTOR: 8,
        }[self]


@dataclass
class PrecisionConfig:
    """
    Precision settings for different training components.
    
    TT typically uses BF16 compute with stochastic rounding for accuracy.
    """
    # Weights and activations
    weights: DataType = DataType.BFLOAT16
    activations: DataType = DataType.BFLOAT16
    gradients: DataType = DataType.BFLOAT16
    
    # Optimizer states (usually FP32 for stability)
    optimizer_states: DataType = DataType.FLOAT32
    
    # Master weights (for mixed precision)
    master_weights: bool = True  # Keep FP32 copy of weights
    
    # Stochastic rounding (TT specialty)
    stochastic_rounding: bool = True
    
    # Accumulation precision
    matmul_accumulator: DataType = DataType.FLOAT32  # Accumulate in FP32
    
    @property
    def weight_bytes(self) -> float:
        return self.weights.value
    
    @property
    def activation_bytes(self) -> float:
        return self.activations.value
    
    @property
    def gradient_bytes(self) -> float:
        return self.gradients.value
    
    @property
    def master_weight_bytes(self) -> float:
        """Extra memory for master weights if using mixed precision."""
        if self.master_weights and self.weights != DataType.FLOAT32:
            return 4  # FP32 master copy
        return 0


@dataclass  
class MemoryOptimizations:
    """Memory optimization settings."""
    
    # Gradient checkpointing / activation recomputation
    gradient_checkpointing: bool = False
    checkpoint_ratio: float = 1.0  # Fraction of layers to checkpoint (1.0 = all)
    
    # Flash Attention
    flash_attention: bool = True
    
    # ZeRO optimizations
    zero_stage: int = 0  # 0=none, 1=optimizer, 2=+gradients, 3=+params
    
    # Offloading
    cpu_offload_optimizer: bool = False
    cpu_offload_params: bool = False
    
    @property
    def activation_memory_factor(self) -> float:
        """
        Factor for activation memory relative to baseline.
        
        With checkpointing, only store sqrt(L) activations but recompute.
        Flash attention reduces attention memory from O(N²) to O(N).
        """
        factor = 1.0
        
        if self.gradient_checkpointing:
            # Checkpointing reduces stored activations by checkpoint_ratio
            # but we still need some activations for the checkpointed sections
            factor *= (1 - self.checkpoint_ratio * 0.7)  # ~70% reduction
        
        return factor
    
    @property 
    def recompute_flops_factor(self) -> float:
        """Extra FLOPs from activation recomputation."""
        if self.gradient_checkpointing:
            # Recompute forward pass for checkpointed layers
            return 1.0 + self.checkpoint_ratio * 0.33  # ~33% extra for full checkpoint
        return 1.0


# =============================================================================
# HARDWARE SPECIFICATIONS
# =============================================================================

@dataclass
class HardwareSpec:
    """Hardware specifications for a TT device."""
    name: str
    
    # Compute
    tensix_cores_per_chip: int
    clock_ghz: float
    
    # Memory
    dram_gb_per_chip: float
    dram_bw_gb_s: float
    sram_mb_per_core: float
    
    # NoC
    noc_bw_tb_s: float
    noc_link_bw_gb_s: float
    
    # Fabric (for multi-chip)
    eth_bw_gb_s_per_chip: float
    
    # Defaults at end
    mul_adds_per_cycle: int = 4096  # 8x16 × 16x16 matrix engine
    chips_per_galaxy: int = 1
    
    @property
    def sram_mb_per_chip(self) -> float:
        return self.tensix_cores_per_chip * self.sram_mb_per_core
    
    @property
    def tflops_per_core_lofi(self) -> float:
        """Peak TFLOPS per core at LoFi."""
        return self.mul_adds_per_cycle * self.clock_ghz / 1000  # 4096 * 1.0 / 1000 = 4.096
    
    @property
    def tflops_per_chip_lofi(self) -> float:
        """Peak TFLOPS per chip at LoFi."""
        return self.tflops_per_core_lofi * self.tensix_cores_per_chip
    
    def tflops_per_chip(self, fidelity: MathFidelity) -> float:
        """Peak TFLOPS per chip at given math fidelity."""
        return self.tflops_per_chip_lofi / fidelity.value
    
    def tflops_per_galaxy(self, fidelity: MathFidelity) -> float:
        """Peak TFLOPS per Galaxy at given math fidelity."""
        return self.tflops_per_chip(fidelity) * self.chips_per_galaxy
    
    @property
    def dram_bw_tb_s_per_galaxy(self) -> float:
        """Aggregate DRAM bandwidth for Galaxy."""
        return self.dram_bw_gb_s * self.chips_per_galaxy / 1000
    
    @property
    def dram_gb_per_galaxy(self) -> float:
        """Total DRAM capacity for Galaxy."""
        return self.dram_gb_per_chip * self.chips_per_galaxy
    
    @property
    def sram_gb_per_galaxy(self) -> float:
        """Total SRAM capacity for Galaxy."""
        return self.sram_mb_per_chip * self.chips_per_galaxy / 1000
    
    def critical_intensity(self, fidelity: MathFidelity) -> float:
        """
        Critical arithmetic intensity (FLOPs/byte) where compute = memory time.
        Operations above this are compute-bound, below are memory-bound.
        """
        peak_tflops = self.tflops_per_chip(fidelity)
        dram_bw_tb_s = self.dram_bw_gb_s / 1000
        return peak_tflops / dram_bw_tb_s  # TFLOP/TB = FLOP/byte


# Pre-defined hardware configurations from project data
WORMHOLE_N150 = HardwareSpec(
    name="Wormhole n150s",
    tensix_cores_per_chip=72,      # 80 total, 72 usable after harvesting
    clock_ghz=1.0,
    dram_gb_per_chip=12,
    dram_bw_gb_s=288,              # GDDR6 @ 12 GT/s
    sram_mb_per_core=1.5,
    noc_bw_tb_s=1.4,
    noc_link_bw_gb_s=83,
    eth_bw_gb_s_per_chip=200,      # 16 × 100GbE = 1.6 Tb/s = 200 GB/s
    chips_per_galaxy=1,
)

WORMHOLE_N300 = HardwareSpec(
    name="Wormhole n300s",
    tensix_cores_per_chip=128,     # 64 per ASIC × 2
    clock_ghz=1.0,
    dram_gb_per_chip=24,
    dram_bw_gb_s=576,              # 288 × 2
    sram_mb_per_core=1.5,
    noc_bw_tb_s=2.8,               # 1.4 × 2
    noc_link_bw_gb_s=83,
    eth_bw_gb_s_per_chip=400,
    chips_per_galaxy=1,
)

WORMHOLE_GALAXY = HardwareSpec(
    name="Wormhole Galaxy",
    tensix_cores_per_chip=80,      # Full 80 cores in Galaxy config
    clock_ghz=1.0,
    dram_gb_per_chip=12,
    dram_bw_gb_s=288,
    sram_mb_per_core=1.5,
    noc_bw_tb_s=1.4,
    noc_link_bw_gb_s=83,
    eth_bw_gb_s_per_chip=200,
    chips_per_galaxy=32,
)

BLACKHOLE_CHIP = HardwareSpec(
    name="Blackhole",
    tensix_cores_per_chip=140,
    clock_ghz=1.35,
    dram_gb_per_chip=32,
    dram_bw_gb_s=512,
    sram_mb_per_core=1.5,          # 210 MB / 140 cores
    noc_bw_tb_s=1.4,
    noc_link_bw_gb_s=200,
    eth_bw_gb_s_per_chip=480,      # 10 × 400GbE × 48 GB/s effective
    chips_per_galaxy=1,
)

BLACKHOLE_GALAXY = HardwareSpec(
    name="Blackhole Galaxy",
    tensix_cores_per_chip=140,
    clock_ghz=1.35,
    dram_gb_per_chip=32,
    dram_bw_gb_s=512,
    sram_mb_per_core=1.5,
    noc_bw_tb_s=1.4,
    noc_link_bw_gb_s=200,
    eth_bw_gb_s_per_chip=480,
    chips_per_galaxy=32,
)


# =============================================================================
# PERFORMANCE MODEL RESULTS
# =============================================================================

@dataclass
class PerfModelResult:
    """Result of a performance model calculation."""
    operation: str
    
    # Timing
    ideal_compute_cycles: int
    ideal_compute_ns: float
    ideal_memory_ns: float
    theoretical_time_ns: float
    
    # Throughput
    achieved_tflops: float
    achieved_dram_bw_gb_s: float
    
    # Utilization
    compute_utilization_pct: float
    memory_utilization_pct: float
    
    # Classification
    bottleneck: BottleneckType
    arithmetic_intensity: float
    critical_intensity: float
    
    # Raw numbers
    total_flops: int
    total_bytes: int
    num_cores: int
    
    def summary(self) -> str:
        """Human-readable summary."""
        return f"""
{self.operation} Performance Model
{'=' * 50}
Dimensions:
  Total FLOPs:     {self.total_flops:,} ({self.total_flops/1e12:.3f} TFLOPs)
  Total Bytes:     {self.total_bytes:,} ({self.total_bytes/1e9:.3f} GB)
  Cores Used:      {self.num_cores}

Timing:
  Compute Time:    {self.ideal_compute_ns/1e6:.3f} ms ({self.ideal_compute_cycles:,} cycles)
  Memory Time:     {self.ideal_memory_ns/1e6:.3f} ms
  Theoretical:     {self.theoretical_time_ns/1e6:.3f} ms

Throughput:
  Achieved TFLOPs: {self.achieved_tflops:.2f}
  Achieved BW:     {self.achieved_dram_bw_gb_s:.1f} GB/s

Utilization:
  Compute:         {self.compute_utilization_pct:.1f}%
  Memory:          {self.memory_utilization_pct:.1f}%

Roofline Analysis:
  Arithmetic Int:  {self.arithmetic_intensity:.2f} FLOPs/byte
  Critical Int:    {self.critical_intensity:.2f} FLOPs/byte
  Bottleneck:      {self.bottleneck.value}
"""


# =============================================================================
# OPERATION PERFORMANCE MODELS
# =============================================================================

class TTPerformanceCalculator:
    """
    Performance calculator for Tenstorrent hardware.
    
    Implements roofline models based on tt-metal's OpPerformanceModel.
    """
    
    def __init__(self, hw: HardwareSpec):
        self.hw = hw
    
    def matmul(
        self,
        M: int,
        K: int, 
        N: int,
        fidelity: MathFidelity = MathFidelity.HiFi4,
        dtype: DataType = DataType.BFLOAT16,
        num_cores: Optional[int] = None,
        batch_size: int = 1,
    ) -> PerfModelResult:
        """
        Performance model for matrix multiplication.
        
        Computes X[batch, M, K] @ W[K, N] -> Y[batch, M, N]
        
        Based on tt-metal's create_op_performance_model_for_matmul:
        - 4096 multiply-adds per cycle per core
        - Scaled by math fidelity multiplier
        """
        if num_cores is None:
            num_cores = self.hw.tensix_cores_per_chip
        
        # FLOPs calculation: 2 * M * K * N * batch (multiply + add per element)
        total_flops = 2 * M * K * N * batch_size
        
        # Bytes calculation (all tensors from/to DRAM worst case)
        bytes_per_elem = dtype.value
        bytes_X = batch_size * M * K * bytes_per_elem
        bytes_W = K * N * bytes_per_elem
        bytes_Y = batch_size * M * N * bytes_per_elem
        total_bytes = bytes_X + bytes_W + bytes_Y
        
        # Ideal compute cycles (from tt-metal matmul_op.cpp)
        # cycles = (num_mul_adds) / (num_cores * 4096) * fidelity_multiplier
        tensix_mul_adds_per_cycle = 4096
        ideal_compute_cycles = math.ceil(
            (total_flops / (num_cores * tensix_mul_adds_per_cycle)) * fidelity.value
        )
        
        # Convert to time
        clock_ns = 1.0 / self.hw.clock_ghz  # ns per cycle
        ideal_compute_ns = ideal_compute_cycles * clock_ns
        
        # Memory time
        dram_bw_bytes_per_ns = self.hw.dram_bw_gb_s  # GB/s = bytes/ns
        ideal_memory_ns = total_bytes / dram_bw_bytes_per_ns
        
        # Theoretical time is max of compute and memory
        theoretical_time_ns = max(ideal_compute_ns, ideal_memory_ns)
        
        # Achieved throughput
        achieved_tflops = (total_flops / theoretical_time_ns) / 1000  # TFLOP/s
        achieved_dram_bw = total_bytes / theoretical_time_ns  # GB/s
        
        # Utilization
        peak_tflops = self.hw.tflops_per_chip(fidelity)
        compute_util = (achieved_tflops / peak_tflops) * 100
        memory_util = (achieved_dram_bw / self.hw.dram_bw_gb_s) * 100
        
        # Roofline analysis
        arithmetic_intensity = total_flops / total_bytes
        critical_intensity = self.hw.critical_intensity(fidelity)
        
        # Bottleneck classification
        if compute_util > 65 and memory_util > 65:
            bottleneck = BottleneckType.BOTH
        elif compute_util > 65:
            bottleneck = BottleneckType.COMPUTE
        elif memory_util > 65:
            bottleneck = BottleneckType.DRAM
        else:
            bottleneck = BottleneckType.SLOW
        
        return PerfModelResult(
            operation=f"MatMul({M}×{K} @ {K}×{N}, batch={batch_size})",
            ideal_compute_cycles=ideal_compute_cycles,
            ideal_compute_ns=ideal_compute_ns,
            ideal_memory_ns=ideal_memory_ns,
            theoretical_time_ns=theoretical_time_ns,
            achieved_tflops=achieved_tflops,
            achieved_dram_bw_gb_s=achieved_dram_bw,
            compute_utilization_pct=compute_util,
            memory_utilization_pct=memory_util,
            bottleneck=bottleneck,
            arithmetic_intensity=arithmetic_intensity,
            critical_intensity=critical_intensity,
            total_flops=total_flops,
            total_bytes=total_bytes,
            num_cores=num_cores,
        )
    
    def eltwise_binary(
        self,
        num_elements: int,
        dtype: DataType = DataType.BFLOAT16,
        num_cores: Optional[int] = None,
    ) -> PerfModelResult:
        """
        Performance model for elementwise binary operations (add, sub, mul).
        
        Based on tt-metal's BinaryDeviceOperation::create_op_performance_model:
        - 80 B/cycle unpacker bandwidth (memory-bound)
        - Math can do 128 datums/cycle but unpacker can't keep up
        """
        if num_cores is None:
            num_cores = self.hw.tensix_cores_per_chip
        
        bytes_per_elem = dtype.value
        
        # Two inputs + one output
        total_bytes = num_elements * bytes_per_elem * 3
        
        # FLOPs: 1 op per element
        total_flops = num_elements
        
        # Eltwise is memory-bound: 80 B/cycle unpacker bandwidth
        unpacker_bw_bytes_per_cycle = 80
        ideal_cycles = total_bytes / unpacker_bw_bytes_per_cycle / num_cores
        
        clock_ns = 1.0 / self.hw.clock_ghz
        ideal_compute_ns = ideal_cycles * clock_ns
        
        # Memory time for DRAM access
        dram_bw_bytes_per_ns = self.hw.dram_bw_gb_s
        ideal_memory_ns = total_bytes / dram_bw_bytes_per_ns
        
        theoretical_time_ns = max(ideal_compute_ns, ideal_memory_ns)
        
        # Achieved throughput (eltwise TFLOPS is very low - 0.128 per core at LoFi)
        achieved_tflops = (total_flops / theoretical_time_ns) / 1000
        achieved_dram_bw = total_bytes / theoretical_time_ns
        
        # For eltwise, peak is 0.128 TFLOPS per core (8×16 ops per cycle)
        peak_eltwise_tflops = 0.128 * num_cores
        compute_util = (achieved_tflops / peak_eltwise_tflops) * 100
        memory_util = (achieved_dram_bw / self.hw.dram_bw_gb_s) * 100
        
        arithmetic_intensity = total_flops / total_bytes
        critical_intensity = peak_eltwise_tflops * 1000 / self.hw.dram_bw_gb_s
        
        bottleneck = BottleneckType.DRAM  # Eltwise is always memory-bound
        
        return PerfModelResult(
            operation=f"Eltwise Binary ({num_elements:,} elements)",
            ideal_compute_cycles=int(ideal_cycles),
            ideal_compute_ns=ideal_compute_ns,
            ideal_memory_ns=ideal_memory_ns,
            theoretical_time_ns=theoretical_time_ns,
            achieved_tflops=achieved_tflops,
            achieved_dram_bw_gb_s=achieved_dram_bw,
            compute_utilization_pct=compute_util,
            memory_utilization_pct=memory_util,
            bottleneck=bottleneck,
            arithmetic_intensity=arithmetic_intensity,
            critical_intensity=critical_intensity,
            total_flops=total_flops,
            total_bytes=total_bytes,
            num_cores=num_cores,
        )
    
    def reduction(
        self,
        input_elements: int,
        reduction_dim_size: int,
        dtype: DataType = DataType.BFLOAT16,
        fidelity: MathFidelity = MathFidelity.HiFi4,
        num_cores: Optional[int] = None,
    ) -> PerfModelResult:
        """
        Performance model for reduction operations (sum, mean, max).
        
        Matrix engine does 16x16 reduce in a single cycle = 512 ops/cycle at LoFi.
        """
        if num_cores is None:
            num_cores = self.hw.tensix_cores_per_chip
        
        output_elements = input_elements // reduction_dim_size
        bytes_per_elem = dtype.value
        
        total_bytes = (input_elements + output_elements) * bytes_per_elem
        total_flops = input_elements  # ~1 op per input element
        
        # 16x16 = 512 ops per cycle per core at LoFi
        ops_per_cycle = 512 / fidelity.value
        ideal_cycles = total_flops / (num_cores * ops_per_cycle)
        
        clock_ns = 1.0 / self.hw.clock_ghz
        ideal_compute_ns = ideal_cycles * clock_ns
        
        dram_bw_bytes_per_ns = self.hw.dram_bw_gb_s
        ideal_memory_ns = total_bytes / dram_bw_bytes_per_ns
        
        theoretical_time_ns = max(ideal_compute_ns, ideal_memory_ns)
        
        achieved_tflops = (total_flops / theoretical_time_ns) / 1000
        achieved_dram_bw = total_bytes / theoretical_time_ns
        
        # Peak reduction: 0.512 TFLOPS per core at LoFi
        peak_reduction_tflops = (0.512 / fidelity.value) * num_cores
        compute_util = (achieved_tflops / peak_reduction_tflops) * 100
        memory_util = (achieved_dram_bw / self.hw.dram_bw_gb_s) * 100
        
        arithmetic_intensity = total_flops / total_bytes
        critical_intensity = peak_reduction_tflops * 1000 / self.hw.dram_bw_gb_s
        
        if compute_util > 65 and memory_util > 65:
            bottleneck = BottleneckType.BOTH
        elif memory_util > compute_util:
            bottleneck = BottleneckType.DRAM
        else:
            bottleneck = BottleneckType.COMPUTE
        
        return PerfModelResult(
            operation=f"Reduction ({input_elements:,} -> {output_elements:,})",
            ideal_compute_cycles=int(ideal_cycles),
            ideal_compute_ns=ideal_compute_ns,
            ideal_memory_ns=ideal_memory_ns,
            theoretical_time_ns=theoretical_time_ns,
            achieved_tflops=achieved_tflops,
            achieved_dram_bw_gb_s=achieved_dram_bw,
            compute_utilization_pct=compute_util,
            memory_utilization_pct=memory_util,
            bottleneck=bottleneck,
            arithmetic_intensity=arithmetic_intensity,
            critical_intensity=critical_intensity,
            total_flops=total_flops,
            total_bytes=total_bytes,
            num_cores=num_cores,
        )
    
    def softmax(
        self,
        batch: int,
        seq_len: int,
        num_heads: int,
        dtype: DataType = DataType.BFLOAT16,
        num_cores: Optional[int] = None,
    ) -> PerfModelResult:
        """
        Performance model for softmax over attention scores.
        
        Softmax is memory-bound: exp, sum, divide operations but
        limited by data movement.
        """
        if num_cores is None:
            num_cores = self.hw.tensix_cores_per_chip
        
        # Attention scores shape: [batch, num_heads, seq_len, seq_len]
        num_elements = batch * num_heads * seq_len * seq_len
        bytes_per_elem = dtype.value
        
        # Read input, write output
        total_bytes = num_elements * bytes_per_elem * 2
        
        # ~5 ops per element (sub max, exp, sum, divide, etc.)
        total_flops = num_elements * 5
        
        # Memory-bound operation
        dram_bw_bytes_per_ns = self.hw.dram_bw_gb_s
        ideal_memory_ns = total_bytes / dram_bw_bytes_per_ns
        
        # SFPU ops for exp/div - relatively slow
        # Estimate based on memory being the bottleneck
        theoretical_time_ns = ideal_memory_ns
        
        achieved_tflops = (total_flops / theoretical_time_ns) / 1000
        achieved_dram_bw = total_bytes / theoretical_time_ns
        
        memory_util = (achieved_dram_bw / self.hw.dram_bw_gb_s) * 100
        
        return PerfModelResult(
            operation=f"Softmax (batch={batch}, heads={num_heads}, seq={seq_len})",
            ideal_compute_cycles=0,  # Memory-bound
            ideal_compute_ns=0,
            ideal_memory_ns=ideal_memory_ns,
            theoretical_time_ns=theoretical_time_ns,
            achieved_tflops=achieved_tflops,
            achieved_dram_bw_gb_s=achieved_dram_bw,
            compute_utilization_pct=0,
            memory_utilization_pct=memory_util,
            bottleneck=BottleneckType.DRAM,
            arithmetic_intensity=total_flops / total_bytes,
            critical_intensity=self.hw.critical_intensity(MathFidelity.HiFi4),
            total_flops=total_flops,
            total_bytes=total_bytes,
            num_cores=num_cores,
        )
    
    def layernorm(
        self,
        batch: int,
        seq_len: int,
        hidden_dim: int,
        dtype: DataType = DataType.BFLOAT16,
        num_cores: Optional[int] = None,
    ) -> PerfModelResult:
        """
        Performance model for LayerNorm.
        
        LayerNorm is memory-bound with ~10 ops per element
        (mean, variance, normalize, scale, bias).
        """
        if num_cores is None:
            num_cores = self.hw.tensix_cores_per_chip
        
        num_elements = batch * seq_len * hidden_dim
        bytes_per_elem = dtype.value
        
        # Input + output + gamma + beta
        total_bytes = num_elements * bytes_per_elem * 2 + hidden_dim * bytes_per_elem * 2
        total_flops = num_elements * 10  # ~10 ops per element
        
        dram_bw_bytes_per_ns = self.hw.dram_bw_gb_s
        ideal_memory_ns = total_bytes / dram_bw_bytes_per_ns
        
        theoretical_time_ns = ideal_memory_ns
        
        achieved_tflops = (total_flops / theoretical_time_ns) / 1000
        achieved_dram_bw = total_bytes / theoretical_time_ns
        
        memory_util = (achieved_dram_bw / self.hw.dram_bw_gb_s) * 100
        
        return PerfModelResult(
            operation=f"LayerNorm (batch={batch}, seq={seq_len}, dim={hidden_dim})",
            ideal_compute_cycles=0,
            ideal_compute_ns=0,
            ideal_memory_ns=ideal_memory_ns,
            theoretical_time_ns=theoretical_time_ns,
            achieved_tflops=achieved_tflops,
            achieved_dram_bw_gb_s=achieved_dram_bw,
            compute_utilization_pct=0,
            memory_utilization_pct=memory_util,
            bottleneck=BottleneckType.DRAM,
            arithmetic_intensity=total_flops / total_bytes,
            critical_intensity=self.hw.critical_intensity(MathFidelity.HiFi4),
            total_flops=total_flops,
            total_bytes=total_bytes,
            num_cores=num_cores,
        )


# =============================================================================
# TRANSFORMER MODEL CALCULATOR
# =============================================================================

@dataclass
class TransformerConfig:
    """Configuration for a transformer model."""
    name: str
    num_layers: int
    hidden_dim: int
    ffn_dim: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    vocab_size: int
    
    # MoE specific (None for dense models)
    num_experts: Optional[int] = None
    experts_per_token: Optional[int] = None
    
    @property
    def is_moe(self) -> bool:
        return self.num_experts is not None
    
    @property
    def total_params(self) -> int:
        """Approximate total parameters."""
        # Attention: Q, K, V, O projections
        attn_params = self.hidden_dim * self.hidden_dim * 4
        
        # MLP/FFN
        if self.is_moe:
            # Each expert has gate + up + down projections
            mlp_params_per_expert = 3 * self.hidden_dim * self.ffn_dim
            mlp_params = mlp_params_per_expert * self.num_experts
            # Router
            mlp_params += self.hidden_dim * self.num_experts
        else:
            mlp_params = 3 * self.hidden_dim * self.ffn_dim  # SwiGLU
        
        layer_params = attn_params + mlp_params
        
        # Embeddings
        embed_params = 2 * self.vocab_size * self.hidden_dim
        
        return self.num_layers * layer_params + embed_params
    
    @property
    def active_params(self) -> int:
        """Active parameters per forward pass (different for MoE)."""
        if not self.is_moe:
            return self.total_params
        
        # Attention params (always active)
        attn_params = self.hidden_dim * self.hidden_dim * 4
        
        # Only k experts active per token
        mlp_params_per_expert = 3 * self.hidden_dim * self.ffn_dim
        active_mlp_params = mlp_params_per_expert * self.experts_per_token
        
        layer_params = attn_params + active_mlp_params
        embed_params = 2 * self.vocab_size * self.hidden_dim
        
        return self.num_layers * layer_params + embed_params


# Pre-defined model configurations
LLAMA_7B = TransformerConfig(
    name="LLaMA-7B",
    num_layers=32,
    hidden_dim=4096,
    ffn_dim=11008,
    num_heads=32,
    num_kv_heads=32,
    head_dim=128,
    vocab_size=32000,
)

LLAMA_70B = TransformerConfig(
    name="LLaMA-70B",
    num_layers=80,
    hidden_dim=8192,
    ffn_dim=28672,
    num_heads=64,
    num_kv_heads=8,
    head_dim=128,
    vocab_size=32000,
)

QWEN_7B = TransformerConfig(
    name="Qwen-7B",
    num_layers=32,
    hidden_dim=4096,
    ffn_dim=11008,
    num_heads=32,
    num_kv_heads=32,
    head_dim=128,
    vocab_size=151936,  # Large vocab - can cause L1 overflow!
)

DEEPSEEK_MOE_16B = TransformerConfig(
    name="DeepSeek-MoE-16B",
    num_layers=28,
    hidden_dim=2048,
    ffn_dim=1408,
    num_heads=16,
    num_kv_heads=16,
    head_dim=128,
    vocab_size=102400,
    num_experts=64,
    experts_per_token=6,
)


@dataclass  
class TrainingConfig:
    """Configuration for training run."""
    micro_batch_size: int
    seq_length: int
    grad_accum_steps: int = 1
    
    # Parallelism
    dp_size: int = 1
    tp_size: int = 1
    pp_size: int = 1
    ep_size: int = 1  # Expert parallel
    
    # Precision (legacy - use precision_config for fine control)
    fidelity: MathFidelity = MathFidelity.HiFi4
    dtype: DataType = DataType.BFLOAT16
    
    # Advanced configs
    optimizer: Optimizer = Optimizer.ADAMW
    precision: Optional[PrecisionConfig] = None
    memory_opts: Optional[MemoryOptimizations] = None
    
    def __post_init__(self):
        if self.precision is None:
            self.precision = PrecisionConfig()
        if self.memory_opts is None:
            self.memory_opts = MemoryOptimizations()
    
    @property
    def global_batch_tokens(self) -> int:
        """Total tokens per optimizer step."""
        return self.micro_batch_size * self.seq_length * self.grad_accum_steps * self.dp_size


class TransformerPerfCalculator:
    """
    Performance calculator for transformer training.
    """
    
    def __init__(self, hw: HardwareSpec, model: TransformerConfig, train: TrainingConfig):
        self.hw = hw
        self.model = model
        self.train = train
        self.op_calc = TTPerformanceCalculator(hw)
    
    def estimate_layer_flops(self) -> Dict[str, int]:
        """Estimate FLOPs per layer for forward pass."""
        B = self.train.micro_batch_size
        T = self.train.seq_length
        D = self.model.hidden_dim
        F = self.model.ffn_dim
        H = self.model.num_heads
        Hkv = self.model.num_kv_heads
        
        flops = {}
        
        # Attention projections: Q, K, V, O
        # Q: [B, T, D] @ [D, D] -> [B, T, D]
        flops['attn_qkvo'] = 4 * (2 * B * T * D * D)
        
        # Attention scores: Q @ K^T
        # [B, H, T, head_dim] @ [B, H, head_dim, T] -> [B, H, T, T]
        flops['attn_qk'] = 2 * B * H * T * T * (D // H)
        
        # Attention @ V
        # [B, H, T, T] @ [B, H, T, head_dim] -> [B, H, T, head_dim]
        flops['attn_v'] = 2 * B * H * T * T * (D // H)
        
        # Softmax (~5 ops per element)
        flops['softmax'] = 5 * B * H * T * T
        
        # LayerNorm (~10 ops per element, 2 per layer)
        flops['layernorm'] = 2 * 10 * B * T * D
        
        # FFN/MLP (SwiGLU: gate, up, down)
        if self.model.is_moe:
            # Only k experts active
            k = self.model.experts_per_token
            flops['ffn'] = k * 3 * (2 * B * T * D * F)
            # Router
            flops['router'] = 2 * B * T * D * self.model.num_experts
        else:
            flops['ffn'] = 3 * (2 * B * T * D * F)
        
        return flops
    
    def estimate_training_flops_per_step(self) -> int:
        """
        Total FLOPs for one training step (forward + backward).
        
        Rule of thumb: 6 × params × tokens for training
        - 2× for forward pass (multiply + add)
        - 4× for backward pass (2× gradients for activations, 2× for weights)
        
        Adjustments:
        - Gradient checkpointing adds ~33% extra FLOPs for recomputation
        - Flash attention doesn't change FLOPs, just memory pattern
        """
        layer_flops = self.estimate_layer_flops()
        fwd_flops_per_layer = sum(layer_flops.values())
        
        # Training = 3× forward (1 fwd + 2 bwd)
        train_flops_per_layer = 3 * fwd_flops_per_layer
        
        # Apply recomputation overhead from gradient checkpointing
        recompute_factor = self.train.memory_opts.recompute_flops_factor
        train_flops_per_layer = int(train_flops_per_layer * recompute_factor)
        
        total_flops = train_flops_per_layer * self.model.num_layers
        
        # Add embedding layer flops
        B = self.train.micro_batch_size
        T = self.train.seq_length
        V = self.model.vocab_size
        D = self.model.hidden_dim
        embed_flops = 3 * 2 * B * T * V * D  # Forward + backward
        
        total_flops += embed_flops
        
        # Add optimizer step FLOPs
        optimizer_flops = int(self.model.total_params * self.train.optimizer.extra_flops_ratio)
        total_flops += optimizer_flops
        
        # Multiply by gradient accumulation steps
        return total_flops * self.train.grad_accum_steps
    
    def estimate_memory_bytes(self) -> Dict[str, int]:
        """
        Estimate memory requirements with full precision/optimizer modeling.
        
        Memory breakdown:
        - weights: model parameters
        - master_weights: FP32 copy for mixed precision (if enabled)
        - gradients: gradient tensors
        - optimizer: optimizer states (varies by optimizer)
        - activations: stored activations for backward pass
        """
        memory = {}
        prec = self.train.precision
        mem_opts = self.train.memory_opts
        params = self.model.total_params
        
        # Model weights
        memory['weights'] = int(params * prec.weight_bytes)
        
        # Master weights (FP32 copy for mixed precision training)
        memory['master_weights'] = int(params * prec.master_weight_bytes)
        
        # Gradients
        memory['gradients'] = int(params * prec.gradient_bytes)
        
        # Optimizer states (depends on optimizer type)
        memory['optimizer'] = int(params * self.train.optimizer.bytes_per_param)
        
        # Activations
        B = self.train.micro_batch_size
        T = self.train.seq_length
        D = self.model.hidden_dim
        H = self.model.num_heads
        L = self.model.num_layers
        
        # Per-layer activation storage:
        # - Input to attention: B × T × D
        # - Q, K, V: 3 × B × T × D  
        # - Attention scores: B × H × T × T (this is the big one!)
        # - FFN intermediates: B × T × FFN_dim
        
        per_layer_activations = (
            B * T * D +                    # Input
            3 * B * T * D +                # Q, K, V
            B * T * self.model.ffn_dim +   # FFN up projection
            B * T * D                      # Output
        )
        
        # Attention scores memory
        if mem_opts.flash_attention:
            # Flash attention: O(N) memory - only store output, not scores
            attention_memory_per_layer = B * T * D  # Just the output
        else:
            # Standard attention: O(N²) memory - store full attention matrix
            attention_memory_per_layer = B * H * T * T
        
        per_layer_activations += attention_memory_per_layer
        
        # Total activations with checkpointing factor
        total_activation_bytes = (
            per_layer_activations * L * prec.activation_bytes * 
            mem_opts.activation_memory_factor
        )
        memory['activations'] = int(total_activation_bytes)
        
        # ZeRO sharding effects
        if mem_opts.zero_stage >= 1:
            memory['optimizer'] //= self.train.dp_size
        if mem_opts.zero_stage >= 2:
            memory['gradients'] //= self.train.dp_size
        if mem_opts.zero_stage >= 3:
            memory['weights'] //= self.train.dp_size
            memory['master_weights'] //= self.train.dp_size
        
        return memory
    
    def estimate_memory_summary(self) -> Dict[str, float]:
        """Get memory summary in GB with breakdown."""
        mem = self.estimate_memory_bytes()
        total = sum(mem.values())
        
        return {
            'weights_gb': mem['weights'] / 1e9,
            'master_weights_gb': mem['master_weights'] / 1e9,
            'gradients_gb': mem['gradients'] / 1e9,
            'optimizer_gb': mem['optimizer'] / 1e9,
            'activations_gb': mem['activations'] / 1e9,
            'total_gb': total / 1e9,
            'optimizer_type': self.train.optimizer.name,
            'flash_attention': self.train.memory_opts.flash_attention,
            'gradient_checkpointing': self.train.memory_opts.gradient_checkpointing,
            'zero_stage': self.train.memory_opts.zero_stage,
        }
    
    def estimate_throughput(self) -> Dict[str, float]:
        """
        Estimate training throughput.
        
        Returns tokens/sec, samples/sec, and TFLOPS achieved.
        """
        total_flops = self.estimate_training_flops_per_step()
        
        # Theoretical compute time
        peak_tflops = self.hw.tflops_per_chip(self.train.fidelity)
        if self.hw.chips_per_galaxy > 1:
            peak_tflops *= self.hw.chips_per_galaxy
        
        # Account for parallelism
        effective_compute = peak_tflops / self.train.tp_size  # TP reduces per-device work
        
        # Assume ~40% MFU (Model FLOPS Utilization) - typical for training
        assumed_mfu = 0.40
        effective_tflops = effective_compute * assumed_mfu
        
        # Time per step
        time_per_step_s = (total_flops / 1e12) / effective_tflops
        
        # Throughput
        tokens_per_step = self.train.global_batch_tokens
        tokens_per_sec = tokens_per_step / time_per_step_s
        samples_per_sec = (self.train.micro_batch_size * self.train.grad_accum_steps * 
                          self.train.dp_size) / time_per_step_s
        
        achieved_tflops = (total_flops / 1e12) / time_per_step_s
        
        return {
            'tokens_per_sec': tokens_per_sec,
            'samples_per_sec': samples_per_sec,
            'achieved_tflops': achieved_tflops,
            'time_per_step_ms': time_per_step_s * 1000,
            'assumed_mfu': assumed_mfu,
            'peak_tflops': peak_tflops,
        }
    
    def summary(self) -> str:
        """Generate comprehensive summary."""
        memory = self.estimate_memory_bytes()
        throughput = self.estimate_throughput()
        layer_flops = self.estimate_layer_flops()
        
        total_memory_gb = sum(memory.values()) / 1e9
        
        output = f"""
{'=' * 70}
TRANSFORMER TRAINING PERFORMANCE ESTIMATE
{'=' * 70}

MODEL: {self.model.name}
  Parameters:        {self.model.total_params:,} ({self.model.total_params/1e9:.2f}B)
  Active Params:     {self.model.active_params:,} ({self.model.active_params/1e9:.2f}B)
  Layers:            {self.model.num_layers}
  Hidden Dim:        {self.model.hidden_dim}
  FFN Dim:           {self.model.ffn_dim}
  Heads:             {self.model.num_heads} (KV: {self.model.num_kv_heads})
  Vocab Size:        {self.model.vocab_size:,}
  MoE:               {'Yes (' + str(self.model.num_experts) + ' experts, ' + str(self.model.experts_per_token) + ' active)' if self.model.is_moe else 'No (Dense)'}

HARDWARE: {self.hw.name}
  Tensix Cores:      {self.hw.tensix_cores_per_chip * (self.hw.chips_per_galaxy if self.hw.chips_per_galaxy > 1 else 1)}
  Peak TFLOPs:       {self.hw.tflops_per_chip(self.train.fidelity) * (self.hw.chips_per_galaxy if self.hw.chips_per_galaxy > 1 else 1):.1f} ({self.train.fidelity.name})
  DRAM:              {self.hw.dram_gb_per_chip * (self.hw.chips_per_galaxy if self.hw.chips_per_galaxy > 1 else 1):.0f} GB
  DRAM BW:           {self.hw.dram_bw_gb_s * (self.hw.chips_per_galaxy if self.hw.chips_per_galaxy > 1 else 1):.0f} GB/s
  SRAM/Core:         {self.hw.sram_mb_per_core} MB

TRAINING CONFIG:
  Micro Batch:       {self.train.micro_batch_size}
  Seq Length:        {self.train.seq_length}
  Grad Accum:        {self.train.grad_accum_steps}
  Global Batch:      {self.train.global_batch_tokens:,} tokens
  Parallelism:       DP={self.train.dp_size}, TP={self.train.tp_size}, PP={self.train.pp_size}
  Precision:         {self.train.dtype.name} / {self.train.fidelity.name}

MEMORY ESTIMATE:
  Weights:           {memory['weights']/1e9:.2f} GB
  Gradients:         {memory['gradients']/1e9:.2f} GB
  Optimizer:         {memory['optimizer']/1e9:.2f} GB
  Activations:       {memory['activations']/1e9:.2f} GB
  TOTAL:             {total_memory_gb:.2f} GB

FLOPS PER LAYER (Forward):
  Attention QKVO:    {layer_flops['attn_qkvo']/1e9:.2f} GFLOPs
  Attention QK:      {layer_flops['attn_qk']/1e9:.2f} GFLOPs
  Attention V:       {layer_flops['attn_v']/1e9:.2f} GFLOPs
  Softmax:           {layer_flops['softmax']/1e9:.2f} GFLOPs
  LayerNorm:         {layer_flops['layernorm']/1e9:.2f} GFLOPs
  FFN:               {layer_flops['ffn']/1e9:.2f} GFLOPs
  {'Router:            ' + f"{layer_flops.get('router', 0)/1e9:.2f} GFLOPs" if self.model.is_moe else ''}

THROUGHPUT ESTIMATE (at {throughput['assumed_mfu']*100:.0f}% MFU):
  Tokens/sec:        {throughput['tokens_per_sec']:,.0f}
  Samples/sec:       {throughput['samples_per_sec']:.2f}
  Achieved TFLOPs:   {throughput['achieved_tflops']:.1f}
  Time/step:         {throughput['time_per_step_ms']:.1f} ms
  Peak TFLOPs:       {throughput['peak_tflops']:.1f}

{'=' * 70}
"""
        return output


# =============================================================================
# ROOFLINE ANALYSIS UTILITIES
# =============================================================================

def print_roofline_table(hw: HardwareSpec):
    """Print roofline analysis table for different operation sizes."""
    calc = TTPerformanceCalculator(hw)
    
    print(f"\n{'=' * 80}")
    print(f"ROOFLINE ANALYSIS: {hw.name}")
    print(f"{'=' * 80}")
    print(f"Peak Compute: {hw.tflops_per_chip_lofi:.1f} TFLOPs (LoFi), "
          f"{hw.tflops_per_chip(MathFidelity.HiFi4):.1f} TFLOPs (HiFi4)")
    print(f"DRAM BW: {hw.dram_bw_gb_s:.0f} GB/s")
    print(f"Critical Intensity: {hw.critical_intensity(MathFidelity.LoFi):.0f} (LoFi), "
          f"{hw.critical_intensity(MathFidelity.HiFi4):.0f} (HiFi4) FLOPs/byte")
    print()
    
    # Test various matmul sizes
    print("MATMUL ROOFLINE (HiFi4, BF16):")
    print("-" * 80)
    print(f"{'M':>6} {'K':>6} {'N':>6} {'TFLOPs':>8} {'GB/s':>8} {'Intensity':>10} {'Bottleneck':>12} {'Util%':>8}")
    print("-" * 80)
    
    test_sizes = [
        (512, 512, 512),
        (1024, 1024, 1024),
        (2048, 2048, 2048),
        (4096, 4096, 4096),
        (8192, 8192, 8192),
        (1024, 4096, 4096),   # Typical FFN
        (4096, 4096, 11008),  # LLaMA FFN
        (32, 4096, 4096),     # Small batch
        (256, 4096, 4096),    # Medium batch
    ]
    
    for M, K, N in test_sizes:
        result = calc.matmul(M, K, N, fidelity=MathFidelity.HiFi4)
        print(f"{M:>6} {K:>6} {N:>6} {result.achieved_tflops:>8.2f} "
              f"{result.achieved_dram_bw_gb_s:>8.1f} {result.arithmetic_intensity:>10.1f} "
              f"{result.bottleneck.value:>12} {result.compute_utilization_pct:>7.1f}%")
    
    print()


def compare_hardware():
    """Compare Wormhole vs Blackhole performance."""
    print("\n" + "=" * 80)
    print("HARDWARE COMPARISON")
    print("=" * 80)
    
    hw_configs = [WORMHOLE_N150, WORMHOLE_N300, WORMHOLE_GALAXY, BLACKHOLE_CHIP, BLACKHOLE_GALAXY]
    
    print(f"\n{'Config':<20} {'Cores':>8} {'TFLOPs':>10} {'DRAM':>10} {'BW':>10} {'Crit.Int':>10}")
    print(f"{'':20} {'':>8} {'(HiFi4)':>10} {'(GB)':>10} {'(GB/s)':>10} {'(F/B)':>10}")
    print("-" * 80)
    
    for hw in hw_configs:
        total_cores = hw.tensix_cores_per_chip * max(1, hw.chips_per_galaxy)
        total_tflops = hw.tflops_per_chip(MathFidelity.HiFi4) * max(1, hw.chips_per_galaxy)
        total_dram = hw.dram_gb_per_chip * max(1, hw.chips_per_galaxy)
        total_bw = hw.dram_bw_gb_s * max(1, hw.chips_per_galaxy)
        crit_int = hw.critical_intensity(MathFidelity.HiFi4)
        
        print(f"{hw.name:<20} {total_cores:>8} {total_tflops:>10.1f} {total_dram:>10.0f} "
              f"{total_bw:>10.0f} {crit_int:>10.0f}")


# =============================================================================
# MAIN / DEMO
# =============================================================================

if __name__ == "__main__":
    print("\n" + "=" * 80)
    print("TT PERFORMANCE CALCULATOR")
    print("=" * 80)
    
    # Hardware comparison
    compare_hardware()
    
    # Roofline analysis for Wormhole n150
    print_roofline_table(WORMHOLE_N150)
    
    # Example: LLaMA-7B on Wormhole Galaxy
    print("\n" + "=" * 80)
    print("EXAMPLE: LLaMA-7B Training on Wormhole Galaxy")
    print("=" * 80)
    
    train_config = TrainingConfig(
        micro_batch_size=4,
        seq_length=2048,
        grad_accum_steps=8,
        dp_size=4,
        tp_size=8,
        pp_size=1,
        fidelity=MathFidelity.HiFi4,
        dtype=DataType.BFLOAT16,
    )
    
    perf = TransformerPerfCalculator(WORMHOLE_GALAXY, LLAMA_7B, train_config)
    print(perf.summary())
    
    # Example: Qwen-7B (large vocab - potential L1 overflow)
    print("\n" + "=" * 80)
    print("EXAMPLE: Qwen-7B (Large Vocab) on Wormhole n150")
    print("=" * 80)
    
    qwen_train = TrainingConfig(
        micro_batch_size=2,
        seq_length=2048,
        grad_accum_steps=4,
        fidelity=MathFidelity.HiFi4,
    )
    
    qwen_perf = TransformerPerfCalculator(WORMHOLE_N150, QWEN_7B, qwen_train)
    print(qwen_perf.summary())
    
    # Warning about vocab size
    vocab_bytes = QWEN_7B.vocab_size * QWEN_7B.hidden_dim * 2  # BF16
    print(f"⚠️  WARNING: Qwen vocab projection size = {vocab_bytes/1e6:.1f} MB")
    print(f"   L1 SRAM per core = {WORMHOLE_N150.sram_mb_per_core} MB")
    print(f"   This may cause L1 overflow on backward pass!")
    
    # Example: DeepSeek MoE
    print("\n" + "=" * 80)
    print("EXAMPLE: DeepSeek-MoE-16B on Wormhole Galaxy")
    print("=" * 80)
    
    moe_train = TrainingConfig(
        micro_batch_size=4,
        seq_length=4096,
        grad_accum_steps=4,
        dp_size=2,
        tp_size=8,
        ep_size=4,
        fidelity=MathFidelity.HiFi2,
        dtype=DataType.BFLOAT8_B,
    )
    
    moe_perf = TransformerPerfCalculator(WORMHOLE_GALAXY, DEEPSEEK_MOE_16B, moe_train)
    print(moe_perf.summary())
    
    # Individual operation analysis
    print("\n" + "=" * 80)
    print("INDIVIDUAL OPERATION ANALYSIS (Wormhole n150)")
    print("=" * 80)
    
    calc = TTPerformanceCalculator(WORMHOLE_N150)
    
    # Typical transformer operations
    print("\n1. FFN Up Projection (4096 x 11008):")
    result = calc.matmul(2048, 4096, 11008, batch_size=4, fidelity=MathFidelity.HiFi4)
    print(f"   Time: {result.theoretical_time_ns/1e6:.3f} ms, TFLOPs: {result.achieved_tflops:.1f}, "
          f"Bottleneck: {result.bottleneck.value}")
    
    print("\n2. Attention QKV Projection (4096 x 4096):")
    result = calc.matmul(2048, 4096, 4096, batch_size=4, fidelity=MathFidelity.HiFi4)
    print(f"   Time: {result.theoretical_time_ns/1e6:.3f} ms, TFLOPs: {result.achieved_tflops:.1f}, "
          f"Bottleneck: {result.bottleneck.value}")
    
    print("\n3. Embedding Lookup (vocab=151936):")
    result = calc.matmul(2048, 151936, 4096, batch_size=1, fidelity=MathFidelity.HiFi4)
    print(f"   Time: {result.theoretical_time_ns/1e6:.3f} ms, TFLOPs: {result.achieved_tflops:.1f}, "
          f"Bottleneck: {result.bottleneck.value}")
    print(f"   ⚠️  Large vocab may cause memory issues!")
    
    print("\n4. LayerNorm:")
    result = calc.layernorm(4, 2048, 4096)
    print(f"   Time: {result.theoretical_time_ns/1e6:.3f} ms, BW: {result.achieved_dram_bw_gb_s:.1f} GB/s, "
          f"Bottleneck: {result.bottleneck.value}")
    
    print("\n5. Softmax (32 heads, seq=2048):")
    result = calc.softmax(4, 2048, 32)
    print(f"   Time: {result.theoretical_time_ns/1e6:.3f} ms, BW: {result.achieved_dram_bw_gb_s:.1f} GB/s, "
          f"Bottleneck: {result.bottleneck.value}")
