#!/usr/bin/env python3
"""
TT Cluster Topology Calculator
==============================
Extended performance modeling for multi-pod Tenstorrent clusters.

Supports hierarchical topologies:
- Chip level (Tensix cores, NoC)
- Galaxy level (32 chips in 8×4 2D mesh/torus, internal Ethernet fabric)
- Pod level (2×2 Galaxies = 4 Galaxies as 8×16 big-mesh, x/y links)
- Superpod level (9 pods in all-to-all topology, z-links)
- Cluster level (multiple Superpods, e.g., 12 Superpods, z-links)

Example: 1 Superpod = 9 pods × 4 galaxies × 32 chips = 1,152 chips

Configuration is loaded from configs/*.json files.

See CLUSTER_TOPOLOGY.md for formal definitions and references.

Author: TT-Train Team
"""

import json
import math
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Optional, Dict, List, Tuple

from tt_perf_calculator import (
    HardwareSpec, MathFidelity, DataType, BottleneckType,
    TransformerConfig, Optimizer, PrecisionConfig, MemoryOptimizations,
    TTPerformanceCalculator,
)


# =============================================================================
# TOPOLOGY DEFINITIONS
# =============================================================================

class CommunicationTier(Enum):
    """Hierarchy of communication domains with decreasing bandwidth."""
    INTRA_CHIP = "intra_chip"        # NoC within a single chip
    INTRA_GALAXY = "intra_galaxy"    # Ethernet fabric within Galaxy (32 chips)
    INTRA_POD = "intra_pod"          # X/Y links between Galaxies in pod
    INTER_POD = "inter_pod"          # Z links between pods (within Superpod)
    INTER_SUPERPOD = "inter_superpod"  # Z links between Superpods (cluster level)


@dataclass
class LinkSpec:
    """Specification for a communication link."""
    name: str
    bandwidth_gb_s: float           # GB/s per link (unidirectional)
    latency_us: float               # Microseconds per hop
    num_links: int = 1              # Number of parallel links
    bidirectional: bool = True      # True if full-duplex
    
    @property
    def effective_bw_gb_s(self) -> float:
        """Total effective bandwidth."""
        multiplier = 2 if self.bidirectional else 1
        return self.bandwidth_gb_s * self.num_links * multiplier
    
    def transfer_time_us(self, bytes: int) -> float:
        """Time to transfer given bytes (microseconds)."""
        bw_bytes_per_us = self.bandwidth_gb_s * 1000 / 1e6  # GB/s to bytes/us
        return self.latency_us + (bytes / (bw_bytes_per_us * self.num_links))


@dataclass
class GalaxySpec:
    """Specification for a Galaxy (collection of chips)."""
    name: str
    chip_spec: HardwareSpec
    chips_per_galaxy: int
    internal_fabric_bw_tb_s: float  # Total internal fabric bandwidth
    
    # Chip arrangement within Galaxy
    chip_grid_x: int = 8
    chip_grid_y: int = 4
    
    @property
    def total_tensix_cores(self) -> int:
        return self.chip_spec.tensix_cores_per_chip * self.chips_per_galaxy
    
    @property
    def total_dram_gb(self) -> float:
        return self.chip_spec.dram_gb_per_chip * self.chips_per_galaxy
    
    @property
    def total_dram_bw_tb_s(self) -> float:
        return self.chip_spec.dram_bw_gb_s * self.chips_per_galaxy / 1000
    
    def tflops(self, fidelity: MathFidelity) -> float:
        return self.chip_spec.tflops_per_chip(fidelity) * self.chips_per_galaxy


@dataclass
class PodSpec:
    """Specification for a Pod (collection of Galaxies)."""
    name: str
    galaxy_spec: GalaxySpec
    galaxies_per_pod: int
    
    # Inter-galaxy links within pod (x/y mesh)
    xy_link_spec: LinkSpec
    
    # Galaxy arrangement within pod
    galaxy_grid_x: int = 2
    galaxy_grid_y: int = 2
    
    @property
    def chips_per_pod(self) -> int:
        return self.galaxy_spec.chips_per_galaxy * self.galaxies_per_pod
    
    @property
    def total_tensix_cores(self) -> int:
        return self.galaxy_spec.total_tensix_cores * self.galaxies_per_pod
    
    @property
    def total_dram_gb(self) -> float:
        return self.galaxy_spec.total_dram_gb * self.galaxies_per_pod
    
    @property
    def total_dram_bw_tb_s(self) -> float:
        return self.galaxy_spec.total_dram_bw_tb_s * self.galaxies_per_pod
    
    def tflops(self, fidelity: MathFidelity) -> float:
        return self.galaxy_spec.tflops(fidelity) * self.galaxies_per_pod
    
    @property
    def intra_pod_bisection_bw_tb_s(self) -> float:
        """Bisection bandwidth within pod (x/y links)."""
        # For 2D mesh, bisection cuts through galaxy_grid_x links
        num_bisection_links = self.galaxy_grid_x * self.xy_link_spec.num_links
        return num_bisection_links * self.xy_link_spec.bandwidth_gb_s / 1000


@dataclass
class SuperpodSpec:
    """Specification for a Superpod (9 pods in all-to-all topology)."""
    name: str
    pod_spec: PodSpec
    z_link_spec: LinkSpec
    num_pods: int = 9  # Standard Superpod has 9 pods
    pod_grid_x: int = 3  # Pod arrangement within Superpod (typically 3×3 for 9 pods)
    pod_grid_y: int = 3
    
    @property
    def total_chips(self) -> int:
        return self.pod_spec.chips_per_pod * self.num_pods
    
    @property
    def total_galaxies(self) -> int:
        return self.pod_spec.galaxies_per_pod * self.num_pods
    
    @property
    def total_tensix_cores(self) -> int:
        return self.pod_spec.total_tensix_cores * self.num_pods
    
    @property
    def total_dram_gb(self) -> float:
        return self.pod_spec.total_dram_gb * self.num_pods
    
    @property
    def total_dram_bw_tb_s(self) -> float:
        return self.pod_spec.total_dram_bw_tb_s * self.num_pods
    
    def tflops(self, fidelity: MathFidelity) -> float:
        return self.pod_spec.tflops(fidelity) * self.num_pods
    
    @property
    def inter_pod_bisection_bw_tb_s(self) -> float:
        """Bisection bandwidth between pods within Superpod (z-links)."""
        # For all-to-all, each pod connects to (num_pods - 1) other pods
        # Bisection cuts through approximately num_pods/2 worth of links
        num_bisection_links = (self.num_pods // 2) * self.z_link_spec.num_links
        return num_bisection_links * self.z_link_spec.bandwidth_gb_s / 1000


@dataclass
class ClusterSpec:
    """
    Specification for a full cluster.
    
    Can represent:
    - A Superpod (9 pods in all-to-all) - for backward compatibility
    - A full Cluster (multiple Superpods, e.g., 12 Superpods)
    - Or a custom pod collection (e.g., 16 pods)
    """
    name: str
    pod_spec: PodSpec
    z_link_spec: LinkSpec
    num_pods: int
    pod_grid_x: int = 3
    pod_grid_y: int = 3
    pod_grid_z: int = 1  # Can extend to 3D
    superpod_spec: Optional[SuperpodSpec] = None  # Optional: if this represents multiple Superpods
    num_superpods: int = 1
    
    @property
    def total_chips(self) -> int:
        return self.pod_spec.chips_per_pod * self.num_pods
    
    @property
    def total_galaxies(self) -> int:
        return self.pod_spec.galaxies_per_pod * self.num_pods
    
    @property
    def total_tensix_cores(self) -> int:
        return self.pod_spec.total_tensix_cores * self.num_pods
    
    @property
    def total_dram_gb(self) -> float:
        return self.pod_spec.total_dram_gb * self.num_pods
    
    @property
    def total_dram_bw_tb_s(self) -> float:
        return self.pod_spec.total_dram_bw_tb_s * self.num_pods
    
    def tflops(self, fidelity: MathFidelity) -> float:
        return self.pod_spec.tflops(fidelity) * self.num_pods
    
    @property
    def inter_pod_bisection_bw_tb_s(self) -> float:
        """Bisection bandwidth between pods (z-links)."""
        # Bisection cuts through num_pods/2 worth of links
        num_bisection_links = (self.num_pods // 2) * self.z_link_spec.num_links
        return num_bisection_links * self.z_link_spec.bandwidth_gb_s / 1000
    
    def get_link_for_tier(self, tier: CommunicationTier) -> LinkSpec:
        """Get the link specification for a communication tier."""
        if tier == CommunicationTier.INTRA_CHIP:
            # NoC within chip
            return LinkSpec(
                name="NoC",
                bandwidth_gb_s=self.pod_spec.galaxy_spec.chip_spec.noc_link_bw_gb_s,
                latency_us=0.05,  # ~50ns
                num_links=2,  # Dual NoC
            )
        elif tier == CommunicationTier.INTRA_GALAXY:
            # Ethernet within Galaxy
            return LinkSpec(
                name="Galaxy Fabric",
                bandwidth_gb_s=self.pod_spec.galaxy_spec.chip_spec.eth_bw_gb_s_per_chip,
                latency_us=0.76,  # ~760ns per hop
                num_links=1,
            )
        elif tier == CommunicationTier.INTRA_POD:
            return self.pod_spec.xy_link_spec
        elif tier == CommunicationTier.INTER_POD:
            # Z-links between pods (within Superpod or cluster)
            return self.z_link_spec
        elif tier == CommunicationTier.INTER_SUPERPOD:
            # Z-links between Superpods (cluster level)
            # Use same z-link spec, but may have different characteristics
            # For now, use the same spec (could be enhanced later)
            return self.z_link_spec
        else:
            raise ValueError(f"Unknown tier: {tier}")
    
    def summary(self) -> str:
        """Generate cluster summary."""
        fidelity = MathFidelity.HiFi4
        
        # Determine if this is a Superpod or larger cluster
        is_superpod = self.num_pods == 9 and self.num_superpods == 1
        topology_type = "Superpod" if is_superpod else "Cluster"
        
        hierarchy_lines = []
        if self.num_superpods > 1 and self.superpod_spec:
            hierarchy_lines.append(f"  Superpods:          {self.num_superpods}")
            hierarchy_lines.append(f"  Pods/Superpod:      {self.superpod_spec.num_pods} (all-to-all)")
        hierarchy_lines.append(f"  Pods:              {self.num_pods} ({self.pod_grid_x}×{self.pod_grid_y}×{self.pod_grid_z})")
        hierarchy_lines.append(f"  Galaxies/Pod:      {self.pod_spec.galaxies_per_pod} ({self.pod_spec.galaxy_grid_x}×{self.pod_spec.galaxy_grid_y})")
        hierarchy_lines.append(f"  Chips/Galaxy:      {self.pod_spec.galaxy_spec.chips_per_galaxy} ({self.pod_spec.galaxy_spec.chip_grid_x}×{self.pod_spec.galaxy_spec.chip_grid_y})")
        
        return f"""
{'=' * 70}
{topology_type.upper()} TOPOLOGY: {self.name}
{'=' * 70}

HIERARCHY:
{chr(10).join(hierarchy_lines)}
  
TOTALS:
  Total Chips:       {self.total_chips:,}
  Total Galaxies:    {self.total_galaxies}
  Tensix Cores:      {self.total_tensix_cores:,}
  
COMPUTE:
  Peak TFLOPs (LoFi):  {self.tflops(MathFidelity.LoFi):,.0f}
  Peak TFLOPs (HiFi4): {self.tflops(MathFidelity.HiFi4):,.0f}
  
MEMORY:
  Total DRAM:        {self.total_dram_gb:,.0f} GB ({self.total_dram_gb/1024:.1f} TB)
  DRAM Bandwidth:    {self.total_dram_bw_tb_s:,.1f} TB/s

NETWORK TIERS:
  Intra-Chip (NoC):      {self.get_link_for_tier(CommunicationTier.INTRA_CHIP).effective_bw_gb_s:.0f} GB/s
  Intra-Galaxy (Eth):    {self.get_link_for_tier(CommunicationTier.INTRA_GALAXY).effective_bw_gb_s:.0f} GB/s/chip
  Intra-Pod (X/Y):       {self.pod_spec.xy_link_spec.effective_bw_gb_s:.0f} GB/s/link
  Inter-Pod (Z):         {self.z_link_spec.effective_bw_gb_s:.0f} GB/s/link
  Inter-Superpod (Z):    {self.get_link_for_tier(CommunicationTier.INTER_SUPERPOD).effective_bw_gb_s:.0f} GB/s/link
  
BISECTION BANDWIDTH:
  Intra-Pod:         {self.pod_spec.intra_pod_bisection_bw_tb_s:.2f} TB/s
  Inter-Pod:         {self.inter_pod_bisection_bw_tb_s:.2f} TB/s
"""


# =============================================================================
# CONFIG LOADER
# =============================================================================

class ConfigLoader:
    """Loads cluster configurations from JSON files."""
    
    def __init__(self, config_dir: Optional[Path] = None):
        if config_dir is None:
            config_dir = Path(__file__).parent / "configs"
        self.config_dir = Path(config_dir)
        
        self._chips: Dict[str, HardwareSpec] = {}
        self._galaxies: Dict[str, GalaxySpec] = {}
        self._links: Dict[str, LinkSpec] = {}
        self._pods: Dict[str, PodSpec] = {}
        self._superpods: Dict[str, SuperpodSpec] = {}
        self._clusters: Dict[str, ClusterSpec] = {}
        self._models: Dict[str, TransformerConfig] = {}
        self._run_configs: Dict[str, dict] = {}  # Model+cluster specific run configs
        
        self._load_all()
    
    def _load_all(self):
        """Load all configurations."""
        hw_data = self._load_json("hardware.json")
        links_data = self._load_json("links.json")
        clusters_data = self._load_json("clusters.json")
        models_data = self._load_json("models.json")
        
        # Load chips
        for chip_id, chip_data in hw_data.get("chips", {}).items():
            self._chips[chip_id] = HardwareSpec(
                name=chip_data["name"],
                tensix_cores_per_chip=chip_data["tensix_cores_per_chip"],
                clock_ghz=chip_data["clock_ghz"],
                dram_gb_per_chip=chip_data["dram_gb_per_chip"],
                dram_bw_gb_s=chip_data["dram_bw_gb_s"],
                sram_mb_per_core=chip_data["sram_mb_per_core"],
                noc_bw_tb_s=chip_data.get("noc_bw_tb_s", 1.4),
                noc_link_bw_gb_s=chip_data.get("noc_link_bw_gb_s", 83),
                eth_bw_gb_s_per_chip=chip_data["eth_bw_gb_s_per_chip"],
                mul_adds_per_cycle=chip_data.get("mul_adds_per_cycle", 4096),
            )
        
        # Load links
        for link_id, link_data in links_data.get("links", {}).items():
            self._links[link_id] = LinkSpec(
                name=link_data["name"],
                bandwidth_gb_s=link_data["bandwidth_gb_s"],
                latency_us=link_data["latency_us"],
                num_links=link_data.get("num_links", 1),
                bidirectional=link_data.get("bidirectional", True),
            )
        
        # Load galaxies (chips -> galaxies)
        for galaxy_id, galaxy_data in hw_data.get("galaxies", {}).items():
            chip = self._chips[galaxy_data["chip"]]
            self._galaxies[galaxy_id] = GalaxySpec(
                name=galaxy_data["name"],
                chip_spec=chip,
                chips_per_galaxy=galaxy_data["chips_per_galaxy"],
                internal_fabric_bw_tb_s=galaxy_data["internal_fabric_bw_tb_s"],
                chip_grid_x=galaxy_data.get("chip_grid_x", 8),
                chip_grid_y=galaxy_data.get("chip_grid_y", 4),
            )
        
        # Load pods (galaxies + links -> pods)
        for pod_id, pod_data in clusters_data.get("pods", {}).items():
            galaxy = self._galaxies[pod_data["galaxy"]]
            xy_link = self._links[pod_data["xy_link"]]
            self._pods[pod_id] = PodSpec(
                name=pod_data["name"],
                galaxy_spec=galaxy,
                galaxies_per_pod=pod_data["galaxies_per_pod"],
                xy_link_spec=xy_link,
                galaxy_grid_x=pod_data.get("galaxy_grid_x", 2),
                galaxy_grid_y=pod_data.get("galaxy_grid_y", 2),
            )
        
        # Load superpods (pods + z-links -> superpods)
        for superpod_id, superpod_data in clusters_data.get("superpods", {}).items():
            pod = self._pods[superpod_data["pod"]]
            z_link = self._links[superpod_data["z_link"]]
            grid = superpod_data.get("pod_grid", [3, 3])
            self._superpods[superpod_id] = SuperpodSpec(
                name=superpod_data["name"],
                pod_spec=pod,
                z_link_spec=z_link,
                num_pods=superpod_data.get("num_pods", 9),
                pod_grid_x=grid[0],
                pod_grid_y=grid[1],
            )
        
        # Load clusters (pods/superpods + z-links -> clusters)
        for cluster_id, cluster_data in clusters_data.get("clusters", {}).items():
            # Check if this cluster references a superpod
            if "superpod" in cluster_data:
                superpod = self._superpods[cluster_data["superpod"]]
                pod = superpod.pod_spec
                z_link = self._links[cluster_data.get("z_link", cluster_data.get("superpod_z_link", "z_400g"))]
                num_superpods = cluster_data.get("num_superpods", 1)
                num_pods = superpod.num_pods * num_superpods
                grid = cluster_data.get("pod_grid", [3, 3, 1])
                self._clusters[cluster_id] = ClusterSpec(
                    name=cluster_data["name"],
                    pod_spec=pod,
                    z_link_spec=z_link,
                    num_pods=num_pods,
                    pod_grid_x=grid[0],
                    pod_grid_y=grid[1],
                    pod_grid_z=grid[2] if len(grid) > 2 else 1,
                    superpod_spec=superpod,
                    num_superpods=num_superpods,
                )
            else:
                # Legacy: direct pod reference (treat as Superpod for backward compatibility)
                pod = self._pods[cluster_data["pod"]]
                z_link = self._links[cluster_data["z_link"]]
                grid = cluster_data.get("pod_grid", [3, 3, 1])
                num_pods = cluster_data["num_pods"]
                # If 9 pods, treat as Superpod
                superpod_spec = None
                num_superpods = 1
                if num_pods == 9:
                    superpod_spec = SuperpodSpec(
                        name=f"{cluster_data['name']} (Superpod)",
                        pod_spec=pod,
                        z_link_spec=z_link,
                        num_pods=9,
                        pod_grid_x=grid[0],
                        pod_grid_y=grid[1],
                    )
                self._clusters[cluster_id] = ClusterSpec(
                    name=cluster_data["name"],
                    pod_spec=pod,
                    z_link_spec=z_link,
                    num_pods=num_pods,
                    pod_grid_x=grid[0],
                    pod_grid_y=grid[1],
                    pod_grid_z=grid[2] if len(grid) > 2 else 1,
                    superpod_spec=superpod_spec,
                    num_superpods=num_superpods,
                )
        
        # Load models
        for model_id, model_data in models_data.get("models", {}).items():
            self._models[model_id] = TransformerConfig(
                name=model_data["name"],
                num_layers=model_data["num_layers"],
                hidden_dim=model_data["hidden_dim"],
                ffn_dim=model_data["ffn_dim"],
                num_heads=model_data["num_heads"],
                num_kv_heads=model_data.get("num_kv_heads", model_data["num_heads"]),
                head_dim=model_data.get("head_dim", 128),
                vocab_size=model_data["vocab_size"],
                num_experts=model_data.get("num_experts"),
                experts_per_token=model_data.get("experts_per_token"),
            )
        
        
        # Load run configs from configs/runs/*.json
        runs_dir = self.config_dir / "runs"
        if runs_dir.exists():
            for run_file in runs_dir.glob("*.json"):
                run_id = run_file.stem  # filename without .json
                with open(run_file) as f:
                    self._run_configs[run_id] = json.load(f)
    
    def _load_json(self, filename: str) -> dict:
        """Load a JSON config file."""
        path = self.config_dir / filename
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {path}")
        with open(path) as f:
            return json.load(f)
    
    # Accessors
    def get_chip(self, chip_id: str) -> HardwareSpec:
        return self._chips[chip_id]
    
    def get_link(self, link_id: str) -> LinkSpec:
        return self._links[link_id]
    
    def get_galaxy(self, galaxy_id: str) -> GalaxySpec:
        return self._galaxies[galaxy_id]
    
    def get_pod(self, pod_id: str) -> PodSpec:
        return self._pods[pod_id]
    
    def get_superpod(self, superpod_id: str) -> SuperpodSpec:
        return self._superpods[superpod_id]
    
    def get_cluster(self, cluster_id: str) -> ClusterSpec:
        return self._clusters[cluster_id]
    
    def get_model(self, model_id: str) -> TransformerConfig:
        return self._models[model_id]
    
    def list_clusters(self) -> Dict[str, str]:
        return {k: v.name for k, v in self._clusters.items()}
    
    def list_models(self) -> Dict[str, str]:
        return {k: v.name for k, v in self._models.items()}
    
    
    def _parse_dtype(self, dtype_str: str) -> DataType:
        """Parse dtype string to DataType enum."""
        mapping = {
            "bfloat16": DataType.BFLOAT16,
            "float16": DataType.FLOAT16,
            "float32": DataType.FLOAT32,
            "bfloat8_b": DataType.BFLOAT8_B,
            "bfloat4_b": DataType.BFLOAT4_B,
            "int8": DataType.INT8,
            "int32": DataType.INT32,
        }
        return mapping.get(dtype_str.lower(), DataType.BFLOAT16)
    
    def _parse_optimizer(self, opt_str: str) -> Optimizer:
        """Parse optimizer string to Optimizer enum."""
        mapping = {
            "sgd": Optimizer.SGD,
            "adam": Optimizer.ADAM,
            "adamw": Optimizer.ADAMW,
            "muon": Optimizer.MUON,
            "adafactor": Optimizer.ADAFACTOR,
        }
        return mapping.get(opt_str.lower(), Optimizer.ADAMW)
    
    @property
    def chips(self) -> Dict[str, HardwareSpec]:
        return self._chips
    
    @property
    def links(self) -> Dict[str, LinkSpec]:
        return self._links
    
    @property
    def galaxies(self) -> Dict[str, GalaxySpec]:
        return self._galaxies
    
    @property
    def pods(self) -> Dict[str, PodSpec]:
        return self._pods
    
    @property
    def superpods(self) -> Dict[str, SuperpodSpec]:
        return self._superpods
    
    @property
    def clusters(self) -> Dict[str, ClusterSpec]:
        return self._clusters
    
    @property
    def models(self) -> Dict[str, TransformerConfig]:
        return self._models
    
    
    @property
    def run_configs(self) -> Dict[str, dict]:
        return self._run_configs
    
    def list_runs(self) -> Dict[str, str]:
        """List available run configurations."""
        return {k: v.get("name", k) for k, v in self._run_configs.items()}
    
    def load_run(self, run_id: str) -> Tuple[ClusterSpec, "ClusterTrainingConfig", "ClusterTrainingCalculator"]:
        """
        Load a complete run configuration.
        
        Returns (cluster, config, calculator) tuple ready for analysis.
        
        Example:
            cluster, config, calc = cfg.load_run("llama_70b_bh_9pod_default")
            print(calc.summary())
        """
        if run_id not in self._run_configs:
            raise KeyError(f"Run config '{run_id}' not found. "
                          f"Available: {list(self._run_configs.keys())}")
        
        data = self._run_configs[run_id]
        
        # Get cluster and model
        cluster = self.get_cluster(data["cluster"])
        model = self.get_model(data["model"])
        
        # Parse parallelism
        par_data = data.get("parallelism", {})
        parallelism = ParallelismConfig(
            dp_size=par_data.get("dp", 1),
            tp_size=par_data.get("tp", 1),
            pp_size=par_data.get("pp", 1),
            ep_size=par_data.get("ep", 1),
            zero_stage=data.get("memory_opts", {}).get("zero_stage", 0),
        )
        
        # Parse precision
        prec_data = data.get("precision", {})
        precision = PrecisionConfig(
            weights=self._parse_dtype(prec_data.get("weights", "bfloat16")),
            activations=self._parse_dtype(prec_data.get("activations", "bfloat16")),
            gradients=self._parse_dtype(prec_data.get("gradients", "bfloat16")),
            optimizer_states=self._parse_dtype(prec_data.get("optimizer_states", "float32")),
            master_weights=prec_data.get("master_weights", True),
            stochastic_rounding=prec_data.get("stochastic_rounding", True),
        )
        
        # Parse memory opts
        mem_data = data.get("memory_opts", {})
        memory_opts = MemoryOptimizations(
            gradient_checkpointing=mem_data.get("gradient_checkpointing", False),
            checkpoint_ratio=mem_data.get("checkpoint_ratio", 1.0),
            flash_attention=mem_data.get("flash_attention", True),
            zero_stage=mem_data.get("zero_stage", 0),
        )
        
        # Parse training params
        train_data = data.get("training", {})
        
        # Parse optimizer
        opt_str = data.get("optimizer", "adamw").upper()
        optimizer = getattr(Optimizer, opt_str, Optimizer.ADAMW)
        
        # Build config
        config = ClusterTrainingConfig(
            model=model,
            parallelism=parallelism,
            mapping=TopologyAwareMapping(),
            micro_batch_size=train_data.get("micro_batch_size", 4),
            seq_length=train_data.get("seq_length", 2048),
            grad_accum_steps=train_data.get("grad_accum_steps", 1),
            fidelity=MathFidelity.HiFi4,
            dtype=precision.weights,
            optimizer=optimizer,
            memory_opts=memory_opts,
            precision=precision,
        )
        
        # Create calculator
        calc = ClusterTrainingCalculator(cluster, config)
        
        return cluster, config, calc


# Global config loader instance
_config: Optional[ConfigLoader] = None


def get_config() -> ConfigLoader:
    """Get the global config loader, initializing if needed."""
    global _config
    if _config is None:
        _config = ConfigLoader()
    return _config


def get_cluster(cluster_id: str) -> ClusterSpec:
    """Convenience function to get a cluster by ID."""
    return get_config().get_cluster(cluster_id)


def get_model(model_id: str) -> TransformerConfig:
    """Convenience function to get a model by ID."""
    return get_config().get_model(model_id)


def load_run(run_id: str) -> Tuple[ClusterSpec, "ClusterTrainingConfig", "ClusterTrainingCalculator"]:
    """
    Load a complete run configuration from configs/runs/.
    
    Example:
        cluster, config, calc = load_run("llama_70b_bh_9pod_default")
        print(calc.summary())
    """
    return get_config().load_run(run_id)


def list_runs() -> Dict[str, str]:
    """List available run configurations."""
    return get_config().list_runs()


# =============================================================================
# PARALLELISM STRATEGY FOR CLUSTERS
# =============================================================================

@dataclass
class ParallelismConfig:
    """Configuration for distributed training parallelism."""
    # Data parallelism
    dp_size: int = 1
    
    # Tensor parallelism (within chips/galaxy)
    tp_size: int = 1
    
    # Pipeline parallelism (across galaxies/pods)
    pp_size: int = 1
    ep_size: int = 1  # Expert parallelism (for MoE)
    cp_size: int = 1  # Context/Sequence parallelism
    zero_stage: int = 1
    
    @property
    def total_devices(self) -> int:
        return self.dp_size * self.tp_size * self.pp_size * self.ep_size * self.cp_size
    
    def validate(self, cluster: ClusterSpec) -> bool:
        """Check if config is valid for cluster."""
        return self.total_devices <= cluster.total_chips


@dataclass
class TopologyAwareMapping:
    """Maps parallelism dimensions to cluster topology."""
    
    # Which dimension maps to which topology level
    # Lower levels = faster communication
    tp_level: CommunicationTier = CommunicationTier.INTRA_GALAXY  # TP within Galaxy
    pp_level: CommunicationTier = CommunicationTier.INTRA_POD     # PP across Galaxies
    dp_level: CommunicationTier = CommunicationTier.INTER_POD     # DP across Pods (within Superpod)
    ep_level: CommunicationTier = CommunicationTier.INTRA_POD     # EP within Pod
    
    def describe(self) -> str:
        return f"""
Parallelism → Topology Mapping:
  Tensor Parallel (TP):   {self.tp_level.value}
  Pipeline Parallel (PP): {self.pp_level.value}
  Data Parallel (DP):     {self.dp_level.value}
  Expert Parallel (EP):   {self.ep_level.value}
"""


# =============================================================================
# COMMUNICATION COST CALCULATOR
# =============================================================================

class ClusterCommCalculator:
    """
    Calculate communication costs for distributed operations on cluster.
    """
    
    def __init__(self, cluster: ClusterSpec):
        self.cluster = cluster
    
    def get_collective_cost(
        self,
        collective: str,  # "allreduce", "allgather", "reducescatter", "alltoall"
        data_bytes: int,
        num_participants: int,
        tier: CommunicationTier,
    ) -> Dict[str, float]:
        """
        Calculate cost of collective operation.
        
        Uses realistic ring/tree algorithm costs.
        Reference: https://github.com/NVIDIA/nccl (bandwidth-optimal algorithms)
        
        Returns dict with:
        - time_us: Total time in microseconds
        - effective_bw_gb_s: Achieved bandwidth
        - algorithm: Algorithm used
        """
        link = self.cluster.get_link_for_tier(tier)
        
        # Effective per-link bandwidth in GB/s
        # For ring algorithms, we can use multiple links in parallel
        link_bw_gb_s = link.bandwidth_gb_s * link.num_links
        
        # Ring-based algorithms (bandwidth-optimal for large messages)
        # Time = (n-1)/n * data / bw  for single direction
        # AllReduce = ReduceScatter + AllGather = 2 * (n-1)/n * data / bw
        
        if collective == "allreduce":
            # Ring AllReduce: 2 * (n-1)/n * data / bw
            algo_factor = 2.0 * (num_participants - 1) / num_participants
            algorithm = "ring"
        elif collective == "allgather":
            # Ring AllGather: (n-1)/n * data / bw
            algo_factor = (num_participants - 1) / num_participants
            algorithm = "ring"
        elif collective == "reducescatter":
            algo_factor = (num_participants - 1) / num_participants
            algorithm = "ring"
        elif collective == "alltoall":
            # AllToAll: each rank sends/receives (n-1)/n of total data
            algo_factor = (num_participants - 1) / num_participants
            algorithm = "direct"
        else:
            raise ValueError(f"Unknown collective: {collective}")
        
        # Calculate transfer time (convert GB/s to bytes/us: GB/s * 1e9 / 1e6 = GB/s * 1000)
        effective_bytes = data_bytes * algo_factor
        bw_bytes_per_us = link_bw_gb_s * 1000  # 1 GB/s = 1000 bytes/us
        
        transfer_time_us = effective_bytes / bw_bytes_per_us
        
        # Latency: log2(n) steps for tree, n-1 steps for ring
        # Use ring model: (n-1) steps but pipelined, so ~constant overhead
        num_hops = {
            CommunicationTier.INTRA_CHIP: 1,
            CommunicationTier.INTRA_GALAXY: 4,
            CommunicationTier.INTRA_POD: 2,
            CommunicationTier.INTER_POD: 3,
            CommunicationTier.INTER_SUPERPOD: 4,  # Higher latency for cross-Superpod
        }.get(tier, 2)
        
        # Latency is per-step, but ring is pipelined so just add startup cost
        latency_time_us = link.latency_us * num_hops * math.log2(max(2, num_participants))
        
        total_time_us = transfer_time_us + latency_time_us
        
        # Effective bandwidth (algorithm bandwidth, not bus bandwidth)
        effective_bw = (data_bytes / total_time_us) * 1000 / 1e9 if total_time_us > 0 else 0
        
        return {
            "time_us": total_time_us,
            "effective_bw_gb_s": effective_bw,
            "algorithm": algorithm,
            "tier": tier.value,
            "num_hops": num_hops,
            "latency_us": latency_time_us,
            "transfer_us": transfer_time_us,
        }
    
    def estimate_allreduce_gradient(
        self,
        param_bytes: int,
        dp_size: int,
        mapping: TopologyAwareMapping,
    ) -> Dict[str, float]:
        """
        Estimate AllReduce cost for gradient synchronization.
        
        Uses the mapping's dp_level to determine communication tier:
        - INTER_POD: Within a Superpod (9 pods)
        - INTER_SUPERPOD: Across Superpods (cluster level)
        """
        return self.get_collective_cost(
            "allreduce",
            param_bytes,
            dp_size,
            mapping.dp_level,
        )
    
    def estimate_tp_communication(
        self,
        activation_bytes: int,
        tp_size: int,
        mapping: TopologyAwareMapping,
        num_layers: int = 1,
    ) -> Dict[str, float]:
        """
        Estimate TP communication (AllGather + ReduceScatter per layer).
        
        For each transformer layer:
        - 2x AllGather (for Q/K/V and FFN)
        - 2x ReduceScatter (after attention and FFN)
        """
        # Per-layer activation size (already sharded by TP)
        sharded_bytes = activation_bytes // tp_size
        
        allgather = self.get_collective_cost(
            "allgather",
            sharded_bytes,
            tp_size,
            mapping.tp_level,
        )
        reducescatter = self.get_collective_cost(
            "reducescatter",
            sharded_bytes,
            tp_size,
            mapping.tp_level,
        )
        
        # 4 collective ops per layer (2 AG + 2 RS)
        per_layer_time = 2 * (allgather["time_us"] + reducescatter["time_us"])
        total_time = per_layer_time * num_layers
        
        return {
            "time_us": total_time,
            "per_layer_us": per_layer_time,
            "effective_bw_gb_s": sharded_bytes * 4 * num_layers / total_time * 1000 / 1e9 if total_time > 0 else 0,
            "algorithm": "allgather+reducescatter",
            "tier": mapping.tp_level.value,
        }
    
    def estimate_pp_communication(
        self,
        activation_bytes: int,
        num_micro_batches: int,
        pp_size: int,
        mapping: TopologyAwareMapping,
    ) -> Dict[str, float]:
        """
        Estimate PP communication (point-to-point activations).
        
        PP sends activations between adjacent pipeline stages.
        With interleaved scheduling (1F1B), communication overlaps with compute.
        """
        link = self.cluster.get_link_for_tier(mapping.pp_level)
        
        # PP is point-to-point, not collective
        # Each micro-batch sends activations to next stage (forward)
        # and gradients to previous stage (backward)
        bytes_per_transfer = activation_bytes
        
        # Bandwidth in bytes/us
        bw_bytes_per_us = link.bandwidth_gb_s * link.num_links * 1000
        
        # Time per transfer
        transfer_time_us = bytes_per_transfer / bw_bytes_per_us
        latency_us = link.latency_us * 2  # One hop between stages
        
        time_per_transfer_us = transfer_time_us + latency_us
        
        # Total transfers: 2 per micro-batch (fwd + bwd) × (pp_size - 1) hops
        # But with 1F1B scheduling, most overlap with compute
        # Only the "warmup" and "cooldown" phases are exposed
        # Exposed transfers ≈ 2 × (pp_size - 1) transfers
        exposed_transfers = 2 * (pp_size - 1)
        total_pp_time_us = time_per_transfer_us * exposed_transfers
        
        # Pipeline bubble: (pp_size - 1) / (num_micro_batches + pp_size - 1)
        bubble_fraction = (pp_size - 1) / (num_micro_batches + pp_size - 1)
        
        return {
            "time_us": total_pp_time_us,
            "bubble_fraction": bubble_fraction,
            "time_per_transfer_us": time_per_transfer_us,
            "effective_bw_gb_s": bytes_per_transfer / time_per_transfer_us * 1000 / 1e9 if time_per_transfer_us > 0 else 0,
            "tier": mapping.pp_level.value,
        }
    
    def estimate_ep_communication(
        self,
        tokens_per_expert: int,
        hidden_dim: int,
        dtype_bytes: int,
        ep_size: int,
        mapping: TopologyAwareMapping,
    ) -> Dict[str, float]:
        """Estimate EP communication (AllToAll for expert dispatch)."""
        # Each token goes to k experts, distributed across ep_size devices
        bytes_per_token = hidden_dim * dtype_bytes
        # AllToAll exchanges tokens between all expert-parallel ranks
        total_bytes = tokens_per_expert * bytes_per_token * ep_size
        
        return self.get_collective_cost(
            "alltoall",
            total_bytes // ep_size,  # Per-rank data
            ep_size,
            mapping.ep_level,
        )


# =============================================================================
# CLUSTER TRAINING CALCULATOR
# =============================================================================

@dataclass
class ClusterTrainingConfig:
    """Training configuration for cluster."""
    model: TransformerConfig
    parallelism: ParallelismConfig
    mapping: TopologyAwareMapping
    
    micro_batch_size: int = 4
    seq_length: int = 2048
    grad_accum_steps: int = 1
    
    fidelity: MathFidelity = MathFidelity.HiFi4
    dtype: DataType = DataType.BFLOAT16
    
    # Advanced training options
    optimizer: Optimizer = Optimizer.ADAMW
    memory_opts: MemoryOptimizations = None  # Defaults set in __post_init__
    precision: PrecisionConfig = None  # Defaults set in __post_init__
    
    def __post_init__(self):
        if self.memory_opts is None:
            self.memory_opts = MemoryOptimizations()
        if self.precision is None:
            self.precision = PrecisionConfig()
    
    @property
    def global_batch_tokens(self) -> int:
        return (self.micro_batch_size * self.seq_length * 
                self.grad_accum_steps * self.parallelism.dp_size)


class ClusterTrainingCalculator:
    """
    Performance calculator for training on multi-pod clusters.
    """
    
    def __init__(self, cluster: ClusterSpec, config: ClusterTrainingConfig):
        self.cluster = cluster
        self.config = config
        self.comm_calc = ClusterCommCalculator(cluster)
    
    def estimate_compute_time(self) -> Dict[str, float]:
        """
        Estimate compute time per training step using TTPerformanceCalculator models.
        
        Uses actual roofline models for each operation type, accounting for:
        - MatMul performance (compute-bound for large sizes)
        - Softmax performance (memory-bound)
        - LayerNorm performance (memory-bound)
        - Flash Attention (reduces attention scores memory traffic)
        - Gradient checkpointing (adds recomputation overhead)
        
        Returns dict with:
        - time_us: Total compute time
        - flops_per_device: Total FLOPs per device
        - device_tflops: Peak device TFLOPs
        - efficiency: Blended compute efficiency
        - ops: Dict of per-operation breakdown
        - categories: Aggregated by category (attention, ffn, etc.)
        """
        model = self.config.model
        p = self.config.parallelism
        mem_opts = getattr(self.config, 'memory_opts', MemoryOptimizations())
        
        # Get hardware and create performance calculator
        chip_spec = self.cluster.pod_spec.galaxy_spec.chip_spec
        op_calc = TTPerformanceCalculator(chip_spec)
        device_tflops = chip_spec.tflops_per_chip(self.config.fidelity)
        
        B = self.config.micro_batch_size
        T = self.config.seq_length
        D = model.hidden_dim
        F = model.ffn_dim
        H = model.num_heads
        head_dim = D // H
        L = model.num_layers
        
        # Per-device scaling (TP splits compute, PP splits layers)
        tp = p.tp_size
        pp = p.pp_size
        layers_per_device = L // pp
        
        # Training multiplier: forward (1x) + backward (2x) = 3x
        # With gradient checkpointing, add ~33% for recomputation
        train_multiplier = 3
        if mem_opts.gradient_checkpointing:
            train_multiplier *= (1 + mem_opts.checkpoint_ratio * 0.33)
        
        ops_breakdown = {}
        
        # =================================================================
        # ATTENTION QKVO PROJECTIONS (4 matmuls per layer)
        # [B, T, D] @ [D, D/tp] -> [B, T, D/tp]
        # =================================================================
        qkvo_result = op_calc.matmul(
            M=B * T, K=D, N=D // tp,
            fidelity=self.config.fidelity, 
            batch_size=4,  # Q, K, V, O projections
        )
        qkvo_time_us = qkvo_result.theoretical_time_ns / 1000 * layers_per_device * train_multiplier * self.config.grad_accum_steps
        ops_breakdown['attn_qkvo'] = {
            'flops': qkvo_result.total_flops * layers_per_device * train_multiplier * self.config.grad_accum_steps,
            'time_us': qkvo_time_us,
            'bottleneck': qkvo_result.bottleneck.value,
            'achieved_tflops': qkvo_result.achieved_tflops,
        }
        
        # =================================================================
        # ATTENTION SCORES: Q @ K^T
        # [B*H/tp, T, head_dim] @ [B*H/tp, head_dim, T] -> [B*H/tp, T, T]
        # =================================================================
        if mem_opts.flash_attention:
            # Flash Attention: fused kernel, compute stays same but memory is O(T) not O(T²)
            # Still need to compute attention scores, but in blocks
            # Time is similar but slightly better due to reduced memory traffic
            attn_scores_result = op_calc.matmul(
                M=T, K=head_dim, N=T,
                fidelity=self.config.fidelity,
                batch_size=B * H // tp,
            )
            # Flash attention is ~20% faster due to reduced memory traffic
            flash_speedup = 0.8
            attn_scores_time_us = attn_scores_result.theoretical_time_ns / 1000 * flash_speedup
        else:
            attn_scores_result = op_calc.matmul(
                M=T, K=head_dim, N=T,
                fidelity=self.config.fidelity,
                batch_size=B * H // tp,
            )
            attn_scores_time_us = attn_scores_result.theoretical_time_ns / 1000
        
        attn_scores_time_us *= layers_per_device * train_multiplier * self.config.grad_accum_steps
        ops_breakdown['attn_scores'] = {
            'flops': attn_scores_result.total_flops * layers_per_device * train_multiplier * self.config.grad_accum_steps,
            'time_us': attn_scores_time_us,
            'bottleneck': attn_scores_result.bottleneck.value,
            'flash_attention': mem_opts.flash_attention,
        }
        
        # =================================================================
        # ATTENTION CONTEXT: Attn @ V
        # [B*H/tp, T, T] @ [B*H/tp, T, head_dim] -> [B*H/tp, T, head_dim]
        # =================================================================
        attn_v_result = op_calc.matmul(
            M=T, K=T, N=head_dim,
            fidelity=self.config.fidelity,
            batch_size=B * H // tp,
        )
        attn_v_time_us = attn_v_result.theoretical_time_ns / 1000
        if mem_opts.flash_attention:
            attn_v_time_us *= 0.8  # Flash attention speedup
        attn_v_time_us *= layers_per_device * train_multiplier * self.config.grad_accum_steps
        ops_breakdown['attn_context'] = {
            'flops': attn_v_result.total_flops * layers_per_device * train_multiplier * self.config.grad_accum_steps,
            'time_us': attn_v_time_us,
            'bottleneck': attn_v_result.bottleneck.value,
        }
        
        # =================================================================
        # SOFTMAX (memory-bound)
        # =================================================================
        if mem_opts.flash_attention:
            # Flash attention fuses softmax into the kernel, minimal separate cost
            softmax_time_us = 0.0
            softmax_flops = 0
        else:
            softmax_result = op_calc.softmax(
                batch=B, seq_len=T, num_heads=H // tp,
            )
            softmax_time_us = softmax_result.theoretical_time_ns / 1000 * layers_per_device * train_multiplier * self.config.grad_accum_steps
            softmax_flops = softmax_result.total_flops * layers_per_device * train_multiplier * self.config.grad_accum_steps
        
        ops_breakdown['softmax'] = {
            'flops': softmax_flops,
            'time_us': softmax_time_us,
            'bottleneck': 'FUSED' if mem_opts.flash_attention else 'DRAM',
            'note': 'Fused into FlashAttention' if mem_opts.flash_attention else 'Separate kernel',
        }
        
        # =================================================================
        # FFN/MLP (SwiGLU: gate, up, down - 3 matmuls)
        # Gate: [B, T, D] @ [D, F/tp]
        # Up:   [B, T, D] @ [D, F/tp]
        # Down: [B, T, F/tp] @ [F/tp, D]
        # =================================================================
        if model.is_moe:
            k = model.experts_per_token
            # MoE: each token goes to k experts, but experts are sharded across EP
            # Each device handles total_experts / ep_size experts
            # Simplified: k matmuls per token, shared across devices
            ffn_gate_up = op_calc.matmul(
                M=B * T, K=D, N=F // tp,
                fidelity=self.config.fidelity,
                batch_size=2 * k,  # gate + up for k experts
            )
            ffn_down = op_calc.matmul(
                M=B * T, K=F // tp, N=D,
                fidelity=self.config.fidelity,
                batch_size=k,
            )
        else:
            ffn_gate_up = op_calc.matmul(
                M=B * T, K=D, N=F // tp,
                fidelity=self.config.fidelity,
                batch_size=2,  # gate + up projections
            )
            ffn_down = op_calc.matmul(
                M=B * T, K=F // tp, N=D,
                fidelity=self.config.fidelity,
                batch_size=1,
            )
        
        ffn_time_us = (ffn_gate_up.theoretical_time_ns + ffn_down.theoretical_time_ns) / 1000
        ffn_time_us *= layers_per_device * train_multiplier * self.config.grad_accum_steps
        ffn_flops = (ffn_gate_up.total_flops + ffn_down.total_flops) * layers_per_device * train_multiplier * self.config.grad_accum_steps
        
        ops_breakdown['ffn'] = {
            'flops': ffn_flops,
            'time_us': ffn_time_us,
            'bottleneck': ffn_gate_up.bottleneck.value,
            'achieved_tflops': ffn_gate_up.achieved_tflops,
        }
        
        # MoE Router (if applicable)
        if model.is_moe:
            router_result = op_calc.matmul(
                M=B * T, K=D, N=model.num_experts,
                fidelity=self.config.fidelity,
            )
            router_time_us = router_result.theoretical_time_ns / 1000 * layers_per_device * train_multiplier * self.config.grad_accum_steps
            ops_breakdown['router'] = {
                'flops': router_result.total_flops * layers_per_device * train_multiplier * self.config.grad_accum_steps,
                'time_us': router_time_us,
                'bottleneck': router_result.bottleneck.value,
            }
        
        # =================================================================
        # LAYERNORM (memory-bound, 2 per layer: pre-attn, pre-ffn)
        # =================================================================
        ln_result = op_calc.layernorm(
            batch=B, seq_len=T, hidden_dim=D,
        )
        ln_time_us = ln_result.theoretical_time_ns / 1000 * 2 * layers_per_device * train_multiplier * self.config.grad_accum_steps
        ops_breakdown['layernorm'] = {
            'flops': ln_result.total_flops * 2 * layers_per_device * train_multiplier * self.config.grad_accum_steps,
            'time_us': ln_time_us,
            'bottleneck': ln_result.bottleneck.value,
            'achieved_bw_gb_s': ln_result.achieved_dram_bw_gb_s,
        }
        
        # =================================================================
        # OPTIMIZER STEP (memory-bound)
        # =================================================================
        optimizer = getattr(self.config, 'optimizer', Optimizer.ADAMW)
        optimizer_flops = model.total_params * optimizer.extra_flops_ratio / (tp * pp)
        # Optimizer is memory-bound: read params, grads, states; write updates
        optimizer_bytes = model.total_params * (2 + 2 + optimizer.bytes_per_param + 2) / (tp * pp)  # weights + grads + states + output
        optimizer_time_us = optimizer_bytes / chip_spec.dram_bw_gb_s  # GB/s = bytes/us when bytes in GB
        optimizer_time_us = (optimizer_bytes / 1e9) / chip_spec.dram_bw_gb_s * 1e6  # Convert properly to us
        
        ops_breakdown['optimizer'] = {
            'flops': optimizer_flops,
            'time_us': optimizer_time_us,
            'bottleneck': 'DRAM',
            'optimizer_type': optimizer.value,
        }
        
        # =================================================================
        # AGGREGATE RESULTS
        # =================================================================
        total_time_us = sum(op['time_us'] for op in ops_breakdown.values())
        total_flops = sum(op['flops'] for op in ops_breakdown.values())
        
        # Calculate percentages
        for op_name, op_data in ops_breakdown.items():
            op_data['pct'] = op_data['time_us'] / total_time_us * 100 if total_time_us > 0 else 0
        
        # Aggregate into categories
        attention_time = (ops_breakdown['attn_qkvo']['time_us'] + 
                         ops_breakdown['attn_scores']['time_us'] +
                         ops_breakdown['attn_context']['time_us'] +
                         ops_breakdown['softmax']['time_us'])
        
        ffn_time = ops_breakdown['ffn']['time_us']
        if 'router' in ops_breakdown:
            ffn_time += ops_breakdown['router']['time_us']
        
        categories = {
            'attention': {
                'time_us': attention_time,
                'pct': attention_time / total_time_us * 100 if total_time_us > 0 else 0,
            },
            'ffn': {
                'time_us': ffn_time,
                'pct': ffn_time / total_time_us * 100 if total_time_us > 0 else 0,
            },
            'layernorm': {
                'time_us': ops_breakdown['layernorm']['time_us'],
                'pct': ops_breakdown['layernorm']['pct'],
            },
            'optimizer': {
                'time_us': ops_breakdown['optimizer']['time_us'],
                'pct': ops_breakdown['optimizer']['pct'],
            },
        }
        
        # Blended efficiency
        blended_efficiency = total_flops / (total_time_us * device_tflops * 1e6) if total_time_us > 0 else 0.5
        
        return {
            "time_us": total_time_us,
            "flops_per_device": total_flops,
            "device_tflops": device_tflops,
            "efficiency": blended_efficiency,
            "ops": ops_breakdown,
            "categories": categories,
            "memory_opts": {
                "flash_attention": mem_opts.flash_attention,
                "gradient_checkpointing": mem_opts.gradient_checkpointing,
            },
        }
    
    def estimate_communication_time(self) -> Dict[str, Dict[str, float]]:
        """Estimate all communication costs."""
        model = self.config.model
        p = self.config.parallelism
        mapping = self.config.mapping
        dtype_bytes = self.config.dtype.value
        
        comm_times = {}
        
        # 1. DP AllReduce (gradient sync)
        if p.dp_size > 1:
            # Gradients = model params (after TP sharding)
            grad_bytes = (model.total_params * dtype_bytes) // p.tp_size
            comm_times["dp_allreduce"] = self.comm_calc.estimate_allreduce_gradient(
                grad_bytes, p.dp_size, mapping
            )
        
        # 2. TP Communication (per layer, already includes all layers)
        if p.tp_size > 1:
            # Activations: batch × seq × hidden
            activation_bytes = (self.config.micro_batch_size * 
                               self.config.seq_length * 
                               model.hidden_dim * dtype_bytes)
            comm_times["tp_comm"] = self.comm_calc.estimate_tp_communication(
                activation_bytes, p.tp_size, mapping, model.num_layers
            )
        
        # 3. PP Communication
        if p.pp_size > 1:
            activation_bytes = (self.config.micro_batch_size * 
                               self.config.seq_length * 
                               model.hidden_dim * dtype_bytes)
            comm_times["pp_comm"] = self.comm_calc.estimate_pp_communication(
                activation_bytes, 
                self.config.micro_batch_size * self.config.grad_accum_steps,
                p.pp_size, 
                mapping
            )
        
        # 4. EP Communication (for MoE)
        if p.ep_size > 1 and model.is_moe:
            tokens_per_device = (self.config.micro_batch_size * 
                                self.config.seq_length) // p.ep_size
            ep_per_layer = self.comm_calc.estimate_ep_communication(
                tokens_per_device,
                model.hidden_dim,
                dtype_bytes,
                p.ep_size,
                mapping
            )
            # 2 AllToAll per MoE layer (dispatch + combine)
            ep_per_layer["time_us"] *= 2 * model.num_layers
            comm_times["ep_comm"] = ep_per_layer
        
        return comm_times
    
    def estimate_total_step_time(self) -> Dict[str, float]:
        """Estimate total time per training step."""
        compute = self.estimate_compute_time()
        comm = self.estimate_communication_time()
        
        compute_us = compute["time_us"]
        
        # Communication times
        dp_time = comm.get("dp_allreduce", {}).get("time_us", 0)
        tp_time = comm.get("tp_comm", {}).get("time_us", 0)
        pp_time = comm.get("pp_comm", {}).get("time_us", 0)
        ep_time = comm.get("ep_comm", {}).get("time_us", 0)
        
        # PP bubble fraction (extra idle time due to pipeline warmup/cooldown)
        pp_bubble_frac = comm.get("pp_comm", {}).get("bubble_fraction", 0)
        
        # Critical path analysis:
        # - Compute is the baseline
        # - TP comm happens within each layer (on critical path)
        # - PP comm happens between stages (mostly overlapped with compute)
        # - DP AllReduce happens at end (can overlap with last backward layers)
        # - EP comm happens at each MoE layer (on critical path)
        
        # Compute + TP + EP are on critical path
        critical_compute_us = compute_us + tp_time + ep_time
        
        # PP adds communication and bubble overhead
        # PP comm is small, bubble is the main overhead
        pp_overhead_us = pp_time + (critical_compute_us * pp_bubble_frac)
        
        # DP AllReduce can overlap with backward pass (assume 80% overlap)
        dp_exposed_us = dp_time * 0.2
        
        total_us = critical_compute_us + pp_overhead_us + dp_exposed_us
        
        # Throughput calculations
        tokens_per_step = self.config.global_batch_tokens
        tokens_per_sec = tokens_per_step / (total_us / 1e6)
        
        # Achieved TFLOPs (total FLOPs / total time)
        total_flops = 6 * self.config.model.active_params * tokens_per_step
        achieved_tflops = (total_flops / 1e12) / (total_us / 1e6)
        
        # MFU = achieved / peak
        peak_tflops = self.cluster.tflops(self.config.fidelity)
        mfu = achieved_tflops / peak_tflops
        
        # Bubble time in absolute terms
        bubble_us = critical_compute_us * pp_bubble_frac
        
        return {
            "total_us": total_us,
            "total_ms": total_us / 1000,
            "compute_us": compute_us,
            "compute_breakdown": compute,  # Detailed breakdown by operation
            "dp_comm_us": dp_time,
            "tp_comm_us": tp_time,
            "pp_comm_us": pp_time,
            "ep_comm_us": ep_time,
            "bubble_us": bubble_us,
            "tokens_per_sec": tokens_per_sec,
            "achieved_tflops": achieved_tflops,
            "mfu": mfu,
            "peak_tflops": peak_tflops,
        }
    
    def summary(self) -> str:
        """Generate comprehensive summary."""
        model = self.config.model
        p = self.config.parallelism
        timing = self.estimate_total_step_time()
        comm = self.estimate_communication_time()
        compute = timing.get("compute_breakdown", {})
        
        # Communication breakdown
        total_comm = (timing["dp_comm_us"] + timing["tp_comm_us"] + 
                     timing["pp_comm_us"] + timing["ep_comm_us"])
        
        comm_breakdown = ""
        if timing["dp_comm_us"] > 0:
            comm_breakdown += f"    DP AllReduce:    {timing['dp_comm_us']/1000:>10.2f} ms ({timing['dp_comm_us']/timing['total_us']*100:>5.1f}%)\n"
            comm_breakdown += f"      └─ Tier: {comm.get('dp_allreduce', {}).get('tier', 'N/A')}\n"
        if timing["tp_comm_us"] > 0:
            comm_breakdown += f"    TP Comm:         {timing['tp_comm_us']/1000:>10.2f} ms ({timing['tp_comm_us']/timing['total_us']*100:>5.1f}%)\n"
            comm_breakdown += f"      └─ Tier: {comm.get('tp_comm', {}).get('tier', 'N/A')}\n"
        if timing["pp_comm_us"] > 0:
            comm_breakdown += f"    PP Comm:         {timing['pp_comm_us']/1000:>10.2f} ms ({timing['pp_comm_us']/timing['total_us']*100:>5.1f}%)\n"
            comm_breakdown += f"      └─ Tier: {comm.get('pp_comm', {}).get('tier', 'N/A')}\n"
        if timing["ep_comm_us"] > 0:
            comm_breakdown += f"    EP Comm:         {timing['ep_comm_us']/1000:>10.2f} ms ({timing['ep_comm_us']/timing['total_us']*100:>5.1f}%)\n"
            comm_breakdown += f"      └─ Tier: {comm.get('ep_comm', {}).get('tier', 'N/A')}\n"
        
        # Compute breakdown by category and operation
        compute_breakdown = ""
        categories = compute.get("categories", {})
        ops = compute.get("ops", {})
        mem_opts = compute.get("memory_opts", {})
        
        # Memory optimizations status line
        flash_attn = mem_opts.get("flash_attention", False)
        grad_ckpt = mem_opts.get("gradient_checkpointing", False)
        opts_str = []
        if flash_attn:
            opts_str.append("FlashAttn")
        if grad_ckpt:
            opts_str.append("GradCkpt")
        if opts_str:
            compute_breakdown += f"    [Optimizations: {', '.join(opts_str)}]\n"
        
        if categories:
            # Category-level breakdown (Attention, FFN, etc.)
            attn = categories.get("attention", {})
            ffn = categories.get("ffn", {})
            ln = categories.get("layernorm", {})
            opt = categories.get("optimizer", {})
            
            compute_breakdown += f"    ├─ Attention:      {attn.get('time_us', 0)/1000:>8.2f} ms ({attn.get('pct', 0):>5.1f}% of compute)\n"
            
            # Sub-operations for attention with bottleneck info
            if ops:
                qkvo = ops.get("attn_qkvo", {})
                scores = ops.get("attn_scores", {})
                ctx = ops.get("attn_context", {})
                sm = ops.get("softmax", {})
                
                qkvo_bn = qkvo.get('bottleneck', '')
                scores_bn = scores.get('bottleneck', '')
                sm_bn = sm.get('bottleneck', '')
                
                compute_breakdown += f"    │    ├─ QKV+O proj:  {qkvo.get('time_us', 0)/1000:>8.2f} ms ({qkvo.get('pct', 0):>5.1f}%) [{qkvo_bn}]\n"
                flash_note = " ⚡" if scores.get('flash_attention') else ""
                compute_breakdown += f"    │    ├─ Attn scores: {scores.get('time_us', 0)/1000:>8.2f} ms ({scores.get('pct', 0):>5.1f}%) [{scores_bn}]{flash_note}\n"
                compute_breakdown += f"    │    ├─ Attn @ V:    {ctx.get('time_us', 0)/1000:>8.2f} ms ({ctx.get('pct', 0):>5.1f}%)\n"
                if flash_attn:
                    compute_breakdown += f"    │    └─ Softmax:     (fused into FlashAttention)\n"
                else:
                    compute_breakdown += f"    │    └─ Softmax:     {sm.get('time_us', 0)/1000:>8.2f} ms ({sm.get('pct', 0):>5.1f}%) [{sm_bn}]\n"
            
            ffn_op = ops.get("ffn", {})
            ffn_bn = ffn_op.get('bottleneck', '')
            compute_breakdown += f"    ├─ FFN/MLP:        {ffn.get('time_us', 0)/1000:>8.2f} ms ({ffn.get('pct', 0):>5.1f}% of compute) [{ffn_bn}]\n"
            
            # Router for MoE
            if model.is_moe and ops.get("router"):
                router = ops.get("router", {})
                router_bn = router.get('bottleneck', '')
                compute_breakdown += f"    │    └─ Router:      {router.get('time_us', 0)/1000:>8.2f} ms ({router.get('pct', 0):>5.1f}%) [{router_bn}]\n"
            
            ln_op = ops.get("layernorm", {})
            ln_bn = ln_op.get('bottleneck', '')
            ln_bw = ln_op.get('achieved_bw_gb_s', 0)
            compute_breakdown += f"    ├─ LayerNorm:      {ln.get('time_us', 0)/1000:>8.2f} ms ({ln.get('pct', 0):>5.1f}% of compute) [{ln_bn}, {ln_bw:.0f} GB/s]\n"
            
            opt_op = ops.get("optimizer", {})
            opt_type = opt_op.get('optimizer_type', 'adamw').upper()
            compute_breakdown += f"    └─ Optimizer:      {opt.get('time_us', 0)/1000:>8.2f} ms ({opt.get('pct', 0):>5.1f}% of compute) [{opt_type}]\n"
        
        return f"""
{'=' * 70}
CLUSTER TRAINING ANALYSIS
{'=' * 70}

CLUSTER: {self.cluster.name}
  Total Chips:       {self.cluster.total_chips:,}
  Peak TFLOPs:       {timing['peak_tflops']:,.0f} ({self.config.fidelity.name})

MODEL: {model.name}
  Parameters:        {model.total_params/1e9:.2f}B
  Active Params:     {model.active_params/1e9:.2f}B

PARALLELISM:
  DP × TP × PP × EP: {p.dp_size} × {p.tp_size} × {p.pp_size} × {p.ep_size} = {p.total_devices} devices
  ZeRO Stage:        {p.zero_stage}

TOPOLOGY MAPPING:
  TP → {self.config.mapping.tp_level.value}
  PP → {self.config.mapping.pp_level.value}  
  DP → {self.config.mapping.dp_level.value}
  EP → {self.config.mapping.ep_level.value}

TRAINING CONFIG:
  Micro Batch:       {self.config.micro_batch_size}
  Sequence Length:   {self.config.seq_length}
  Grad Accumulation: {self.config.grad_accum_steps}
  Global Batch:      {self.config.global_batch_tokens:,} tokens

TIMING BREAKDOWN:
  Compute:           {timing['compute_us']/1000:>10.2f} ms ({timing['compute_us']/timing['total_us']*100:>5.1f}%)
{compute_breakdown}  Communication:     {total_comm/1000:>10.2f} ms ({total_comm/timing['total_us']*100:>5.1f}%)
{comm_breakdown}  PP Bubble:         {timing['bubble_us']/1000:>10.2f} ms ({timing['bubble_us']/timing['total_us']*100:>5.1f}%)
  ─────────────────────────────────
  TOTAL:             {timing['total_ms']:>10.2f} ms

THROUGHPUT:
  Tokens/sec:        {timing['tokens_per_sec']:>15,.0f}
  Achieved TFLOPs:   {timing['achieved_tflops']:>15,.1f}
  MFU:               {timing['mfu']*100:>14.1f}%

{'=' * 70}
"""


# =============================================================================
# ANALYSIS UTILITIES
# =============================================================================

def compare_parallelism_strategies(
    cluster: ClusterSpec,
    model: TransformerConfig,
    strategies: List[Tuple[int, int, int, int]],  # (dp, tp, pp, ep)
) -> str:
    """Compare different parallelism strategies."""
    output = f"\n{'=' * 90}\n"
    output += f"PARALLELISM STRATEGY COMPARISON: {model.name} on {cluster.name}\n"
    output += f"{'=' * 90}\n\n"
    output += f"{'DP':>4} {'TP':>4} {'PP':>4} {'EP':>4} {'Devices':>8} {'Time(ms)':>10} "
    output += f"{'Tokens/s':>12} {'TFLOPs':>10} {'MFU%':>8} {'Comm%':>8}\n"
    output += "-" * 90 + "\n"
    
    for dp, tp, pp, ep in strategies:
        total_devices = dp * tp * pp * ep
        if total_devices > cluster.total_chips:
            continue
        
        parallelism = ParallelismConfig(
            dp_size=dp, tp_size=tp, pp_size=pp, ep_size=ep
        )
        
        # Topology-aware mapping
        mapping = TopologyAwareMapping(
            tp_level=CommunicationTier.INTRA_GALAXY,
            pp_level=CommunicationTier.INTRA_POD if pp > 1 else CommunicationTier.INTRA_GALAXY,
            dp_level=CommunicationTier.INTER_POD if dp > cluster.pod_spec.galaxies_per_pod * 32 else CommunicationTier.INTRA_POD,
            ep_level=CommunicationTier.INTRA_POD,
        )
        
        config = ClusterTrainingConfig(
            model=model,
            parallelism=parallelism,
            mapping=mapping,
            micro_batch_size=4,
            seq_length=2048,
            grad_accum_steps=max(1, 256 // dp),  # Target ~256 effective batch
        )
        
        calc = ClusterTrainingCalculator(cluster, config)
        timing = calc.estimate_total_step_time()
        
        comm_pct = (timing["dp_comm_us"] + timing["tp_comm_us"] + 
                   timing["pp_comm_us"] + timing["ep_comm_us"]) / timing["total_us"] * 100
        
        output += f"{dp:>4} {tp:>4} {pp:>4} {ep:>4} {total_devices:>8} "
        output += f"{timing['total_ms']:>10.1f} {timing['tokens_per_sec']:>12,.0f} "
        output += f"{timing['achieved_tflops']:>10.1f} {timing['mfu']*100:>7.1f}% {comm_pct:>7.1f}%\n"
    
    return output


def compare_clusters(
    cluster_ids: List[str],
    model_id: str,
    parallelism: ParallelismConfig,
    micro_batch: int = 4,
    seq_length: int = 4096,
    grad_accum: int = 8,
) -> str:
    """Compare training performance across clusters."""
    cfg = get_config()
    model = cfg.get_model(model_id)
    mapping = TopologyAwareMapping()
    
    output = f"\n{'=' * 90}\n"
    output += f"CLUSTER COMPARISON: {model.name}\n"
    output += f"{'=' * 90}\n\n"
    output += f"{'Cluster':<40} {'Chips':>7} {'Tokens/s':>12} {'TFLOPs':>10} {'MFU':>8}\n"
    output += "-" * 90 + "\n"
    
    for cluster_id in cluster_ids:
        try:
            cluster = cfg.get_cluster(cluster_id)
            config = ClusterTrainingConfig(
                model=model,
                parallelism=parallelism,
                mapping=mapping,
                micro_batch_size=micro_batch,
                seq_length=seq_length,
                grad_accum_steps=grad_accum,
            )
            calc = ClusterTrainingCalculator(cluster, config)
            timing = calc.estimate_total_step_time()
            
            output += f"{cluster.name:<40} {cluster.total_chips:>7,} "
            output += f"{timing['tokens_per_sec']:>12,.0f} {timing['achieved_tflops']:>10,.0f} "
            output += f"{timing['mfu']*100:>7.1f}%\n"
        except Exception as e:
            output += f"{cluster_id:<40} Error: {e}\n"
    
    return output


# =============================================================================
# MAIN
# =============================================================================

def main():
    print("\n" + "█" * 70)
    print(" TT CLUSTER TOPOLOGY CALCULATOR (Config-Based)")
    print("█" * 70)
    
    cfg = get_config()
    
    # List available configurations
    print("\n" + "=" * 70)
    print(" AVAILABLE CONFIGURATIONS")
    print("=" * 70)
    
    print("\nClusters:")
    for cluster_id, name in cfg.list_clusters().items():
        cluster = cfg.get_cluster(cluster_id)
        print(f"  {cluster_id:<20} {name:<35} ({cluster.total_chips:,} chips)")
    
    print("\nModels:")
    for model_id, name in cfg.list_models().items():
        model = cfg.get_model(model_id)
        params = f"{model.total_params/1e9:.1f}B"
        moe = f" (MoE {model.num_experts}E)" if model.is_moe else ""
        print(f"  {model_id:<20} {name:<25} {params:>8}{moe}")
    
    print("\nRun Configs (model + cluster specific):")
    for run_id, name in cfg.list_runs().items():
        data = cfg.run_configs[run_id]
        model = data.get("model", "?")
        cluster = data.get("cluster", "?")
        par = data.get("parallelism", {})
        dp, tp, pp = par.get("dp", 1), par.get("tp", 1), par.get("pp", 1)
        train = data.get("training", {})
        seq = train.get("seq_length", 2048)
        print(f"  {run_id:<35} {model:<12} {cluster:<12} DP={dp:<3} TP={tp:<3} PP={pp:<3} seq={seq}")
    
    # Show cluster summaries
    print("\n" + "=" * 70)
    print(" CLUSTER DETAILS")
    print("=" * 70)
    
    for cluster_id in ["wh_9pod", "bh_9pod"]:
        try:
            cluster = cfg.get_cluster(cluster_id)
            print(cluster.summary())
        except KeyError:
            pass
    
    # Example: LLaMA-70B on BH 9-pod cluster (FULL CLUSTER)
    print("\n" + "=" * 70)
    print(" EXAMPLE: LLaMA-70B on Blackhole 9-Pod (1,152 chips)")
    print("=" * 70)
    
    try:
        cluster = cfg.get_cluster("bh_9pod")
        model = cfg.get_model("llama_70b")
        
        # Use all 1,152 chips: DP=144, TP=8, PP=1 (optimal config)
        parallelism = ParallelismConfig(
            dp_size=144,
            tp_size=8,
            pp_size=1,
            ep_size=1,
            zero_stage=1,
        )
        
        mapping = TopologyAwareMapping(
            tp_level=CommunicationTier.INTRA_GALAXY,
            pp_level=CommunicationTier.INTRA_POD,
            dp_level=CommunicationTier.INTER_POD,
        )
        
        config = ClusterTrainingConfig(
            model=model,
            parallelism=parallelism,
            mapping=mapping,
            micro_batch_size=4,
            seq_length=4096,
            grad_accum_steps=1,  # With high DP, less accumulation needed
            fidelity=MathFidelity.HiFi4,
        )
        
        calc = ClusterTrainingCalculator(cluster, config)
        print(calc.summary())
        
        # Compare parallelism strategies (partial vs full cluster)
        print(compare_parallelism_strategies(
            cluster,
            model,
            [
                # Partial cluster (288 chips)
                (9, 8, 4, 1),      # 288 - baseline
                (36, 8, 1, 1),     # 288 - no PP
                # Full cluster (1,152 chips)
                (144, 8, 1, 1),    # 1152 - max DP, no PP (best)
                (36, 32, 1, 1),    # 1152 - high TP
                (36, 16, 2, 1),    # 1152 - balanced
                (72, 8, 2, 1),     # 1152 - high DP + light PP
            ]
        ))
        
        # Compare clusters with full utilization
        full_parallelism = ParallelismConfig(dp_size=144, tp_size=8, pp_size=1)
        print(compare_clusters(
            ["wh_9pod", "bh_9pod", "bh_16pod"],
            "llama_70b",
            full_parallelism,
            micro_batch=4,
            seq_length=4096,
            grad_accum=1,
        ))
        
    except KeyError as e:
        print(f"Configuration not found: {e}")
        print("Make sure configs/*.json files exist")


if __name__ == "__main__":
    main()
