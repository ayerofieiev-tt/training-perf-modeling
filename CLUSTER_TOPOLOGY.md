# Tenstorrent Cluster Topology Hierarchy

This document describes the hierarchical topology structure for Tenstorrent Blackhole and Wormhole Galaxy scale-out clusters, including formal definitions, pod variants, and reference documentation.

---

## Hierarchy Overview

The Tenstorrent cluster topology follows a four-level hierarchy:

```
Cluster (multiple Superpods)
└── Superpod (9 pods in all-to-all)
    └── Pod (2×2 Galaxies as 8×16 big-mesh)
        └── Galaxy (32 chips in 8×4 2D mesh/torus)
            └── Chip (Tensix cores)
```

---

## Level 1: Galaxy

### Definition

A **Galaxy** is the fundamental building block:

- **One Blackhole Galaxy** = **32 BH chips** arranged in an **8×4 internal 2D mesh/torus**
- Connected via **TT-Fabric over Ethernet**
- Each chip contains multiple Tensix cores

### Specifications

- **Chips per Galaxy**: 32
- **Topology**: 8×4 2D mesh/torus
- **Internal Fabric**: TT-Fabric over Ethernet
- **External Ports**: Each chip has external-facing fabric connections

---

## Level 2: Pod

### Definition

A **Pod** is a **2×2 block of Galaxies**, wired as a single contiguous **8×16 2D torus "big mesh"** (multi-mesh logically seen as one mesh).

### Specifications

- **Galaxies per Pod**: 4 (arranged as 2×2)
- **Total Chips**: 128 (4 × 32)
- **Topology**: 8×16 2D torus/big-mesh
- **External Ports**: 128 external-facing fabric connections
  - Each connection: **2×400 G links** (Z-links used to connect pods into higher-level topologies)

### Pod Variants

While the canonical pod is **8×16**, there are multiple ways to lay out the 4×(8×4) chips into a big-mesh:

#### 1. 8×16 Big-Mesh (Canonical Pod)

**Default / Target** shape for BH Galaxy pods:

- **4 Galaxies → 8×16 grid (128 chips)**
- Usually with **2D-torus** links enabled (both X and Y)
- Defined in tt-CableGen as:
  - `BH_GALAXY_big_mesh_8x16_*`
  - `WH_GALAXY_big_mesh_8x16_*`
  - Variants: mesh / X-torus / Y-torus / 2D-torus

**Usage**: Standard pod for Exabox / Superpod. All hierarchical all-to-all / Superpod math assumes 8×16 pods.

#### 2. 4×32 Big-Mesh (Mostly Wormhole)

- **4×WH Galaxy, 4×32 2D-torus**
- Same 128 chips, but laid out as **4×32 instead of 8×16**
- Useful for **long 1D-like dimension** (e.g., pipeline / 1D TP) while still having torus wrap
- Defined in: `cabling_guide_WH_4x32_torus-2d.csv`

#### 3. 16×8 Big-Mesh (BH / WH)

- **4×BH Galaxy, 16×8 mesh / torus / 2D-torus**
- Same 128 chips, but rotated: **16×8** instead of 8×16
- Functionally a transposed big-mesh
- Physically changes where the long dimension and external ports sit in the rack
- Defined in: `BH_GALAXY_big_mesh_16x8_*`

### Software Perspective

From **software / MGD / STM** point of view:

- All variants are topologies with `grid_size` = 128 chips and some `(X, Y)`:
  - 8×16, 16×8, or 4×32
- Jobs can request, e.g., `8x16`, `4x32`, etc., and Fabric Manager allocates hosts that match

### Hardware Perspective

- **8×16** is the **standard pod** for Exabox / Superpod
- **4×32 / 16×8** are **alternative embeddings** of the same 4-Galaxy pod:
  - Used for specific bring-up, pipeline-heavy workloads
  - Match particular customer layouts (e.g., Moreh's 1D topologies)
  - Still conceptually "a pod" (4-Galaxy big-mesh)

---

## Level 3: Superpod

### Definition

A **Superpod** is defined as:

- **Pod**: "4 Galaxies as a Big Mesh" (typically 8×16)
- **Superpod**: "9 Pods in All to All"

### Specifications

- **Pods per Superpod**: 9 (current hierarchical design)
- **Topology**: All-to-all connectivity between pods
- **Connections**: Pods connected via Z-links (external-facing fabric connections)

### Historical Note: Exabox v1

An **older Exabox v1 write-up** used **7 pods per Superpod** (consuming 96 of the 128 pod ports), but the **Q1–Q3 2025+ hierarchical all-to-all work and MGD 2.0 diagrams are on 9-pod Superpods**.

### Hierarchical All-to-All Spec

The **hierarchical all-to-all / reliability** spec assumes:

- **SuperPods = 12**
- **Pods / SuperPod = 9**
- **External ports / Pod = 8** (to outside Superpod)

---

## Level 4: Cluster of Superpods

### Definition

The **MGD 2.0 / STM** docs show the next level where:

- A **pod** is the basic node, with **32 external ports** in the logical model
- **12 Superpods**, each containing **9 pods**, are wired in hierarchical all-to-all:
  - Pods ↔ Pods within a Superpod
  - Superpods ↔ Superpods at cluster level

### Fabric Micro-Architecture Definitions

From the **Fabric Micro-architecture** doc:

- **Pod level**: 1 physical 8×16 (or similar) mesh
- **Superpod level**: "cluster of 2 or more pods, nominally connected in an all-to-all topology… connections between pods are over the Z links"
- **Cluster level**: Multiple Superpods connected with another level of all-to-all, sometimes via TT-Switch

---

## Reference Documentation

### Primary References

#### 1. Mesh Graph Descriptor 2.0 (MGD 2.0)

**Document**: [Mesh Graph Descriptor 2.0](https://docs.google.com/document/d/1291H1Wl_pSkIGHP9B_L6oikaD3MflAGXg3Lox1O8S0c)

- **Key Content**: Logical 12-Superpod × 9-pod hierarchical topology
- **Figure**: Shows 12 Superpods, each with 9 pods (each pod is a "node" with 32 external ports)
- **Status**: Most formal / current specification

#### 2. Fabric Micro-Architecture and Optimization Plan

**Document**: [Fabric Micro Architecture and Optimization Plan](https://docs.google.com/document/d/135RphXdimVkTqhoT6kjDZyxwvzN1CnXamVgXEdzeKnE)

- **Key Content**: Explicit sections for pod / Superpod / cluster plus diagrams
- **Figure**: Pod → Superpod → multi-Superpod cluster depiction used for fabric perf/latency characterization
- **Focus**: Fabric performance and latency analysis

#### 3. Reliability and Failover Architecture Spec

**Document**: [Reliability and Failover Architecture Spec](https://docs.google.com/document/d/1voK2tF43jsaO9e-g8-kVeOVIBLuIPmsxJAv7S18hxeE)

- **Key Content**: Napkin math for hierarchical all-to-all topology
- **Assumptions**:
  - SuperPods = 12
  - Pods/SuperPod = 9
  - External Ports/Pod = 8 (to outside superpod)

#### 4. GitHub Issue: Define Minimum BH Galaxy Scale Out Topologies

**Link**: [GitHub Issue #762](https://github.com/tenstorrent/metal-internal-workflows/issues/762)

- **Key Content**: Concise definitions
  - *"Pod (4 Galaxies as a Big Mesh)"*
  - *"Superpod (9 Pods in All to All)"*
- **Status**: Codifies `Pod` and `Superpod` as units

#### 5. Exabox Topologies – Blackhole Galaxy Version 1

**Link**: [Exabox Topologies – Blackhole Galaxy Version 1](https://tenstorrent.atlassian.net/wiki/spaces/Exabox/pages/1340736225)

- **Key Content**: Original Exabox description
  - Pod: 2×2 Galaxies, 8×16 2D torus, 128 external ports (2×400 G each)
  - Superpod: 7 pods fully connected (uses 96 of the 128 ports; leaves 32 for next level)
- **Status**: Historical reference (v1 used 7 pods, current design uses 9)

---

## Summary

### Key Facts

1. **Galaxy**: 32 chips in 8×4 2D mesh/torus
2. **Pod**: 2×2 Galaxies (4 Galaxies) wired as single 8×16 2D torus big-mesh (128 chips)
3. **Superpod**: 9 pods connected in all-to-all topology (current design)
4. **Cluster**: 12 Superpods connected in hierarchical all-to-all

### Pod Variants

- **8×16**: Canonical pod (default for Superpod)
- **4×32**: Alternative for 1D-pipeline workloads (mostly WH)
- **16×8**: Transposed variant (alternative aspect ratio)

All variants are conceptually "a pod" (4-Galaxy big-mesh) with different shapes/torus closures chosen based on cabling constraints and workload needs.

### Current Design (Q1–Q3 2025+)

- **Superpod**: 9 pods in all-to-all
- **Cluster**: Up to 12 Superpods in hierarchical all-to-all
- **Pod Shape**: 8×16 2D-torus (canonical)

### Example Configurations

#### 4-SuperPod Cluster

A large-scale cluster configuration for unified compute domain:

- **4 SuperPods** (each with 9 Pods in all-to-all)
- **36 Pods total** (each with 4 Galaxies as 8×16 big-mesh)
- **144 Blackhole Galaxies** (each with 32 chips)
- **4,608 chips total**

**Specifications:**
- **Compute**: ~3.3 Exaflops (FP8 Dense)
- **Memory**: 144 TB GDDR6
- **Bandwidth**: 2,304 TB/s

This configuration provides a single unified compute domain suitable for large-scale inference and training workloads.

---

## Terminology Reference

| Term | Definition |
|------|------------|
| **Galaxy** | 32 chips in 8×4 2D mesh/torus |
| **Pod** | 2×2 Galaxies (4 Galaxies) as single big-mesh (typically 8×16) |
| **Big-Mesh** | Single contiguous 2D torus formed from 4 Galaxies |
| **Superpod** | 9 pods connected in all-to-all topology |
| **Z-Link** | External-facing fabric connections (2×400 G each) used to connect pods |
| **TT-Fabric** | Tenstorrent fabric protocol over Ethernet |
| **MGD 2.0** | Mesh Graph Descriptor 2.0 (formal topology specification) |
| **STM** | Scaleout Topology Manager |

---

*Last Updated: Based on Q1–Q3 2025+ hierarchical all-to-all design and MGD 2.0 specifications*
