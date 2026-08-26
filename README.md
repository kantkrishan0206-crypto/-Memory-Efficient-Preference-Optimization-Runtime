# -Memory-Efficient-Preference-Optimization-Runtime
# MEPOR

## Memory-Efficient Preference Optimization Runtime

> **A research-grade GPU runtime for memory-efficient DPO-style preference optimization, with adaptive memory scheduling, preference-aware execution, fused GPU kernels, and long-context scaling.**

[![Status](https://img.shields.io/badge/status-research--prototype-blue)]()
[![License](https://img.shields.io/badge/license-Apache--2.0-green)]()
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)]()
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)]()
[![CUDA](https://img.shields.io/badge/CUDA-12.x-76B900)]()
[![Triton](https://img.shields.io/badge/Triton-GPU%20Kernels-orange)]()

---

## Overview

**MEPOR (Memory-Efficient Preference Optimization Runtime)** is a research system for efficient preference optimization of long-context transformers.

MEPOR does not replace the DPO objective. Instead, it treats the **execution of preference optimization as a hardware-aware scheduling problem**.

The runtime jointly optimizes:

* preference-pair packing
* reference-policy execution
* activation residency and rematerialization
* adaptive microbatching
* GPU memory movement
* fused preference-loss computation
* kernel execution
* long-context scheduling

The central research component is **PAMS (Preference-Aware Memory Scheduler)**, which dynamically chooses an execution plan based on the workload, model, sequence lengths, memory budget, and GPU characteristics.

---

# Research Thesis

Traditional preference optimization pipelines generally execute a relatively static training graph.

MEPOR asks a different question:

> **Can preference optimization be treated as a resource-constrained execution problem in which memory residency, computation, data movement, and GPU kernel execution are jointly optimized while preserving the original preference objective?**

MEPOR formulates this as:

$$
S^* =
\arg\min_{S \in \mathcal{F}}
J(S)
$$

where an execution schedule is:

$$
S=(P,R,A,B,K)
$$

with:

* \(P\): preference-packing policy
* \(R\): reference-policy strategy
* \(A\): activation strategy
* \(B\): microbatch strategy
* \(K\): kernel/execution strategy

and the runtime objective is:

$$
J(S)=
\alpha M(S)
+\beta C_{mem}(S)
+\gamma K_{launch}(S)
+\delta T(S)
+\lambda C_{recompute}(S)
$$

subject to:

$$
M(S)\leq M_{GPU}
$$

and

$$
Q(S)\geq Q_{baseline}-\epsilon
$$

where:

* \(M(S)\) = peak GPU memory
* \(C_{mem}(S)\) = memory-transfer cost
* \(K_{launch}(S)\) = kernel-launch overhead
* \(T(S)\) = execution time
* \(C_{recompute}(S)\) = recomputation cost
* \(Q(S)\) = alignment quality

---

# DPO Objective

MEPOR preserves the underlying preference-optimization objective.

For a preference tuple:

$$
(x,y^+,y^-)
$$

the DPO objective is:

$$
\mathcal{L}_{DPO}
=
-\log
\sigma
\left(
\beta
\left[
\log
\frac{\pi_\theta(y^+|x)}
{\pi_{ref}(y^+|x)}
-
\log
\frac{\pi_\theta(y^-|x)}
{\pi_{ref}(y^-|x)}
\right]
\right)
$$

MEPOR's research contribution is primarily the **execution system around this objective**, rather than claiming DPO itself as novel.

---

# Core Contribution

## PAMS — Preference-Aware Memory Scheduler

PAMS dynamically selects an execution strategy for each workload.

```text
Preference Batch
       |
       v
+-----------------------+
| Workload Profiler     |
|-----------------------|
| sequence lengths      |
| pair structure        |
| prefix overlap        |
| memory footprint      |
| GPU characteristics   |
+-----------+-----------+
            |
            v
+-----------------------+
| PAMS Scheduler        |
+-----------+-----------+
            |
     +------+------+------+
     |      |      |      |
     v      v      v      v
   Pack   Ref    Act.   Microbatch
   Plan   Plan   Plan     Plan
     |      |      |      |
     +------+------+------+
            |
            v
+-----------------------+
| Kernel Execution      |
| Triton / CUDA / Torch |
+-----------+-----------+
            |
            v
          GPU
            |
            v
      Telemetry
            |
            +----> Scheduler feedback
```

---

# Main Research Components

## 1. Preference-Aware Packing

MEPOR analyzes:

$$
|x_i|,\ |y_i^+|,\ |y_i^-|
$$

and constructs efficient execution groups rather than treating every sequence independently.

The packing objective can be represented as:

$$
\eta_{pack}
=
\frac{\text{useful tokens}}
{\text{allocated sequence capacity}}
$$

The scheduler attempts to maximize useful token utilization while satisfying the GPU memory budget.

---

## 2. Adaptive Reference Execution

MEPOR supports multiple reference-policy strategies:

```text
LIVE
 |
 |-- Reference model remains resident

PRECOMPUTED
 |
 |-- Reference log-probabilities stored

CHUNKED
 |
 |-- Reference evaluation performed in chunks

CACHED
 |
 |-- Reuse previously computed statistics

ADAPTIVE
 |
 `-- PAMS chooses the lowest-cost strategy
```

The planner estimates:

$$
C_{ref}
=
C_{compute}
+
C_{memory}
+
C_{transfer}
$$

and selects:

$$
R^*=\arg\min_R C_{ref}(R)
$$

subject to memory constraints.

---

## 3. Adaptive Activation Rematerialization

MEPOR does not blindly checkpoint every layer.

For activation \(a_j\), define a memory/computation trade-off:

$$
S_j=
\frac{\Delta M_j}{\Delta T_j}
$$

where:

* \(\Delta M_j\) = memory saved
* \(\Delta T_j\) = additional computation

The scheduler chooses which activations should be:

```text
KEEP
RECOMPUTE
OFFLOAD
PREFETCH
```

according to the current memory budget.

---

## 4. Fused Preference Kernels

MEPOR provides custom Triton/CUDA kernels designed to reduce unnecessary intermediate materialization.

Conceptually:

```text
Hidden States
      |
      v
+-----------------------------+
| Fused Token Likelihood      |
| Reduction                   |
+-------------+---------------+
              |
       +------+------+
       |             |
       v             v
Chosen Score    Rejected Score
       |             |
       +------+------+
              |
              v
        DPO Preference
            Margin
              |
              v
             Loss
```

The goal is to reduce:

* full-vocabulary intermediate materialization
* unnecessary tensor movement
* reduction overhead
* kernel launches

---

# 5. Long-Context Scheduling

MEPOR is designed for long-context preference optimization.

The scheduler estimates:

$$
M(L,B,S)
$$

where:

* \(L\) = sequence length
* \(B\) = microbatch size
* \(S\) = execution strategy

and searches for:

$$
S^*
=
\arg\min_S T(S)
$$

subject to:

$$
M(L,B,S)\leq M_{GPU}
$$

This enables the runtime to adapt as context length increases from:

```text
4K
8K
16K
32K
64K+
```

depending on model and hardware.

---

# Mathematical Properties

MEPOR is designed around several formally testable properties.

## Objective Preservation

For legal runtime transformations:

$$
|\mathcal{L}_{MEPOR}
-
\mathcal{L}_{reference}|
\leq
\epsilon_{fp}
$$

where \(\epsilon_{fp}\) is the numerical precision error.

---

## Feasibility

A valid schedule satisfies:

$$
M(S)\leq M_{budget}
$$

subject to the accuracy and execution constraints.

---

## Adaptive Dominance

If the adaptive scheduler contains all static policies in its candidate policy space:

$$
\mathcal{P}_{static}
\subseteq
\mathcal{P}_{adaptive}
$$

then:

$$
J(S^*_{adaptive})
\leq
\min_{S\in\mathcal{P}_{static}}J(S)
$$

for an exact search over the same candidate set.

---

# Research Hypotheses

MEPOR evaluates the following hypotheses.

### H1 — Memory

MEPOR reduces peak GPU memory relative to strong preference-optimization baselines.

### H2 — Memory Movement

MEPOR reduces CPU↔GPU and GPU↔GPU memory movement.

### H3 — Kernel Efficiency

MEPOR reduces kernel-launch overhead and unnecessary intermediate materialization.

### H4 — Long Context

MEPOR enables longer preference-optimization contexts under a fixed GPU-memory budget.

### H5 — Quality Preservation

MEPOR preserves alignment quality within a predefined tolerance:

$$
Q_{MEPOR}
\geq
Q_{baseline}-\epsilon
$$

### H6 — Adaptive Scheduling

Adaptive scheduling outperforms fixed execution policies across heterogeneous sequence-length and hardware workloads.

---

# Target System Result

The primary experimental goal is:

> **Target a ≥40% reduction in peak GPU memory while maintaining comparable alignment quality, reducing memory movement and kernel-launch overhead, and enabling longer-context preference optimization.**

The **40% figure is an experimental target, not a pre-existing claim**. It will only be reported as achieved after controlled benchmarking against strong baselines.

---

# Experimental Evaluation

MEPOR should be evaluated against:

```text
1. Vanilla DPO
2. Hugging Face TRL DPO
3. TRL + reference-log-probability precomputation
4. TRL + padding-free execution
5. TRL + activation offloading
6. TRL + fused/Liger kernels
7. FSDP-based DPO
8. MEPOR-static
9. MEPOR-adaptive
```

---

# Metrics

## Memory

```text
Peak HBM
Persistent HBM
Activation HBM
Reference-model HBM
Optimizer HBM
```

## Memory Movement

```text
H2D bytes
D2H bytes
NVLink traffic
PCIe traffic
Transfer time
```

## GPU Execution

```text
Kernel count
Kernel-launch overhead
GPU utilization
Kernel latency
```

## Throughput

```text
Tokens/sec
Pairs/sec
Samples/sec
Steps/sec
Step latency
```

## Scaling

```text
Sequence length
Batch size
Model size
GPU count
```

## Alignment

```text
Preference accuracy
Reward
Win rate
DPO loss
KL divergence
Length bias
```

---

# Ablation Study

MEPOR must isolate the contribution of each component.

```text
Baseline
   |
   +-- + Preference Packing
   |
   +-- + Adaptive Reference
   |
   +-- + Activation Scheduler
   |
   +-- + Fused Kernels
   |
   +-- + PAMS
   |
   `-- Full MEPOR
```

The final paper should demonstrate which components produce the observed improvements.

---

# Architecture

```text
                     +----------------------+
                     |   User / CLI / API   |
                     +----------+-----------+
                                |
                                v
                     +----------------------+
                     |   MEPOR Frontend     |
                     | Transformers / PEFT  |
                     +----------+-----------+
                                |
                                v
                     +----------------------+
                     |    Preference IR     |
                     +----------+-----------+
                                |
                                v
                     +----------------------+
                     |   Workload Profiler  |
                     +----------+-----------+
                                |
               +----------------+----------------+
               |                |                |
               v                v                v
        Pair Analysis      Memory Model     Hardware Model
               |                |                |
               +----------------+----------------+
                                |
                                v
                     +----------------------+
                     |        PAMS          |
                     | Memory Scheduler     |
                     +----------+-----------+
                                |
                 +--------------+--------------+
                 |              |              |
                 v              v              v
             Packing        Reference       Activation
             Planner        Planner         Planner
                 |              |              |
                 +--------------+--------------+
                                |
                                v
                     +----------------------+
                     |   Execution Planner  |
                     +----------+-----------+
                                |
                   +------------+------------+
                   |            |            |
                   v            v            v
                PyTorch      Triton        CUDA
                   |            |            |
                   +------------+------------+
                                |
                                v
                             GPU/HBM
                                |
                                v
                     +----------------------+
                     | Telemetry / Profiler |
                     +----------+-----------+
                                |
                                +----> PAMS
```

---

# Technology Stack

| Layer                        | Technology                       |
| ---------------------------- | -------------------------------- |
| Language                     | Python                           |
| Deep Learning                | PyTorch                          |
| GPU Kernels                  | Triton                           |
| Low-level GPU                | CUDA/C++                         |
| Models                       | Hugging Face Transformers        |
| Preference Training          | TRL interoperability             |
| Parameter Efficient Training | PEFT                             |
| Distributed Training         | PyTorch FSDP2                    |
| Attention                    | SDPA / FlashAttention            |
| Data                         | Hugging Face Datasets            |
| Profiling                    | PyTorch Profiler / NVTX / Nsight |
| Testing                      | Pytest                           |
| Packaging                    | uv / pip                         |
| Documentation                | Markdown                         |
| Experiments                  | Python                           |
| Research Paper               | LaTeX                            |

---

# Project Structure

```text
MEPOR/
│
├── README.md
├── LICENSE
├── CITATION.cff
├── SECURITY.md
├── CODE_OF_CONDUCT.md
├── CONTRIBUTING.md
├── CHANGELOG.md
├── pyproject.toml
├── Makefile
├── Dockerfile
├── docker-compose.yml
├── environment.yml
├── uv.lock
│
├── configs/
│   ├── models/
│   ├── datasets/
│   ├── hardware/
│   └── experiments/
│
├── mepor/
│   ├── runtime/
│   ├── scheduler/
│   ├── memory/
│   ├── preference/
│   ├── packing/
│   ├── reference/
│   ├── kernels/
│   ├── model/
│   ├── distributed/
│   ├── hardware/
│   ├── data/
│   ├── profiler/
│   ├── evaluation/
│   └── cli/
│
├── theory/
│   ├── notation.md
│   ├── problem_formulation.md
│   ├── assumptions.md
│   ├── lemmas/
│   ├── theorems/
│   ├── proofs/
│   └── complexity/
│
├── benchmarks/
│   ├── baselines/
│   ├── memory/
│   ├── movement/
│   ├── kernels/
│   ├── throughput/
│   ├── long_context/
│   ├── scaling/
│   ├── ablations/
│   └── runner/
│
├── experiments/
│   ├── scheduler/
│   ├── packing/
│   ├── reference/
│   ├── activation/
│   ├── kernels/
│   ├── long_context/
│   ├── multi_gpu/
│   └── ablations/
│
├── results/
│   ├── raw/
│   ├── processed/
│   ├── tables/
│   ├── plots/
│   ├── traces/
│   └── manifests/
│
├── tests/
│   ├── unit/
│   ├── integration/
│   ├── numerical/
│   ├── kernels/
│   ├── scheduler/
│   ├── memory/
│   ├── distributed/
│   └── regression/
│
├── scripts/
│   ├── download_models.py
│   ├── prepare_dataset.py
│   ├── train_baseline.py
│   ├── train_mepor.py
│   ├── profile_gpu.py
│   ├── benchmark.py
│   ├── ablation.py
│   ├── generate_tables.py
│   ├── generate_figures.py
│   └── reproduce_all.py
│
├── artifacts/
│   ├── docker/
│   ├── manifests/
│   ├── environment/
│   ├── hardware/
│   └── reproduction/
│
├── docs/
│   ├── architecture/
│   ├── user/
│   ├── developer/
│   └── reproducibility/
│
├── paper/
│   ├── main.tex
│   ├── references.bib
│   ├── sections/
│   ├── figures/
│   ├── tables/
│   ├── supplementary/
│   └── artifact_appendix/
│
└── notebooks/
    ├── exploratory/
    ├── memory_analysis.ipynb
    ├── scheduler_analysis.ipynb
    ├── kernel_analysis.ipynb
    └── final_results.ipynb
```

---

# Installation

> MEPOR currently targets NVIDIA GPUs with CUDA support.

```bash
git clone https://github.com/<YOUR_USERNAME>/MEPOR.git
cd MEPOR

python -m venv .venv
source .venv/bin/activate

pip install -U pip
pip install -e .
```

For development:

```bash
pip install -e ".[dev]"
```

---

# Quick Start

```python
from mepor import MEPORTrainer

trainer = MEPORTrainer(
    model="<MODEL>",
    preference_method="dpo",

    scheduler="pams",

    packing="adaptive",
    reference="auto",
    activation="auto",
    kernel="auto",

    max_context=16384,
    precision="bf16",
)

trainer.fit("<PREFERENCE_DATASET>")
```

---

# CLI

Train:

```bash
mepor train configs/experiments/mepor_adaptive.yaml
```

Profile:

```bash
mepor profile \
    --model <MODEL> \
    --dataset <DATASET> \
    --sequence-length 16384
```

Benchmark:

```bash
mepor benchmark \
    --suite long-context
```

Reproduce experiments:

```bash
python scripts/reproduce_all.py
```

Generate reports:

```bash
mepor report results/
```

---

# Reproducibility

Every reported result should include:

```text
Model revision
Dataset revision
MEPOR commit
PyTorch version
CUDA version
GPU model
Driver version
Precision
Batch configuration
Sequence length
Random seed
Configuration file
```

The repository is designed so that benchmark results can be regenerated from versioned configurations and scripts.

---

# Correctness Testing

MEPOR compares custom kernels against reference PyTorch implementations.

For every optimized operation:

```python
reference = reference_implementation(...)
optimized = mepor_implementation(...)
```

The test suite checks:

```text
Forward numerical error
Gradient numerical error
Different sequence lengths
Different preference-pair lengths
BF16 / FP16 / FP32 behavior
Kernel edge cases
```

---

# Research Outputs

The project is intended to produce four primary research artifacts:

### 1. Runtime

A usable preference-optimization runtime.

### 2. Algorithm

PAMS — Preference-Aware Memory Scheduler.

### 3. GPU Kernels

Open Triton/CUDA implementations.

### 4. Research Paper

Formal problem formulation, proofs, implementation details, benchmarks, and ablation studies.

---

# Expected Research Results

The primary target is:

```text
Peak VRAM
        ↓

Target: ≥40% reduction
relative to strong controlled baselines
```

alongside:

```text
Memory movement
        ↓

Kernel launches
        ↓

Step latency
        ↓

Long-context capability
        ↑
```

while maintaining:

```text
Alignment quality
≈ baseline
```

These are **research targets** and will only become empirical claims after reproducible experiments.

---

# Research Questions

MEPOR investigates:

1. Can preference optimization be formulated as a hardware-aware execution problem?

2. Can preference-aware scheduling reduce peak GPU memory?

3. Can adaptive reference execution reduce memory residency and transfer cost?

4. Can activation scheduling improve the memory/compute trade-off?

5. Can fused preference kernels reduce intermediate materialization and kernel-launch overhead?

6. Can adaptive execution enable longer-context preference optimization under a fixed HBM budget?

7. Can these optimizations preserve the original preference objective and alignment quality?

---

# Limitations

MEPOR does not assume that every workload benefits from every optimization.

Performance depends on:

* GPU architecture
* GPU memory capacity
* sequence length
* model architecture
* dataset structure
* reference-policy strategy
* precision
* distributed configuration
* kernel availability

Therefore MEPOR reports complete benchmark data rather than relying on a single headline number.

---

# Status

**Research prototype**

Current development priorities:

```text
[ ] Formal problem formulation
[ ] Reference DPO implementation
[ ] Memory profiler
[ ] PAMS scheduler
[ ] Adaptive preference packing
[ ] Adaptive reference planner
[ ] Activation planner
[ ] Triton fused kernels
[ ] CUDA runtime integration
[ ] Long-context evaluation
[ ] Strong baseline evaluation
[ ] Ablation studies
[ ] Formal verification
[ ] Reproducibility package
[ ] Research paper
```

---

# Citation

When the research version is published, cite:

```bibtex
@article{mepor,
  title   = {MEPOR: Memory-Efficient Preference Optimization Runtime},
  author  = {<AUTHORS>},
  journal = {<VENUE>},
  year    = {<YEAR>}
}
```

---

# License

MEPOR is released under the Apache-2.0 License.

---

# Research Philosophy

MEPOR is designed around a simple principle:

> **Do not optimize preference learning only at the algorithmic level. Optimize the execution of preference learning as a complete GPU systems problem.**

The goal is not merely to train an LLM with less memory.

The goal is to build a **measurable, mathematically formulated, reproducible runtime system for efficient preference optimization at long context.**
