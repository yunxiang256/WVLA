# Dream Training Framework Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a modular Python research framework for Dyna-style VLA dream-data augmentation with world models.

**Architecture:** The project separates abstract interfaces, mock implementations, dream data generation, evaluation metrics, and runnable orchestration scripts. Core modules use typed dataclasses and abstract base classes so real VLA, world model, planner, GPT-4V, and environment backends can replace mocks later.

**Tech Stack:** Python 3.10+, NumPy, PyYAML, matplotlib, pytest; optional scikit-image and torch/lpips are detected at runtime with graceful fallbacks.

---

### Task 1: Project Skeleton

**Files:**
- Create: `README.md`
- Create: package `__init__.py` files
- Create: `configs/dream_config.yaml`

- [x] **Step 1: Create requested directories and package markers**

Run: `New-Item -ItemType Directory -Force -Path world_model, vla_policy, dream_data_generation, evaluation, configs, scripts, notebooks, tests`

- [x] **Step 2: Document module responsibilities**

Add README content describing world model dream simulation, targeted long-tail augmentation, filtering, fidelity evaluation, and Dyna-style VLA fine-tuning.

### Task 2: Core Interfaces and Mocks

**Files:**
- Create: `vla_policy/base.py`
- Create: `world_model/base.py`
- Create: `dream_data_generation/types.py`

- [ ] **Step 1: Write tests for risk-state selection and mock rollouts**

Run: `python -m pytest tests/test_targeted_augmentation.py -v`
Expected before implementation: import failure for missing module.

- [ ] **Step 2: Implement minimal interfaces and deterministic mocks**

Define abstract `AbstractVLA`, `AbstractPlanner`, `AbstractWorldModel`, `ActionConditionedWorldModel`, `ObjectCentricWorldModel`, plus small deterministic mock classes for local demos.

- [ ] **Step 3: Verify tests pass**

Run: `python -m pytest tests/test_targeted_augmentation.py -v`

### Task 3: Dream Generation Modules

**Files:**
- Create: `dream_data_generation/targeted_augmentation.py`
- Create: `dream_data_generation/instruction_imagination.py`
- Create: `dream_data_generation/dream_evaluator.py`

- [ ] **Step 1: Implement targeted augmentation**

Provide risk scoring, failure and recovery rollout generation, rule-based failure detection, GPT-4V placeholder hook, JSONL CLI.

- [ ] **Step 2: Implement instruction imagination**

Provide planner-conditioned action sequence generation, world model sequence prediction, VLA action inference consistency filtering, JSONL CLI.

- [ ] **Step 3: Implement evaluator and quality filters**

Provide keyframe-grid construction, async GPT-4V mock evaluator, action smoothness filter, continuity placeholder, JSONL CLI.

### Task 4: Fidelity Evaluation and 3D World Model Draft

**Files:**
- Create: `evaluation/fidelity_metrics.py`
- Create: `evaluation/run_fidelity_report.py`
- Create: `world_model/nerf_based_world_model.py`

- [ ] **Step 1: Implement metrics**

Add PSNR/SSIM fallback visual realism, simple inverse dynamics ridge regressor, generated-action replay using `AbstractEnv`.

- [ ] **Step 2: Implement PDF report**

Use matplotlib PDF backend to plot metric distributions and sample categories.

- [ ] **Step 3: Implement object-centric NeRF/3DGS draft**

Provide interfaces and mock dream manipulation trajectories with TODO markers for renderer/trainer integration.

### Task 5: Pipeline Scripts

**Files:**
- Create: `scripts/train_vla_with_dream.sh`
- Create: `scripts/train_vla_with_dream.py`

- [ ] **Step 1: Provide shell orchestration**

Commands should call each module with `--config configs/dream_config.yaml`.

- [ ] **Step 2: Provide Python orchestration**

Simulate pretraining, augmentation, imagination, filtering, fidelity report, fine-tuning, and before/after evaluation metrics.

### Task 6: Verification

**Files:**
- Test: `tests/*.py`

- [ ] **Step 1: Run full test suite**

Run: `python -m pytest -q`
Expected: all tests pass.

- [ ] **Step 2: Run CLI smoke test**

Run: `python scripts/train_vla_with_dream.py --config configs/dream_config.yaml`
Expected: artifacts appear under `outputs/` and report PDF is generated.
