# WVLA Server Training Guide

This guide targets a Linux server with 2-3 RTX 4090 GPUs. It prepares the WVLA SCI route, then runs OpenVLA-OFT style fine-tuning with dream data.

## Hardware Assumptions

- 2-3 RTX 4090 GPUs
- CUDA-capable PyTorch environment
- Enough disk for checkpoints, LIBERO data, generated dream data, and logs

## 1. Clone the WVLA Repository

Use the GitHub repository as the source of truth for the experiment code.

```bash
git clone https://github.com/yunxiang256/WVLA.git
cd WVLA
```

## 2. Create a CUDA Python Environment

Python 3.11 is recommended for robotics dependencies; keep this separate from your desktop Python.

```bash
conda create -n wvla python=3.11 -y
conda activate wvla
python -m pip install --upgrade pip
```

## 3. Install WVLA and Optional SCI Dependencies

The optional file lists common ML dependencies; benchmark/model repos may still require their own install steps.

```bash
pip install -r requirements.txt
pip install -r requirements-sci-optional.txt
# Install OpenVLA-OFT, LIBERO, OpenPI, IRASim, and Cosmos from their official repos as needed.
```

## 4. Check Server Environment

Confirm CUDA visibility and record missing optional dependencies before launching expensive jobs.

```bash
nvidia-smi
python scripts/check_sci_environment.py --config configs/sci_route.yaml --output outputs/sci_env_summary.json
```

## 5. Convert Demonstrations to WVLA JSONL

Export LIBERO demonstrations to NPZ first, or replace the input path with your own JSONL demonstrations.

```bash
mkdir -p data outputs/sci_logs checkpoints
python scripts/convert_demos.py --input data/libero_demos.npz --source npz --output data/libero_demos.jsonl
```

## 6. Generate SCI Experiment Plans

The command plan assigns policy, world-model, and evaluator jobs across 2-3 RTX 4090 GPUs.

```bash
python scripts/export_sci_matrix.py --config configs/sci_route.yaml
python scripts/export_sci_command_plan.py --config configs/sci_route.yaml --output outputs/sci_command_plan.md
```

You can also inspect or export the full server pipeline before executing expensive stages:

```bash
python scripts/run_server_pipeline.py --dry-run
python scripts/run_server_pipeline.py --dry-run --export-bash outputs/run_wvla_server_pipeline.sh
python scripts/run_server_pipeline.py --execute --stage check_environment
```

## 7. Generate and Filter Dream Data

Start with the mock-compatible path, then switch adapters to IRASim/Cosmos once their checkpoints are configured.

```bash
CUDA_VISIBLE_DEVICES=1 python dream_data_generation/targeted_augmentation.py --config configs/dream_config.yaml
CUDA_VISIBLE_DEVICES=1 python dream_data_generation/instruction_imagination.py --config configs/dream_config.yaml
CUDA_VISIBLE_DEVICES=2 python dream_data_generation/dream_evaluator.py --config configs/dream_config.yaml
CUDA_VISIBLE_DEVICES=2 python evaluation/run_fidelity_report.py --config configs/dream_config.yaml
```

## 8. Train OpenVLA-OFT with Real and Dream Data

This is the intended real training command; adapt module names to the exact OpenVLA-OFT repository entry point.

```bash
CUDA_VISIBLE_DEVICES=0,1,2 torchrun --nproc_per_node=3 -m openvla.train --config configs/openvla_oft_train.yaml --model_path checkpoints/openvla-oft --output_dir outputs/openvla_oft_dream --use_lora true --gradient_checkpointing true
```

## 9. Evaluate on LIBERO/SIMPLER

Run at least 3 seeds and keep per-run JSON files under outputs/sci_logs.

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/train_vla_with_dream.py --config configs/dream_config.yaml --stage finetune_eval
# Replace the mock evaluator with LIBERO/SIMPLER wrappers once installed.
```

## 10. Aggregate Results for Paper Tables

Use the markdown table directly as a draft for paper tables and ablation summaries.

```bash
python scripts/aggregate_results.py --input-dir outputs/sci_logs --output-json outputs/benchmark_summary.json --output-md outputs/benchmark_summary.md
```
