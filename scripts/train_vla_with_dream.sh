#!/usr/bin/env bash
set -euo pipefail

CONFIG="${1:-configs/dream_config.yaml}"

echo "[1/6] Pretrain VLA on real data"
python scripts/train_vla_with_dream.py --config "${CONFIG}" --stage pretrain

echo "[2/6] Generate targeted failure-recovery dream trajectories"
python dream_data_generation/targeted_augmentation.py --config "${CONFIG}"

echo "[3/6] Generate instruction-following imagination data"
python dream_data_generation/instruction_imagination.py --config "${CONFIG}"

echo "[4/6] Filter dreams with rule checks and GPT-4V-style evaluator"
python dream_data_generation/dream_evaluator.py --config "${CONFIG}"

echo "[5/6] Compute fidelity report"
python evaluation/run_fidelity_report.py --config "${CONFIG}"

echo "[6/6] Mix filtered dreams with real data, fine-tune, and evaluate"
python scripts/train_vla_with_dream.py --config "${CONFIG}" --stage finetune_eval
