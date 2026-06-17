# SCI Route for Dream-Augmented VLA

## Core Claim

Targeted dream augmentation improves long-tail VLA performance more reliably than random synthetic data.

## Recommended Stack

- VLA: OpenVLA-OFT
- Strong baseline: OpenPI / π0
- World model: lightweight action-conditioned latent model
- World-model ablations: IRASim and Cosmos Predict2.5
- Benchmarks: LIBERO main, SIMPLER auxiliary
- Evaluator: OpenAI vision model, default `gpt-5.5`, with local VLM ablation

## Fixed-Ablation Story

1. Real only
2. Real + random dreams
3. Real + targeted failure dreams
4. Real + targeted failure-recovery dreams
5. Remove vision-language filter
6. Remove inverse-dynamics filter
7. Swap world model backend
8. Swap VLA backbone

## Hardware Plan

- 2 GPUs: one for VLA fine-tuning, one for world-model inference/filtering
- 3 GPUs: separate VLA, world-model, and evaluation jobs

## Notes

Use LoRA or QLoRA for the VLA backbone and keep world-model training lightweight enough to fit a 4090-class setup.
