# MotionProbe

> A physics-grounded evaluation harness for generative video and character
> motion — measuring whether Vision-Language Models (VLMs) actually perceive
> *naturalness* the way humans do, and turning that signal into a reward for
> reinforcement learning.

![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![SciPy](https://img.shields.io/badge/Stats-SciPy-8CAAE6)
![DDP](https://img.shields.io/badge/Scale-Distributed%20(DDP)-76B900)

## Motivation

Generative video and animation systems are easy to render but hard to *score*.
Frame-level pixel metrics (PSNR/SSIM) say nothing about whether motion looks
physically plausible or human-like. This project builds an evaluation harness
that (1) interrogates what a VLM critic looks at, (2) validates that critic
against human preference data, and (3) feeds the critic back into a DRL loop as
a perceptual reward.

## Components

| Module | File | What it does |
|--------|------|--------------|
| **VLM Interrogator** | `src/evaluators/interrogator.py` | Grad-CAM-style attention hooks reveal whether the VLM focuses on skeletal naturalness vs. physical inconsistency (explainability heatmaps). |
| **DRL Reward Wrapper** | `src/envs/drl_wrapper.py` | A Gym wrapper that blends physics reward with a potential-based VLM "naturalness" reward (delta-shaping) for character-animation agents. |
| **Alignment Engine** | `src/analysis/stats_engine.py` | Pearson + Spearman correlation between VLM scores and ground-truth human preference, with significance testing. |
| **HPC Benchmarker** | `src/scale/hpc_benchmarker.py` | Distributed (DDP) VLM interrogation across multiple GPUs/nodes for large-scale evaluation. |

## Pipeline

```
Generated frames --> VLM Interrogator --> perceptual focus heatmap
                            |
                            +--> Alignment Engine --> correlation vs. human judgment
                            |
                            +--> DRL Reward Wrapper --> more-natural motion policy
```

## Results

Running the full harness (`python main_research_run.py`) produces:

- `results/heatmaps/vlm_perceptual_focus.png` — where the critic attends
- `results/sensitivity_curve.png` — reward sensitivity sweep
- Human-alignment report (see `execution_log.txt`): statistically significant
  rank correlation between VLM scores and human preference (Spearman rho, p < 0.05)
- DRL reward signal verified end-to-end

## Run

```bash
pip install -r requirements.txt

# Full system execution + visualization
python main_research_run.py

# Tests
python tests/test_research_modules.py

# Large-scale distributed run (multi-GPU)
bash scripts/run_triton_job.sh
```

## Tech Stack

PyTorch · Gymnasium · SciPy · OpenCV · Kornia · PyTorch Distributed (DDP)
