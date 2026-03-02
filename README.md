# Sprint-Aware Multimodal Transformer (SAMT) — Replication Package

Replication package for software-development workload forecasting using
multimodal data from GitHub repositories.

## Overview

This repository provides the code and data manifest needed to reproduce the
experiments described in the accompanying paper.  The pipeline has three stages:

1. **Mining** – Collect commit-level data (messages, code metrics, timestamps)
   from public GitHub repositories.
2. **Pre-processing** – Build windowed multimodal sequences and cache CodeBERT
   embeddings.
3. **Training & Evaluation** – Train SAMT and baseline models (LSTM, Standard
   Transformer, Naive Persistence, SMA-3) and evaluate on a within-repo
   temporal split.

## Repository structure

```
├── run_forecast.py          # Main training + evaluation script (HPC-ready)
├── run_mining.py            # Entry point for the data-mining pipeline
├── mining_strategy.py       # GitHub API search strategy
├── dataset_manifest.json    # Cryptographic manifest (repo URLs + commit hashes)
├── environment.yml          # Conda environment specification
├── src/
│   ├── models/
│   │   └── model.py         # SAMT, TWA, baselines (modular version)
│   ├── miners/
│   │   └── github_miner.py  # Per-repo commit extraction via PyDriller
│   └── dataset.py           # Multimodal dataset loader
```

## Quick start

### 1. Environment

```bash
conda env create -f environment.yml
conda activate pmai_env
```

### 2. Data mining

```bash
# Mine repositories listed in github_repos.jsonl
python run_mining.py --repo_list github_repos.jsonl --workers 8

# Or mine a fresh set via the GitHub API
python mining_strategy.py --token <GITHUB_TOKEN>
```

### 3. Training and evaluation

```bash
# Requires a pre-processed cached_data_verified.pkl (or cached_data_cleaned.pkl)
# produced by the full pipeline.
python run_forecast.py
```

Results are written to `forecast_results_v6.json`.

## Configuration

Key hyper-parameters are defined at the top of `run_forecast.py`:

| Parameter   | Value | Description                              |
|-------------|-------|------------------------------------------|
| `D_MODEL`   | 256   | Hidden dimension                         |
| `N_HEAD`    | 4     | Attention heads                          |
| `W_SIZE`    | 14    | TWA local-window size (sprints)          |
| `STRIDE`    | 4     | Sparse global-anchor stride              |
| `EPOCHS`    | 150   | Maximum training epochs                  |
| `PATIENCE`  | 25    | Early-stopping patience                  |
| `MIN_STD`   | 0.5   | Minimum per-repo std for Z-scoring       |
| `Z_CLIP`    | 10.0  | Z-score clipping bound                   |

## Dataset manifest

`dataset_manifest.json` contains the SHA-256 fingerprint and clone URL for
every repository used in the experiments, enabling exact data reconstruction.

## Hardware

Experiments were run on an HPC cluster node with one NVIDIA A100 (40 GB).
Training all three deep models takes approximately 2–3 hours.

## License

MIT
