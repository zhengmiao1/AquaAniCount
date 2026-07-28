# FCCL Fish Counting 🐟

Unified fish-counting research workspace with multiple pipelines:
- CountGD-based counting (text-only / few-shot exemplars / adaptive variants)
- Qwen-VL based counting and adapter tuning
- Gemini-based counting
- Common evaluation and diagnostics tools

This repository is organized for fast experimentation on IOCfish5K/FCCL-style datasets and stores run outputs under `outputs/`.

---

## Overview

Main workflows in this project:

1. **CountGD pipeline**: run fish counting with CountGD checkpoints and optional exemplar boxes.
2. **Qwen pipeline**: run vision-language counting with Qwen2.5-VL and optional adapter training.
3. **Gemini pipeline**: run API-based counting with Google Gemini models.
4. **Evaluation**: compute MAE/RMSE/MeanAccuracy from prediction CSV files and XML annotations.

---

## Project Structure 📁

```text
fccl_fish_count/
  scripts/                # training/inference entry scripts
  tools/                  # evaluation, diagnostics, plotting, data utilities
  utils/                  # shared helpers (tiling, prompt tuning, adapters, etc.)
  data/                   # local datasets (e.g. IOCfish5k, fccl_fish_data)
  outputs/                # experiment outputs (csv/log/plots)
  CountGD/                # upstream CountGD codebase (model + configs)
  IOC/                    # additional model/data components
  experiments.sh          # historical experiment command log
```

---

## Quick Start ⚡

### 1) Environment

Recommended:
- Python 3.9+
- CUDA-enabled PyTorch (for local model inference/training)

Install CountGD dependencies:

```bash
cd CountGD
pip install -r requirements.txt
cd models/GroundingDINO/ops
python setup.py build install
cd ../../..
```

For Gemini pipeline:

```bash
pip install -U google-genai pandas tqdm python-dotenv
```

### 2) Dataset layout

Most scripts expect:

```text
data/IOCfish5k/
  images/
  annotations/
  train_id.txt
  val_id.txt
  test_id.txt
```

For `data/fccl_fish_data`, see `data/fccl_fish_data/README.md`.

---

## Run Pipelines 🚀

### A) CountGD few-shot / text-only

Run from project root (uses `scripts/countgd_iocfish5k_fewshot.py`):

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/countgd_iocfish5k_fewshot.py \
  --dataset_root data/IOCfish5k \
  --split_file test_id.txt \
  --prompt fish \
  --countgd_config CountGD/config/cfg_fsc147_vit_b.py \
  --countgd_ckpt CountGD/checkpoints/checkpoint_fsc147_best.pth \
  --out_dir outputs \
  --limit 10
```

If you have exemplar index JSON, add:
- `--exemplar_index <path/to/exemplars_index.json>`
- `--k 1` (or other K-shot)

### B) Qwen counting

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/qwen_fish_counting.py \
  --dataset_root data/IOCfish5k \
  --split_file test_id.txt \
  --model Qwen/Qwen2.5-VL-7B-Instruct \
  --out_dir outputs \
  --limit 10
```

### C) Gemini counting

Set API key first:

```bash
export GEMINI_API_KEY="your_api_key"
```

Then run:

```bash
python scripts/gemini_fish_counting.py \
  --data_root data/IOCfish5k \
  --split test \
  --model gemini-1.5-pro \
  --out_dir outputs \
  --limit 10
```

---

## Evaluate Results 📊

Use `tools/calculate_metrics_IOCfish5k.py` on a prediction CSV that contains at least `image` and `llm_count` columns:

```bash
python tools/calculate_metrics_IOCfish5k.py \
  --xml_folder data/IOCfish5k/annotations \
  --csv_path outputs/<your_run_dir>/<your_results>.csv
```

Outputs are saved into the same folder as the CSV:
- `per_image_metrics.csv`
- `metrics_summary.txt`

---

## Notes

- Many commands used during experiments are recorded in `experiments.sh`.
- This repo contains multiple evolving scripts; prefer the commands above as clean starting points.
- Large datasets, checkpoints, and outputs are intentionally excluded from version control.

---

## Acknowledgement

The CountGD workflow in this repository builds on the upstream CountGD project in `CountGD/`.

---

## Results Visualization

Results from CountGD with Swin backbone LoRA fine-tuning across fish counting datasets. All models use the same CountGD architecture (GroundingDINO ViT-B backbone) with dataset-specific adaptation via soft prompt tuning and/or LoRA fine-tuning of the Swin vision encoder.

### Quantitative Summary

| Dataset | Scene Type | Best MAE | Best F1 | Method |
|---|---|---|---|---|
| IOCfish5k | Wild underwater | 18.74 | 86.0% | Swin-only LoRA (RunB) |
| FCCL Fish Tanks | Aquarium tanks (dense) | 71.92 | 76.9% | LoRA Vision Encoder, K=10 |
| FCCL Fish Bucket | Container (moderate) | — | — | Soft Prompt + LoRA |
<!--
| MFT25 | Video frames (sparse) | 1.40 | 90.5% | Prompt Tune / LoRA, K=0 |
-->

---

### IOCfish5k

Wild underwater scenes with highly variable fish density (0–1000+ fish per image). The model is fine-tuned with Swin backbone LoRA (stages 2–3) using count regression loss, achieving **MAE = 18.74** and **F1 = 86.0%** on the 2000-image test set.

**Prediction vs. Ground Truth (test set, n=2000):**

<img src="assets/figures/iocfish5k_pred_vs_gt.png" width="220"/>

**Sample detection panels:**

| | |
|:---|:---|
| Sparse scene | <img src="assets/figures/iocfish5k_panel_sparse.png" width="640"/> |
| Dense school | <img src="assets/figures/iocfish5k_panel_dense.png" width="640"/> |

---

### FCCL Fish Tanks

Aquarium tank footage with extreme fish density (~800–1100 fish per image). The 900-query limit of GroundingDINO is a fundamental bottleneck; adaptive tiling is applied. Models are evaluated under a few-shot sweep (K = 0–10 exemplars, 3 random seeds).

**Few-shot sweep — MAE / F1 / Precision / Recall across methods and K:**

<img src="assets/figures/tanks_fewshot_combined.png" width="700"/>

**Sample detection panel:**

<img src="assets/figures/tanks_panel.png" width="700"/>

---

### FCCL Fish Bucket

Container/bucket footage with moderate fish density. Soft prompt tuning + LoRA decoder fine-tuning on the small training set (5 images online training).

**Prediction vs. Ground Truth:**

<img src="assets/figures/bucket_pred_vs_gt.png" width="220"/>

**Sample detection panel:**

<img src="assets/figures/bucket_panel.png" width="700"/>

---

<!--
### MFT25

MOT-format video dataset with relatively sparse fish scenes. Models trained on IOCfish5k or fccl_fish_tanks transfer near-perfectly at K=0, achieving **MAE = 1.40** and **F1 = 90.5%** with no target-domain training.

**Few-shot sweep across methods and K:**

<img src="docs/figures/mft25_fewshot_combined.png" width="700"/>

**Sample detection panels:**

| | |
|:---|:---|
| BT-003 (frame 1) | <img src="docs/figures/mft25_panel_bt003_1.png" width="640"/> |
| BT-003 (frame 2) | <img src="docs/figures/mft25_panel_bt003_2.png" width="640"/> |
| MSK-002 (frame 1) | <img src="docs/figures/mft25_panel_msk002_1.png" width="640"/> |
| MSK-002 (frame 2) | <img src="docs/figures/mft25_panel_msk002_2.png" width="640"/> |
| SN-001 | <img src="docs/figures/mft25_panel_sn001_1.png" width="640"/> |
-->
