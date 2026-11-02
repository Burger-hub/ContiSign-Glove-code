# ContiSign-Glove: Code Release

## 1. Overview

ContiSign-Glove supports continuous sign language decoding with adaptive segmentation and local sentence reconstruction. This release contains 14-channel triboelectric–inertial preprocessing, SDE-based adaptive hysteresis segmentation, 50-class SE-BiGRU recognition, fixed three-scale MSTV, and optional local Qwen2.5-3B-Instruct gloss-to-text reconstruction. Segmentation and recognition evaluation scripts are included. The small example dataset is for functional verification only.

## 2. Repository Structure

- `configs/`: segmentation, recognition, and language-model settings.
- `src/`: core preprocessing, segmentation, model, MSTV, and text-reconstruction code.
- `scripts/`: demo, evaluation, and recognition-training entry points.
- `checkpoints/`: independent SE-BiGRU weights for 200, 250, and 300 frames.
- `example_data/`: anonymized sensor examples and annotations.

## 3. Installation

Use Python 3.10 or newer with a compatible PyTorch installation. From this directory, install the listed dependencies:

```bash
pip install -r requirements.txt
```

## 4. Quick Start

This runs preprocessing, SDE segmentation, temporal resampling to 200/250/300 frames, three checkpoint inferences, and MSTV gloss prediction without requiring Qwen weights:

```bash
python scripts/demo_pipeline.py --input example_data/continuous/continuous_001.csv --skip-llm
```

## 5. Segmentation Evaluation

```bash
python scripts/evaluate_segmentation.py --input example_data/continuous --config configs/segmentation.yaml
```

Predicted and reference segments are matched one-to-one using an IoU criterion of IoU > 0.5. The script reports precision, recall, F1, and the underlying TP/FP/FN counts.

## 6. Recognition Evaluation

```bash
python scripts/evaluate_recognition.py --manifest example_data/isolated/labels.csv
```

This loads all three checkpoints and reports MSTV accuracy and macro-F1 on the example samples.

## 7. Recognition Training

The training entry point is `scripts/train_recognizer.py`; its settings are in `configs/recognition.yaml`. The following validates the model, optimizer, loss, and configuration without training:

```bash
python scripts/train_recognizer.py --config configs/recognition.yaml --scale 200 --dry-run
```

The included example data are intended for functional verification rather than full model retraining.

## 8. Local Sentence Reconstruction Setup

The model is `Qwen/Qwen2.5-3B-Instruct`. Its weights are not redistributed; obtain them from the official provider. The prompt and output processing are in `src/llm_reconstruction.py`, and deterministic decoding with a maximum of 40 new tokens is specified in `configs/llm.yaml`. The demo accepts `--llm-model-path` for a local model directory when `--skip-llm` is omitted.

## 9. Example Data

The included example data are a small anonymized subset provided solely for functional verification of the released pipeline. They are not intended to reproduce the complete quantitative results reported in the manuscript.

## 10. Double-Blind Review

This repository has been prepared for double-blind peer review. Author names, affiliations, institutional paths, and other identifying information have been removed.
