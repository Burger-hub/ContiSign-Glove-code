"""Checkpoint inference on tiny labelled isolated-sample manifest."""
import argparse
import csv
import json
import sys
from pathlib import Path

import torch
import yaml
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.mstv import load_models, predict_segment
from src.preprocessing import load_recording


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    config = yaml.safe_load((ROOT / "configs/recognition.yaml").read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = load_models(ROOT / "checkpoints", device, config)
    truth, pred = [], []
    with args.manifest.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            item = load_recording(args.manifest.parent / row["file"])
            result = predict_segment(item.model_features, (0, len(item.model_features) - 1), models,
                                     device, padding=0)
            truth.append(int(row["class_index"]))
            pred.append(result["class_index"])
    print(json.dumps({"samples": len(truth), "correct": sum(a == b for a, b in zip(truth, pred)),
                      "accuracy": sum(a == b for a, b in zip(truth, pred)) / len(truth),
                      "macro_f1": f1_score(truth, pred, average="macro", zero_division=0),
                      "true_class_indices": truth, "predicted_class_indices": pred}, indent=2))


if __name__ == "__main__":
    main()
