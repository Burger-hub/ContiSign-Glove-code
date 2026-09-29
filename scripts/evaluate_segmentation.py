"""Greedy one-to-one IoU matching, precision, recall and F1."""
import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.preprocessing import load_recording
from src.segmentation import greedy_matches, mask_to_segments, predict_mask_sde


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/segmentation.yaml")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    paths = (sorted(p for p in args.input.glob("*.csv") if p.name != "annotations.csv")
             if args.input.is_dir() else [args.input])
    tp = n_pred = n_ref = 0
    for path in paths:
        item = load_recording(path, require_mask=True)
        pred_mask, _ = predict_mask_sde(item, config)
        pred, ref = mask_to_segments(pred_mask), mask_to_segments(item.manual_mask)
        tp += len(greedy_matches(pred, ref, float(config["iou_threshold"])))
        n_pred += len(pred)
        n_ref += len(ref)
    precision = tp / n_pred if n_pred else 0.0
    recall = tp / n_ref if n_ref else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    print(json.dumps({"files": len(paths), "tp": tp,
                      "fp": n_pred - tp, "fn": n_ref - tp,
                      "precision": precision, "recall": recall, "f1": f1}, indent=2))


if __name__ == "__main__":
    main()
