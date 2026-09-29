"""SE-BiGRU training entry point for explicitly supplied isolated CSV manifests."""
import argparse
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.model import SE_BiGRU2
from src.preprocessing import load_recording, resample_segment


class IsolatedDataset(Dataset):
    def __init__(self, manifest, scale):
        self.samples = []
        with Path(manifest).open(newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                item = load_recording(Path(manifest).parent / row["file"])
                array = resample_segment(item.model_features, scale)
                self.samples.append((torch.from_numpy(array), int(row["class_index"])))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.samples[index]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/recognition.yaml")
    parser.add_argument("--scale", type=int, required=True)
    parser.add_argument("--train-manifest", type=Path)
    parser.add_argument("--val-manifest", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.scale not in config["scales"]:
        parser.error("scale must be one of the frozen three scales")
    if args.dry_run:
        hp = config["training"]
        model = SE_BiGRU2(int(config["input_channels"]), int(config["classes"]),
                          int(config["se_reduction"]))
        optimizer = torch.optim.Adam(model.parameters(), lr=float(hp["learning_rate"]),
                                     weight_decay=float(hp["weight_decay"]))
        criterion = torch.nn.CrossEntropyLoss()
        print(json.dumps({"status": "configuration validated; training not started",
                          "scale": args.scale, "model_instantiated": isinstance(model, SE_BiGRU2),
                          "optimizer_instantiated": isinstance(optimizer, torch.optim.Adam),
                          "loss_instantiated": isinstance(criterion, torch.nn.CrossEntropyLoss),
                          "training": hp}, indent=2))
        return
    if not args.train_manifest or not args.val_manifest or not args.output:
        parser.error("training requires --train-manifest, --val-manifest and --output")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    train = IsolatedDataset(args.train_manifest, args.scale)
    val = IsolatedDataset(args.val_manifest, args.scale)
    if len(train) < 2 or not val:
        parser.error("at least 2 training and 1 validation samples required")
    hp = config["training"]
    train_loader = DataLoader(train, batch_size=int(hp["batch_size"]), shuffle=True, num_workers=0)
    val_loader = DataLoader(val, batch_size=int(hp["batch_size"]), shuffle=False, num_workers=0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SE_BiGRU2(int(config["input_channels"]), int(config["classes"]),
                      int(config["se_reduction"])).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(hp["learning_rate"]),
                                 weight_decay=float(hp["weight_decay"]))
    criterion = torch.nn.CrossEntropyLoss()
    best_accuracy = 0.0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    for epoch in range(int(hp["epochs"])):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y.long())
            loss.backward()
            optimizer.step()
        model.eval()
        correct = total = 0
        with torch.no_grad():
            for x, y in val_loader:
                prediction = model(x.to(device)).argmax(dim=1).cpu()
                correct += int((prediction == y).sum())
                total += len(y)
        accuracy = correct / total
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"epoch={epoch + 1} val_accuracy={accuracy:.6f}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, args.output)
    print(json.dumps({"best_validation_accuracy": best_accuracy, "checkpoint": str(args.output)}))


if __name__ == "__main__":
    main()
