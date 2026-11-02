"""ContiSign-Glove sensor-to-gloss pipeline with optional local sentence reconstruction."""
import argparse
import json
import sys
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.llm_reconstruction import reconstruct
from src.mstv import load_models, predict_segment
from src.preprocessing import load_recording
from src.segmentation import mask_to_segments, predict_mask_sde


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--skip-llm", action="store_true")
    parser.add_argument("--llm-model-path", type=Path)
    args = parser.parse_args()
    seg_config = yaml.safe_load((ROOT / "configs/segmentation.yaml").read_text(encoding="utf-8"))
    rec_config = yaml.safe_load((ROOT / "configs/recognition.yaml").read_text(encoding="utf-8"))
    recording = load_recording(args.input)
    mask, _ = predict_mask_sde(recording, seg_config)
    segments = mask_to_segments(mask)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = load_models(ROOT / "checkpoints", device, rec_config)
    predictions = [predict_segment(recording.model_features, segment, models, device,
                                   int(rec_config["segment_padding_frames"])) for segment in segments]
    result = {"input_frames": len(recording.raw_acc),
              "segments": [{"start": s, "end": e, **pred} for (s, e), pred in zip(segments, predictions)],
              "predicted_gloss_sequence": [p["gloss"] for p in predictions]}
    if not args.skip_llm:
        llm_config = yaml.safe_load((ROOT / "configs/llm.yaml").read_text(encoding="utf-8"))
        result["sentence"] = reconstruct(result["predicted_gloss_sequence"], llm_config,
                                          str(args.llm_model_path) if args.llm_model_path else None)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
