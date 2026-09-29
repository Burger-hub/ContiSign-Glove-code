"""Frozen three-scale independent-model MSTV inference."""
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .model import SE_BiGRU2
from .preprocessing import resample_segment, segment_array

GESTURE_LABELS = [
    "我", "你", "谢谢", "大家", "好", "喜欢", "对不起", "要", "经常", "知道",
    "不", "有", "的", "吃", "很", "汉族", "问题", "漂亮", "快", "去",
    "是", "想", "晚上", "来", "妈妈", "看", "先生", "舒服", "发烧", "能",
    "电话", "参观", "走", "希望", "天气", "晴天", "翻译", "灰心", "热", "阴天",
    "扇子", "活泼", "再", "兴趣", "也", "果脯", "现在", "护士", "裁判", "顺利",
]


def load_models(checkpoint_dir, device, config):
    models = {}
    for scale in config["scales"]:
        path = Path(checkpoint_dir) / f"se_bigru_L{scale}.pt"
        state = torch.load(path, map_location=device, weights_only=True)
        if not isinstance(state, dict) or not all(torch.is_tensor(v) for v in state.values()):
            raise ValueError(f"{path.name}: expected a pure tensor state_dict")
        model = SE_BiGRU2(input_size=int(config["input_channels"]),
                          gesture_num=int(config["classes"]),
                          reduction=int(config["se_reduction"]))
        model.load_state_dict(state)
        models[int(scale)] = model.to(device).eval()
    return models


def predict_segment(features, segment, models, device, padding=5):
    raw_segment = segment_array(features, segment, padding)
    per_scale_idx, per_scale_conf = {}, {}
    with torch.no_grad():
        for scale, model in models.items():
            arr = resample_segment(raw_segment, scale)
            probs = F.softmax(model(torch.from_numpy(arr).unsqueeze(0).to(device)), dim=1).cpu().numpy()[0]
            pred = int(np.argmax(probs))
            per_scale_idx[scale] = pred
            per_scale_conf[scale] = float(probs[pred])
    preds = list(per_scale_idx.values())
    unique, counts = np.unique(preds, return_counts=True)
    if int(counts.max()) >= 2:
        final_idx = int(unique[counts.argmax()])
        final_conf = max(per_scale_conf[s] for s, pred in per_scale_idx.items() if pred == final_idx)
    else:
        # dict insertion order is [200, 250, 300], preserving first-scale tie-break.
        best_scale = max(per_scale_conf, key=per_scale_conf.get)
        final_idx = per_scale_idx[best_scale]
        final_conf = per_scale_conf[best_scale]
    return {
        "class_index": final_idx, "gloss": GESTURE_LABELS[final_idx], "confidence": final_conf,
        "per_scale_gloss": {s: GESTURE_LABELS[i] for s, i in per_scale_idx.items()},
        "per_scale_confidence": per_scale_conf,
    }
