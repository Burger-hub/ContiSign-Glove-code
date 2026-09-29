"""Formal replay preprocessing, column mapping and temporal resampling."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from scipy.signal import butter, lfilter, lfilter_zi

RAW_TO_MODEL = {
    "feat1": "Data0", "feat2": "Data1", "feat3": "Data2", "feat4": "Data3", "feat5": "Data4",
    "feat_ang1": "Data6", "feat_ang2": "Data7", "feat_ang3": "Data8",
    "feat_gyro1": "Data9", "feat_gyro2": "Data10", "feat_gyro3": "Data11",
    "feat_acc6": "Data12", "feat_acc7": "Data13", "feat_acc8": "Data14",
}
MODEL_FEATURE_COLS = list(RAW_TO_MODEL)
TENG_MAX = np.array([606600, 1071848, 537432, 482578, 715125], dtype=np.float64)
TENG_MIN = np.array([-495342, -678796, -442232, -347210, -485048], dtype=np.float64)


@dataclass
class Recording:
    timestamps_ms: np.ndarray
    model_features: np.ndarray
    raw_acc: np.ndarray
    manual_mask: np.ndarray | None


def apply_lfilter(values, b, a):
    values = np.asarray(values, dtype=np.float64)
    if len(values) == 0:
        return values
    zi = lfilter_zi(b, a) * values[0]
    filtered, _ = lfilter(b, a, values, zi=zi)
    return filtered


def preprocess_for_model(raw_features):
    out = pd.DataFrame(index=raw_features.index)
    b_bp, a_bp = butter(2, [0.005, 0.08], "bandpass")
    b_low, a_low = butter(1, 0.2, "lowpass")
    for idx, col in enumerate(MODEL_FEATURE_COLS[:5]):
        normalized = (raw_features[col].to_numpy(dtype=np.float64) - TENG_MIN[idx]) / (TENG_MAX[idx] - TENG_MIN[idx])
        out[col] = apply_lfilter(normalized, b_bp, a_bp)
    for col in MODEL_FEATURE_COLS[5:8]:
        angles = raw_features[col].to_numpy(dtype=np.float64)
        out[col] = apply_lfilter(np.rad2deg(np.unwrap(np.deg2rad(angles))), b_bp, a_bp)
    for col in MODEL_FEATURE_COLS[8:]:
        out[col] = apply_lfilter(raw_features[col].to_numpy(dtype=np.float64), b_low, a_low)
    return out.loc[:, MODEL_FEATURE_COLS].to_numpy(dtype=np.float32)


def load_recording(path, require_mask=False):
    path = Path(path)
    df = pd.read_csv(path)
    missing = [col for col in RAW_TO_MODEL.values() if col not in df.columns]
    if missing:
        raise ValueError(f"{path.name}: missing feature columns {missing}")
    time_col = "DeviceTimestamp" if "DeviceTimestamp" in df else "Timestamp"
    if time_col not in df:
        raise ValueError(f"{path.name}: missing timestamp")
    if require_mask and "ManualMask" not in df:
        raise ValueError(f"{path.name}: missing ManualMask")
    cols = [time_col, *RAW_TO_MODEL.values()]
    if "ManualMask" in df:
        cols.append("ManualMask")
    numeric = df.loc[:, cols].apply(pd.to_numeric, errors="coerce")
    valid = numeric[time_col].notna()
    for col in RAW_TO_MODEL.values():
        valid &= numeric[col].notna()
    numeric = numeric.loc[valid].reset_index(drop=True)
    if numeric.empty:
        raise ValueError(f"{path.name}: no valid numeric rows")
    raw_features = pd.DataFrame({feat: numeric[src] for feat, src in RAW_TO_MODEL.items()})
    mask = None
    if "ManualMask" in numeric:
        mask = (numeric["ManualMask"].fillna(0).to_numpy(dtype=int) > 0).astype(int)
    return Recording(
        numeric[time_col].to_numpy(dtype=np.float64),
        preprocess_for_model(raw_features),
        numeric.loc[:, ["Data12", "Data13", "Data14"]].to_numpy(dtype=np.float64),
        mask,
    )


def resample_segment(segment, fixed_length):
    if segment.shape[0] == fixed_length:
        return segment.astype(np.float32)
    if segment.shape[0] <= 1 or np.all(segment == segment[0]):
        return np.tile(segment[0], (fixed_length, 1)).astype(np.float32)
    x_old = np.linspace(0.0, 1.0, num=segment.shape[0])
    x_new = np.linspace(0.0, 1.0, num=fixed_length)
    f = interp1d(x_old, segment, axis=0, kind="linear", fill_value="extrapolate")
    return f(x_new).astype(np.float32)


def segment_array(features, segment, padding=5):
    start, end = segment
    return features[max(0, int(start) - padding):min(len(features) - 1, int(end) + padding) + 1]
