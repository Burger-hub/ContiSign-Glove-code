"""Causal SDE adaptive-hysteresis segmentation."""
import numpy as np
import pandas as pd
from scipy.signal import butter

from .preprocessing import apply_lfilter


def calculate_sde(acc):
    energy = np.zeros(acc.shape[0], dtype=np.float64)
    diff = np.diff(acc, axis=0)
    energy[1:] = np.sum(diff * diff, axis=1)
    return energy


def causal_rolling_max(values, window):
    values = np.asarray(values, dtype=np.float64)
    window = max(1, int(window))
    out = np.empty(len(values), dtype=np.float64)
    queue = []
    for idx, value in enumerate(values):
        while queue and queue[0] <= idx - window:
            queue.pop(0)
        while queue and values[queue[-1]] <= value:
            queue.pop()
        queue.append(idx)
        out[idx] = values[queue[0]]
    return out


def mask_to_segments(mask):
    mask = np.asarray(mask).astype(int)
    diff = np.diff(np.concatenate(([0], mask, [0])))
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0] - 1
    return list(zip(starts.tolist(), ends.tolist()))


def segments_to_mask(segments, length):
    mask = np.zeros(length, dtype=int)
    for start, end in segments:
        start = max(0, int(start))
        end = min(length - 1, int(end))
        if end >= start:
            mask[start:end + 1] = 1
    return mask


def merge_small_gaps(mask, max_gap_ms, fs=100):
    if max_gap_ms <= 0:
        return mask.astype(int)
    max_gap = max(1, int(round(max_gap_ms / 1000.0 * fs)))
    segments = mask_to_segments(mask)
    if not segments:
        return mask.astype(int)
    merged = [segments[0]]
    for start, end in segments[1:]:
        prev_start, prev_end = merged[-1]
        if start - prev_end - 1 <= max_gap:
            merged[-1] = (prev_start, end)
        else:
            merged.append((start, end))
    return segments_to_mask(merged, len(mask))


def remove_short_segments(mask, min_duration_ms, fs=100):
    if min_duration_ms <= 0:
        return mask.astype(int)
    min_len = max(1, int(round(min_duration_ms / 1000.0 * fs)))
    segments = [(s, e) for s, e in mask_to_segments(mask) if e - s + 1 >= min_len]
    return segments_to_mask(segments, len(mask))


def postprocess_mask(mask, min_duration_ms, merge_gap_ms, fs=100):
    out = merge_small_gaps(mask.astype(int), merge_gap_ms, fs)
    out = remove_short_segments(out, min_duration_ms, fs)
    return out.astype(int)


def predict_mask_sde(recording, config):
    b, a = butter(int(config["filter_order"]), config["filter_band"], "bandpass")
    filtered = recording.raw_acc.astype(np.float64).copy()
    for col_idx in range(filtered.shape[1]):
        filtered[:, col_idx] = apply_lfilter(filtered[:, col_idx], b, a)
    energy = pd.Series(calculate_sde(filtered)).ewm(alpha=float(config["ewma_alpha"])).mean().values
    envelope = causal_rolling_max(energy, int(config["dyn_window"]))
    high = np.maximum(envelope * float(config["k_high"]), float(config["floor_high"]))
    low = np.maximum(envelope * float(config["k_low"]), float(config["floor_low"]))
    mask = np.zeros(len(energy), dtype=int)
    idx = 0
    above_high = energy > high
    below_low = energy < low
    while idx < len(energy):
        starts = np.flatnonzero(above_high[idx:])
        if len(starts) == 0:
            break
        start = idx + int(starts[0])
        stops = np.flatnonzero(below_low[start:])
        if len(stops) == 0:
            mask[start:] = 1
            break
        stop = start + int(stops[0])
        if stop > start:
            mask[start:stop] = 1
        idx = stop + 1
    mask = postprocess_mask(mask, int(config["min_duration_ms"]),
                            int(config["merge_gap_ms"]), int(config["sampling_hz"]))
    return mask, energy


def segment_iou(a, b):
    inter = max(0, min(a[1], b[1]) - max(a[0], b[0]) + 1)
    if inter <= 0:
        return 0.0
    len_a = a[1] - a[0] + 1
    len_b = b[1] - b[0] + 1
    return inter / (len_a + len_b - inter)


def greedy_matches(pred_segments, gt_segments, threshold=0.5):
    candidates = []
    for pi, pred in enumerate(pred_segments):
        for gi, gt in enumerate(gt_segments):
            iou = segment_iou(pred, gt)
            if iou > threshold:
                candidates.append((iou, pi, gi))
    candidates.sort(reverse=True, key=lambda x: x[0])
    used_pred, used_gt, matches = set(), set(), []
    for iou, pi, gi in candidates:
        if pi in used_pred or gi in used_gt:
            continue
        used_pred.add(pi)
        used_gt.add(gi)
        matches.append((pi, gi, iou))
    return matches
