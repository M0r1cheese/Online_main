# utils.py
# -*- coding: utf-8 -*-
"""
SEED utils (DE 1-sec windows for RNN/CNN)

目的:
- 生EEG (45, 62, L) から、baseline(先頭3秒)を差し引いた刺激区間を 1秒窓に分割
- 各1秒窓を DE 特徴（band別）に変換し、(trials, W, F) を返す
- 学習・評価の「粒度」を明示的に分ける:
    (A) trial-wise : (V, W, F) と y_trial=(V,)
    (B) window-wise: (V*W, F) と y_win=(V*W,)
  ※ CNN+GRL の評価対象に合わせるなら (B) が基本

基本出力(DE):
  windows_3d: (trials, W, F)   # F = channels * n_bands
  labels_2d : (trials, W)      # trial label を W 回繰り返し

注意:
- DEは1秒窓内の統計量なので、その1秒内の時間波形形状は保持しない
- 事前学習で「trialの時系列」を学ぶ場合は (B, T=W, F) をRNNへ入れればOK
- holdoutを「1秒窓単位」で計算する場合は window-wise に flatten して (B, 1, F) として入れればOK
"""

import os
import math
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn import preprocessing
from scipy.signal import lfilter, butter

# =========================
# SEED 用の定数
# =========================
SEED_NUM_SUBJECTS = 15
SEED_NUM_TRIALS = 45          # 3セッション × 15トライアル
SEED_NUM_CHANNELS = 62

SEED_FS = 128                 # 128 Hz
SEED_WINDOW_SEC = 1
SEED_WINDOW_SIZE = SEED_FS * SEED_WINDOW_SEC  # 1秒 = 128サンプル

SEED_BASELINE_SEC = 3
SEED_BASELINE_SIZE = SEED_FS * SEED_BASELINE_SEC  # 3秒 = 384サンプル


# =========================
# 共通ユーティリティ
# =========================
def butter_bandpass(lowcut, highcut, fs, order=3):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype="band")
    return b, a


def butter_bandpass_filter(data, lowcut, highcut, fs, order=3):
    b, a = butter_bandpass(lowcut, highcut, fs, order=order)
    y = lfilter(b, a, data)
    return y


def compute_DE(signal, eps=1e-8):
    """
    Differential Entropy of (approximately) Gaussian signal:
      0.5 * ln( 2*pi*e*var )
    """
    variance = np.var(signal, ddof=1)
    if variance <= 0 or not np.isfinite(variance):
        variance = eps
    return 0.5 * math.log(2 * math.pi * math.e * variance)


def normalize(data):
    """
    各サンプル（行）ごとに標準化（平均0, 分散1）。axis=1。
    ※これは 2D (N, F) 前提
    """
    data = preprocessing.scale(data, axis=1, with_mean=True, with_std=True, copy=True)
    return data


def select_balanced_label(label, limit, selected_label=None):
    category = set(label)
    count_dict = {c: 0 for c in category}

    idx_list = []
    for idx in range(len(label)):
        if count_dict[label[idx]] < limit:
            if selected_label is not None:
                if idx not in selected_label:
                    idx_list.append(idx)
                    count_dict[label[idx]] += 1
            else:
                idx_list.append(idx)
                count_dict[label[idx]] += 1
    return idx_list


class MetaDataset(Dataset):
    """
    data:
      - (N, F) or (N, T, F) どちらでもOK（__getitem__は先頭次元だけ切る）
    label:
      - (N,)
    """
    def __init__(self, data, label):
        super().__init__()
        self.data = data
        self.label = label

    def __getitem__(self, item):
        return self.data[item], self.label[item]

    def __len__(self):
        return len(self.label)


def batch_filter_softmax(probs, threshold):
    return probs > threshold


def shuffle_data(video_data, video_label):
    """
    先頭次元でシャッフル（numpy / torch 両対応）
    video_data: (N, ...) 何次元でもOK
    video_label: (N,)
    """
    if isinstance(video_label, torch.Tensor):
        N = int(video_label.shape[0])
        perm = torch.randperm(N)
        return video_data[perm], video_label[perm]

    indexes = np.arange(len(video_label))
    np.random.shuffle(indexes)
    return video_data[indexes], video_label[indexes]


def logistic_tau(k, K0=5, alpha=None):
    if alpha is None:
        alpha = 5.0 / K0
    return 0.6 + 0.3 / (1 + math.exp(alpha * (k - K0)))


# ============================================================
# ★ 重要：粒度統一API（window-wise / trial-wise）
# ============================================================
def trial_labels_from_labels2d(labels_2d):
    """
    labels_2d: (V, W) で、各trialで同じラベルがW回繰り返されている想定。
    戻り値: y_trial (V,)
    """
    y = labels_2d
    if isinstance(y, torch.Tensor):
        y = y.detach().cpu().numpy()
    if y.ndim != 2:
        raise ValueError(f"labels_2d must be 2D (V,W). got shape={y.shape}")
    return y[:, 0].reshape(-1).astype(np.int64)


def flatten_windows_and_labels(windows, labels):
    """
    「1秒=1サンプル(window)」に揃えるために、
    (trial, W, ...) -> (N, ...) へ flatten して返す。

    windows 例:
      - raw: (V, W, 128, 62) -> (V*W, 128, 62)
      - DE : (V, W, F)       -> (V*W, F)
      - 既に window-wise: (N, 128, 62) / (N, F) はそのまま

    labels:
      - (V, W) -> (V*W,)
      - (N,)   -> (N,)
    """
    w = windows
    y = labels

    if isinstance(w, torch.Tensor):
        w = w.detach().cpu().numpy()
    if isinstance(y, torch.Tensor):
        y = y.detach().cpu().numpy()

    # windows
    if w.ndim == 4:  # (V, W, T, C)
        V, Wn, T, C = w.shape
        w2 = w.reshape(V * Wn, T, C)
    elif w.ndim == 3:
        # raw window-wise (N, 128, 62) か、trial-wise feature (V, W, F)
        if w.shape[1] == SEED_WINDOW_SIZE and w.shape[2] == SEED_NUM_CHANNELS:
            w2 = w  # (N, 128, 62)
        else:
            V, Wn, F = w.shape
            w2 = w.reshape(V * Wn, F)  # (N, F)
    elif w.ndim == 2:
        w2 = w  # (N, F)
    else:
        raise ValueError(f"Unsupported windows ndim={w.ndim}, shape={w.shape}")

    # labels
    if y.ndim == 2:
        y2 = y.reshape(-1)
    elif y.ndim == 1:
        y2 = y
    else:
        raise ValueError(f"Unsupported labels ndim={y.ndim}, shape={y.shape}")

    if len(y2) != w2.shape[0]:
        raise ValueError(f"mismatch: windows={w2.shape[0]} labels={len(y2)}")

    return w2, y2


def as_trial_dataset(windows_3d, labels_2d):
    """
    trial-wise 学習用に整形:
      X_trial: (V, W, F)
      y_trial: (V,)
    """
    w = windows_3d
    y2d = labels_2d
    if isinstance(w, torch.Tensor):
        w = w.detach().cpu().numpy()
    if isinstance(y2d, torch.Tensor):
        y2d = y2d.detach().cpu().numpy()

    if w.ndim != 3:
        raise ValueError(f"windows_3d must be 3D (V,W,F). got shape={w.shape}")
    y_trial = trial_labels_from_labels2d(y2d)
    if y_trial.shape[0] != w.shape[0]:
        raise ValueError(f"mismatch: V={w.shape[0]} y_trial={y_trial.shape[0]}")
    return w.astype(np.float32), y_trial.astype(np.int64)


def as_window_dataset(windows_3d, labels_2d):
    """
    window-wise（CNNと同じ評価粒度）:
      X_win: (V*W, F)
      y_win: (V*W,)
    """
    Xw, yw = flatten_windows_and_labels(windows_3d, labels_2d)
    return Xw.astype(np.float32), yw.astype(np.int64)


def construct_valid_db(online_data, online_label, args, mode="window"):
    """
    評価用DataLoaderを作る（raw/DEどちらでもOK）。
    mode:
      - "window": (V,W,*) -> (V*W,*) にflattenして評価（CNN+GRLと同じ）
      - "trial" : (V,W,F) をそのまま使い、yは(V,)で評価（trial単位）
    """
    if mode not in ("window", "trial"):
        raise ValueError(f"mode must be 'window' or 'trial'. got {mode}")

    if mode == "window":
        X, y = flatten_windows_and_labels(online_data, online_label)
    else:
        # trial-wise
        X, y = as_trial_dataset(online_data, online_label)

    X_t = torch.from_numpy(np.asarray(X)).float()
    y_t = torch.from_numpy(np.asarray(y)).long()

    X_t, y_t = shuffle_data(X_t, y_t)

    valid_db = DataLoader(
        MetaDataset(X_t, y_t),
        batch_size=int(args.valid_batchsize),
        shuffle=True,
    )
    return valid_db


# =========================
# ここから SEED 専用処理
# =========================
def _load_seed_subject_raw(subject_id, root_dir):
    data_path = os.path.join(root_dir, f"data_subj{subject_id}.npy")
    label_path = os.path.join(root_dir, f"label_subj{subject_id}.npy")

    if not os.path.exists(data_path) or not os.path.exists(label_path):
        raise FileNotFoundError(
            f"SEED npy not found for subject {subject_id} in {root_dir}"
        )

    data = np.load(data_path)   # (45, 62, L)
    label = np.load(label_path) # (45,)
    return data, label


def decompose_de_seed(
    trial_data,
    trial_labels,
    fs=SEED_FS,
    baseline_size=SEED_BASELINE_SIZE,
    window_size=SEED_WINDOW_SIZE,
    bands=None,
    zscore_over_all_windows=True,
    align="min_truncate",
):
    """
    生EEG -> 1秒窓DE(4band) に変換する。

    trial_data : (trials, channels, L)
    trial_labels: (trials,) in {-1,0,1}

    出力:
      windows_3d: (trials, W, F)   F=channels*len(bands)
      labels_2d : (trials, W)      trial label をW回

    baseline:
      - 各trialの先頭 baseline_size サンプル
      - baselineを bandpass -> 1秒ごとDE -> 平均 を baseline_DE(band) とし
        刺激区間の各1秒DEから baseline_DE を引く
    """
    if bands is None:
        bands = [
            (4, 8),    # theta
            (8, 14),   # alpha
            (14, 31),  # beta
            (31, 45),  # gamma
        ]

    trials, channels, L = trial_data.shape

    if L <= baseline_size + window_size:
        raise ValueError(
            f"trial length {L} is not enough for baseline_size={baseline_size} and window_size={window_size}"
        )

    # trialごとに窓数が違う可能性 → 最小に合わせる
    win_counts = []
    for tr in range(trials):
        stim_len = trial_data[tr].shape[-1] - baseline_size
        win_counts.append(int(stim_len // window_size))

    if min(win_counts) <= 0:
        raise ValueError(f"Stimuli part too short. win_counts(min)={min(win_counts)}")

    if align == "min_truncate":
        W = int(min(win_counts))
    elif align == "each":
        raise ValueError("align='each' is not supported because it makes ragged arrays.")
    else:
        raise ValueError(f"Unknown align={align}")

    n_bands = len(bands)
    feat_dim = channels * n_bands
    windows = np.zeros((trials, W, feat_dim), dtype=np.float32)

    # baselineは 3秒=384 → 1秒窓が baseline_size//window_size 個（通常3）
    n_base_win = int(baseline_size // window_size)
    if n_base_win <= 0:
        raise ValueError(f"baseline_size={baseline_size} too small for window_size={window_size}")

    for tr in range(trials):
        for ch in range(channels):
            sig_full = trial_data[tr, ch, :]

            # baseline (先頭3秒)
            base_sig = sig_full[:baseline_size]
            base_band = [
                butter_bandpass_filter(base_sig, low, high, fs, order=3)
                for (low, high) in bands
            ]

            # baseline DE: 1秒窓ごとのDE平均
            base_de = [0.0] * n_bands
            for i in range(n_base_win):
                s = i * window_size
                e = (i + 1) * window_size
                for b_idx, b_sig in enumerate(base_band):
                    base_de[b_idx] += compute_DE(b_sig[s:e])
            base_de = [v / n_base_win for v in base_de]

            # stimuli (baseline以降の W秒分だけ)
            stim_sig = sig_full[baseline_size : baseline_size + W * window_size]
            stim_band = [
                butter_bandpass_filter(stim_sig, low, high, fs, order=3)
                for (low, high) in bands
            ]

            # 各1秒窓のDE - baseline_DE を格納
            for w in range(W):
                s = w * window_size
                e = (w + 1) * window_size
                for b_idx, s_sig in enumerate(stim_band):
                    de_val = compute_DE(s_sig[s:e]) - base_de[b_idx]
                    col = ch * n_bands + b_idx
                    windows[tr, w, col] = float(de_val)

    # normalize: 全窓をまとめて標準化
    if zscore_over_all_windows:
        flat = windows.reshape(-1, feat_dim)
        flat = normalize(flat)
        windows = flat.reshape(trials, W, feat_dim).astype(np.float32)

    # ラベル {-1,0,1} → {0,1,2} に変換し、時間方向にbroadcast
    label_map = {-1: 0, 0: 1, 1: 2}
    mapped = np.vectorize(label_map.get)(trial_labels[:trials]).astype(np.int64)
    labels_2d = np.repeat(mapped[:, None], W, axis=1)

    return windows, labels_2d


def build_seed_subject_windows(subject_id, root_dir, n_trials=SEED_NUM_TRIALS):
    """
    DE版: (trials, W, F), (trials, W) を返す
    """
    raw_data, trial_labels = _load_seed_subject_raw(subject_id, root_dir)
    assert raw_data.shape[0] >= n_trials, "n_trials が多すぎます"

    data = raw_data[:n_trials]
    labels = trial_labels[:n_trials]

    return decompose_de_seed(
        data,
        labels,
        fs=SEED_FS,
        baseline_size=SEED_BASELINE_SIZE,
        window_size=SEED_WINDOW_SIZE,
        bands=None,
        zscore_over_all_windows=True,
        align="min_truncate",
    )


def build_seed_subject_trial_dataset(subject_id, root_dir, n_trials=SEED_NUM_TRIALS):
    """
    trial-wise 学習用を直接返す:
      X_trial: (V, W, F)
      y_trial: (V,)
    """
    windows_3d, labels_2d = build_seed_subject_windows(subject_id, root_dir, n_trials=n_trials)
    return as_trial_dataset(windows_3d, labels_2d)


def build_seed_subject_window_dataset(subject_id, root_dir, n_trials=SEED_NUM_TRIALS):
    """
    window-wise（CNN評価粒度）を直接返す:
      X_win: (V*W, F)
      y_win: (V*W,)
    """
    windows_3d, labels_2d = build_seed_subject_windows(subject_id, root_dir, n_trials=n_trials)
    return as_window_dataset(windows_3d, labels_2d)


def split_seed_subject_windows(windows_3d, labels_2d, ratio_online=0.8):
    """
    DE版:
      windows_3d: (V, W, F)
      labels_2d : (V, W)

    戻り値:
      regular_data : (V*W_reg, F)
      regular_label: (V*W_reg,)
      online_data  : (V, W_online, F)
      online_labels: (V, W_online)
    """
    V, W, F = windows_3d.shape

    W_online = int(round(W * ratio_online))
    if W_online >= W:
        W_online = W - 1
    W_reg = W - W_online
    if W_reg <= 0:
        W_reg = 1
        W_online = W - 1

    regular_data = windows_3d[:, :W_reg, :].reshape(-1, F)
    regular_label = labels_2d[:, :W_reg].reshape(-1)

    online_data = windows_3d[:, W_reg:, :]       # (V, W_online, F)
    online_labels = labels_2d[:, W_reg:]         # (V, W_online)

    return regular_data, regular_label, online_data, online_labels
