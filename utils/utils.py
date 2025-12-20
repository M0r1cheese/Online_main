# utils.py

import numpy as np
import math
from scipy.signal import lfilter, butter
from sklearn import preprocessing
from torch.utils.data import Dataset, DataLoader
import torch
import torch.nn.functional as F
import os
from sklearn.model_selection import train_test_split

# =========================
# SEED 用の定数
# =========================

SEED_NUM_SUBJECTS = 15
SEED_NUM_TRIALS = 45          # 3セッション × 15トライアル
SEED_FS = 128                 # 128 Hz
SEED_WINDOW_SEC = 1
SEED_WINDOW_SIZE = SEED_FS * SEED_WINDOW_SEC  # 1秒 = 128サンプル
SEED_BASELINE_SEC = 3
SEED_BASELINE_SIZE = SEED_FS * SEED_BASELINE_SEC  # 3秒 = 384サンプル


# =========================
# 共通ユーティリティ
# =========================

def butter_bandpass(lowcut, highcut, fs, order=5):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype="band")
    return b, a


def butter_bandpass_filter(data, lowcut, highcut, fs, order=5):
    b, a = butter_bandpass(lowcut, highcut, fs, order=order)
    y = lfilter(b, a, data)
    return y


def compute_DE(signal, eps=1e-8):
    variance = np.var(signal, ddof=1)
    if variance <= 0 or not np.isfinite(variance):
        variance = eps
    return 0.5 * math.log(2 * math.pi * math.e * variance)

def min_max_norm(data):
    _range = np.max(data) - np.min(data)
    return (data - np.min(data)) / _range


def normalize(data):
    """
    各サンプル（行）ごとに標準化（平均0, 分散1）。
    公開コードと同様に axis=1。
    """
    data = preprocessing.scale(data, axis=1, with_mean=True, with_std=True, copy=True)
    return data


def select_balanced_label(label, limit, selected_label=None):
    category = set(label)
    count_dict = {c: 0 for c in category}

    idxList = []
    for idx in range(len(label)):
        if count_dict[label[idx]] < limit:
            if selected_label is not None:
                if idx not in selected_label:
                    idxList.append(idx)
                    count_dict[label[idx]] += 1
            else:
                idxList.append(idx)
                count_dict[label[idx]] += 1

    return idxList


class MetaDataset(Dataset):
    def __init__(self, data, label):
        super(MetaDataset, self).__init__()
        self.data = data
        self.label = label

    def __getitem__(self, item):
        return self.data[item], self.label[item]

    def __len__(self):
        return len(self.label)


def compute_c1_score_batch(x_queries, y_preds, window_features, window_labels, k=10):
    distances = torch.cdist(x_queries, window_features, p=2)
    knn_distances, knn_indices = torch.topk(distances, k, dim=1, largest=False)

    neighbor_labels = window_labels[knn_indices]  # (batch_size, k)
    y_preds_expanded = y_preds.unsqueeze(1).expand(-1, k)

    deltas = (neighbor_labels == y_preds_expanded).long()
    terms = (1 - 2 * deltas) / (1 + knn_distances)

    c1_scores = terms.mean(dim=1)  # (batch_size,)
    return c1_scores


def batch_filter_c1(x_queries, y_preds, window_features, window_labels, theta, k=10):
    c1_scores = compute_c1_score_batch(
        x_queries, y_preds, window_features, window_labels, k=k
    )
    selected_mask = c1_scores < theta
    return selected_mask


def batch_filter_softmax(probs, threshold):
    selected_mask = probs > threshold
    return selected_mask


def shuffle_data(video_data, video_label):
    indexes = np.arange(len(video_label))
    np.random.shuffle(indexes)
    video_data = video_data[indexes, :]
    video_label = video_label[indexes]
    return video_data, video_label


def exclude_data_by_index(data, label, indexes):
    total_indexes = np.arange(data.shape[0])
    selected_indexes = list(set(total_indexes) ^ set(indexes))
    return data[selected_indexes], label[selected_indexes]


def logistic_tau(k, K0=5, alpha=None):
    if alpha is None:
        alpha = 5.0 / K0
    return 0.6 + 0.3 / (1 + math.exp(alpha * (k - K0)))


def construct_valid_db(online_data, online_label, args):
    """
    online_data: (V, T, F) を想定
    """
    feature_dim = online_data.shape[-1]
    online_data = online_data.reshape([-1, feature_dim])
    online_label = np.squeeze(online_label.reshape([-1, 1]))
    online_data, online_label = shuffle_data(online_data, online_label)
    valid_db = DataLoader(
        MetaDataset(online_data, online_label),
        batch_size=args.valid_batchsize,
        shuffle=True,
    )
    return valid_db


# =========================
# ここから SEED 専用処理
# =========================

def _load_seed_subject_raw(subject_id, root_dir):
    """
    preprocess/seed_raw/ から 1被験者分の npy を読み込む。
    - data_subjX.npy: (45, 62, L)
    - label_subjX.npy: (45,)  with values in {-1, 0, 1}
    """
    data_path = os.path.join(root_dir, f"data_subj{subject_id}.npy")
    label_path = os.path.join(root_dir, f"label_subj{subject_id}.npy")

    if not os.path.exists(data_path) or not os.path.exists(label_path):
        raise FileNotFoundError(
            f"SEED npy not found for subject {subject_id} in {root_dir}"
        )

    data = np.load(data_path)   # (45, 62, L)
    label = np.load(label_path) # (45,)
    return data, label


def decompose_DE_seed(trial_data, trial_labels,
                      fs=SEED_FS,
                      baseline_size=SEED_BASELINE_SIZE):
    """
    公開 utils.decompose / decompose_DE_dreamer と同様の計算方法で、
    SEED の生波形から DE 特徴を計算する。

    trial_data : (trials, channels, L)
    trial_labels: (trials,) in {-1,0,1}

    手順:
      - baseline: 各 trial の先頭 baseline_size サンプル（≈3秒）
      - stimuli : それ以降の部分を 1秒窓 (fsサンプル) に分割
      - 各 ch, 各 band(theta, alpha, beta, gamma) について:
          baseline 区間を band-pass → 1秒ごと DE → 3区間の平均を baseline_DE
          stimuli 区間を band-pass → 各1秒窓の DE - baseline_DE
      - 4band × ch を flatten → feat_dim = ch*4
      - すべての窓をまとめて normalize → (trials, T, feat_dim) に reshape
      - ラベル {-1,0,1} → {0,1,2} に変換し、時間方向に broadcast

    戻り値:
      windows_3d: (trials, T, feat_dim)
      labels_3d : (trials, T)
    """
    trials, channels, L = trial_data.shape
    if L <= baseline_size:
        raise ValueError(
            f"trial length {L} is not enough for baseline_size={baseline_size}"
        )

    # baseline (先頭 baseline_size サンプル), stimuli (それ以降)
    stim_len = L - baseline_size
    num_sample = stim_len // fs
    if num_sample <= 0:
        raise ValueError(
            f"stimuli length {stim_len} is too short for fs={fs}"
        )
    total_needed = num_sample * fs

    bands = [
        (4, 8),   # theta
        (8, 14),  # alpha
        (14, 31), # beta
        (31, 45), # gamma
    ]

    feat_dim = channels * 4
    windows_all = np.zeros((trials, num_sample, feat_dim), dtype=np.float32)

    for trial in range(trials):
        for ch in range(channels):
            sig_full = trial_data[trial, ch, :]

            # baseline 部分
            base_sig = sig_full[:baseline_size]
            base_band_signals = [
                butter_bandpass_filter(base_sig, low, high, fs, order=3)
                for (low, high) in bands
            ]

            # baseline DE (1秒ごとの DE を平均)
            n_base_win = baseline_size // fs
            base_DE = [0.0] * 4
            for i in range(n_base_win):
                start = i * fs
                end = (i + 1) * fs
                for b_idx, b_sig in enumerate(base_band_signals):
                    base_DE[b_idx] += compute_DE(b_sig[start:end])
            base_DE = [v / n_base_win for v in base_DE]

            # 刺激部分
            stim_sig = sig_full[baseline_size:baseline_size + total_needed]
            stim_band_signals = [
                butter_bandpass_filter(stim_sig, low, high, fs, order=3)
                for (low, high) in bands
            ]

            # 各1秒窓の DE から baseline_DE を引く
            for w in range(num_sample):
                start = w * fs
                end = (w + 1) * fs
                for b_idx, s_sig in enumerate(stim_band_signals):
                    de_val = compute_DE(s_sig[start:end]) - base_DE[b_idx]
                    col = ch * 4 + b_idx
                    windows_all[trial, w, col] = de_val

    # flatten → normalize → reshape (DEAP と同様の流れ)
    windows_flat = windows_all.reshape(-1, feat_dim)
    windows_norm_flat = normalize(windows_flat)
    windows_norm = windows_norm_flat.reshape(trials, num_sample, feat_dim)

    # ラベル {-1,0,1} → {0,1,2} に変換し、時間方向に broadcast
    label_map = {-1: 0, 0: 1, 1: 2}
    mapped = np.vectorize(label_map.get)(trial_labels[:trials])
    labels_3d = np.repeat(mapped[:, None], num_sample, axis=1)

    return windows_norm, labels_3d


def build_seed_subject_windows(subject_id, root_dir, n_trials=SEED_NUM_TRIALS):
    """
    main.py から呼び出される SEED 用ラッパ関数。

    - data_subjX.npy, label_subjX.npy を読み込み
    - 先頭 n_trials 分を取り出し
    - decompose_DE_seed で (trials, T, feat_dim) の DE 特徴に変換
    """
    raw_data, trial_labels = _load_seed_subject_raw(subject_id, root_dir)
    assert raw_data.shape[0] >= n_trials, "n_trials が多すぎます"

    data = raw_data[:n_trials]
    labels = trial_labels[:n_trials]
    return decompose_DE_seed(data, labels, fs=SEED_FS, baseline_size=SEED_BASELINE_SIZE)


def split_seed_subject_windows(windows_3d, labels_3d, ratio_online=0.8):
    """
    1被験者分の (trial, time, feat) から regular_data / online_data を作成する。

    windows_3d: (V, T, F)
    labels_3d : (V, T)

    各 trial で:
      先頭 T_reg 個 → regular_data
      残り T_online 個 → online_data
    """
    V, T, F = windows_3d.shape
    T_online = int(round(T * ratio_online))
    if T_online >= T:
        T_online = T - 1
    T_reg = T - T_online
    if T_reg <= 0:
        T_reg = 1
        T_online = T - 1

    regular_data = windows_3d[:, :T_reg, :].reshape(-1, F)
    regular_label = labels_3d[:, :T_reg].reshape(-1)

    online_data = windows_3d[:, T_reg:, :]      # (V, T_online, F)
    online_labels = labels_3d[:, T_reg:]        # (V, T_online)

    return regular_data, regular_label, online_data, online_labels
