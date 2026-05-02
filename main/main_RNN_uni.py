#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import copy
import argparse
import datetime
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from utils.utils_RNN import (
    MetaDataset,
    build_seed_subject_windows,      # DE: (trial,W,F), (trial,W)
    flatten_windows_and_labels,      # (trial,W,F)->(N,F)
    SEED_NUM_SUBJECTS,
)

from models.model_RNN_uni import RNNNet, OriginalPretain, Meta_Learner

np.random.seed(100)
torch.manual_seed(100)


# ============================================================
# Helpers
# ============================================================
def flatten_task_usage_log(task_usage_log):
    if task_usage_log is None or len(task_usage_log) == 0:
        return pd.DataFrame(columns=["step"])

    all_task_ids = set()
    for row in task_usage_log:
        tc = row.get("task_counts", {})
        all_task_ids.update(tc.keys())
    all_task_ids = sorted([int(t) for t in all_task_ids])

    rows = []
    for row in task_usage_log:
        step = int(row.get("step", -1))
        tc = row.get("task_counts", {})
        out = {"step": step}
        for tid in all_task_ids:
            out[f"task_{tid}"] = int(tc.get(tid, 0))
        rows.append(out)

    return pd.DataFrame(rows).sort_values("step").reset_index(drop=True)


def split_pretrain_valid_trials(X_trial, y_trial, ratio: float):
    """
    X_trial: (N_trial, W, F)
    y_trial: (N_trial,)
    """
    N = int(len(y_trial))
    n_pre = max(1, int(N * ratio))

    idx = np.arange(N)
    np.random.shuffle(idx)

    pre_idx = idx[:n_pre]
    val_idx = idx[n_pre:] if n_pre < N else idx[:]

    X_pre, y_pre = X_trial[pre_idx], y_trial[pre_idx]
    X_val, y_val = X_trial[val_idx], y_trial[val_idx]
    return X_pre, y_pre, X_val, y_val


def make_loader_torch(X_np, y_np, batch_size, shuffle=True):
    """
    X_np: numpy (N, ...)  2D/3D OK
    y_np: numpy (N,)
    """
    X_t = torch.from_numpy(np.asarray(X_np)).float()
    y_t = torch.from_numpy(np.asarray(y_np)).long()
    return DataLoader(
        MetaDataset(X_t, y_t),
        batch_size=int(batch_size),
        shuffle=shuffle,
    )


def trial_to_windowwise(X_trial, y_trial, W):
    """
    X_trial: (N_trial, W, F)
    y_trial: (N_trial,)
    -> X_win: (N_trial*W, F), y_win: (N_trial*W,)
    """
    labels_2d = np.repeat(y_trial[:, None], W, axis=1)
    X_win, y_win = flatten_windows_and_labels(X_trial, labels_2d)
    return X_win, y_win


def eval_acc_windowwise(net, loader, device):
    """
    CNN+GRL と同じ「1秒窓(window-wise)」精度の計算を correct/total で統一。
    """
    net.eval()
    correct = 0
    total = 0
    with torch.inference_mode():
        for x, y in loader:
            x = x.to(device).float()
            y = y.to(device).long()
            pred = net(x).argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.numel()
    return float(correct / max(total, 1))


# ============================================================
# LOSO 1-fold
# ============================================================
def train_one_loso_fold(online_sid, args, all_X_trial, all_y_trial, all_y_seq, all_X_win, all_y_win, input_dim, global_W):
    device = args.device

    all_subjects = list(range(1, SEED_NUM_SUBJECTS + 1))
    pretrain_subjects = [s for s in all_subjects if s != online_sid]

    print("=" * 80)
    print(f"[LOSO Fold {online_sid}]")
    print("  Pretrain subjects:", pretrain_subjects)
    print("  Online subject   :", online_sid)
    print(f"  global_W (trial sequence length) = {global_W}")

    # save dirs
    os.makedirs(args.model_dir, exist_ok=True)
    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs(args.pretrained_weight_dir, exist_ok=True)

    subj_model_dir = os.path.join(args.model_dir, f"subject_{online_sid}")
    subj_result_dir = os.path.join(args.save_dir, f"subject_{online_sid}")
    os.makedirs(subj_model_dir, exist_ok=True)
    os.makedirs(subj_result_dir, exist_ok=True)

    # -------------------------------
    # Pretrain data construction
    #   - trial-wise for pretraining: (N_trial, W, F)
    #   - window-wise for online/meta buffers: (N_win, F)
    # -------------------------------
    pre_X_trial_list, pre_y_trial_list, pre_d_trial_list = [], [], []
    val_X_trial_list, val_y_trial_list = [], []

    # for meta-learner buffers
    pre_X_win_list, pre_y_win_list = [], []

    for sid in pretrain_subjects:
        X_trial = all_X_trial[sid]  # (45, W, F) already truncated to global_W
        y_trial = all_y_trial[sid]  # (45,)

        X_pre_tr, y_pre_tr, X_val_tr, y_val_tr = split_pretrain_valid_trials(
            X_trial, y_trial, args.pretrain_ratio_seed
        )

        # trial-wise (for pretraining)
        pre_X_trial_list.append(X_pre_tr)
        pre_y_trial_list.append(y_pre_tr)
        pre_d_trial_list.append(np.full((len(y_pre_tr),), sid - 1, dtype=np.int64))

        val_X_trial_list.append(X_val_tr)
        val_y_trial_list.append(y_val_tr)

        # window-wise (for online meta-learner buffers)
        X_pre_win, y_pre_win = trial_to_windowwise(X_pre_tr, y_pre_tr, global_W)
        pre_X_win_list.append(X_pre_win)
        pre_y_win_list.append(y_pre_win)

    pretrain_data_trial = np.concatenate(pre_X_trial_list, axis=0)     # (N_trial, W, F)
    pretrain_label_trial = np.concatenate(pre_y_trial_list, axis=0)    # (N_trial,)
    pretrain_domain_trial = np.concatenate(pre_d_trial_list, axis=0)    # (N_trial,)

    valid_data_trial = np.concatenate(val_X_trial_list, axis=0)        # (N_trial, W, F)
    valid_label_trial = np.concatenate(val_y_trial_list, axis=0)       # (N_trial,)

    # online meta-learner buffers (window-wise)
    pretrain_data_win = np.concatenate(pre_X_win_list, axis=0)         # (N_win, F)
    pretrain_label_win = np.concatenate(pre_y_win_list, axis=0)        # (N_win,)

    # ------------------------------------------------
    # Holdout validation:
    #   val trials -> window-wise に展開して評価（CNN+GRLと同じ粒度）
    # ------------------------------------------------
    valid_X_win, valid_y_win = trial_to_windowwise(valid_data_trial, valid_label_trial, global_W)
    valid_db_win = make_loader_torch(valid_X_win, valid_y_win, args.valid_batchsize, shuffle=False)

    # LOSO reference (window-wise)
    loso_valid_db_win = make_loader_torch(
        all_X_win[online_sid],
        all_y_win[online_sid],
        args.valid_batchsize,
        shuffle=False,
    )

    # ============================================================
    # Pretraining (RNN + GRL)  ※ trial-wise sequence classification
    # ============================================================
    print(f"[Fold {online_sid}] Pretraining with RNN + GRL (lambda={args.grl_lambda}) [trial-wise sequence]")

    pretrainer = OriginalPretain(
        input_dim=input_dim,
        args=args,
        base_data=pretrain_data_trial,
        base_label=pretrain_label_trial,
        device=device,
        domain_labels=pretrain_domain_trial,
    ).to(device)

    best_acc = -1.0
    best_state = None
    epoch_logs = []

    for epoch in range(int(args.pretrain_epoch)):
        class_loss, domain_loss, domain_acc = pretrainer.meta_train()

        # holdout_acc: window-wise（CNN+GRLと同じ評価対象・同じ計算方式）
        holdout_acc = eval_acc_windowwise(pretrainer.net, valid_db_win, device)

        # LOSO acc (reference; window-wise, 学習には不使用)
        loso_acc = eval_acc_windowwise(pretrainer.net, loso_valid_db_win, device)

        print(
            f"[Epoch {epoch:03d}] "
            f"class_loss={class_loss:.4f} "
            f"domain_loss={domain_loss:.4f} "
            f"domain_acc={domain_acc:.4f} "
            f"holdout_acc={holdout_acc:.4f} "
            f"loso_acc={loso_acc:.4f}"
        )

        epoch_logs.append(
            dict(
                epoch=int(epoch),
                class_loss=float(class_loss),
                domain_loss=float(domain_loss),
                domain_acc=float(domain_acc),
                holdout_acc=float(holdout_acc),
                loso_acc=float(loso_acc),
            )
        )

        if holdout_acc > best_acc:
            best_acc = float(holdout_acc)
            best_state = copy.deepcopy(pretrainer.net.state_dict())

    # Save pretrain model
    pretrain_model_path = os.path.join(
        args.pretrained_weight_dir,
        f"model_pretrain_subject_{online_sid}.pth",
    )
    torch.save(best_state, pretrain_model_path)
    print(f"[Fold {online_sid}] Saved pretrained model -> {pretrain_model_path}")

    pretrain_log_path = os.path.join(subj_result_dir, "pretrain_epoch_log.csv")
    pd.DataFrame(epoch_logs).to_csv(pretrain_log_path, index=False)
    print(f"[Fold {online_sid}] Saved pretrain epoch log -> {pretrain_log_path}")

    # ============================================================
    # Online learning (LRCOMF) - window-wise (1秒ごと)
    # ============================================================
    base_net = RNNNet(
        input_dim=input_dim,
        hidden_dim=args.hidden_dim,
        num_cls=args.num_cls,
    ).to(device)
    base_net.load_state_dict(best_state)

    # ★ meta-learner は window-wise を base/regular にする（オンラインと整合）
    meta_model = Meta_Learner(
        args=args,
        net=base_net,
        base_data=pretrain_data_win,
        base_label=pretrain_label_win,
        regular_data=pretrain_data_win,
    ).to(device)

    valid_db_online = make_loader_torch(
        all_X_win[online_sid],
        all_y_win[online_sid],
        args.valid_batchsize,
        shuffle=False,
    )

    acc_list = []
    time_list = []

    original_acc = float(meta_model.valid(valid_db_online))
    acc_list.append(original_acc)
    time_list.append(datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"))

    best_online_acc = original_acc
    best_online_state = copy.deepcopy(meta_model.net.state_dict())

    X_on_trial = all_X_trial[online_sid]   # (45, W, F)
    y_on_seq   = all_y_seq[online_sid]     # (45, W)
    W_on = int(X_on_trial.shape[1])        # ここが 182 のはず

# 評価は従来どおり window-wise（45*W）で算出する（比較のため）
    X_eval, y_eval = flatten_windows_and_labels(X_on_trial, y_on_seq)
    valid_db_online = make_loader_torch(X_eval, y_eval, args.valid_batchsize, shuffle=True)

    acc_list = []
    time_list = []

    original_acc = float(meta_model.valid(valid_db_online))
    acc_list.append(original_acc)
    time_list.append(datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"))

    best_online_acc = original_acc
    best_online_state = copy.deepcopy(meta_model.net.state_dict())
    for t in range(W_on):  # ★ 0..181
    # 45 trial をまとめて1回で投入
        x = X_on_trial[:, t, :]   # (45, F)
        y = y_on_seq[:, t]        # (45,)

        meta_model.online_update(x, y, t)

        acc = float(meta_model.valid(valid_db_online))
        if acc > best_online_acc:
            best_online_acc = acc
            best_online_state = copy.deepcopy(meta_model.net.state_dict())

        acc_list.append(acc)
        time_list.append(datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"))

        print(f"  [Online t={t:03d}/{W_on-1}] acc={acc:.4f} best={best_online_acc:.4f}")

    # Save best online model
    subj_model_path = os.path.join(subj_model_dir, f"model_sub{online_sid}.pth")
    torch.save(best_online_state, subj_model_path)
    print(f"[Fold {online_sid}] Saved best online model -> {subj_model_path}")

    # Save result.csv
    df_result = pd.DataFrame(
        {
            "step": list(range(len(acc_list))),
            "accuracy": acc_list,
            "time": time_list,
        }
    )
    df_result["pretrain_best_acc"] = float(best_acc)

    result_path = os.path.join(subj_result_dir, "result.csv")
    df_result.to_csv(result_path, index=False)
    print(f"[Fold {online_sid}] Saved online result -> {result_path}")

    # Save syllabus_stats.csv
    try:
        syllabus_stats = meta_model.get_syllabus_stats()
        if syllabus_stats:
            syllabus_path = os.path.join(subj_result_dir, "syllabus_stats.csv")
            pd.DataFrame(syllabus_stats).to_csv(syllabus_path, index=False)
            print(f"[Fold {online_sid}] Saved syllabus stats -> {syllabus_path}")
    except Exception as e:
        print(f"[Fold {online_sid}] [WARN] syllabus_stats save skipped: {e}")

    # Save task_usage.csv
    try:
        usage_log = meta_model.get_task_usage_log()
        if usage_log:
            usage_df = flatten_task_usage_log(usage_log)
            usage_path = os.path.join(subj_result_dir, "task_usage.csv")
            usage_df.to_csv(usage_path, index=False)
            print(f"[Fold {online_sid}] Saved task usage -> {usage_path}")
    except Exception as e:
        print(f"[Fold {online_sid}] [WARN] task_usage save skipped: {e}")

    return float(best_acc), float(best_online_acc)


# ============================================================
# Main
# ============================================================
def main(args):
    args.device = torch.device(args.device)
    args.grl_lambda = args.lambda_max  # static λ

    print("Using device:", args.device)
    print("GRL lambda (static):", args.grl_lambda)

    # 1) load all subjects (DE trial-wise)
    tmp_windows = {}
    tmp_labels = {}
    minW = None
    input_dim = None

    for sid in range(1, SEED_NUM_SUBJECTS + 1):
        windows, labels = build_seed_subject_windows(sid, args.seed_root)  # (trial,W,F), (trial,W)
        assert windows.ndim == 3, f"DE windows must be (trial,W,F), got {windows.shape}"
        assert labels.ndim == 2, f"labels must be (trial,W), got {labels.shape}"

        W = int(windows.shape[1])
        minW = W if minW is None else min(minW, W)

        tmp_windows[sid] = windows
        tmp_labels[sid] = labels

        if input_dim is None:
            input_dim = int(windows.shape[-1])

        print(f"[Load-DE] sid={sid:02d} windows={windows.shape} labels={labels.shape}")

    global_W = int(minW)
    print(f"[Info] global_min_W = {global_W} (truncate all subjects to this length)")

    # 2) build dicts
    all_X_trial, all_y_trial = {}, {}
    all_X_win, all_y_win = {}, {}
    all_y_seq = {}   # ★ 追加: (trial, W) のラベルを保持

    for sid in range(1, SEED_NUM_SUBJECTS + 1):
        windows = tmp_windows[sid][:, :global_W, :]
        labels  = tmp_labels[sid][:, :global_W]   # (trial, W)

        y_trial = labels[:, 0].astype(np.int64)   # (trial,)
        X_win, y_win = flatten_windows_and_labels(windows, labels)

        all_X_trial[sid] = windows.astype(np.float32)   # (trial, W, F)
        all_y_trial[sid] = y_trial                      # (trial,)
        all_y_seq[sid]   = labels.astype(np.int64)      # ★ (trial, W)
        all_X_win[sid]   = X_win.astype(np.float32)     # (trial*W, F)
        all_y_win[sid]   = y_win.astype(np.int64)
        
        print(
            f"[Build] sid={sid:02d} "
            f"trial={all_X_trial[sid].shape}/{all_y_trial[sid].shape} "
            f"win={all_X_win[sid].shape}/{all_y_win[sid].shape}"
        )

    # 3) LOSO
    summary = []
    for sid in range(1, SEED_NUM_SUBJECTS + 1):
        pre_acc, online_acc = train_one_loso_fold(
            sid, args,
            all_X_trial, all_y_trial, all_y_seq,
            all_X_win, all_y_win,
            input_dim, global_W
        )
        summary.append(
            dict(
                subject=int(sid),
                pretrain_best_acc=float(pre_acc),
                online_best_acc=float(online_acc),
            )
        )

    os.makedirs(args.save_dir, exist_ok=True)
    summary_path = os.path.join(args.save_dir, "loso_summary_acc.csv")
    pd.DataFrame(summary).to_csv(summary_path, index=False)
    print("[Done] Saved:", summary_path)


# ============================================================
# Args
# ============================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="SEED LOSO | DE trial-seq pretrain (RNN+GRL) + window-wise LRCOMF online"
    )

    parser.add_argument("--seed_root", type=str, default="./preprocess/seed_raw_trialwise")
    parser.add_argument("--device", type=str, default="cuda:0")

    parser.add_argument("--num_cls", type=int, default=3)
    parser.add_argument("--hidden_dim", type=int, default=64)

    parser.add_argument("--model_dir", type=str, default="RNN_GRL/output/LRCOMF_models")
    parser.add_argument("--save_dir", type=str, default="RNN_GRL/output/LRCOMF_online")
    parser.add_argument("--pretrained_weight_dir", type=str, default="RNN_GRL/output/pretrained_model")

    parser.add_argument("--pretrain_ratio_seed", type=float, default=0.9)
    parser.add_argument("--pretrain_epoch", type=int, default=200)

    parser.add_argument("--valid_batchsize", type=int, default=64)
    parser.add_argument("--mini_batchsize", type=int, default=16)
    parser.add_argument("--support", type=int, default=4)
    parser.add_argument("--query", type=int, default=12)
    parser.add_argument("--inner_step", type=int, default=5)

    parser.add_argument("--pretrain_update_lr", type=float, default=1e-3)
    parser.add_argument("--update_lr", type=float, default=1e-3)
    parser.add_argument("--meta_lr", type=float, default=1e-2)

    parser.add_argument("--threshold_logits", type=float, default=0.7)
    parser.add_argument("--threshold_rejudge", type=float, default=0.05)
    parser.add_argument("--rejudge_interval", type=int, default=5)
    parser.add_argument("--buffer_size", type=int, default=128)

    parser.add_argument("--lambda", dest="lambda_max", type=float, default=1.0)

    parser.add_argument("--use_meta_online", action="store_true")
    parser.add_argument("--N_update_test", type=int, default=20)
    parser.add_argument("--max_rejudge_fail", type=int, default=200)

    args = parser.parse_args()
    main(args)
