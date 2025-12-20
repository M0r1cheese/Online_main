#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import copy
import argparse
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from utils.utils import (
    MetaDataset,
    shuffle_data,
    construct_valid_db,
    build_seed_subject_windows,
    SEED_NUM_SUBJECTS,
)

from models.model_RNN import RNNNet, OriginalPretain, Meta_Learner

np.random.seed(100)
torch.manual_seed(100)


# ============================================================
# RNN input safety
# ============================================================
def ensure_rnn_input(x: torch.Tensor):
    """
    Guarantee RNN input shape (B, T, F)
    """
    if x.dim() == 2:
        return x.unsqueeze(1)
    return x


# ============================================================
# Helpers: logging / save
# ============================================================
def flatten_task_usage_log(task_usage_log):
    """
    task_usage_log:
      List[{"step": int, "task_counts": {task_id: count, ...}}, ...]

    return:
      pd.DataFrame with columns:
        step, task_0, task_1, ...
    """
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

    df = pd.DataFrame(rows).sort_values("step").reset_index(drop=True)
    return df


def get_subject_save_dir(args, online_sid: int):
    """
    args.save_dir の配下に subject ごとのディレクトリを作る。
    例: RNN_GRL/output/LRCOMF_online/subject_01
    """
    return os.path.join(args.save_dir, f"subject_{online_sid:02d}")


# ============================================================
# LOSO 1-fold
# ============================================================
def train_one_loso_fold(online_sid, args, all_windows, all_labels, input_dim):
    device = args.device

    # subject ごとの保存先
    subj_dir = get_subject_save_dir(args, online_sid)
    os.makedirs(subj_dir, exist_ok=True)

    # -------------------------------
    # LOSO split
    # -------------------------------
    all_subjects = list(range(1, SEED_NUM_SUBJECTS + 1))
    pretrain_subjects = [s for s in all_subjects if s != online_sid]

    print("=" * 80)
    print(f"[LOSO Fold {online_sid}]")
    print("  Pretrain subjects:", pretrain_subjects)
    print("  Online subject   :", online_sid)
    print("  Save dir         :", subj_dir)

    # -------------------------------
    # Pretrain data construction
    # -------------------------------
    h = args.pretrain_ratio_seed
    example_sid = pretrain_subjects[0]
    n_win_total = all_windows[example_sid].shape[1]
    n_win_pre = max(1, int(n_win_total * h))

    pretrain_data_list = []
    pretrain_label_list = []
    pretrain_domain_list = []
    valid_data_list = []
    valid_label_list = []

    for sid in pretrain_subjects:
        w = all_windows[sid]   # (trial, time, F)
        y = all_labels[sid]    # (trial, time)

        w_pre = w[:, :n_win_pre, :]
        y_pre = y[:, :n_win_pre][:, 0]  # trial-wise label

        pretrain_data_list.append(w_pre)
        pretrain_label_list.append(y_pre)
        pretrain_domain_list.append(np.full((w_pre.shape[0],), sid - 1, dtype=np.int64))

        if n_win_pre < n_win_total:
            w_val = w[:, n_win_pre:, :]
            y_val = y[:, n_win_pre:][:, 0]
            valid_data_list.append(w_val)
            valid_label_list.append(y_val)

    pretrain_data = np.concatenate(pretrain_data_list, axis=0)
    pretrain_label = np.concatenate(pretrain_label_list, axis=0)
    pretrain_domain = np.concatenate(pretrain_domain_list, axis=0)

    if valid_data_list:
        valid_data = np.concatenate(valid_data_list, axis=0)
        valid_label = np.concatenate(valid_label_list, axis=0)
    else:
        valid_data = pretrain_data
        valid_label = pretrain_label

    valid_db = DataLoader(
        MetaDataset(valid_data, valid_label),
        batch_size=args.valid_batchsize,
        shuffle=True,
    )

    # -------------------------------
    # LOSO validation DB (online subject)
    # -------------------------------
    loso_valid_db = construct_valid_db(
        all_windows[online_sid],
        all_labels[online_sid],
        args,
    )

    # ============================================================
    # Pretraining (RNN + GRL)
    # ============================================================
    print(f"[Fold {online_sid}] Pretraining with RNN + GRL (λ={args.grl_lambda})")

    pretrainer = OriginalPretain(
        input_dim=input_dim,
        args=args,
        base_data=pretrain_data,
        base_label=pretrain_label,
        device=device,
        domain_labels=pretrain_domain,
    ).to(device)

    best_acc = -1.0
    best_state = None
    epoch_logs = []

    for epoch in range(args.pretrain_epoch):
        class_loss, domain_loss, domain_acc = pretrainer.meta_train()
        holdout_acc = pretrainer.valid_data(valid_db)

        # -------- LOSO acc (online subject) --------
        pretrainer.net.eval()
        loso_accs = []
        with torch.no_grad():
            for v_data, v_label in loso_valid_db:
                v_data = ensure_rnn_input(v_data.to(device).float())
                v_label = v_label.to(device).long()
                pred = pretrainer.net(v_data).argmax(dim=1)
                loso_accs.append((pred == v_label).float().mean().item())
        loso_acc = float(np.mean(loso_accs))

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
                epoch=epoch,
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

    # -------------------------------
    # Save pretrain best weights (shared dir)
    # -------------------------------
    os.makedirs(args.pretrained_weight_dir, exist_ok=True)
    torch.save(
        best_state,
        os.path.join(args.pretrained_weight_dir, f"pretrain_sub{online_sid}.pth"),
    )

    # Save pretrain epoch log (subject dir)
    pd.DataFrame(epoch_logs).to_csv(
        os.path.join(subj_dir, "pretrain_epoch_log.csv"),
        index=False,
    )

    # ============================================================
    # Online learning (LRCOMF)
    # ============================================================
    base_net = RNNNet(
        input_dim=input_dim,
        hidden_dim=args.hidden_dim,
        num_cls=args.num_cls,
    ).to(device)
    base_net.load_state_dict(best_state)

    meta_model = Meta_Learner(
        args,
        base_net,
        pretrain_data,
        pretrain_label,
        pretrain_data,   # regular_data
    ).to(device)

    valid_db_online = construct_valid_db(
        all_windows[online_sid],
        all_labels[online_sid],
        args,
    )

    # 初期 acc
    best_online_acc = float(meta_model.valid(valid_db_online))

    online_step_logs = []
    online_step_logs.append(
        dict(t=-1, acc=best_online_acc)
    )

    # t は time軸（window index）
    for t in range(all_windows[online_sid].shape[1]):
        x = all_windows[online_sid][:, : t + 1, :]  # (trial, t+1, F)
        y = all_labels[online_sid][:, t]            # (trial,)

        x, y = shuffle_data(x, y)

        meta_model.online_update(x, y, t)

        acc = float(meta_model.valid(valid_db_online))
        best_online_acc = max(best_online_acc, acc)

        online_step_logs.append(dict(t=int(t), acc=float(acc)))

        print(f"  [Online t={t:03d}] acc={acc:.4f}")

    # -------------------------------
    # Save online logs (subject dir)
    # -------------------------------
    pd.DataFrame(online_step_logs).to_csv(
        os.path.join(subj_dir, "online_step_log.csv"),
        index=False,
    )

    # -------------------------------
    # Save syllabus / task usage (subject dir)
    # -------------------------------
    # syllabus_stats: judge/challenge の統計
    try:
        syllabus = meta_model.get_syllabus_stats()
    except Exception:
        syllabus = []
    pd.DataFrame(syllabus).to_csv(
        os.path.join(subj_dir, "syllabus_stats.csv"),
        index=False,
    )

    # task usage log: step ごとの task_id 使用回数
    try:
        task_usage = meta_model.get_task_usage_log()
    except Exception:
        task_usage = []
    df_task_usage = flatten_task_usage_log(task_usage)
    df_task_usage.to_csv(
        os.path.join(subj_dir, "task_usage.csv"),
        index=False,
    )

    return best_acc, best_online_acc


# ============================================================
# Main
# ============================================================
def main(args):
    args.device = torch.device(args.device)
    args.grl_lambda = args.lambda_max

    print("Using device:", args.device)
    print("GRL lambda:", args.grl_lambda)

    # save root ensure
    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs(args.pretrained_weight_dir, exist_ok=True)

    all_windows, all_labels = {}, {}
    input_dim = None

    for sid in range(1, SEED_NUM_SUBJECTS + 1):
        w, y = build_seed_subject_windows(sid, args.seed_root)
        all_windows[sid] = w
        all_labels[sid] = y
        if input_dim is None:
            input_dim = w.shape[-1]

    summary = []
    for sid in range(1, SEED_NUM_SUBJECTS + 1):
        pre_acc, online_acc = train_one_loso_fold(
            sid, args, all_windows, all_labels, input_dim
        )
        summary.append(
            dict(
                subject=int(sid),
                pretrain_best_acc=float(pre_acc),
                online_best_acc=float(online_acc),
            )
        )

    pd.DataFrame(summary).to_csv(
        os.path.join(args.save_dir, "loso_summary_acc.csv"),
        index=False,
    )


# ============================================================
# Args
# ============================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="SEED LOSO | RNN + GRL pretrain + LRCOMF online"
    )

    parser.add_argument("--seed_root", type=str, default="./preprocess/seed_raw_trialwise")
    parser.add_argument("--device", type=str, default="cuda:0")

    parser.add_argument("--num_cls", type=int, default=3)
    parser.add_argument("--hidden_dim", type=int, default=64)

    # ここが “オンライン保存のルート”
    parser.add_argument("--save_dir", type=str, default="RNN_GRL/output/LRCOMF_online")
    parser.add_argument("--pretrained_weight_dir", type=str, default="RNN_GRL/output/pretrained_model")

    parser.add_argument("--pretrain_ratio_seed", type=float, default=0.05)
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
