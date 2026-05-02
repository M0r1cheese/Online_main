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

from models.model_CNN_R import DNN, OriginalPretain, Meta_Learner
from utils.utils import (
    MetaDataset,
    shuffle_data,
    construct_valid_db,
    build_seed_subject_windows,
    SEED_NUM_SUBJECTS,
)

np.random.seed(100)
torch.manual_seed(100)


# ============================================================
# LOSO 1-fold
# ============================================================

def train_one_loso_fold(online_sid, args, all_windows, all_labels, input_dim):
    device = args.device

    # -------------------------------
    # LOSO split
    # -------------------------------
    all_subjects = list(range(1, SEED_NUM_SUBJECTS + 1))
    pretrain_subjects = [s for s in all_subjects if s != online_sid]

    print("=" * 80)
    print(f"[LOSO Fold {online_sid}]")
    print("  Pretrain subjects:", pretrain_subjects)
    print("  Online subject   :", online_sid)

    # -------------------------------
    # Per-subject save dirs（理想構造）
    # -------------------------------
    os.makedirs(args.model_dir, exist_ok=True)
    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs(args.pretrained_weight_dir, exist_ok=True)

    subj_model_dir = os.path.join(args.model_dir, f"subject_{online_sid}")
    subj_result_dir = os.path.join(args.save_dir, f"subject_{online_sid}")
    os.makedirs(subj_model_dir, exist_ok=True)
    os.makedirs(subj_result_dir, exist_ok=True)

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
        w = all_windows[sid]
        y = all_labels[sid]

        w_pre = w[:, :n_win_pre, :].reshape(-1, input_dim)
        y_pre = y[:, :n_win_pre].reshape(-1)

        pretrain_data_list.append(w_pre)
        pretrain_label_list.append(y_pre)
        pretrain_domain_list.append(np.full((w_pre.shape[0],), sid - 1, dtype=np.int64))

        # holdout(被験者非依存の事前データ内ホールドアウト)
        if n_win_pre < n_win_total:
            w_val = w[:, n_win_pre:, :].reshape(-1, input_dim)
            y_val = y[:, n_win_pre:].reshape(-1)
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
    # LOSO validation DB（オンライン被験者のみ）
    # -------------------------------
    loso_valid_db = construct_valid_db(
        all_windows[online_sid],
        all_labels[online_sid],
        args,
    )

    # ============================================================
    # Pretraining (DANN)
    # ============================================================
    print(f"[Fold {online_sid}] Pretraining with DANN (lambda={args.grl_lambda})")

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

        # -------- LOSO acc（オンライン被験者で評価）--------
        tmp_net = DNN(input_dim, args.num_cls).to(device)
        tmp_net.load_state_dict(pretrainer.net.state_dict())
        tmp_net.eval()

        loso_acc_list = []
        with torch.no_grad():
            for v_data, v_label in loso_valid_db:
                v_data = v_data.to(device).float()
                v_label = v_label.to(device).long()
                pred = torch.argmax(tmp_net(v_data), dim=-1)
                acc = (pred == v_label).float().mean()
                loso_acc_list.append(acc.item())

        loso_acc = float(np.mean(loso_acc_list))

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
            best_acc = holdout_acc
            best_state = copy.deepcopy(pretrainer.net.state_dict())

    # -------------------------------
    # Save pretrain model（理想構造）
    # -------------------------------
    pretrain_model_path = os.path.join(
        args.pretrained_weight_dir,
        f"model_pretrain_subject_{online_sid}.pth",
    )
    torch.save(best_state, pretrain_model_path)
    print(f"[Fold {online_sid}] Saved pretrained model -> {pretrain_model_path}")

    # 事前学習 epoch ログ
    pretrain_log_path = os.path.join(subj_result_dir, "pretrain_epoch_log.csv")
    pd.DataFrame(epoch_logs).to_csv(pretrain_log_path, index=False)
    print(f"[Fold {online_sid}] Saved pretrain epoch log -> {pretrain_log_path}")

    # ============================================================
    # Online learning (LRCOMF)
    # ============================================================
    base_net = DNN(input_dim, args.num_cls).to(device)
    base_net.load_state_dict(best_state)

    # ★重要:
    #   修正後モデルでは「Rは空で開始」し「Tに採用されたサンプルをRに動的保存」するため
    #   main から regular_data(旧R) を渡さない（渡しても無視される設計でも、明示的に渡さないのが安全）
    meta_model = Meta_Learner(
        args,
        base_net,
        pretrain_data,
        pretrain_label,
        # regular_data は渡さない / None
    ).to(device)

    valid_db_online = construct_valid_db(
        all_windows[online_sid],
        all_labels[online_sid],
        args,
    )

    # -------------------------------
    # オンライン学習ログ
    #   result.csv: step, accuracy, time, pretrain_best_acc
    # -------------------------------
    acc_list = []
    time_list = []

    original_acc = float(meta_model.valid(valid_db_online))
    acc_list.append(original_acc)
    time_list.append(datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"))

    best_online_acc = original_acc
    best_online_state = copy.deepcopy(meta_model.net.state_dict())

    time_window = all_windows[online_sid].shape[1]

    for t in range(time_window):
        x = all_windows[online_sid][:, t, :]
        y = all_labels[online_sid][:, t]
        x, y = shuffle_data(x, y)

        meta_model.online_update(x, y, t)

        acc = float(meta_model.valid(valid_db_online))
        if acc > best_online_acc:
            best_online_acc = acc
            best_online_state = copy.deepcopy(meta_model.net.state_dict())

        acc_list.append(acc)
        time_list.append(datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"))

        print(f"  [Online t={t:03d}] acc={acc:.4f} best={best_online_acc:.4f}")

    # -------------------------------
    # 保存: オンライン最良モデル（理想構造）
    #   model_dir/subject_{sid}/model_sub{sid}.pth
    # -------------------------------
    subj_model_path = os.path.join(subj_model_dir, f"model_sub{online_sid}.pth")
    torch.save(best_online_state, subj_model_path)
    print(f"[Fold {online_sid}] Saved best online model -> {subj_model_path}")

    # -------------------------------
    # 保存: result.csv（理想構造）
    #   save_dir/subject_{sid}/result.csv
    # -------------------------------
    df_result = pd.DataFrame(
        {
            "step": list(range(len(acc_list))),  # step=0 が online前
            "accuracy": acc_list,
            "time": time_list,
        }
    )
    df_result["pretrain_best_acc"] = float(best_acc)

    # 参考：R設定も一応残しておく（解析が楽）
    df_result["r_max"] = int(getattr(args, "r_max", 200))
    df_result["r_min"] = int(getattr(args, "r_min", 10))

    result_path = os.path.join(subj_result_dir, "result.csv")
    df_result.to_csv(result_path, index=False)
    print(f"[Fold {online_sid}] Saved online result -> {result_path}")

    # -------------------------------
    # 保存: syllabus_stats.csv（理想構造）
    #   save_dir/subject_{sid}/syllabus_stats.csv
    # -------------------------------
    try:
        syllabus_stats = meta_model.get_syllabus_stats()
        if syllabus_stats:
            syllabus_path = os.path.join(subj_result_dir, "syllabus_stats.csv")
            pd.DataFrame(syllabus_stats).to_csv(syllabus_path, index=False)
            print(f"[Fold {online_sid}] Saved syllabus stats -> {syllabus_path}")
    except Exception as e:
        print(f"[Fold {online_sid}] [WARN] syllabus_stats save skipped: {e}")

    # -------------------------------
    # 保存: task_usage.csv（理想構造）
    #   save_dir/subject_{sid}/task_usage.csv
    # -------------------------------
    try:
        usage_log = meta_model.get_task_usage_log()
        if usage_log:
            if isinstance(usage_log[0], dict) and "task_counts" in usage_log[0]:
                flat_rows = []
                for rec in usage_log:
                    row = {"step": rec.get("step")}
                    task_counts = rec.get("task_counts", {})
                    for tid, cnt in task_counts.items():
                        row[f"task_{tid}"] = cnt
                    flat_rows.append(row)
                usage_df = pd.DataFrame(flat_rows).sort_values("step")
            else:
                usage_df = pd.DataFrame(usage_log)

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
    args.grl_lambda = args.lambda_max  # ★ 静的 λ
    print("Using device:", args.device)
    print("GRL lambda (static):", args.grl_lambda)
    print("R settings:", {"r_max": getattr(args, "r_max", 200), "r_min": getattr(args, "r_min", 10)})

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

    # save_dir/loso_summary_acc.csv
    os.makedirs(args.save_dir, exist_ok=True)
    pd.DataFrame(summary).to_csv(
        os.path.join(args.save_dir, "loso_summary_acc.csv"),
        index=False,
    )


# ============================================================
# Args
# ============================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="SEED LOSO | DANN pretrain + LRCOMF online"
    )

    parser.add_argument("--seed_root", type=str, default="./preprocess/seed_raw_trialwise")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--num_cls", type=int, default=3)

    # 理想構造
    parser.add_argument("--model_dir", type=str, default="DANN/output/LRCOMF_models")
    parser.add_argument("--save_dir", type=str, default="DANN/output/LRCOMF_online")
    parser.add_argument("--pretrained_weight_dir", type=str, default="DANN/output/pretrained_model")

    parser.add_argument("--pretrain_ratio_seed", type=float, default=0.05)
    parser.add_argument("--pretrain_epoch", type=int, default=200)
    parser.add_argument("--valid_batchsize", type=int, default=128)
    parser.add_argument("--mini_batchsize", type=int, default=16)
    parser.add_argument("--support", type=int, default=4)
    parser.add_argument("--query", type=int, default=12)
    parser.add_argument("--inner_step", type=int, default=5)

    parser.add_argument("--pretrain_update_lr", type=float, default=0.001)
    parser.add_argument("--update_lr", type=float, default=0.001)
    parser.add_argument("--meta_lr", type=float, default=0.01)

    parser.add_argument("--threshold_logits", type=float, default=0.7)
    parser.add_argument("--threshold_rejudge", type=float, default=0.05)
    parser.add_argument("--rejudge_interval", type=int, default=5)
    parser.add_argument("--buffer_size", type=int, default=128)

    parser.add_argument(
        "--lambda",
        dest="lambda_max",
        type=float,
        default=1.0,
        help="Static GRL lambda",
    )

    parser.add_argument("--use_meta_online", action="store_true")
    parser.add_argument("--N_update_test", type=int, default=20)

    # U内サンプルは fail>=k で削除される（k回拒否されるまで捨てない）
    parser.add_argument("--max_rejudge_fail", type=int, default=200)

    # ★ NEW: 動的Rの設定（修正モデルに合わせる）
    parser.add_argument("--r_max", type=int, default=200, help="Max size of dynamic R")
    parser.add_argument("--r_min", type=int, default=10, help="Min size of R to start rejudge")

    args = parser.parse_args()
    main(args)
