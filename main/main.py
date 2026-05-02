#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
LRCOMF for SEED (subject-dependent, single-subject pretrain + online)

実験要件:
  - 15名の被験者 (SEED_NUM_SUBJECTS)
  - 事前処理済み SEED (.npy) を使用 (preprocess/seed_raw/)
  - 各被験者 s について:
      * その被験者の各 trial の先頭 h% (pretrain_ratio_seed) を事前学習データとして使用
      * 残り (1-h)% をオンライン学習データとして使用
  - 事前学習とオンライン学習の双方で，使用するデータは「同一被験者のみ」

追加要件:
  - main で --task_sampler {early,late,uniform} を指定できるようにする
"""

import os
import copy
import argparse
import datetime

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from models.model_demo import DNN, Pretrain_Meta_Learner, OriginalPretain, Meta_Learner
from utils.utils import (
    MetaDataset,
    shuffle_data,
    construct_valid_db,
    build_seed_subject_windows,
    SEED_NUM_SUBJECTS,
)

np.random.seed(100)
torch.manual_seed(100)


def _flatten_task_usage_log(task_usage_log):
    """
    task_usage_log:
      List[{"step": int, "task_counts": {task_id: count, ...}}, ...]

    -> DataFrame columns:
      step, task_0, task_1, ...
    """
    if task_usage_log is None or len(task_usage_log) == 0:
        return pd.DataFrame(columns=["step"])

    all_task_ids = set()
    for row in task_usage_log:
        tc = row.get("task_counts", {}) or {}
        all_task_ids.update([int(k) for k in tc.keys()])

    all_task_ids = sorted(all_task_ids)

    rows = []
    for row in task_usage_log:
        step = int(row.get("step", -1))
        tc = row.get("task_counts", {}) or {}
        out = {"step": step}
        for tid in all_task_ids:
            out[f"task_{tid}"] = int(tc.get(tid, 0))
        rows.append(out)

    return pd.DataFrame(rows).sort_values("step").reset_index(drop=True)


def train_one_subject(sid, args, all_windows, all_labels, input_dim):
    """
    1 被験者 (subject-dependent) に対して:
      - 先頭 h% で事前学習
      - 残り (1-h)% でオンライン学習
    を行う。

    return:
      pretrain_best_acc (float): 事前学習時のベスト精度
      online_best_acc   (float): オンライン学習後の最高精度
    """
    device = args.device

    print("=" * 80)
    print(f"[Subject-dependent] Training subject {sid}")
    print(f"  task_sampler={getattr(args, 'task_sampler', 'uniform')}")

    # この被験者の 3D データを取得
    # win_3d: (trials, T, feat_dim), lab_3d: (trials, T)
    win_3d = all_windows[sid]
    lab_3d = all_labels[sid]

    num_trials, n_win_total, feat_dim = win_3d.shape
    assert feat_dim == input_dim

    h = float(args.pretrain_ratio_seed)
    n_win_pre = int(n_win_total * h)

    # 少なくとも 1 窓は pretrain, 1 窓は online に残す
    if n_win_pre <= 0:
        n_win_pre = 1
    if n_win_pre >= n_win_total:
        print(
            f"[WARN][Subject {sid}] pretrain_ratio_seed={h:.3f} により "
            f"n_win_pre={n_win_pre} >= n_win_total={n_win_total} となりました。"
            " 少なくとも 1 窓分はオンライン用に残すため n_win_pre を調整します。"
        )
        n_win_pre = n_win_total - 1

    print(
        f"[Subject {sid}] pretrain_ratio_seed = {h:.3f} -> "
        f"{n_win_pre}/{n_win_total} windows per trial are used for pretrain"
    )

    # ---- 事前学習・オンライン用に 3D を分割 ----
    pre_win = win_3d[:, :n_win_pre, :]   # (trials, n_win_pre, F)
    pre_lab = lab_3d[:, :n_win_pre]      # (trials, n_win_pre)

    on_win = win_3d[:, n_win_pre:, :]    # (trials, T - n_win_pre, F)
    on_lab = lab_3d[:, n_win_pre:]       # (trials, T - n_win_pre)

    pretrain_data = pre_win.reshape(-1, input_dim)   # (trials*n_win_pre, F)
    pretrain_labels = pre_lab.reshape(-1)            # (trials*n_win_pre,)

    online_data_all = on_win.reshape(-1, input_dim)  # (trials*(T-n_win_pre), F)
    online_labels_all = on_lab.reshape(-1)

    print(
        f"[Subject {sid}] pretrain_data: {pretrain_data.shape}, "
        f"online_data_all: {online_data_all.shape}"
    )

    # ---- 事前学習 (この subject のみ) ----
    os.makedirs(args.pretrained_weight_dir, exist_ok=True)
    pretrain_model_path = os.path.join(
        args.pretrained_weight_dir, f"model_pretrain_sub{sid}.pth"
    )

    # 検証セット: online 部分をそのまま使用（元コードの方針に合わせる）
    pretrain_valid_db = DataLoader(
        MetaDataset(online_data_all, online_labels_all),
        batch_size=int(args.valid_batchsize),
        shuffle=True,
    )

    if args.pretrain_with_meta:
        print(f"[Subject {sid}] Meta-pretraining (Pretrain_Meta_Learner)")
        pretrainer = Pretrain_Meta_Learner(
            args=args,
            device=device,
            data=pretrain_data,
            label=pretrain_labels,
            input_dim=input_dim,
            num_cls=int(args.num_cls),
        )
    else:
        print(f"[Subject {sid}] Original pretraining (OriginalPretain)")
        pretrainer = OriginalPretain(
            input_dim=input_dim,
            args=args,
            base_data=pretrain_data,
            base_label=pretrain_labels,
            device=device,
        )

    pretrainer = pretrainer.to(device)

    best_acc = -1.0
    best_state_dict = None

    for e in range(int(args.pretrain_epoch)):
        pretrainer.meta_train()
        valid_acc = float(pretrainer.valid_data(pretrain_valid_db))
        print(f"  [Pretrain][Sub {sid}] Epoch {e:03d}  acc = {valid_acc:.4f}")

        if valid_acc > best_acc:
            best_acc = valid_acc
            if hasattr(pretrainer, "net"):
                best_state_dict = copy.deepcopy(pretrainer.net.state_dict())
            else:
                best_state_dict = copy.deepcopy(pretrainer.state_dict())

    print(f"[Subject {sid}] Best pretrain acc: {best_acc:.4f}")
    torch.save(best_state_dict, pretrain_model_path)
    print(f"[Subject {sid}] Saved pretrained model -> {pretrain_model_path}")

    # ---- オンライン学習 ----
    os.makedirs(args.model_dir, exist_ok=True)
    os.makedirs(args.save_dir, exist_ok=True)

    subj_model_dir = os.path.join(args.model_dir, f"subject_{sid}")
    subj_result_dir = os.path.join(args.save_dir, f"subject_{sid}")
    os.makedirs(subj_model_dir, exist_ok=True)
    os.makedirs(subj_result_dir, exist_ok=True)

    # regular_data には「事前学習に使ったデータ」を使用（元の方針）
    regular_data = pretrain_data

    online_data = on_win           # (trials, T_online, F)
    online_labels = on_lab         # (trials, T_online)

    valid_db = construct_valid_db(online_data, online_labels, args)

    base_net = DNN(input_dim, int(args.num_cls)).to(device)
    base_state = torch.load(pretrain_model_path, map_location=device)
    base_net.load_state_dict(base_state)

    # ★ args.task_sampler を Meta_Learner が参照して切替（前提）
    meta_model = Meta_Learner(
        args,
        base_net,
        pretrain_data,     # base_data/base_label
        pretrain_labels,
        regular_data,      # regular_data
    )
    meta_model.to(device)

    original_acc = float(meta_model.valid(valid_db))
    print(f"  [Subject {sid}] Original acc (before online): {original_acc:.4f}")

    time_window = int(online_data.shape[1])
    acc_list = [original_acc]
    time_list = [datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")]

    best_subj_acc = original_acc
    best_subj_state = copy.deepcopy(meta_model.net.state_dict())

    for t in range(time_window):
        video_data = online_data[:, t, :]     # (num_trials, F)
        video_label = online_labels[:, t]     # (num_trials,)

        video_data, video_label = shuffle_data(video_data, video_label)
        meta_model.online_update(video_data, video_label, t)

        acc = float(meta_model.valid(valid_db))
        if acc > best_subj_acc:
            best_subj_acc = acc
            best_subj_state = copy.deepcopy(meta_model.net.state_dict())

        acc_list.append(acc)
        time_list.append(datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"))

        print(f"    [Subject {sid}] t={t:03d}  acc={acc:.4f}  best={best_subj_acc:.4f}")

    subj_model_path = os.path.join(subj_model_dir, f"model_sub{sid}.pth")
    torch.save(best_subj_state, subj_model_path)
    print(f"  [Subject {sid}] Saved best model -> {subj_model_path}")

    df = pd.DataFrame({"step": list(range(len(acc_list))), "accuracy": acc_list, "time": time_list})
    df["pretrain_best_acc"] = float(best_acc)
    df.to_csv(os.path.join(subj_result_dir, "result.csv"), index=False)

    # syllabus_stats.csv
    if hasattr(meta_model, "syllabus_stats") and len(meta_model.syllabus_stats) > 0:
        stats_df = pd.DataFrame(meta_model.syllabus_stats)
        stats_path = os.path.join(subj_result_dir, "syllabus_stats.csv")
        stats_df.to_csv(stats_path, index=False)
        print(f"  [Subject {sid}] Saved syllabus stats -> {stats_path}")

    # task_usage.csv（列を揃える版）
    if hasattr(meta_model, "get_task_usage_log"):
        usage_log = meta_model.get_task_usage_log()
        if usage_log:
            usage_df = _flatten_task_usage_log(usage_log)
            usage_path = os.path.join(subj_result_dir, "task_usage.csv")
            usage_df.to_csv(usage_path, index=False)
            print(f"  [Subject {sid}] Saved task usage -> {usage_path}")

    return float(best_acc), float(best_subj_acc)


def main(args):
    # device 文字列を torch.device に変換
    if isinstance(args.device, str):
        if "cuda" in args.device and not torch.cuda.is_available():
            print("[WARN] CUDA is not available. Falling back to CPU.")
            args.device = torch.device("cpu")
        else:
            args.device = torch.device(args.device)
    print("Using device:", args.device)

    # sampler の表示
    args.task_sampler = str(getattr(args, "task_sampler", "uniform")).lower()
    if args.task_sampler not in ["early", "late", "uniform"]:
        print(f"[WARN] invalid task_sampler={args.task_sampler} -> fallback to uniform")
        args.task_sampler = "uniform"
    print("task_sampler:", args.task_sampler)

    print(f"Total subjects: {SEED_NUM_SUBJECTS}")
    print("Subject-dependent 設定: 各 subject を独立に pretrain + online 学習します。")

    all_subjects = list(range(1, SEED_NUM_SUBJECTS + 1))
    all_windows = {}
    all_labels = {}
    input_dim = None

    print("Building SEED windows (DE features) for all subjects ...")
    for sid in all_subjects:
        win_3d, lab_3d = build_seed_subject_windows(
            subject_id=sid,
            root_dir=args.seed_root,
        )
        all_windows[sid] = win_3d
        all_labels[sid] = lab_3d

        if input_dim is None:
            input_dim = int(win_3d.shape[-1])

    print("Finished building DE features for all subjects.")

    summary_rows = []

    if args.mode == "train":
        for sid in all_subjects:
            pre_acc, online_acc = train_one_subject(
                sid=sid,
                args=args,
                all_windows=all_windows,
                all_labels=all_labels,
                input_dim=input_dim,
            )
            summary_rows.append(
                {
                    "subject": int(sid),
                    "pretrain_best_acc": float(pre_acc),
                    "online_best_acc": float(online_acc),
                    "task_sampler": str(args.task_sampler),
                }
            )
    else:
        raise NotImplementedError("mode='eval' は必要に応じて追加実装してください。")

    if summary_rows:
        os.makedirs(args.save_dir, exist_ok=True)
        summary_df = pd.DataFrame(summary_rows).sort_values("subject")
        summary_path = os.path.join(args.save_dir, "summary_subject_dependent.csv")
        summary_df.to_csv(summary_path, index=False)
        print(f"[Summary] Saved subject-dependent acc table -> {summary_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LRCOMF for SEED (subject-dependent)")

    # データ関連
    parser.add_argument(
        "--seed_root",
        type=str,
        default="./preprocess/seed_raw_trialwise",
        help="前処理済み SEED npy ファイル (data_subj*.npy 等) のディレクトリ",
    )

    # 実験設定
    parser.add_argument(
        "--mode",
        type=str,
        default="train",
        choices=["train"],
        help="現状 'train' のみ実装",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0",
        help="例: 'cuda:0' または 'cpu'",
    )
    parser.add_argument(
        "--num_cls",
        type=int,
        default=3,
        help="クラス数 (SEED: -1,0,1 → 3分類)",
    )

    # ★ 追加: task sampler を実行ごとに切替
    parser.add_argument(
        "--task_sampler",
        type=str,
        default="uniform",
        choices=["early", "late", "uniform"],
        help="Meta_Learner のタスクサンプラー切替 (early/late/uniform)",
    )

    # モデル保存先
    parser.add_argument(
        "--model_dir",
        type=str,
        default="output/output_demo/output_0.005/LRCOMF_models",
        help="online 学習後の各 subject モデルの保存先",
    )
    parser.add_argument(
        "--save_dir",
        type=str,
        default="output/output_demo/output_0.005/LRCOMF_online",
        help="online 学習曲線やサマリ結果の保存先",
    )
    parser.add_argument(
        "--pretrained_weight_dir",
        type=str,
        default="output/output_demo/output_0.005/pretrained_model",
        help="各 subject の事前学習モデル保存先",
    )

    # 事前学習設定
    parser.add_argument(
        "--pretrain_ratio_seed",
        type=float,
        default=0.05,
        help="各 trial の先頭何割を事前学習に使うか (h, 0〜1; 0.2 なら 20%)",
    )

    # LRCOMF のハイパーパラメータ（元コード準拠）
    parser.add_argument("--inner_step", type=int, default=5)
    parser.add_argument("--N_update_test", type=int, default=20)
    parser.add_argument("--valid_batchsize", type=int, default=128)
    parser.add_argument("--mini_batchsize", type=int, default=16)
    parser.add_argument("--buffer_size", type=int, default=128)

    parser.add_argument("--update_lr", type=float, default=0.001)
    parser.add_argument("--meta_lr", type=float, default=0.01)
    parser.add_argument("--threshold_logits", type=float, default=0.7)
    parser.add_argument("--threshold_rejudge", type=float, default=0.05)
    parser.add_argument("--rejudge_interval", type=int, default=5)
    parser.add_argument("--use_meta_online", action="store_true")

    # 事前 meta-pretrain 用
    parser.add_argument("--support", type=int, default=4)
    parser.add_argument("--query", type=int, default=12)
    parser.add_argument("--pretrain_update_lr", type=float, default=0.001)
    parser.add_argument("--pretrain_meta_lr", type=float, default=0.01)
    parser.add_argument("--pretrain_epoch", type=int, default=100)
    parser.add_argument("--pretrain_with_meta", action="store_true")

    args = parser.parse_args()
    main(args)
