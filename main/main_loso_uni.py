#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
LRCOMF for SEED (subject-independent, LOSO)

実験要件:
  - 15名の被験者 (SEED_NUM_SUBJECTS)
  - 事前処理済み SEED (.npy) を使用 (preprocess/seed_raw/)
  - LOSO (Leave-One-Subject-Out):
      * 各 fold で 1 名を online subject とし，
        残りの 14 名の冒頭 h% (pretrain_ratio_seed) を事前学習データとして使用
      * 残り (1-h)% は pretrain の validation 用として使用（元公開コードと同様）
      * online subject の全サンプルをオンライン学習データとして使用

出力:
  - モデル:
      model_dir/subject_{sid}/model_sub{sid}.pth
  - オンライン精度:
      save_dir/subject_{sid}/result.csv
        - step, accuracy, time, pretrain_best_acc
  - シラバス統計:
      save_dir/subject_{sid}/syllabus_stats.csv
        - step, judge_total, judge_to_T, judge_ratio,
          challenge_total, challenge_to_T, challenge_ratio
  - タスク使用統計:
      save_dir/subject_{sid}/task_usage.csv
        - step, task_0, task_1, ...
  - LOSO サマリ:
      save_dir/loso_summary_acc.csv
        - subject, pretrain_best_acc, online_best_acc
"""

import os
import copy
import argparse
import datetime

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from models.model_uni import DNN, Pretrain_Meta_Learner, OriginalPretain, Meta_Learner
from utils.utils import (
    MetaDataset,
    shuffle_data,
    construct_valid_db,
    build_seed_subject_windows,
    SEED_NUM_SUBJECTS,
    SEED_NUM_TRIALS,
)

np.random.seed(100)
torch.manual_seed(100)


def train_one_loso_fold(online_sid, args, all_windows, all_labels, input_dim):
    """
    1 fold (online_sid を online subject とする LOSO) の学習・評価を実行する。

    online_sid: int, 1..SEED_NUM_SUBJECTS

    return:
      pretrain_best_acc (float): 事前学習時のベスト精度
      best_subj_acc     (float): オンライン学習後の最高精度
    """
    device = args.device

    # ---- pretrain/online の被験者分割 (LOSO) ----
    all_subjects = list(range(1, SEED_NUM_SUBJECTS + 1))
    pretrain_subjects = [s for s in all_subjects if s != online_sid]
    online_subjects = [online_sid]

    fold_idx = online_sid  # ログ表示用（1始まりと揃うのでそのまま）

    print("=" * 80)
    print(f"[LOSO Fold for subject {online_sid}]")
    print("  Pretrain subjects:", pretrain_subjects)
    print("  Online subject   :", online_subjects)

    # ---- pretrain subjects から事前学習用 & 検証用データを構成（公開コード準拠） ----
    h = args.pretrain_ratio_seed  # 事前学習に使う割合 (0〜1)

    # 実際の DE 窓数 T を動的に取得（pretrain_subject の1人から）
    example_sid = pretrain_subjects[0]
    n_win_total = all_windows[example_sid].shape[1]  # T
    n_win_pre = max(1, int(n_win_total * h))  # 少なくとも1窓は使う

    if n_win_pre >= n_win_total:
        print(
            f"[Fold {fold_idx}] pretrain_ratio_seed={h:.3f} により "
            f"n_win_pre={n_win_pre} >= n_win_total={n_win_total} となりました。"
            " 学習・検証の分離ができないため、検証も同一データになります。"
        )

    print(
        f"[Fold {fold_idx}] pretrain_ratio_seed = {h:.3f} -> "
        f"{n_win_pre}/{n_win_total} windows per trial are used for pretrain"
    )

    pretrain_data_list = []
    pretrain_label_list = []
    valid_data_list = []
    valid_label_list = []

    for sid in pretrain_subjects:
        subj_w = all_windows[sid]   # (trials, T, F)
        subj_y = all_labels[sid]    # (trials, T)

        # 各 trial の「先頭 n_win_pre 窓」だけを事前学習に使用
        subj_w_pre = subj_w[:, :n_win_pre, :]        # (trials, n_win_pre, F)
        subj_y_pre = subj_y[:, :n_win_pre]           # (trials, n_win_pre)

        w_pre = subj_w_pre.reshape(-1, input_dim)    # (trials*n_win_pre, F)
        y_pre = subj_y_pre.reshape(-1)               # (trials*n_win_pre,)

        pretrain_data_list.append(w_pre)
        pretrain_label_list.append(y_pre)

        # 残りの窓を valid 用として使用（元コードの "online_data" に相当）
        if n_win_pre < n_win_total:
            subj_w_val = subj_w[:, n_win_pre:, :]    # (trials, T-n_win_pre, F)
            subj_y_val = subj_y[:, n_win_pre:]       # (trials, T-n_win_pre)

            w_val = subj_w_val.reshape(-1, input_dim)
            y_val = subj_y_val.reshape(-1)

            valid_data_list.append(w_val)
            valid_label_list.append(y_val)

    pretrain_data = np.concatenate(pretrain_data_list, axis=0)
    pretrain_labels = np.concatenate(pretrain_label_list, axis=0)

    if valid_data_list:
        valid_data = np.concatenate(valid_data_list, axis=0)
        valid_labels = np.concatenate(valid_label_list, axis=0)
        print(
            f"[Fold {fold_idx}] Pretrain data shape: {pretrain_data.shape}, "
            f"Valid data shape: {valid_data.shape}"
        )
    else:
        # h が 1.0 などで valid データが取れない場合のフォールバック
        valid_data = pretrain_data
        valid_labels = pretrain_labels
        print(
            f"[Fold {fold_idx}] Valid data is empty; using pretrain_data as valid. "
            f"shape: {valid_data.shape}"
        )

    # ---- 事前学習 (fold ごとに1回) ----
    os.makedirs(args.pretrained_weight_dir, exist_ok=True)
    pretrain_model_path = os.path.join(
        args.pretrained_weight_dir, f"model_pretrain_subject_{online_sid}.pth"
    )

    # 検証セット: pretrain_subject の「残り (1-h)%」を valid として使用
    pretrain_valid_db = DataLoader(
        MetaDataset(valid_data, valid_labels),
        batch_size=args.valid_batchsize,
        shuffle=True,
    )

    if args.pretrain_with_meta:
        print(f"[Fold {fold_idx}] Meta-pretraining (Pretrain_Meta_Learner)")
        pretrainer = Pretrain_Meta_Learner(
            args=args,
            device=device,
            data=pretrain_data,
            label=pretrain_labels,
            input_dim=input_dim,
            num_cls=args.num_cls,
        )
    else:
        print(f"[Fold {fold_idx}] Original pretraining (OriginalPretain)")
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

    for e in range(args.pretrain_epoch):
        pretrainer.meta_train()
        valid_acc = pretrainer.valid_data(pretrain_valid_db)  # train とは別データで評価
        print(f"  [Pretrain] Epoch {e:03d}  acc = {valid_acc:.4f}")

        if valid_acc > best_acc:
            best_acc = valid_acc
            # Pretrain_Meta_Learner / OriginalPretain いずれも net(DNN)を持つので、そこだけ保存
            if hasattr(pretrainer, "net"):
                best_state_dict = copy.deepcopy(pretrainer.net.state_dict())
            else:
                best_state_dict = copy.deepcopy(pretrainer.state_dict())

    print(f"[Fold {fold_idx}] Best pretrain acc: {best_acc:.4f}")
    torch.save(best_state_dict, pretrain_model_path)
    print(f"[Fold {fold_idx}] Saved pretrained model -> {pretrain_model_path}")

    # ---- online subject のオンライン学習 ----
    os.makedirs(args.model_dir, exist_ok=True)
    os.makedirs(args.save_dir, exist_ok=True)

    subj_model_dir = os.path.join(args.model_dir, f"subject_{online_sid}")
    subj_result_dir = os.path.join(args.save_dir, f"subject_{online_sid}")
    os.makedirs(subj_model_dir, exist_ok=True)
    os.makedirs(subj_result_dir, exist_ok=True)

    # 1 fold では online_subjects は 1 名だが、ループ構造は残しておく
    best_models = {}

    # この fold における「オンライン最高精度」を保持する変数
    best_subj_acc = None

    for sid in online_subjects:
        print("-" * 80)
        print(f"[Fold {fold_idx}] Online learning for subject {sid}")

        subj_windows = all_windows[sid]    # (trials, T, F)
        subj_labels = all_labels[sid]      # (trials, T)

        # regular_data には pretrain subjects の事前学習データをそのまま使用
        regular_data = pretrain_data

        print(f"  regular_data: {regular_data.shape}, online_data: {subj_windows.shape}")

        online_data = subj_windows
        online_labels = subj_labels

        valid_db = construct_valid_db(online_data, online_labels, args)

        base_net = DNN(input_dim, args.num_cls).to(device)
        base_state = torch.load(pretrain_model_path, map_location=device)
        base_net.load_state_dict(base_state)

        meta_model = Meta_Learner(args, base_net, pretrain_data, pretrain_labels, regular_data)
        meta_model.to(device)

        original_acc = meta_model.valid(valid_db)
        print(f"  Original acc (before online): {original_acc:.4f}")

        time_window = online_data.shape[1]
        acc_list = []
        time_list = []
        acc_list.append(original_acc)
        time_list.append(datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"))

        best_subj_acc = original_acc
        best_subj_state = copy.deepcopy(meta_model.net.state_dict())

        for t in range(time_window):
            video_data = online_data[:, t, :]      # (num_trials, F)
            video_label = online_labels[:, t]      # (num_trials,)

            video_data, video_label = shuffle_data(video_data, video_label)
            meta_model.online_update(video_data, video_label, t)

            acc = meta_model.valid(valid_db)
            if acc > best_subj_acc:
                best_subj_acc = acc
                best_subj_state = copy.deepcopy(meta_model.net.state_dict())

            acc_list.append(acc)
            time_list.append(datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"))

            print(f"    t={t:03d}  acc={acc:.4f}  best={best_subj_acc:.4f}")

        subj_model_path = os.path.join(subj_model_dir, f"model_sub{sid}.pth")
        torch.save(best_subj_state, subj_model_path)
        print(f"  Saved best model for subject {sid} -> {subj_model_path}")
        best_models[sid] = best_subj_state

        # 精度曲線 + 事前学習ベスト精度
        df = pd.DataFrame(
            {"step": list(range(len(acc_list))), "accuracy": acc_list, "time": time_list}
        )
        # 事前学習で得た best_acc を列として追加（全行同じ値）
        df["pretrain_best_acc"] = float(best_acc)

        df.to_csv(os.path.join(subj_result_dir, "result.csv"), index=False)

        # サンプルジャッジ＆チャレンジ比率のログを保存
        if hasattr(meta_model, "syllabus_stats") and len(meta_model.syllabus_stats) > 0:
            stats_df = pd.DataFrame(meta_model.syllabus_stats)
            stats_path = os.path.join(subj_result_dir, "syllabus_stats.csv")
            stats_df.to_csv(stats_path, index=False)
            print(f"  Saved syllabus stats for subject {sid} -> {stats_path}")

        # 各ステップで「どのタスクサブセットが何回使われたか」を保存
        if hasattr(meta_model, "get_task_usage_log"):
            usage_log = meta_model.get_task_usage_log()
            if usage_log:
                flat_rows = []
                for rec in usage_log:
                    row = {"step": rec.get("step")}
                    task_counts = rec.get("task_counts", {})
                    for tid, cnt in task_counts.items():
                        row[f"task_{tid}"] = cnt
                    flat_rows.append(row)

                usage_df = pd.DataFrame(flat_rows).sort_values("step")
                usage_path = os.path.join(subj_result_dir, "task_usage.csv")
                usage_df.to_csv(usage_path, index=False)
                print(f"  Saved task usage for subject {sid} -> {usage_path}")

    # この fold では online_subjects は1名なので best_subj_acc はそのオンライン被験者の最高精度
    # LOSO サマリ用に (pretrain_best_acc, best_subj_acc) を返す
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

    print(f"Total subjects: {SEED_NUM_SUBJECTS}")
    print("LOSO 設定: 各 subject を1回 online, 残り全員を pretrain subjects として使用します。")

    # ここで一度だけ DE 処理（全被験者の windows を構築）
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
        all_windows[sid] = win_3d      # (trials, T, feat_dim)
        all_labels[sid] = lab_3d       # (trials, T)

        if input_dim is None:
            input_dim = win_3d.shape[-1]

    print("Finished building DE features for all subjects.")

    # 各 subject を online subject とした LOSO fold を順に実行
    summary_rows = []

    if args.mode == "train":
        for online_sid in all_subjects:
            pretrain_best_acc, online_best_acc = train_one_loso_fold(
                online_sid=online_sid,
                args=args,
                all_windows=all_windows,
                all_labels=all_labels,
                input_dim=input_dim,
            )
            summary_rows.append(
                {
                    "subject": int(online_sid),
                    "pretrain_best_acc": float(pretrain_best_acc),
                    "online_best_acc": float(online_best_acc),
                }
            )
    else:
        raise NotImplementedError("mode='eval' は必要に応じて追加実装してください。")

    # ---- LOSO サマリ CSV を保存 ----
    if summary_rows:
        os.makedirs(args.save_dir, exist_ok=True)
        summary_df = pd.DataFrame(summary_rows).sort_values("subject")
        summary_path = os.path.join(args.save_dir, "loso_summary_acc.csv")
        summary_df.to_csv(summary_path, index=False)
        print(f"[LOSO] Saved summary acc table -> {summary_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LRCOMF for SEED (subject-independent, LOSO)")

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
        help="各 trial の先頭何割を事前学習に使うか (h, 0〜1)",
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
    parser.add_argument(
        "--use_meta_online",
        action="store_true",
    )

    # 事前 meta-pretrain 用
    parser.add_argument("--support", type=int, default=4)
    parser.add_argument("--query", type=int, default=12)
    parser.add_argument("--pretrain_update_lr", type=float, default=0.001)
    parser.add_argument("--pretrain_meta_lr", type=float, default=0.01)
    parser.add_argument("--pretrain_epoch", type=int, default=200)
    parser.add_argument(
        "--pretrain_with_meta",
        action="store_true",
    )
    
    parser.add_argument(
        "--max_rejudge_fail",
        type=int,
        default=3,
        help="再評価で T に昇格できなかった回数がこの値以上になった U 内サンプルを削除する",
    )

    args = parser.parse_args()
    main(args)
