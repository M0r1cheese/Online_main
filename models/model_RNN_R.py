# models/model_RNN.py
# -*- coding: utf-8 -*-

import copy
import random
import os
from collections import OrderedDict

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.autograd import Variable
from sklearn.metrics import silhouette_score

from utils.utils_RNN import MetaDataset, batch_filter_softmax


# ============================================
# Gradient Reversal Layer (for DANN)
# ============================================

class GradientReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambd * grad_output, None


def grad_reverse(x, lambd=1.0):
    return GradientReverse.apply(x, lambd)


# ============================================
# Utils (RNN input safety)
# ============================================

def ensure_rnn_input(x: torch.Tensor, expected_T: int = 128) -> torch.Tensor:
    """
    Guarantee RNN input shape (B, T, F).

    raw(1秒窓): (B, 128, 62)
    DEなど     : (B, F) -> (B, 1, F)

    互換:
      - (B, 62, 128) -> (B, 128, 62)  ※ rawの誤転置を救う
    """
    if x.dim() == 2:
        return x.unsqueeze(1)

    if x.dim() == 3:
        B, A, C = x.shape
        if (A == 62 and C == expected_T):
            return x.transpose(1, 2).contiguous()
        return x

    raise ValueError(f"Unsupported input dim for RNN: x.dim()={x.dim()}, shape={tuple(x.shape)}")


def _flatten_task_usage_log(task_usage_log):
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


# ============================================
# RNN (Feature extractor + Classifier)
# ============================================

class FeatureExtractorRNN(nn.Module):
    """
    Input : (B, T, F)
    Output: (B, hidden_dim)
    """
    def __init__(self, input_dim, hidden_dim=64, num_layers=1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
            input_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
        )

        # functional_call 互換
        self._functional_call = None
        try:
            from torch.func import functional_call as _fc
            self._functional_call = _fc
        except Exception:
            try:
                from torch.nn.utils.stateless import functional_call as _fc
                self._functional_call = _fc
            except Exception:
                self._functional_call = None

    def flatten_parameters(self):
        try:
            if next(self.lstm.parameters()).is_cuda:
                self.lstm.flatten_parameters()
        except Exception:
            pass

    def forward(self, x, params=None):
        x = ensure_rnn_input(x)

        if params is None or self._functional_call is None:
            _, (h_n, _) = self.lstm(x)
            return h_n[-1]

        param_dict = OrderedDict()
        for (name, _), v in zip(self.lstm.named_parameters(), params):
            param_dict[name] = v
        _, (h_n, _) = self._functional_call(self.lstm, param_dict, (x,))
        return h_n[-1]


class Classifier(nn.Module):
    def __init__(self, hidden_dim, num_cls):
        super().__init__()
        self.w = nn.Parameter(torch.randn(num_cls, hidden_dim))
        self.b = nn.Parameter(torch.zeros(num_cls))

    def forward(self, x, params=None):
        if params is None:
            w, b = self.w, self.b
        else:
            w, b = params
        return F.linear(x, w, b)


class RNNNet(nn.Module):
    """
    vars の最後2つを classifier (w,b) にする（CNN版と同じ復元を可能にするため）
    """
    def __init__(self, input_dim, hidden_dim, num_cls, num_layers=1):
        super().__init__()
        self.feat = FeatureExtractorRNN(input_dim, hidden_dim, num_layers=num_layers)
        self.cls = Classifier(hidden_dim, num_cls)

        self.vars = nn.ParameterList()

        # LSTM params
        for p in self.feat.lstm.parameters():
            self.vars.append(p)

        # classifier params (w,b) を最後に
        self.vars.append(self.cls.w)
        self.vars.append(self.cls.b)

        self._n_cls_params = 2

    def flatten_rnn(self):
        self.feat.flatten_parameters()

    def forward(self, x, params=None):
        x = ensure_rnn_input(x)

        if params is None:
            feat = self.feat(x)
            return self.cls(feat)

        feat_params = params[:-self._n_cls_params]
        cls_params = params[-self._n_cls_params:]
        feat = self.feat(x, feat_params)
        return self.cls(feat, cls_params)

    def return_hidden_features(self, x, params=None):
        x = ensure_rnn_input(x)
        if params is None:
            return self.feat(x)
        feat_params = params[:-self._n_cls_params]
        return self.feat(x, feat_params)


# ============================================
# Meta_Learner (オンライン LRCOMF 本体)
# ============================================

class Meta_Learner(nn.Module):

    def __init__(self, args, net, base_data, base_label, regular_data=None):
        super().__init__()
        self.args = args
        self.device = args.device

        self.net = net.to(self.device)
        if hasattr(self.net, "flatten_rnn"):
            self.net.flatten_rnn()

        # ---- keep big arrays on CPU (OOM対策) ----
        self.base_data = ensure_rnn_input(torch.from_numpy(base_data).float().cpu())
        self.base_label = torch.from_numpy(base_label).long().cpu()

        # ==========================================================
        # Dynamic R (start empty)
        # ==========================================================
        self.r_max = int(getattr(args, "r_max", 200))
        self.r_min = int(getattr(args, "r_min", 10))
        self.regular_data = None  # R is empty at start (CPU tensor)
        self._r_shape = None      # (T,F) to keep cat-safe
        # --- NEW: R bootstrap before the 1st rejudge ---
        self.r_boot_k = int(getattr(args, "r_boot_k", 3))  # each step add top-k to R (before 1st rejudge)
        self._rejudge_calls = 0                            # count how many times judge_excluded_data() has been invoked
        # ==========================================================

        # support/query
        self.support = int(getattr(args, "support", 4))
        self.query = int(getattr(args, "query", 12))

        # buffers (CPU)
        self.task_data_buffer = [self.base_data]
        self.task_label_buffer = [self.base_label]
        self.task_weight_buffer = [torch.ones(len(self.base_label), dtype=torch.float32).cpu()]

        # U (CPU)
        self.data_less_important = None
        self.data_less_important_fail = None

        self.task_count = 0

        self.meta_optim = optim.AdamW(
            self.net.parameters(),
            lr=float(args.update_lr),
            weight_decay=0.0001
        )

        self.original_centroid = self.compute_centroid(self.base_data, self.base_label)  # device tensor

        self.max_time_interval = int(args.rejudge_interval)
        self.time_interval = int(self.max_time_interval)
        self.max_rejudge_fail = int(getattr(args, "max_rejudge_fail", 4))

        # logs
        self.task_usage_log = []
        self.syllabus_stats = []
        self._step_judge_total = 0
        self._step_judge_to_T = 0
        self._step_challenge_total = 0
        self._step_challenge_to_T = 0
        self._current_step = -1

        # rejudge net reuse
        self._rejudge_net = None

    # --------------------------
    # step stats
    # --------------------------
    def _reset_step_counters(self):
        self._step_judge_total = 0
        self._step_judge_to_T = 0
        self._step_challenge_total = 0
        self._step_challenge_to_T = 0

    def _record_step_stats(self):
        judge_ratio = (self._step_judge_to_T / self._step_judge_total) if self._step_judge_total > 0 else 0.0
        challenge_ratio = (self._step_challenge_to_T / self._step_challenge_total) if self._step_challenge_total > 0 else 0.0
        self.syllabus_stats.append({
            "step": int(self._current_step),
            "judge_total": int(self._step_judge_total),
            "judge_to_T": int(self._step_judge_to_T),
            "judge_ratio": float(judge_ratio),
            "challenge_total": int(self._step_challenge_total),
            "challenge_to_T": int(self._step_challenge_to_T),
            "challenge_ratio": float(challenge_ratio),
            "R_size": int(self._r_size()),
        })

    # --------------------------
    # rejudge net reuse
    # --------------------------
    def _get_rejudge_net(self):
        if self._rejudge_net is None:
            self._rejudge_net = copy.deepcopy(self.net)
        else:
            self._rejudge_net.load_state_dict(self.net.state_dict(), strict=True)
        self._rejudge_net.to(self.device)
        if hasattr(self._rejudge_net, "flatten_rnn"):
            self._rejudge_net.flatten_rnn()
        return self._rejudge_net

    # --------------------------
    # helpers
    # --------------------------
    def _to_device(self, x):
        if x is None:
            return None
        return x.to(self.device, non_blocking=True)

    def _safe_silhouette(self, features_np, labels_np) -> float:
        try:
            if features_np.shape[0] < 3:
                return 0.0
            uniq = np.unique(labels_np)
            if uniq.size < 2:
                return 0.0
            return float(silhouette_score(features_np, labels_np))
        except Exception:
            return 0.0

    # --------------------------
    # Dynamic R ops
    # --------------------------
    def _r_size(self) -> int:
        if self.regular_data is None:
            return 0
        return int(self.regular_data.size(0))

    def _r_ready(self) -> bool:
        return self._r_size() >= int(self.r_min)

    def _add_to_R(self, x_cpu: torch.Tensor):
        """
        x_cpu: CPU tensor (B,T,F) or (B,F) -> ensure_rnn_input => (B,T,F)
        Rに追加し、r_max超過なら古いものから削除して最新r_maxを保持。
        形が合わない場合は破綻回避のため追加をスキップ。
        """
        if x_cpu is None or x_cpu.size(0) == 0:
            return

        x_cpu = ensure_rnn_input(x_cpu.detach().cpu())

        if self._r_shape is None:
            self._r_shape = tuple(x_cpu.shape[1:])  # (T,F)

        if tuple(x_cpu.shape[1:]) != tuple(self._r_shape):
            # 形が混ざるとcatできないので安全にスキップ
            return

        if self.regular_data is None:
            self.regular_data = x_cpu
        else:
            self.regular_data = torch.cat([self.regular_data, x_cpu], dim=0)

        if self.regular_data.size(0) > int(self.r_max):
            self.regular_data = self.regular_data[-int(self.r_max):]

    # --------------------------
    # core funcs
    # --------------------------
    def generate_weights(self, video_data_dev):
        """
        video_data_dev: device tensor
        """
        self.net.eval()
        with torch.inference_mode():
            video_data_dev = ensure_rnn_input(video_data_dev)
            query_fea = self.net.return_hidden_features(video_data_dev)
            query_logits = self.net(video_data_dev)
            probs = F.softmax(query_logits, dim=1)
            weights, predicted_label = torch.max(probs, dim=1)
        return probs, weights, predicted_label, query_fea

    def generate_prototype_weight(self, features, temperature=1.0):
        features = features.unsqueeze(1)                  # (B,1,H)
        prototypes = self.original_centroid.unsqueeze(0)  # (1,C,H)
        dists = torch.norm(features - prototypes, dim=2)  # (B,C)
        return F.softmax(-dists / temperature, dim=1)

    def judge_sample(self, video_data_dev):
        """
        video_data_dev: device tensor (B,F) or (B,T,F)
        """
        video_data_dev = ensure_rnn_input(video_data_dev)
        probs, _, _, query_fea = self.generate_weights(video_data_dev)

        prototype_weight = self.generate_prototype_weight(query_fea)
        pro_weights = probs * prototype_weight
        conf, pro_predicted_label = torch.max(pro_weights, dim=1)

        # ==========================================================
        # ★ NEW: R bootstrap (before the 1st rejudge only)
        #   - このstep入力(=45)から conf上位kをRに入れる
        #   - T(採用)には入れない（閾値判定の挙動は従来通り）
        # ==========================================================
        if int(self._rejudge_calls) == 0:
            k = int(getattr(self, "r_boot_k", 0))
            if k > 0 and conf.numel() > 0:
                k = min(k, int(conf.numel()))
                topk_idx = torch.topk(conf, k=k, largest=True).indices
                topk_data_cpu = video_data_dev[topk_idx].detach().cpu()
                self._add_to_R(topk_data_cpu)
        # ==========================================================

        mask2 = batch_filter_softmax(conf, self.args.threshold_logits)
        inv_mask = ~mask2

        # stats
        self._step_judge_total += int(mask2.numel())
        self._step_judge_to_T += int(mask2.sum().item())

        selected_data = video_data_dev[mask2].detach().cpu()
        selected_label = pro_predicted_label[mask2].detach().cpu()
        selected_weights = conf[mask2].detach().cpu()

        excluded_data = video_data_dev[inv_mask].detach().cpu()

        self.add_buffer(selected_data, selected_label, selected_weights)
        self.add_excluded_data(excluded_data)

    def add_buffer(self, selected_data_cpu, selected_label_cpu, selected_weights_cpu):
        """
        ★変更点: Tに採用されたサンプルをRにも保存（動的R）
        """
        if selected_data_cpu is None or selected_data_cpu.size(0) == 0:
            return

        selected_data_cpu = ensure_rnn_input(selected_data_cpu)

        # Rにも追加（T採用サンプルのみ）
        self._add_to_R(selected_data_cpu)

        if self.task_count == 0:
            self.task_data_buffer.append(selected_data_cpu)
            self.task_label_buffer.append(selected_label_cpu)
            self.task_weight_buffer.append(selected_weights_cpu)
        else:
            self.task_data_buffer[-1] = torch.cat((self.task_data_buffer[-1], selected_data_cpu), dim=0)
            self.task_label_buffer[-1] = torch.hstack((self.task_label_buffer[-1], selected_label_cpu))
            self.task_weight_buffer[-1] = torch.hstack((self.task_weight_buffer[-1], selected_weights_cpu))

        self.task_count += int(len(selected_label_cpu))
        if self.task_count > int(self.args.buffer_size):
            self.task_count = 0

    def add_excluded_data(self, excluded_data_cpu):
        if excluded_data_cpu is None or excluded_data_cpu.size(0) == 0:
            return

        excluded_data_cpu = ensure_rnn_input(excluded_data_cpu)

        new_fail = torch.zeros(
            excluded_data_cpu.size(0),
            dtype=torch.long,
        )

        if self.data_less_important is None:
            self.data_less_important = excluded_data_cpu
            self.data_less_important_fail = new_fail
        else:
            self.data_less_important = torch.cat((self.data_less_important, excluded_data_cpu), dim=0)
            self.data_less_important_fail = torch.cat((self.data_less_important_fail, new_fail), dim=0)

    def calculate_classify_loss(self, output, target, weight=None, softmax=True):
        if softmax:
            prob_p = F.softmax(output, dim=-1)
        else:
            prob_p = output / output.sum(1, keepdim=True)

        prob_q = Variable(torch.zeros_like(prob_p)).to(output.device)
        prob_q.scatter_(1, target.unsqueeze(1), 1.0)

        if softmax:
            loss = -(prob_q * F.log_softmax(output, dim=1)).sum(1)
        else:
            loss = -(prob_q * prob_p.log()).sum(1)

        if weight is not None:
            return (loss * weight).sum() / (weight.sum() + 1e-6)
        return loss.mean()

    def compute_centroid(self, base_data_cpu, base_label_cpu):
        """
        centroid = class-wise mean of features on base_data
        base_data_cpu: (N,T,F)
        base_label_cpu: (N,)
        return: (C, hidden_dim) on device
        """
        self.net.eval()
        C = int(self.args.num_cls)
        hidden_dim = int(getattr(self.args, "hidden_dim", 64))
        sums = torch.zeros(C, hidden_dim, device=self.device)
        cnts = torch.zeros(C, device=self.device)

        bs = int(getattr(self.args, "valid_batchsize", 512))

        with torch.inference_mode():
            N = int(base_label_cpu.shape[0])
            for start in range(0, N, bs):
                end = min(start + bs, N)
                x = base_data_cpu[start:end]
                y = base_label_cpu[start:end]
                x = self._to_device(x.float())
                y = self._to_device(y.long())

                x = ensure_rnn_input(x)
                feat = self.net.return_hidden_features(x)  # (B,H)

                y_oh = F.one_hot(y, C).float()               # (B,C)
                sums = sums + (y_oh.transpose(0, 1) @ feat)  # (C,H)
                cnts = cnts + y_oh.sum(dim=0)                # (C,)

        cnts = torch.clamp(cnts, min=1.0)
        cen = (sums.t() / cnts).t()  # (C,H)
        return cen

    def _valid_task_indices(self):
        idxs = []
        for i in range(len(self.task_label_buffer)):
            lab = self.task_label_buffer[i]
            if lab is None:
                continue
            if hasattr(lab, "numel"):
                if lab.numel() == 0:
                    continue
            else:
                if len(lab) == 0:
                    continue
            idxs.append(i)
        return idxs

    def sample_task_early(self):
        idxs = self._valid_task_indices()
        n = len(idxs)
        if n == 0:
            return None, None, None, None

        weights = [1.0 / (k + 1) for k in range(n)]
        pick_pos = random.choices(range(n), weights=weights, k=1)[0]
        task_idx = idxs[pick_pos]

        task_data = self.task_data_buffer[task_idx]
        task_label = self.task_label_buffer[task_idx]
        task_weight = self.task_weight_buffer[task_idx]

        task_data = ensure_rnn_input(task_data)
        return task_data, task_label, task_weight, task_idx

    def sample_task_late(self):
        idxs = self._valid_task_indices()
        n = len(idxs)
        if n == 0:
            return None, None, None, None

        weights = [1.0 / (n - k) for k in range(n)]
        pick_pos = random.choices(range(n), weights=weights, k=1)[0]
        task_idx = idxs[pick_pos]

        task_data = self.task_data_buffer[task_idx]
        task_label = self.task_label_buffer[task_idx]
        task_weight = self.task_weight_buffer[task_idx]

        task_data = ensure_rnn_input(task_data)
        return task_data, task_label, task_weight, task_idx

    def sample_task_uniform(self):
        idxs = self._valid_task_indices()
        n = len(idxs)
        if n == 0:
            return None, None, None, None
        task_idx = random.choice(idxs)

        task_data = self.task_data_buffer[task_idx]
        task_label = self.task_label_buffer[task_idx]
        task_weight = self.task_weight_buffer[task_idx]

        task_data = ensure_rnn_input(task_data)
        return task_data, task_label, task_weight, task_idx

    def sample_datapoints(self, data, label, weight):
        """
        data: CPU tensor (N,T,F)
        """
        N = int(data.shape[0])
        min_required = int(self.support + self.query)

        if N >= int(self.args.mini_batchsize):
            select_indexes = random.sample(range(N), int(self.args.mini_batchsize))
            return data[select_indexes], label[select_indexes], weight[select_indexes]

        if N >= min_required:
            return data, label, weight

        return None, None, None

    def online_update(self, video_data, video_label, t):
        """
        オンラインは毎秒(window)で update。
        隠れ状態は引き継がない（毎call独立）。
        """
        self._reset_step_counters()
        self._current_step = int(t)

        video_data_dev = torch.from_numpy(video_data).float().to(self.device)
        _ = torch.from_numpy(video_label).long().to(self.device)  # 仕様維持（未使用）

        video_data_dev = ensure_rnn_input(video_data_dev)
        self.judge_sample(video_data_dev)
        self.meta_update(step_idx=t + 1)
        self._record_step_stats()

    def meta_update(self, step_idx=None):
        self.net.train()
        if hasattr(self.net, "flatten_rnn"):
            self.net.flatten_rnn()

        step_task_counts = {} if step_idx is not None else None

        if bool(self.args.use_meta_online):
            total_loss = 0.0

            for _ in range(int(self.args.N_update_test)):
                task_data_cpu, task_label_cpu, task_weight_cpu, task_id = self.sample_task_early()
                if task_data_cpu is None:
                    continue
                if step_task_counts is not None:
                    step_task_counts[task_id] = step_task_counts.get(task_id, 0) + 1

                tr_x_cpu, tr_y_cpu, tr_w_cpu = self.sample_datapoints(task_data_cpu, task_label_cpu, task_weight_cpu)
                if tr_x_cpu is None:
                    continue

                tr_x = self._to_device(tr_x_cpu.float())
                tr_y = self._to_device(tr_y_cpu.long())
                tr_w = self._to_device(tr_w_cpu.float())

                spts_x = tr_x[: self.support]
                spts_y = tr_y[: self.support]
                spts_w = tr_w[: self.support]

                qry_x = tr_x[self.support:]
                qry_y = tr_y[self.support:]
                qry_w = tr_w[self.support:]

                logits = self.net(spts_x)
                loss = self.calculate_classify_loss(logits, spts_y, spts_w)

                grad = torch.autograd.grad(loss, self.net.parameters(), create_graph=False)
                fast_weights = [p - float(self.args.meta_lr) * g for g, p in zip(grad, self.net.parameters())]

                for _ in range(1, int(self.args.inner_step)):
                    logits = self.net(spts_x, fast_weights)
                    loss = self.calculate_classify_loss(logits, spts_y, spts_w)
                    grad = torch.autograd.grad(loss, fast_weights, create_graph=False)
                    fast_weights = [p - float(self.args.meta_lr) * g for g, p in zip(grad, fast_weights)]

                query_logits = self.net(qry_x, fast_weights)
                query_loss = self.calculate_classify_loss(query_logits, qry_y, qry_w)
                total_loss = total_loss + query_loss

            if total_loss != 0:
                self.meta_optim.zero_grad(set_to_none=True)
                total_loss.backward()
                self.meta_optim.step()

        else:
            for _ in range(int(self.args.N_update_test)):
                task_data_cpu, task_label_cpu, task_weight_cpu, task_id = self.sample_task_early()
                if task_data_cpu is None:
                    continue
                if step_task_counts is not None:
                    step_task_counts[task_id] = step_task_counts.get(task_id, 0) + 1

                tr_x_cpu, tr_y_cpu, tr_w_cpu = self.sample_datapoints(task_data_cpu, task_label_cpu, task_weight_cpu)
                if tr_x_cpu is None:
                    continue

                tr_x = self._to_device(tr_x_cpu.float())
                tr_y = self._to_device(tr_y_cpu.long())
                tr_w = self._to_device(tr_w_cpu.float())

                logits = self.net(tr_x)
                loss = self.calculate_classify_loss(logits, tr_y, tr_w)

                self.meta_optim.zero_grad(set_to_none=True)
                loss.backward()
                self.meta_optim.step()

        if step_task_counts is not None:
            cleaned = {int(k): int(v) for k, v in step_task_counts.items()}
            self.task_usage_log.append({"step": int(step_idx), "task_counts": cleaned})

        # rejudge
        self.time_interval -= 1
        if self.time_interval <= 0:
            self.time_interval = int(self.max_time_interval)
            # ★ NEW: count rejudge calls (so judge_sample knows "before 1st rejudge")
            self._rejudge_calls += 1
            self.judge_excluded_data()

    # ---------- silhouette helpers ----------
    def calculate_cluster_score(self, features, pseudo_labels):
        features_np = features.detach().cpu().numpy()
        labels_np = pseudo_labels.detach().cpu().numpy()
        return self._safe_silhouette(features_np, labels_np)

    def _embed_R_and_pseudo(self, net):
        """
        R(regular_data)を batch で回して:
          - emb_all: CPU (N,H)
          - pseudo_labels: CPU (N,)
        """
        if self.regular_data is None or self.regular_data.size(0) == 0:
            return torch.empty((0, int(getattr(self.args, "hidden_dim", 64)))), torch.empty((0,), dtype=torch.long)

        net.eval()
        bs = int(getattr(self.args, "valid_batchsize", 512))

        emb_list = []
        lab_list = []

        with torch.inference_mode():
            N = int(self.regular_data.shape[0])
            for start in range(0, N, bs):
                end = min(start + bs, N)
                x_cpu = self.regular_data[start:end]
                x = self._to_device(x_cpu.float())
                x = ensure_rnn_input(x)

                emb = net.return_hidden_features(x)  # (B,H)

                # logits復元（CNN版と同じ：vars[-2], vars[-1]）
                w, b = net.vars[-2], net.vars[-1]
                logits = F.linear(emb, w, b)
                pseudo = torch.argmax(logits, dim=1)

                emb_list.append(emb.detach().cpu())
                lab_list.append(pseudo.detach().cpu())

        emb_all = torch.cat(emb_list, dim=0) if len(emb_list) else torch.empty((0, int(getattr(self.args, "hidden_dim", 64))))
        lab_all = torch.cat(lab_list, dim=0) if len(lab_list) else torch.empty((0,), dtype=torch.long)
        return emb_all, lab_all

    def _calc_R_score(self, net) -> float:
        emb_all, pseudo_labels = self._embed_R_and_pseudo(net)
        if emb_all.numel() == 0:
            return 0.0
        return self.calculate_cluster_score(emb_all, pseudo_labels)

    def judge_excluded_data(self):
        """
        ★変更点:
          - Rが r_min 未満なら再評価しない
          - baseline(original_score) は1回だけ計算して使い回す
          - Uサンプルは fail>=k で初めて削除（k回拒否までは捨てない）
        """
        if self.data_less_important is None or self.data_less_important.shape[0] <= 1:
            return

        # Rが十分に溜まるまで再評価しない
        if not self._r_ready():
            return

        num_samples = int(self.data_less_important.shape[0])
        bs = int(self.args.mini_batchsize)

        assert self.data_less_important_fail is not None
        assert int(self.data_less_important_fail.shape[0]) == num_samples

        # baseline(R上) を1回だけ
        original_score = self._calc_R_score(self.net)

        delete_indexes = []
        re_eval_total = 0
        move_to_T_total = 0

        for start in range(0, num_samples, bs):
            end = min(start + bs, num_samples)
            test_data_cpu = self.data_less_important[start:end]

            re_eval_total += int(test_data_cpu.size(0))

            flag, label_cpu, weights_cpu = self.validate_train_data(test_data_cpu, original_score)
            if flag:
                self.add_buffer(test_data_cpu, label_cpu, weights_cpu)  # add_bufferがRにも入れる
                move_to_T_total += int(test_data_cpu.size(0))
                delete_indexes.extend(list(range(start, end)))
            else:
                self.data_less_important_fail[start:end] += 1

        # k回拒否されたものだけ削除（=k回までは捨てない）
        over_fail = torch.nonzero(
            self.data_less_important_fail >= int(self.max_rejudge_fail),
            as_tuple=False,
        ).view(-1)
        if over_fail.numel() > 0:
            delete_indexes.extend(over_fail.cpu().tolist())

        delete_indexes = sorted(set(delete_indexes))

        if len(delete_indexes) > 0:
            mask = torch.ones(
                self.data_less_important.size(0),
                dtype=torch.bool,
            )
            mask[delete_indexes] = False

            self.data_less_important = self.data_less_important[mask]
            self.data_less_important_fail = self.data_less_important_fail[mask]

            if self.data_less_important.size(0) == 0:
                self.data_less_important = None
                self.data_less_important_fail = None

        self._step_challenge_total += int(re_eval_total)
        self._step_challenge_to_T += int(move_to_T_total)

    def validate_train_data(self, train_data_cpu, original_score: float):
        """
        train_data_cpu: CPU tensor (B,T,F)
        要件:
          - train_dataで擬似ラベル
          - 5 step学習
          - after_score(R上) が original_score より threshold 以上改善なら採用
        """
        train_data_cpu = ensure_rnn_input(train_data_cpu)

        # Rが十分ない場合はここに来ない設計だが、安全のため
        if not self._r_ready():
            return False, None, None

        net = self._get_rejudge_net()
        optimizer = torch.optim.AdamW(net.parameters(), lr=float(self.args.update_lr))

        try:
            train_data = self._to_device(train_data_cpu.float())

            # 1) 擬似ラベル
            net.eval()
            with torch.inference_mode():
                predicted_logits = net(train_data)
                probs_temp = F.softmax(predicted_logits, dim=1)
                predicted_probs, predicted_label = torch.max(probs_temp, dim=1)

            # 2) 5 step 学習（要件維持）
            net.train()
            if hasattr(net, "flatten_rnn"):
                net.flatten_rnn()
            for _ in range(5):
                logits = net(train_data)
                loss = F.cross_entropy(logits, predicted_label)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

            # 3) after_score（R上）
            after_score = self._calc_R_score(net)

            if after_score - float(original_score) > float(self.args.threshold_rejudge):
                return True, predicted_label.detach().cpu(), predicted_probs.detach().cpu()
            return False, None, None

        except Exception:
            return False, None, None

    # ---------- evaluation (log用途) ----------
    def valid(self, valid_db, net=None):
        if net is None:
            net = self.net
        net.eval()
        if hasattr(net, "flatten_rnn"):
            net.flatten_rnn()
        correct = 0
        total = 0
        with torch.inference_mode():
            for v_data, v_label in valid_db:
                v_data = ensure_rnn_input(v_data.to(self.device).float())
                v_label = v_label.to(self.device).long()

                pred = net(v_data).argmax(dim=1)
                correct += (pred == v_label).sum().item()
                total += v_label.numel()

        return float(correct / max(total, 1))

    # ---------- log accessors / save ----------
    def get_task_usage_log(self):
        return self.task_usage_log

    def get_syllabus_stats(self):
        return self.syllabus_stats

    def save_logs(self, save_dir: str, prefix: str = ""):
        os.makedirs(save_dir, exist_ok=True)

        df_syl = pd.DataFrame(self.get_syllabus_stats())
        syl_name = f"{prefix}syllabus_stats.csv" if prefix else "syllabus_stats.csv"
        df_syl.to_csv(os.path.join(save_dir, syl_name), index=False)

        df_task = _flatten_task_usage_log(self.get_task_usage_log())
        task_name = f"{prefix}task_usage.csv" if prefix else "task_usage.csv"
        df_task.to_csv(os.path.join(save_dir, task_name), index=False)


# ============================================
# OriginalPretain (pretrain: RNN + GRL/DANN)
# ============================================

class OriginalPretain(nn.Module):
    """
    CNN版と同じ戻り値要件:
      meta_train -> (class_loss, domain_loss, domain_acc)
      valid_data -> acc

    base_data は (N,F) or (N,T,F) どちらでもOK（ensure_rnn_inputで吸収）
    data/label/domain はCPU保持し、バッチだけGPUへ
    """
    def __init__(self, input_dim, args, base_data, base_label, device, domain_labels):
        super().__init__()
        self.device = device
        self.args = args

        self.net = RNNNet(
            input_dim=int(input_dim),
            hidden_dim=int(args.hidden_dim),
            num_cls=int(args.num_cls),
        ).to(device)
        self.net.flatten_rnn()

        # keep CPU
        self.data = ensure_rnn_input(torch.from_numpy(base_data).float().cpu())
        self.label = torch.from_numpy(base_label).long().cpu()
        self.domain = torch.from_numpy(domain_labels).long().cpu()

        self.grl_lambda = float(args.grl_lambda)
        self.num_domains = int(self.domain.max().item()) + 1
        self.domain_classifier = nn.Linear(int(args.hidden_dim), self.num_domains).to(device)

        params = list(self.net.parameters()) + list(self.domain_classifier.parameters())
        self.optim = optim.AdamW(params, lr=float(args.pretrain_update_lr))

        counts = torch.bincount(self.label, minlength=int(args.num_cls))
        self.label_weight = (counts.max() / (counts + 1e-6)).float().to(device)

        self.bs = int(args.mini_batchsize)

    def meta_train(self):
        self.net.train()
        self.net.flatten_rnn()
        self.domain_classifier.train()

        N = int(self.data.shape[0])
        perm = torch.randperm(N)

        class_losses, domain_losses, domain_accs = [], [], []

        for i in range(0, N, self.bs):
            idx = perm[i: i + self.bs]

            x_cpu = self.data[idx]
            y_cpu = self.label[idx]
            d_cpu = self.domain[idx]

            x = ensure_rnn_input(x_cpu.float().to(self.device))
            y = y_cpu.long().to(self.device)
            d = d_cpu.long().to(self.device)

            logits = self.net(x)
            class_loss = F.cross_entropy(logits, y, weight=self.label_weight)

            feat = self.net.return_hidden_features(x)
            dom_logits = self.domain_classifier(grad_reverse(feat, self.grl_lambda))
            domain_loss = F.cross_entropy(dom_logits, d)

            loss = class_loss + domain_loss

            self.optim.zero_grad(set_to_none=True)
            loss.backward()
            self.optim.step()

            with torch.inference_mode():
                dom_pred = dom_logits.argmax(dim=1)
                domain_acc = (dom_pred == d).float().mean()

            class_losses.append(class_loss.item())
            domain_losses.append(domain_loss.item())
            domain_accs.append(domain_acc.item())

        return (
            float(np.mean(class_losses)) if len(class_losses) else 0.0,
            float(np.mean(domain_losses)) if len(domain_losses) else 0.0,
            float(np.mean(domain_accs)) if len(domain_accs) else 0.0,
        )

    def valid_data(self, valid_db):
        self.net.eval()
        self.net.flatten_rnn()

        correct = 0
        total = 0
        with torch.inference_mode():
            for x, y in valid_db:
                x = ensure_rnn_input(x.to(self.device).float())
                y = y.to(self.device).long()

                pred = self.net(x).argmax(dim=1)
                correct += (pred == y).sum().item()
                total += y.numel()

        return float(correct / max(total, 1))
