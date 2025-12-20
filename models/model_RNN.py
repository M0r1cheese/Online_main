import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.utils import MetaDataset, batch_filter_softmax, batch_filter_c1, shuffle_data
from torch.utils.data import DataLoader
import numpy as np
import torch.optim as optim
from torch.autograd import Variable
import random
import copy
from sklearn.metrics import silhouette_score
from collections import OrderedDict
import os
import pandas as pd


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

def ensure_rnn_input(x: torch.Tensor) -> torch.Tensor:
    """
    Guarantee RNN input shape (B, T, F).
    If (B, F) -> (B, 1, F)
    """
    if x.dim() == 2:
        return x.unsqueeze(1)
    return x


def _flatten_task_usage_log(task_usage_log):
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

        self.vars = nn.ParameterList()

        self.lstm = nn.LSTM(
            input_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
        )

        for p in self.lstm.parameters():
            self.vars.append(p)

        # stateless functional_call (PyTorch version differences)
        self._functional_call = None
        try:
            # PyTorch 2.0+
            from torch.func import functional_call as _fc  # type: ignore
            self._functional_call = _fc
        except Exception:
            try:
                # PyTorch 1.13+
                from torch.nn.utils.stateless import functional_call as _fc  # type: ignore
                self._functional_call = _fc
            except Exception:
                self._functional_call = None

    # ★ 追加: cuDNN 最適化（警告対策）
    def flatten_parameters(self):
        try:
            if next(self.lstm.parameters()).is_cuda:
                self.lstm.flatten_parameters()
        except Exception:
            pass

    def forward(self, x, params=None):
        x = ensure_rnn_input(x)

        # params: list of tensors in the same order as self.lstm.named_parameters()
        if params is None:
            out, (h_n, _) = self.lstm(x)
            return h_n[-1]  # (B, hidden_dim)

        # ---- FIX: do NOT assign via .data (breaks graph). Use functional_call instead. ----
        if self._functional_call is None:
            # fallback: if functional_call is unavailable, ignore params
            out, (h_n, _) = self.lstm(x)
            return h_n[-1]

        param_dict = OrderedDict()
        for (name, _), v in zip(self.lstm.named_parameters(), params):
            param_dict[name] = v

        out, (h_n, _) = self._functional_call(self.lstm, param_dict, (x,))
        return h_n[-1]  # (B, hidden_dim)

    def parameters(self):
        return self.vars


class Classifier(nn.Module):
    def __init__(self, hidden_dim, num_cls):
        super().__init__()
        self.vars = nn.ParameterList()

        w = nn.Parameter(torch.randn(num_cls, hidden_dim))
        b = nn.Parameter(torch.zeros(num_cls))
        self.vars.extend([w, b])

    def forward(self, x, params=None):
        if params is None:
            params = self.vars
        w, b = params
        return F.linear(x, w, b)

    def parameters(self):
        return self.vars


class RNNNet(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_cls):
        super().__init__()

        self.feat = FeatureExtractorRNN(input_dim, hidden_dim)
        self.cls = Classifier(hidden_dim, num_cls)

        self.vars = nn.ParameterList()
        self.vars.extend(self.feat.parameters())
        self.vars.extend(self.cls.parameters())

        self._n_cls_params = 2  # classifier params: (w,b)

    # ★ 追加: cuDNN 最適化（警告対策）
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
        return self.feat(x, params[:-self._n_cls_params])

    def parameters(self):
        return self.vars


# ============================================
# Meta_Learner (オンライン LRCOMF 本体)
# ============================================

class Meta_Learner(nn.Module):
    @staticmethod
    def pad_time_dim(x, target_T):
        B, T, F = x.shape
        if T == target_T:
            return x
        pad = torch.zeros(
            (B, target_T - T, F),
            device=x.device,
            dtype=x.dtype,
        )
        return torch.cat([x, pad], dim=1)

    def __init__(self, args, net, base_data, base_label, regular_data):
        super(Meta_Learner, self).__init__()

        # --------------------------------------------------
        # FIX: args.support / args.query が無い場合に補う
        # --------------------------------------------------
        support = getattr(args, "support", None)
        if support is None:
            support = getattr(args, "n_support", None)
        if support is None:
            support = getattr(args, "support_size", None)
        if support is None:
            support = max(1, int(getattr(args, "mini_batchsize", 2)) - 1)

        query = getattr(args, "query", None)
        if query is None:
            query = getattr(args, "n_query", None)
        if query is None:
            query = getattr(args, "query_size", None)
        if query is None:
            query = 1

        support = int(support)
        query = int(query)

        setattr(args, "support", support)
        setattr(args, "query", query)

        self.support = support
        self.query = query
        # --------------------------------------------------

        self.base_data = torch.from_numpy(base_data).to(args.device).float()
        self.base_label = torch.from_numpy(base_label).to(args.device).long()

        self.regular_data = torch.from_numpy(regular_data).to(args.device).float()

        self.net = net.to(args.device)
        self.args = args

        # ★ 追加: cuDNN 最適化（警告対策）
        if hasattr(self.net, "flatten_rnn"):
            self.net.flatten_rnn()

        self.label_distribution = self.get_prior_label_distribution()

        self.task_data_buffer = []
        self.task_label_buffer = []
        self.task_weight_buffer = []
        self.task_data_buffer.append(self.base_data)
        self.task_label_buffer.append(self.base_label)
        self.task_weight_buffer.append(
            torch.from_numpy(np.array([1 for _ in range(len(self.base_label))]))
            .to(args.device)
            .float()
        )

        # U: 再評価待ちサンプル
        self.data_less_important = None
        # U 内サンプルごとの「再評価失敗回数」カウンタ
        self.data_less_important_fail = None

        self.task_count = 0

        self.meta_optim = optim.AdamW(self.net.parameters(), lr=args.update_lr, weight_decay=0.0001)

        self.original_centroid = self.compute_centroid(self.base_data, self.base_label)

        self.max_time_interval = args.rejudge_interval
        self.time_interval = copy.deepcopy(self.max_time_interval)

        # U サンプル削除条件: 何回再評価に失敗したら削除するか
        self.max_rejudge_fail = getattr(args, "max_rejudge_fail", 4)

        # タスク使用数ログ
        self.task_usage_log = []

        # サンプルジャッジ / チャレンジ統計
        self.syllabus_stats = []
        self._step_judge_total = 0
        self._step_judge_to_T = 0
        self._step_challenge_total = 0
        self._step_challenge_to_T = 0
        self._current_step = -1

    # --------------------------------------------------
    # 統計用ヘルパ
    # --------------------------------------------------
    def _reset_step_counters(self):
        self._step_judge_total = 0
        self._step_judge_to_T = 0
        self._step_challenge_total = 0
        self._step_challenge_to_T = 0

    def _record_step_stats(self):
        judge_ratio = (self._step_judge_to_T / self._step_judge_total) if self._step_judge_total > 0 else 0.0
        challenge_ratio = (self._step_challenge_to_T / self._step_challenge_total) if self._step_challenge_total > 0 else 0.0

        self.syllabus_stats.append(
            {
                "step": int(self._current_step),
                "judge_total": int(self._step_judge_total),
                "judge_to_T": int(self._step_judge_to_T),
                "judge_ratio": float(judge_ratio),
                "challenge_total": int(self._step_challenge_total),
                "challenge_to_T": int(self._step_challenge_to_T),
                "challenge_ratio": float(challenge_ratio),
            }
        )

    # --------------------------------------------------

    def generate_weights(self, video_data):
        self.net.eval()
        with torch.no_grad():
            video_data = ensure_rnn_input(video_data)
            query_fea = self.net.return_hidden_features(video_data)
            query_logits = self.net(video_data)
            probs = F.softmax(query_logits, dim=1)
            weights, predicted_label = torch.max(probs, dim=1)
        return probs, weights, predicted_label, query_fea

    def generate_prototype_weight(self, features, temperature=1.0):
        features = features.unsqueeze(1)  # [batchsize, 1, dim]
        prototypes = self.original_centroid.unsqueeze(0)  # [1, num_cls, dim]
        dists = torch.norm(features - prototypes, dim=2)
        weights = F.softmax(-dists / temperature, dim=1)
        return weights

    def judge_sample(self, video_data):
        video_data = ensure_rnn_input(video_data)

        probs, weights, predicted_label, query_fea = self.generate_weights(video_data)
        threshold_logits = self.args.threshold_logits

        prototype_weight = self.generate_prototype_weight(query_fea)
        pro_weights = probs * prototype_weight
        conf, pro_predicted_label = torch.max(pro_weights, dim=1)

        mask2 = batch_filter_softmax(conf, threshold_logits)

        # サンプルジャッジ統計
        n_total = len(mask2)
        n_T = int(mask2.sum().item()) if isinstance(mask2, torch.Tensor) else int(sum(mask2))
        self._step_judge_total += n_total
        self._step_judge_to_T += n_T

        inv_mask = [not x for x in mask2]

        selected_data = video_data[mask2, :]
        selected_label = pro_predicted_label[mask2]
        selected_weights = conf[mask2]

        excluded_data = video_data[inv_mask, :]

        self.add_buffer(selected_data, selected_label, selected_weights)
        self.add_excluded_data(excluded_data)

    def add_buffer(self, selected_data, selected_label, selected_weights):
        if selected_data is None or selected_data.size(0) == 0:
            return

        selected_data = ensure_rnn_input(selected_data)

        if len(self.task_data_buffer) == 0 or self.task_count == 0:
            self.task_data_buffer.append(selected_data)
            self.task_label_buffer.append(selected_label)
            self.task_weight_buffer.append(selected_weights)
        else:
            old = self.task_data_buffer[-1]

            T_old = old.size(1)
            T_new = selected_data.size(1)
            T_max = max(T_old, T_new)

            old = self.pad_time_dim(old, T_max)
            selected_data = self.pad_time_dim(selected_data, T_max)

            self.task_data_buffer[-1] = torch.cat((old, selected_data), dim=0)
            self.task_label_buffer[-1] = torch.hstack((self.task_label_buffer[-1], selected_label))
            self.task_weight_buffer[-1] = torch.hstack((self.task_weight_buffer[-1], selected_weights))

        self.task_count += len(selected_label)
        if self.task_count > self.args.buffer_size:
            self.task_count = 0

    def add_excluded_data(self, excluded_data):
        if excluded_data is None or excluded_data.size(0) == 0:
            return

        excluded_data = ensure_rnn_input(excluded_data)

        # --- RNN: 時系列長を揃える ---
        if self.data_less_important is not None:
            T_old = self.data_less_important.size(1)
            T_new = excluded_data.size(1)
            T_max = max(T_old, T_new)

            self.data_less_important = self.pad_time_dim(self.data_less_important, T_max)
            excluded_data = self.pad_time_dim(excluded_data, T_max)

        new_fail = torch.zeros(
            excluded_data.size(0),
            dtype=torch.long,
            device=self.args.device,
        )

        if self.data_less_important is None:
            self.data_less_important = excluded_data
            self.data_less_important_fail = new_fail
        else:
            self.data_less_important = torch.cat((self.data_less_important, excluded_data), dim=0)
            self.data_less_important_fail = torch.cat((self.data_less_important_fail, new_fail), dim=0)

    def calculate_classify_loss(self, output, target, weight=None, softmax=True):
        if softmax:
            prob_p = F.softmax(output, dim=-1)
        else:
            prob_p = output / output.sum(1, keepdim=True)

        prob_q = Variable(torch.FloatTensor(prob_p.size()).fill_(0)).to(self.args.device)
        prob_q.scatter_(1, target.unsqueeze(1), torch.ones(prob_p.size(0), 1).to(self.args.device))

        if softmax:
            loss = -(prob_q * F.log_softmax(output, dim=1)).sum(1)
        else:
            loss = -(prob_q * prob_p.log()).sum(1)

        if weight is not None:
            weighted_loss = (loss * weight).sum() / (weight.sum() + 1e-6)
        else:
            weighted_loss = loss.mean()

        return weighted_loss

    def compute_centroid(self, base_data, base_label):
        self.net.eval()
        with torch.no_grad():
            base_data = ensure_rnn_input(base_data)
            base_feature = self.net.return_hidden_features(base_data)

        base_label_one_hot = F.one_hot(base_label, self.args.num_cls).float()
        source_cen = torch.matmul(base_label_one_hot.transpose(0, 1), base_feature)
        source_centroid = (source_cen.t() / base_label_one_hot.sum(dim=0)).t()
        return source_centroid

    def sample_task_early(self):
        indexes = [i for i in range(len(self.task_label_buffer))]
        weight_list = [1 / t for t in range(1, len(self.task_label_buffer) + 1)]
        task_idx = random.choices(indexes, weights=weight_list, k=1)[0]
        task_data = self.task_data_buffer[task_idx]
        task_label = self.task_label_buffer[task_idx]
        task_weight = self.task_weight_buffer[task_idx]
        return task_data, task_label, task_weight, task_idx

    def sample_task_late(self):
        n = len(self.task_label_buffer)
        indexes = [i for i in range(n)]
        weight_list = [1.0 / (n - i) for i in range(n)]
        task_idx = random.choices(indexes, weights=weight_list, k=1)[0]
        task_data = self.task_data_buffer[task_idx]
        task_label = self.task_label_buffer[task_idx]
        task_weight = self.task_weight_buffer[task_idx]
        return task_data, task_label, task_weight, task_idx

    def sample_task_uniform(self):
        n = len(self.task_label_buffer)
        indexes = [i for i in range(n)]
        task_idx = random.choices(indexes, k=1)[0]
        task_data = self.task_data_buffer[task_idx]
        task_label = self.task_label_buffer[task_idx]
        task_weight = self.task_weight_buffer[task_idx]
        return task_data, task_label, task_weight, task_idx

    def sample_datapoints(self, data, label, weight):
        if data is None:
            return None, None, None

        if data.shape[0] > self.args.mini_batchsize:
            select_indexes = random.sample([i for i in range(data.shape[0])], self.args.mini_batchsize)
            select_data = data[select_indexes, :]
            select_label = label[select_indexes]
            select_weight = weight[select_indexes]

        elif self.support + 1 < data.shape[0]:
            select_data = data
            select_label = label
            select_weight = weight
        else:
            select_data = None
            select_label = None
            select_weight = None

        return select_data, select_label, select_weight

    def get_prior_label_distribution(self):
        num_classes = self.args.num_cls
        counts = torch.bincount(self.base_label, minlength=num_classes)
        class_prior = counts.float() / counts.sum()
        return class_prior

    def online_update(self, video_data, video_label, t):
        self._reset_step_counters()
        self._current_step = int(t)

        video_data = torch.from_numpy(video_data).to(self.args.device).float()
        video_label = torch.from_numpy(video_label).to(self.args.device).long()

        video_data = ensure_rnn_input(video_data)

        self.judge_sample(video_data)
        self.meta_update(step_idx=t + 1)

        self._record_step_stats()

    def meta_update(self, step_idx=None):
        self.net.train()

        if step_idx is not None:
            step_task_counts = {}

        if self.args.use_meta_online:
            total_loss = 0
            for _ in range(self.args.N_update_test):
                task_data, task_label, task_weight, task_id = self.sample_task_early()

                if step_idx is not None:
                    step_task_counts[task_id] = step_task_counts.get(task_id, 0) + 1

                tr_x, tr_y, tr_w = self.sample_datapoints(task_data, task_label, task_weight)
                if tr_x is None:
                    continue

                # support/query split
                spts_x = tr_x[: self.support, :]
                spts_y = tr_y[: self.support]
                spts_w = tr_w[: self.support]
                qry_x = tr_x[self.support :, :]
                qry_y = tr_y[self.support :]
                qry_w = tr_w[self.support :]

                logits = self.net(spts_x)
                loss = self.calculate_classify_loss(logits, spts_y, spts_w)

                grad = torch.autograd.grad(loss, self.net.parameters(), create_graph=False)
                fast_weights = [p - self.args.meta_lr * g for g, p in zip(grad, self.net.parameters())]

                for _ in range(1, self.args.inner_step):
                    logits = self.net(spts_x, fast_weights)
                    loss = self.calculate_classify_loss(logits, spts_y, spts_w)
                    grad = torch.autograd.grad(loss, fast_weights, create_graph=False)
                    fast_weights = [p - self.args.meta_lr * g for g, p in zip(grad, fast_weights)]

                query_logits = self.net(qry_x, fast_weights)
                query_loss = self.calculate_classify_loss(query_logits, qry_y, qry_w)
                total_loss += query_loss

            if total_loss != 0:
                self.meta_optim.zero_grad()
                total_loss.backward()
                self.meta_optim.step()

        else:
            for _ in range(self.args.N_update_test):
                task_data, task_label, task_weight, task_id = self.sample_task_early()

                if step_idx is not None:
                    step_task_counts[task_id] = step_task_counts.get(task_id, 0) + 1

                tr_x, tr_y, tr_w = self.sample_datapoints(task_data, task_label, task_weight)
                if tr_x is None:
                    continue

                logits = self.net(tr_x)
                loss = self.calculate_classify_loss(logits, tr_y, tr_w)

                self.meta_optim.zero_grad()
                loss.backward()
                self.meta_optim.step()

        if step_idx is not None:
            cleaned_counts = {int(k): int(v) for k, v in step_task_counts.items()}
            self.task_usage_log.append({"step": int(step_idx), "task_counts": cleaned_counts})

        self.time_interval -= 1
        if self.time_interval == 0:
            self.time_interval = copy.deepcopy(self.max_time_interval)
            self.judge_excluded_data()

    def calculate_model_score(self, logits, class_distribution):
        probs = F.softmax(logits, dim=1)
        avg_prob = probs.mean(dim=0)

        eps = 1e-8
        avg_prob = (avg_prob + eps) / (avg_prob.sum() + eps)
        class_prob = (class_distribution + eps)
        class_prob = class_prob / class_prob.sum()

        kl_div = torch.sum(avg_prob * torch.log(avg_prob / class_prob))
        entropy = -torch.sum(probs * torch.log(probs + eps), dim=1).mean()

        M_corr = -kl_div - entropy
        return float(M_corr)

    def calculate_cluster_score(self, features, pseudo_labels):
        features = features.detach().cpu().numpy()
        pseudo_labels = pseudo_labels.detach().cpu().numpy()
        score = silhouette_score(features, pseudo_labels)
        return score

    def judge_excluded_data(self):
        if self.data_less_important is None or self.data_less_important.shape[0] <= 1:
            return

        num_samples = self.data_less_important.shape[0]
        bs = self.args.mini_batchsize

        assert self.data_less_important_fail is not None
        assert self.data_less_important_fail.shape[0] == num_samples

        delete_indexes = []

        re_eval_total = 0
        move_to_T_total = 0

        for start in range(0, num_samples, bs):
            end = min(start + bs, num_samples)
            test_data = self.data_less_important[start:end, :]

            re_eval_total += test_data.size(0)

            flag, label, weights = self.validate_train_data(test_data)
            if flag:
                self.add_buffer(test_data, label, weights)
                move_to_T_total += test_data.size(0)
                delete_indexes.extend(list(range(start, end)))
            else:
                self.data_less_important_fail[start:end] += 1

        over_fail = torch.nonzero(
            self.data_less_important_fail >= self.max_rejudge_fail,
            as_tuple=False,
        ).view(-1)
        if over_fail.numel() > 0:
            delete_indexes.extend(over_fail.cpu().tolist())

        delete_indexes = sorted(set(delete_indexes))

        if len(delete_indexes) > 0:
            mask = torch.ones(
                self.data_less_important.size(0),
                dtype=torch.bool,
                device=self.args.device,
            )
            mask[delete_indexes] = False

            self.data_less_important = self.data_less_important[mask]
            self.data_less_important_fail = self.data_less_important_fail[mask]

            if self.data_less_important.size(0) == 0:
                self.data_less_important = None
                self.data_less_important_fail = None

        self._step_challenge_total += int(re_eval_total)
        self._step_challenge_to_T += int(move_to_T_total)

    def validate_train_data(self, train_data):
        train_data = ensure_rnn_input(train_data)

        net = copy.deepcopy(self.net)
        # ★ 追加: deepcopy 後に cuDNN 最適化（警告対策）
        if hasattr(net, "flatten_rnn"):
            net.flatten_rnn()

        optimizer = torch.optim.AdamW(net.parameters(), lr=self.args.update_lr)

        try:
            net.eval()
            with torch.no_grad():
                predicted_logits = net(train_data)
                predicted_probs_temp = F.softmax(predicted_logits, dim=1)
                predicted_probs, predicted_label = torch.max(predicted_probs_temp, dim=1)

                regular_data = ensure_rnn_input(self.regular_data)
                regular_logits = net(regular_data)
                embeddings = net.return_hidden_features(regular_data)
                pseudo_labels = torch.argmax(regular_logits, dim=1)

                original_score = self.calculate_cluster_score(embeddings, pseudo_labels)

            net.train()
            for _ in range(5):
                logits = net(train_data)
                loss = F.cross_entropy(logits, predicted_label)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            net.eval()
            with torch.no_grad():
                regular_data = ensure_rnn_input(self.regular_data)
                regular_logits = net(regular_data)
                embeddings = net.return_hidden_features(regular_data)
                pseudo_labels = torch.argmax(regular_logits, dim=1)

                after_score = self.calculate_cluster_score(embeddings, pseudo_labels)

            if after_score - original_score > self.args.threshold_rejudge:
                return True, predicted_label, predicted_probs
            else:
                return False, None, None
        except Exception:
            return False, None, None

    def valid(self, valid_db, net=None):
        if net is None:
            net = self.net
        net.eval()
        acc_list = []
        for v_data, v_label in valid_db:
            v_data = ensure_rnn_input(v_data.to(self.args.device).float())
            v_label = v_label.to(self.args.device).long()
            logits = net(v_data)
            pred = torch.argmax(logits, dim=-1)
            acc = torch.eq(pred, v_label).sum() / len(v_label)
            acc_list.append(acc.detach().cpu().numpy())
        return float(np.mean(acc_list))

    def valid_dreamer(self, data_list, label_list):
        data_list = np.concatenate(data_list, axis=0)
        label_list = np.concatenate(label_list, axis=0)
        valid_db = DataLoader(
            MetaDataset(data_list, label_list),
            batch_size=self.args.valid_batchsize,
            shuffle=True,
        )
        acc_list = []
        self.net.eval()
        with torch.no_grad():
            for v_data, v_label in valid_db:
                v_data = ensure_rnn_input(v_data.to(self.args.device).float())
                v_label = v_label.to(self.args.device).long()
                pred = torch.argmax(self.net(v_data), dim=-1)
                acc = torch.eq(pred, v_label).sum() / len(v_label)
                acc_list.append(acc.detach().cpu().data)
        return float(np.mean(acc_list))

    # -----------------------------
    # log accessors
    # -----------------------------
    def get_task_usage_log(self):
        return self.task_usage_log

    def get_syllabus_stats(self):
        return self.syllabus_stats

    # -----------------------------
    # ★ model 側で保存できるようにする（main と同じ思想）
    # -----------------------------
    def save_logs(self, save_dir: str, prefix: str = ""):
        """
        save_dir:
          subject_XX のようなディレクトリ
        prefix:
          ファイル名に付けたい接頭辞（基本は空でOK）
        """
        os.makedirs(save_dir, exist_ok=True)

        # syllabus
        df_syl = pd.DataFrame(self.get_syllabus_stats())
        syl_name = f"{prefix}syllabus_stats.csv" if prefix else "syllabus_stats.csv"
        df_syl.to_csv(os.path.join(save_dir, syl_name), index=False)

        # task usage (flatten)
        df_task = _flatten_task_usage_log(self.get_task_usage_log())
        task_name = f"{prefix}task_usage.csv" if prefix else "task_usage.csv"
        df_task.to_csv(os.path.join(save_dir, task_name), index=False)


# ============================================
# OriginalPretain (通常の事前学習 + DANN)
# ============================================

class OriginalPretain(nn.Module):
    """
    通常の事前学習（RNN + DANN）
    """
    def __init__(self, input_dim, args, base_data, base_label, device, domain_labels):
        super().__init__()

        self.device = device

        self.net = RNNNet(
            input_dim=input_dim,
            hidden_dim=args.hidden_dim,
            num_cls=args.num_cls,
        ).to(device)

        # ★ 追加: 初期化直後に cuDNN 最適化（警告対策）
        self.net.flatten_rnn()

        self.data = torch.from_numpy(base_data).to(device).float()   # (N,T,F)
        self.label = torch.from_numpy(base_label).to(device).long()
        self.domain = torch.from_numpy(domain_labels).to(device).long()

        self.grl_lambda = args.grl_lambda
        self.num_domains = int(self.domain.max().item()) + 1

        self.domain_classifier = nn.Linear(args.hidden_dim, self.num_domains).to(device)

        params = list(self.net.parameters()) + list(self.domain_classifier.parameters())
        self.optim = optim.AdamW(params, lr=args.pretrain_update_lr)

        counts = torch.bincount(self.label)
        self.label_weight = counts.max() / (counts + 1e-6)

        self.bs = args.mini_batchsize

    def meta_train(self):
        # ★ 追加: ループ前に cuDNN 最適化（警告対策）
        self.net.flatten_rnn()

        self.net.train()
        self.domain_classifier.train()

        perm = torch.randperm(len(self.data), device=self.device)
        class_losses, domain_losses, domain_accs = [], [], []

        for i in range(0, len(self.data), self.bs):
            idx = perm[i:i + self.bs]
            x, y, d = self.data[idx], self.label[idx], self.domain[idx]

            x = ensure_rnn_input(x)

            logits = self.net(x)
            class_loss = F.cross_entropy(logits, y, weight=self.label_weight)

            feat = self.net.return_hidden_features(x)
            dom_logits = self.domain_classifier(grad_reverse(feat, self.grl_lambda))
            domain_loss = F.cross_entropy(dom_logits, d)

            loss = class_loss + domain_loss

            self.optim.zero_grad()
            loss.backward()
            self.optim.step()

            with torch.no_grad():
                dom_pred = dom_logits.argmax(dim=1)
                domain_acc = (dom_pred == d).float().mean()

            class_losses.append(class_loss.item())
            domain_losses.append(domain_loss.item())
            domain_accs.append(domain_acc.item())

        return (
            float(np.mean(class_losses)),
            float(np.mean(domain_losses)),
            float(np.mean(domain_accs)),
        )

    def valid_data(self, valid_db):
        # ★ 追加: 評価前にも一応（警告対策）
        self.net.flatten_rnn()

        self.net.eval()
        accs = []
        with torch.no_grad():
            for x, y in valid_db:
                x = ensure_rnn_input(x.to(self.device).float())
                y = y.to(self.device).long()
                pred = self.net(x).argmax(dim=1)
                accs.append((pred == y).float().mean().item())
        return float(np.mean(accs))
