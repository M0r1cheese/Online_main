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


class FeatureExtractor(nn.Module):
    def __init__(self, input_dim):
        super(FeatureExtractor, self).__init__()

        self.vars = nn.ParameterList()
        self.bn_vars = nn.ParameterList()

        # The first Linear layer
        weight = nn.Parameter(torch.ones(256, input_dim))
        nn.init.kaiming_normal_(weight)
        bias = nn.Parameter(torch.zeros(256))
        self.vars.extend([weight, bias])

        # the first batch normal
        weight = nn.Parameter(torch.ones(256))
        bias = nn.Parameter(torch.zeros(256))
        self.vars.extend([weight, bias])

        weight = nn.Parameter(torch.zeros(256), requires_grad=False)
        bias = nn.Parameter(torch.zeros(256), requires_grad=False)
        self.bn_vars.extend([weight, bias])

        # the second linear layer
        weight = nn.Parameter(torch.ones(128, 256))
        nn.init.kaiming_normal_(weight)
        bias = nn.Parameter(torch.zeros(128))
        self.vars.extend([weight, bias])

        # the second batch normal
        weight = nn.Parameter(torch.ones(128))
        bias = nn.Parameter(torch.zeros(128))
        self.vars.extend([weight, bias])

        weight = nn.Parameter(torch.zeros(128), requires_grad=False)
        bias = nn.Parameter(torch.zeros(128), requires_grad=False)
        self.bn_vars.extend([weight, bias])

        # the third linear layer
        weight = nn.Parameter(torch.ones(64, 128))
        nn.init.kaiming_normal_(weight)
        bias = nn.Parameter(torch.zeros(64))
        self.vars.extend([weight, bias])

        # the third batch normal
        weight = nn.Parameter(torch.ones(64))
        bias = nn.Parameter(torch.zeros(64))
        self.vars.extend([weight, bias])

        weight = nn.Parameter(torch.zeros(64), requires_grad=False)
        bias = nn.Parameter(torch.zeros(64), requires_grad=False)
        self.bn_vars.extend([weight, bias])

    def forward(self, x, params=None, is_train=True):
        if params is None:
            params = self.vars

        weight, bias = params[0], params[1]  # Linear 1
        enc_x1 = F.linear(x, weight=weight, bias=bias)
        weight, bias = params[2], params[3]  # BatchNorm 1
        enc_x1 = F.batch_norm(
            enc_x1,
            weight=weight,
            bias=bias,
            running_mean=self.bn_vars[0],
            running_var=self.bn_vars[1],
            training=is_train,
        )
        enc_x1 = F.relu(enc_x1, inplace=True)

        weight, bias = params[4], params[5]
        enc_x2 = F.linear(enc_x1, weight=weight, bias=bias)
        weight, bias = params[6], params[7]
        enc_x2 = F.batch_norm(
            enc_x2,
            running_mean=self.bn_vars[2],
            running_var=self.bn_vars[3],
            weight=weight,
            bias=bias,
            training=is_train,
        )
        enc_x2 = F.relu(enc_x2, inplace=True)

        weight, bias = params[8], params[9]
        enc_x3 = F.linear(enc_x2, weight=weight, bias=bias)
        weight, bias = params[10], params[11]
        enc_x3 = F.batch_norm(
            enc_x3,
            running_mean=self.bn_vars[4],
            running_var=self.bn_vars[5],
            weight=weight,
            bias=bias,
            training=is_train,
        )
        enc_x3 = F.relu(enc_x3, inplace=True)

        return enc_x3

    def parameters(self):
        return self.vars


class Classifier(nn.Module):
    def __init__(self, num_cls):
        super(Classifier, self).__init__()

        self.vars = nn.ParameterList()

        # the classifier
        weight = nn.Parameter(torch.ones(num_cls, 64))
        bias = nn.Parameter(torch.zeros(num_cls))
        self.vars.extend([weight, bias])

    def forward(self, x_input, params=None):
        if params is None:
            params = self.vars

        weight, bias = params[0], params[1]
        output = F.linear(x_input, weight=weight, bias=bias)
        return output

    def parameters(self):
        return self.vars


class DNN(nn.Module):
    def __init__(self, input_dim, num_cls):
        super(DNN, self).__init__()

        self.vars = nn.ParameterList()

        self.feature_extractor = FeatureExtractor(input_dim)
        self.vars.extend(self.feature_extractor.parameters())

        self.classifier = Classifier(num_cls)
        self.vars.extend(self.classifier.parameters())

    def forward(self, x, params=None):
        if params is None:
            params = self.vars
        enc_x = self.feature_extractor(x, params[:-2])
        output = self.classifier(enc_x, params[-2:])
        return output

    def return_hidden_features(self, x, params=None):
        if params is None:
            params = self.vars
        enc_x = self.feature_extractor(x, params[:-2])
        return enc_x

    def parameters(self):
        return self.vars


class Meta_Learner(nn.Module):
    """
    task sampling を args.task_sampler で切替可能にした版
      - args.task_sampler in {"early","late","uniform"}
      - meta_update 内で自動的に sample_task_* を切替
    """
    def __init__(self, args, net, base_data, base_label, regular_data):
        super(Meta_Learner, self).__init__()

        self.base_data = torch.from_numpy(base_data).to(args.device).float()
        self.base_label = torch.from_numpy(base_label).to(args.device).long()

        self.regular_data = torch.from_numpy(regular_data).to(args.device).float()

        self.net = net.to(args.device)
        self.args = args

        # ===== NEW: sampler selection =====
        self.task_sampler = str(getattr(args, "task_sampler", "uniform")).lower()
        if self.task_sampler not in ["early", "late", "uniform"]:
            self.task_sampler = "uniform"
        # =================================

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

        self.data_less_important = None

        self.task_count = 0

        self.meta_optim = optim.AdamW(self.net.parameters(), lr=args.update_lr, weight_decay=0.0001)

        self.original_centroid = self.compute_centroid(self.base_data, self.base_label)

        self.max_time_interval = args.rejudge_interval
        self.time_interval = copy.deepcopy(self.max_time_interval)

        # ★ タスク使用数ログ
        self.task_usage_log = []

        # ==================================================
        # ★ サンプルジャッジ / チャレンジ統計用
        # ==================================================
        self.syllabus_stats = []
        self._step_judge_total = 0
        self._step_judge_to_T = 0
        self._step_challenge_total = 0
        self._step_challenge_to_T = 0
        self._current_step = -1
        # ==================================================

    # --------------------------------------------------
    # NEW: sampler dispatch
    # --------------------------------------------------
    def _sample_task(self):
        """
        args.task_sampler に応じてタスクサンプル方法を切替。
        return: task_data, task_label, task_weight, task_id
        """
        if self.task_sampler == "early":
            return self.sample_task_early()
        if self.task_sampler == "late":
            return self.sample_task_late()
        return self.sample_task_uniform()
    # --------------------------------------------------

    # --------------------------------------------------
    # 統計用ヘルパ
    # --------------------------------------------------
    def _reset_step_counters(self):
        self._step_judge_total = 0
        self._step_judge_to_T = 0
        self._step_challenge_total = 0
        self._step_challenge_to_T = 0

    def _record_step_stats(self):
        if self._step_judge_total > 0:
            judge_ratio = self._step_judge_to_T / self._step_judge_total
        else:
            judge_ratio = 0.0

        if self._step_challenge_total > 0:
            challenge_ratio = self._step_challenge_to_T / self._step_challenge_total
        else:
            challenge_ratio = 0.0

        self.syllabus_stats.append(
            {
                "step": int(self._current_step),
                "judge_total": int(self._step_judge_total),
                "judge_to_T": int(self._step_judge_to_T),
                "judge_ratio": float(judge_ratio),
                "challenge_total": int(self._step_challenge_total),
                "challenge_to_T": int(self._step_challenge_to_T),
                "challenge_ratio": float(challenge_ratio),
                # 参考: 実験ログで sampler も見たい場合
                "task_sampler": str(self.task_sampler),
            }
        )

    # --------------------------------------------------

    def generate_weights(self, video_data):
        self.net.eval()
        with torch.no_grad():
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
        probs, weights, predicted_label, query_fea = self.generate_weights(video_data)

        threshold_logits = self.args.threshold_logits

        prototype_weight = self.generate_prototype_weight(query_fea)
        pro_weights = probs * prototype_weight
        conf, pro_predicted_label = torch.max(pro_weights, dim=1)

        mask2 = batch_filter_softmax(conf, threshold_logits)

        # ===== サンプルジャッジ統計の更新 (input → T) =====
        n_total = len(mask2)
        if isinstance(mask2, torch.Tensor):
            n_T = int(mask2.sum().item())
        else:
            n_T = int(sum(mask2))
        self._step_judge_total += n_total
        self._step_judge_to_T += n_T
        # =============================================

        inv_mask = [not x for x in mask2]

        selected_data = video_data[mask2, :]
        selected_label = pro_predicted_label[mask2]
        selected_weights = conf[mask2]

        excluded_data = video_data[inv_mask, :]

        self.add_buffer(selected_data, selected_label, selected_weights)
        self.add_excluded_data(excluded_data)

    def add_buffer(self, selected_data, selected_label, selected_weights):
        if self.task_count == 0:
            self.task_data_buffer.append(selected_data)
            self.task_label_buffer.append(selected_label)
            self.task_weight_buffer.append(selected_weights)
        else:
            self.task_data_buffer[-1] = torch.cat((self.task_data_buffer[-1], selected_data), dim=0)
            self.task_label_buffer[-1] = torch.hstack((self.task_label_buffer[-1], selected_label))
            self.task_weight_buffer[-1] = torch.hstack((self.task_weight_buffer[-1], selected_weights))

        self.task_count += len(selected_label)
        if self.task_count > self.args.buffer_size:
            self.task_count = 0

    def add_excluded_data(self, excluded_data):
        if self.data_less_important is None:
            self.data_less_important = excluded_data
        else:
            self.data_less_important = torch.cat((self.data_less_important, excluded_data), dim=0)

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
            base_feature = self.net.return_hidden_features(base_data)

        base_label_one_hot = F.one_hot(base_label, self.args.num_cls).float()
        source_cen = torch.matmul(base_label_one_hot.transpose(0, 1), base_feature)
        source_centroid = (source_cen.t() / base_label_one_hot.sum(dim=0)).t()

        return source_centroid

    def update_centroid(self):
        if len(self.task_data_buffer) > 1:
            for i in range(len(self.task_data_buffer)):
                if i == 0:
                    base_data = self.task_data_buffer[i]
                    base_label = self.task_label_buffer[i]
                    base_weight = self.task_weight_buffer[i]
                else:
                    base_data = torch.cat((base_data, self.task_data_buffer[i]), dim=0)
                    base_label = torch.hstack((base_label, self.task_label_buffer[i]))
                    base_weight = torch.hstack((base_weight, self.task_weight_buffer[i]))
            self.net.eval()
            with torch.no_grad():
                base_features = self.net.return_hidden_features(base_data)

            base_weight = base_weight.view([-1, 1])  # [batch_size, 1]
            base_label_one_hot = F.one_hot(base_label, self.args.num_cls).float()

            weighted_features = base_features * base_weight

            source_cen = torch.matmul(base_label_one_hot.transpose(0, 1), weighted_features)
            class_weight_sum = torch.matmul(base_label_one_hot.T, base_weight)  # [C, 1]
            class_weight_sum = class_weight_sum + 1e-8

            source_centroid = source_cen / class_weight_sum  # [C, D]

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
        if data.shape[0] > self.args.mini_batchsize:
            select_indexes = random.sample(
                [i for i in range(data.shape[0])], self.args.mini_batchsize
            )
            select_data = data[select_indexes, :]
            select_label = label[select_indexes]
            select_weight = weight[select_indexes]
        elif self.args.support + 1 < data.shape[0]:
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

        self.judge_sample(video_data)
        self.meta_update(step_idx=t + 1)

        self._record_step_stats()

    def meta_update(self, step_idx=None):
        """
        step_idx: オンライン学習ステップ番号 (task_usage_log 用; 1..T)
        """
        self.net.train()

        if step_idx is not None:
            step_task_counts = {}

        if self.args.use_meta_online:
            total_loss = 0
            for _ in range(self.args.N_update_test):
                # ★ sampler 切替
                task_data, task_label, task_weight, task_id = self._sample_task()

                if step_idx is not None:
                    step_task_counts[task_id] = step_task_counts.get(task_id, 0) + 1

                tr_x, tr_y, tr_w = self.sample_datapoints(task_data, task_label, task_weight)

                if tr_x is not None and tr_y is not None:
                    spts_x = tr_x[: self.args.support, :]
                    spts_y = tr_y[: self.args.support]
                    spts_w = tr_w[: self.args.support]
                    qry_x = tr_x[self.args.support :, :]
                    qry_y = tr_y[self.args.support :]
                    qry_w = tr_w[self.args.support :]

                    logits = self.net(spts_x)
                    loss = self.calculate_classify_loss(logits, spts_y, spts_w)
                    grad = torch.autograd.grad(loss, self.net.parameters())
                    fast_weights = list(
                        map(lambda p: p[1] - self.args.meta_lr * p[0], zip(grad, self.net.parameters()))
                    )

                    for _ in range(1, self.args.inner_step):
                        logits = self.net(spts_x, fast_weights)
                        loss = self.calculate_classify_loss(logits, spts_y, spts_w)
                        grad = torch.autograd.grad(loss, fast_weights)
                        fast_weights = list(
                            map(lambda p: p[1] - self.args.meta_lr * p[0], zip(grad, fast_weights))
                        )

                    query_logits = self.net(qry_x, fast_weights)
                    query_loss = self.calculate_classify_loss(query_logits, qry_y, qry_w)
                    total_loss += query_loss

            if total_loss != 0:
                self.meta_optim.zero_grad()
                total_loss.backward()
                self.meta_optim.step()
        else:
            for _ in range(self.args.N_update_test):
                # ★ sampler 切替
                task_data, task_label, task_weight, task_id = self._sample_task()

                if step_idx is not None:
                    step_task_counts[task_id] = step_task_counts.get(task_id, 0) + 1

                tr_x, tr_y, tr_w = self.sample_datapoints(task_data, task_label, task_weight)

                if tr_x is not None and tr_y is not None:
                    query_logits = self.net(tr_x)
                    query_loss = self.calculate_classify_loss(query_logits, tr_y, tr_w)

                    self.meta_optim.zero_grad()
                    query_loss.backward()
                    self.meta_optim.step()

        if step_idx is not None:
            cleaned_counts = {int(k): int(v) for k, v in step_task_counts.items()}
            self.task_usage_log.append({"step": int(step_idx), "task_counts": cleaned_counts})

        self.time_interval -= 1
        if self.time_interval == 0:
            self.time_interval = copy.deepcopy(self.max_time_interval)
            self.judge_excluded_data()

    def calculate_model_score(self, logits, class_distribution):
        probs = F.softmax(logits, dim=1)  # [B, cls]
        avg_prob = probs.mean(dim=0)  # [cls]

        eps = 1e-8
        avg_prob = avg_prob + eps
        class_prob = class_distribution + eps
        class_prob = class_prob / class_prob.sum()
        avg_prob = avg_prob / avg_prob.sum()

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
        if self.data_less_important is not None and self.data_less_important.shape[0] != 1:
            num_samples = self.data_less_important.shape[0]
            batch_num = num_samples // self.args.mini_batchsize
            delete_indexes = []

            re_eval_total = 0
            move_to_T_total = 0

            for i in range(batch_num):
                test_data = self.data_less_important[
                    i * self.args.mini_batchsize : (i + 1) * self.args.mini_batchsize, :
                ]

                re_eval_total += test_data.size(0)

                flag, label, weights = self.validate_train_data(test_data)
                if flag:
                    self.add_buffer(test_data, label, weights)
                    move_to_T_total += test_data.size(0)

                    if i != batch_num - 1:
                        indices_to_delete = [
                            idx
                            for idx in range(
                                i * self.args.mini_batchsize, (i + 1) * self.args.mini_batchsize
                            )
                        ]
                    else:
                        indices_to_delete = [
                            idx
                            for idx in range(
                                i * self.args.mini_batchsize, self.data_less_important.size(0)
                            )
                        ]
                    delete_indexes.extend(indices_to_delete)

            mask = torch.ones(self.data_less_important.size(0), dtype=torch.bool)
            mask[delete_indexes] = False
            self.data_less_important = self.data_less_important[mask]
            if self.data_less_important.size(0) == 0:
                self.data_less_important = None

            self._step_challenge_total += int(re_eval_total)
            self._step_challenge_to_T += int(move_to_T_total)

    def validate_train_data(self, train_data):
        net = copy.deepcopy(self.net)
        optimizer = torch.optim.AdamW(net.parameters(), lr=self.args.update_lr)

        try:
            net.eval()
            with torch.no_grad():
                predicted_logits = net(train_data)
                predicted_probs_temp = F.softmax(predicted_logits, dim=1)
                predicted_probs, predicted_label = torch.max(predicted_probs_temp, dim=1)

                regular_logits = net(self.regular_data)
                embeddings = net.return_hidden_features(self.regular_data)
                pseudo_labels = torch.argmax(regular_logits, dim=1)
                mutual_info_score = self.calculate_model_score(
                    regular_logits, self.label_distribution
                )
                cluster_score = self.calculate_cluster_score(embeddings, pseudo_labels)
                original_score = cluster_score

            net.train()

            for _ in range(10):
                logits = net(train_data)
                loss = F.cross_entropy(logits, predicted_label)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            net.eval()
            with torch.no_grad():
                regular_logits = net(self.regular_data)
                embeddings = net.return_hidden_features(self.regular_data)
                pseudo_labels = torch.argmax(regular_logits, dim=1)
                mutual_info_score = self.calculate_model_score(
                    regular_logits, self.label_distribution
                )
                cluster_score = self.calculate_cluster_score(embeddings, pseudo_labels)
                after_score = cluster_score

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
            v_data = v_data.to(self.args.device).float()
            v_label = v_label.to(self.args.device).long()
            logits = net(v_data)
            pred = torch.argmax(logits, dim=-1)
            acc = torch.eq(pred, v_label).sum() / len(v_label)
            acc_list.append(acc.detach().cpu().numpy())

        return np.mean(acc_list)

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
                v_data = v_data.to(self.args.device).float()
                v_label = v_label.to(self.args.device).long()
                pred = torch.argmax(self.net(v_data), dim=-1)
                acc = torch.eq(pred, v_label).sum() / len(v_label)
                acc_list.append(acc.detach().cpu().data)
        return np.mean(acc_list)

    def get_task_usage_log(self):
        return self.task_usage_log

    def get_syllabus_stats(self):
        return self.syllabus_stats


class Pretrain_Meta_Learner(nn.Module):
    def __init__(self, args, device, data, label, input_dim, num_cls):
        super(Pretrain_Meta_Learner, self).__init__()

        self.args = args
        self.support = args.support
        self.query = args.query
        self.device = device
        self.input_dim = input_dim

        self.data = torch.from_numpy(data).to(device).float()
        self.label = torch.from_numpy(label).to(device).long()

        self.label_weight = self.calculate_label_weight()

        self.net = DNN(input_dim, num_cls).to(device)

        self.update_lr = args.pretrain_update_lr
        self.meta_lr = args.pretrain_meta_lr

        self.meta_optim = torch.optim.AdamW(self.net.parameters(), lr=self.update_lr)

    def calculate_label_weight(self):
        counts = torch.bincount(self.label)
        max_count = torch.max(counts).float()
        weight = max_count / (counts.float() + 1e-6)
        return weight

    def construct_multi_task(self):
        self.data, self.label = shuffle_data(self.data, self.label)
        total_set = MetaDataset(self.data, self.label)
        total_db = DataLoader(
            total_set,
            batch_size=self.args.support + self.args.query,
            shuffle=True,
            drop_last=True,
        )

        return total_db

    def meta_train(self):
        self.net.train()
        total_loss = 0
        task_buffer = self.construct_multi_task()
        for data, label in task_buffer:
            spts_x, spts_label = data[: self.args.support, :], label[: self.args.support]
            qry_data, qry_label = data[self.args.support :, :], label[self.args.support :]

            logits = self.net(spts_x, params=None)
            loss = F.cross_entropy(logits, spts_label, weight=self.label_weight)
            grad = torch.autograd.grad(loss, self.net.parameters())
            fast_weights = list(
                map(lambda p: p[1] - self.meta_lr * p[0], zip(grad, self.net.parameters()))
            )

            for _ in range(1, self.args.inner_step):
                logits = self.net(spts_x, fast_weights)
                loss = F.cross_entropy(logits, spts_label, weight=self.label_weight)
                grad = torch.autograd.grad(loss, fast_weights)
                fast_weights = list(
                    map(lambda p: p[1] - self.meta_lr * p[0], zip(grad, fast_weights))
                )

            logits_q = self.net(qry_data, fast_weights)
            loss_q = F.cross_entropy(logits_q, qry_label, weight=self.label_weight)
            total_loss += loss_q

        self.meta_optim.zero_grad()
        total_loss.backward()
        self.meta_optim.step()

    def valid_data(self, valid_db):
        acc_list = []
        self.net.eval()
        for v_data, v_label in valid_db:
            v_data = v_data.to(self.device).float()
            v_label = v_label.to(self.device).long()
            pred = torch.argmax(self.net(v_data), dim=-1)
            acc = torch.eq(pred, v_label).sum() / len(v_label)
            acc_list.append(acc.detach().cpu().data)
        return np.mean(acc_list)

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
                v_data = v_data.to(self.device).float()
                v_label = v_label.to(self.device).long()
                pred = torch.argmax(self.net(v_data), dim=-1)
                acc = torch.eq(pred, v_label).sum() / len(v_label)
                acc_list.append(acc.detach().cpu().data)
        return np.mean(acc_list)

    def return_weight(self):
        return self.net.parameters()


class OriginalPretain(nn.Module):
    def __init__(self, input_dim, args, base_data, base_label, device):
        super(OriginalPretain, self).__init__()

        # ★ ここは元コードだと valid_dreamer で self.args を参照して落ちるので保持
        self.args = args
        self.device = device

        self.net = DNN(input_dim, args.num_cls).to(device)

        self.optim = optim.AdamW(self.net.parameters(), lr=args.pretrain_update_lr)

        self.data = torch.from_numpy(base_data).to(device).float()
        self.label = torch.from_numpy(base_label).to(device).long()

        self.data_loader = DataLoader(
            MetaDataset(base_data, base_label),
            batch_size=args.mini_batchsize,
            shuffle=True,
            drop_last=True,
        )

        self.label_weight = self.calculate_label_weight()

    def calculate_label_weight(self):
        counts = torch.bincount(self.label)
        max_count = torch.max(counts).float()
        weight = max_count / (counts.float() + 1e-6)
        return weight

    def meta_train(self):
        self.net.train()
        for data, label in self.data_loader:
            data = data.to(self.device).float()
            label = label.to(self.device).long()

            logits = self.net(data)
            loss = F.cross_entropy(logits, label, weight=self.label_weight)

            self.optim.zero_grad()
            loss.backward()
            self.optim.step()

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
                v_data = v_data.to(self.device).float()
                v_label = v_label.to(self.device).long()
                pred = torch.argmax(self.net(v_data), dim=-1)
                acc = torch.eq(pred, v_label).sum() / len(v_label)
                acc_list.append(acc.detach().cpu().data)
        return np.mean(acc_list)

    def valid_data(self, valid_db):
        acc_list = []
        self.net.eval()
        for v_data, v_label in valid_db:
            v_data = v_data.to(self.device).float()
            v_label = v_label.to(self.device).long()
            pred = torch.argmax(self.net(v_data), dim=-1)
            acc = torch.eq(pred, v_label).sum() / len(v_label)
            acc_list.append(acc.detach().cpu().data)
        return np.mean(acc_list)
