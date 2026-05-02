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
# DNN (Feature extractor + Classifier)
# ============================================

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

    # ★ FIX: is_train のデフォルトを None にして self.training に追従
    #        これで net.eval() が効くようになる（再評価の大幅短縮ポイント）
    def forward(self, x, params=None, is_train=None):
        if params is None:
            params = self.vars
        if is_train is None:
            is_train = self.training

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
        enc_x = self.feature_extractor(x, params[:-2], is_train=None)  # ★ eval追従
        output = self.classifier(enc_x, params[-2:])
        return output

    def return_hidden_features(self, x, params=None):
        if params is None:
            params = self.vars
        enc_x = self.feature_extractor(x, params[:-2], is_train=None)  # ★ eval追従
        return enc_x

    def parameters(self):
        return self.vars


# ============================================
# Meta_Learner (オンライン LRCOMF 本体)
# ============================================

class Meta_Learner(nn.Module):
    def __init__(self, args, net, base_data, base_label, regular_data=None):
        """
        ★変更点:
          - regular_data(旧R) は使わない。RはオンラインでTに入ったサンプルを動的に貯める。
          - Rは最初空。r_min(デフォルト10)未満なら再評価しない。
          - Rは最大r_max(デフォルト200)まで保持。
        """
        super(Meta_Learner, self).__init__()

        self.base_data = torch.from_numpy(base_data).to(args.device).float()
        self.base_label = torch.from_numpy(base_label).to(args.device).long()

        self.net = net.to(args.device)
        self.args = args

        # --------------------------
        # support/query 安全解決
        # --------------------------
        def _get_first_attr(obj, names):
            for n in names:
                if hasattr(obj, n):
                    return getattr(obj, n)
            return None

        _support = _get_first_attr(args, ["support", "n_support", "k_shot", "K", "shots", "n_shot"])
        _query = _get_first_attr(args, ["query", "n_query", "Q", "query_size", "n_query_points"])

        if _support is None or _query is None:
            bs = getattr(args, "mini_batchsize", None)
            if bs is not None and int(bs) >= 2:
                if _support is None:
                    _support = int(bs) // 2
                if _query is None:
                    _query = int(bs) - int(_support)
            else:
                if _support is None:
                    _support = 1
                if _query is None:
                    _query = 1

        self.support = int(_support)
        self.query = int(_query)
        # --------------------------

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
        self.data_less_important_fail = None

        self.task_count = 0
        self.meta_optim = optim.AdamW(self.net.parameters(), lr=args.update_lr, weight_decay=0.0001)
        self.original_centroid = self.compute_centroid(self.base_data, self.base_label)

        self.max_time_interval = args.rejudge_interval
        self.time_interval = copy.deepcopy(self.max_time_interval)

        self.max_rejudge_fail = getattr(args, "max_rejudge_fail", 4)

        self.task_usage_log = []

        # 統計
        self.syllabus_stats = []
        self._step_judge_total = 0
        self._step_judge_to_T = 0
        self._step_challenge_total = 0
        self._step_challenge_to_T = 0
        self._current_step = -1

        # ★ 再評価用ネット（deepcopyを毎回やめたい場合に使う）
        self._rejudge_net = None

        # ==========================================================
        # ★ NEW: Dynamic R buffer
        # ==========================================================
        self.r_max = int(getattr(args, "r_max", 200))      # Rの最大数
        self.r_min = int(getattr(args, "r_min", 10))       # これ未満なら再評価しない
        self.regular_data = None                           # R本体（最初は空）
        # ==========================================================

    # --------------------------------------------------
    # 統計ヘルパ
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
                # 参考: Rサイズも入れておくとデバッグしやすい
                "R_size": int(self.regular_data.size(0)) if self.regular_data is not None else 0,
            }
        )

    # --------------------------------------------------
    # ★ NEW: R操作
    # --------------------------------------------------
    def _r_size(self) -> int:
        if self.regular_data is None:
            return 0
        return int(self.regular_data.size(0))

    def _r_ready(self) -> bool:
        return self._r_size() >= self.r_min

    def _add_to_R(self, x: torch.Tensor):
        """
        x: (B, F) tensor on device
        Rに追加し、r_maxを超えたら古いものから削除して最新r_maxを保持。
        """
        if x is None or x.size(0) == 0:
            return

        # detachして保存（学習グラフを持たない）
        x = x.detach()

        if self.regular_data is None:
            self.regular_data = x
        else:
            self.regular_data = torch.cat([self.regular_data, x], dim=0)

        # cap
        if self.regular_data.size(0) > self.r_max:
            self.regular_data = self.regular_data[-self.r_max :]

    # --------------------------------------------------
    # ★ baseline 計算（R の silhouette）
    #    1回の再評価(judge_excluded_data)につき 1回だけ呼ぶ
    # --------------------------------------------------
    def _calc_regular_score(self, net) -> float:
        """
        Rが十分にない場合は呼ばれない想定（judge_excluded_dataで弾く）。
        silhouette_scoreの条件を満たさない場合は例外を避けて小さい値を返す。
        """
        if self.regular_data is None or self.regular_data.size(0) < self.r_min:
            return float("-inf")

        net.eval()
        with torch.inference_mode():
            emb = net.return_hidden_features(self.regular_data)

            # logits は classifier で復元
            w, b = net.vars[-2], net.vars[-1]
            logits = F.linear(emb, w, b)
            pseudo_labels = torch.argmax(logits, dim=1)

        # silhouette の要件チェック（クラスタ2種以上 & N>=2）
        try:
            uniq = torch.unique(pseudo_labels)
            if uniq.numel() < 2 or emb.size(0) < 2:
                return float("-inf")
            return self.calculate_cluster_score(emb, pseudo_labels)
        except Exception:
            return float("-inf")

    # --------------------------------------------------
    # ★ 再評価用ネットを再利用（要件は同じ）
    # --------------------------------------------------
    def _get_rejudge_net(self):
        if self._rejudge_net is None:
            self._rejudge_net = copy.deepcopy(self.net)
        else:
            self._rejudge_net.load_state_dict(self.net.state_dict(), strict=True)
        return self._rejudge_net

    # --------------------------------------------------

    def generate_weights(self, video_data):
        self.net.eval()
        with torch.inference_mode():
            query_fea = self.net.return_hidden_features(video_data)
            query_logits = self.net(video_data)
            probs = F.softmax(query_logits, dim=1)
            weights, predicted_label = torch.max(probs, dim=1)

        return probs, weights, predicted_label, query_fea

    def generate_prototype_weight(self, features, temperature=1.0):
        features = features.unsqueeze(1)  # [B, 1, D]
        prototypes = self.original_centroid.unsqueeze(0)  # [1, C, D]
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
        """
        ★変更点:
          - Tに追加したサンプルを同時にRにも保存する（動的R）
        """
        if selected_data is None or selected_data.size(0) == 0:
            return

        # ★ NEW: Rにも追加（T採用サンプルのみ）
        self._add_to_R(selected_data)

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
        if excluded_data is None or excluded_data.size(0) == 0:
            return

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
        with torch.inference_mode():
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
        N = data.shape[0]
        min_required = self.support + self.query

        if N >= self.args.mini_batchsize:
            select_indexes = random.sample(range(N), self.args.mini_batchsize)
            select_data = data[select_indexes]
            select_label = label[select_indexes]
            select_weight = weight[select_indexes]

        elif N >= min_required:
            select_data = data
            select_label = label
            select_weight = weight

        else:
            return None, None, None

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
        self.net.train()

        step_task_counts = {} if step_idx is not None else None

        if self.args.use_meta_online:
            total_loss = 0

            for _ in range(self.args.N_update_test):
                task_data, task_label, task_weight, task_id = self.sample_task_early()
                if step_task_counts is not None:
                    step_task_counts[task_id] = step_task_counts.get(task_id, 0) + 1

                tr_x, tr_y, tr_w = self.sample_datapoints(task_data, task_label, task_weight)
                if tr_x is None:
                    continue

                # support/query split
                spts_x = tr_x[: self.support]
                spts_y = tr_y[: self.support]
                spts_w = tr_w[: self.support]

                qry_x = tr_x[self.support :]
                qry_y = tr_y[self.support :]
                qry_w = tr_w[self.support :]

                logits = self.net(spts_x)
                loss = self.calculate_classify_loss(logits, spts_y, spts_w)

                grad = torch.autograd.grad(loss, self.net.parameters())
                fast_weights = [p - self.args.meta_lr * g for g, p in zip(grad, self.net.parameters())]

                for _ in range(1, self.args.inner_step):
                    logits = self.net(spts_x, fast_weights)
                    loss = self.calculate_classify_loss(logits, spts_y, spts_w)
                    grad = torch.autograd.grad(loss, fast_weights)
                    fast_weights = [p - self.args.meta_lr * g for g, p in zip(grad, fast_weights)]

                query_logits = self.net(qry_x, fast_weights)
                query_loss = self.calculate_classify_loss(query_logits, qry_y, qry_w)
                total_loss += query_loss

            if total_loss != 0:
                self.meta_optim.zero_grad(set_to_none=True)
                total_loss.backward()
                self.meta_optim.step()

        else:
            for _ in range(self.args.N_update_test):
                task_data, task_label, task_weight, task_id = self.sample_task_early()
                if step_task_counts is not None:
                    step_task_counts[task_id] = step_task_counts.get(task_id, 0) + 1

                tr_x, tr_y, tr_w = self.sample_datapoints(task_data, task_label, task_weight)
                if tr_x is None:
                    continue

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
            self.time_interval = copy.deepcopy(self.max_time_interval)
            self.judge_excluded_data()

    def calculate_model_score(self, logits, class_distribution):
        # 今回の高速化では使っていない（要件は変えてない）
        probs = F.softmax(logits, dim=1)
        avg_prob = probs.mean(dim=0)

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
        """
        U の再評価：
          - beneficial → T に移動（→ add_buffer 経由で R にも入る）
          - beneficial でない → fail++
          - fail >= max_rejudge_fail → U から削除

        ★変更点:
          - R(regular_data) が r_min 未満なら再評価をしない
          - baseline(original_score) をここで1回だけ計算し使い回す
        """
        if self.data_less_important is None or self.data_less_important.shape[0] <= 1:
            return

        # ★ NEW: Rが十分に溜まるまで再評価しない
        if not self._r_ready():
            return

        num_samples = self.data_less_important.shape[0]
        bs = self.args.mini_batchsize

        assert self.data_less_important_fail is not None
        assert self.data_less_important_fail.shape[0] == num_samples

        # ★ baseline を1回だけ（R上で計算）
        original_score = self._calc_regular_score(self.net)
        if original_score == float("-inf"):
            # Rはあるがsilhouette条件を満たせない等のケース
            return

        delete_indexes = []
        re_eval_total = 0
        move_to_T_total = 0

        for start in range(0, num_samples, bs):
            end = min(start + bs, num_samples)
            test_data = self.data_less_important[start:end, :]

            re_eval_total += test_data.size(0)

            flag, label, weights = self.validate_train_data(test_data, original_score)
            if flag:
                self.add_buffer(test_data, label, weights)  # ★ add_bufferがRにも追加する
                move_to_T_total += test_data.size(0)
                delete_indexes.extend(list(range(start, end)))
            else:
                self.data_less_important_fail[start:end] += 1

        # ★ k回拒否されたものだけ削除（= k回までは捨てない）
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

    def validate_train_data(self, train_data, original_score: float):
        """
        要件はそのまま：
          - train_data で擬似ラベル作る
          - 5 step 学習
          - R(=regular_data) の silhouette が original_score より threshold 以上改善なら採用

        ★変更点:
          - Rが十分でない場合はここに来ない（judge_excluded_dataで弾く）
        """
        # --- (B) 再利用net方式（要件は同じ） ---
        net = self._get_rejudge_net()
        optimizer = torch.optim.AdamW(net.parameters(), lr=self.args.update_lr)

        try:
            # 1) 擬似ラベル
            net.eval()
            with torch.inference_mode():
                predicted_logits = net(train_data)
                predicted_probs_temp = F.softmax(predicted_logits, dim=1)
                predicted_probs, predicted_label = torch.max(predicted_probs_temp, dim=1)

            # 2) 5 step 学習（要件そのまま）
            net.train()
            for _ in range(5):
                logits = net(train_data)
                loss = F.cross_entropy(logits, predicted_label)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

            # 3) after_score（R上）
            net.eval()
            with torch.inference_mode():
                emb = net.return_hidden_features(self.regular_data)
                w, b = net.vars[-2], net.vars[-1]
                regular_logits = F.linear(emb, w, b)
                pseudo_labels = torch.argmax(regular_logits, dim=1)

            # silhouette条件
            uniq = torch.unique(pseudo_labels)
            if uniq.numel() < 2 or emb.size(0) < 2:
                return False, None, None

            after_score = self.calculate_cluster_score(emb, pseudo_labels)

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
        with torch.inference_mode():
            for v_data, v_label in valid_db:
                v_data = v_data.to(self.args.device).float()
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
        with torch.inference_mode():
            for v_data, v_label in valid_db:
                v_data = v_data.to(self.args.device).float()
                v_label = v_label.to(self.args.device).long()
                pred = torch.argmax(self.net(v_data), dim=-1)
                acc = torch.eq(pred, v_label).sum() / len(v_label)
                acc_list.append(acc.detach().cpu().data)
        return float(np.mean(acc_list))

    def get_task_usage_log(self):
        return self.task_usage_log

    def get_syllabus_stats(self):
        return self.syllabus_stats


# ============================================
# Pretrain_Meta_Learner (事前 meta-pretrain + DANN)
# ============================================

class Pretrain_Meta_Learner(nn.Module):
    def __init__(self, args, device, data, label, input_dim, num_cls, domain_labels):
        """
        domain_labels: np.ndarray, shape (N,), 0..(num_domains-1)
        """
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

        # ----- DANN 設定（常に使用） -----
        self.grl_lambda = getattr(args, "grl_lambda", 1.0)
        dom_t = torch.from_numpy(domain_labels).to(device).long()
        self.domain_labels = dom_t
        self.num_domains = int(dom_t.max().item()) + 1
        self.domain_classifier = nn.Linear(64, self.num_domains).to(device)

        params = list(self.net.parameters()) + list(self.domain_classifier.parameters())
        self.meta_optim = torch.optim.AdamW(params, lr=self.update_lr)

    def calculate_label_weight(self):
        counts = torch.bincount(self.label)
        max_count = torch.max(counts).float()
        weight = max_count / (counts.float() + 1e-6)
        return weight

    def construct_multi_task(self):
        num = self.data.size(0)
        perm = torch.randperm(num, device=self.device)
        data_shuf = self.data[perm]
        label_shuf = self.label[perm]
        dom_shuf = self.domain_labels[perm]
        return data_shuf, label_shuf, dom_shuf

    def meta_train(self):
        self.net.train()
        self.domain_classifier.train()

        total_loss = 0
        data_shuf, label_shuf, dom_shuf = self.construct_multi_task()

        task_bs = self.args.support + self.args.query
        num_tasks = data_shuf.size(0) // task_bs

        for i in range(num_tasks):
            data = data_shuf[i * task_bs : (i + 1) * task_bs]
            label = label_shuf[i * task_bs : (i + 1) * task_bs]
            dom = dom_shuf[i * task_bs : (i + 1) * task_bs]

            spts_x, spts_label = data[: self.args.support, :], label[: self.args.support]
            qry_data, qry_label = data[self.args.support :, :], label[self.args.support :]
            qry_dom = dom[self.args.support :]

            # inner loop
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

            # query (分類 + ドメイン)
            logits_q = self.net(qry_data, fast_weights)
            class_loss_q = F.cross_entropy(logits_q, qry_label, weight=self.label_weight)

            feat_q = self.net.return_hidden_features(qry_data, fast_weights)
            dom_logits = self.domain_classifier(grad_reverse(feat_q, self.grl_lambda))
            domain_loss = F.cross_entropy(dom_logits, qry_dom)

            loss_q = class_loss_q + domain_loss
            total_loss += loss_q

        self.meta_optim.zero_grad(set_to_none=True)
        total_loss.backward()
        self.meta_optim.step()

    def valid_data(self, valid_db):
        acc_list = []
        self.net.eval()
        with torch.inference_mode():
            for v_data, v_label in valid_db:
                v_data = v_data.to(self.device).float()
                v_label = v_label.to(self.device).long()
                pred = torch.argmax(self.net(v_data), dim=-1)
                acc = torch.eq(pred, v_label).sum() / len(v_label)
                acc_list.append(acc.detach().cpu().data)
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
        with torch.inference_mode():
            for v_data, v_label in valid_db:
                v_data = v_data.to(self.device).float()
                v_label = v_label.to(self.device).long()
                pred = torch.argmax(self.net(v_data), dim=-1)
                acc = torch.eq(pred, v_label).sum() / len(v_label)
                acc_list.append(acc.detach().cpu().data)
        return float(np.mean(acc_list))

    def return_weight(self):
        return self.net.parameters()


# ============================================
# OriginalPretain (通常の事前学習 + DANN)
# ============================================

class OriginalPretain(nn.Module):
    def __init__(self, input_dim, args, base_data, base_label, device, domain_labels):
        super().__init__()

        self.device = device
        self.net = DNN(input_dim, args.num_cls).to(device)

        self.data = torch.from_numpy(base_data).to(device).float()
        self.label = torch.from_numpy(base_label).to(device).long()
        self.domain = torch.from_numpy(domain_labels).to(device).long()

        self.grl_lambda = args.grl_lambda
        self.num_domains = int(self.domain.max().item()) + 1
        self.domain_classifier = nn.Linear(64, self.num_domains).to(device)

        params = list(self.net.parameters()) + list(self.domain_classifier.parameters())
        self.optim = optim.AdamW(params, lr=args.pretrain_update_lr)

        counts = torch.bincount(self.label)
        self.label_weight = counts.max() / (counts + 1e-6)

        self.bs = args.mini_batchsize

    def meta_train(self):
        self.net.train()
        self.domain_classifier.train()

        perm = torch.randperm(len(self.data), device=self.device)
        class_losses, domain_losses, domain_accs = [], [], []

        for i in range(0, len(self.data), self.bs):
            idx = perm[i : i + self.bs]
            x, y, d = self.data[idx], self.label[idx], self.domain[idx]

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
            float(np.mean(class_losses)),
            float(np.mean(domain_losses)),
            float(np.mean(domain_accs)),
        )

    def valid_data(self, valid_db):
        self.net.eval()
        accs = []
        with torch.inference_mode():
            for x, y in valid_db:
                x, y = x.to(self.device).float(), y.to(self.device).long()
                pred = self.net(x).argmax(dim=1)
                accs.append((pred == y).float().mean().item())
        return float(np.mean(accs))
