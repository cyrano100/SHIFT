import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from collections import defaultdict

from utils.utils import NeighborSampler
from models.modules import TimeEncoder, MessageAggregator, MemoryBank, DTGRUMemoryUpdater, MLPClassifier


class SHIFT(torch.nn.Module):

    def __init__(self, memory_dim: int, time_feat_dim: int, num_nodes: int, neighbor_sampler: NeighborSampler,
                 num_neighbors: int = 10, rep_dim: int = 80, dropout: float = 0.1, device: str = 'cpu'):
        super(SHIFT, self).__init__()

        self.node_feat_dim = memory_dim
        self.time_feat_dim = time_feat_dim
        self.dropout = dropout
        self.device = device

        self.num_nodes = num_nodes
        self.memory_dim = self.node_feat_dim
        self.enhanced_edge_dim = self.time_feat_dim
        self.rep_dim = rep_dim

        self.time_encoder = TimeEncoder(time_dim=time_feat_dim)

        self.neighbor_sampler = neighbor_sampler
        self.num_neighbors = num_neighbors

        self.message_aggregator = MessageAggregator()

        self.memory_bank = MemoryBank(num_nodes=self.num_nodes, memory_dim=self.memory_dim)
        self.memory_updater = DTGRUMemoryUpdater(memory_bank=self.memory_bank, memory_dim=self.memory_dim, time_feat_dim=time_feat_dim, pos_dim=self.memory_dim)
        
        self.p_ns  = nn.Parameter(torch.zeros(self.time_feat_dim))
        nn.init.normal_(self.p_ns, std=0.02)

        self.pos_bins = num_neighbors
        self.position_encoder = nn.Sequential(
            nn.Linear(self.pos_bins, self.memory_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(self.memory_dim, self.memory_dim)
        )

        self.act = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

        self.diff_gru = nn.GRUCell(input_size=self.memory_dim, hidden_size=self.memory_dim)

        self.behavior_fc = nn.Linear(2 * self.memory_dim, self.rep_dim)
        self.diff_pred_fc = nn.Linear(self.memory_dim, self.rep_dim)

        self.behavior_score_predictor = MLPClassifier(self.rep_dim)
        self.state_score_predictor = MLPClassifier(self.rep_dim)

        self.lambda_att = nn.Parameter(torch.empty(self.rep_dim))
        nn.init.normal_(self.lambda_att, std=0.02)


    def _build_freq_hist(self, neighbor_ids_row: np.ndarray) -> np.ndarray:
        ids = neighbor_ids_row[neighbor_ids_row != 0]
        if ids.size == 0:
            return np.zeros(self.pos_bins, dtype=np.float32)

        _, cnts = np.unique(ids, return_counts=True)

        hist = np.zeros(self.pos_bins, dtype=np.float32)
        for c in cnts:
            idx = min(int(c), self.pos_bins) - 1
            hist[idx] += 1.0
        return hist
    
    def _compute_diff_emb(self, src_h_used, h_prev, nbr_emb, curr_times_t, neighbor_times_t, valid_mask):
        if nbr_emb is not None and valid_mask is not None:
            delta_t = (curr_times_t - neighbor_times_t).clamp(min=0.0)          # (B,K)
            time_weights = torch.exp(-delta_t) * valid_mask.float()             # (B,K)

            weight_sum = time_weights.sum(dim=1, keepdim=True)                  # (B,1)
            has_hist = weight_sum.squeeze(1) > 0

            weight_sum = weight_sum + (weight_sum == 0).float()
            norm_weights = time_weights / weight_sum

            diff_each = torch.abs(nbr_emb - src_h_used.unsqueeze(1))             # (B,K,D)
            neighbor_diff = (norm_weights.unsqueeze(-1) * diff_each).sum(dim=1)  # (B,D)
        else:
            neighbor_diff = torch.zeros_like(src_h_used)

        self_diff = torch.abs(h_prev - src_h_used)                               # (B,D)

        diff_emb = self.diff_gru(neighbor_diff, self_diff)                       # (B,D)
        return diff_emb
    
    def forward(self, src_node_ids: np.ndarray, dst_node_ids: np.ndarray, node_interact_times: np.ndarray, edge_ids: np.ndarray, negative_train_nodes: torch.Tensor = None):

        device = self.device

        prev_node_memories = self.memory_bank.node_memories.data.clone().to(device)
        h_prev = prev_node_memories[torch.from_numpy(src_node_ids)]

        node_ids = np.concatenate([src_node_ids, dst_node_ids])
        updated_node_memories, _ = self.get_updated_memories(
            node_ids=np.array(range(self.num_nodes)),
            node_raw_messages=self.memory_bank.node_raw_messages
        )

        neighbor_ids_src, _, neighbor_times_src = self.neighbor_sampler.get_historical_neighbors(
            node_ids=src_node_ids,
            node_interact_times=node_interact_times,
            num_neighbors=self.num_neighbors
        )
        B = len(src_node_ids)
        K = neighbor_ids_src.shape[1] if neighbor_ids_src.ndim == 2 else 0

        if K > 0:
            neighbor_ids_t   = torch.from_numpy(neighbor_ids_src).long().to(device)      # (B, K)
            neighbor_times_t = torch.from_numpy(neighbor_times_src).float().to(device)   # (B, K)
            curr_times_t     = torch.from_numpy(node_interact_times).float().to(device).unsqueeze(1)
            valid_mask       = (neighbor_ids_t != 0) & (neighbor_times_t < curr_times_t) # (B, K)

            nbr_emb = updated_node_memories[neighbor_ids_t]                              # (B, K, D)
        else:
            neighbor_ids_t   = None
            neighbor_times_t = None
            curr_times_t     = None
            valid_mask       = None
            nbr_emb          = None
            K = 0
        
        src_h = updated_node_memories[torch.from_numpy(src_node_ids)]  # (B, D)
        dst_h = updated_node_memories[torch.from_numpy(dst_node_ids)]  # (B, D)

        diff_emb = self._compute_diff_emb(src_h, h_prev, nbr_emb, curr_times_t, neighbor_times_t, valid_mask)

        if self.training:
            if negative_train_nodes is None:
                perm = torch.randperm(B, device=src_h.device)
                src_h_tilde = src_h[perm]
            else:
                if not torch.is_tensor(negative_train_nodes):
                    negative_train_nodes = torch.from_numpy(np.array(negative_train_nodes)).long().to(device)
                else:
                    negative_train_nodes = negative_train_nodes.long().to(device)

                pool_size = negative_train_nodes.numel()
                src_neg_ids = negative_train_nodes[torch.randint(0, pool_size, (B,), device=device)]

                src_ids_t = torch.from_numpy(src_node_ids).long().to(device)

                same_src = (src_neg_ids == src_ids_t)
                if same_src.any():
                    src_neg_ids[same_src] = negative_train_nodes[torch.randint(0, pool_size, (same_src.sum(),), device=device)]

                src_h_tilde = updated_node_memories[src_neg_ids]

            diff_emb_tilde = self._compute_diff_emb(src_h_tilde, h_prev, nbr_emb, curr_times_t, neighbor_times_t, valid_mask)


        cur_behavior = torch.cat([src_h, dst_h], dim=-1)
        beh_rep = self.behavior_fc(cur_behavior)
        beh_rep = self.act(beh_rep)
        beh_rep = self.dropout(beh_rep)
        scores_beh = self.behavior_score_predictor(beh_rep)

        diff_rep = self.diff_pred_fc(diff_emb)
        diff_rep = self.act(diff_rep)
        diff_rep = self.dropout(diff_rep)
        scores_state = self.state_score_predictor(diff_rep)

        if self.training:
            diff_rep_tilde = self.diff_pred_fc(diff_emb_tilde.detach())
            diff_rep_tilde = self.act(diff_rep_tilde)
            diff_rep_tilde = self.dropout(diff_rep_tilde)
            scores_state_tilde = self.state_score_predictor(diff_rep_tilde)

        logit_beh  = (beh_rep  * self.lambda_att).sum(dim=-1, keepdim=True)
        logit_diff = (diff_rep * self.lambda_att).sum(dim=-1, keepdim=True)
        alpha = torch.softmax(torch.cat([logit_beh, logit_diff], dim=-1), dim=-1)
        alpha_beh  = alpha[:, 0:1]
        alpha_diff = alpha[:, 1:2]

        anomaly_scores = alpha_beh * scores_beh + alpha_diff * scores_state

        num_neighbors = self.num_neighbors
        both_times = np.concatenate([node_interact_times, node_interact_times])
        neighbor_node_ids, _, _ = self.neighbor_sampler.get_historical_neighbors(
            node_ids=node_ids,
            node_interact_times=both_times,
            num_neighbors=num_neighbors
        )
        hists = np.stack([self._build_freq_hist(neighbor_node_ids[i]) for i in range(len(node_ids))], axis=0)
        hists_t = torch.from_numpy(hists).to(self.device)
        pos_vec = self.position_encoder(hists_t)

        src_pos_vec = pos_vec[:len(src_node_ids)]
        dst_pos_vec = pos_vec[len(src_node_ids):len(src_node_ids)+len(dst_node_ids)]

        self.update_memories(node_ids=node_ids, node_raw_messages=self.memory_bank.node_raw_messages)

        self.memory_bank.clear_node_raw_messages(node_ids=node_ids)

        unique_src_node_ids, new_src_node_raw_messages = self.compute_new_node_raw_messages(src_node_ids=src_node_ids,
                                                                                            dst_node_ids=dst_node_ids,
                                                                                            node_interact_times=node_interact_times,
                                                                                            edge_ids=edge_ids,
                                                                                            src_pos_vec=src_pos_vec,
                                                                                            dst_pos_vec=dst_pos_vec)
        unique_dst_node_ids, new_dst_node_raw_messages = self.compute_new_node_raw_messages(src_node_ids=dst_node_ids,
                                                                                            dst_node_ids=src_node_ids,
                                                                                            node_interact_times=node_interact_times,
                                                                                            edge_ids=edge_ids,
                                                                                            src_pos_vec=dst_pos_vec,
                                                                                            dst_pos_vec=src_pos_vec)

        self.memory_bank.store_node_raw_messages(node_ids=unique_src_node_ids, new_node_raw_messages=new_src_node_raw_messages)
        self.memory_bank.store_node_raw_messages(node_ids=unique_dst_node_ids, new_node_raw_messages=new_dst_node_raw_messages)

        if self.training:
            return anomaly_scores, scores_beh, scores_state, scores_state_tilde
        return anomaly_scores
    
    def get_updated_memories(self, node_ids: np.ndarray, node_raw_messages: dict):
        unique_node_ids, unique_node_messages, unique_node_timestamps = self.message_aggregator.aggregate_messages(node_ids=node_ids,
                                                                                                                   node_raw_messages=node_raw_messages)
        updated_node_memories, updated_node_last_updated_times = self.memory_updater.get_updated_memories(unique_node_ids=unique_node_ids,
                                                                                                          unique_node_messages=unique_node_messages,
                                                                                                          unique_node_timestamps=unique_node_timestamps)

        return updated_node_memories, updated_node_last_updated_times

    def update_memories(self, node_ids: np.ndarray, node_raw_messages: dict):
        unique_node_ids, unique_node_messages, unique_node_timestamps = self.message_aggregator.aggregate_messages(node_ids=node_ids,
                                                                                                                   node_raw_messages=node_raw_messages)

        self.memory_updater.update_memories(unique_node_ids=unique_node_ids, unique_node_messages=unique_node_messages,
                                            unique_node_timestamps=unique_node_timestamps)
    
    def compute_new_node_raw_messages(self, src_node_ids: np.ndarray, dst_node_ids: np.ndarray,
                                         node_interact_times: np.ndarray, edge_ids: np.ndarray,
                                         src_pos_vec: torch.Tensor, dst_pos_vec: torch.Tensor):
        device = self.device

        src_node_memories = self.memory_bank.get_memories(node_ids=src_node_ids)
        dst_node_memories = self.memory_bank.get_memories(node_ids=dst_node_ids)

        src_node_delta_times = torch.from_numpy(node_interact_times).float().to(device) - \
                            self.memory_bank.node_last_updated_times[torch.from_numpy(src_node_ids)]
        src_node_delta_time_features = self.time_encoder(src_node_delta_times.unsqueeze(1)).reshape(len(src_node_ids), -1)

        num_neighbors = self.num_neighbors
        neighbor_ids, _, neighbor_times = self.neighbor_sampler.get_historical_neighbors(
            node_ids=src_node_ids,
            node_interact_times=node_interact_times,
            num_neighbors=num_neighbors
        )
        B = len(src_node_ids)
        neighbor_ids_t = torch.from_numpy(neighbor_ids).to(device)
        neighbor_times_t = torch.from_numpy(neighbor_times).float().to(device)
        curr_times_t = torch.from_numpy(node_interact_times).float().to(device).unsqueeze(1)
        valid_mask = (neighbor_ids_t != 0) & (neighbor_times_t < curr_times_t)

        mean_consecutive_gap = torch.zeros(B, device=device)
        last_same_pair_gap = torch.zeros(B, device=device)
        mean_consecutive_gap_same_pair = torch.zeros(B, device=device)

        has_last_same = torch.zeros(B, dtype=torch.bool, device=device)
        has_same_series = torch.zeros(B, dtype=torch.bool, device=device)

        for i in range(B):
            mask_i = valid_mask[i]
            hist_times_i = neighbor_times_t[i, mask_i]
            hist_nodes_i = neighbor_ids_t[i, mask_i]
            curr_t = curr_times_t[i, 0]
            curr_dst = dst_node_ids[i]

            if hist_times_i.numel() >= 2:
                gaps = hist_times_i[1:] - hist_times_i[:-1]
                if gaps.numel() > 0:
                    mean_consecutive_gap[i] = gaps.mean()

            if hist_nodes_i.numel() > 0:
                same_dst_mask = (hist_nodes_i == int(curr_dst))
                if same_dst_mask.any():
                    last_time_same = hist_times_i[same_dst_mask][-1]
                    gap_val = curr_t - last_time_same
                    last_same_pair_gap[i] = gap_val if gap_val > 0 else torch.tensor(0.0, device=device)
                    has_last_same[i] = True

            if hist_nodes_i.numel() > 0:
                same_dst_mask_all = (hist_nodes_i == int(curr_dst))
                same_dst_times = hist_times_i[same_dst_mask_all]
                if same_dst_times.numel() >= 1:
                    same_gaps = same_dst_times[1:] - same_dst_times[:-1]
                    if same_gaps.numel() > 0:
                        mean_consecutive_gap_same_pair[i] = same_gaps.mean()
                        has_same_series[i] = True

        mean_consecutive_time_feat = self.time_encoder(mean_consecutive_gap.unsqueeze(1)).reshape(B, -1)

        last_same_pair_time_feat = self.time_encoder(last_same_pair_gap.unsqueeze(1)).reshape(B, -1)
        mean_consecutive_time_feat_same_pair = self.time_encoder(mean_consecutive_gap_same_pair.unsqueeze(1)).reshape(B, -1)

        if (~has_last_same).any():
            last_same_pair_time_feat = torch.where(
                has_last_same.unsqueeze(1),
                last_same_pair_time_feat,
                self.p_ns.unsqueeze(0).expand(B, -1)
            )
        if (~has_same_series).any():
            mean_consecutive_time_feat_same_pair = torch.where(
                has_same_series.unsqueeze(1),
                mean_consecutive_time_feat_same_pair,
                self.p_ns.unsqueeze(0).expand(B, -1)
            )

        new_src_node_raw_messages = torch.cat([
            dst_node_memories,
            src_node_delta_time_features,
            mean_consecutive_time_feat,
            last_same_pair_time_feat,
            mean_consecutive_time_feat_same_pair, 
            src_pos_vec,
            dst_pos_vec
        ], dim=1)

        new_node_raw_messages = defaultdict(list)
        unique_node_ids = np.unique(src_node_ids)
        for i in range(B):
            new_node_raw_messages[src_node_ids[i]].append((new_src_node_raw_messages[i], node_interact_times[i]))

        return unique_node_ids, new_node_raw_messages

    def set_neighbor_sampler(self, neighbor_sampler: NeighborSampler):
        self.neighbor_sampler = neighbor_sampler
        if self.neighbor_sampler.sample_neighbor_strategy in ['uniform', 'time_interval_aware']:
            assert self.neighbor_sampler.seed is not None
            self.neighbor_sampler.reset_random_state()
