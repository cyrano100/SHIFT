from collections import defaultdict

import numpy as np
import torch

from models.model import SHIFT


class PendingMessageStore:
    def __init__(self, num_nodes: int, message_dim: int, dtype: torch.dtype = torch.float32):
        self.num_nodes = num_nodes
        self.message_dim = message_dim
        self.dtype = dtype
        self.messages = torch.zeros((num_nodes, message_dim), dtype=dtype, device="cpu")
        self.timestamps = torch.zeros(num_nodes, dtype=torch.float32, device="cpu")
        self.mask = torch.zeros(num_nodes, dtype=torch.bool, device="cpu")

    def reset(self):
        self.mask.zero_()

    def get(self, node_ids: np.ndarray, device: str):
        if len(node_ids) == 0:
            return np.array([], dtype=np.longlong), torch.empty(0, self.message_dim, device=device), np.array([], dtype=np.float32)

        ids_cpu = torch.from_numpy(node_ids.astype(np.longlong, copy=False))
        selected_mask = self.mask[ids_cpu]
        if not selected_mask.any().item():
            return np.array([], dtype=np.longlong), torch.empty(0, self.message_dim, device=device), np.array([], dtype=np.float32)

        selected_ids_cpu = ids_cpu[selected_mask]
        selected_ids = selected_ids_cpu.numpy().astype(np.longlong, copy=False)
        messages = self.messages[selected_ids_cpu].to(device=device, dtype=torch.float32)
        timestamps = self.timestamps[selected_ids_cpu].numpy().astype(np.float32, copy=False)
        return selected_ids, messages, timestamps

    def store(self, node_ids: np.ndarray, messages: torch.Tensor, timestamps: np.ndarray):
        if len(node_ids) == 0:
            return
        ids_cpu = torch.from_numpy(node_ids.astype(np.longlong, copy=False))
        self.messages[ids_cpu] = messages.detach().to(device="cpu", dtype=self.dtype)
        self.timestamps[ids_cpu] = torch.from_numpy(timestamps.astype(np.float32, copy=False))
        self.mask[ids_cpu] = True

    def clear(self, node_ids: np.ndarray):
        if len(node_ids) == 0:
            return
        ids_cpu = torch.from_numpy(node_ids.astype(np.longlong, copy=False))
        self.mask[ids_cpu] = False


class SHIFTDGraphFast(SHIFT):
    """
    Dgraph-oriented SHIFT implementation.

    This keeps the original SHIFT layers and scoring logic, but replaces the
    full-memory clone/update path with sparse pending-message updates. The
    input graph is unchanged; only memory access is made proportional to the
    nodes touched by the current batch and sampled neighborhoods.
    """

    def __init__(self, *args, pending_message_dtype: torch.dtype = torch.float32, **kwargs):
        super().__init__(*args, **kwargs)
        message_dim = self.memory_dim + 4 * self.time_feat_dim + 2 * self.memory_dim
        self.pending_message_store = PendingMessageStore(
            num_nodes=self.num_nodes,
            message_dim=message_dim,
            dtype=pending_message_dtype,
        )

    def reset_memory_bank(self):
        self.memory_bank.__init_memory_bank__()
        self.pending_message_store.reset()

    def _get_base_memories(self, node_ids: np.ndarray) -> torch.Tensor:
        if len(node_ids) == 0:
            return torch.empty(0, self.memory_dim, device=self.device)
        return self.memory_bank.get_memories(node_ids=node_ids)

    def _get_updated_memories_for(self, node_ids: np.ndarray) -> torch.Tensor:
        if len(node_ids) == 0:
            return torch.empty(0, self.memory_dim, device=self.device)

        unique_node_ids, inverse = np.unique(node_ids, return_inverse=True)
        unique_memories = self._get_base_memories(unique_node_ids).clone()

        to_update_node_ids, unique_node_messages, unique_node_timestamps = self.pending_message_store.get(
            unique_node_ids,
            device=self.device,
        )
        if len(to_update_node_ids) > 0:
            last_times = self.memory_bank.get_node_last_updated_times(to_update_node_ids)
            update_times = torch.from_numpy(unique_node_timestamps).float().to(unique_node_messages.device)
            assert (last_times <= update_times).all().item(), "Trying to update memory to time in the past!"

            update_positions = np.searchsorted(unique_node_ids, to_update_node_ids)
            update_positions_t = torch.from_numpy(update_positions).long().to(unique_memories.device)
            unique_memories[update_positions_t] = self.memory_updater.memory_updater(
                unique_node_messages,
                unique_memories[update_positions_t],
            )

        inverse_t = torch.from_numpy(inverse).long().to(unique_memories.device)
        return unique_memories[inverse_t]

    def _apply_pending_messages_to_memory(self, node_ids: np.ndarray):
        unique_node_ids = np.unique(node_ids)
        to_update_node_ids, unique_node_messages, unique_node_timestamps = self.pending_message_store.get(
            unique_node_ids,
            device=self.device,
        )
        if len(to_update_node_ids) == 0:
            return

        with torch.no_grad():
            last_times = self.memory_bank.get_node_last_updated_times(to_update_node_ids)
            update_times = torch.from_numpy(unique_node_timestamps).float().to(unique_node_messages.device)
            assert (last_times <= update_times).all().item(), "Trying to update memory to time in the past!"

            node_memories = self.memory_bank.get_memories(node_ids=to_update_node_ids)
            updated_node_memories = self.memory_updater.memory_updater(unique_node_messages, node_memories)
            self.memory_bank.set_memories(node_ids=to_update_node_ids, updated_node_memories=updated_node_memories)
            self.memory_bank.node_last_updated_times[torch.from_numpy(to_update_node_ids)] = update_times
            self.pending_message_store.clear(to_update_node_ids)

    def _store_pending_messages(self, src_node_ids, src_messages, dst_node_ids, dst_messages):
        combined_messages = defaultdict(list)

        for node_id in src_node_ids:
            combined_messages[node_id].extend(src_messages[node_id])
        for node_id in dst_node_ids:
            combined_messages[node_id].extend(dst_messages[node_id])

        node_ids = np.unique(np.concatenate([src_node_ids, dst_node_ids], axis=0))
        unique_node_ids, unique_node_messages, unique_node_timestamps = self.message_aggregator.aggregate_messages(
            node_ids=node_ids,
            node_raw_messages=combined_messages,
        )
        if len(unique_node_ids) > 0:
            self.pending_message_store.store(
                node_ids=unique_node_ids,
                messages=unique_node_messages,
                timestamps=unique_node_timestamps,
            )

    def forward(self, src_node_ids: np.ndarray, dst_node_ids: np.ndarray, node_interact_times: np.ndarray,
                edge_ids: np.ndarray, negative_train_nodes: torch.Tensor = None):
        device = self.device

        h_prev = self._get_base_memories(src_node_ids).clone()

        neighbor_ids_src, _, neighbor_times_src = self.neighbor_sampler.get_historical_neighbors(
            node_ids=src_node_ids,
            node_interact_times=node_interact_times,
            num_neighbors=self.num_neighbors,
        )
        B = len(src_node_ids)
        K = neighbor_ids_src.shape[1] if neighbor_ids_src.ndim == 2 else 0

        src_h = self._get_updated_memories_for(src_node_ids)
        dst_h = self._get_updated_memories_for(dst_node_ids)

        src_h_tilde = None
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

                src_h_tilde = self._get_updated_memories_for(src_neg_ids.detach().cpu().numpy().astype(np.longlong))

        if K > 0:
            neighbor_ids_t = torch.from_numpy(neighbor_ids_src).long().to(device)
            neighbor_times_t = torch.from_numpy(neighbor_times_src).float().to(device)
            curr_times_t = torch.from_numpy(node_interact_times).float().to(device).unsqueeze(1)
            valid_mask = (neighbor_ids_t != 0) & (neighbor_times_t < curr_times_t)
            nbr_emb = self._get_updated_memories_for(neighbor_ids_src.reshape(-1)).reshape(B, K, self.memory_dim)
        else:
            neighbor_ids_t = None
            neighbor_times_t = None
            curr_times_t = None
            valid_mask = None
            nbr_emb = None
            K = 0

        diff_emb = self._compute_diff_emb(src_h, h_prev, nbr_emb, curr_times_t, neighbor_times_t, valid_mask)

        if self.training:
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

        logit_beh = (beh_rep * self.lambda_att).sum(dim=-1, keepdim=True)
        logit_diff = (diff_rep * self.lambda_att).sum(dim=-1, keepdim=True)
        alpha = torch.softmax(torch.cat([logit_beh, logit_diff], dim=-1), dim=-1)
        alpha_beh = alpha[:, 0:1]
        alpha_diff = alpha[:, 1:2]
        anomaly_scores = alpha_beh * scores_beh + alpha_diff * scores_state

        node_ids = np.concatenate([src_node_ids, dst_node_ids])
        both_times = np.concatenate([node_interact_times, node_interact_times])
        neighbor_node_ids, _, _ = self.neighbor_sampler.get_historical_neighbors(
            node_ids=node_ids,
            node_interact_times=both_times,
            num_neighbors=self.num_neighbors,
        )
        hists = np.stack([self._build_freq_hist(neighbor_node_ids[i]) for i in range(len(node_ids))], axis=0)
        hists_t = torch.from_numpy(hists).to(self.device)
        pos_vec = self.position_encoder(hists_t)

        src_pos_vec = pos_vec[:len(src_node_ids)]
        dst_pos_vec = pos_vec[len(src_node_ids):len(src_node_ids) + len(dst_node_ids)]

        self._apply_pending_messages_to_memory(node_ids=node_ids)

        unique_src_node_ids, new_src_node_raw_messages = self.compute_new_node_raw_messages(
            src_node_ids=src_node_ids,
            dst_node_ids=dst_node_ids,
            node_interact_times=node_interact_times,
            edge_ids=edge_ids,
            src_pos_vec=src_pos_vec,
            dst_pos_vec=dst_pos_vec,
        )
        unique_dst_node_ids, new_dst_node_raw_messages = self.compute_new_node_raw_messages(
            src_node_ids=dst_node_ids,
            dst_node_ids=src_node_ids,
            node_interact_times=node_interact_times,
            edge_ids=edge_ids,
            src_pos_vec=dst_pos_vec,
            dst_pos_vec=src_pos_vec,
        )
        self._store_pending_messages(
            src_node_ids=unique_src_node_ids,
            src_messages=new_src_node_raw_messages,
            dst_node_ids=unique_dst_node_ids,
            dst_messages=new_dst_node_raw_messages,
        )

        if self.training:
            return anomaly_scores, scores_beh, scores_state, scores_state_tilde
        return anomaly_scores
