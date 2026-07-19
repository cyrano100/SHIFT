import argparse
import json
import logging
import os
import random
import time
import warnings
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score
from tqdm import tqdm

from models.model_dgraph_fast import SHIFTDGraphFast
from utils.DataLoader import Data, get_idx_data_loader
from utils.utils import convert_to_gpu, create_optimizer, get_parameter_sizes
from utils.utils import score_contrastive_loss, score_rank_loss_soft, set_random_seed


class ArrayNeighborSampler:
    def __init__(self, data: Data, num_nodes: int, sample_neighbor_strategy: str = "recent", seed: int = None):
        self.sample_neighbor_strategy = sample_neighbor_strategy
        self.seed = seed
        self.random_state = np.random.RandomState(seed) if seed is not None else np.random

        src = np.concatenate([data.src_node_ids, data.dst_node_ids]).astype(np.longlong, copy=False)
        nbr = np.concatenate([data.dst_node_ids, data.src_node_ids]).astype(np.longlong, copy=False)
        eid = np.concatenate([data.edge_ids, data.edge_ids]).astype(np.longlong, copy=False)
        ts = np.concatenate([data.node_interact_times, data.node_interact_times]).astype(np.float32, copy=False)

        order = np.lexsort((ts, src))
        src_sorted = src[order]
        self.neighbor_ids = nbr[order]
        self.edge_ids = eid[order]
        self.times = ts[order]

        counts = np.bincount(src_sorted, minlength=num_nodes)
        self.indptr = np.zeros(num_nodes + 1, dtype=np.int64)
        self.indptr[1:] = np.cumsum(counts)

    def reset_random_state(self):
        if self.seed is not None:
            self.random_state = np.random.RandomState(self.seed)

    def find_neighbors_before(self, node_id: int, interact_time: float, return_sampled_probabilities: bool = False):
        start = self.indptr[node_id]
        end = self.indptr[node_id + 1]
        node_times = self.times[start:end]
        cutoff = np.searchsorted(node_times, interact_time)
        left = start
        right = start + cutoff
        return self.neighbor_ids[left:right], self.edge_ids[left:right], self.times[left:right], None

    def get_historical_neighbors(self, node_ids: np.ndarray, node_interact_times: np.ndarray, num_neighbors: int = 20):
        nodes_neighbor_ids = np.zeros((len(node_ids), num_neighbors), dtype=np.longlong)
        nodes_edge_ids = np.zeros((len(node_ids), num_neighbors), dtype=np.longlong)
        nodes_neighbor_times = np.zeros((len(node_ids), num_neighbors), dtype=np.float32)

        for idx, (node_id, node_interact_time) in enumerate(zip(node_ids, node_interact_times)):
            node_neighbor_ids, node_edge_ids, node_neighbor_times, _ = self.find_neighbors_before(
                node_id=int(node_id),
                interact_time=float(node_interact_time),
            )
            if len(node_neighbor_ids) == 0:
                continue

            if self.sample_neighbor_strategy == "recent":
                node_neighbor_ids = node_neighbor_ids[-num_neighbors:]
                node_edge_ids = node_edge_ids[-num_neighbors:]
                node_neighbor_times = node_neighbor_times[-num_neighbors:]
                offset = num_neighbors - len(node_neighbor_ids)
                nodes_neighbor_ids[idx, offset:] = node_neighbor_ids
                nodes_edge_ids[idx, offset:] = node_edge_ids
                nodes_neighbor_times[idx, offset:] = node_neighbor_times
            elif self.sample_neighbor_strategy == "uniform":
                sampled_indices = self.random_state.choice(a=len(node_neighbor_ids), size=num_neighbors)
                sampled_times = node_neighbor_times[sampled_indices]
                sorted_position = sampled_times.argsort()
                sampled_indices = sampled_indices[sorted_position]
                nodes_neighbor_ids[idx, :] = node_neighbor_ids[sampled_indices]
                nodes_edge_ids[idx, :] = node_edge_ids[sampled_indices]
                nodes_neighbor_times[idx, :] = node_neighbor_times[sampled_indices]
            else:
                raise ValueError(f"Unsupported sample_neighbor_strategy for Dgraph fast sampler: {self.sample_neighbor_strategy}")

        return nodes_neighbor_ids, nodes_edge_ids, nodes_neighbor_times


def get_dgraph_data_from_csv(source_csv: Path, val_ratio: float, test_ratio: float, mask_label: bool, mask_ratio: float, seed: int):
    graph_df = pd.read_csv(source_csv, usecols=["u", "i", "ts", "label", "idx"])
    graph_df["label"] = (graph_df["label"].to_numpy() > 0).astype(np.float32)

    max_node_id = int(max(graph_df.u.max(), graph_df.i.max()))
    num_nodes = max_node_id + 1
    val_time, test_time = list(np.quantile(graph_df.ts, [(1 - val_ratio - test_ratio), (1 - test_ratio)]))

    src_node_ids = graph_df.u.values.astype(np.longlong)
    dst_node_ids = graph_df.i.values.astype(np.longlong)
    node_interact_times = graph_df.ts.values.astype(np.float64)
    edge_ids = graph_df.idx.values.astype(np.longlong)
    labels = graph_df.label.values.astype(np.float32)

    train_mask = node_interact_times <= val_time
    val_mask = np.logical_and(node_interact_times <= test_time, node_interact_times > val_time)
    test_mask = node_interact_times > test_time

    full_data = Data(src_node_ids, dst_node_ids, node_interact_times, edge_ids, labels)
    train_data = Data(src_node_ids[train_mask], dst_node_ids[train_mask], node_interact_times[train_mask], edge_ids[train_mask], labels[train_mask])
    val_data = Data(src_node_ids[val_mask], dst_node_ids[val_mask], node_interact_times[val_mask], edge_ids[val_mask], labels[val_mask])
    test_data = Data(src_node_ids[test_mask], dst_node_ids[test_mask], node_interact_times[test_mask], edge_ids[test_mask], labels[test_mask])

    if mask_label:
        random.seed(seed)
        np.random.seed(seed)
        train_labels = train_data.labels.copy()
        all_idx = np.arange(len(train_labels))
        num_mask = int(len(all_idx) * mask_ratio)
        mask_idx = np.random.choice(all_idx, size=num_mask, replace=False)
        train_labels[mask_idx] = -1
        train_data.labels = train_labels

    metadata = {
        "source_csv": str(source_csv),
        "num_edges": int(len(graph_df)),
        "num_nodes": int(num_nodes),
        "num_anomalies": int(labels.sum()),
        "anomaly_ratio": float(labels.sum() / len(labels)),
    }
    return full_data, train_data, val_data, test_data, num_nodes, metadata


def safe_auc(predicts: torch.Tensor, labels: torch.Tensor) -> float:
    y_score = predicts.detach().cpu().numpy()
    y_true = labels.detach().cpu().numpy()
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true=y_true, y_score=y_score))


def safe_ap(predicts: torch.Tensor, labels: torch.Tensor) -> float:
    y_score = predicts.detach().cpu().numpy()
    y_true = labels.detach().cpu().numpy()
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(average_precision_score(y_true=y_true, y_score=y_score))


def reset_cuda_peak_memory(device: str):
    if device.startswith("cuda") and torch.cuda.is_available():
        cuda_device = torch.device(device)
        torch.cuda.synchronize(cuda_device)
        torch.cuda.reset_peak_memory_stats(cuda_device)


def get_cuda_peak_memory_mb(device: str) -> dict:
    if not (device.startswith("cuda") and torch.cuda.is_available()):
        return {"allocated_mb": None, "reserved_mb": None}
    cuda_device = torch.device(device)
    torch.cuda.synchronize(cuda_device)
    return {
        "allocated_mb": float(torch.cuda.max_memory_allocated(cuda_device) / 1024 / 1024),
        "reserved_mb": float(torch.cuda.max_memory_reserved(cuda_device) / 1024 / 1024),
    }


def evaluate_model(model, neighbor_sampler, data_loader, data: Data, loss_func):
    model.set_neighbor_sampler(neighbor_sampler)
    model.eval()
    total_loss, y_trues, y_predicts = 0.0, [], []
    with torch.no_grad():
        loader_tqdm = tqdm(data_loader, ncols=120, leave=False)
        for batch_idx, data_indices in enumerate(loader_tqdm):
            data_indices = data_indices.numpy()
            scores = model(
                src_node_ids=data.src_node_ids[data_indices],
                dst_node_ids=data.dst_node_ids[data_indices],
                node_interact_times=data.node_interact_times[data_indices],
                edge_ids=data.edge_ids[data_indices],
            )
            predicts = scores.squeeze(-1)
            labels = torch.from_numpy(data.labels[data_indices]).float().to(predicts.device)
            total_loss += loss_func(predicts, labels).item()
            y_trues.append(labels)
            y_predicts.append(predicts.sigmoid())

    total_loss /= max(batch_idx + 1, 1)
    labels = torch.cat(y_trues, dim=0)
    predicts = torch.cat(y_predicts, dim=0)
    return total_loss, {
        "roc_auc": safe_auc(predicts, labels),
        "average_precision": safe_ap(predicts, labels),
    }


class MetricEarlyStopper:
    def __init__(self, patience: int):
        self.patience = patience
        self.counter = 0
        self.best_score = None
        self.best_epoch = 0

    def step(self, score: float, epoch: int) -> bool:
        if np.isnan(score):
            self.counter += 1
        elif self.best_score is None or score >= self.best_score:
            self.best_score = score
            self.best_epoch = epoch
            self.counter = 0
        else:
            self.counter += 1
        return self.counter >= self.patience


def train_single_run(args, run: int):
    set_random_seed(seed=run)

    full_data, train_data, val_data, test_data, num_nodes, metadata = get_dgraph_data_from_csv(
        source_csv=Path(args.source_csv),
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        mask_label=args.mask_label,
        mask_ratio=args.mask_ratio,
        seed=run,
    )
    neighbor_sampler = ArrayNeighborSampler(
        data=full_data,
        num_nodes=num_nodes,
        sample_neighbor_strategy=args.sample_neighbor_strategy,
        seed=1,
    )

    train_loader = get_idx_data_loader(list(range(len(train_data.src_node_ids))), args.batch_size, shuffle=False)
    val_loader = get_idx_data_loader(list(range(len(val_data.src_node_ids))), args.batch_size, shuffle=False)
    test_loader = get_idx_data_loader(list(range(len(test_data.src_node_ids))), args.batch_size, shuffle=False)

    save_model_name = f"anomaly_detection_{args.model_name}_seed{run}"
    run_dir = Path(args.output_root) / "logs" / args.model_name / args.dataset_name / save_model_name
    run_dir.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger(f"dgraph_full_fast_run_{run}")
    logger.handlers = []
    logger.setLevel(logging.DEBUG)
    formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    fh = logging.FileHandler(run_dir / f"{time.time()}.log")
    fh.setFormatter(formatter)
    fh.setLevel(logging.DEBUG)
    logger.addHandler(fh)
    ch = logging.StreamHandler()
    ch.setFormatter(formatter)
    ch.setLevel(logging.INFO)
    logger.addHandler(ch)

    logger.info(f"********** Dgraph full fast run seed {run} starts. **********")
    logger.info(f"configuration is {args}")
    logger.info(f"metadata: {metadata}")
    logger.info(f"train edges={train_data.num_interactions}, val edges={val_data.num_interactions}, test edges={test_data.num_interactions}")

    model = SHIFTDGraphFast(
        memory_dim=args.mem_dim,
        time_feat_dim=args.time_feat_dim,
        num_nodes=num_nodes,
        neighbor_sampler=neighbor_sampler,
        num_neighbors=args.num_neighbors,
        rep_dim=args.rep_dim,
        dropout=args.dropout,
        device=args.device,
    )
    logger.info(f"model name: {args.model_name}, #parameters: {get_parameter_sizes(model) * 4 / 1024 / 1024:.2f} MB")
    optimizer = create_optimizer(model=model, optimizer_name=args.optimizer, learning_rate=args.learning_rate, weight_decay=args.weight_decay)
    model = convert_to_gpu(model, device=args.device)

    loss_func = nn.BCEWithLogitsLoss()
    early_stopper = MetricEarlyStopper(patience=args.patience)

    run_start = time.time()
    reset_cuda_peak_memory(args.device)
    train_start = time.time()

    for epoch in range(args.num_epochs):
        model.train()
        model.set_neighbor_sampler(neighbor_sampler)
        model.reset_memory_bank()

        train_total_loss, train_y_trues, train_y_predicts = 0.0, [], []
        neg_nodes_np = np.unique(np.concatenate([train_data.src_node_ids, train_data.dst_node_ids], axis=0))
        negative_train_nodes = torch.from_numpy(neg_nodes_np).long().to(args.device)
        train_tqdm = tqdm(train_loader, ncols=120)

        for batch_idx, data_indices in enumerate(train_tqdm):
            data_indices = data_indices.numpy()
            scores, scores_beh, scores_state, scores_state_tilde = model(
                src_node_ids=train_data.src_node_ids[data_indices],
                dst_node_ids=train_data.dst_node_ids[data_indices],
                node_interact_times=train_data.node_interact_times[data_indices],
                edge_ids=train_data.edge_ids[data_indices],
                negative_train_nodes=negative_train_nodes,
            )

            predicts = scores.squeeze(-1)
            labels = torch.from_numpy(train_data.labels[data_indices]).float().to(predicts.device)
            valid_mask = labels != -1

            loss_sup = predicts.new_zeros(())
            if valid_mask.sum() > 0:
                loss_sup = loss_func(predicts[valid_mask], labels[valid_mask])
                train_y_trues.append(labels[valid_mask])
                train_y_predicts.append(predicts[valid_mask].sigmoid())

            loss_aln = score_contrastive_loss(scores_beh, scores_state, tau=args.cl_tau)
            loss_dev = score_rank_loss_soft(scores_state, scores_state_tilde, tau=args.cl_tau)
            loss = loss_sup + args.omega1 * loss_aln + args.omega2 * loss_dev

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_total_loss += loss.item()
            train_tqdm.set_description(f"Epoch: {epoch + 1}, train batch {batch_idx + 1}, loss: {loss.item():.4f}")
            model.memory_bank.detach_memory_bank()

        train_total_loss /= max(batch_idx + 1, 1)
        train_auc = safe_auc(torch.cat(train_y_predicts), torch.cat(train_y_trues)) if train_y_trues else float("nan")
        val_loss, val_metrics = evaluate_model(model, neighbor_sampler, val_loader, val_data, loss_func)
        val_auc = val_metrics["roc_auc"]
        logger.info(
            f"Epoch {epoch + 1}: train_loss={train_total_loss:.4f}, train_roc_auc={train_auc:.4f}, "
            f"val_loss={val_loss:.4f}, val_roc_auc={val_auc:.4f}, "
            f"val_average_precision={val_metrics['average_precision']:.6f}"
        )

        if early_stopper.step(val_auc, epoch + 1):
            logger.info(f"early stop at epoch {epoch + 1}; best val epoch was {early_stopper.best_epoch}")
            break

    training_time = time.time() - train_start
    train_peak_memory = get_cuda_peak_memory_mb(args.device)
    logger.info(
        f"training_time={training_time:.2f}s, "
        f"train_peak_allocated_mb={train_peak_memory['allocated_mb']}, "
        f"train_peak_reserved_mb={train_peak_memory['reserved_mb']}"
    )

    reset_cuda_peak_memory(args.device)
    infer_start = time.time()
    test_loss, test_metrics = evaluate_model(model, neighbor_sampler, test_loader, test_data, loss_func)
    inference_time = time.time() - infer_start
    test_peak_memory = get_cuda_peak_memory_mb(args.device)
    run_time = time.time() - run_start

    result = {
        "seed": run,
        "dataset_name": args.dataset_name,
        "metadata": metadata,
        "best_val_epoch": early_stopper.best_epoch,
        "best_val_roc_auc": early_stopper.best_score,
        "test_loss": test_loss,
        "test metrics": test_metrics,
        "training_time_seconds": training_time,
        "final_inference_time_seconds": inference_time,
        "peak_train_gpu_memory": train_peak_memory,
        "peak_test_gpu_memory": test_peak_memory,
        "run_time_seconds": run_time,
    }

    logger.info(f"Run seed {run} cost {run_time:.2f} seconds.")
    logger.info(
        f"test roc_auc={test_metrics['roc_auc']:.4f}, "
        f"test_average_precision={test_metrics['average_precision']:.6f}"
    )
    logger.info(
        f"final_inference_time={inference_time:.2f}s, "
        f"test_peak_allocated_mb={test_peak_memory['allocated_mb']}, "
        f"test_peak_reserved_mb={test_peak_memory['reserved_mb']}"
    )

    save_dir = Path(args.output_root) / "saved_results" / args.model_name / args.dataset_name
    save_dir.mkdir(parents=True, exist_ok=True)
    with (save_dir / f"{save_model_name}.json").open("w") as f:
        json.dump(result, f, indent=4)
    return result


def parse_args():
    parser = argparse.ArgumentParser("Full Dgraph fast SHIFT runner")
    parser.add_argument("--source_csv", type=str, default="./processed_data/dgraph/ml_dgraph.csv")
    parser.add_argument("--dataset_name", type=str, default="dgraph")
    parser.add_argument("--output_root", type=str, default="./dgraph_full_fast_outputs")
    parser.add_argument("--batch_size", type=int, default=500)
    parser.add_argument("--model_name", type=str, default="SHIFT_DGRAPH_FAST")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--num_neighbors", type=int, default=5)
    parser.add_argument("--sample_neighbor_strategy", type=str, default="recent", choices=["recent", "uniform"])
    parser.add_argument("--time_feat_dim", type=int, default=100)
    parser.add_argument("--mem_dim", type=int, default=172)
    parser.add_argument("--rep_dim", type=int, default=80)
    parser.add_argument("--learning_rate", type=float, default=0.0001)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--num_epochs", type=int, default=20)
    parser.add_argument("--optimizer", type=str, default="Adam", choices=["SGD", "Adam", "RMSprop"])
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--val_ratio", type=float, default=0.15)
    parser.add_argument("--test_ratio", type=float, default=0.15)
    parser.add_argument("--num_runs", type=int, default=1)
    parser.add_argument("--start_seed", type=int, default=0)
    parser.add_argument("--mask_label", action="store_true")
    parser.add_argument("--mask_ratio", type=float, default=0.9)
    parser.add_argument("--cl_tau", type=float, default=1.0)
    parser.add_argument("--omega1", type=float, default=0.05)
    parser.add_argument("--omega2", type=float, default=0.05)
    args = parser.parse_args()
    if args.device == "cuda":
        args.device = f"cuda:{args.gpu}"
    elif args.device == "mps":
        args.device = "mps"
    elif args.device == "cpu":
        args.device = "cpu"
    elif torch.cuda.is_available() and args.gpu >= 0:
        args.device = f"cuda:{args.gpu}"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        args.device = "mps"
    else:
        args.device = "cpu"
    return args


def main():
    warnings.filterwarnings("ignore")
    args = parse_args()
    all_results = []
    for seed in range(args.start_seed, args.start_seed + args.num_runs):
        all_results.append(train_single_run(args, seed))

    auc_values = [result["test metrics"]["roc_auc"] for result in all_results]
    ap_values = [result["test metrics"]["average_precision"] for result in all_results]
    summary = {
        "dataset_name": args.dataset_name,
        "start_seed": args.start_seed,
        "num_runs": args.num_runs,
        "test_roc_auc_values": auc_values,
        "test_roc_auc_mean": float(np.nanmean(auc_values)),
        "test_roc_auc_std": float(np.nanstd(auc_values, ddof=1)) if len(auc_values) > 1 else 0.0,
        "test_average_precision_values": ap_values,
        "test_average_precision_mean": float(np.nanmean(ap_values)),
        "test_average_precision_std": float(np.nanstd(ap_values, ddof=1)) if len(ap_values) > 1 else 0.0,
        "runs": all_results,
    }
    save_dir = Path(args.output_root) / "saved_results" / args.model_name / args.dataset_name
    save_dir.mkdir(parents=True, exist_ok=True)
    with (save_dir / f"summary_seed{args.start_seed}_runs{args.num_runs}.json").open("w") as f:
        json.dump(summary, f, indent=4)
    print(json.dumps(summary, indent=4))


if __name__ == "__main__":
    main()
