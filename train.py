import os
import sys
import time
import json
import logging
import warnings
import numpy as np
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from models.model import SHIFT

from utils.utils import Data, NeighborSampler, EarlyStopping
from utils.utils import set_random_seed, convert_to_gpu, get_parameter_sizes, create_optimizer, get_neighbor_sampler, score_contrastive_loss, score_rank_loss_soft
from utils.load_configs import get_anomaly_detection_args
from utils.metrics import get_amomaly_detection_metrics
from utils.DataLoader import get_idx_data_loader, get_anomaly_detection_data


def evaluate_model(model: nn.Module, neighbor_sampler: NeighborSampler, evaluate_idx_data_loader: DataLoader,
                                       evaluate_data: Data, loss_func: nn.Module, num_neighbors: int = 20, time_gap: int = 2000):
    model.set_neighbor_sampler(neighbor_sampler)

    model.eval()

    with torch.no_grad():
        evaluate_total_loss, evaluate_y_trues, evaluate_y_predicts = 0.0, [], []
        evaluate_idx_data_loader_tqdm = tqdm(evaluate_idx_data_loader, ncols=120)
        for batch_idx, evaluate_data_indices in enumerate(evaluate_idx_data_loader_tqdm):
            evaluate_data_indices = evaluate_data_indices.numpy()
            batch_src_node_ids, batch_dst_node_ids, batch_node_interact_times, batch_edge_ids, batch_labels = \
                evaluate_data.src_node_ids[evaluate_data_indices],  evaluate_data.dst_node_ids[evaluate_data_indices], \
                evaluate_data.node_interact_times[evaluate_data_indices], evaluate_data.edge_ids[evaluate_data_indices], evaluate_data.labels[evaluate_data_indices]

            anomaly_scores = model(src_node_ids=batch_src_node_ids,
                                   dst_node_ids=batch_dst_node_ids,
                                   node_interact_times=batch_node_interact_times,
                                   edge_ids=batch_edge_ids)
            
            predicts = anomaly_scores.squeeze(-1)
            labels = torch.from_numpy(batch_labels).float().to(predicts.device)
            loss = loss_func(predicts, labels)

            evaluate_total_loss += loss.item()

            evaluate_y_trues.append(labels)
            evaluate_y_predicts.append(predicts.sigmoid())

        evaluate_total_loss /= (batch_idx + 1)
        evaluate_y_trues = torch.cat(evaluate_y_trues, dim=0)
        evaluate_y_predicts = torch.cat(evaluate_y_predicts, dim=0)

        evaluate_metrics = get_amomaly_detection_metrics(predicts=evaluate_y_predicts, labels=evaluate_y_trues)

    return evaluate_total_loss, evaluate_metrics


if __name__ == "__main__":

    warnings.filterwarnings('ignore')

    # get arguments
    args = get_anomaly_detection_args()

    # get data for training, validation and testing
    full_data, train_data, val_data, test_data, num_nodes = \
        get_anomaly_detection_data(dataset_name=args.dataset_name, val_ratio=args.val_ratio, test_ratio=args.test_ratio, mask_label=args.mask_label, mask_ratio=args.mask_ratio)

    # initialize validation and test neighbor sampler to retrieve temporal graph
    full_neighbor_sampler = get_neighbor_sampler(data=full_data, sample_neighbor_strategy=args.sample_neighbor_strategy,
                                                 time_scaling_factor=args.time_scaling_factor, seed=1)

    # get data loaders
    train_idx_data_loader = get_idx_data_loader(indices_list=list(range(len(train_data.src_node_ids))), batch_size=args.batch_size, shuffle=False)
    val_idx_data_loader = get_idx_data_loader(indices_list=list(range(len(val_data.src_node_ids))), batch_size=args.batch_size, shuffle=False)
    test_idx_data_loader = get_idx_data_loader(indices_list=list(range(len(test_data.src_node_ids))), batch_size=args.batch_size, shuffle=False)

    val_metric_all_runs, test_metric_all_runs = [], []

    for run in range(args.num_runs):

        set_random_seed(seed=run)

        args.seed = run
        args.load_model_name = f'{args.model_name}_seed{args.seed}'
        args.save_model_name = f'anomaly_detection_{args.model_name}_seed{args.seed}'

        logging.basicConfig(level=logging.INFO)
        logger = logging.getLogger()
        logger.setLevel(logging.DEBUG)
        os.makedirs(f"./logs/{args.model_name}/{args.dataset_name}/{args.save_model_name}/", exist_ok=True)
        fh = logging.FileHandler(f"./logs/{args.model_name}/{args.dataset_name}/{args.save_model_name}/{str(time.time())}.log")
        fh.setLevel(logging.DEBUG)
        ch = logging.StreamHandler()
        ch.setLevel(logging.WARNING)
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        fh.setFormatter(formatter)
        ch.setFormatter(formatter)
        logger.addHandler(fh)
        logger.addHandler(ch)

        run_start_time = time.time()
        logger.info(f"********** Run {run + 1} starts. **********")

        logger.info(f'configuration is {args}')

        model = SHIFT(memory_dim=args.mem_dim, time_feat_dim=args.time_feat_dim, num_nodes = num_nodes, neighbor_sampler=full_neighbor_sampler,
                                    num_neighbors=args.num_neighbors, rep_dim=args.rep_dim, dropout=args.dropout, device=args.device)
        
        logger.info(f'model -> {model}')
        logger.info(f'model name: {args.model_name}, #parameters: {get_parameter_sizes(model) * 4} B, '
                    f'{get_parameter_sizes(model) * 4 / 1024} KB, {get_parameter_sizes(model) * 4 / 1024 / 1024} MB.')

        optimizer = create_optimizer(model=model, optimizer_name=args.optimizer, learning_rate=args.learning_rate, weight_decay=args.weight_decay)

        model = convert_to_gpu(model, device=args.device)

        for node_id, node_raw_messages in model.memory_bank.node_raw_messages.items():
            new_node_raw_messages = []
            for node_raw_message in node_raw_messages:
                new_node_raw_messages.append((node_raw_message[0].to(args.device), node_raw_message[1]))
            model.memory_bank.node_raw_messages[node_id] = new_node_raw_messages

        save_model_folder = f"./saved_models/{args.model_name}/{args.dataset_name}/{args.save_model_name}/"
        os.makedirs(save_model_folder, exist_ok=True)

        early_stopping = EarlyStopping(patience=args.patience, save_model_folder=save_model_folder,
                                       save_model_name=args.save_model_name, logger=logger, model_name=args.model_name)

        loss_func = nn.BCEWithLogitsLoss()

        for epoch in range(args.num_epochs):

            model.train()
            model.set_neighbor_sampler(full_neighbor_sampler)

            model.memory_bank.__init_memory_bank__()

            train_total_loss, train_y_trues, train_y_predicts = 0.0, [], []
            train_idx_data_loader_tqdm = tqdm(train_idx_data_loader, ncols=120)
            neg_nodes_np = np.unique(np.concatenate([train_data.src_node_ids, train_data.dst_node_ids], axis=0))
            negative_train_nodes = torch.from_numpy(neg_nodes_np).long().to(args.device)
            for batch_idx, train_data_indices in enumerate(train_idx_data_loader_tqdm):
                train_data_indices = train_data_indices.numpy()
                batch_src_node_ids, batch_dst_node_ids, batch_node_interact_times, batch_edge_ids, batch_labels = \
                    train_data.src_node_ids[train_data_indices], train_data.dst_node_ids[train_data_indices], train_data.node_interact_times[train_data_indices], \
                    train_data.edge_ids[train_data_indices], train_data.labels[train_data_indices]

                scores, scores_beh, scores_state, scores_state_tilde = model(
                    src_node_ids=batch_src_node_ids,
                    dst_node_ids=batch_dst_node_ids,
                    node_interact_times=batch_node_interact_times,
                    edge_ids=batch_edge_ids,
                    negative_train_nodes=negative_train_nodes
                )

                predicts = scores.squeeze(-1)
                labels = torch.from_numpy(batch_labels).float().to(predicts.device)
                valid_mask = (labels != -1)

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

                train_idx_data_loader_tqdm.set_description(f'Epoch: {epoch + 1}, train for the {batch_idx + 1}-th batch, train loss: {loss.item()}')

                model.memory_bank.detach_memory_bank()

            train_total_loss /= (batch_idx + 1)
            train_y_trues = torch.cat(train_y_trues, dim=0)
            train_y_predicts = torch.cat(train_y_predicts, dim=0)

            train_metrics = get_amomaly_detection_metrics(predicts=train_y_predicts, labels=train_y_trues)

            val_total_loss, val_metrics = evaluate_model(model=model,
                                                         neighbor_sampler=full_neighbor_sampler,
                                                         evaluate_idx_data_loader=val_idx_data_loader,
                                                         evaluate_data=val_data,
                                                         loss_func=loss_func,
                                                         num_neighbors=args.num_neighbors,
                                                         time_gap=args.time_gap)

            logger.info(f'Epoch: {epoch + 1}, learning rate: {optimizer.param_groups[0]["lr"]}, train loss: {train_total_loss:.4f}')
            for metric_name in train_metrics.keys():
                logger.info(f'train {metric_name}, {train_metrics[metric_name]:.4f}')
            logger.info(f'validate loss: {val_total_loss:.4f}')
            for metric_name in val_metrics.keys():
                logger.info(f'validate {metric_name}, {val_metrics[metric_name]:.4f}')

            if (epoch + 1) % args.test_interval_epochs == 0:
                val_backup_memory_bank = model.memory_bank.backup_memory_bank()

                test_total_loss, test_metrics = evaluate_model(model=model,
                                                               neighbor_sampler=full_neighbor_sampler,
                                                               evaluate_idx_data_loader=test_idx_data_loader,
                                                               evaluate_data=test_data,
                                                               loss_func=loss_func,
                                                               num_neighbors=args.num_neighbors,
                                                               time_gap=args.time_gap)

                model.memory_bank.reload_memory_bank(val_backup_memory_bank)

                logger.info(f'test loss: {test_total_loss:.4f}')
                for metric_name in test_metrics.keys():
                    logger.info(f'test {metric_name}, {test_metrics[metric_name]:.4f}')

            val_metric_indicator = []
            for metric_name in val_metrics.keys():
                val_metric_indicator.append((metric_name, val_metrics[metric_name], True))
            early_stop = early_stopping.step(val_metric_indicator, model)

            if early_stop:
                break

        early_stopping.load_checkpoint(model)

        logger.info(f'get final performance on dataset {args.dataset_name}...')

        test_total_loss, test_metrics = evaluate_model(model=model,
                                                       neighbor_sampler=full_neighbor_sampler,
                                                       evaluate_idx_data_loader=test_idx_data_loader,
                                                       evaluate_data=test_data,
                                                       loss_func=loss_func,
                                                       num_neighbors=args.num_neighbors,
                                                       time_gap=args.time_gap)

        val_metric_dict, test_metric_dict = {}, {}

        logger.info(f'test loss: {test_total_loss:.4f}')
        for metric_name in test_metrics.keys():
            test_metric = test_metrics[metric_name]
            logger.info(f'test {metric_name}, {test_metric:.4f}')
            test_metric_dict[metric_name] = test_metric

        single_run_time = time.time() - run_start_time
        logger.info(f'Run {run + 1} cost {single_run_time:.2f} seconds.')

        test_metric_all_runs.append(test_metric_dict)

        if run < args.num_runs - 1:
            logger.removeHandler(fh)
            logger.removeHandler(ch)


        result_json = {
            "test metrics": {metric_name: f'{test_metric_dict[metric_name]:.4f}' for metric_name in test_metric_dict}
        }
        result_json = json.dumps(result_json, indent=4)

        save_result_folder = f"./saved_results/{args.model_name}/{args.dataset_name}"
        os.makedirs(save_result_folder, exist_ok=True)
        save_result_path = os.path.join(save_result_folder, f"{args.save_model_name}.json")

        with open(save_result_path, 'w') as file:
            file.write(result_json)

    logger.info(f'metrics over {args.num_runs} runs:')

    for metric_name in test_metric_all_runs[0].keys():
        logger.info(f'test {metric_name}, {[test_metric_single_run[metric_name] for test_metric_single_run in test_metric_all_runs]}')
        logger.info(f'average test {metric_name}, {np.mean([test_metric_single_run[metric_name] for test_metric_single_run in test_metric_all_runs]):.4f} '
                    f'± {np.std([test_metric_single_run[metric_name] for test_metric_single_run in test_metric_all_runs], ddof=1):.4f}')

    sys.exit()
