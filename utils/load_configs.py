import argparse
import sys
import torch


DEFAULT_LOSS_WEIGHTS = {
    'wikipedia': (0.05, 0.05),
    'mooc': (0.05, 0.05),
    'reddit': (0.05, 0.05),
    'bitcoinalpha': (0.5, 0.1),
    'bitcoinotc': (0.5, 0.05),
    'amazon': (0.05, 0.05),
    'yelp': (0.05, 0.05),
}


def load_default_loss_weights(args):
    """Fill unspecified loss weights while preserving explicit CLI values."""
    omega1, omega2 = DEFAULT_LOSS_WEIGHTS.get(args.dataset_name, (0.0, 0.0))
    if args.omega1 is None:
        args.omega1 = omega1
    if args.omega2 is None:
        args.omega2 = omega2
    return args


def get_anomaly_detection_args():
    """
    get the args for the anomaly detection task
    :return:
    """
    # arguments
    parser = argparse.ArgumentParser('Interface for the anomaly detection task')
    parser.add_argument('--dataset_name', type=str, help='dataset to be used', default='wikipedia', choices=['wikipedia', 'mooc', 'reddit', 'bitcoinalpha', 'bitcoinotc', 'amazon', 'yelp', 'synthetic_1', 'synthetic_5', 'synthetic_10'])
    parser.add_argument('--batch_size', type=int, default=200, help='batch size')
    parser.add_argument('--model_name', type=str, default='SHIFT', help='name of the model')
    parser.add_argument('--gpu', type=int, default=0, help='number of gpu to use')

    parser.add_argument('--num_neighbors', type=int, default=10, help='number of neighbors to sample for each node')
    parser.add_argument('--sample_neighbor_strategy', type=str, default='recent', choices=['uniform', 'recent', 'time_interval_aware'], help='how to sample historical neighbors')
    parser.add_argument('--time_scaling_factor', default=1e-6, type=float, help='the hyperparameter that controls the sampling preference with time interval, '
                        'a large time_scaling_factor tends to sample more on recent links, 0.0 corresponds to uniform sampling, '
                        'it works when sample_neighbor_strategy == time_interval_aware')
    parser.add_argument('--num_walk_heads', type=int, default=8, help='number of heads used for the attention in walk encoder')
    parser.add_argument('--num_heads', type=int, default=2, help='number of heads used in attention layer')
    parser.add_argument('--num_layers', type=int, default=1, help='number of model layers')
    parser.add_argument('--walk_length', type=int, default=1, help='length of each random walk')
    parser.add_argument('--time_gap', type=int, default=2000, help='time gap for neighbors to compute node features')
    parser.add_argument('--time_feat_dim', type=int, default=100, help='dimension of the time embedding')
    parser.add_argument('--position_feat_dim', type=int, default=172, help='dimension of the position embedding')
    parser.add_argument('--mem_dim', type=int, default=172, help='dimension of the memory')
    parser.add_argument('--patch_size', type=int, default=1, help='patch size')
    parser.add_argument('--channel_embedding_dim', type=int, default=50, help='dimension of each channel embedding')
    parser.add_argument('--rep_dim', type=int, default=80, help='dimension of final embedding')
    parser.add_argument('--tau', type=float, default=1.0, help='temperature for logit adjustment')
    parser.add_argument('--max_input_sequence_length', type=int, default=32, help='maximal length of the input sequence of each node')
    parser.add_argument('--learning_rate', type=float, default=0.0001, help='learning rate')
    parser.add_argument('--dropout', type=float, default=0.1, help='dropout rate')
    parser.add_argument('--num_epochs', type=int, default=100, help='number of epochs')
    parser.add_argument('--optimizer', type=str, default='Adam', choices=['SGD', 'Adam', 'RMSprop'], help='name of optimizer')
    parser.add_argument('--weight_decay', type=float, default=0.0, help='weight decay')
    parser.add_argument('--patience', type=int, default=5, help='patience for early stopping')
    parser.add_argument('--val_ratio', type=float, default=0.15, help='ratio of validation set')
    parser.add_argument('--test_ratio', type=float, default=0.15, help='ratio of test set')
    parser.add_argument('--num_runs', type=int, default=5, help='number of runs')
    parser.add_argument('--test_interval_epochs', type=int, default=10, help='how many epochs to perform testing once')
    parser.add_argument('--load_best_configs', action='store_true', default=False, help='whether to load the best configurations')
    parser.add_argument('--mask_label', action='store_true', help='whether to use weak supervision by masking part of training labels')
    parser.add_argument('--mask_ratio', type=float, default=0.9, help='ratio of training labels to mask as unlabeled')
    parser.add_argument('--cl_tau', default=True, help='temperature (tau) for score-level contrastive/ranking loss.')
    parser.add_argument('--omega1', type=float, default=None, help='weight of cross-view alignment loss (default: dataset-specific)')
    parser.add_argument('--omega2', type=float, default=None, help='weight of dynamic deviation loss (default: dataset-specific)')

    try:
        args = parser.parse_args()
        args = load_default_loss_weights(args)
        args.device = f'cuda:{args.gpu}' if torch.cuda.is_available() and args.gpu >= 0 else 'cpu'
    except:
        parser.print_help()
        sys.exit()

    return args
