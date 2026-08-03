import argparse


def args_parser():
    parser = argparse.ArgumentParser()

    # federated learning
    parser.add_argument('--rounds', type=int, default=200)
    parser.add_argument('--num_users', type=int, default=8)
    parser.add_argument('--frac', type=float, default=1.0)
    parser.add_argument('--train_ep', type=int, default=4)
    parser.add_argument('--local_bs', type=int, default=4)
    parser.add_argument('--lr', type=float, default=0.01)
    parser.add_argument('--momentum', type=float, default=0.5)

    # model
    parser.add_argument('--num_channels', type=int, default=1)
    parser.add_argument('--num_classes', type=int, default=10)
    parser.add_argument('--out_channels', type=int, default=20)

    # prototype
    parser.add_argument('--ld', type=float, default=1.0)
    parser.add_argument('--proto_dim', type=int, default=512)
    parser.add_argument('--temperature', type=float, default=0.1)

    # Sinkhorn-Knopp
    parser.add_argument('--sk_iters', type=int, default=30)
    parser.add_argument('--sk_epsilon', type=float, default=0.01)

    # backbone
    parser.add_argument('--use_large_backbone', type=int, default=0)

    # config
    parser.add_argument('--data_dir', type=str, default='./data/')
    parser.add_argument('--dataset', type=str, default='cifar10')
    parser.add_argument('--gpu', default=0)
    parser.add_argument('--optimizer', type=str, default='sgd')
    parser.add_argument('--iid', type=int, default=0)
    parser.add_argument('--stopping_rounds', type=int, default=10)
    parser.add_argument('--verbose', type=int, default=0)
    parser.add_argument('--seed', type=int, default=1234)
    parser.add_argument('--test_ep', type=int, default=10)
    parser.add_argument('--tb_dir', type=str, default='./tensorboard/',
                        help='TensorBoard log directory')

    # client data
    parser.add_argument('--ways', type=int, default=3)
    parser.add_argument('--shots', type=int, default=100)
    parser.add_argument('--train_shots_max', type=int, default=200)
    parser.add_argument('--test_shots', type=int, default=15)
    parser.add_argument('--stdev', type=int, default=2)

    args = parser.parse_args()

    if args.dataset == 'cifar100':
        args.num_classes = 100
    elif args.dataset == 'cifar10':
        args.num_classes = 10
    elif args.dataset == 'mnist':
        args.num_classes = 10
    elif args.dataset == 'fashion-mnist':
        args.num_classes = 10
    elif args.dataset == 'emnist':
        args.num_classes = 47
    elif args.dataset == 'tiny-imagenet':
        args.num_classes = 200

    args.is_grayscale = args.dataset in ('mnist', 'fashion-mnist', 'emnist')

    return args
