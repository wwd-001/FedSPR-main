import os
import numpy as np
from torchvision import datasets, transforms
import torch


def continuous_overlap(args, dataset, num_users, max_shots=None):
    if max_shots is None:
        max_shots = args.train_shots_max
    start = 0
    client_classes = []
    for i in range(num_users):
        classes = [(start + j) % args.num_classes for j in range(args.ways)]
        start = (start + args.ways - args.stdev) % args.num_classes
        client_classes.append(classes)

    idxs_per_class = {c: [] for c in range(args.num_classes)}
    for idx, (_, label) in enumerate(dataset):
        idxs_per_class[label].append(idx)

    min_available = min(len(v) for v in idxs_per_class.values()) if idxs_per_class else 0
    actual_shots = min(max_shots, min_available)
    if actual_shots < max_shots:
        actual_shots = max(1, actual_shots)

    user_groups = {}
    classes_list = []
    for client_id, classes in enumerate(client_classes):
        client_indices = []
        for c in classes:
            n = min(actual_shots, len(idxs_per_class[c]))
            selected = np.random.choice(idxs_per_class[c], n, replace=False)
            client_indices.extend(selected)
        user_groups[client_id] = np.array(client_indices)
        classes_list.append(classes)

    return user_groups, classes_list


def get_dataset(args):
    data_dir = args.data_dir

    if args.dataset == 'cifar10':
        trans_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
        ])
        train_dataset = datasets.CIFAR10(data_dir, train=True, download=True, transform=trans_train)
        test_dataset = datasets.CIFAR10(data_dir, train=False, download=True, transform=trans_train)

    elif args.dataset == 'cifar100':
        trans_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))
        ])
        train_dataset = datasets.CIFAR100(data_dir, train=True, download=True, transform=trans_train)
        test_dataset = datasets.CIFAR100(data_dir, train=False, download=True, transform=trans_train)

    elif args.dataset == 'mnist':
        trans_train = transforms.Compose([
            transforms.RandomCrop(28, padding=4),
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
        train_dataset = datasets.MNIST(data_dir, train=True, download=True, transform=trans_train)
        test_dataset = datasets.MNIST(data_dir, train=False, download=True, transform=trans_train)

    elif args.dataset == 'fashion-mnist':
        trans_train = transforms.Compose([
            transforms.RandomCrop(28, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.2860,), (0.3530,))
        ])
        train_dataset = datasets.FashionMNIST(data_dir, train=True, download=True, transform=trans_train)
        test_dataset = datasets.FashionMNIST(data_dir, train=False, download=True, transform=trans_train)

    elif args.dataset == 'emnist':
        trans_train = transforms.Compose([
            transforms.RandomCrop(28, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.1751,), (0.3332,))
        ])
        train_dataset = datasets.EMNIST(data_dir, split='balanced', train=True, download=True, transform=trans_train)
        test_dataset = datasets.EMNIST(data_dir, split='balanced', train=False, download=True, transform=trans_train)

    elif args.dataset == 'tiny-imagenet':
        trans_train = transforms.Compose([
            transforms.RandomCrop(64, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.4802, 0.4481, 0.3975), (0.2302, 0.2265, 0.2262))
        ])
        trans_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4802, 0.4481, 0.3975), (0.2302, 0.2265, 0.2262))
        ])
        from torchvision.datasets import ImageFolder
        train_dataset = ImageFolder(
            os.path.join(data_dir, 'tiny-imagenet-200', 'train'), transform=trans_train)
        test_dataset = ImageFolder(
            os.path.join(data_dir, 'tiny-imagenet-200', 'val'), transform=trans_test)
    else:
        raise ValueError(f'Unknown dataset: {args.dataset}')

    user_groups, classes_list = continuous_overlap(args, train_dataset, args.num_users)

    if args.dataset == 'tiny-imagenet':
        val_max = min(50, args.train_shots_max)
        test_groups, _ = continuous_overlap(args, test_dataset, args.num_users, max_shots=val_max)
    else:
        test_groups, _ = continuous_overlap(args, test_dataset, args.num_users)

    # Print client class distribution
    ds_name = {'cifar10': 'CIFAR-10', 'cifar100': 'CIFAR-100', 'mnist': 'MNIST',
               'fashion-mnist': 'Fashion-MNIST', 'emnist': 'EMNIST',
               'tiny-imagenet': 'Tiny-ImageNet'}
    print('\n' + '=' * 40)
    print(f'Client class distribution ({ds_name.get(args.dataset, args.dataset)}):')
    for client_id in range(args.num_users):
        client_classes = classes_list[client_id]
        class_counts = {c: 0 for c in client_classes}
        for idx in user_groups[client_id]:
            _, label = train_dataset[idx]
            if label in class_counts:
                class_counts[label] += 1
        class_info = ', '.join([f'Class {c} ({n})' for c, n in class_counts.items()])
        print(f'Client {client_id:02d}: [{class_info}]')
    print('=' * 40 + '\n')

    return train_dataset, test_dataset, user_groups, test_groups, classes_list, classes_list


def exp_details(args):
    print('\n' + '=' * 50)
    print('FedSPR Experimental Details:')
    print(f'    Dataset       : {args.dataset}')
    print(f'    Learning Rate : {args.lr}')
    print(f'    Global Rounds : {args.rounds}')
    print(f'    Local Epochs  : {args.train_ep}')
    print(f'    Local BS      : {args.local_bs}')
    print(f'    Num Users     : {args.num_users}')
    print(f'    Ways/Stdev    : {args.ways}/{args.stdev}')
    print(f'    Proto Dim     : {args.proto_dim}')
    print(f'    Lambda (ld)   : {args.ld}')
    print(f'    SK Iters      : {args.sk_iters}')
    print(f'    SK Epsilon    : {args.sk_epsilon}')
    print(f'    Temperature   : {args.temperature}')
    print('=' * 50 + '\n')
