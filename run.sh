#!/bin/bash
# FedSPR: Federated Prototype Refinement via Sinkhorn-Knopp
# Paper-consistent experiment commands
#
# Shared settings: --num_users 8 --train_ep 4 --ways 3 --stdev 2 --local_bs 4 --ld 1.0
# Defaults: --lr 0.01 --proto_dim 512 --temperature 0.1 --sk_iters 30 --sk_epsilon 0.01

cd "$(dirname "$0")"

# ============================================================
# Table 1: Main results (large backbone for color, small for grayscale)
# ============================================================

# CIFAR-10, large backbone, 60 rounds
python fedspr.py --dataset cifar10 --rounds 60 --use_large_backbone 1

# CIFAR-100, large backbone, 60 rounds
python fedspr.py --dataset cifar100 --rounds 60 --use_large_backbone 1

# MNIST, small backbone, 30 rounds
python fedspr.py --dataset mnist --rounds 30

# Fashion-MNIST, small backbone, 30 rounds
python fedspr.py --dataset fashion-mnist --rounds 30

# EMNIST, small backbone, 30 rounds
python fedspr.py --dataset emnist --rounds 30

# Tiny-ImageNet, large backbone, 50 rounds
python fedspr.py --dataset tiny-imagenet --rounds 50 --use_large_backbone 1

# ============================================================
# Table 2: CIFAR-100 full-class coverage (K=20, ways=5, stdev=0)
# ============================================================

python fedspr.py --dataset cifar100 --num_users 20 --ways 5 --stdev 0 --rounds 60 --use_large_backbone 1

# ============================================================
# Table 4-5: Non-IID robustness (CIFAR-10, large backbone, stdev=0/1/2)
# ============================================================

python fedspr.py --dataset cifar10 --stdev 0 --rounds 60 --use_large_backbone 1
python fedspr.py --dataset cifar10 --stdev 1 --rounds 60 --use_large_backbone 1
python fedspr.py --dataset cifar10 --stdev 2 --rounds 60 --use_large_backbone 1

# ============================================================
# Table 6: Ablation (CIFAR-10, large backbone, stdev=2)
# ============================================================

# PC only (disable SK)
python fedspr.py --dataset cifar10 --rounds 60 --use_large_backbone 1 --sk_iters 0

# Full FedSPR (PC + SK)
python fedspr.py --dataset cifar10 --rounds 60 --use_large_backbone 1

# ============================================================
# TensorBoard: view convergence curves
# ============================================================
# tensorboard --logdir ./tensorboard/
