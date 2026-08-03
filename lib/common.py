import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader
from pathlib import Path
import sys

lib_dir = (Path(__file__).parent / "lib").resolve()
if str(lib_dir) not in sys.path:
    sys.path.insert(0, str(lib_dir))

from update import DatasetSplit


def compute_prototypes_from_loader(model, dataloader, device):
    model.eval()
    features_by_class = {}
    with torch.no_grad():
        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            if isinstance(outputs, tuple):
                high_protos = outputs[1]
            else:
                high_protos = outputs

            for i, label in enumerate(labels):
                c = label.item()
                if c not in features_by_class:
                    features_by_class[c] = []
                features_by_class[c].append(high_protos[i].cpu())

    prototypes = {}
    for c in features_by_class:
        prototypes[c] = torch.stack(features_by_class[c]).mean(dim=0)
    return prototypes


def proto_classify_batch(features, prototypes, num_classes, device, valid_classes=None):
    proto_tensor = torch.zeros(num_classes, features.size(1), device=device)
    mask = torch.zeros(num_classes, dtype=torch.bool, device=device)
    for c, proto in prototypes.items():
        if isinstance(proto, torch.Tensor):
            proto_tensor[c] = proto.to(device)
            mask[c] = True

    if valid_classes is not None:
        if hasattr(valid_classes, 'tolist'):
            valid_classes = valid_classes.tolist()
        valid_classes = [v for v in valid_classes if mask[v]]
    else:
        valid_classes = [c for c in range(num_classes) if mask[c]]

    if len(valid_classes) == 0:
        return torch.zeros(features.size(0), dtype=torch.long, device=device)

    valid_protos = torch.stack([proto_tensor[c] for c in valid_classes])
    features_norm = nn.functional.normalize(features, dim=1)
    proto_norm = nn.functional.normalize(valid_protos, dim=1)
    cos_sim = torch.mm(features_norm, proto_norm.t())
    _, indices = torch.max(cos_sim, dim=1)
    pred = torch.tensor([valid_classes[i.item()] for i in indices],
                        dtype=torch.long, device=device)
    return pred


def test_own_classes(model, dataloader, global_protos, classes_list, idx, args):
    device = args.device
    model.eval()
    model.to(device)

    valid_classes = classes_list[idx]
    if hasattr(valid_classes, 'tolist'):
        valid_classes = valid_classes.tolist()

    correct_cls, correct_proto, total = 0, 0, 0
    for images, labels in dataloader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        if isinstance(outputs, tuple):
            log_probs, high_protos = outputs[0], outputs[1]
        else:
            log_probs, high_protos = outputs, outputs

        _, pred_cls = torch.max(log_probs, 1)
        correct_cls += pred_cls.eq(labels).sum().item()

        if global_protos and len(global_protos) > 0:
            pred_proto = proto_classify_batch(
                high_protos, global_protos, args.num_classes, device,
                valid_classes=valid_classes)
            correct_proto += pred_proto.eq(labels).sum().item()
        total += len(labels)

    acc_cls = correct_cls / total if total > 0 else 0
    acc_proto = correct_proto / total if total > 0 else 0
    return acc_cls, acc_proto


def test_all_classes(model, dataloader, global_protos, args):
    device = args.device
    model.eval()
    model.to(device)

    correct_proto, total = 0, 0
    for images, labels in dataloader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        if isinstance(outputs, tuple):
            high_protos = outputs[1]
        else:
            high_protos = outputs

        if global_protos and len(global_protos) > 0:
            pred_proto = proto_classify_batch(
                high_protos, global_protos, args.num_classes, device,
                valid_classes=None)
            correct_proto += pred_proto.eq(labels).sum().item()
        total += len(labels)

    return correct_proto / total if total > 0 else 0


def create_test_loader(test_dataset, user_groups_lt, idx, batch_size=64):
    return DataLoader(
        DatasetSplit(test_dataset, user_groups_lt[idx]),
        batch_size=batch_size, shuffle=False)
