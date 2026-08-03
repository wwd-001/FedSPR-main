#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
FedSPR: Federated Prototype Refinement via Sinkhorn-Knopp
"""

import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np, copy, time
from pathlib import Path; import sys
from collections import defaultdict
from tqdm import tqdm
from tensorboardX import SummaryWriter

lib_dir = (Path(__file__).parent / "lib").resolve()
sys.path.insert(0, str(lib_dir))

from utils import get_dataset, exp_details
from options import args_parser
from update import DatasetSplit
from common import (compute_prototypes_from_loader, test_own_classes,
                     create_test_loader, test_all_classes)
from shared_backbone import (CNNCifarBackbone, CNNCifarLargeBackbone,
                              CNNGrayscaleBackbone, CNNTinyImageNetBackbone)


class ProtoClassifierModel(nn.Module):
    """Zero-parameter Prototype Classifier (PC). Ref: Section 3.3."""
    def __init__(self, backbone, flat_dim, num_classes, proto_dim=512, temperature=0.07):
        super().__init__()
        self.backbone = backbone
        self.fc0 = nn.Linear(flat_dim, proto_dim)
        self.num_classes = num_classes
        self.proto_dim = proto_dim
        self.temperature = temperature

    def forward(self, x, global_protos=None):
        xf, _ = self.backbone(x)
        fe = F.relu(self.fc0(xf))

        if global_protos is not None and len(global_protos) > 0:
            classes = sorted(global_protos.keys())
            pm = torch.stack([global_protos[c].to(fe.device) for c in classes])
            pm_n = F.normalize(pm, dim=1)
            fe_n = F.normalize(fe, dim=1)
            logits = torch.mm(fe_n, pm_n.t()) / self.temperature
            full_logits = torch.full((fe.size(0), self.num_classes), float('-inf'),
                                     device=fe.device)
            for i, c in enumerate(classes):
                full_logits[:, c] = logits[:, i]
            return F.log_softmax(full_logits, dim=1), fe
        else:
            return F.log_softmax(torch.zeros(fe.size(0), self.num_classes,
                                              device=fe.device), dim=1), fe


def sinkhorn_knopp(cost, eps=0.05, iters=20):
    """Sinkhorn-Knopp iteration. Ref: Section 3.4, Algorithm 1."""
    K = cost.shape[0]; Q = torch.exp(-cost / eps)
    for _ in range(iters):
        Q = Q / (Q.sum(1, keepdim=True) + 1e-8)
        Q = Q / (Q.sum(0, keepdim=True) + 1e-8)
    return Q / (K * Q.sum(1, keepdim=True) + 1e-8)


def std_agg(lpl):
    """Standard per-class prototype averaging. Ref: Section 3.1, Eq. (1)."""
    cp = defaultdict(list)
    for p in lpl:
        for k, v in p.items():
            cp[k].append(v)
    return {c: torch.mean(torch.stack(v), dim=0) if len(v) > 1 else v[0]
            for c, v in cp.items()}


def sk_refine(protos, eps=0.01, iters=30, alpha=0.3):
    """SK refinement: structural diffusion + repulsion. Ref: Section 3.4, Algorithm 1."""
    cls = sorted(protos.keys()); C = len(cls)
    if C <= 1:
        return protos
    dev = protos[cls[0]].device; D = protos[cls[0]].shape[0]
    M = torch.stack([protos[c].to(dev) for c in cls]); N = F.normalize(M, dim=1)
    Q = sinkhorn_knopp(1.0 - torch.mm(N, N.t()), eps, iters)
    Q_ns = Q.clone()
    for i in range(C):
        Q_ns[i, i] = 0.0
    rs = Q_ns.sum(1, keepdim=True).clamp(min=1e-8)
    ca = torch.mm(Q_ns / rs, M)
    R = (1.0 - alpha) * M + alpha * ca
    ul = 1.0 / C
    for i in range(C):
        push = torch.zeros(D, device=dev)
        for j in range(C):
            if i != j and Q[i, j] > ul:
                ex = Q[i, j] - ul
                d = M[i] - M[j]
                push += ex * d / (d.norm() + 1e-8)
        R[i] += 0.1 * alpha * push
    return {c: R[i].detach() for i, c in enumerate(cls)}


class LocalUpdate:
    """Client-side local training with PC + MSE alignment. Ref: Section 3.5, Algorithm 2."""
    def __init__(self, args, dataset, idxs):
        self.args = args
        self.loader = DataLoader(DatasetSplit(dataset, idxs), batch_size=args.local_bs,
                                 shuffle=True, drop_last=True)
        self.device = args.device

    def update_weights(self, model, global_protos):
        model.train(); d = self.device
        opt = torch.optim.SGD(model.parameters(), lr=self.args.lr)
        mse = nn.MSELoss(); ld = self.args.ld
        for _ in range(self.args.train_ep):
            for img, lbl in self.loader:
                img, lbl = img.to(d), lbl.to(d); model.zero_grad()
                lp, fe = model(img, global_protos)
                lc = F.nll_loss(lp, lbl)

                if global_protos and len(global_protos) > 0:
                    lp_ = torch.tensor(0.0, device=d)
                    for i, lb in enumerate(lbl):
                        y = lb.item()
                        if y in global_protos:
                            lp_ += mse(fe[i], global_protos[y].clone().detach().to(d))
                    lp_ /= len(lbl)
                else:
                    lp_ = (fe * 0).sum()
                (lc + ld * lp_).backward(); opt.step()
        return model.state_dict()


def fedspr_training(args, train_ds, test_ds, ug, ugl, cl):
    """FedSPR main training loop: FedAvg + SK refinement. Ref: Section 3.5, Algorithm 2."""
    idxs = np.arange(args.num_users); d = args.device
    ul = getattr(args, 'use_large_backbone', 0)
    pd = getattr(args, 'proto_dim', 512)

    if args.is_grayscale:
        bb = CNNGrayscaleBackbone(large=ul)
        fd = bb.flat_dim
    elif args.dataset == 'tiny-imagenet':
        bb = CNNTinyImageNetBackbone()
        fd = bb.flat_dim
    elif ul:
        bb = CNNCifarLargeBackbone()
        fd = bb.flat_dim
    else:
        bb = CNNCifarBackbone()
        fd = bb.flat_dim

    pc_temp = getattr(args, 'temperature', 0.1)
    models = [ProtoClassifierModel(bb, fd, args.num_classes, pd, pc_temp).to(d)
              for _ in idxs]

    gp = {}; best = 0; pat = 0
    se = getattr(args, 'sk_epsilon', 0.01)
    si = getattr(args, 'sk_iters', 30); st = time.time()
    proto_sim_hist = []
    tb = None
    if args.tb_dir:
        run_name = (f'{args.dataset}_fedspr_'
                    f'{args.ways}w{args.stdev}e_{args.num_users}u_{args.rounds}r_'
                    f'lr{args.lr}_ep{args.train_ep}_bs{args.local_bs}_'
                    f'ld{args.ld}_t{pc_temp}_eps{se}_sk{si}_s{args.seed}')
        tb = SummaryWriter(logdir=f'{args.tb_dir}/{run_name}')

    for rnd in tqdm(range(args.rounds), desc='FedSPR'):
        ns = max(1, int(args.frac * args.num_users))
        su = np.random.choice(idxs, ns, replace=False)
        lpl, lwl, lsz = [], [], []
        for i in su:
            lu = LocalUpdate(args, train_ds, ug[i])
            w = lu.update_weights(models[i], gp)
            models[i].load_state_dict(w)
            lwl.append(copy.deepcopy(w))
            lsz.append(len(ug[i]))
            tl = DataLoader(DatasetSplit(train_ds, ug[i]), batch_size=64, shuffle=False)
            lpl.append(compute_prototypes_from_loader(models[i], tl, d))

        tot = sum(lsz); gw = {}
        for k in lwl[0].keys():
            ws = torch.zeros_like(lwl[0][k], dtype=torch.float32)
            for i, lw in enumerate(lwl):
                ws += (lsz[i] / tot) * lw[k].float()
            gw[k] = ws.to(dtype=lwl[0][k].dtype)
        for i in idxs:
            md = models[i].state_dict()
            for k in gw:
                if k in md:
                    md[k].copy_(gw[k])
            models[i].load_state_dict(md)

        if lpl:
            gp = std_agg(lpl)
            if len(gp) > 1 and si > 0:
                gp = sk_refine(gp, eps=se, iters=si)
            if len(gp) > 1:
                gm = torch.stack([gp[c] for c in sorted(gp.keys())])
                gn = torch.nn.functional.normalize(gm, dim=1)
                cs = torch.mm(gn, gn.t()).fill_diagonal_(0)
                proto_sim_hist.append(cs.mean().item())

        if (rnd + 1) % args.test_ep == 0 or rnd == 0:
            al, ap = [], []
            for i in su[:min(4, len(su))]:
                tl = create_test_loader(test_ds, ugl, i)
                ac, pr = test_own_classes(models[i], tl, gp, cl, i, args)
                al.append(ac); ap.append(pr)
            apm = np.mean(ap) if ap else np.mean(al)
            if (rnd + 1) % args.test_ep == 0:
                print(f'\nRound {rnd+1}: FedSPR proto acc: {apm:.5f}, cls: {np.mean(al):.5f}')
                if tb:
                    tb.add_scalar('Acc/Local_Proto', apm, rnd + 1)
                    if len(gp) > 1 and proto_sim_hist:
                        tb.add_scalar('Proto/Similarity', proto_sim_hist[-1], rnd + 1)
            if apm > best:
                best = apm; pat = 0
            else:
                pat += 1
        if pat >= args.stopping_rounds:
            break

    aca, apa = [], []
    for i in idxs:
        tl = create_test_loader(test_ds, ugl, i)
        ac, pr = test_own_classes(models[i], tl, gp, cl, i, args)
        aca.append(ac); apa.append(pr)

    print(f'\n{"="*60}\nFedSPR Results')
    print(f'Local (proto): mean={np.mean(apa):.4f}, std={np.std(apa):.4f}')
    print(f'{"="*60}')

    acc = [test_all_classes(models[i].eval().to(d),
                             DataLoader(test_ds, batch_size=64, shuffle=False), gp, args)
           for i in idxs]
    print(f'Cross-class proto: mean={np.mean(acc):.4f}, std={np.std(acc):.4f}')
    # if proto_sim_hist:
      # np.save(f'{args.dataset}_fedspr_stdev{args.stdev}_proto_sim.npy',
      # np.array(proto_sim_hist))
    if tb:
        tb.add_scalar('Acc/Cross_Class', np.mean(acc), args.rounds)
        tb.add_scalar('Acc/Local_Proto_Final', np.mean(apa), args.rounds)
        tb.close()
    print(f'\nTotal time: {(time.time() - st) / 60:.2f} min')
    return aca, apa


if __name__ == '__main__':
    args = args_parser(); exp_details(args)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    import random; random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    args.device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {args.device}')
    tr, te, ug, ugl, cl, _ = get_dataset(args)
    fedspr_training(args, tr, te, ug, ugl, cl)
