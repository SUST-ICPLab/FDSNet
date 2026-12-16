#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import os
import time
import torch
import numpy as np
import torch.nn as nn
import torch.backends.cudnn as cudnn
import torch.optim as optim
import torch.utils.data
import torchvision.transforms as transforms
import torch.nn.functional as F
from torch.cuda.amp import autocast, GradScaler
from PIL import ImageFile
from tqdm import tqdm
import matplotlib.pyplot as plt

from datasets.datasets_csv_5wayNshot import Imagefolder_csv
from module.FDSNet import FDSNet

ImageFile.LOAD_TRUNCATED_IMAGES = True


def ensure_vit_pretrained(path):
    if os.path.isfile(path):
        return
    print(f"[*] Pretrained ViT weights not found at '{path}'. Downloading...")
    import timm
    m = timm.create_model('vit_base_patch16_224_in21k', pretrained=True)
    torch.save(m.state_dict(), path)
    del m
    print(f"[*] Pretrained weights saved to '{path}'.")


def parse_args():
    parser = argparse.ArgumentParser(description="Few-Shot Fine-Grained Training Script for FDSNet")

    parser.add_argument('--dataset', type=str, default='', help='Dataset name')
    parser.add_argument('--dataset_dir', default='./data',
                        help='Absolute path to dataset')
    parser.add_argument('--outf_base', default='./results', help='Root directory for saving weights')

    parser.add_argument('--resume', default='', type=str, help='Path to checkpoint')
    parser.add_argument('--workers', type=int, default=10, help='Number of data loading workers')

    parser.add_argument('--nt_num', type=int, default=5, help='Number of nonlinear transformations')
    parser.add_argument('--vit_pretrained_path', type=str,
                        default='./vit_base_patch16_224_in21k.pth')

    parser.add_argument('--imageSize', type=int, default=224, help='Input resolution (default: 224 for ViT)')
    parser.add_argument('--episodeSize', type=int, default=1, help='Train episode batch size')
    parser.add_argument('--testepisodeSize', type=int, default=4, help='Test episode batch size')

    parser.add_argument('--epochs', type=int, default=1200, help='Total training epochs')
    parser.add_argument('--episode_train_num', type=int, default=100, help='Episodes per training epoch')
    parser.add_argument('--episode_val_num', type=int, default=600, help='Episodes per validation phase')

    parser.add_argument('--way_num', type=int, default=5, help='N-way classification')
    parser.add_argument('--shot_num', type=int, default=5, help='K-shot support samples')
    parser.add_argument('--query_num', type=int, default=15, help='Number of queries per class')

    parser.add_argument('--lr_backbone', type=float, default=5e-6, help='Fine-tuning learning rate for ViT backbone')
    parser.add_argument('--lr_head', type=float, default=1e-3, help='Learning rate for metric head')
    parser.add_argument('--patience', type=int, default=20, help='Early stopping patience (epochs)')
    parser.add_argument('--use_fds', action='store_true', default=True, help='Enable Guided FDS')
    parser.add_argument('--no_fds', dest='use_fds', action='store_false', help='Disable Guided FDS')
    parser.add_argument('--use_cross_attention', action='store_true', default=True, help='Enable cross-attention head')
    parser.add_argument('--no_cross_attention', dest='use_cross_attention', action='store_false', help='Disable cross-attention head')

    opt, _ = parser.parse_known_args()
    return opt


class LabelSmoothingCrossEntropy(nn.Module):
    def __init__(self, eps=0.1, reduction='mean'):
        super(LabelSmoothingCrossEntropy, self).__init__()
        self.eps = eps
        self.reduction = reduction

    def forward(self, output, target):
        c = output.size()[-1]
        log_preds = F.log_softmax(output, dim=-1)

        if self.reduction == 'sum':
            loss = -log_preds.sum()
        else:
            loss = -log_preds.sum(dim=-1)
            if self.reduction == 'mean':
                loss = loss.mean()
        return loss * self.eps / c + (1 - self.eps) * F.nll_loss(log_preds, target, reduction=self.reduction)


def main():
    opt = parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    cudnn.benchmark = True

    opt.outf = os.path.join(opt.outf_base, f"{opt.dataset}_FDSNet",
                            f"{opt.way_num}W_{opt.shot_num}S_nt{opt.nt_num}")
    if not os.path.exists(opt.outf):
        os.makedirs(opt.outf)

    print(f"[*] Dataset: {opt.dataset} | Task: {opt.way_num}W_{opt.shot_num}S")
    print(f"[*] Regimen: {opt.epochs} Epochs | Validation/Epoch | CosineAnnealingLR")
    print(f"[*] Export Path: {opt.outf}")

    ensure_vit_pretrained(opt.vit_pretrained_path)

    gpu_count = torch.cuda.device_count()
    backbone_device_ids = tuple(range(gpu_count)) if gpu_count > 1 else ()

    model = FDSNet(
        way=opt.way_num,
        shots=[opt.shot_num, opt.query_num],
        nt_num=opt.nt_num,
        vit_pretrained_path=opt.vit_pretrained_path,
        use_fds=opt.use_fds,
        use_cross_attention=opt.use_cross_attention,
        backbone_device_ids=backbone_device_ids
    ).to(device)

    criterion = LabelSmoothingCrossEntropy(eps=0.1).to(device)

    backbone_params = []
    head_params = []

    for name, param in model.named_parameters():
        if getattr(param, 'requires_grad', False) is False:
            continue

        if 'feature_extractor' in name:
            if 'blocks.10' in name or 'blocks.11' in name or 'norm' in name:
                param.requires_grad = True
                backbone_params.append(param)
            else:
                param.requires_grad = False
        else:
            param.requires_grad = True
            head_params.append(param)

    optimizer = optim.AdamW([
        {'params': backbone_params, 'lr': opt.lr_backbone},
        {'params': head_params, 'lr': opt.lr_head}
    ], weight_decay=1e-3)

    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=opt.epochs, eta_min=1e-6)
    scaler = GradScaler()

    train_transform = transforms.Compose([
        transforms.Resize([256, 256]),
        transforms.RandomResizedCrop(opt.imageSize, scale=(0.5, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])

    val_transform = transforms.Compose([
        transforms.Resize((opt.imageSize, opt.imageSize)),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])

    trainset = Imagefolder_csv(data_dir=opt.dataset_dir, mode='train', image_size=opt.imageSize,
                               transform=train_transform, episode_num=opt.episode_train_num,
                               way_num=opt.way_num, shot_num=opt.shot_num, query_num=opt.query_num)
    valset = Imagefolder_csv(data_dir=opt.dataset_dir, mode='val', image_size=opt.imageSize,
                             transform=val_transform, episode_num=opt.episode_val_num,
                             way_num=opt.way_num, shot_num=opt.shot_num, query_num=opt.query_num)

    train_loader = torch.utils.data.DataLoader(trainset, batch_size=opt.episodeSize, shuffle=False,
                                               num_workers=opt.workers, drop_last=True)
    val_loader = torch.utils.data.DataLoader(valset, batch_size=opt.testepisodeSize, shuffle=True,
                                             num_workers=opt.workers, drop_last=True)

    best_prec1 = 0.0
    no_improve_epochs = 0

    history_train_loss = []
    history_val_acc = []

    for epoch in range(opt.epochs):
        current_lr = optimizer.param_groups[1]['lr']
        print(f'\n[Epoch {epoch + 1}/{opt.epochs}] LR: {current_lr:.2e}')

        train_loss = train_epoch(train_loader, model, criterion, optimizer, scaler, opt, device)
        scheduler.step()
        val_acc = validate(val_loader, model, criterion, opt, device)

        history_train_loss.append(train_loss)
        history_val_acc.append(val_acc)
        np.save(os.path.join(opt.outf, 'train_loss.npy'), history_train_loss)
        np.save(os.path.join(opt.outf, 'val_acc.npy'), history_val_acc)

        if val_acc > best_prec1:
            best_prec1 = val_acc
            no_improve_epochs = 0
            torch.save(model.state_dict(), os.path.join(opt.outf, 'model_best.pth.tar'))
            print(' --> [New Best] Model saved with improved validation accuracy.')
        else:
            no_improve_epochs += 1
            print(f' --> [Log] No improvement. Early stopping counter: {no_improve_epochs}/{opt.patience}')

        if no_improve_epochs >= opt.patience:
            print(f'\n[Warning] Early stopping triggered after {opt.patience} epochs without improvement.')
            break

    print("\n[*] Generating academic convergence curves...")
    plot_academic_curves(history_train_loss, history_val_acc, opt.outf)


def train_epoch(train_loader, model, criterion, optimizer, scaler, opt, device):
    model.train()
    losses = AverageMeter()
    top1 = AverageMeter()
    pbar = tqdm(train_loader, desc="Training", unit="ep")

    for query_images, query_targets, support_images, support_targets in pbar:
        batch_size = query_images.size(0)
        optimizer.zero_grad()
        batch_loss = torch.tensor(0.0).to(device)

        for b in range(batch_size):
            q_img = query_images[b].to(device)
            s_img = support_images[b].view(-1, 3, opt.imageSize, opt.imageSize).to(device)

            inp = torch.cat([s_img, q_img], dim=0)
            target_labels = query_targets[b].to(device)

            with autocast():
                logits = model(inp)

                loss = criterion(logits, target_labels)
                batch_loss += loss
                prec1 = accuracy(logits, target_labels)[0]

                losses.update(loss.item(), q_img.size(0))
                top1.update(prec1.item(), q_img.size(0))

        batch_loss = batch_loss / batch_size
        scaler.scale(batch_loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        scaler.step(optimizer)
        scaler.update()

        pbar.set_postfix({
            "Loss": f"{losses.avg:.4f}",
            "Acc": f"{top1.avg:.2f}%"
        })

    return losses.avg


def validate(val_loader, model, criterion, opt, device):
    model.eval()
    losses = AverageMeter()
    top1 = AverageMeter()

    pbar = tqdm(val_loader, desc="Validating", unit="ep", leave=False)

    with torch.no_grad():
        for query_images, query_targets, support_images, support_targets in pbar:
            batch_size = query_images.size(0)

            for b in range(batch_size):
                q_img = query_images[b].to(device)
                s_img = support_images[b].view(-1, 3, opt.imageSize, opt.imageSize).to(device)
                inp = torch.cat([s_img, q_img], dim=0)
                q_tgt = query_targets[b].to(device)

                with autocast():
                    logits = model(inp)
                    loss = criterion(logits, q_tgt)

                prec1 = accuracy(logits, q_tgt)[0]

                losses.update(loss.item(), q_img.size(0))
                top1.update(prec1.item(), q_img.size(0))

                pbar.set_postfix({"Val Acc": f"{top1.avg:.2f}%"})

    print(f' * [Validation] Acc: {top1.avg:.2f}% \t Loss: {losses.avg:.4f}')
    return top1.avg


class AverageMeter(object):
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = self.avg = self.sum = self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def accuracy(output, target, topk=(1,)):
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)
        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))
        res = []
        for k in topk:
            correct_k = correct[:k].contiguous().view(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size))
        return res


def plot_academic_curves(losses, accuracies, save_dir):
    epochs = np.arange(1, len(losses) + 1)

    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.serif'] = ['Times New Roman']
    plt.rcParams['axes.linewidth'] = 1.5

    def smooth(y, box_pts):
        if len(y) < box_pts:
            return y
        box = np.ones(box_pts) / box_pts
        y_smooth = np.convolve(y, box, mode='same')
        y_smooth[:box_pts] = y[:box_pts]
        y_smooth[-box_pts:] = y[-box_pts:]
        return y_smooth

    window = 10 if len(losses) > 50 else 3
    losses_smooth = smooth(losses, window)
    accuracies_smooth = smooth(accuracies, window)


    fig_loss, ax_loss = plt.subplots(figsize=(6, 4.5))
    ax_loss.plot(epochs, losses, color='#E94560', alpha=0.3, linewidth=1)
    ax_loss.plot(epochs, losses_smooth, color='#E94560', linewidth=2.5, label='Training Loss')
    ax_loss.set_xlabel('Epochs', fontsize=14, fontweight='bold')
    ax_loss.set_ylabel('Cross-Entropy Loss', fontsize=14, fontweight='bold')
    ax_loss.grid(True, linestyle='--', alpha=0.6)
    ax_loss.legend(fontsize=12, loc='upper right', frameon=True, edgecolor='black')
    plt.tight_layout()
    fig_loss.savefig(os.path.join(save_dir, 'loss_curve.pdf'), dpi=300, format='pdf', bbox_inches='tight')
    plt.close(fig_loss)

    fig_acc, ax_acc = plt.subplots(figsize=(6, 4.5))
    ax_acc.plot(epochs, accuracies, color='#0F3460', alpha=0.3, linewidth=1)
    ax_acc.plot(epochs, accuracies_smooth, color='#0F3460', linewidth=2.5, label='Validation Accuracy')
    ax_acc.set_xlabel('Epochs', fontsize=14, fontweight='bold')
    ax_acc.set_ylabel('Accuracy (%)', fontsize=14, fontweight='bold')
    ax_acc.grid(True, linestyle='--', alpha=0.6)
    ax_acc.legend(fontsize=12, loc='lower right', frameon=True, edgecolor='black')
    plt.tight_layout()
    fig_acc.savefig(os.path.join(save_dir, 'acc_curve.pdf'), dpi=300, format='pdf', bbox_inches='tight')
    plt.close(fig_acc)

    print(f"[*] Visualizations saved to: {save_dir}")


if __name__ == '__main__':
    main()