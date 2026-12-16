#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import os
import torch
import torch.nn as nn
import torch.backends.cudnn as cudnn
import torch.utils.data
import torchvision.transforms as transforms
from torch.cuda.amp import autocast
from PIL import ImageFile
from tqdm import tqdm
import numpy as np
import scipy.stats as stats
from datasets.datasets_csv_5wayNshot import Imagefolder_csv
from module.FDSNet import FDSNet
from verify_gaussian_plots import collect_single_class_features, generate_gaussian_verification_plots

ImageFile.LOAD_TRUNCATED_IMAGES = True


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluation Script for FDSNet")
    parser.add_argument('--dataset', type=str, default='', help='Target dataset name')
    parser.add_argument('--dataset_dir', default='./data',
                        help='Path to the evaluation images')
    parser.add_argument('--model_path', type=str, required=True,
                        help='Absolute path to trained model weights (.pth.tar)')
    parser.add_argument('--workers', type=int, default=10, help='Number of data loading workers')
    parser.add_argument('--nt_num', type=int, default=5, help='Number of nonlinear transformations')
    parser.add_argument('--imageSize', type=int, default=224, help='Input resolution (default: 224 for ViT)')
    parser.add_argument('--testepisodeSize', type=int, default=32, help='Batch size for test episodes')
    parser.add_argument('--episode_test_num', type=int, default=1000, help='Total number of test episodes')
    parser.add_argument('--way_num', type=int, default=5, help='N-way classification')
    parser.add_argument('--shot_num', type=int, default=1, help='K-shot support samples')
    parser.add_argument('--query_num', type=int, default=15, help='Number of query samples per class')
    parser.add_argument('--use_fds', action='store_true', default=True, help='Enable Guided FDS')
    parser.add_argument('--no_fds', dest='use_fds', action='store_false', help='Disable Guided FDS')
    parser.add_argument('--use_cross_attention', action='store_true', default=True, help='Enable cross-attention head')
    parser.add_argument('--no_cross_attention', dest='use_cross_attention', action='store_false', help='Disable cross-attention head')

    opt, _ = parser.parse_known_args()
    return opt


def main():
    opt = parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    cudnn.benchmark = True

    print(f"\n{'=' * 20} Initializing Inference {'=' * 20}")
    print(f"[*] Target Dataset: {opt.dataset}")
    print(f"[*] Configuration: {opt.way_num}-Way {opt.shot_num}-Shot")
    print(f"[*] Loading weights from: {opt.model_path}")

    # 1. Initialize model
    model = FDSNet(
        way=opt.way_num,
        shots=[opt.shot_num, opt.query_num],
        nt_num=opt.nt_num,
        vit_pretrained_path='',
        use_fds=opt.use_fds,
        use_cross_attention=opt.use_cross_attention
    )

    if torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)
    model = model.to(device)

    if os.path.isfile(opt.model_path):
        checkpoint = torch.load(opt.model_path, map_location=device)
        if "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        else:
            state_dict = checkpoint

        model.load_state_dict(state_dict, strict=False)
        print("[*] Model weights loaded successfully.\n")
    else:
        raise FileNotFoundError(f"Checkpoint not found at: {opt.model_path}")

    val_transform = transforms.Compose([
        transforms.Resize((opt.imageSize, opt.imageSize)),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])

    testset = Imagefolder_csv(
        data_dir=opt.dataset_dir, mode='test', image_size=opt.imageSize, transform=val_transform,
        episode_num=opt.episode_test_num, way_num=opt.way_num, shot_num=opt.shot_num, query_num=opt.query_num
    )

    test_loader = torch.utils.data.DataLoader(
        testset, batch_size=opt.testepisodeSize, shuffle=False, num_workers=opt.workers, drop_last=True
    )

    print("\n[*] Starting academic verification for Feature Gaussian Assumption...")
    base_model = model.module if hasattr(model, 'module') else model
    class_features = collect_single_class_features(
        base_model, test_loader, target_class_idx=0, max_samples=100, device=device
    )
    generate_gaussian_verification_plots(
        class_features, save_dir="./results"
    )

    validate(test_loader, model, opt, device)


def validate(val_loader, model, opt, device):
    model.eval()
    acc_list = []
    pbar = tqdm(val_loader, desc="Evaluating", unit="episode")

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
                prec1 = accuracy(logits, q_tgt)[0]
                acc_list.append(prec1.item())
            current_mean = np.mean(acc_list)
            pbar.set_postfix({"Current Acc": f"{current_mean:.2f}%"})

    acc_array = np.array(acc_list)
    mean_acc = np.mean(acc_array)
    ci95 = 1.96 * np.std(acc_array, ddof=1) / np.sqrt(len(acc_array))

    print(f"\n{'=' * 15} Evaluation Summary {'=' * 15}")
    print(f' * Total Episodes      : {len(acc_list)}')
    print(f' * Mean Accuracy       : {mean_acc:.2f}%')
    print(f' * 95% Conf. Interval  : +/- {ci95:.2f}%')
    print(f' * Final Result        : {mean_acc:.2f}% +/- {ci95:.2f}%')
    print(f"{'=' * 50}\n")

    return mean_acc, ci95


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


if __name__ == '__main__':
    main()