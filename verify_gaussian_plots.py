#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""特征高斯分布假设验证工具。

用于验证 Guided FDS 变换后的特征是否近似服从高斯分布，属于学术可视化辅助模块。
被 test.py 调用，不参与训练。
"""

import os

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats


def collect_single_class_features(model, dataloader, target_class_idx=0, max_samples=100, device="cuda"):
    """从测试 episode 中收集指定类别的 query 特征。

    参数
    ----
    model : FDSNet
        已加载权重的模型（需要提供 get_tsne_features 接口）。
    dataloader : torch.utils.data.DataLoader
        episode 数据加载器，每项返回 (query_images, query_targets, support_images, support_targets)。
    target_class_idx : int
        要收集特征的类别标签。
    max_samples : int
        最多收集的样本数。
    device : str or torch.device
        计算设备。

    返回
    ----
    numpy.ndarray, shape [N, C]
        该类别经 FDS 变换后的 query 特征。
    """
    model.eval()
    collected = []

    with torch.no_grad():
        for query_images, query_targets, support_images, _ in dataloader:
            batch_size = query_images.size(0)
            for b in range(batch_size):
                q_img = query_images[b].to(device)
                s_img = support_images[b]
                way, shot, C, H, W = s_img.shape
                s_img = s_img.reshape(way * shot, C, H, W).to(device)
                inp = torch.cat([s_img, q_img], dim=0)

                _, q_fds = model.get_tsne_features(inp)

                q_tgt = query_targets[b].cpu().numpy()
                mask = q_tgt == target_class_idx
                if mask.sum() == 0:
                    continue
                collected.append(q_fds[mask])
                if sum(f.shape[0] for f in collected) >= max_samples:
                    break
            if sum(f.shape[0] for f in collected) >= max_samples:
                break

    if not collected:
        raise RuntimeError(
            "No features collected for class {}. "
            "Please check that 'target_class_idx' is a valid label.".format(target_class_idx)
        )
    return np.concatenate(collected, axis=0)[:max_samples]


def generate_gaussian_verification_plots(class_features, save_dir="./results"):
    """生成特征高斯分布验证图（Q-Q 图 + 直方图拟合），并打印 Shapiro-Wilk 检验结果。

    参数
    ----
    class_features : numpy.ndarray, shape [N, C]
        待验证的特征。
    save_dir : str
        保存目录，生成的 PDF 文件名为 gaussian_verification.pdf。
    """
    os.makedirs(save_dir, exist_ok=True)
    features = np.asarray(class_features, dtype=np.float32)
    if features.ndim != 2:
        raise ValueError("Expected feature shape [N, C], got {}".format(features.shape))

    N, C = features.shape
    flat = features.flatten()
    mu = float(flat.mean())
    sigma = float(flat.std())

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # 1) Q-Q 图：检验整体是否服从高斯
    stats.probplot(flat, dist="norm", plot=axes[0])
    axes[0].set_title("Q-Q Plot (features vs Gaussian)", fontweight="bold")
    axes[0].grid(True, linestyle="--", alpha=0.6)

    # 2) 直方图 + 高斯拟合
    axes[1].hist(flat, bins=60, density=True, alpha=0.6, color="#0F3460", label="Feature histogram")
    xs = np.linspace(flat.min(), flat.max(), 300)
    axes[1].plot(xs, stats.norm.pdf(xs, mu, sigma), color="#E94560", linewidth=2.5, label="Gaussian fit")
    axes[1].set_title("Feature Value Distribution", fontweight="bold")
    axes[1].legend(loc="upper right")
    axes[1].grid(True, linestyle="--", alpha=0.6)

    plt.tight_layout()
    out_pdf = os.path.join(save_dir, "gaussian_verification.pdf")
    fig.savefig(out_pdf, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 3) 逐维 Shapiro-Wilk 检验（抽样最多 200 维、5000 样本，避免过慢）
    n_dims = min(C, 200)
    dim_idx = np.linspace(0, C - 1, n_dims).astype(int)
    sample = features[:5000] if N > 5000 else features

    w_vals, p_vals = [], []
    for d in dim_idx:
        col = sample[:, d]
        if col.std() == 0:
            continue
        w, p = stats.shapiro(col)
        w_vals.append(w)
        p_vals.append(p)

    if w_vals:
        w_vals = np.array(w_vals)
        p_vals = np.array(p_vals)
        sig_ratio = float((p_vals < 0.05).mean())
        print("[*] Gaussian verification (Shapiro-Wilk over {} dims):".format(len(w_vals)))
        print("    W statistic: mean={:.4f}  min={:.4f}  max={:.4f}".format(
            w_vals.mean(), w_vals.min(), w_vals.max()))
        print("    p<0.05 ratio: {:.2%} (closer to 0 => more Gaussian-like)".format(sig_ratio))

    print("[*] Verification plot saved to: {}".format(out_pdf))
    return out_pdf
