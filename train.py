"""
=============================================================================
train.py — 训练与评估主脚本
=============================================================================
用法:
    1. 生成数据:  python data_generator.py
    2. 训练模型:  python train.py
    3. 仅测试:    python train.py --eval_only --checkpoint checkpoints/best_model.pth
=============================================================================
"""

import os
import sys
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
import matplotlib

matplotlib.use('Agg')  # 无头模式，适用于服务器
import matplotlib.pyplot as plt

from pathlib import Path
from config import Config
from model import DGFN_Joint, JointLoss
from utils import DataLoaderFactory, evaluate_param_rmse, evaluate_topology, find_optimal_threshold


# =============================================================================
# 训练一个 epoch
# =============================================================================

def train_one_epoch(model: nn.Module, loader, optimizer, loss_fn: JointLoss,
                    device: torch.device, grad_clip: float = 1.0) -> dict:
    """训练一个 epoch"""
    model.train()
    meters = {'total': 0, 'param': 0, 'topo': 0, 'hsic': 0, 'coupling': 0}
    n_batches = 0

    for batch in loader:
        x = batch['x'].to(device)
        y_param = batch['y_param'].to(device)
        y_topo = batch['y_topo'].to(device)
        adj = batch['branch_adj'].to(device)

        # 前向传播
        outputs = model(x, adj, compute_aux=True)

        # 计算损失
        losses = loss_fn(outputs, y_param, y_topo)

        # 反向传播
        optimizer.zero_grad()
        losses['total'].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
        optimizer.step()

        # 累计
        for k in meters:
            meters[k] += losses[k].item()
        n_batches += 1

    return {k: v / max(n_batches, 1) for k, v in meters.items()}


# =============================================================================
# 评估
# =============================================================================

@torch.no_grad()
def evaluate(model: nn.Module, loader, device: torch.device,
             topo_threshold: float = 0.5) -> dict:
    """在验证/测试集上评估"""
    model.eval()

    all_pred_param = []
    all_pred_topo = []
    all_y_param = []
    all_y_topo = []
    all_alpha = []

    for batch in loader:
        x = batch['x'].to(device)
        y_param = batch['y_param'].to(device)
        y_topo = batch['y_topo'].to(device)
        adj = batch['branch_adj'].to(device)

        outputs = model(x, adj, compute_aux=False)

        all_pred_param.append(outputs['pred_param'].cpu().numpy())
        all_pred_topo.append(outputs['pred_topo'].cpu().numpy())
        all_y_param.append(y_param.cpu().numpy())
        all_y_topo.append(y_topo.cpu().numpy())
        all_alpha.append(outputs['alpha'].cpu().numpy())

    pred_param = np.concatenate(all_pred_param, axis=0)
    pred_topo = np.concatenate(all_pred_topo, axis=0)
    y_param = np.concatenate(all_y_param, axis=0)
    y_topo = np.concatenate(all_y_topo, axis=0)
    alpha = np.concatenate(all_alpha, axis=0)

    # 参数 RMSE
    param_metrics = evaluate_param_rmse(pred_param, y_param)

    # 拓扑指标
    topo_metrics = evaluate_topology(pred_topo, y_topo, threshold=topo_threshold)

    return {
        **param_metrics,
        **topo_metrics,
        'pred_param': pred_param,
        'pred_topo': pred_topo,
        'y_param': y_param,
        'y_topo': y_topo,
        'alpha': alpha,
    }


# =============================================================================
# 可视化
# =============================================================================

def plot_training_results(history: dict, test_results: dict, save_path: str):
    """绘制训练过程和测试结果"""
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))

    # 1. 总损失
    axes[0, 0].plot(history['total_loss'], 'b-', linewidth=1, label='Train')
    axes[0, 0].set_title('Total Loss', fontsize=12)
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].set_yscale('log')

    # 2. 各分项损失
    for key, color, label in [
        ('param_loss', 'orange', 'Param MSE'),
        ('topo_loss', 'green', 'Topo BCE'),
        ('coupling_loss', 'red', 'Coupling'),
    ]:
        if key in history:
            axes[0, 1].plot(history[key], color=color, linewidth=1, label=label)
    axes[0, 1].set_title('Loss Components', fontsize=12)
    axes[0, 1].legend(fontsize=9)
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].set_yscale('log')

    # 3. 拓扑 F1
    if 'val_f1' in history:
        axes[0, 2].plot(history['val_f1'], 'purple', linewidth=1.5)
        axes[0, 2].set_title('Topology F1 (Val)', fontsize=12)
        axes[0, 2].set_xlabel('Epoch')
        axes[0, 2].set_ylim(0, 1.05)
        axes[0, 2].grid(True, alpha=0.3)

    # 4. 参数预测散点图 (b)
    if test_results is not None:
        t = test_results['y_param'].reshape(-1, 2)
        p = test_results['pred_param'].reshape(-1, 2)

        axes[1, 0].scatter(t[:, 0], p[:, 0], alpha=0.2, s=3, c='coral')
        lims = [t[:, 0].min(), t[:, 0].max()]
        axes[1, 0].plot(lims, lims, 'k--', linewidth=1.5)
        axes[1, 0].set_title(f'Susceptance b (RMSE={test_results["rmse_b"]:.4f})', fontsize=11)
        axes[1, 0].set_xlabel('True')
        axes[1, 0].set_ylabel('Predicted')
        axes[1, 0].grid(True, alpha=0.3)

        # 5. 参数预测散点图 (g)
        axes[1, 1].scatter(t[:, 1], p[:, 1], alpha=0.2, s=3, c='seagreen')
        lims = [t[:, 1].min(), t[:, 1].max()]
        axes[1, 1].plot(lims, lims, 'k--', linewidth=1.5)
        axes[1, 1].set_title(f'Conductance g (RMSE={test_results["rmse_g"]:.4f})', fontsize=11)
        axes[1, 1].set_xlabel('True')
        axes[1, 1].set_ylabel('Predicted')
        axes[1, 1].grid(True, alpha=0.3)

        # 6. 拓扑指标
        metrics = ['accuracy', 'precision', 'recall', 'f1']
        values = [test_results.get(m, 0) for m in metrics]
        bars = axes[1, 2].bar(metrics, values, color=['steelblue', 'coral', 'seagreen', 'purple'])
        axes[1, 2].set_ylim(0, 1.05)
        axes[1, 2].set_title('Topology Identification Metrics', fontsize=11)
        for bar, val in zip(bars, values):
            axes[1, 2].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                            f'{val:.3f}', ha='center', fontsize=10)
        axes[1, 2].grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[*] 结果图已保存: {save_path}")


# =============================================================================
# 主函数
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="DGFN 联合辨识训练")
    parser.add_argument("--dataset", type=str, default="dataset_ieee33",
                        help="数据集目录")
    parser.add_argument("--eval_only", action="store_true",
                        help="仅执行测试评估")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="加载已有模型权重")
    args = parser.parse_args()

    # ── 配置 ──
    cfg = Config()
    device = cfg.train.get_device()
    print(cfg.summary())
    print(f"设备: {device}")

    # ── 数据加载 ──
    factory = DataLoaderFactory(args.dataset)
    train_loader = factory.get_loader('train', cfg.train.batch_size)
    val_loader = factory.get_loader('val', cfg.train.batch_size, shuffle=False)
    test_loader = factory.get_loader('test', cfg.train.batch_size, shuffle=False)

    # ── 模型 ──
    model = DGFN_Joint(
        feature_dim=cfg.model.feature_dim,
        gcn_hidden=cfg.model.gcn_hidden,
        fcn_hidden=cfg.model.fcn_hidden,
        param_output_dim=cfg.model.param_output_dim,
        init_threshold=cfg.model.radius_threshold,
        temperature=cfg.model.temperature,
        dropout=cfg.model.dropout,
        use_ste=cfg.model.use_ste_binarization,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"模型参数: 总计={total_params:,}, 可训练={trainable_params:,}")

    # ── 损失函数 ──
    loss_fn = JointLoss(
        param_weight=cfg.train.param_weight,
        topo_weight=cfg.train.topo_weight,
        hsic_weight=cfg.train.hsic_weight,
        coupling_weight=0.1,  # 耦合损失权重
    )

    # ── 加载检查点 ──
    if args.checkpoint:
        state = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(state)
        print(f"[*] 已加载模型: {args.checkpoint}")

    if args.eval_only:
        results = evaluate(model, test_loader, device, cfg.model.topo_decision_threshold)
        print(f"\n测试结果:")
        print(f"  参数 RMSE: b={results['rmse_b']:.4f}, g={results['rmse_g']:.4f}")
        print(f"  拓扑: Acc={results['accuracy']:.4f}, F1={results['f1']:.4f}")
        return

    # ── 优化器与调度器 ──
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.train.learning_rate,
        weight_decay=cfg.train.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.train.epochs, eta_min=cfg.train.lr_min,
    )

    # ── 训练循环 ──
    save_dir = Path(cfg.train.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    history = {
        'total_loss': [], 'param_loss': [], 'topo_loss': [],
        'coupling_loss': [], 'val_f1': [], 'val_rmse_b': [], 'val_rmse_g': [],
    }

    best_score = -float('inf')
    patience_counter = 0
    best_model_state = None

    print(f"\n开始训练 (共 {cfg.train.epochs} 轮)...\n")
    start_time = time.time()

    for epoch in range(cfg.train.epochs):
        # 训练
        train_metrics = train_one_epoch(
            model, train_loader, optimizer, loss_fn, device, cfg.train.grad_clip
        )

        # 验证
        val_results = evaluate(model, val_loader, device, cfg.model.topo_decision_threshold)

        scheduler.step()

        # 记录历史
        history['total_loss'].append(train_metrics['total'])
        history['param_loss'].append(train_metrics['param'])
        history['topo_loss'].append(train_metrics['topo'])
        history['coupling_loss'].append(train_metrics['coupling'])
        history['val_f1'].append(val_results['f1'])
        history['val_rmse_b'].append(val_results['rmse_b'])
        history['val_rmse_g'].append(val_results['rmse_g'])

        # 打印日志
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(
                f"Epoch [{epoch + 1:03d}/{cfg.train.epochs}] | "
                f"Loss: {train_metrics['total']:.4f} "
                f"(P:{train_metrics['param']:.4f} T:{train_metrics['topo']:.4f} "
                f"C:{train_metrics['coupling']:.4f}) | "
                f"Val: RMSE_b={val_results['rmse_b']:.4f}, "
                f"RMSE_g={val_results['rmse_g']:.4f}, "
                f"F1={val_results['f1']:.4f}, "
                f"Acc={val_results['accuracy']:.4f}"
            )

        # 综合评分: 拓扑 F1 + (1 - 平均 RMSE)
        avg_rmse = (val_results['rmse_b'] + val_results['rmse_g']) / 2
        score = val_results['f1'] + (1.0 - min(avg_rmse, 1.0))

        if score > best_score:
            best_score = score
            best_model_state = {k: v.clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= cfg.train.patience:
                print(f"\n早停触发于 Epoch {epoch + 1}")
                break

    total_time = time.time() - start_time
    print(f"\n训练完成！总耗时: {total_time:.1f}s")

    # ── 加载最佳模型 ──
    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    model_path = save_dir / "best_model.pth"
    torch.save(model.state_dict(), model_path)
    print(f"[*] 最佳模型已保存: {model_path}")

    # ── 在验证集上搜索最优阈值 ──
    print("\n在验证集上搜索最优拓扑判定阈值...")
    val_results = evaluate(model, val_loader, device, 0.5)
    best_threshold, threshold_metrics = find_optimal_threshold(
        val_results['pred_topo'], val_results['y_topo']
    )
    print(f"  最优阈值: {best_threshold:.2f}")
    print(f"  对应 F1: {threshold_metrics['f1']:.4f}, "
          f"Acc: {threshold_metrics['accuracy']:.4f}")

    # ── 测试集评估 ──
    print("\n" + "=" * 60)
    print("测试集评估")
    print("=" * 60)

    test_results = evaluate(model, test_loader, device, best_threshold)
    print(f"  参数 RMSE:")
    print(f"    b (电纳): {test_results['rmse_b']:.4f}")
    print(f"    g (电导): {test_results['rmse_g']:.4f}")
    print(f"  拓扑辨识:")
    print(f"    Accuracy:  {test_results['accuracy']:.4f}")
    print(f"    Precision: {test_results['precision']:.4f}")
    print(f"    Recall:    {test_results['recall']:.4f}")
    print(f"    F1 Score:  {test_results['f1']:.4f}")
    print("=" * 60)

    # ── 可视化 ──
    plot_training_results(history, test_results, str(save_dir / "results.png"))

    return test_results


if __name__ == "__main__":
    main()
