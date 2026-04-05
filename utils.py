"""
=============================================================================
utils.py — 数据加载、归一化、评估工具
=============================================================================
"""

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from typing import Dict, Tuple, Optional
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


# =============================================================================
# 数据集类
# =============================================================================

class DGFNDataset(Dataset):
    """
    DGFN 联合辨识数据集

    每个样本包含:
        x:           (N_lines, 6)  支路特征 [Ui, Pi, Qi, Uj, Pj, Qj]
        y_param:     (N_lines, 2)  参数标签 [b, g]（归一化后）
        y_topo:      (N_lines,)    拓扑标签 0/1
        branch_adj:  (N_lines, N_lines)  支路邻接矩阵
    """

    def __init__(self, features: np.ndarray, params: np.ndarray,
                 topo_labels: np.ndarray, branch_adj: np.ndarray,
                 feat_mean: np.ndarray, feat_std: np.ndarray,
                 param_min: np.ndarray, param_range: np.ndarray):
        """
        Args:
            features:    (N, L, 6)
            params:      (L, 2)
            topo_labels: (N, L)
            branch_adj:  (N, L, L)
            feat_mean/std: 特征归一化参数
            param_min/range: 标签归一化参数
        """
        self.N = features.shape[0]
        self.L = features.shape[1]

        # 特征标准化 (Z-score)
        self.x = torch.from_numpy(
            (features - feat_mean) / (feat_std + 1e-8)
        ).float()

        # 参数标签归一化 (Min-Max → [0, 1])
        params_expanded = np.tile(params[np.newaxis, :, :], (self.N, 1, 1))
        self.y_param = torch.from_numpy(
            (params_expanded - param_min) / (param_range + 1e-8)
        ).float()

        # 拓扑标签
        self.y_topo = torch.from_numpy(topo_labels).float()

        # 支路邻接矩阵
        self.branch_adj = torch.from_numpy(branch_adj).float()

    def __len__(self):
        return self.N

    def __getitem__(self, idx):
        return {
            'x': self.x[idx],              # (L, 6)
            'y_param': self.y_param[idx],   # (L, 2)
            'y_topo': self.y_topo[idx],     # (L,)
            'branch_adj': self.branch_adj[idx],  # (L, L)
        }


# =============================================================================
# 数据加载器工厂
# =============================================================================

class DataLoaderFactory:
    """
    从生成的数据集目录加载并构建 PyTorch DataLoader

    关键设计：
    1. 归一化统计量仅从训练集计算（防止数据泄露）
    2. 每个样本携带自己的邻接矩阵（因为拓扑在变化）
    """

    def __init__(self, dataset_dir: str):
        self.root = Path(dataset_dir)
        self._load_raw_data()
        self._compute_normalization_stats()

    def _load_raw_data(self):
        """加载原始数据"""
        self.features = np.load(self.root / "branch_features.npy").astype(np.float32)
        self.params = np.load(self.root / "branch_params.npy").astype(np.float32)
        self.topo_labels = np.load(self.root / "topo_labels.npy").astype(np.float32)
        self.branch_adj = np.load(self.root / "branch_adjacency.npy").astype(np.float32)
        self.scheme_ids = np.load(self.root / "topo_scheme_ids.npy")

        splits_dir = self.root / "splits"
        self.train_idx = np.load(splits_dir / "train_idx.npy")
        self.val_idx = np.load(splits_dir / "val_idx.npy")
        self.test_idx = np.load(splits_dir / "test_idx.npy")

        self.n_lines = self.features.shape[1]
        self.n_features = self.features.shape[2]

        print(f"[数据加载] 总样本={len(self.features)}, "
              f"支路={self.n_lines}, 特征维度={self.n_features}")
        print(f"  训练/验证/测试: {len(self.train_idx)}/{len(self.val_idx)}/{len(self.test_idx)}")

    def _compute_normalization_stats(self):
        """仅基于训练集计算归一化统计量"""
        train_features = self.features[self.train_idx]

        self.feat_mean = train_features.mean(axis=(0, 1), keepdims=True)  # (1, 1, 6)
        self.feat_std = train_features.std(axis=(0, 1), keepdims=True)    # (1, 1, 6)

        self.param_min = self.params.min(axis=0, keepdims=True)    # (1, 2)
        self.param_max = self.params.max(axis=0, keepdims=True)    # (1, 2)
        self.param_range = self.param_max - self.param_min         # (1, 2)

        print(f"  参数 b: [{self.param_min[0, 0]:.4f}, {self.param_max[0, 0]:.4f}]")
        print(f"  参数 g: [{self.param_min[0, 1]:.4f}, {self.param_max[0, 1]:.4f}]")

    def get_loader(self, mode: str, batch_size: int = 32, shuffle: bool = True) -> DataLoader:
        """获取指定划分的 DataLoader"""
        idx_map = {'train': self.train_idx, 'val': self.val_idx, 'test': self.test_idx}
        indices = idx_map[mode]

        dataset = DGFNDataset(
            features=self.features[indices],
            params=self.params,
            topo_labels=self.topo_labels[indices],
            branch_adj=self.branch_adj[indices],
            feat_mean=self.feat_mean,
            feat_std=self.feat_std,
            param_min=self.param_min,
            param_range=self.param_range,
        )

        return DataLoader(
            dataset, batch_size=batch_size,
            shuffle=(shuffle and mode == 'train'),
            num_workers=0, pin_memory=True,
        )

    def denormalize_params(self, y_norm: torch.Tensor) -> torch.Tensor:
        """将归一化的参数还原为原始尺度"""
        p_min = torch.from_numpy(self.param_min).to(y_norm.device)
        p_range = torch.from_numpy(self.param_range).to(y_norm.device)
        return y_norm * p_range + p_min


# =============================================================================
# 评估工具
# =============================================================================

def evaluate_param_rmse(preds: np.ndarray, targets: np.ndarray) -> Dict[str, float]:
    """
    计算参数辨识的 RMSE

    Args:
        preds:   (N, L, 2)
        targets: (N, L, 2)
    """
    rmse_b = np.sqrt(np.mean((preds[:, :, 0] - targets[:, :, 0]) ** 2))
    rmse_g = np.sqrt(np.mean((preds[:, :, 1] - targets[:, :, 1]) ** 2))
    return {'rmse_b': rmse_b, 'rmse_g': rmse_g}


def evaluate_topology(pred_topo: np.ndarray, true_topo: np.ndarray,
                       threshold: float = 0.5) -> Dict[str, float]:
    """
    计算拓扑辨识的分类指标

    Args:
        pred_topo:  (N, L) 连续值 [0, 1]
        true_topo:  (N, L) 二值 {0, 1}
        threshold:  二值化阈值
    """
    pred_binary = (pred_topo > threshold).astype(np.int32).flatten()
    true_binary = true_topo.astype(np.int32).flatten()

    acc = accuracy_score(true_binary, pred_binary)
    prec = precision_score(true_binary, pred_binary, zero_division=0)
    rec = recall_score(true_binary, pred_binary, zero_division=0)
    f1 = f1_score(true_binary, pred_binary, zero_division=0)

    return {
        'accuracy': acc,
        'precision': prec,
        'recall': rec,
        'f1': f1,
    }


def find_optimal_threshold(pred_topo: np.ndarray, true_topo: np.ndarray,
                            thresholds: np.ndarray = None) -> Tuple[float, Dict]:
    """
    在验证集上搜索最优拓扑判定阈值

    通过遍历候选阈值，选择 F1 最高的阈值
    """
    if thresholds is None:
        thresholds = np.arange(0.1, 0.95, 0.05)

    best_threshold = 0.5
    best_metrics = {}
    best_f1 = -1

    for t in thresholds:
        metrics = evaluate_topology(pred_topo, true_topo, threshold=t)
        if metrics['f1'] > best_f1:
            best_f1 = metrics['f1']
            best_threshold = t
            best_metrics = metrics

    return best_threshold, best_metrics
