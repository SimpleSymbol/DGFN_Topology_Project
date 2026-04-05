"""
=============================================================================
config.py — 全局超参数配置
=============================================================================
所有可调参数集中于此文件，便于系统化调参。
每个参数均附带调参说明。
=============================================================================
"""

import torch
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class DataConfig:
    """数据生成与加载相关配置"""

    # ── IEEE 33 节点系统 DSS 文件路径 ──
    # 如果你把 IEEE13Master.dss 放在项目根目录，此处填相对路径即可
    dss_file: str = "IEEE33Bus.dss"

    # ── 输出数据目录 ──
    output_dir: str = "dataset_ieee33"

    # ── 每种拓扑下的潮流仿真工况数 ──
    # 通过改变负荷乘数 (load_mult) 来生成不同运行工况
    # 值越大训练数据越多，但生成时间也越长
    n_operating_points: int = 200

    # ── 负荷乘数变化范围 ──
    load_mult_min: float = 0.70
    load_mult_max: float = 1.30

    # ── 数据集划分比例 ──
    train_ratio: float = 0.7
    val_ratio: float = 0.15
    # test_ratio = 1 - train_ratio - val_ratio

    # ── 随机种子 ──
    seed: int = 42


@dataclass
class ModelConfig:
    """DGFN 模型结构相关配置"""

    # ── 输入特征维度 ──
    # 每条支路的特征：[Ui, Pi, Qi, Uj, Pj, Qj]
    feature_dim: int = 6

    # ── GCN 编码器隐藏层维度 ──
    # 论文设置：[128, 64]
    # 调参建议：如果过拟合可适当减小；如果欠拟合可增大
    gcn_hidden: List[int] = field(default_factory=lambda: [128, 64])

    # ── 解码器 FCN 隐藏层维度 ──
    fcn_hidden: List[int] = field(default_factory=lambda: [256, 128])

    # ── 参数输出维度 ──
    # 每条支路预测 [b, g]（电纳与电导）
    param_output_dim: int = 2

    # ── Radius Graph 初始阈值 ──
    # 控制动态邻接矩阵的稀疏程度
    # ★ 关键调参点：
    #   - 值太低 → 动态图过于稠密，丧失区分力
    #   - 值太高 → 动态图过于稀疏，信息传递不足
    #   - 建议范围：[0.3, 0.7]，初始值 0.5
    radius_threshold: float = 0.5

    # ── Sigmoid 温度参数 ──
    # 控制软阈值的锐度（越大越接近硬阈值）
    # ★ 关键调参点：
    #   - 值太小 → 邻接矩阵模糊，拓扑判定含混
    #   - 值太大 → 梯度消失，难以优化
    #   - 建议范围：[5.0, 20.0]
    temperature: float = 10.0

    # ── Dropout ──
    dropout: float = 0.1

    # ── 拓扑分支：是否启用可微二值化 ──
    # True: 使用 Straight-Through Estimator (STE) 做硬二值化
    # False: 仅使用 sigmoid 软输出
    use_ste_binarization: bool = True

    # ── 拓扑判定阈值 ──
    # 推理阶段，将连续值 > threshold 判定为"连通"
    # ★ 关键调参点：
    #   - 根据验证集 ROC 曲线选择最优阈值
    #   - 建议初始值 0.5
    topo_decision_threshold: float = 0.5


@dataclass
class TrainConfig:
    """训练相关配置"""

    # ── 训练轮数 ──
    epochs: int = 300

    # ── 批次大小 ──
    batch_size: int = 32

    # ── 学习率 ──
    # ★ 关键调参点：
    #   - AdamW 一般设 1e-3 ~ 3e-4
    #   - 如果 loss 震荡严重，降低学习率
    learning_rate: float = 1e-3

    # ── 权重衰减（L2 正则） ──
    weight_decay: float = 1e-4

    # ── HSIC 损失权重 ──
    # 控制子空间独立性约束的强度
    # ★ 调参说明：
    #   - 过大 → 主任务（参数预测）受损
    #   - 过小 → 子空间坍缩，注意力机制失效
    #   - 建议范围：[0.01, 0.5]
    hsic_weight: float = 0.1

    # ── 拓扑损失权重 ──
    # 控制拓扑辨识分支 BCE Loss 的权重
    # ★★ 这是新增的最关键超参数 ★★
    #   - 过大 → 模型偏向拓扑识别，参数预测退化
    #   - 过小 → 拓扑分支形同虚设
    #   - 建议初始值 1.0，然后根据两任务的 loss 量级微调
    #   - 理想状态：param_loss 和 topo_loss * topo_weight 在同一数量级
    topo_weight: float = 1.0

    # ── 参数损失权重 ──
    param_weight: float = 1.0

    # ── 早停耐心值 ──
    patience: int = 40

    # ── 梯度裁剪 ──
    grad_clip: float = 1.0

    # ── 学习率调度器 ──
    scheduler: str = "cosine"  # "cosine" 或 "step"
    lr_min: float = 1e-6

    # ── 设备 ──
    device: str = "auto"  # "auto", "cuda", "cpu"

    # ── 模型保存路径 ──
    save_dir: str = "checkpoints"

    def get_device(self) -> torch.device:
        if self.device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(self.device)


@dataclass
class Config:
    """总配置（聚合所有子配置）"""
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def __post_init__(self):
        """打印配置摘要"""
        pass

    def summary(self) -> str:
        lines = [
            "=" * 60,
            "  项目配置摘要",
            "=" * 60,
            f"  数据: DSS={self.data.dss_file}, 工况数={self.data.n_operating_points}",
            f"  模型: GCN={self.model.gcn_hidden}, FCN={self.model.fcn_hidden}",
            f"  拓扑: STE={self.model.use_ste_binarization}, "
            f"阈值={self.model.topo_decision_threshold}",
            f"  训练: LR={self.train.learning_rate}, Epochs={self.train.epochs}",
            f"  损失权重: param={self.train.param_weight}, "
            f"topo={self.train.topo_weight}, hsic={self.train.hsic_weight}",
            "=" * 60,
        ]
        return "\n".join(lines)
