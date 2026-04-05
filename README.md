# DGFN 配电系统参数-拓扑联合辨识项目

## 项目概述

本项目基于论文《Parameter Identification of Power Distribution System Based on Dynamic Graph Topology》(Wang et al., IEEE TII 2025) 进行深度改造，实现了**配电网参数与拓扑的联合辨识**。

### 核心创新

原始 DGFN 仅预测支路参数 (b, g)，拓扑信息作为固定输入。本项目的核心改造：

1. **多任务解码架构**：在共享图编码器之后，分叉为参数预测分支和拓扑辨识分支
2. **STE 可微二值化**：使用 Straight-Through Estimator 实现拓扑 {0, 1} 的可微判定
3. **拓扑-参数耦合损失**：当拓扑判定为"断开"时，约束对应参数趋近零
4. **真实拓扑变化数据**：通过改变 IEEE 33 节点系统的联络开关状态生成多种辐射状拓扑

---

## 项目结构

```
DGFN_Topology_Project/
├── config.py              # 全局超参数配置（所有可调参数集中于此）
├── data_generator.py      # 基于 OpenDSS 的 IEEE 33 节点数据生成器
├── model.py               # DGFN 联合辨识模型（含 STE、多任务解码、耦合损失）
├── train.py               # 训练与评估主脚本
├── utils.py               # 数据加载、归一化、评估工具
├── IEEE33Bus.dss          # IEEE 33 节点标准模型 OpenDSS 文件
├── README.md              # 本文件
├── requirements.txt       # 依赖列表
├── dataset_ieee33/        # [生成后] 数据集目录
│   ├── branch_features.npy
│   ├── branch_params.npy
│   ├── topo_labels.npy
│   ├── branch_adjacency.npy
│   ├── node_adjacency.npy
│   ├── metadata.json
│   └── splits/
└── checkpoints/           # [训练后] 模型权重与结果图
    ├── best_model.pth
    └── results.png
```

---

## 环境准备

### 1. Python 版本

推荐 Python 3.9 ~ 3.11。

### 2. 安装依赖

```bash
pip install torch torchvision  # 根据你的 CUDA 版本选择，见 https://pytorch.org
pip install numpy scipy matplotlib scikit-learn
pip install opendssdirect.py   # OpenDSS Python 绑定（关键依赖）
```

**完整依赖列表** (requirements.txt):
```
torch>=2.0
numpy>=1.24
scipy>=1.10
matplotlib>=3.7
scikit-learn>=1.2
opendssdirect.py>=0.9
```

### 3. OpenDSS 说明

`opendssdirect.py` 会自动安装 OpenDSS 引擎，**无需额外安装 OpenDSS 软件**。

如果 `opendssdirect.py` 安装失败，可以尝试备选方案：
```bash
pip install dss-python
```

### 4. IEEE 33 节点标准文件

项目已内置 `IEEE33Bus.dss`，无需额外下载。该文件包含：
- 33 个节点、32 条常闭支路的完整定义
- 5 条联络开关（默认断开）
- 所有节点的负荷数据（来自 Baran & Wu 1989 论文）

---

## 运行全流程

### 步骤 1：在 PyCharm 中打开项目

1. 打开 PyCharm → File → Open → 选择 `DGFN_Topology_Project` 文件夹
2. 配置 Python Interpreter（确保已安装上述依赖）
3. 将项目根目录标记为 Sources Root（右键文件夹 → Mark Directory as → Sources Root）

### 步骤 2：生成数据

```bash
cd DGFN_Topology_Project
python data_generator.py --dss_file IEEE33Bus.dss --output_dir dataset_ieee33 --n_points 200
```

参数说明：
- `--dss_file`: DSS 模型文件路径
- `--output_dir`: 数据输出目录
- `--n_points`: 每种拓扑下的仿真工况数（越多越好，但越慢）

数据生成完成后，会在 `dataset_ieee33/` 目录下生成所有必要文件。

**预期输出**：
```
IEEE 33 节点数据生成器启动
  支路总数: 37
  重构方案数: 8
  每方案工况数: 200
  方案 0/7: 原始拓扑
    收敛率: 200/200
  方案 1/7: [('Tie33', 'Line28')]
    收敛率: 200/200
  ...
  数据集已保存到: dataset_ieee33
  训练/验证/测试: 1120/240/240
```

### 步骤 3：训练模型

```bash
python train.py --dataset dataset_ieee33
```

训练过程中会每 10 个 epoch 打印日志：
```
Epoch [001/300] | Loss: 0.8234 (P:0.1234 T:0.6543 C:0.0457) | Val: RMSE_b=0.2345, RMSE_g=0.1234, F1=0.7890, Acc=0.9123
```

### 步骤 4：查看结果

训练完成后，检查 `checkpoints/results.png`，包含：
- 训练损失曲线（总损失 + 各分项）
- 验证集拓扑 F1 曲线
- 参数预测散点图（b 和 g）
- 拓扑辨识柱状图（Accuracy, Precision, Recall, F1）

### 步骤 5：仅评估（加载已有模型）

```bash
python train.py --eval_only --checkpoint checkpoints/best_model.pth --dataset dataset_ieee33
```

---

## 超参数调节指南

### 优先调节的参数（按重要性排序）

#### 1. `topo_weight`（拓扑损失权重）— 最关键

**位置**: `config.py` → `TrainConfig.topo_weight`

**问题诊断**:
- 拓扑全部预测为 1（全连通）→ `topo_weight` 太小，增大到 2.0~5.0
- 参数 RMSE 很大但拓扑 F1 很高 → `topo_weight` 太大，减小到 0.5
- **调节原则**: 观察 `loss_param` 和 `loss_topo * topo_weight` 是否在同一数量级

#### 2. `radius_threshold`（Radius Graph 阈值）

**位置**: `config.py` → `ModelConfig.radius_threshold`

**问题诊断**:
- `adj_dynamic` 全是 1 → 阈值太低，增大到 0.6~0.8
- `adj_dynamic` 全是 0 → 阈值太高，减小到 0.3~0.4
- **调试方法**: 在 `model.py` 的 `RadiusGraph.forward()` 末尾加 `print(adj.mean().item())`，理想值在 0.2~0.5

#### 3. `temperature`（Sigmoid 温度参数）

**位置**: `config.py` → `ModelConfig.temperature`

**调节方向**:
- 模型初期学不到拓扑 → 降低温度到 5.0（让决策边界更模糊，便于优化）
- 模型后期拓扑精度停滞 → 升高温度到 15.0~20.0（更尖锐的决策）

#### 4. `learning_rate`

**位置**: `config.py` → `TrainConfig.learning_rate`

- Loss 震荡不收敛 → 降低到 3e-4 或 1e-4
- 收敛太慢 → 增大到 3e-3

#### 5. `hsic_weight`

**位置**: `config.py` → `TrainConfig.hsic_weight`

- 三个子空间的注意力权重几乎相同 → `hsic_weight` 太小，增大到 0.3~0.5
- 主任务损失不降 → `hsic_weight` 太大，减小到 0.01

---

## 深度 Debug 指南

### 问题 1：拓扑全部预测为 1（全连通）

这是最常见的问题。排查路径：

**Step 1**: 检查训练数据中拓扑标签的类别分布
```python
import numpy as np
topo = np.load("dataset_ieee33/topo_labels.npy")
print(f"1 的比例: {topo.mean():.4f}")  # 应该在 0.8~0.9（大部分支路是连通的）
print(f"0 的比例: {1 - topo.mean():.4f}")
```
如果 0 的比例太低（< 0.05），说明拓扑变化太少，增加更多重构方案。

**Step 2**: 检查拓扑分支的梯度是否为零
```python
# 在 train.py 的训练循环中加入：
for name, param in model.named_parameters():
    if 'topo_decoder' in name and param.grad is not None:
        print(f"{name}: grad_norm={param.grad.norm().item():.6f}")
```
如果梯度为零，说明 BCE loss 没有有效传播。检查 `pred_topo` 的值分布：
```python
print(f"pred_topo: min={outputs['pred_topo'].min():.4f}, "
      f"max={outputs['pred_topo'].max():.4f}, "
      f"mean={outputs['pred_topo'].mean():.4f}")
```
如果 `pred_topo` 全部接近 1.0，可能是因为：
- 初始化问题 → 减小拓扑解码器最后一层的 bias 初始值
- 类别不平衡 → 在 BCE loss 中加 `pos_weight` 参数

**Step 3**: 检查 STE 是否正常工作
```python
# 在 model.py 的 forward 中加断点
print(f"pred_topo_soft: {pred_topo[:2, :5]}")
print(f"pred_topo_hard: {pred_topo_hard[:2, :5]}")
```

### 问题 2：参数 RMSE 很高

**Step 1**: 确认特征归一化是否正确
```python
# 在 utils.py 的 DGFNDataset.__getitem__ 后加：
sample = dataset[0]
print(f"x range: [{sample['x'].min():.2f}, {sample['x'].max():.2f}]")
print(f"y_param range: [{sample['y_param'].min():.2f}, {sample['y_param'].max():.2f}]")
```
x 应在 [-3, 3] 左右（Z-score），y_param 应在 [0, 1]。

**Step 2**: 检查解码器输出是否被 sigmoid 压扁
```python
print(f"pred_param: min={outputs['pred_param'].min():.4f}, "
      f"max={outputs['pred_param'].max():.4f}")
```
如果输出集中在 0.5 附近，说明模型欠拟合。增加 epochs 或增大网络容量。

**Step 3**: 检查编码器各层输出的激活分布
```python
# 在 TwoLayerGCN.forward 中加：
print(f"GCN Layer 1 output: mean={x.mean():.4f}, std={x.std():.4f}")
```
如果 std ≈ 0，说明特征坍缩，检查 LayerNorm 和 dropout。

### 问题 3：训练 Loss 震荡不收敛

1. 降低学习率（1e-3 → 3e-4）
2. 增大梯度裁剪阈值（1.0 → 5.0）或减小
3. 检查是否有 NaN：
```python
for name, param in model.named_parameters():
    if torch.isnan(param).any():
        print(f"NaN detected in {name}!")
```

### 问题 4：注意力权重分布异常

检查三个子空间是否学到了不同的信息：
```python
# 在 evaluate 后：
alpha = results['alpha']  # (N, L, 3)
print(f"alpha_s  mean: {alpha[:, :, 0].mean():.4f} ± {alpha[:, :, 0].std():.4f}")
print(f"alpha_sf mean: {alpha[:, :, 1].mean():.4f} ± {alpha[:, :, 1].std():.4f}")
print(f"alpha_f  mean: {alpha[:, :, 2].mean():.4f} ± {alpha[:, :, 2].std():.4f}")
```
如果三个值几乎相等（≈ 0.333），说明注意力机制失效，增大 `hsic_weight`。

---

## 理论补充：改造方案的数学推导

### 多任务损失函数

$$
\mathcal{L}_{total} = \lambda_{param} \cdot \underbrace{\frac{1}{N}\sum_{i=1}^{N}(\hat{y}_i - y_i)^2}_{\text{参数 MSE}} + \lambda_{topo} \cdot \underbrace{\text{BCE}(\hat{\tau}, \tau)}_{\text{拓扑 BCE}} + \lambda_{hsic} \cdot \underbrace{\text{HSIC}(Z_s, Z_{sf1}) + \text{HSIC}(Z_f, Z_{sf2})}_{\text{子空间独立性}} + \lambda_{coup} \cdot \underbrace{\frac{1}{K}\sum_{k=1}^{K}(1 - \hat{\tau}_k) \cdot \|\hat{y}_k\|^2}_{\text{拓扑-参数耦合}}
$$

### STE 可微二值化

正向传播：$\hat{t} = \mathbb{1}[\tau > 0.5]$

反向传播：$\frac{\partial \mathcal{L}}{\partial \tau} = \frac{\partial \mathcal{L}}{\partial \hat{t}}$ （梯度直通）

实现：$\hat{t} = \tau + \text{stop\_gradient}(\text{round}(\tau) - \tau)$

---

## 常见问答

**Q: 为什么选择 IEEE 33 节点而不是论文中的 IEEE 123 节点？**
A: IEEE 33 节点系统是配电网重构研究中最经典的基准系统，具有 5 条标准联络开关，网络重构方案丰富且有大量文献验证。33 节点系统的规模也更适合快速验证算法。

**Q: 数据生成时 OpenDSS 报错怎么办？**
A: 确保 `IEEE33Bus.dss` 和 `data_generator.py` 在同一目录下。OpenDSS 对相对路径敏感，脚本中已自动切换工作目录。

**Q: 可以在没有 GPU 的电脑上运行吗？**
A: 可以。37 条支路的规模很小，CPU 训练也很快（通常 5~10 分钟完成 300 个 epoch）。

---

## 许可

本项目仅供学术研究使用。论文原版权归 IEEE 所有。
