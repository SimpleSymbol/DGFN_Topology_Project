"""
=============================================================================
model.py — 动态图融合网络 (DGFN) + 参数-拓扑联合辨识
=============================================================================

核心改造设计（相对论文原版 DGFN 的深度重构）：

1. 原始 DGFN 局限性分析
   ─────────────────
   论文原版 DGFN 仅在解码端预测支路参数 (b, g)，拓扑信息隐含在邻接矩阵 A_s 中
   作为固定输入。当拓扑变化时，A_s 不再准确，模型性能退化。虽然 Radius Graph
   模块能动态构建 A_f，但它仅作为特征空间的辅助输入，并未显式输出拓扑判定。

2. 核心洞察
   ────────
   "有了邻接矩阵，有了参数，实际就有了拓扑。"
   参数 (b, g) 与拓扑 {0, 1} 不是独立任务——它们共享同一物理空间。
   一条支路若参数为零，它就不存在于拓扑中。
   反过来，精确的拓扑能约束参数预测空间，排除虚假支路。

3. 改造方案：多任务解码 + 可微二值化
   ──────────────────────────────

   (A) 多任务解码网络
       在图编码输出 Z 后，分叉为两个解码分支：
         ① 参数分支: Z → FCN_param → (b, g)  ∈ [0, 1]   (Min-Max 归一化)
         ② 拓扑分支: Z → FCN_topo  → τ ∈ [0, 1]   (连通概率)

       两个分支共享编码器，但拥有独立的解码权重。

   (B) Straight-Through Estimator (STE) 可微二值化
       ────────────────────────────────────────
       拓扑辨识的输出 τ 是连续值 (sigmoid 输出)。
       在推理时，我们需要硬二值化: t̂ = 1[τ > θ]

       但硬阈值不可微，训练时梯度无法回传。解决方案：

       正向传播:  t̂ = round(τ)     (硬二值)
       反向传播:  ∂L/∂τ = ∂L/∂t̂    (直通估计器, 梯度直接穿过)

       数学表达:
           t̂ = τ + sg(round(τ) - τ)
       其中 sg(·) = stop_gradient

       这样，正向传播得到离散的 {0, 1}，反向传播时梯度仍可流过 τ。

   (C) 拓扑-参数耦合约束 (Topology-Parameter Coupling Loss)
       ──────────────────────────────────────────────────
       除了独立的 MSE 和 BCE 损失外，增加耦合约束：
       如果拓扑分支判定支路 k 断开 (τ_k ≈ 0)，则参数分支的输出应趋近于零。

       L_coupling = (1/K) Σ_k (1 - τ_k) · ||ŷ_k||²

       这一约束确保两个分支的输出在物理意义上一致。

   (D) 总损失函数
       L_total = λ_param · L_MSE + λ_topo · L_BCE + λ_hsic · L_HSIC + λ_coup · L_coupling

4. 网络结构总览
   ────────────
   输入: X (B, L, 6), A_s (B, L, L)
                ↓
   ┌──── Radius Graph → A_f ────┐
   │                             │
   ├─ GCN(X, A_s) → Z_s         │
   ├─ GCN(X, A_f) → Z_f         │
   ├─ GCN_shared(X, A_s) → Z_sf1 │
   └─ GCN_shared(X, A_f) → Z_sf2 │
                ↓
   Z_sf = (Z_sf1 + Z_sf2) / 2
   Z = Attention(Z_s, Z_sf, Z_f)  — 融合编码
                ↓
   ┌──── 参数解码分支 ────┐ ┌──── 拓扑解码分支 ────┐
   │ FCN → sigmoid → (b,g)│ │ FCN → sigmoid → τ    │
   └──────────────────────┘ └──────────────────────┘
                                      ↓
                              STE 二值化 (训练时)
=============================================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Dict


# =============================================================================
# 基础模块
# =============================================================================

class GCNLayer(nn.Module):
    """图卷积层 (Kipf & Welling, 2017)"""

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        # Glorot 初始化
        nn.init.xavier_uniform_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x:   (B, N, F_in)  节点特征
            adj: (B, N, N)     邻接矩阵（已 batch 化）
        Returns:
            (B, N, F_out)
        """
        B, N, _ = x.size()

        # 添加自环: Ã = A + I
        eye = torch.eye(N, device=adj.device).unsqueeze(0)
        adj_hat = adj + eye

        # 对称归一化: D̃^{-1/2} Ã D̃^{-1/2}
        degree = adj_hat.sum(dim=2, keepdim=True).clamp(min=1e-6)
        d_inv_sqrt = degree.pow(-0.5)
        adj_norm = adj_hat * d_inv_sqrt * d_inv_sqrt.transpose(1, 2)

        # 图卷积: Z = σ(D̃^{-1/2} Ã D̃^{-1/2} X W)
        support = torch.bmm(adj_norm, x)
        output = self.linear(support)
        return output


class TwoLayerGCN(nn.Module):
    """两层 GCN 编码器（含 LayerNorm + ReLU + Dropout）"""

    def __init__(self, in_dim: int, hidden_dims: list, dropout: float = 0.1):
        super().__init__()
        self.gcn1 = GCNLayer(in_dim, hidden_dims[0])
        self.gcn2 = GCNLayer(hidden_dims[0], hidden_dims[1])
        self.norm1 = nn.LayerNorm(hidden_dims[0])
        self.norm2 = nn.LayerNorm(hidden_dims[1])
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        h = self.gcn1(x, adj)
        h = self.norm1(h)
        h = F.relu(h)
        h = self.dropout(h)

        h = self.gcn2(h, adj)
        h = self.norm2(h)
        h = F.relu(h)
        return h


class RadiusGraph(nn.Module):
    """
    Radius Graph 动态邻接矩阵构建

    通过计算节点特征间的余弦相似度，用可学习阈值筛选边。
    使用 sigmoid 软阈值确保可微性。
    """

    def __init__(self, feature_dim: int, init_threshold: float = 0.5,
                 temperature: float = 10.0):
        super().__init__()
        self.transform = nn.Sequential(
            nn.Linear(feature_dim, feature_dim),
            nn.ReLU(),
            nn.Linear(feature_dim, feature_dim),
        )
        self.threshold = nn.Parameter(torch.tensor(init_threshold))
        self.temperature = temperature

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, N, F) 输入特征
        Returns:
            (B, N, N) 动态邻接矩阵
        """
        x_t = self.transform(x)
        x_norm = F.normalize(x_t, p=2, dim=2)
        sim = torch.bmm(x_norm, x_norm.transpose(1, 2))

        # 软阈值
        adj = torch.sigmoid((sim - self.threshold) * self.temperature)

        # 移除自环
        B, N, _ = adj.size()
        eye = torch.eye(N, device=adj.device).unsqueeze(0)
        adj = adj * (1 - eye)

        return adj


# =============================================================================
# Straight-Through Estimator (STE) 二值化
# =============================================================================

class STEBinarize(torch.autograd.Function):
    """
    Straight-Through Estimator

    正向: 硬阈值 → {0, 1}
    反向: 梯度直通 (∂L/∂input = ∂L/∂output)
    """

    @staticmethod
    def forward(ctx, input_tensor: torch.Tensor, threshold: float = 0.5):
        return (input_tensor > threshold).float()

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        # 梯度直通
        return grad_output, None


def ste_binarize(x: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
    """STE 二值化的函数式接口"""
    return STEBinarize.apply(x, threshold)


# =============================================================================
# DGFN 主模型（联合辨识版本）
# =============================================================================

class DGFN_Joint(nn.Module):
    """
    Dynamic Graph Fusion Network — 参数-拓扑联合辨识版本

    相比原版 DGFN 的核心改动：
    1. 新增拓扑解码分支 (FCN_topo)
    2. 拓扑分支使用 STE 可微二值化
    3. 拓扑-参数耦合损失
    """

    def __init__(self,
                 feature_dim: int = 6,
                 gcn_hidden: list = None,
                 fcn_hidden: list = None,
                 param_output_dim: int = 2,
                 init_threshold: float = 0.5,
                 temperature: float = 10.0,
                 dropout: float = 0.1,
                 use_ste: bool = True):
        super().__init__()

        if gcn_hidden is None:
            gcn_hidden = [128, 64]
        if fcn_hidden is None:
            fcn_hidden = [256, 128]

        self.use_ste = use_ste
        hidden_dim = gcn_hidden[-1]

        # ── 三个子空间编码器 ──
        self.topo_encoder = TwoLayerGCN(feature_dim, gcn_hidden, dropout)
        self.feat_encoder = TwoLayerGCN(feature_dim, gcn_hidden, dropout)
        self.fusion_encoder = TwoLayerGCN(feature_dim, gcn_hidden, dropout)

        # ── Radius Graph ──
        self.radius_graph = RadiusGraph(feature_dim, init_threshold, temperature)

        # ── 注意力机制 ──
        self.attn_W = nn.Linear(hidden_dim, hidden_dim)
        self.attn_H = nn.Linear(hidden_dim, 1)

        # ── 参数解码分支 ──
        self.param_decoder = nn.Sequential(
            nn.Linear(hidden_dim, fcn_hidden[0]),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fcn_hidden[0], fcn_hidden[1]),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fcn_hidden[1], param_output_dim),
            nn.Sigmoid(),  # 输出 ∈ (0, 1)，对应 Min-Max 归一化
        )

        # ── 拓扑解码分支 ──
        # 独立的 FCN，输出每条支路的连通概率
        self.topo_decoder = nn.Sequential(
            nn.Linear(hidden_dim, fcn_hidden[0] // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fcn_hidden[0] // 2, fcn_hidden[1] // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fcn_hidden[1] // 2, 1),
            nn.Sigmoid(),  # 输出 ∈ (0, 1)
        )

    def _attention(self, z_s: torch.Tensor, z_sf: torch.Tensor,
                   z_f: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        三子空间注意力融合

        Returns:
            z_out: (B, N, D)  融合后的高维嵌入
            alpha: (B, N, 3)  注意力权重
        """
        s_s = self.attn_H(torch.tanh(self.attn_W(z_s)))
        s_sf = self.attn_H(torch.tanh(self.attn_W(z_sf)))
        s_f = self.attn_H(torch.tanh(self.attn_W(z_f)))

        scores = torch.cat([s_s, s_sf, s_f], dim=-1)  # (B, N, 3)
        alpha = F.softmax(scores, dim=-1)

        z_out = (alpha[..., 0:1] * z_s +
                 alpha[..., 1:2] * z_sf +
                 alpha[..., 2:3] * z_f)

        return z_out, alpha

    def compute_hsic(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        """
        HSIC (Hilbert-Schmidt Independence Criterion)

        用于增强不同子空间嵌入的独立性。
        HSIC(X, Y) 越小表示 X, Y 越独立。
        """
        B, N, D = z1.size()
        K1 = torch.bmm(z1, z1.transpose(1, 2))
        K2 = torch.bmm(z2, z2.transpose(1, 2))

        H = (torch.eye(N, device=z1.device) - 1.0 / N).unsqueeze(0).expand(B, -1, -1)
        K1c = torch.bmm(H, torch.bmm(K1, H))
        hsic = torch.einsum('bii->b', torch.bmm(K1c, K2))
        return hsic.mean() / ((N - 1) ** 2 + 1e-8)

    def forward(self, x: torch.Tensor, adj: torch.Tensor,
                compute_aux: bool = True) -> Dict[str, torch.Tensor]:
        """
        前向传播

        Args:
            x:    (B, L, 6) 支路特征
            adj:  (B, L, L) 静态邻接矩阵（当前拓扑对应的）
            compute_aux: 是否计算 HSIC 等辅助量

        Returns:
            字典:
                pred_param: (B, L, 2)  预测参数
                pred_topo:  (B, L)     拓扑连通概率 (连续)
                pred_topo_hard: (B, L) STE 二值化后的拓扑
                hsic_loss:  标量       HSIC 辅助损失
                alpha:      (B, L, 3)  注意力权重
                adj_dynamic: (B, L, L) Radius Graph 构建的动态邻接矩阵
        """
        B, L, F = x.size()

        # ── 动态邻接矩阵 ──
        adj_dynamic = self.radius_graph(x)

        # ── 三个子空间编码 ──
        z_s = self.topo_encoder(x, adj)          # 拓扑结构空间
        z_f = self.feat_encoder(x, adj_dynamic)  # 特征结构空间

        # 融合空间 (共享编码器权重)
        z_sf1 = self.fusion_encoder(x, adj)
        z_sf2 = self.fusion_encoder(x, adj_dynamic)
        z_sf = (z_sf1 + z_sf2) / 2.0

        # ── 注意力融合 ──
        z_final, alpha = self._attention(z_s, z_sf, z_f)

        # ── 参数解码 ──
        pred_param = self.param_decoder(z_final)  # (B, L, 2)

        # ── 拓扑解码 ──
        pred_topo = self.topo_decoder(z_final).squeeze(-1)  # (B, L)

        # STE 二值化 (仅训练时使用)
        if self.use_ste and self.training:
            pred_topo_hard = ste_binarize(pred_topo, 0.5)
        else:
            pred_topo_hard = (pred_topo > 0.5).float()

        # ── HSIC 损失 ──
        hsic_loss = torch.tensor(0.0, device=x.device)
        if compute_aux:
            hsic_loss = (self.compute_hsic(z_s, z_sf1) +
                         self.compute_hsic(z_f, z_sf2))

        return {
            'pred_param': pred_param,
            'pred_topo': pred_topo,
            'pred_topo_hard': pred_topo_hard,
            'hsic_loss': hsic_loss,
            'alpha': alpha,
            'adj_dynamic': adj_dynamic,
        }


# =============================================================================
# 联合损失函数
# =============================================================================

class JointLoss(nn.Module):
    """
    参数-拓扑联合辨识损失函数

    L_total = λ_param · L_MSE + λ_topo · L_BCE + λ_hsic · L_HSIC + λ_coup · L_coupling

    其中:
        L_MSE:      参数预测均方误差
        L_BCE:      拓扑二分类交叉熵
        L_HSIC:     子空间独立性约束
        L_coupling: 拓扑-参数耦合约束
                    当 τ_k ≈ 0 (支路断开) 时，参数 ŷ_k 应趋近零
    """

    def __init__(self, param_weight: float = 1.0, topo_weight: float = 1.0,
                 hsic_weight: float = 0.1, coupling_weight: float = 0.1):
        super().__init__()
        self.param_weight = param_weight
        self.topo_weight = topo_weight
        self.hsic_weight = hsic_weight
        self.coupling_weight = coupling_weight

        self.bce = nn.BCELoss()

    def forward(self, outputs: Dict[str, torch.Tensor],
                y_param: torch.Tensor, y_topo: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Args:
            outputs: 模型输出字典
            y_param: (B, L, 2) 参数真值
            y_topo:  (B, L)    拓扑真值 {0, 1}
        """
        pred_param = outputs['pred_param']
        pred_topo = outputs['pred_topo']
        hsic_loss = outputs['hsic_loss']

        # ── 参数预测损失 (MSE) ──
        loss_param = F.mse_loss(pred_param, y_param)

        # ── 拓扑辨识损失 (BCE) ──
        loss_topo = self.bce(pred_topo, y_topo)

        # ── 拓扑-参数耦合损失 ──
        # 当 τ → 0 时，参数预测应趋向 0
        # (1 - τ_k) · ||ŷ_k||²  → τ 小则惩罚大参数
        disconnected_mask = (1.0 - pred_topo).unsqueeze(-1)  # (B, L, 1)
        param_magnitude = (pred_param ** 2).sum(dim=-1, keepdim=True)  # (B, L, 1)
        loss_coupling = (disconnected_mask * param_magnitude).mean()

        # ── 总损失 ──
        loss_total = (self.param_weight * loss_param +
                      self.topo_weight * loss_topo +
                      self.hsic_weight * hsic_loss +
                      self.coupling_weight * loss_coupling)

        return {
            'total': loss_total,
            'param': loss_param,
            'topo': loss_topo,
            'hsic': hsic_loss,
            'coupling': loss_coupling,
        }
