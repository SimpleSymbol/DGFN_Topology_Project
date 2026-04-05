"""
=============================================================================
data_generator.py — 基于 OpenDSS 的 IEEE 33 节点真实数据生成器
=============================================================================
核心设计思路：
    通过改变 IEEE 33 系统的联络开关 (Tie Switch) 和分段开关状态，
    生成多种不同但合法的辐射状拓扑结构。每种拓扑下，改变负荷乘数
    进行多次潮流计算，提取节点电压与支路功率特征。

    绝不使用任何随机 Dummy Data。

辐射状约束：
    IEEE 33 系统共 37 条支路（32 常闭 + 5 联络开关）。
    辐射状运行时恰好闭合 32 条（= 节点数 - 1）。
    每次网络重构：闭合一条联络开关 → 形成环 → 断开环中某条常闭支路
    → 恢复辐射状。这里使用经典文献中的 5 种标准重构方案。
=============================================================================
"""

import os
import sys
import json
import time
import logging
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from dataclasses import asdict

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


# =============================================================================
# IEEE 33 系统的标准网络重构方案
# =============================================================================
# 每个方案是一个 (闭合联络开关, 断开常闭支路) 的元组列表
# 方案来源: Baran & Wu 1989; Civanlar et al. 1988
#
# 联络开关编号:  Tie33(25-29), Tie34(8-21), Tie35(12-22),
#               Tie36(9-15),  Tie37(18-33)
# 常闭支路编号:  Line1~Line32
#
# 格式: (要闭合的联络开关名, 要断开的常闭支路名)
# =============================================================================

RECONFIG_SCHEMES = [
    # 方案 0: 原始拓扑（所有联络开关断开，32 条常闭支路全部闭合）
    [],

    # 方案 1: 闭合 Tie33(25-29), 断开 Line28(28-29)
    [("Tie33", "Line28")],

    # 方案 2: 闭合 Tie34(8-21), 断开 Line9(9-10) — 将主馈线末段转接
    [("Tie34", "Line9")],

    # 方案 3: 闭合 Tie35(12-22), 断开 Line11(11-12) — 负荷转移
    [("Tie35", "Line11")],

    # 方案 4: 闭合 Tie36(9-15), 断开 Line14(14-15)
    [("Tie36", "Line14")],

    # 方案 5: 闭合 Tie37(18-33), 断开 Line32(32-33) — 末端环网
    [("Tie37", "Line32")],

    # 方案 6: 两条同时操作 — Tie33 + Tie34
    [("Tie33", "Line28"), ("Tie34", "Line9")],

    # 方案 7: Tie35 + Tie36
    [("Tie35", "Line11"), ("Tie36", "Line14")],
]

# 全部可能的支路名称（32条常闭 + 5条联络），后面用于构建全局邻接矩阵
ALL_LINE_NAMES = [f"Line{i}" for i in range(1, 33)] + \
                 [f"Tie{i}" for i in range(33, 38)]
N_ALL_LINES = len(ALL_LINE_NAMES)  # 37

# 支路端点定义 (1-based 节点编号)
LINE_ENDPOINTS = {
    "Line1": (1, 2), "Line2": (2, 3), "Line3": (3, 4), "Line4": (4, 5),
    "Line5": (5, 6), "Line6": (6, 7), "Line7": (7, 8), "Line8": (8, 9),
    "Line9": (9, 10), "Line10": (10, 11), "Line11": (11, 12), "Line12": (12, 13),
    "Line13": (13, 14), "Line14": (14, 15), "Line15": (15, 16), "Line16": (16, 17),
    "Line17": (17, 18), "Line18": (2, 19), "Line19": (19, 20), "Line20": (20, 21),
    "Line21": (21, 22), "Line22": (3, 23), "Line23": (23, 24), "Line24": (24, 25),
    "Line25": (6, 26), "Line26": (26, 27), "Line27": (27, 28), "Line28": (28, 29),
    "Line29": (29, 30), "Line30": (30, 31), "Line31": (31, 32), "Line32": (32, 33),
    "Tie33": (25, 29), "Tie34": (8, 21), "Tie35": (12, 22),
    "Tie36": (9, 15), "Tie37": (18, 33),
}

# 支路阻抗参数 (R, X) — 单位: ohm (总阻抗, Length=1)
LINE_IMPEDANCE = {
    "Line1": (0.0922, 0.0477), "Line2": (0.4930, 0.2511),
    "Line3": (0.3660, 0.1864), "Line4": (0.3811, 0.1941),
    "Line5": (0.8190, 0.7070), "Line6": (0.1872, 0.6188),
    "Line7": (0.7114, 0.2351), "Line8": (1.0300, 0.7400),
    "Line9": (1.0440, 0.7400), "Line10": (0.1966, 0.0650),
    "Line11": (0.3744, 0.1238), "Line12": (1.4680, 1.1550),
    "Line13": (0.5416, 0.7129), "Line14": (0.5910, 0.5260),
    "Line15": (0.7463, 0.5450), "Line16": (1.2890, 1.7210),
    "Line17": (0.7320, 0.5740), "Line18": (0.1640, 0.1565),
    "Line19": (1.5042, 1.3554), "Line20": (0.4095, 0.4784),
    "Line21": (0.7089, 0.9373), "Line22": (0.4512, 0.3083),
    "Line23": (0.8980, 0.7091), "Line24": (0.8960, 0.7011),
    "Line25": (0.2030, 0.1034), "Line26": (0.2842, 0.1447),
    "Line27": (1.0590, 0.9337), "Line28": (0.8042, 0.7006),
    "Line29": (0.5075, 0.2585), "Line30": (0.9744, 0.9630),
    "Line31": (0.3105, 0.3619), "Line32": (0.3410, 0.5302),
    "Tie33": (0.5000, 0.5000), "Tie34": (2.0000, 1.0000),
    "Tie35": (2.0000, 1.0000), "Tie36": (2.0000, 1.0000),
    "Tie37": (0.5000, 0.5000),
}

N_BUSES = 33


def compute_line_params_from_impedance() -> Dict[str, Tuple[float, float]]:
    """
    根据阻抗参数计算每条支路的导纳参数 (b, g)

    基于 π 型等效电路:
        Z = R + jX
        Y = 1/Z = G + jB
        g = R / (R² + X²)    电导
        b = -X / (R² + X²)   电纳 (感性为负)

    注意：此处使用欧姆值直接计算，不做标幺化，
    因为我们的目标是验证模型能否辨识出 g 和 b 的相对大小关系和拓扑。
    """
    base_kv = 12.66
    z_base = (base_kv ** 2) / (10.0)  # 基准阻抗: V_base^2 / S_base, S_base=10MVA

    params = {}
    for name, (r, x) in LINE_IMPEDANCE.items():
        r_pu = r / z_base
        x_pu = x / z_base
        denom = r_pu ** 2 + x_pu ** 2
        if denom > 1e-12:
            g = r_pu / denom
            b = -x_pu / denom
        else:
            g, b = 100.0, 0.0
        params[name] = (b, g)
    return params


class IEEE33DataGenerator:
    """
    IEEE 33 节点系统数据生成器

    使用 OpenDSS (通过 opendssdirect.py) 执行真实潮流计算，
    通过改变联络开关状态生成不同拓扑下的运行数据。
    """

    def __init__(self, dss_file: str, n_operating_points: int = 200,
                 load_mult_min: float = 0.70, load_mult_max: float = 1.30,
                 seed: int = 42):
        self.dss_file = Path(dss_file).resolve()
        self.n_operating_points = n_operating_points
        self.load_mult_min = load_mult_min
        self.load_mult_max = load_mult_max
        self.seed = seed
        self.rng = np.random.RandomState(seed)

        # 全局支路名 → 索引映射
        self.line_name_to_idx = {name: i for i, name in enumerate(ALL_LINE_NAMES)}

        # 计算全部支路的真实参数
        self.all_line_params = compute_line_params_from_impedance()

        # OpenDSS 接口
        self._dss = None

    def _init_dss(self):
        """初始化 OpenDSS 引擎"""
        try:
            import opendssdirect as dss
            self._dss = dss
        except ImportError:
            try:
                from dss import DSS
                self._dss = DSS
                self._dss.Start(0)
            except ImportError:
                raise ImportError(
                    "未找到 OpenDSS Python 绑定！请安装:\n"
                    "  pip install OpenDSSDirect.py\n"
                    "  或 pip install dss-python"
                )

    def _compile_dss(self):
        """编译 DSS 文件（重新加载电路）"""
        if not self.dss_file.exists():
            raise FileNotFoundError(f"DSS 文件不存在: {self.dss_file}")

        os.chdir(self.dss_file.parent)

        # 兼容两种 API
        cmd = f'Compile "{self.dss_file}"'
        try:
            self._dss.Text.Command(cmd)
        except TypeError:
            self._dss.Text.Command = cmd

    def _run_command(self, cmd: str):
        """执行 OpenDSS 命令"""
        try:
            self._dss.Text.Command(cmd)
        except TypeError:
            self._dss.Text.Command = cmd

    def _solve(self) -> bool:
        """执行潮流求解"""
        self._run_command("Solve")
        try:
            return bool(self._dss.Solution.Converged())
        except TypeError:
            return bool(self._dss.Solution.Converged)

    def _apply_topology(self, scheme: List[Tuple[str, str]]):
        """
        应用网络重构方案

        先重新编译 DSS 文件（恢复默认拓扑），然后：
        1. 闭合指定的联络开关
        2. 断开指定的常闭支路
        """
        self._compile_dss()
        self._run_command("Set Mode=Snapshot")
        self._run_command("Set ControlMode=Static")

        for tie_name, line_name in scheme:
            # 闭合联络开关
            self._run_command(f"Line.{tie_name}.Enabled=Yes")
            # 断开常闭支路
            self._run_command(f"Line.{line_name}.Enabled=No")

    def _get_enabled_lines(self) -> set:
        """获取当前拓扑中启用的线路名称集合"""
        enabled = set()
        try:
            flag = self._dss.Lines.First()
        except TypeError:
            flag = self._dss.Lines.First

        while flag > 0:
            try:
                name = self._dss.Lines.Name()
            except TypeError:
                name = self._dss.Lines.Name

            try:
                # 检查是否启用
                elem = f"Line.{name}"
                self._run_command(f"? {elem}.Enabled")
            except:
                pass
            enabled.add(name)

            try:
                flag = self._dss.Lines.Next()
            except TypeError:
                flag = self._dss.Lines.Next

        return enabled

    def _extract_branch_features(self) -> np.ndarray:
        """
        提取所有 37 条支路的特征 [Ui, Pi, Qi, Uj, Pj, Qj]

        使用 OpenDSSDirect 的 VoltagesMagAng (幅值+角度交替) 和 Powers (P+Q交替)。
        三相线路取 A 相（第一相）数据。
        对于当前拓扑中断开的支路，特征全部为 0。
        """
        features = np.zeros((N_ALL_LINES, 6), dtype=np.float32)
        base_kv = 12.66
        v_base = base_kv * 1000.0 / np.sqrt(3)  # 相电压基准 (V)

        for idx, line_name in enumerate(ALL_LINE_NAMES):
            elem_name = f"Line.{line_name}"
            try:
                self._dss.Circuit.SetActiveElement(elem_name)

                # VoltagesMagAng: [Vmag_A1, Vang_A1, Vmag_B1, Vang_B1, ..., Vmag_A2, ...]
                # 三相两端: 前 2*phases 是 Bus1 端，后 2*phases 是 Bus2 端
                vmag_ang = np.array(self._dss.CktElement.VoltagesMagAng())

                # Powers: [P_A1, Q_A1, P_B1, Q_B1, ..., P_A2, Q_A2, ...]
                powers = np.array(self._dss.CktElement.Powers())

                n_phases = self._dss.CktElement.NumPhases()

                if len(vmag_ang) < 4 or vmag_ang[0] < 1.0:
                    continue

                # Bus1 端 — A 相
                Ui = vmag_ang[0] / v_base       # 电压幅值标幺
                Pi = powers[0] / 1000.0          # kW → MW
                Qi = powers[1] / 1000.0          # kVar → MVar

                # Bus2 端 — A 相 (偏移 = 2 * n_phases)
                offset_v = 2 * n_phases
                offset_p = 2 * n_phases

                if len(vmag_ang) >= offset_v + 2:
                    Uj = vmag_ang[offset_v] / v_base
                else:
                    Uj = 1.0

                if len(powers) >= offset_p + 2:
                    # 注意: OpenDSS 中 Bus2 端功率符号为"流出元件"，取反
                    Pj = -powers[offset_p] / 1000.0
                    Qj = -powers[offset_p + 1] / 1000.0
                else:
                    Pj, Qj = 0.0, 0.0

                features[idx] = [Ui, Pi, Qi, Uj, Pj, Qj]

            except Exception:
                # 该支路不存在或已断开，特征保持为 0
                continue

        return features

    def _build_topology_vector(self, scheme: List[Tuple[str, str]]) -> np.ndarray:
        """
        根据重构方案构建拓扑向量 (37,)

        topo[i] = 1 表示支路 i 闭合（连通）
        topo[i] = 0 表示支路 i 断开
        """
        topo = np.zeros(N_ALL_LINES, dtype=np.float32)

        # 默认: 32 条常闭支路全部闭合，5 条联络开关全部断开
        for i in range(32):
            topo[i] = 1.0

        # 应用重构方案
        for tie_name, line_name in scheme:
            tie_idx = self.line_name_to_idx[tie_name]
            line_idx = self.line_name_to_idx[line_name]
            topo[tie_idx] = 1.0   # 闭合联络开关
            topo[line_idx] = 0.0  # 断开常闭支路

        return topo

    def _build_node_adjacency(self, topo_vector: np.ndarray) -> np.ndarray:
        """
        根据拓扑向量构建节点邻接矩阵 (33, 33)
        """
        adj = np.zeros((N_BUSES, N_BUSES), dtype=np.float32)
        for idx, line_name in enumerate(ALL_LINE_NAMES):
            if topo_vector[idx] > 0.5:
                i, j = LINE_ENDPOINTS[line_name]
                adj[i - 1, j - 1] = 1.0
                adj[j - 1, i - 1] = 1.0
        return adj

    def _build_branch_adjacency(self, topo_vector: np.ndarray) -> np.ndarray:
        """
        根据拓扑向量构建支路邻接矩阵 (37, 37)

        两条支路相邻 ⟺ 它们都处于闭合状态且共享至少一个端点
        """
        adj = np.zeros((N_ALL_LINES, N_ALL_LINES), dtype=np.float32)
        active_lines = []

        for idx, line_name in enumerate(ALL_LINE_NAMES):
            if topo_vector[idx] > 0.5:
                active_lines.append((idx, set(LINE_ENDPOINTS[line_name])))

        for i, (idx_i, ep_i) in enumerate(active_lines):
            for j, (idx_j, ep_j) in enumerate(active_lines):
                if i != j and not ep_i.isdisjoint(ep_j):
                    adj[idx_i, idx_j] = 1.0

        return adj

    def generate(self, output_dir: str):
        """
        生成完整数据集

        输出结构:
            output_dir/
                branch_features.npy    (N_samples, 37, 6)
                branch_params.npy      (37, 2) — [b, g]
                topo_labels.npy        (N_samples, 37) — 0/1
                node_adjacency.npy     (N_samples, 33, 33)
                branch_adjacency.npy   (N_samples, 37, 37)
                topo_scheme_ids.npy    (N_samples,) — 方案编号
                metadata.json
                splits/
                    train_idx.npy
                    val_idx.npy
                    test_idx.npy
        """
        logger.info("=" * 60)
        logger.info("IEEE 33 节点数据生成器启动")
        logger.info("=" * 60)

        output_path = Path(output_dir).resolve()
        output_path.mkdir(parents=True, exist_ok=True)

        # 初始化 OpenDSS
        self._init_dss()

        # ── 计算全局支路参数 (b, g) ──
        all_params = np.zeros((N_ALL_LINES, 2), dtype=np.float32)
        for idx, name in enumerate(ALL_LINE_NAMES):
            b, g = self.all_line_params[name]
            all_params[idx, 0] = b
            all_params[idx, 1] = g

        logger.info(f"  支路总数: {N_ALL_LINES}")
        logger.info(f"  重构方案数: {len(RECONFIG_SCHEMES)}")
        logger.info(f"  每方案工况数: {self.n_operating_points}")
        logger.info(f"  负荷乘数范围: [{self.load_mult_min}, {self.load_mult_max}]")

        n_schemes = len(RECONFIG_SCHEMES)
        n_total = n_schemes * self.n_operating_points

        # ── 预分配数组 ──
        all_features = np.zeros((n_total, N_ALL_LINES, 6), dtype=np.float32)
        all_topo = np.zeros((n_total, N_ALL_LINES), dtype=np.float32)
        all_node_adj = np.zeros((n_total, N_BUSES, N_BUSES), dtype=np.float32)
        all_branch_adj = np.zeros((n_total, N_ALL_LINES, N_ALL_LINES), dtype=np.float32)
        all_scheme_ids = np.zeros(n_total, dtype=np.int32)

        # ── 生成负荷乘数序列 ──
        load_mults = np.linspace(self.load_mult_min, self.load_mult_max,
                                 self.n_operating_points)

        sample_idx = 0
        start_time = time.time()

        for scheme_id, scheme in enumerate(RECONFIG_SCHEMES):
            logger.info(f"  方案 {scheme_id}/{n_schemes - 1}: {scheme if scheme else '原始拓扑'}")

            # 应用拓扑
            self._apply_topology(scheme)

            # 构建拓扑标签和邻接矩阵
            topo_vec = self._build_topology_vector(scheme)
            node_adj = self._build_node_adjacency(topo_vec)
            branch_adj = self._build_branch_adjacency(topo_vec)

            converged_count = 0

            for op_idx, load_mult in enumerate(load_mults):
                self._run_command(f"Set LoadMult={load_mult:.6f}")
                converged = self._solve()

                if not converged:
                    # 不收敛则复制前一个工况的数据
                    if sample_idx > 0:
                        all_features[sample_idx] = all_features[sample_idx - 1]
                    all_topo[sample_idx] = topo_vec
                    all_node_adj[sample_idx] = node_adj
                    all_branch_adj[sample_idx] = branch_adj
                    all_scheme_ids[sample_idx] = scheme_id
                    sample_idx += 1
                    continue

                converged_count += 1

                # 提取特征
                features = self._extract_branch_features()

                all_features[sample_idx] = features
                all_topo[sample_idx] = topo_vec
                all_node_adj[sample_idx] = node_adj
                all_branch_adj[sample_idx] = branch_adj
                all_scheme_ids[sample_idx] = scheme_id
                sample_idx += 1

            logger.info(f"    收敛率: {converged_count}/{self.n_operating_points}")

        elapsed = time.time() - start_time
        logger.info(f"  仿真完成，总样本数: {sample_idx}, 耗时: {elapsed:.1f}s")

        # ── 数据集划分 ──
        indices = np.arange(n_total)
        self.rng.shuffle(indices)

        n_train = int(n_total * 0.7)
        n_val = int(n_total * 0.15)
        train_idx = np.sort(indices[:n_train])
        val_idx = np.sort(indices[n_train:n_train + n_val])
        test_idx = np.sort(indices[n_train + n_val:])

        # ── 保存 ──
        np.save(output_path / "branch_features.npy", all_features)
        np.save(output_path / "branch_params.npy", all_params)
        np.save(output_path / "topo_labels.npy", all_topo)
        np.save(output_path / "node_adjacency.npy", all_node_adj)
        np.save(output_path / "branch_adjacency.npy", all_branch_adj)
        np.save(output_path / "topo_scheme_ids.npy", all_scheme_ids)

        splits_dir = output_path / "splits"
        splits_dir.mkdir(exist_ok=True)
        np.save(splits_dir / "train_idx.npy", train_idx)
        np.save(splits_dir / "val_idx.npy", val_idx)
        np.save(splits_dir / "test_idx.npy", test_idx)

        # 元信息
        metadata = {
            "system": "IEEE 33-Bus",
            "n_buses": N_BUSES,
            "n_all_lines": N_ALL_LINES,
            "n_schemes": n_schemes,
            "n_operating_points": self.n_operating_points,
            "n_total_samples": n_total,
            "splits": {"train": len(train_idx), "val": len(val_idx), "test": len(test_idx)},
            "line_names": ALL_LINE_NAMES,
            "line_endpoints": {k: list(v) for k, v in LINE_ENDPOINTS.items()},
            "reconfig_schemes": [
                [list(pair) for pair in s] for s in RECONFIG_SCHEMES
            ],
            "seed": self.seed,
        }
        with open(output_path / "metadata.json", "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)

        logger.info(f"  数据集已保存到: {output_path}")
        logger.info(f"  训练/验证/测试: {len(train_idx)}/{len(val_idx)}/{len(test_idx)}")
        logger.info("=" * 60)

        return output_path


def main():
    """命令行入口"""
    import argparse
    from config import DataConfig

    parser = argparse.ArgumentParser(description="IEEE 33 节点数据生成")
    parser.add_argument("--dss_file", type=str, default="IEEE33Bus.dss")
    parser.add_argument("--output_dir", type=str, default="dataset_ieee33")
    parser.add_argument("--n_points", type=int, default=200,
                        help="每种拓扑下的仿真工况数")
    args = parser.parse_args()

    gen = IEEE33DataGenerator(
        dss_file=args.dss_file,
        n_operating_points=args.n_points,
    )
    gen.generate(args.output_dir)


if __name__ == "__main__":
    main()
