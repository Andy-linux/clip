"""
Step 2 备选方案 F: 动态叙事流清洗器 (Adaptive Narrative Flow)
CPU 任务，秒级完成

算法核心: "动态叙事流" (Dynamic Narrative Flow)
解决痛点: 消除固定数量带来的"割裂感"，还原连贯的动作片段。

核心逻辑:
1. 核心问题重定义:
   - 放弃固定 K (如 50 张)，改为动态摘要。
   - 目标: 自动感知复杂度，简单图集少留，复杂图集多留。
   - 消除幻灯片感: 提取"动作片段"而非单帧。

2. 算法升级 (Auto-PELT):
   - 使用带惩罚项的线性分割 (PELT) 替代固定 K 聚类。
   - 使用"拐点法" (Elbow Method) 自动寻找最佳的 K 值 (天然长度)。
   - 自动平衡"精简度"和"信息完整度"。

3. 微观突发采样 (Micro-Burst Sampling):
   - 计算每个段落的"动作密度" (Action Density)。
   - 静态段落: 保留 1 张代表帧 (前戏)。
   - 高动杰段落: 触发 Burst 模式，保留 3-5 张连续帧 (高潮)。
   - 效果: 单图 -> 单图 -> 动图(3-5张) -> 单图，模拟阅读节奏。

依赖:
- ruptures: 用于变化点检测 (Change Point Detection)
- kneed: 用于拐点检测 (Elbow Method)
"""
import sys
from pathlib import Path
import shutil

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import torch
try:
    import ruptures as rpt
    from kneed import KneeLocator
except ImportError:
    print("❌ 缺少依赖库，请运行: pip install ruptures kneed")
    sys.exit(1)

from config import (
    TARGET_COUNT, VERBOSE,
    ADAPTIVE_MIN_K, ADAPTIVE_MAX_K, ADAPTIVE_BURST_RATIO, ADAPTIVE_STATIC_RATIO
)
from src.utils import (
    get_image_files,
    get_image_index,
    get_selected_output_folder,
    load_existing_vectors,
    load_existing_scores
)

class AdaptiveCleaner:
    """动态叙事流清洗器"""

    def __init__(
        self,
        min_k: int = ADAPTIVE_MIN_K,
        max_k: int = ADAPTIVE_MAX_K,
        burst_threshold_ratio: float = ADAPTIVE_BURST_RATIO,
        static_threshold_ratio: float = ADAPTIVE_STATIC_RATIO
    ):
        """
        初始化清洗器

        Args:
            min_k: 最小场景数探索下界 (默认 40)
            max_k: 最大场景数探索上界 (默认 150)
            burst_threshold_ratio: 触发 Burst 模式的密度倍率 (相对于全局平均)
            static_threshold_ratio: 判定为静态场景的密度倍率
        """
        self.min_k = min_k
        self.max_k = max_k
        self.burst_threshold_ratio = burst_threshold_ratio
        self.static_threshold_ratio = static_threshold_ratio

    def compute_action_density(self, segment_features: np.ndarray) -> float:
        """
        计算段落的动作密度：相邻帧差异的均值

        Args:
            segment_features: (N, D) 特征矩阵

        Returns:
            动作密度值
        """
        if len(segment_features) < 2:
            return 0.0

        # 计算相邻帧的欧氏距离
        # diffs[i] = ||v[i+1] - v[i]||
        diffs = np.linalg.norm(segment_features[1:] - segment_features[:-1], axis=1)
        return float(np.mean(diffs))

    def clean_folder(
        self,
        folder: Path,
        copy_files: bool = True,
        dry_run: bool = False
    ) -> dict:
        """
        清洗单个 Post 文件夹
        """
        print(f"\n🌊 [Adaptive] 动态叙事流清洗: {folder.name}")

        # 加载数据
        vectors = load_existing_vectors(folder)
        scores = load_existing_scores(folder)

        if not vectors:
            print("   ❌ 未找到向量文件，请先运行 step1_generator.py")
            return {"status": "error", "reason": "no_vectors"}

        # 获取图片列表并对齐数据
        image_files = get_image_files(folder)
        valid_files = []
        valid_vectors = []
        valid_scores = []

        for img_path in image_files:
            fname = img_path.name
            if fname in vectors:
                valid_files.append(img_path)
                valid_vectors.append(vectors[fname])
                # 如果没有评分，用默认值 0
                score = scores.get(fname, 0.0) if scores else 0.0
                valid_scores.append(score)

        n_valid = len(valid_files)
        print(f"   📸 有效图片: {n_valid} 张")

        if n_valid == 0:
            return {"status": "error", "reason": "no_valid_images"}

        # 策略升级: 如果图片少于等于 50 张，直接保留全部 (视为跳过)
        if n_valid <= 50:
            print(f"   ✅ 图片数量 ({n_valid}) <= 50，无需清洗，全部保留")

            # 即使跳过，如果是 dry_run 也要显示一下
            if dry_run:
                print("   ⚠️ 模拟运行，保留全部文件")

            # 如果需要复制文件 (非 dry_run)，则全部复制
            if copy_files and not dry_run:
                output_dir = get_selected_output_folder(folder)
                output_dir = output_dir.parent / f"{output_dir.name}_adaptive"
                output_dir.mkdir(parents=True, exist_ok=True)

                # 清空旧输出
                for old_file in output_dir.iterdir():
                    if old_file.is_file():
                        old_file.unlink()

                for src_path in valid_files:
                    dst_path = output_dir / src_path.name
                    shutil.copy2(src_path, dst_path)

                print(f"   ✅ 已复制到: {output_dir}")

            return {
                "status": "skip",
                "reason": "below_threshold",
                "original_count": n_valid,
                "selected_count": n_valid,
                "optimal_k": n_valid,
                "static_segments": 0,
                "burst_segments": 0
            }

        # 构建特征矩阵
        X = np.vstack(valid_vectors).astype(np.float32)

        # ========== 阶段 1: 自动决定最佳场景数 (Elbow Method) ==========
        print("   🔍 正在分析内容复杂度 (寻找天然拐点)...")

        # 限制 max_k 不能超过总帧数 (保护逻辑，防止 ruptures 报错)
        # 至少每个场景平均 1 张图 (极端情况)
        current_max_k = min(self.max_k, n_valid - 1)

        # 确保 min_k 有意义
        current_min_k = min(self.min_k, current_max_k - 1)
        if current_min_k < 2:
            current_min_k = 2

        optimal_k = 50  # 默认保底值 (如果分析失败)

        # 只有当图片数量足够支撑搜索时才进行
        if current_max_k > current_min_k + 5:
            k_values = list(range(current_min_k, current_max_k, 5))
            costs = []

            # 使用 KernelCPD 快速计算 Cost
            # kernel="linear" 对应线性惩罚，fit 耗时很短
            algo = rpt.KernelCPD(kernel="linear", min_size=1).fit(X)

            for k in k_values:
                try:
                    # 强制指定断点数量 k
                    bkps = algo.predict(n_bkps=k)
                    # 计算总 Cost (段内方差之和)
                    costs.append(algo.cost.sum_of_costs(bkps))
                except Exception:
                    break

            if not costs:
                print("   ⚠️ Cost 计算失败，使用保底值 50")
                optimal_k = 50
            else:
                # 寻找拐点 (Elbow Point)
                # 曲线通常是凸的 (convex) 且下降的 (decreasing)
                try:
                    kneedle = KneeLocator(
                        k_values[:len(costs)],
                        costs,
                        curve="convex",
                        direction="decreasing",
                        S=1.0  # 敏感度
                    )
                    if kneedle.elbow:
                        optimal_k = kneedle.elbow
                    else:
                        print("   ⚠️ 未找到明显拐点，使用保底值 50")
                        optimal_k = 50
                except Exception as e:
                    print(f"   ⚠️ 拐点检测出错 ({e})，使用保底值 50")
                    optimal_k = 50
        else:
            print(f"   ⚠️ 图片数量不足以支持 {self.min_k}-{self.max_k} 范围搜索，尝试使用 n_valid/2")
            optimal_k = max(2, n_valid // 2)

        print(f"   🧠 判定最佳场景分段数: {optimal_k}")

        # ========== 阶段 2: 获取最优分段 ==========
        # 获取 optimal_k 个断点
        # rpt 返回的是断点索引列表，例如 [10, 25, 50] (最后一个通常是 N)
        try:
            bkps = algo.predict(n_bkps=optimal_k)
        except:
            # 容错处理
            bkps = np.linspace(0, n_valid, optimal_k + 1, dtype=int)[1:].tolist()

        # ========== 阶段 3: 动作密度分析与 Burst 采样 ==========
        selected_indices = []

        # 预计算每段的密度
        segment_infos = []
        start_idx = 0

        all_densities = []

        for end_idx in bkps:
            # 确保索引不越界
            end_idx = min(end_idx, n_valid)
            if start_idx >= end_idx:
                continue

            seg_feats = X[start_idx:end_idx]
            density = self.compute_action_density(seg_feats)
            length = end_idx - start_idx

            all_densities.append(density)
            segment_infos.append({
                "start": start_idx,
                "end": end_idx,
                "length": length,
                "density": density
            })

            start_idx = end_idx

        global_mean_density = np.mean(all_densities) if all_densities else 0
        print(f"   📊 全局平均动作密度: {global_mean_density:.4f}")

        # 遍历每一段，决定保留策略
        burst_count = 0
        static_count = 0

        for info in segment_infos:
            start = info["start"]
            end = info["end"]
            length = info["length"]
            density = info["density"]

            # 获取该段内的评分
            seg_scores = valid_scores[start:end]

            # 策略 A: 静态场景 (密度低 或 长度极短) -> 选 1 张
            # 静态判断: 密度低于 0.8 倍均值
            is_static = density < global_mean_density * self.static_threshold_ratio
            is_short = length < 3

            if is_static or is_short:
                static_count += 1
                # 选美学分最高的一张
                best_local_idx = np.argmax(seg_scores)
                selected_indices.append(start + best_local_idx)

            # 策略 B: 动态场景 (密度高) -> Burst 模式 (选 3-5 张)
            else:
                burst_count += 1
                # 确定 Burst 大小
                burst_size = 3
                # 如果密度极高 (> 1.2倍)，增加到 5 张
                if density > global_mean_density * self.burst_threshold_ratio:
                    burst_size = 5

                # 不能超过段落长度
                burst_size = min(burst_size, length)

                # 在段落内寻找最高分的一张作为"锚点"
                best_local_idx = np.argmax(seg_scores)
                anchor_idx = start + best_local_idx

                # 以锚点为中心向两侧扩展
                # 比如 burst=3, anchor=10 -> [9, 10, 11]
                half = burst_size // 2

                # 计算理想的起始偏移
                local_start = best_local_idx - half

                # 边界修正
                if local_start < 0:
                    local_start = 0
                if local_start + burst_size > length:
                    local_start = length - burst_size

                # 生成连续索引
                for i in range(burst_size):
                    selected_indices.append(start + local_start + i)

        # ========== 强制保留策略 (首2尾1) ==========
        mandatory_indices = [0]
        if n_valid > 1:
            mandatory_indices.append(1)
        if n_valid > 2:
            mandatory_indices.append(n_valid - 1)

        selected_indices.extend(mandatory_indices)

        # 去重并排序
        selected_indices = sorted(list(set(selected_indices)))
        final_count = len(selected_indices)

        print(f"   🌊 结果统计: 静态段落 {static_count} 个, 突发段落 {burst_count} 个")
        print(f"   ✨ 最终输出: {final_count} 张 (原始 {n_valid} 张, 压缩率 {final_count/n_valid*100:.1f}%)")

        # 评分统计
        final_scores = [valid_scores[i] for i in selected_indices if i < len(valid_scores)]
        if final_scores:
            print(f"   📈 评分均值: {np.mean(final_scores):.2f}")

        # 获取选中的文件对象
        selected_files_list = [valid_files[i] for i in selected_indices]

        # 复制文件
        if copy_files and not dry_run:
            output_dir = get_selected_output_folder(folder)
            # 使用特定后缀区分算法
            output_dir = output_dir.parent / f"{output_dir.name}_adaptive"
            output_dir.mkdir(parents=True, exist_ok=True)

            # 清空旧输出
            for old_file in output_dir.iterdir():
                if old_file.is_file():
                    old_file.unlink()

            for src_path in selected_files_list:
                dst_path = output_dir / src_path.name
                shutil.copy2(src_path, dst_path)

            print(f"   ✅ 已复制到: {output_dir}")

        if dry_run:
            print("   ⚠️ 模拟运行，未复制文件")
            # 打印部分结果看看节奏感
            print("   🔍 采样节奏示例 (前20张):")
            for i, f in enumerate(selected_files_list[:20]):
                idx = selected_indices[i]
                # 判断是单张还是连拍 (检查前后索引是否连续)
                is_burst = False
                if i > 0 and selected_indices[i-1] == idx - 1:
                    is_burst = True
                elif i < len(selected_files_list) - 1 and selected_indices[i+1] == idx + 1:
                    is_burst = True

                mark = "⚡" if is_burst else "◦"
                print(f"      {mark} {f.name} (Idx: {idx})")

        return {
            "status": "success",
            "algorithm": "adaptive",
            "original_count": n_valid,
            "selected_count": final_count,
            "optimal_k": int(optimal_k),
            "static_segments": static_count,
            "burst_segments": burst_count
        }

def clean_single_folder(
    folder_path: str,
    dry_run: bool = False
) -> None:
    """入口函数"""
    folder = Path(folder_path)
    if not folder.exists() or not folder.is_dir():
        print(f"❌ 无效文件夹: {folder}")
        return

    cleaner = AdaptiveCleaner()
    cleaner.clean_folder(folder, dry_run=dry_run)

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="[Adaptive 动态叙事流] 智能图像精简",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("folder", help="Post 文件夹路径")
    parser.add_argument("--dry-run", action="store_true", help="模拟运行")

    args = parser.parse_args()

    clean_single_folder(args.folder, dry_run=args.dry_run)