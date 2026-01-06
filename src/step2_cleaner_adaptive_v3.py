"""
Step 2 备选方案 V3: 三档密度感知叙事流清洗器 (Adaptive V3: Three-Tier Density)
CPU 任务，秒级完成


核心逻辑:
1. 第一层漏斗: 局部顺序清洗 (Sequential Local Cleaning)
   - 解决"红框冗余": 强制合并相邻的高相似度图片 (>0.94)。
   - 策略: 在相似组中只保留美学评分最高的一张。
   - 目的: 剔除 AI 生成的同构废片，净化数据流。

2. 第二层漏斗: 全局动态分割 (Adaptive Global Segmentation)
   - 算法: Auto-PELT (带惩罚线性分割) + Elbow Method (拐点法)。
   - 逻辑: 在净化后的数据上寻找最佳切分点 K。
   - 目的: 自动感知剧情复杂度，确定天然篇幅。

3. 最终采样: 三档密度感知回填 (Three-Tier Density-Aware Burst)
   - 计算每个段落的"动作密度"。
   - 静态段落 (< 0.8x): 保留 1 张代表帧。
   - 中等动态 (0.8x ~ 1.3x): 保留 2 张连续帧。
   - 高动态 (> 1.3x): 触发 Burst 模式，保留 4 张连续帧。
   - 效果: 动静结合，还原阅读节奏。

4. 强制保留策略:
   - 原始序列的前2张和最后1张始终出现在最终结果的首尾位置。

依赖:
- ruptures: 用于变化点检测 (Change Point Detection)
- kneed: 用于拐点检测 (Elbow Method)
"""
import sys
from pathlib import Path
import shutil
import os

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
try:
    import ruptures as rpt
    from kneed import KneeLocator
except ImportError:
    print("❌ 缺少依赖库，请运行: pip install ruptures kneed")
    sys.exit(1)

from config import (
    TARGET_COUNT, VERBOSE,
    ADAPTIVE_MIN_K, ADAPTIVE_MAX_K,
    ADAPTIVE_V3_DEDUP_THRESHOLD, ADAPTIVE_V3_STATIC_RATIO, ADAPTIVE_V3_BURST_RATIO
)
from src.utils import (
    get_image_files,
    get_image_index,
    get_selected_output_folder,
    load_existing_vectors,
    load_existing_scores
)


class AdaptiveV3Cleaner:
    """三档密度感知叙事流清洗器（V3）"""

    def __init__(
        self,
        min_k: int = ADAPTIVE_MIN_K,
        max_k: int = ADAPTIVE_MAX_K,
        dedup_threshold: float = ADAPTIVE_V3_DEDUP_THRESHOLD,  # 红框清洗阈值
        static_threshold_ratio: float = ADAPTIVE_V3_STATIC_RATIO,  # 静态场景阈值 (< 0.8)
        burst_threshold_ratio: float = ADAPTIVE_V3_BURST_RATIO  # 高动态阈值 (> 1.3)
    ):
        """
        初始化清洗器

        Args:
            min_k: 最小场景数探索下界
            max_k: 最大场景数探索上界
            dedup_threshold: 红框清洗的相似度阈值 (默认 0.94)
            static_threshold_ratio: 静态场景判定阈值 (默认 0.8，低于此值保留1张)
            burst_threshold_ratio: 高动态场景判定阈值 (默认 1.3，高于此值保留4张)
        """
        self.min_k = min_k
        self.max_k = max_k
        self.dedup_threshold = dedup_threshold
        self.burst_threshold_ratio = burst_threshold_ratio
        self.static_threshold_ratio = static_threshold_ratio
        self.batch_mode = os.environ.get('BATCH_MODE') == '1'  # 批量模式标志
    
    def _log(self, msg: str, level: str = "info"):
        """条件输出日志，在批量模式下不输出"""
        if not self.batch_mode:
            print(msg)

    def sequential_deduplicate(
        self,
        features: np.ndarray,
        scores: list
    ) -> list:
        """
        第一层漏斗：局部顺序清洗 (解决红框问题)
        只比较相邻帧，保留连续高相似组中评分最好的一张。

        Args:
            features: (N, D) 归一化特征矩阵
            scores: (N,) 美学评分列表

        Returns:
            保留的图片索引列表 (indices)
        """
        n = len(features)
        if n == 0:
            return []

        keep_indices = []
        # 当前的"红框"缓冲区，存储索引
        buffer = [0]

        for i in range(1, n):
            # 计算当前帧与缓冲区第一帧的相似度
            # 归一化向量的点积即为余弦相似度
            # buffer[0] 是这一组的"基准帧"
            sim = np.dot(features[i], features[buffer[0]])

            if sim >= self.dedup_threshold:
                # 相似度极高，视为同构变体，加入红框缓冲区
                buffer.append(i)
            else:
                # 相似度下降，说明剧情推进了。结算上一个红框。
                # 策略：在缓冲区里选美学分最高的一张
                best_in_buffer = -1
                best_score = -999.0

                for idx in buffer:
                    if scores[idx] > best_score:
                        best_score = scores[idx]
                        best_in_buffer = idx

                keep_indices.append(best_in_buffer)

                # 开启新的红框
                buffer = [i]

        # 结算最后一个缓冲区
        if buffer:
            best_in_buffer = -1
            best_score = -999.0
            for idx in buffer:
                if scores[idx] > best_score:
                    best_score = scores[idx]
                    best_in_buffer = idx
            keep_indices.append(best_in_buffer)

        return keep_indices

    def compute_action_density(self, segment_features: np.ndarray) -> float:
        """计算段落的动作密度"""
        if len(segment_features) < 2:
            return 0.0
        diffs = np.linalg.norm(segment_features[1:] - segment_features[:-1], axis=1)
        return float(np.mean(diffs))

    def clean_folder(
        self,
        folder: Path,
        copy_files: bool = True,
        dry_run: bool = False
    ) -> dict:
        """清洗单个 Post 文件夹"""
        print(f"\n🌊 [Adaptive V3] 三档密度感知叙事流: {folder.name}")

        # 1. 加载数据
        vectors = load_existing_vectors(folder)
        scores = load_existing_scores(folder)

        if not vectors:
            print("   ❌ 未找到向量文件")
            return {"status": "error", "reason": "no_vectors"}

        # 2. 对齐数据
        image_files = get_image_files(folder)
        valid_files = []
        valid_vectors = []
        valid_scores = []

        for img_path in image_files:
            fname = img_path.name
            if fname in vectors:
                valid_files.append(img_path)
                valid_vectors.append(vectors[fname])
                valid_scores.append(scores.get(fname, 0.0) if scores else 0.0)

        n_valid = len(valid_files)
        self._log(f"   💸 原始有效嚾片: {n_valid} 张")

        if n_valid == 0:
            return {"status": "error", "reason": "no_valid_images"}

        # 策略: 如果图片少于等于 50 张，直接保留全部
        if n_valid <= 50:
            self._log(f"   ✅ 嚾片数量 ({n_valid}) <= 50，跳过清洗，直接复制")
            # 复制逻辑
            if copy_files and not dry_run:
                self._copy_files(folder, valid_files)
            return {
                "status": "skip",
                "reason": "below_threshold",
                "original_count": n_valid,
                "selected_count": n_valid
            }

        # 构建特征矩阵 (已归一化)
        X = np.vstack(valid_vectors).astype(np.float32)

        # ========== 3. 第一层漏斗：红框清洗 (Sequential Dedup) ==========
        self._log(f"   🧹 [Layer 1] 执行局部变体清洗 (阈值 {self.dedup_threshold})...")
        clean_indices = self.sequential_deduplicate(X, valid_scores)

        n_clean = len(clean_indices)
        self._log(f"   ✨ 清洗后: {n_valid} -> {n_clean} 张有效关键帧")

        if n_clean <= 20:
            print("   ⚠️ 清洗后数量过少，直接返回清洗结果")
            selected_final_indices = clean_indices
        else:
            # 准备第二层数据
            clean_X = X[clean_indices]
            # clean_scores = [valid_scores[i] for i in clean_indices] # 暂时没用到

            # ========== 4. 第二层漏斗：全局动态分割 (Auto-PELT) ==========
            print("   🔍 [Layer 2] 自动场景分割 (Auto-PELT + Elbow)...")

            # 动态调整搜索范围
            current_max_k = min(self.max_k, n_clean - 1)
            current_min_k = min(self.min_k, current_max_k - 1)
            if current_min_k < 2: current_min_k = 2

            optimal_k = 50 # 默认值

            # 只有当图片足够多时才搜索
            if current_max_k > current_min_k + 5:
                k_values = list(range(current_min_k, current_max_k, 5))
                costs = []
                algo = rpt.KernelCPD(kernel="linear", min_size=1).fit(clean_X)

                for k in k_values:
                    try:
                        bkps = algo.predict(n_bkps=k)
                        costs.append(algo.cost.sum_of_costs(bkps))
                    except: break

                # 寻找拐点
                if costs:
                    try:
                        kneedle = KneeLocator(k_values[:len(costs)], costs, curve="convex", direction="decreasing", S=1.0)
                        if kneedle.elbow:
                            optimal_k = int(kneedle.elbow)
                    except: pass
            else:
                optimal_k = max(2, n_clean // 2)
                algo = rpt.KernelCPD(kernel="linear", min_size=1).fit(clean_X)

            self._log(f"   🧠 判定最佳场景分段数: {optimal_k}")

            # 获取分段
            try:
                final_bkps = algo.predict(n_bkps=optimal_k)
            except:
                final_bkps = np.linspace(0, n_clean, optimal_k + 1, dtype=int)[1:].tolist()

            # ========== 5. 第三步：密度感知回填 (Burst Sampling) ==========
            selected_final_indices = []
            start = 0

            # 预计算密度
            segment_densities = []
            segments = []
            for end in final_bkps:
                # 越界保护
                end = min(end, n_clean)
                if start >= end: continue

                seg_feats = clean_X[start:end]
                density = self.compute_action_density(seg_feats)
                segment_densities.append(density)
                segments.append((start, end))
                start = end

            global_mean_density = np.mean(segment_densities) if segment_densities else 0
            self._log(f"   📋 全局平均动作密度: {global_mean_density:.4f}")

            burst_count = 0

            for i, (start, end) in enumerate(segments):
                length = end - start
                density = segment_densities[i]

                # 映射回原始索引
                # clean_indices[start:end] 这一段在原始序列中的真实索引
                original_indices_segment = clean_indices[start:end]
                # 获取该段的美学评分
                seg_scores = [valid_scores[idx] for idx in original_indices_segment]

                # 策略判定：三档分级 V3
                if length <= 1:
                    # 只有一张，必须保留
                    selected_final_indices.extend(original_indices_segment)
                elif density < global_mean_density * self.static_threshold_ratio:
                    # === 极低动态 (Static Mode) ===
                    # 选美学分最高的一张
                    best_local_idx = np.argmax(seg_scores)
                    selected_final_indices.append(original_indices_segment[best_local_idx])
                elif density > global_mean_density * self.burst_threshold_ratio:
                    # === 高动态 (Burst Mode) ===
                    burst_count += 1
                    count = min(4, length)  # 最多4张
                    # 均匀采样
                    local_idx = np.linspace(0, length-1, count, dtype=int)
                    selected_final_indices.extend([original_indices_segment[j] for j in local_idx])
                else:
                    # === 中等动态 (Normal Mode) ===
                    # 保留2张
                    count = min(2, length)
                    local_idx = np.linspace(0, length-1, count, dtype=int)
                    selected_final_indices.extend([original_indices_segment[j] for j in local_idx])

            self._log(f"   ⚡ 触发 Burst 模式段落: {burst_count} 个")

        # ========== 6. 强制保留策略 (首2尾1) ==========
        # 确保原始序列的前2张和最后1张在最终结果中也位于首尾
        # 去重并排序（不含强制保留的）
        selected_final_indices = sorted(list(set(selected_final_indices)))
        
        # 添加原始序列的首2尾1（如果还不在列表中）
        mandatory_first = []
        if n_valid >= 1 and 0 not in selected_final_indices:
            mandatory_first.append(0)
        if n_valid >= 2 and 1 not in selected_final_indices:
            mandatory_first.append(1)
        
        mandatory_last = []
        if n_valid >= 3 and (n_valid - 1) not in selected_final_indices:
            mandatory_last.append(n_valid - 1)
        
        # 重新组合：强制前2 + 中间选中的 + 强制后1
        # 过滤掉中间部分已经包含的首尾索引
        middle_indices = [idx for idx in selected_final_indices if idx not in [0, 1, n_valid - 1]]
        
        # 最终列表：首2 + 中间 + 尾1
        final_list = []
        if 0 in selected_final_indices or n_valid >= 1:
            final_list.append(0)
        if 1 in selected_final_indices or n_valid >= 2:
            if 1 not in final_list:  # 避免重复
                final_list.append(1)
        
        final_list.extend(middle_indices)
        
        if n_valid - 1 in selected_final_indices or n_valid >= 3:
            if n_valid - 1 not in final_list:  # 避免重复
                final_list.append(n_valid - 1)
        
        selected_final_indices = final_list
        final_count = len(selected_final_indices)

        self._log(f"   ✨ 最终输出: {final_count} 张 (原始 {n_valid} 张, 压缩率 {final_count/n_valid*100:.1f}%)")

        # 复制文件
        selected_files_list = [valid_files[i] for i in selected_final_indices]
        if copy_files and not dry_run:
            self._copy_files(folder, selected_files_list)

        if dry_run:
            print("   ⚠️ 模拟运行，未复制文件")
            print(f"   🔍 完整采样结果 ({final_count} 张):")
            for i, f in enumerate(selected_files_list, 1):
                idx = selected_final_indices[i-1]  # 原始序列中的索引
                score = valid_scores[idx]
                print(f"      {i:3d}. [{idx:3d}] {f.name} (score: {score:.3f})")
            if final_count > 20:
                print(f"   ℹ️  提示: 共 {final_count} 张图片，建议输出到文件查看完整列表")

        return {
            "status": "success",
            "algorithm": "adaptive_v3",
            "original_count": n_valid,
            "cleaned_count": n_clean,
            "selected_count": final_count,
            "optimal_k": int(optimal_k) if 'optimal_k' in locals() else n_clean
        }

    def _copy_files(self, folder, files, suffix=None):
        """辅助函数：复制文件（输出文件夹只用post_id命名）"""
        output_dir = get_selected_output_folder(folder)
        # 不再添加算法后缀，直接使用post_id
        output_dir.mkdir(parents=True, exist_ok=True)

        # 清空输出目录中的旧文件
        for old_file in output_dir.iterdir():
            if old_file.is_file(): 
                old_file.unlink()

        # 复制选中的文件
        for src in files:
            # src 是原始数据目录中的文件路径（来自 folder，即 DATA_ROOT）
            # 确保源文件存在
            if not src.exists():
                self._log(f"   ⚠️ 源文件不存在，跳过: {src}")
                continue
            try:
                shutil.copy2(src, output_dir / src.name)
            except Exception as e:
                self._log(f"   ❌ 复制文件失败: {src.name} - {e}")
                
        self._log(f"   ✅ 已复制到: {output_dir}")


def clean_single_folder(folder_path: str, dry_run: bool = False) -> None:
    """入口函数"""
    folder = Path(folder_path)
    if not folder.exists():
        print(f"❌ 无效文件夹: {folder}")
        return
    cleaner = AdaptiveV3Cleaner()
    cleaner.clean_folder(folder, dry_run=dry_run)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="[Adaptive V3] 三档密度感知叙事流清洗")
    parser.add_argument("folder", help="Post 文件夹路径")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    clean_single_folder(args.folder, dry_run=args.dry_run)
