"""
Step 2 备选方案 B: 两级采样清洗器 (Two-Stage Sampling)
CPU 任务，毫秒级完成

算法特点 (来自 Gemini 对话记录):
1. 宏观分段 (Macro-Segmentation): 使用带时间约束的层次聚类，识别 10-15 个"大场景"
2. 微观预算分配 (Micro-Budgeting): 根据每个场景的长度，动态分配图片配额
3. 时序分桶选优 (Temporal Bucket Selection): 在每个场景内按时间均匀分桶，每桶选美学最高的

优势:
- 模拟分镜逻辑，长情节保留更多细节，短情节快速带过
- 每个场景都有起承转合（开始 -> 中段 -> 结束）
- 解决了"50张精美PPT毫无关联"的割裂感问题

与其他方法的区别:
- step2_cleaner.py: 聚类到 N=50 个，每个类选 1 张
- step2_cleaner_kmeans.py: K-Means 全局聚类到 50 个
- 本脚本: 聚类到 10-15 个场景，每个场景选 3-8 张形成连环画

核心参数:
- n_scenes: 期望识别的主要场景数量 (建议 10-15)
- total_target: 最终总图数 (默认 50)
"""
import sys
from pathlib import Path
import shutil

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.neighbors import kneighbors_graph

from config import TARGET_COUNT, VERBOSE
from src.utils import (
    get_image_files,
    get_image_index,
    get_selected_output_folder,
    load_existing_vectors,
    load_existing_scores
)

# 默认场景数量
DEFAULT_N_SCENES = 12

class TwoStagePostCleaner:
    """两级采样清洗器"""
    
    def __init__(
        self, 
        total_target: int = TARGET_COUNT, 
        n_scenes: int = DEFAULT_N_SCENES
    ):
        """
        初始化清洗器
        
        Args:
            total_target: 最终想要保留的图片总数 (默认 50)
            n_scenes: 期望识别的主要场景数量 (建议 10-15)
                - 越小: 每个场景分到更多图，动作更细腻，但可能丢失微小过场
                - 越大: 保留的体位/场景越丰富，但动作可能变快
        """
        self.total_target = total_target
        self.n_scenes = n_scenes
    
    def clean_folder(
        self, 
        folder: Path, 
        copy_files: bool = True,
        dry_run: bool = False
    ) -> dict:
        """
        清洗单个 Post 文件夹
        
        Args:
            folder: Post 文件夹路径
            copy_files: 是否复制选中的文件到输出文件夹
            dry_run: 仅模拟运行，不实际复制文件
            
        Returns:
            处理结果字典
        """
        print(f"\n🧹 [Two-Stage] 清洗: {folder.name}")
        print(f"   🎬 场景数: {self.n_scenes}, 目标总图: {self.total_target}")
        
        # 加载数据
        vectors = load_existing_vectors(folder)
        scores = load_existing_scores(folder)
        
        if not vectors:
            print("   ❌ 未找到向量文件，请先运行 step1_generator.py")
            return {"status": "error", "reason": "no_vectors"}
        
        if not scores:
            print("   ⚠️ 未找到评分文件，将使用几何中心策略")
        
        # 获取当前图片列表（决定情节顺序）
        image_files = get_image_files(folder)
        
        # 对齐数据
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
        print(f"   📸 有效图片: {n_valid} 张")
        
        if n_valid == 0:
            print("   ❌ 没有有效的图片数据")
            return {"status": "error", "reason": "no_valid_images"}
        
        if n_valid <= self.total_target:
            print(f"   ✅ 图片数量 ({n_valid}) <= 目标 ({self.total_target})，无需清洗")
            return {
                "status": "skip", 
                "reason": "below_target",
                "original_count": n_valid,
                "selected_count": n_valid
            }
        
        # 构建向量矩阵
        X = np.vstack(valid_vectors).astype(np.float32)
        
        # 动态调整场景数（防止场景数大于图片数的情况）
        actual_n_scenes = min(self.n_scenes, n_valid // 3)  # 每个场景至少3张图
        actual_n_scenes = max(actual_n_scenes, 3)  # 至少3个场景
        
        if actual_n_scenes != self.n_scenes:
            print(f"   ⚠️ 自动调整场景数: {self.n_scenes} -> {actual_n_scenes}")
        
        # 两级采样
        print(f"   📊 第一阶段: 识别 {actual_n_scenes} 个主要场景...")
        selected_indices, stage_info = self._two_stage_select(
            X, valid_scores, actual_n_scenes
        )
        
        # 获取选中的文件
        selected_files = [valid_files[i] for i in selected_indices]
        
        # 按序号排序恢复情节顺序
        selected_files.sort(key=get_image_index)
        
        print(f"   📋 选中 {len(selected_files)} 张图片")
        
        # 输出选中图片的评分统计
        if scores:
            selected_scores = [scores.get(f.name, 0) for f in selected_files]
            print(f"   📈 评分范围: {min(selected_scores):.2f} ~ {max(selected_scores):.2f}, 均值: {np.mean(selected_scores):.2f}")
        
        # 复制文件到输出目录
        if copy_files and not dry_run:
            # 输出到独立路径，使用 _twostage 后缀区分
            output_dir = get_selected_output_folder(folder)
            output_dir = output_dir.parent / f"{output_dir.name}_twostage"
            output_dir.mkdir(parents=True, exist_ok=True)
            
            # 清空旧输出
            for old_file in output_dir.iterdir():
                if old_file.is_file():
                    old_file.unlink()
            
            for src_path in selected_files:
                dst_path = output_dir / src_path.name
                shutil.copy2(src_path, dst_path)
            
            print(f"   ✅ 已复制到: {output_dir}")
        
        if dry_run:
            print("   ⚠️ 模拟运行模式，未实际复制文件")
            print("   选中的文件 (前10张):")
            for f in selected_files[:10]:
                score = scores.get(f.name, 0) if scores else 0
                print(f"      - {f.name} (评分: {score:.2f})")
            if len(selected_files) > 10:
                print(f"      ... 共 {len(selected_files)} 张")
        
        return {
            "status": "success",
            "algorithm": "two_stage_sampling",
            "original_count": n_valid,
            "selected_count": len(selected_files),
            "n_scenes": actual_n_scenes,
            "scene_quotas": stage_info['quotas'],
            "selected_files": [f.name for f in selected_files],
            "score_range": (min(selected_scores), max(selected_scores)) if scores else None,
            "score_mean": np.mean(selected_scores) if scores else None
        }
    
    def _two_stage_select(
        self, 
        X: np.ndarray, 
        scores: list,
        n_scenes: int
    ) -> tuple:
        """
        两级采样选择
        
        Args:
            X: 向量矩阵 (N, 768)
            scores: 美学评分列表
            n_scenes: 场景数量
            
        Returns:
            (选中的图片索引列表, 阶段信息字典)
        """
        N = len(X)
        
        # ========== 第一阶段：宏观场景聚类 ==========
        # 使用带时间约束的层次聚类，只允许相邻图片合并
        connectivity = kneighbors_graph(
            np.array(range(N)).reshape(-1, 1),
            n_neighbors=min(2, N - 1),
            mode='connectivity',
            include_self=False
        )
        
        clustering = AgglomerativeClustering(
            n_clusters=n_scenes,
            connectivity=connectivity,
            linkage='ward'
        ).fit(X)
        
        labels = clustering.labels_
        
        # 计算每个场景的图片数量
        scene_counts = np.bincount(labels, minlength=n_scenes)
        print(f"   📊 场景分布: {scene_counts.tolist()}")
        
        # ========== 第二阶段：动态配额分配 ==========
        # 根据场景长度按比例分配配额
        raw_quotas = (scene_counts / N * self.total_target)
        final_quotas = np.round(raw_quotas).astype(int)
        
        # 修正逻辑：
        # 1. 任何场景至少保留 2 张 (保证有起止)
        final_quotas = np.maximum(final_quotas, 2)
        
        # 2. 配额不能超过该场景原本的图片数
        final_quotas = np.minimum(final_quotas, scene_counts)
        
        # 3. 归一化总数到 total_target
        current_sum = int(np.sum(final_quotas))
        
        # 如果超过目标，从配额最多的场景减
        while current_sum > self.total_target:
            idx = int(np.argmax(final_quotas))
            if final_quotas[idx] > 2:
                final_quotas[idx] -= 1
                current_sum -= 1
            else:
                break
        
        # 如果不足目标，加给图片最多的场景
        while current_sum < self.total_target:
            idx = int(np.argmax(scene_counts))
            if final_quotas[idx] < scene_counts[idx]:
                final_quotas[idx] += 1
                current_sum += 1
            else:
                break
        
        print(f"   📊 配额分配: {final_quotas.tolist()}")
        
        # ========== 第三阶段：桶内时序优选 ==========
        selected_indices = []
        
        for scene_id in range(n_scenes):
            quota = int(final_quotas[scene_id])
            if quota <= 0:
                continue
            
            # 找到属于该场景的所有图片索引
            scene_indices = np.where(labels == scene_id)[0]
            scene_indices.sort()  # 确保时间顺序
            
            if len(scene_indices) == 0:
                continue
            
            # 将场景切分成 quota 个时间段 (Buckets)
            # 例如：场景有100张图，配额5张 -> 每段20张
            buckets = np.array_split(scene_indices, quota)
            
            for bucket in buckets:
                if len(bucket) == 0:
                    continue
                
                # 在每个时间段内，选美学分最高的
                best_score = -1.0
                best_idx = bucket[0]
                
                for idx in bucket:
                    if scores[idx] > best_score:
                        best_score = scores[idx]
                        best_idx = idx
                
                selected_indices.append(best_idx)
        
        # 去重
        selected_indices = list(set(selected_indices))
        
        stage_info = {
            'n_scenes': n_scenes,
            'scene_counts': scene_counts.tolist(),
            'quotas': final_quotas.tolist()
        }
        
        return selected_indices, stage_info

def clean_single_folder(
    folder_path: str, 
    target: int = TARGET_COUNT,
    n_scenes: int = DEFAULT_N_SCENES,
    dry_run: bool = False
) -> None:
    """
    清洗单个文件夹的入口函数
    
    Args:
        folder_path: Post 文件夹路径
        target: 目标图片数量
        n_scenes: 场景数量
        dry_run: 模拟运行
    """
    folder = Path(folder_path)
    if not folder.exists():
        print(f"❌ 文件夹不存在: {folder}")
        return
    
    if not folder.is_dir():
        print(f"❌ 不是文件夹: {folder}")
        return
    
    cleaner = TwoStagePostCleaner(
        total_target=target,
        n_scenes=n_scenes
    )
    result = cleaner.clean_folder(folder, dry_run=dry_run)
    
    print(f"\n处理结果: {result.get('status')}")
    if result.get('status') == 'success':
        print(f"  算法: Two-Stage Sampling (两级采样)")
        print(f"  场景数: {result.get('n_scenes')}")
        print(f"  配额分配: {result.get('scene_quotas')}")
        print(f"  原始: {result.get('original_count')} 张")
        print(f"  精选: {result.get('selected_count')} 张")
        print(f"  压缩率: {result.get('selected_count') / result.get('original_count') * 100:.1f}%")

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description="[Two-Stage Sampling] 清洗 Post 图片",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python -m src.step2_cleaner_twostage "E:\\data\\post_001"
  python -m src.step2_cleaner_twostage "E:\\data\\post_001" -n 80
  python -m src.step2_cleaner_twostage "E:\\data\\post_001" --scenes 15
  python -m src.step2_cleaner_twostage "E:\\data\\post_001" --dry-run

场景数调节指南:
  8-10:  较少场景，每个场景有更多细节，适合简单叙事
  12:    推荐默认值，大多数图集的标准叙事节奏
  15-20: 较多场景，保留更多体位/情节变化

算法说明 (来自 Gemini 对话):
  1. 宏观分段: 用层次聚类识别 10-15 个"大场景"（而非 50 个碎片）
  2. 动态配额: 长场景分更多配额，短场景分更少
  3. 时序分桶: 每个场景内按时间均匀切段，每段选美学最高的
  
  效果: 从"一堆乱序美图"变成"一本有叙事流的漫画"
        """
    )
    parser.add_argument("folder", help="Post 文件夹路径")
    parser.add_argument("-n", "--target", type=int, default=TARGET_COUNT,
                        help=f"目标图片数量 (默认: {TARGET_COUNT})")
    parser.add_argument("-s", "--scenes", type=int, default=DEFAULT_N_SCENES,
                        help=f"场景数量 (默认: {DEFAULT_N_SCENES})")
    parser.add_argument("--dry-run", action="store_true",
                        help="模拟运行，不复制文件")
    
    args = parser.parse_args()
    
    clean_single_folder(
        args.folder, 
        target=args.target,
        n_scenes=args.scenes,
        dry_run=args.dry_run
    )
