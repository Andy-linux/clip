"""
Step 2: 聚类与清洗
CPU 任务，毫秒级完成

功能:
- 使用带时间约束的层次聚类对图片分组
- 在每个分组中选择美学评分最高的图片
- 支持多种备选策略（几何中心、时间中点）
- 输出精选图片到 selected 文件夹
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


class PostCleaner:
    """Post 清洗器"""
    
    def __init__(self, target_count: int = TARGET_COUNT):
        """
        初始化清洗器
        
        Args:
            target_count: 目标图片数量
        """
        self.target_count = target_count
    
    def clean_folder(
        self, 
        folder: Path, 
        copy_files: bool = True,
        dry_run: bool = False,
        selection_strategy: str = "score"
    ) -> dict:
        """
        清洗单个 Post 文件夹
        
        Args:
            folder: Post 文件夹路径
            copy_files: 是否复制选中的文件到输出文件夹
            dry_run: 仅模拟运行，不实际复制文件
            selection_strategy: 选择策略
                - "score": 美学评分最高（默认）
                - "centroid": 距离聚类中心最近
                - "middle": 时间中点
            
        Returns:
            处理结果字典
        """
        print(f"\n🧹 清洗: {folder.name}")
        
        # 加载数据
        vectors = load_existing_vectors(folder)
        scores = load_existing_scores(folder)
        
        if not vectors:
            print("   ❌ 未找到向量文件，请先运行 step1_generator.py")
            return {"status": "error", "reason": "no_vectors"}
        
        # 获取当前图片列表（决定情节顺序）
        image_files = get_image_files(folder)
        
        # 对齐数据：只处理同时有向量和评分的图片
        valid_files = []
        valid_vectors = []
        valid_scores = []
        
        for img_path in image_files:
            fname = img_path.name
            if fname in vectors and fname in scores:
                valid_files.append(img_path)
                valid_vectors.append(vectors[fname])
                valid_scores.append(scores[fname])
        
        n_valid = len(valid_files)
        print(f"   📸 有效图片: {n_valid} 张")
        
        if n_valid == 0:
            print("   ❌ 没有有效的图片数据")
            return {"status": "error", "reason": "no_valid_images"}
        
        if n_valid <= self.target_count:
            print(f"   ✅ 图片数量 ({n_valid}) <= 目标 ({self.target_count})，无需清洗")
            return {
                "status": "skip", 
                "reason": "below_target",
                "original_count": n_valid,
                "selected_count": n_valid
            }
        
        # 构建向量矩阵
        X = np.vstack(valid_vectors).astype(np.float32)
        
        # 带时间约束的层次聚类
        print(f"   📊 聚类到 {self.target_count} 个分组...")
        selected_indices = self._cluster_and_select(
            X, valid_scores, selection_strategy
        )
        
        # 获取选中的文件
        selected_files = [valid_files[i] for i in selected_indices]
        
        # 按序号排序恢复情节顺序
        selected_files.sort(key=get_image_index)
        
        print(f"   📋 选中 {len(selected_files)} 张图片")
        
        # 输出选中图片的评分统计
        selected_scores = [scores[f.name] for f in selected_files]
        print(f"   📈 评分范围: {min(selected_scores):.2f} ~ {max(selected_scores):.2f}, 均值: {np.mean(selected_scores):.2f}")
        
        # 复制文件到输出目录
        if copy_files and not dry_run:
            # 输出到独立路径，保持文件夹结构
            output_dir = get_selected_output_folder(folder)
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
                score = scores[f.name]
                print(f"      - {f.name} (评分: {score:.2f})")
            if len(selected_files) > 10:
                print(f"      ... 共 {len(selected_files)} 张")
        
        return {
            "status": "success",
            "original_count": n_valid,
            "selected_count": len(selected_files),
            "selected_files": [f.name for f in selected_files],
            "score_range": (min(selected_scores), max(selected_scores)),
            "score_mean": np.mean(selected_scores)
        }
    
    def _cluster_and_select(
        self, 
        X: np.ndarray, 
        scores: list,
        strategy: str = "score"
    ) -> list:
        """
        执行聚类并选择代表图片
        
        Args:
            X: 向量矩阵 (N, 768)
            scores: 美学评分列表
            strategy: 选择策略
            
        Returns:
            选中的图片索引列表
        """
        N = len(X)
        
        # 构建连接矩阵（只允许相邻图片合并）
        # 这是带时间约束的关键：第 i 张图只能和 i-1 或 i+1 合并
        connectivity = kneighbors_graph(
            np.array(range(N)).reshape(-1, 1),
            n_neighbors=min(2, N-1),  # 防止图片太少时报错
            mode='connectivity',
            include_self=False
        )
        
        # 执行层次聚类
        clustering = AgglomerativeClustering(
            n_clusters=self.target_count,
            connectivity=connectivity,
            linkage='ward'
        ).fit(X)
        
        labels = clustering.labels_
        
        # 每个聚类中选择一张代表图片
        selected_indices = []
        
        for cluster_id in range(self.target_count):
            # 找到属于该聚类的所有图片
            member_indices = np.where(labels == cluster_id)[0]
            
            if len(member_indices) == 0:
                continue
            
            # 根据策略选择
            if strategy == "score":
                # 策略 A: 美学评分最高
                best_idx = None
                best_score = -999.0
                
                for idx in member_indices:
                    if scores[idx] > best_score:
                        best_score = scores[idx]
                        best_idx = idx
                        
            elif strategy == "centroid":
                # 策略 B: 距离聚类中心最近
                member_vectors = X[member_indices]
                centroid = np.mean(member_vectors, axis=0)
                distances = np.linalg.norm(member_vectors - centroid, axis=1)
                best_idx = member_indices[np.argmin(distances)]
                
            elif strategy == "middle":
                # 策略 C: 时间中点（选中间位置的图）
                mid = len(member_indices) // 2
                best_idx = member_indices[mid]
                
            else:
                # 默认使用评分策略
                best_idx = member_indices[np.argmax([scores[i] for i in member_indices])]
            
            if best_idx is not None:
                selected_indices.append(best_idx)
        
        return selected_indices


def clean_single_folder(
    folder_path: str, 
    target: int = TARGET_COUNT,
    dry_run: bool = False,
    strategy: str = "score"
) -> None:
    """
    清洗单个文件夹的入口函数
    
    Args:
        folder_path: Post 文件夹路径
        target: 目标图片数量
        dry_run: 模拟运行
        strategy: 选择策略
    """
    folder = Path(folder_path)
    if not folder.exists():
        print(f"❌ 文件夹不存在: {folder}")
        return
    
    if not folder.is_dir():
        print(f"❌ 不是文件夹: {folder}")
        return
    
    cleaner = PostCleaner(target_count=target)
    result = cleaner.clean_folder(
        folder, 
        dry_run=dry_run,
        selection_strategy=strategy
    )
    
    print(f"\n处理结果: {result.get('status')}")
    if result.get('status') == 'success':
        print(f"  原始: {result.get('original_count')} 张")
        print(f"  精选: {result.get('selected_count')} 张")
        print(f"  压缩率: {result.get('selected_count') / result.get('original_count') * 100:.1f}%")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description="清洗 Post 图片",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python -m src.step2_cleaner "E:\\data\\post_001"
  python -m src.step2_cleaner "E:\\data\\post_001" -n 80
  python -m src.step2_cleaner "E:\\data\\post_001" --dry-run
  python -m src.step2_cleaner "E:\\data\\post_001" --strategy centroid

选择策略:
  score    - 选择美学评分最高的图片（默认，推荐）
  centroid - 选择距离聚类中心最近的图片
  middle   - 选择时间中点的图片
        """
    )
    parser.add_argument("folder", help="Post 文件夹路径")
    parser.add_argument("-n", "--target", type=int, default=TARGET_COUNT,
                        help=f"目标图片数量 (默认: {TARGET_COUNT})")
    parser.add_argument("--dry-run", action="store_true",
                        help="模拟运行，不复制文件")
    parser.add_argument("--strategy", "-s", 
                        choices=["score", "centroid", "middle"],
                        default="score",
                        help="选择策略 (默认: score)")
    
    args = parser.parse_args()
    
    clean_single_folder(
        args.folder, 
        target=args.target,
        dry_run=args.dry_run,
        strategy=args.strategy
    )
