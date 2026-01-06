"""
Step 2 备选方案 B: 镜头感知清洗器 (Shot-Aware Cleaner)
CPU 任务，毫秒级完成

算法特点:
- 基于相邻相似度检测镜头边界（Shot Boundary Detection）
- 使用非线性配额分配（平方根加权），保护短特写和转场
- 在每个镜头内按时间分桶，选择美学最高的图片

优势:
- 能识别和保留特写、转场等短镜头（不会被长镜头"吃掉"）
- 时间轴连贯性好，每个镜头都有完整的起承转合
- 自适应切分，不需要预设场景数量

劣势:
- 对 cut_threshold 参数敏感，需要针对数据调优
- 如果 AI 生成图变化很均匀，可能切分过多

与其他方法的区别:
- step2_cleaner.py: 带时间约束的层次聚类，强制聚类到 N 个
- step2_cleaner_kmeans.py: 全局 K-Means，忽略时间维度
- 本脚本: 基于相似度突变检测镜头边界，然后分配配额

核心参数:
- cut_threshold: 判定切镜的阈值 (0.80 - 0.90)
  - 0.90: 极度敏感，稍微动一下就算新镜头
  - 0.85: 推荐值，平衡镜头推拉和大幅动作
  - 0.80: 较迟钝，只有大动作才算新镜头
"""
import sys
from pathlib import Path
import shutil

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from config import TARGET_COUNT, VERBOSE
from src.utils import (
    get_image_files,
    get_image_index,
    get_selected_output_folder,
    load_existing_vectors,
    load_existing_scores
)


# 默认切镜阈值
DEFAULT_CUT_THRESHOLD = 0.85


class ShotAwarePostCleaner:
    """镜头感知清洗器"""
    
    def __init__(
        self, 
        target_count: int = TARGET_COUNT, 
        cut_threshold: float = DEFAULT_CUT_THRESHOLD
    ):
        """
        初始化清洗器
        
        Args:
            target_count: 目标图片数量
            cut_threshold: 判定切镜的相似度阈值
                - 低于此值认为发生了镜头切换
                - 推荐值: 0.85 (CLIP ViT-L/14 的经验值)
        """
        self.target_count = target_count
        self.cut_threshold = cut_threshold
    
    def clean_folder(
        self, 
        folder: Path, 
        copy_files: bool = True,
        dry_run: bool = False,
        debug_mode: bool = False
    ) -> dict:
        """
        清洗单个 Post 文件夹
        
        Args:
            folder: Post 文件夹路径
            copy_files: 是否复制选中的文件到输出文件夹
            dry_run: 仅模拟运行，不实际复制文件
            debug_mode: 调试模式，打印镜头切分信息
            
        Returns:
            处理结果字典
        """
        print(f"\n🧹 [Shot-Aware] 清洗: {folder.name}")
        print(f"   🎬 切镜阈值: {self.cut_threshold}")
        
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
        
        # 镜头检测与选择
        print(f"   📊 检测镜头边界...")
        selected_indices, shot_info = self._shot_detect_and_select(
            X, valid_scores, valid_files, debug_mode
        )
        
        # 获取选中的文件
        selected_files = [valid_files[i] for i in selected_indices]
        
        # 按序号排序恢复情节顺序
        selected_files.sort(key=get_image_index)
        
        print(f"   📋 选中 {len(selected_files)} 张图片")
        print(f"   🎞️ 检测到 {shot_info['n_shots']} 个镜头")
        
        # 输出选中图片的评分统计
        if scores:
            selected_scores = [scores.get(f.name, 0) for f in selected_files]
            print(f"   📈 评分范围: {min(selected_scores):.2f} ~ {max(selected_scores):.2f}, 均值: {np.mean(selected_scores):.2f}")
        
        # 复制文件到输出目录
        if copy_files and not dry_run:
            # 输出到独立路径，使用 _shot 后缀区分
            output_dir = get_selected_output_folder(folder)
            output_dir = output_dir.parent / f"{output_dir.name}_shot"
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
            "algorithm": "shot_aware",
            "original_count": n_valid,
            "selected_count": len(selected_files),
            "n_shots": shot_info['n_shots'],
            "cut_threshold": self.cut_threshold,
            "selected_files": [f.name for f in selected_files],
            "score_range": (min(selected_scores), max(selected_scores)) if scores else None,
            "score_mean": np.mean(selected_scores) if scores else None
        }
    
    def _shot_detect_and_select(
        self, 
        X: np.ndarray, 
        scores: list,
        valid_files: list,
        debug_mode: bool = False
    ) -> tuple:
        """
        镜头检测与选择
        
        Args:
            X: 向量矩阵 (N, 768)
            scores: 美学评分列表
            valid_files: 有效文件列表
            debug_mode: 调试模式
            
        Returns:
            (选中的图片索引列表, 镜头信息字典)
        """
        N = len(X)
        
        # 1. 计算相邻帧的相似度
        # sims[i] 代表 X[i] 和 X[i+1] 的相似度
        sims = np.diag(cosine_similarity(X[:-1], X[1:]))
        
        if debug_mode:
            print(f"\n   --- 相似度统计 ---")
            print(f"   平均相似度: {np.mean(sims):.4f}")
            print(f"   中位数: {np.median(sims):.4f}")
            print(f"   最低相似度: {np.min(sims):.4f}")
            print(f"\n   --- 疑似切镜点 (Sim < {self.cut_threshold}) ---")
            for i, s in enumerate(sims):
                if s < self.cut_threshold:
                    print(f"   Index {i} -> {i+1}: Sim = {s:.4f} | {valid_files[i].name} vs {valid_files[i+1].name}")
        
        # 2. 基于阈值检测镜头边界
        shots = []  # 存储结构: [(start_idx, end_idx), ...]
        current_start = 0
        
        for i, sim in enumerate(sims):
            if sim < self.cut_threshold:
                # 相似度低于阈值，切断
                shots.append((current_start, i))  # 当前片段 [start, i]
                current_start = i + 1
        
        # 添加最后一个镜头
        shots.append((current_start, N - 1))
        
        n_shots = len(shots)
        print(f"   🎬 检测到 {n_shots} 个镜头片段")
        
        # 3. 计算每个镜头的长度
        shot_lengths = np.array([end - start + 1 for start, end in shots])
        
        # 4. 非线性配额分配（平方根加权）
        # 使用平方根削弱长镜头的统治力，保护短镜头
        weights = np.sqrt(shot_lengths)
        
        # 初步分配
        raw_quotas = weights / np.sum(weights) * self.target_count
        final_quotas = np.round(raw_quotas).astype(int)
        
        # 修正逻辑：
        # A. 任何镜头至少保留1张
        final_quotas = np.maximum(final_quotas, 1)
        
        # B. 配额不能超过该镜头原本的图片数
        final_quotas = np.minimum(final_quotas, shot_lengths)
        
        # C. 归一化总数到 target_count
        current_sum = int(np.sum(final_quotas))
        
        # 如果超过目标，减去配额最多的镜头
        while current_sum > self.target_count:
            idx = int(np.argmax(final_quotas))
            if final_quotas[idx] > 1:
                final_quotas[idx] -= 1
                current_sum -= 1
            else:
                break
        
        # 如果不足目标，加给最长的镜头
        while current_sum < self.target_count:
            idx = int(np.argmax(shot_lengths))
            if final_quotas[idx] < shot_lengths[idx]:
                final_quotas[idx] += 1
                current_sum += 1
            else:
                break
        
        if debug_mode:
            print(f"\n   --- 配额分配 ---")
            for i, (start, end) in enumerate(shots):
                print(f"   Shot {i}: [{start}-{end}] 长度={shot_lengths[i]}, 配额={final_quotas[i]}")
        
        # 5. 镜头内采样
        selected_indices = []
        
        for i, (start, end) in enumerate(shots):
            quota = int(final_quotas[i])
            if quota <= 0:
                continue
            
            # 该镜头内的所有图片索引
            shot_indices = np.arange(start, end + 1)
            
            if quota == 1:
                # 只有1张配额，选美学分最高的
                best_score = -1
                best_idx = shot_indices[0]
                for idx in shot_indices:
                    if scores[idx] > best_score:
                        best_score = scores[idx]
                        best_idx = idx
                selected_indices.append(best_idx)
            else:
                # 多张配额，按时间切桶
                buckets = np.array_split(shot_indices, quota)
                for bucket in buckets:
                    if len(bucket) == 0:
                        continue
                    
                    # 在每个时间段内选分最高的
                    best_score = -1
                    best_idx = bucket[0]
                    for idx in bucket:
                        if scores[idx] > best_score:
                            best_score = scores[idx]
                            best_idx = idx
                    selected_indices.append(best_idx)
        
        # 去重（理论上不会重复，但保险起见）
        selected_indices = list(set(selected_indices))
        
        shot_info = {
            'n_shots': n_shots,
            'shot_lengths': shot_lengths.tolist(),
            'quotas': final_quotas.tolist()
        }
        
        return selected_indices, shot_info
    
    def analyze_similarities(self, folder: Path) -> dict:
        """
        分析文件夹中图片的相似度分布（用于调参）
        
        Args:
            folder: Post 文件夹路径
            
        Returns:
            相似度统计信息
        """
        vectors = load_existing_vectors(folder)
        if not vectors:
            return {"error": "no_vectors"}
        
        image_files = get_image_files(folder)
        
        valid_vectors = []
        valid_files = []
        for img_path in image_files:
            fname = img_path.name
            if fname in vectors:
                valid_files.append(img_path)
                valid_vectors.append(vectors[fname])
        
        if len(valid_vectors) < 2:
            return {"error": "not_enough_images"}
        
        X = np.vstack(valid_vectors).astype(np.float32)
        sims = np.diag(cosine_similarity(X[:-1], X[1:]))
        
        # 找到可能的切镜点
        potential_cuts = []
        for i, s in enumerate(sims):
            if s < 0.90:  # 低于0.90的都算潜在切镜
                potential_cuts.append({
                    'index': i,
                    'similarity': float(s),
                    'file1': valid_files[i].name,
                    'file2': valid_files[i+1].name
                })
        
        return {
            'n_images': len(valid_vectors),
            'mean_similarity': float(np.mean(sims)),
            'median_similarity': float(np.median(sims)),
            'min_similarity': float(np.min(sims)),
            'max_similarity': float(np.max(sims)),
            'std_similarity': float(np.std(sims)),
            'potential_cuts': potential_cuts,
            'suggested_threshold': float(np.percentile(sims, 10))  # 10%分位数作为建议阈值
        }


def clean_single_folder(
    folder_path: str, 
    target: int = TARGET_COUNT,
    cut_threshold: float = DEFAULT_CUT_THRESHOLD,
    dry_run: bool = False,
    debug: bool = False
) -> None:
    """
    清洗单个文件夹的入口函数
    
    Args:
        folder_path: Post 文件夹路径
        target: 目标图片数量
        cut_threshold: 切镜阈值
        dry_run: 模拟运行
        debug: 调试模式
    """
    folder = Path(folder_path)
    if not folder.exists():
        print(f"❌ 文件夹不存在: {folder}")
        return
    
    if not folder.is_dir():
        print(f"❌ 不是文件夹: {folder}")
        return
    
    cleaner = ShotAwarePostCleaner(
        target_count=target,
        cut_threshold=cut_threshold
    )
    result = cleaner.clean_folder(folder, dry_run=dry_run, debug_mode=debug)
    
    print(f"\n处理结果: {result.get('status')}")
    if result.get('status') == 'success':
        print(f"  算法: 镜头感知 (Shot-Aware)")
        print(f"  切镜阈值: {result.get('cut_threshold')}")
        print(f"  检测镜头数: {result.get('n_shots')}")
        print(f"  原始: {result.get('original_count')} 张")
        print(f"  精选: {result.get('selected_count')} 张")
        print(f"  压缩率: {result.get('selected_count') / result.get('original_count') * 100:.1f}%")


def analyze_folder(folder_path: str) -> None:
    """
    分析文件夹的相似度分布，帮助选择最佳阈值
    
    Args:
        folder_path: Post 文件夹路径
    """
    folder = Path(folder_path)
    if not folder.exists():
        print(f"❌ 文件夹不存在: {folder}")
        return
    
    cleaner = ShotAwarePostCleaner()
    result = cleaner.analyze_similarities(folder)
    
    if 'error' in result:
        print(f"❌ 分析失败: {result['error']}")
        return
    
    print(f"\n📊 相似度分析: {folder.name}")
    print(f"   图片数量: {result['n_images']}")
    print(f"   平均相似度: {result['mean_similarity']:.4f}")
    print(f"   中位数: {result['median_similarity']:.4f}")
    print(f"   最小值: {result['min_similarity']:.4f}")
    print(f"   最大值: {result['max_similarity']:.4f}")
    print(f"   标准差: {result['std_similarity']:.4f}")
    print(f"   建议阈值: {result['suggested_threshold']:.4f}")
    
    print(f"\n   🎬 潜在切镜点 (相似度 < 0.90):")
    for cut in result['potential_cuts'][:20]:  # 最多显示20个
        print(f"      [{cut['index']}] {cut['similarity']:.4f}: {cut['file1']} -> {cut['file2']}")
    
    if len(result['potential_cuts']) > 20:
        print(f"      ... 共 {len(result['potential_cuts'])} 个潜在切点")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description="[镜头感知方法] 清洗 Post 图片",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python -m src.step2_cleaner_shot "E:\\data\\post_001"
  python -m src.step2_cleaner_shot "E:\\data\\post_001" -n 80
  python -m src.step2_cleaner_shot "E:\\data\\post_001" --threshold 0.80
  python -m src.step2_cleaner_shot "E:\\data\\post_001" --dry-run --debug
  python -m src.step2_cleaner_shot "E:\\data\\post_001" --analyze

阈值调节指南:
  0.90: 极度敏感，稍微动一下就算新镜头（保留极多细节）
  0.85: 推荐值，平衡镜头推拉和大幅动作
  0.80: 较迟钝，只有大动作才算新镜头（叙事更宏观）

算法说明:
  基于相邻相似度检测镜头边界，使用非线性配额分配。
  能识别和保留特写、转场等短镜头，时间轴连贯性好。
  
  优势：保留短特写和转场，叙事连贯
  劣势：对阈值敏感，需要针对数据调优
        """
    )
    parser.add_argument("folder", help="Post 文件夹路径")
    parser.add_argument("-n", "--target", type=int, default=TARGET_COUNT,
                        help=f"目标图片数量 (默认: {TARGET_COUNT})")
    parser.add_argument("-t", "--threshold", type=float, default=DEFAULT_CUT_THRESHOLD,
                        help=f"切镜阈值 (默认: {DEFAULT_CUT_THRESHOLD})")
    parser.add_argument("--dry-run", action="store_true",
                        help="模拟运行，不复制文件")
    parser.add_argument("--debug", action="store_true",
                        help="调试模式，显示详细信息")
    parser.add_argument("--analyze", action="store_true",
                        help="分析模式，只分析相似度分布")
    
    args = parser.parse_args()
    
    if args.analyze:
        analyze_folder(args.folder)
    else:
        clean_single_folder(
            args.folder, 
            target=args.target,
            cut_threshold=args.threshold,
            dry_run=args.dry_run,
            debug=args.debug
        )
