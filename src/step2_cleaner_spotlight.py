"""
Step 2 备选方案 E: 聚光灯策略清洗器 (Spotlight Cleaner)
CPU 任务，毫秒级完成

算法特点 (来自 Gemini 对话记录 - "聚光灯策略"):
核心思路："少即是多" - 牺牲全面性，换取局部连贯性

1. 宏观场景分割 (Macro-Segmentation):
   - 使用带时间约束的层次聚类，将图片切分成 15-20 个大段落
   
2. 段落评分 (Segment Scoring):
   - 价值 = 平均美学分 × log(长度) × 动态性
   - 动态性：段落内 CLIP 向量的方差（方差大说明动作变化多）
   
3. Top-K 场景选择:
   - 选出得分最高的 3-5 个核心场景
   - 将预算集中投放到这些场景
   
4. 微观连贯采样:
   - 在每个选中的场景内均匀采样
   - 每个场景分配 10-15 张图，形成"连环画"效果

优势:
- "少而精"的场景选择，每个场景有完整的动作流
- 4个场景×12张连续图 >> 50个跳跃帧
- 自动丢弃静态、画崩、过渡段落，把预算梭哈在"刀刃"上

适用场景:
- 需要极高连贯敏感H漫
- 动作变化丰富的序列
- 愿意牺牲情节覆盖换取流畅体验
"""
import sys
from pathlib import Path
import shutil

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.neighbors import kneighbors_graph

from config import (
    TARGET_COUNT, VERBOSE,
    SPOTLIGHT_MIN_SCENES, SPOTLIGHT_MAX_SCENES, SPOTLIGHT_MACRO_SEGMENTS
)
from src.utils import (
    get_image_files,
    get_image_index,
    get_selected_output_folder,
    load_existing_vectors,
    load_existing_scores
)

# 默认参数（从 config.py 读取）
DEFAULT_MIN_SCENES = SPOTLIGHT_MIN_SCENES      # 最少选择的场景数
DEFAULT_MAX_SCENES = SPOTLIGHT_MAX_SCENES      # 最多选择的场景数
DEFAULT_MACRO_SEGMENTS = SPOTLIGHT_MACRO_SEGMENTS  # 宏观分割的段落数

class SpotlightPostCleaner:
    """聚光灯策略清洗器"""
    
    def __init__(
        self, 
        total_target: int = TARGET_COUNT,
        min_scenes: int = DEFAULT_MIN_SCENES,
        max_scenes: int = DEFAULT_MAX_SCENES,
        macro_segments: int = DEFAULT_MACRO_SEGMENTS
    ):
        """
        初始化清洗器
        
        Args:
            total_target: 最终想要保留的图片总数 (默认 50)
            min_scenes: 最少选择的场景数 (默认 3)
            max_scenes: 最多选择的场景数 (默认 5)
            macro_segments: 宏观分割的段落数 (默认 15)
        """
        self.total_target = total_target
        self.min_scenes = min_scenes
        self.max_scenes = max_scenes
        self.macro_segments = macro_segments
    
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
        print(f"\n🧹 [Spotlight] 清洗: {folder.name}")
        print(f"   🔦 聚光灯策略: 选择 {self.min_scenes}-{self.max_scenes} 个核心场景")
        
        # 加载数据
        vectors = load_existing_vectors(folder)
        scores = load_existing_scores(folder)
        
        if not vectors:
            print("   ❌ 未找到向量文件，请先运行 step1_generator.py")
            return {"status": "error", "reason": "no_vectors"}
        
        if not scores:
            print("   ⚠️ 未找到评分文件，将使用向量模长代替")
        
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
                # 如果没有评分，用向量模长代替
                if scores and fname in scores:
                    valid_scores.append(scores[fname])
                else:
                    valid_scores.append(np.linalg.norm(vectors[fname]))
        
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
        aes_scores = np.array(valid_scores)
        
        # 聚光灯采样
        print(f"   📊 聚光灯采样...")
        selected_indices, spotlight_info = self._spotlight_select(X, aes_scores)
        
        # 获取选中的文件
        selected_files = [valid_files[i] for i in selected_indices]
        
        # 按序号排序恢复情节顺序
        selected_files.sort(key=get_image_index)
        
        print(f"   📋 选中 {len(selected_files)} 张图片")
        print(f"   🔦 聚光灯照亮了 {spotlight_info['n_selected_scenes']} 个核心场景")
        
        # 输出选中图片的评分统计
        if scores:
            selected_scores = [scores.get(f.name, 0) for f in selected_files]
            print(f"   📈 评分范围: {min(selected_scores):.2f} ~ {max(selected_scores):.2f}, 均值: {np.mean(selected_scores):.2f}")
        
        # 复制文件到输出目录
        if copy_files and not dry_run:
            output_dir = get_selected_output_folder(folder)
            output_dir = output_dir.parent / f"{output_dir.name}_spotlight"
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
            "algorithm": "spotlight",
            "original_count": n_valid,
            "selected_count": len(selected_files),
            "n_macro_segments": spotlight_info['n_macro_segments'],
            "n_selected_scenes": spotlight_info['n_selected_scenes'],
            "scene_allocations": spotlight_info['scene_allocations'],
            "selected_files": [f.name for f in selected_files],
            "score_range": (min(selected_scores), max(selected_scores)) if scores else None,
            "score_mean": np.mean(selected_scores) if scores else None
        }
    
    def _spotlight_select(
        self, 
        X: np.ndarray, 
        aes_scores: np.ndarray
    ) -> tuple:
        """
        聚光灯采样选择
        
        Args:
            X: 向量矩阵 (N, 768)
            aes_scores: 美学评分数组
            
        Returns:
            (选中的图片索引列表, 聚光灯信息字典)
        """
        N = len(X)
        
        # ========== 阶段一：宏观场景分割 ==========
        # 动态调整分割数量
        n_macro = min(self.macro_segments, N // 5)  # 每个段落至少5张图
        n_macro = max(n_macro, self.min_scenes)  # 至少能选出 min_scenes 个
        
        # 使用带时间约束的层次聚类
        connectivity = kneighbors_graph(
            np.array(range(N)).reshape(-1, 1),
            n_neighbors=min(2, N - 1),
            mode='connectivity',
            include_self=False
        )
        
        clustering = AgglomerativeClustering(
            n_clusters=n_macro,
            connectivity=connectivity,
            linkage='ward'
        ).fit(X)
        
        labels = clustering.labels_
        
        # ========== 阶段二：段落评分 ==========
        segments = []
        
        for seg_id in range(n_macro):
            seg_indices = np.where(labels == seg_id)[0]
            if len(seg_indices) == 0:
                continue
            
            seg_indices = np.sort(seg_indices)  # 确保时间顺序
            start_idx = seg_indices[0]
            end_idx = seg_indices[-1]
            
            seg_feats = X[seg_indices]
            seg_aes = aes_scores[seg_indices]
            
            # 计算段落价值
            # 价值 = 平均美学分 × log(长度+1) × (1 + 动态性)
            mean_aes = np.mean(seg_aes)
            length = len(seg_indices)
            
            # 动态性：特征向量的方差（方差大说明动作变化多）
            if len(seg_feats) > 1:
                dynamics = np.mean(np.var(seg_feats, axis=0))
            else:
                dynamics = 0
            
            score = mean_aes * np.log(length + 1) * (1 + dynamics)
            
            segments.append({
                "id": seg_id,
                "start": int(start_idx),
                "end": int(end_idx),
                "length": length,
                "indices": seg_indices.tolist(),
                "mean_aes": float(mean_aes),
                "dynamics": float(dynamics),
                "score": float(score)
            })
        
        print(f"   📊 宏观分割: {len(segments)} 个段落")
        
        # ========== 阶段三：Top-K 场景选择 ==========
        # 按分数降序排序
        segments.sort(key=lambda x: x["score"], reverse=True)
        
        # 选择 Top-K 个场景
        selected_segments = []
        remaining_budget = self.total_target
        min_frames_per_scene = 5  # 每个场景至少5张才有连贯性
        
        for seg in segments:
            # 检查是否达到最大场景数
            if len(selected_segments) >= self.max_scenes:
                break
            
            # 检查剩余预算是否足够
            if remaining_budget < min_frames_per_scene:
                break
            
            selected_segments.append(seg)
            remaining_budget -= min_frames_per_scene
        
        # 确保至少选择 min_scenes 个（如果有足够的段落）
        while len(selected_segments) < self.min_scenes and len(selected_segments) < len(segments):
            next_seg = segments[len(selected_segments)]
            selected_segments.append(next_seg)
        
        # 恢复时间顺序（漫画必须按顺序看）
        selected_segments.sort(key=lambda x: x["start"])
        
        n_selected = len(selected_segments)
        print(f"   🔦 选中 {n_selected} 个核心场景")
        
        # ========== 阶段四：微观连贯采样 ==========
        # 将预算按分数权重分配给选中的场景
        total_score = sum(s["score"] for s in selected_segments)
        
        selected_indices = []
        scene_allocations = []
        
        for seg in selected_segments:
            # 计算该场景的配额
            ratio = seg["score"] / total_score if total_score > 0 else 1.0 / n_selected
            alloc_count = int(self.total_target * ratio)
            
            # 保证最小配额，不超过场景长度
            alloc_count = max(min_frames_per_scene, alloc_count)
            alloc_count = min(alloc_count, seg["length"])
            
            scene_allocations.append({
                "segment_id": seg["id"],
                "start": seg["start"],
                "end": seg["end"],
                "length": seg["length"],
                "score": seg["score"],
                "allocation": alloc_count
            })
            
            # 在段落内均匀采样
            seg_indices = np.array(seg["indices"])
            if alloc_count >= seg["length"]:
                # 配额超过长度，全部保留
                sampled = seg_indices.tolist()
            else:
                # 均匀采样
                sample_positions = np.linspace(0, len(seg_indices) - 1, alloc_count, dtype=int)
                sampled = seg_indices[sample_positions].tolist()
            
            selected_indices.extend(sampled)
        
        # 去重并截断到目标数量
        selected_indices = sorted(list(set(selected_indices)))
        if len(selected_indices) > self.total_target:
            selected_indices = selected_indices[:self.total_target]
        
        spotlight_info = {
            'n_macro_segments': len(segments),
            'n_selected_scenes': n_selected,
            'scene_allocations': scene_allocations
        }
        
        return selected_indices, spotlight_info

def clean_single_folder(
    folder_path: str, 
    target: int = TARGET_COUNT,
    min_scenes: int = DEFAULT_MIN_SCENES,
    max_scenes: int = DEFAULT_MAX_SCENES,
    dry_run: bool = False
) -> None:
    """
    清洗单个文件夹的入口函数
    """
    folder = Path(folder_path)
    if not folder.exists():
        print(f"❌ 文件夹不存在: {folder}")
        return
    
    if not folder.is_dir():
        print(f"❌ 不是文件夹: {folder}")
        return
    
    cleaner = SpotlightPostCleaner(
        total_target=target,
        min_scenes=min_scenes,
        max_scenes=max_scenes
    )
    result = cleaner.clean_folder(folder, dry_run=dry_run)
    
    print(f"\n处理结果: {result.get('status')}")
    if result.get('status') == 'success':
        print(f"  算法: Spotlight (聚光灯策略)")
        print(f"  宏观段落数: {result.get('n_macro_segments')}")
        print(f"  选中场景数: {result.get('n_selected_scenes')}")
        print(f"  原始: {result.get('original_count')} 张")
        print(f"  精选: {result.get('selected_count')} 张")
        print(f"  压缩率: {result.get('selected_count') / result.get('original_count') * 100:.1f}%")
        
        print(f"\n  场景配额分配:")
        for alloc in result.get('scene_allocations', []):
            print(f"    场景 [{alloc['start']}-{alloc['end']}]: "
                  f"长度={alloc['length']}, 分数={alloc['score']:.2f}, 配额={alloc['allocation']}")

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description="[Spotlight 聚光灯策略] 清洗 Post 图片",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python -m src.step2_cleaner_spotlight "E:\\data\\post_001"
  python -m src.step2_cleaner_spotlight "E:\\data\\post_001" -n 80
  python -m src.step2_cleaner_spotlight "E:\\data\\post_001" --min-scenes 4 --max-scenes 6
  python -m src.step2_cleaner_spotlight "E:\\data\\post_001" --dry-run

场景数调节指南:
  min_scenes=3, max_scenes=5:  默认值，3-5个核心场景，每个10-15张
  min_scenes=2, max_scenes=3:  更少场景，每个场景更连贯（推荐短本）
  min_scenes=5, max_scenes=8:  更多场景，覆盖更多情节（推荐长本）

算法说明 (来自 Gemini 对话 - "聚光灯策略"):
  核心思路："少即是多" - 牺牲全面性，换取局部连贯性
  
  1. 将序列切分成 15-20 个大段落
  2. 根据 美学分×log(长度)×动态性 计算段落价值
  3. 选出 Top 3-5 个最精彩的核心场景
  4. 将 50 张预算集中投放，每个场景 10-15 张连续图
  
  效果：4个场景×12张连续图 >> 50个跳跃帧
        形成"连环画"效果，保留动作流畅性
        """
    )
    parser.add_argument("folder", help="Post 文件夹路径")
    parser.add_argument("-n", "--target", type=int, default=TARGET_COUNT,
                        help=f"目标图片数量 (默认: {TARGET_COUNT})")
    parser.add_argument("--min-scenes", type=int, default=DEFAULT_MIN_SCENES,
                        help=f"最少选择的场景数 (默认: {DEFAULT_MIN_SCENES})")
    parser.add_argument("--max-scenes", type=int, default=DEFAULT_MAX_SCENES,
                        help=f"最多选择的场景数 (默认: {DEFAULT_MAX_SCENES})")
    parser.add_argument("--dry-run", action="store_true",
                        help="模拟运行，不复制文件")
    
    args = parser.parse_args()
    
    clean_single_folder(
        args.folder, 
        target=args.target,
        min_scenes=args.min_scenes,
        max_scenes=args.max_scenes,
        dry_run=args.dry_run
    )
