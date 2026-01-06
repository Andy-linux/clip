"""
批量处理所有 Post 文件夹

功能:
- 自动扫描数据目录下的所有 Post
- 支持仅生成、仅清洗、完整流程三种模式
- 支持断点续传（跳过已处理的 Post）
- 显示详细进度和统计信息
"""
import sys
import os
from pathlib import Path
from datetime import datetime
import time
import json
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from config import (
    DATA_ROOT, TARGET_COUNT, validate_config,
    DEFAULT_CLEANER_ALGORITHM, TWOSTAGE_N_SCENES, SHOT_CUT_THRESHOLD,
    SPOTLIGHT_MIN_SCENES, SPOTLIGHT_MAX_SCENES
)
from src.step1_generator import FeatureGenerator
from src.step2_cleaner import PostCleaner
from src.step2_cleaner_kmeans import KMeansPostCleaner
from src.step2_cleaner_twostage import TwoStagePostCleaner
from src.step2_cleaner_shot import ShotAwarePostCleaner
from src.step2_cleaner_spotlight import SpotlightPostCleaner
from src.step2_cleaner_adaptive import AdaptiveCleaner
from src.step2_cleaner_adaptive_v2 import AdaptiveV2Cleaner
from src.step2_cleaner_adaptive_v3 import AdaptiveV3Cleaner
from src.utils import get_post_folders, get_image_files, has_metadata

# 算法名称映射（用于显示）
ALGORITHM_NAMES = {
    "hierarchical": "Hierarchical (层次聚类)",
    "kmeans": "K-Means (全局聚类)",
    "twostage": "Two-Stage (两级采样)",
    "shot": "Shot-Aware (镜头感知)",
    "spotlight": "Spotlight (聚光灯)",
    "adaptive": "Adaptive (动态叙事流)",
    "adaptive_v2": "Adaptive V2 (双层级叙事流)",
    "adaptive_v3": "Adaptive V3 (三档密度感知)"
}

def create_cleaner(algorithm: str, target_count: int):
    """
    根据算法名称创建对应的清洗器

    Args:
        algorithm: 算法名称
        target_count: 目标图片数量

    Returns:
        清洗器实例
    """
    if algorithm == "hierarchical":
        return PostCleaner(target_count=target_count)
    elif algorithm == "kmeans":
        return KMeansPostCleaner(target_count=target_count)
    elif algorithm == "twostage":
        return TwoStagePostCleaner(total_target=target_count, n_scenes=TWOSTAGE_N_SCENES)
    elif algorithm == "shot":
        return ShotAwarePostCleaner(target_count=target_count, cut_threshold=SHOT_CUT_THRESHOLD)
    elif algorithm == "spotlight":
        return SpotlightPostCleaner(
            total_target=target_count,
            min_scenes=SPOTLIGHT_MIN_SCENES,
            max_scenes=SPOTLIGHT_MAX_SCENES
        )
    elif algorithm == "adaptive":
        return AdaptiveCleaner()
    elif algorithm == "adaptive_v2":
        return AdaptiveV2Cleaner()
    elif algorithm == "adaptive_v3":
        return AdaptiveV3Cleaner()
    else:
        print(f"⚠️ 未知算法 '{algorithm}'，使用默认 hierarchical")
        return PostCleaner(target_count=target_count)

def batch_process(
    data_root: Path = DATA_ROOT,
    target_count: int = TARGET_COUNT,
    step: str = "all",
    skip_existing: bool = True,
    max_posts: int = None,
    algorithm: str = DEFAULT_CLEANER_ALGORITHM,
    selection_strategy: str = "score"
) -> dict:
    """
    批量处理所有 Post
    
    Args:
        data_root: 数据根目录
        target_count: 目标图片数量
        step: 执行步骤
            - "all": 完整流程（生成+清洗）
            - "generate": 仅生成特征和评分
            - "clean": 仅清洗（需要已有特征数据）
        skip_existing: 是否跳过已处理的文件夹
        max_posts: 最大处理数量（用于测试）
        algorithm: 清洗算法
            - "hierarchical": 带时间约束的层次聚类
            - "kmeans": K-Means 全局聚类
            - "twostage": Two-Stage 两级采样
            - "shot": Shot-Aware 镜头感知
        selection_strategy: 清洗时的选择策略（仅用于 hierarchical/kmeans）
        
    Returns:
        处理统计信息
    """
    start_time = time.time()
    
    print("=" * 70)
    print(f"批量处理开始: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)
    print(f"  数据目录: {data_root}")
    print(f"  目标数量: {target_count}")
    print(f"  执行步骤: {step}")
    print(f"  清洗算法: {ALGORITHM_NAMES.get(algorithm, algorithm)}")
    print(f"  跳过已处理: {skip_existing}")
    if algorithm in ("hierarchical", "kmeans"):
        print(f"  选择策略: {selection_strategy}")
    if max_posts:
        print(f"  最大处理数: {max_posts}")
    print("=" * 70)
    
    # 验证配置
    if not validate_config():
        return {"status": "error", "reason": "invalid_config"}
    
    # 获取所有 Post 文件夹
    folders = get_post_folders(data_root)
    total_folders = len(folders)
    print(f"\n📁 找到 {total_folders} 个 Post 文件夹")
    
    if not folders:
        print("❌ 未找到任何 Post 文件夹")
        return {"status": "error", "reason": "no_folders"}
    
    # 限制处理数量（测试用）
    if max_posts:
        folders = folders[:max_posts]
        print(f"   (限制处理前 {max_posts} 个)")
    
    # 统计信息
    stats = {
        "total": len(folders),
        "generate": {"success": 0, "skip": 0, "error": 0},
        "clean": {"success": 0, "skip": 0, "error": 0},
        "total_images_processed": 0,
        "total_images_selected": 0
    }
    
    # ==================== Step 1: 特征提取 ====================
    if step in ("all", "generate"):
        print("\n" + "=" * 70)
        print("📊 Step 1: 特征提取与评分")
        print("=" * 70)
        
        # 初始化生成器（只加载一次模型）
        generator = FeatureGenerator()
        
        with tqdm(total=len(folders), desc="特征提取", unit="个", ncols=80) as pbar:
            for folder in folders:
                # 检查是否需要跳过
                if skip_existing and has_metadata(folder):
                    pbar.update(1)
                    stats["generate"]["skip"] += 1
                    continue
                
                try:
                    result = generator.process_folder(folder)
                    
                    if result.get("status") == "success":
                        stats["generate"]["success"] += 1
                        stats["total_images_processed"] += result.get("total_vectors", 0)
                    elif result.get("status") == "skip":
                        stats["generate"]["skip"] += 1
                    else:
                        stats["generate"]["error"] += 1
                        
                except Exception as e:
                    stats["generate"]["error"] += 1
                
                pbar.update(1)
    
    # ==================== Step 2: 清洗 ====================
    if step in ("all", "clean"):
        print("\n" + "=" * 70)
        print(f"🧹 Step 2: 聚类与清洗 [{ALGORITHM_NAMES.get(algorithm, algorithm)}]")
        print("=" * 70)
        
        # 设置环境变量减少cleaner的详细输出（避免刷屏）
        os.environ['BATCH_MODE'] = '1'
        
        cleaner = create_cleaner(algorithm, target_count)
        
        with tqdm(total=len(folders), desc="清洗处理", unit="个", ncols=80) as pbar:
            for folder in folders:
                try:
                    # 根据算法类型调用不同的方法
                    if algorithm in ("hierarchical", "kmeans"):
                        result = cleaner.clean_folder(
                            folder,
                            selection_strategy=selection_strategy
                        )
                    else:
                        # twostage 和 shot 不需要 selection_strategy
                        result = cleaner.clean_folder(folder)
                    
                    status = result.get("status", "error")
                    
                    if status == "success":
                        stats["clean"]["success"] += 1
                        stats["total_images_selected"] += result.get("selected_count", 0)
                    elif status == "skip":
                        stats["clean"]["skip"] += 1
                        # 对于 below_threshold 的情况，也统计原始数量
                        if result.get("reason") in ("below_target", "below_threshold"):
                            stats["total_images_selected"] += result.get("selected_count", result.get("original_count", 0))
                    else:
                        stats["clean"]["error"] += 1
                        
                except Exception as e:
                    stats["clean"]["error"] += 1
                
                pbar.update(1)
    
    # ==================== 统计报告 ====================
    elapsed = time.time() - start_time
    
    print("\n" + "=" * 70)
    print("📈 处理统计报告")
    print("=" * 70)
    
    if step in ("all", "generate"):
        print(f"\n特征提取:")
        print(f"  成功: {stats['generate']['success']}")
        print(f"  跳过: {stats['generate']['skip']}")
        print(f"  错误: {stats['generate']['error']}")
        print(f"  处理图片总数: {stats['total_images_processed']}")
    
    if step in ("all", "clean"):
        print(f"\n清洗筛选:")
        print(f"  成功: {stats['clean']['success']}")
        print(f"  跳过: {stats['clean']['skip']}")
        print(f"  错误: {stats['clean']['error']}")
        print(f"  精选图片总数: {stats['total_images_selected']}")
    
    print(f"\n总耗时: {elapsed/60:.1f} 分钟 ({elapsed:.0f} 秒)")
    print(f"平均每 Post: {elapsed/len(folders):.1f} 秒")
    
    print("\n" + "=" * 70)
    print(f"批量处理完成: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)
    
    stats["elapsed_seconds"] = elapsed
    return stats

def main():
    import argparse
    
    parser = argparse.ArgumentParser(
        description="批量处理所有 Post",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 处理所有 Post（完整流程，使用默认算法）
  python -m src.batch_process
  
  # 只执行特征提取
  python -m src.batch_process -s generate
  
  # 只执行清洗（需要已有特征数据）
  python -m src.batch_process -s clean
  
  # 使用不同的清洗算法
  python -m src.batch_process -a kmeans        # K-Means 全局聚类
  python -m src.batch_process -a twostage      # Two-Stage 两级采样
  python -m src.batch_process -a shot          # Shot-Aware 镜头感知
  python -m src.batch_process -a spotlight     # Spotlight 聚光灯
  python -m src.batch_process -a adaptive      # Adaptive 动态叙事流
  python -m src.batch_process -a hierarchical  # 层次聚类（默认）

  # 指定数据目录和目标数量
  python -m src.batch_process -d "E:\\data\\gallery_20250831" -n 60

  # 测试模式：只处理前 5 个 Post
  python -m src.batch_process --max 5

  # 强制重新处理（不跳过已处理的）
  python -m src.batch_process --no-skip

清洗算法说明:
  hierarchical - 带时间约束的层次聚类，聚类到N个，每个类选1张
  kmeans       - K-Means 全局聚类，去重效果好，忽略时间维度
  twostage     - Two-Stage 两级采样，叙事连贯性最好
  shot         - Shot-Aware 镜头感知，保留短特写和转场
  spotlight    - Spotlight 聚光灯策略，选核心场景+连环画
  adaptive     - Adaptive 动态叙事流，自动长度+动作连拍
  adaptive_v2  - Adaptive V2 双层级叙事流，红框清洗+动态分割，针对 AI 变体优化
        """
    )

    parser.add_argument("-d", "--data-root", type=str, default=str(DATA_ROOT),
                        help="数据根目录")
    parser.add_argument("-n", "--target", type=int, default=TARGET_COUNT,
                        help=f"目标图片数量 (默认: {TARGET_COUNT})")
    parser.add_argument("-s", "--step", choices=["all", "generate", "clean"],
                        default="all", help="执行步骤 (默认: all)")
    parser.add_argument("-a", "--algorithm",
                        choices=["hierarchical", "kmeans", "twostage", "shot", "spotlight", "adaptive", "adaptive_v2", "adaptive_v3"],
                        default=DEFAULT_CLEANER_ALGORITHM,
                        help=f"清洗算法 (默认: {DEFAULT_CLEANER_ALGORITHM})")
    parser.add_argument("--no-skip", action="store_true",
                        help="不跳过已处理的文件夹")
    parser.add_argument("--max", type=int, default=None,
                        help="最大处理数量（测试用）")
    parser.add_argument("--strategy", choices=["score", "centroid", "middle"],
                        default="score", help="选择策略 (默认: score，仅用于 hierarchical/kmeans)")
    
    args = parser.parse_args()
    
    stats = batch_process(
        data_root=Path(args.data_root),
        target_count=args.target,
        step=args.step,
        skip_existing=not args.no_skip,
        max_posts=args.max,
        algorithm=args.algorithm,
        selection_strategy=args.strategy
    )
    
    # 保存统计结果
    stats_file = Path(args.data_root) / "batch_process_stats.json"
    with open(stats_file, 'w', encoding='utf-8') as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    print(f"\n统计结果已保存到: {stats_file}")

if __name__ == "__main__":
    main()
