"""
八种算法对比测试 & 批量处理脚本

用于在 Post 上运行八种不同的清洗算法，方便对比效果:
1. Hierarchical (带时间约束的层次聚类) - 原始方法，聚类到50个
2. K-Means (全局聚类) - 去重效果最好，忽略时间维度
3. Two-Stage (两级采样) - 叙事连贯性最好，场景+动态配额+时序分桶
4. Shot-Aware (镜头感知) - 基于相似度阈值切镜，非线性配额分配
5. Spotlight (聚光灯) - 选3-5个核心场景，每个10-15张形成连环画
6. Adaptive (动态叙事流) - 自动感知复杂度的叙事流清洗
7. Adaptive V2 (双层级叙事流) - 红框清洗+动态分割
8. Adaptive V3 (三档密度感知) - 红框清洗+三档分级采样

输出目录:
- {post_id}/           -> 原始 Hierarchical 方法
- {post_id}_kmeans/    -> K-Means 方法
- {post_id}_twostage/  -> Two-Stage 方法
- {post_id}_shot/      -> Shot-Aware 方法
- {post_id}_spotlight/ -> Spotlight 方法

支持两种输入模式:
1. 单个 Post 文件夹路径
2. 包含多个 Post 的父目录路径（批量处理）
"""
import sys
from pathlib import Path
import time

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.step2_cleaner import PostCleaner
from src.step2_cleaner_kmeans import KMeansPostCleaner
from src.step2_cleaner_twostage import TwoStagePostCleaner, DEFAULT_N_SCENES
from src.step2_cleaner_shot import ShotAwarePostCleaner, DEFAULT_CUT_THRESHOLD
from src.step2_cleaner_spotlight import SpotlightPostCleaner, DEFAULT_MIN_SCENES, DEFAULT_MAX_SCENES
from src.step2_cleaner_adaptive import AdaptiveCleaner
from src.step2_cleaner_adaptive_v2 import AdaptiveV2Cleaner
from src.step2_cleaner_adaptive_v3 import AdaptiveV3Cleaner
from src.utils import get_image_files, load_existing_vectors
from config import TARGET_COUNT

def compare_algorithms(
    folder_path: str,
    target: int = TARGET_COUNT,
    n_scenes: int = DEFAULT_N_SCENES,
    cut_threshold: float = DEFAULT_CUT_THRESHOLD,
    spotlight_min: int = DEFAULT_MIN_SCENES,
    spotlight_max: int = DEFAULT_MAX_SCENES,
    dry_run: bool = False
) -> dict:
    """
    在同一个文件夹上运行六种算法进行对比

    Args:
        folder_path: Post 文件夹路径
        target: 目标图片数量
        n_scenes: Two-Stage 方法的场景数量
        cut_threshold: Shot-Aware 方法的切镜阈值
        spotlight_min: Spotlight 最小场景数
        spotlight_max: Spotlight 最大场景数
        dry_run: 模拟运行

    Returns:
        各算法结果汇总
    """
    folder = Path(folder_path)
    if not folder.exists():
        print(f"❌ 文件夹不存在: {folder}")
        return {}

    print("=" * 60)
    print(f"🔬 算法对比测试 (八种): {folder.name}")
    print(f"   目标数量: {target} 张")
    print("=" * 60)

    results = {}

    # 1. Hierarchical (原始方法)
    print("\n" + "─" * 60)
    print("📌 方法 1: Hierarchical (带时间约束的层次聚类)")
    print("─" * 60)
    cleaner1 = PostCleaner(target_count=target)
    results['hierarchical'] = cleaner1.clean_folder(folder, dry_run=dry_run)

    # 2. K-Means
    print("\n" + "─" * 60)
    print("📌 方法 2: K-Means (全局聚类)")
    print("─" * 60)
    cleaner2 = KMeansPostCleaner(target_count=target)
    results['kmeans'] = cleaner2.clean_folder(folder, dry_run=dry_run)

    # 3. Two-Stage Sampling
    print("\n" + "─" * 60)
    print("📌 方法 3: Two-Stage Sampling (两级采样)")
    print("─" * 60)
    cleaner3 = TwoStagePostCleaner(total_target=target, n_scenes=n_scenes)
    results['two_stage'] = cleaner3.clean_folder(folder, dry_run=dry_run)

    # 4. Shot-Aware
    print("\n" + "─" * 60)
    print("📌 方法 4: Shot-Aware (镜头感知)")
    print("─" * 60)
    cleaner4 = ShotAwarePostCleaner(target_count=target, cut_threshold=cut_threshold)
    results['shot_aware'] = cleaner4.clean_folder(folder, dry_run=dry_run)

    # 5. Spotlight
    print("\n" + "─" * 60)
    print("📌 方法 5: Spotlight (聚光灯)")
    print("─" * 60)
    cleaner5 = SpotlightPostCleaner(
        total_target=target,
        min_scenes=spotlight_min,
        max_scenes=spotlight_max
    )
    results['spotlight'] = cleaner5.clean_folder(folder, dry_run=dry_run)

    # 6. Adaptive
    print("\n" + "─" * 60)
    print("📌 方法 6: Adaptive (动态叙事流)")
    print("─" * 60)
    cleaner6 = AdaptiveCleaner()
    results['adaptive'] = cleaner6.clean_folder(folder, dry_run=dry_run)

    # 7. Adaptive V2
    print("\n" + "─" * 60)
    print("📌 方法 7: Adaptive V2 (双层级叙事流)")
    print("─" * 60)
    cleaner7 = AdaptiveV2Cleaner()
    results['adaptive_v2'] = cleaner7.clean_folder(folder, dry_run=dry_run)

    # 8. Adaptive V3
    print("\n" + "─" * 60)
    print("📌 方法 8: Adaptive V3 (三档密度感知)")
    print("─" * 60)
    cleaner8 = AdaptiveV3Cleaner()
    results['adaptive_v3'] = cleaner8.clean_folder(folder, dry_run=dry_run)

    # 汇总对比
    print("\n" + "=" * 60)
    print("📊 结果汇总")
    print("=" * 60)

    print(f"\n{'算法':<20} {'状态':<10} {'原始':<8} {'精选':<8} {'平均评分':<10}")
    print("-" * 60)

    for name, result in results.items():
        status = result.get('status', 'N/A')
        original = result.get('original_count', 'N/A')
        selected = result.get('selected_count', 'N/A')
        mean_score = result.get('score_mean', None)
        mean_str = f"{mean_score:.2f}" if mean_score is not None else "N/A"

        print(f"{name:<20} {status:<10} {original:<8} {selected:<8} {mean_str:<10}")

    # Two-Stage 额外信息
    if 'two_stage' in results and results['two_stage'].get('status') == 'success':
        print(f"\n🎬 Two-Stage 额外信息:")
        print(f"   场景数: {results['two_stage'].get('n_scenes', 'N/A')}")
        print(f"   配额分配: {results['two_stage'].get('scene_quotas', 'N/A')}")

    # Shot-Aware 额外信息
    if 'shot_aware' in results and results['shot_aware'].get('status') == 'success':
        print(f"\n🎬 Shot-Aware 额外信息:")
        print(f"   检测到镜头数: {results['shot_aware'].get('n_shots', 'N/A')}")
        print(f"   使用阈值: {results['shot_aware'].get('cut_threshold', 'N/A')}")

    # Spotlight 额外信息
    if 'spotlight' in results and results['spotlight'].get('status') == 'success':
        print(f"\n🔦 Spotlight 额外信息:")
        print(f"   宏观段落数: {results['spotlight'].get('n_macro_segments', 'N/A')}")
        print(f"   选中场景数: {results['spotlight'].get('n_selected_scenes', 'N/A')}")

    # Adaptive 额外信息
    if 'adaptive' in results and results['adaptive'].get('status') == 'success':
        print(f"\n🌊 Adaptive 额外信息:")
        print(f"   最优分段数 (K): {results['adaptive'].get('optimal_k', 'N/A')}")
        print(f"   静态段落: {results['adaptive'].get('static_segments', 'N/A')}")
        print(f"   突发段落: {results['adaptive'].get('burst_segments', 'N/A')}")

    # Adaptive V2 额外信息
    if 'adaptive_v2' in results and results['adaptive_v2'].get('status') == 'success':
        print(f"\n🌊 Adaptive V2 额外信息:")
        print(f"   第一层 (红框清洗): {results['adaptive_v2'].get('original_count', 'N/A')} -> {results['adaptive_v2'].get('cleaned_count', 'N/A')} (剔除率 {(1 - results['adaptive_v2'].get('cleaned_count', 0)/results['adaptive_v2'].get('original_count', 1))*100:.1f}%)")
        print(f"   第二层 (叙事分割): 最优 K = {results['adaptive_v2'].get('optimal_k', 'N/A')}")

    # Adaptive V3 额外信息
    if 'adaptive_v3' in results and results['adaptive_v3'].get('status') == 'success':
        print(f"\n🌊 Adaptive V3 额外信息:")
        print(f"   第一层 (红框清洗): {results['adaptive_v3'].get('original_count', 'N/A')} -> {results['adaptive_v3'].get('cleaned_count', 'N/A')} (剔除率 {(1 - results['adaptive_v3'].get('cleaned_count', 0)/results['adaptive_v3'].get('original_count', 1))*100:.1f}%)")
        print(f"   第二层 (叙事分割): 最优 K = {results['adaptive_v3'].get('optimal_k', 'N/A')}")
    
    return results

def is_post_folder(folder: Path) -> bool:
    """
    判断是否是 Post 文件夹（包含向量文件或图片文件）
    
    Args:
        folder: 文件夹路径
        
    Returns:
        是否是 Post 文件夹
    """
    if not folder.is_dir():
        return False
    
    # 检查是否有向量文件
    vectors = load_existing_vectors(folder)
    if vectors:
        return True
    
    # 检查是否有图片文件
    images = get_image_files(folder)
    if len(images) > 0:
        return True
    
    return False

def find_post_folders(root_path: Path) -> list:
    """
    查找路径下的所有 Post 文件夹
    
    Args:
        root_path: 根路径
        
    Returns:
        Post 文件夹列表
    """
    post_folders = []
    
    # 如果根路径本身就是 Post 文件夹
    if is_post_folder(root_path):
        return [root_path]
    
    # 遍历子目录
    for item in root_path.iterdir():
        if item.is_dir():
            if is_post_folder(item):
                post_folders.append(item)
    
    return sorted(post_folders, key=lambda x: x.name)

def batch_compare(
    root_path: str,
    target: int = TARGET_COUNT,
    n_scenes: int = DEFAULT_N_SCENES,
    cut_threshold: float = DEFAULT_CUT_THRESHOLD,
    spotlight_min: int = DEFAULT_MIN_SCENES,
    spotlight_max: int = DEFAULT_MAX_SCENES,
    dry_run: bool = False
) -> dict:
    """
    批量处理多个 Post 文件夹
    
    Args:
        root_path: 根路径（可以是单个 Post 或包含多个 Post 的目录）
        target: 目标图片数量
        n_scenes: Two-Stage 方法的场景数量
        cut_threshold: Shot-Aware 方法的切镜阈值
        spotlight_min: Spotlight 最小场景数
        spotlight_max: Spotlight 最大场景数
        dry_run: 模拟运行
        
    Returns:
        所有处理结果
    """
    root = Path(root_path)
    if not root.exists():
        print(f"❌ 路径不存在: {root}")
        return {}
    
    # 查找所有 Post 文件夹
    post_folders = find_post_folders(root)
    
    if not post_folders:
        print(f"❌ 未找到有效的 Post 文件夹: {root}")
        return {}
    
    print("=" * 70)
    print(f"🚀 批量处理: 共发现 {len(post_folders)} 个 Post")
    print(f"   根路径: {root}")
    print(f"   目标数量: {target} 张")
    print(f"   Two-Stage 场景数: {n_scenes}")
    print(f"   Shot-Aware 阈值: {cut_threshold}")
    print("=" * 70)
    
    all_results = {}
    success_count = 0
    skip_count = 0
    error_count = 0
    
    start_time = time.time()
    
    for i, folder in enumerate(post_folders, 1):
        print(f"\n{'#' * 70}")
        print(f"# [{i}/{len(post_folders)}] 处理: {folder.name}")
        print(f"{'#' * 70}")
        
        try:
            result = compare_algorithms(
                str(folder),
                target=target,
                n_scenes=n_scenes,
                cut_threshold=cut_threshold,
                spotlight_min=spotlight_min,
                spotlight_max=spotlight_max,
                dry_run=dry_run
            )
            
            all_results[folder.name] = result
            
            # 统计结果
            if result:
                # 检查是否有成功的算法
                has_success = any(r.get('status') == 'success' for r in result.values())
                has_skip = any(r.get('status') == 'skip' for r in result.values())
                
                if has_success:
                    success_count += 1
                elif has_skip:
                    skip_count += 1
                else:
                    error_count += 1
            else:
                error_count += 1
                
        except Exception as e:
            print(f"❌ 处理出错: {e}")
            all_results[folder.name] = {"error": str(e)}
            error_count += 1
    
    elapsed = time.time() - start_time
    
    # 最终汇总
    print("\n" + "=" * 70)
    print("📊 批量处理完成")
    print("=" * 70)
    print(f"   总计: {len(post_folders)} 个 Post")
    print(f"   成功: {success_count} 个")
    print(f"   跳过: {skip_count} 个 (图片数量少于目标)")
    print(f"   失败: {error_count} 个")
    print(f"   耗时: {elapsed:.1f} 秒")
    
    return all_results

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description="五种清洗算法对比 & 批量处理",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 单个 Post 处理
  python -m src.compare_algorithms "E:\\data\\post_001"
  
  # 批量处理（目录下所有 Post）
  python -m src.compare_algorithms "E:\\data\\"
  
  # 自定义参数
  python -m src.compare_algorithms "E:\\data\\" -n 80 --scenes 15 --threshold 0.80
  
  # 调整 Spotlight 场景数
  python -m src.compare_algorithms "E:\\data\\" --spotlight-min 4 --spotlight-max 6
  
  # 模拟运行
  python -m src.compare_algorithms "E:\\data\\" --dry-run

五种算法说明:

  1. Hierarchical (层次聚类)
     - 带时间约束，聚类到 N=50 个，每个类选 1 张
     - 适合需要严格保持叙事顺序的场景
     
  2. K-Means (全局聚类)
     - 全局最优去重，忽略时间维度
     - 适合去重为主的场景
     - 可能合并 A->B->A 中的两个 A 情节
     
  3. Two-Stage (两级采样) [来自 Gemini 对话]
     - 先聚类成 10-15 个大场景
     - 根据场景长度动态分配配额
     - 每个场景内按时间分桶，选美学最高
     - 叙事连贯性最好，解决"割裂感"问题
     
  4. Shot-Aware (镜头感知) [来自 Gemini 对话]
     - 基于相邻相似度检测镜头边界
     - 非线性配额分配（平方根加权）
     - 能保留短特写和转场
     
  5. Spotlight (聚光灯) [来自 Gemini 对话]
     - "少即是多" - 牺牲全面性，换取局部连贯性
     - 选择 3-5 个最精彩的核心场景
     - 每个场景 10-15 张连续图，形成"连环画"效果
     - 4个场景×12张连续图 >> 50个跳跃帧

  6. Adaptive (动态叙事流) [来自 Gemini 对话]
     - 放弃固定 K，使用 PELT+Elbow 自动决定天然长度
     - 自动感知内容复杂度，简单图集少留，复杂图集多留
     - 对高动杰段落进行 Micro-Burst 连拍，模拟漫画阅读节奏

  7. Adaptive V2 (双层级叙事流) [来自 Gemini 对话]
     - 第一层：局部顺序清洗，剔除红框冗余废片
     - 第二层：全局动态分割，Auto-PELT 寻找天然篇幅
     - 最终采样：密度感知回填，保留连贯动作流

输出目录:
  {post_id}/           -> Hierarchical 方法
  {post_id}_kmeans/    -> K-Means 方法
  {post_id}_twostage/  -> Two-Stage 方法
  {post_id}_shot/      -> Shot-Aware 方法
  {post_id}_spotlight/ -> Spotlight 方法
  {post_id}_adaptive/  -> Adaptive 方法
  {post_id}_adaptive_v2/ -> Adaptive V2 方法
        """
    )
    parser.add_argument("path", help="Post 文件夹路径 或 包含多个 Post 的目录路径")
    parser.add_argument("-n", "--target", type=int, default=TARGET_COUNT,
                        help=f"目标图片数量 (默认: {TARGET_COUNT})")
    parser.add_argument("-s", "--scenes", type=int, default=DEFAULT_N_SCENES,
                        help=f"Two-Stage 场景数量 (默认: {DEFAULT_N_SCENES})")
    parser.add_argument("-t", "--threshold", type=float, default=DEFAULT_CUT_THRESHOLD,
                        help=f"Shot-Aware 切镜阈值 (默认: {DEFAULT_CUT_THRESHOLD})")
    parser.add_argument("--spotlight-min", type=int, default=DEFAULT_MIN_SCENES,
                        help=f"Spotlight 最少场景数 (默认: {DEFAULT_MIN_SCENES})")
    parser.add_argument("--spotlight-max", type=int, default=DEFAULT_MAX_SCENES,
                        help=f"Spotlight 最多场景数 (默认: {DEFAULT_MAX_SCENES})")
    parser.add_argument("--dry-run", action="store_true",
                        help="模拟运行，不复制文件")
    
    args = parser.parse_args()
    
    batch_compare(
        args.path,
        target=args.target,
        n_scenes=args.scenes,
        cut_threshold=args.threshold,
        spotlight_min=args.spotlight_min,
        spotlight_max=args.spotlight_max,
        dry_run=args.dry_run
    )
