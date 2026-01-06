"""
AI 图集图像精简项目 - 全局配置文件
"""
from pathlib import Path
import torch

# ==============================================================================
# 1. 基础路径配置
# ==============================================================================

# 数据根目录（包含所有 Post 文件夹，只读）
# 根据实际数据批次修改此路径
DATA_ROOT = Path(r"D:\workspace\eh\data\cf_gallery_0930")

# 清洗后图片输出根目录
# 会保持与 DATA_ROOT 相同的文件夹结构
# 例如: H:\data\1\3071713 -> F:\output\1_selected\3071713
SELECTED_OUTPUT_ROOT = Path(r"D:\workspace\clip\output\cf_gallery_0930")

# Step3 WebP 优化输出路径
STEP3_OUTPUT_ROOT = Path(r"D:\workspace\clip\webp_output\cf_gallery_0930")
STEP3_MAX_SIZE = 1536        # 最长边像素限制
STEP3_WEBP_QUALITY = 90      # WebP质量 (0-100)
STEP3_WEBP_METHOD = 6        # WebP压缩方法 (0-6, 越高越慢但压缩越好)
STEP3_WORKERS = 8            # 并行处理进程数
#STEP3_PREFETCH_SIZE = 16     # 预加载队列大小, 暂未实现
STEP3_LOG_DIR = Path(r"D:\workspace\clip\logs")  # 日志输出目录
STEP3_SKIP_SMALL_WEBP = False  # True 表示直接复制符合 WebP/尺寸要求的文件，False 则仍做压缩

# Step4 图像结构统计配置
STEP4_INPUT_ROOT = STEP3_OUTPUT_ROOT  # 输入路径（默认为Step3输出）
STEP4_OUTPUT_FILE = Path(r"D:\workspace\clip\structure_output\cf_gallery_0930_structure.jsonl")  # JSONL输出文件
STEP4_IMAGE_EXTENSIONS = ('.webp',)  # 统计的图像文件扩展名（小写，带点）

# 元数据文件名后缀
# 格式: {PostID}_vectors.npz, {PostID}_scores.json
VECTORS_SUFFIX = "_vectors.npz"
SCORES_SUFFIX = "_scores.json"

# ==============================================================================
# 2. 模型与计算配置
# ==============================================================================

# CLIP 模型
CLIP_MODEL_NAME = "openai/clip-vit-large-patch14"

# 设备配置
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# 美学模型配置
# 可选值:
#   - "laion"    : LAION Aesthetic Predictor (轻量，复用 CLIP embedding)
#   - "shadow"   : Aesthetic Shadow (完整 ViT，针对动漫，需额外 4.4GB 显存)
#   - "disabled" : 禁用美学评分（使用几何中心选择策略）
#   - "custom"   : 自定义模型（需设置 AESTHETIC_MODEL_PATH）
AESTHETIC_SCORER_TYPE = "laion"

# 自定义模型路径（仅当 AESTHETIC_SCORER_TYPE = "custom" 时使用）
AESTHETIC_MODEL_PATH = None

# ==============================================================================
# 3. 处理流程配置
# ==============================================================================

# 批处理大小（根据显存调整）
# RTX 4070 Ti Super 16GB 建议 64
# RTX 3060 12GB 建议 24
# RTX 3080 10GB 建议 32
BATCH_SIZE = 64

# 预加载配置 (IO 密集型)
PREFETCH_WORKERS = 8      # 预加载线程数
PREFETCH_QUEUE_SIZE = 4   # 队列深度

# 图片解码加速
# 是否使用 OpenCV 加速图片解码（比 Pillow 快 2-3x）
USE_OPENCV_DECODE = True

# 支持的图片格式
IMAGE_EXTENSIONS = {".webp", ".jpg", ".jpeg", ".png", ".bmp"}

# 日志详细程度
VERBOSE = True

# ==============================================================================
# 4. 算法通用配置
# ==============================================================================

# 目标图片数量（每个 Post 最多保留多少张）
# 注意：某些动态算法 (Adaptive/Spotlight) 可能会忽略此限制
TARGET_COUNT = 50

# 默认清洗算法
# 可选值:
#   - "hierarchical" : 层次聚类 (Time-Constrained Hierarchical)
#   - "kmeans"       : K-Means 全局聚类
#   - "twostage"     : Two-Stage 两级采样
#   - "shot"         : Shot-Aware 镜头感知
#   - "spotlight"    : Spotlight 聚光灯 (重点推荐)
#   - "adaptive"     : Adaptive 动态叙事流 (V1)
#   - "adaptive_v2"  : Adaptive 双层级叙事流 (V2) (重点推荐)
DEFAULT_CLEANER_ALGORITHM = "adaptive_v3"

# 聚类选择策略 (仅适用于 Hierarchical/KMeans)
#   - "score"    : 选美学评分最高的（默认）
#   - "centroid" : 选距离聚类中心最近的
#   - "middle"   : 选时间中点
DEFAULT_SELECTION_STRATEGY = "score"

# ==============================================================================
# 5. 各算法特定参数
# ==============================================================================

# --- K-Means 全局聚类 ---
KMEANS_RANDOM_STATE = 42

# --- Two-Stage 两级采样 ---
# 期望识别的主要场景数量
TWOSTAGE_N_SCENES = 15

# --- Shot-Aware 镜头感知 ---
# 切镜阈值 (越低越不敏感，越高越敏感)
SHOT_CUT_THRESHOLD = 0.75

# --- Spotlight 聚光灯策略 ---
# "少即是多"：选 3-7 个核心场景，形成连环画
SPOTLIGHT_MIN_SCENES = 5
SPOTLIGHT_MAX_SCENES = 9
SPOTLIGHT_MACRO_SEGMENTS = 17  # 宏观分割段数

# --- Adaptive 动态叙事流 (V1) ---
# 自动寻找最佳场景数 K 的搜索范围
ADAPTIVE_MIN_K = 12
ADAPTIVE_MAX_K = 40

# 触发 Burst 模式的密度倍率 (相对于全局平均)
# 越高越难触发连拍，越低越容易连拍
ADAPTIVE_BURST_RATIO = 1.1

# 判定为静态场景的密度倍率
# 低于此倍率则只保留一张
ADAPTIVE_STATIC_RATIO = 0.8

# --- Adaptive V2 双层级叙事流 ---
# 1. 第一层漏斗：红框清洗
# 相邻帧相似度大于此值视为"红框冗余"(AI生成的同构废片)，强制剔除
# 0.96 是经验值，针对 AI 生成微小变体
ADAPTIVE_V2_DEDUP_THRESHOLD = 0.94

# 2. 最终采样：Burst 触发门槛
# 可以比 V1 稍微降低，因为数据已经经过红框清洗，信噪比更高
ADAPTIVE_V2_BURST_RATIO = 1.3

# --- Adaptive V3 三档密度感知叙事流 ---
# 1. 第一层漏斗：红框清洗（同V2）
ADAPTIVE_V3_DEDUP_THRESHOLD = 0.94

# 2. 三档分级阈值
# 静态场景阈值（低于此值保留1张）
ADAPTIVE_V3_STATIC_RATIO = 0.9

# 高动态场景阈值（高于此值触发Burst，保留4张）
ADAPTIVE_V3_BURST_RATIO = 1.35

# ==============================================================================
# 6. 工具函数
# ==============================================================================

def validate_config():
    """验证配置有效性"""
    errors = []

    if not torch.cuda.is_available():
        print("⚠️ 警告: CUDA 不可用，将使用 CPU（速度会非常慢）")

    if DATA_ROOT.name == "gallery_YYYYMMDD":
        errors.append("请在 config.py 中设置正确的 DATA_ROOT 路径")
    elif not DATA_ROOT.exists():
        errors.append(f"数据路径不存在: {DATA_ROOT}")

    if errors:
        print("\n❌ 配置错误:")
        for e in errors:
            print(f"   - {e}")
        return False

    return True

if __name__ == "__main__":
    print("=" * 60)
    print("🔧 配置检查")
    print("=" * 60)
    print(f"数据路径: {DATA_ROOT}")
    print(f"输出路径: {SELECTED_OUTPUT_ROOT}")
    print(f"设备环境: {DEVICE}")
    print(f"默认算法: {DEFAULT_CLEANER_ALGORITHM}")
    print("-" * 60)

    if DEVICE == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        mem = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"显存: {mem:.1f} GB")

    print()
    if validate_config():
        print("✅ 配置验证通过")
    print("=" * 60)
