"""
工具函数集合
"""
import os
import json
import numpy as np
import cv2
from pathlib import Path
from typing import List, Dict, Optional, Set, Tuple
from PIL import Image

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import IMAGE_EXTENSIONS, VECTORS_SUFFIX, SCORES_SUFFIX, SELECTED_OUTPUT_ROOT, DATA_ROOT, USE_OPENCV_DECODE


def get_post_id(folder: Path) -> str:
    """
    获取 Post ID（文件夹名称）
    
    Args:
        folder: Post 文件夹路径
        
    Returns:
        Post ID 字符串
    """
    return folder.name


def get_selected_output_folder(input_folder: Path) -> Path:
    """
    获取清洗后图片的输出路径
    
    保持与 DATA_ROOT 相同的相对结构
    例如: H:\data\1\3463222 -> F:\output\1_selected\3463222
    
    Args:
        input_folder: 输入的 Post 文件夹路径
        
    Returns:
        清洗后图片的输出文件夹路径
    """
    try:
        relative_path = input_folder.relative_to(DATA_ROOT)
        output_folder = SELECTED_OUTPUT_ROOT / relative_path
    except ValueError:
        # 如果不在 DATA_ROOT 下，直接用文件夹名
        output_folder = SELECTED_OUTPUT_ROOT / input_folder.name
    
    return output_folder


def get_vectors_path(input_folder: Path) -> Path:
    """
    获取向量文件路径
    
    保存在原始 Post 文件夹中
    格式: {input_folder}/{PostID}_vectors.npz
    """
    post_id = get_post_id(input_folder)
    return input_folder / f"{post_id}{VECTORS_SUFFIX}"


def get_scores_path(input_folder: Path) -> Path:
    """
    获取评分文件路径
    
    保存在原始 Post 文件夹中
    格式: {input_folder}/{PostID}_scores.json
    """
    post_id = get_post_id(input_folder)
    return input_folder / f"{post_id}{SCORES_SUFFIX}"


def get_image_index(path: Path) -> int:
    """
    从文件名提取序号
    
    文件名格式: {PostID}_{序号}.{格式}
    例如: 3463222_0.webp -> 0
          3463222_74.webp -> 74
    
    Args:
        path: 图片路径
        
    Returns:
        序号数字
    """
    try:
        return int(path.stem.split('_')[-1])
    except (ValueError, IndexError):
        return 0


def get_image_files(folder: Path, sorted_by_index: bool = True) -> List[Path]:
    """
    获取文件夹中的所有图片文件，按情节顺序排序
    支持同名不同格式的去重（优先级: webp > png > jpg）
    
    Args:
        folder: 文件夹路径
        sorted_by_index: 是否按序号数字排序（情节顺序）
        
    Returns:
        图片文件路径列表（去重后）
    """
    files = [
        f for f in folder.iterdir()
        if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
    ]
    
    if sorted_by_index:
        # 按序号数字排序（而非字符串排序）
        files.sort(key=get_image_index)
        
        # 同名去重：按 webp > png > jpg 优先级
        format_priority = {'.webp': 0, '.png': 1, '.jpg': 2, '.jpeg': 2, '.bmp': 3}
        deduplicated = {}
        
        for f in files:
            idx = get_image_index(f)
            ext = f.suffix.lower()
            priority = format_priority.get(ext, 99)
            
            # 如果该序号还未记录，或当前格式优先级更高，则保留
            if idx not in deduplicated or priority < format_priority.get(deduplicated[idx].suffix.lower(), 99):
                deduplicated[idx] = f
        
        # 按序号重新排序
        files = [deduplicated[idx] for idx in sorted(deduplicated.keys())]
    
    return files


def load_existing_vectors(input_folder: Path) -> Dict[str, np.ndarray]:
    """
    加载已存在的向量文件
    
    Args:
        input_folder: Post 输入文件夹路径
        
    Returns:
        {文件名: 向量} 字典
    """
    npz_path = get_vectors_path(input_folder)
    if not npz_path.exists():
        return {}
    
    try:
        with np.load(npz_path) as data:
            return {k: data[k] for k in data.files}
    except Exception as e:
        print(f"⚠️ 加载向量文件失败 {npz_path}: {e}")
        return {}


def load_existing_scores(input_folder: Path) -> Dict[str, float]:
    """
    加载已存在的评分文件
    
    Args:
        input_folder: Post 输入文件夹路径
        
    Returns:
        {文件名: 评分} 字典（不含 _meta）
    """
    json_path = get_scores_path(input_folder)
    if not json_path.exists():
        return {}
    
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        # 过滤掉 _meta 字段，只返回评分数据
        return {k: v for k, v in data.items() if not k.startswith('_')}
    except Exception as e:
        print(f"⚠️ 加载评分文件失败 {json_path}: {e}")
        return {}


def get_scores_model_info(input_folder: Path) -> Optional[str]:
    """
    获取评分文件的模型来源信息
    
    Args:
        input_folder: Post 输入文件夹路径
        
    Returns:
        模型名称，如果没有元数据则返回 None
    """
    json_path = get_scores_path(input_folder)
    if not json_path.exists():
        return None
    
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return data.get('_meta', {}).get('model')
    except Exception:
        return None


def save_vectors(input_folder: Path, vectors: Dict[str, np.ndarray]) -> Path:
    """
    保存向量到 npz 文件
    
    Args:
        input_folder: Post 输入文件夹路径
        vectors: {文件名: 向量} 字典
        
    Returns:
        保存的文件路径
    """
    npz_path = get_vectors_path(input_folder)
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(npz_path, **vectors)
    return npz_path


def save_scores(
    input_folder: Path, 
    scores: Dict[str, float],
    model_name: str = "unknown"
) -> Path:
    """
    保存评分到 json 文件（带模型来源标识）
    
    Args:
        input_folder: Post 输入文件夹路径
        scores: {文件名: 评分} 字典
        model_name: 评分模型名称（用于追溯来源）
        
    Returns:
        保存的文件路径
    
    文件格式:
    {
        "_meta": {
            "model": "laion-aesthetic-v2",
            "version": "1.0"
        },
        "image1.webp": 7.5,
        "image2.webp": 6.2,
        ...
    }
    """
    json_path = get_scores_path(input_folder)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    
    # 构建带元数据的结构
    data = {
        "_meta": {
            "model": model_name,
            "version": "1.0"
        }
    }
    data.update(scores)
    
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    
    return json_path


def safe_load_image(path: Path) -> Optional[Image.Image]:
    """
    安全加载图片，处理损坏文件
    可通过 config.USE_OPENCV_DECODE 选择使用 OpenCV 或 Pillow
    
    Args:
        path: 图片路径
        
    Returns:
        PIL Image 对象，加载失败返回 None
    """
    try:
        if USE_OPENCV_DECODE:
            # 使用 OpenCV 加载（比 PIL 快 2-3x）
            # cv2.imread 不支持中文路径，使用 imdecode 替代
            img_array = np.fromfile(str(path), dtype=np.uint8)
            img_bgr = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
            
            if img_bgr is not None:
                # BGR -> RGB -> PIL Image
                img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                return Image.fromarray(img_rgb)
            # OpenCV 加载失败，回退到 PIL
        
        # 使用 Pillow 加载
        img = Image.open(path)
        img.load()  # 强制加载，检测损坏
        if img.mode != 'RGB':
            img = img.convert('RGB')
        return img
        
    except Exception as e:
        print(f"⚠️ 无法加载图片 {path.name}: {e}")
        return None


def get_post_folders(data_root: Path) -> List[Path]:
    """
    获取数据根目录下的所有 Post 文件夹
    
    Args:
        data_root: 数据根目录
        
    Returns:
        Post 文件夹路径列表（按名称排序）
    """
    return sorted([
        f for f in data_root.iterdir()
        if f.is_dir() and not f.name.startswith('.')
    ])


def is_post_complete(folder: Path) -> bool:
    """
    检查 Post 是否下载完整
    
    Args:
        folder: Post 文件夹路径
        
    Returns:
        是否存在 _SUCCESS.txt 文件
    """
    return (folder / "_SUCCESS.txt").exists()


def has_metadata(input_folder: Path) -> bool:
    """
    检查 Post 是否已有处理元数据
    
    Args:
        input_folder: Post 输入文件夹路径
        
    Returns:
        是否同时存在向量和评分文件
    """
    return get_vectors_path(input_folder).exists() and get_scores_path(input_folder).exists()


def get_post_stats(folder: Path) -> dict:
    """
    获取 Post 的统计信息
    
    Args:
        folder: Post 文件夹路径
        
    Returns:
        统计信息字典
    """
    image_files = get_image_files(folder)
    vectors = load_existing_vectors(folder)
    scores = load_existing_scores(folder)
    
    return {
        "post_id": folder.name,
        "image_count": len(image_files),
        "vector_count": len(vectors),
        "score_count": len(scores),
        "is_complete": is_post_complete(folder),
        "has_metadata": has_metadata(folder),
        "needs_processing": len(image_files) > len(vectors) or len(image_files) > len(scores)
    }


if __name__ == "__main__":
    # 测试工具函数
    print("测试工具函数...")
    
    # 测试序号提取
    test_files = [
        Path("3463222_0.webp"),
        Path("3463222_1.webp"),
        Path("3463222_10.webp"),
        Path("3463222_2.webp"),
    ]
    
    sorted_files = sorted(test_files, key=get_image_index)
    print("排序测试:")
    for f in sorted_files:
        print(f"  {f.name} -> index {get_image_index(f)}")
