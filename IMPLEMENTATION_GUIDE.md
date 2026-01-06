# AI 图集图像精简 - 实现与部署指南

## 目录

1. [环境准备](#1-环境准备)
2. [项目结构](#2-项目结构)
3. [代码实现详解](#3-代码实现详解)
4. [运行流程](#4-运行流程)
5. [常见问题与解决](#5-常见问题与解决)
6. [性能优化建议](#6-性能优化建议)
7. [参数调优指南](#7-参数调优指南)

---

## 1. 环境准备

### 1.1 系统要求

| 项目 | 最低要求 | 推荐配置 |
|------|---------|---------|
| 操作系统 | Windows 10/11, Linux | Windows 11 |
| Python | 3.9+ | 3.10 或 3.11 |
| GPU | NVIDIA GTX 1060 6GB | RTX 3060 12GB+ |
| CUDA | 11.8+ | 12.1 |
| 内存 | 8GB | 16GB+ |
| 硬盘 | 10GB 可用空间 | SSD 推荐 |

### 1.2 创建虚拟环境

```powershell
# 进入项目目录
cd D:\workspace\clip

# 创建虚拟环境
python -m venv .venv

# 激活虚拟环境 (Windows PowerShell)
.\.venv\Scripts\Activate.ps1

# 激活虚拟环境 (Windows CMD)
.\.venv\Scripts\activate.bat

# 激活虚拟环境 (Linux/Mac)
source .venv/bin/activate
```

### 1.3 安装依赖

#### ⚠️ 关键步骤：安装 CUDA 版 PyTorch

**不要直接 `pip install torch`！** 这会安装 CPU 版本。

```powershell
# 步骤 1：确认 CUDA 版本
nvidia-smi
# 查看右上角显示的 CUDA Version

# 步骤 2：根据 CUDA 版本选择安装命令

# CUDA 12.1+ (推荐)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# CUDA 11.8
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# 步骤 3：安装其他依赖
pip install transformers pillow numpy scikit-learn huggingface_hub safetensors tqdm
```

#### 验证 GPU 是否生效

```python
import torch
print(f"PyTorch 版本: {torch.__version__}")
print(f"CUDA 可用: {torch.cuda.is_available()}")
print(f"CUDA 版本: {torch.version.cuda}")
print(f"GPU 名称: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A'}")
print(f"GPU 显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB" if torch.cuda.is_available() else "N/A")
```

**期望输出：**
```
PyTorch 版本: 2.x.x+cu121
CUDA 可用: True
CUDA 版本: 12.1
GPU 名称: NVIDIA GeForce RTX 3060
GPU 显存: 12.0 GB
```

如果 `CUDA 可用: False`，说明安装了 CPU 版本，需要卸载重装：
```powershell
pip uninstall torch torchvision
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

### 1.4 模型下载

首次运行时，模型会自动从 HuggingFace 下载：

| 模型 | 大小 | 用途 |
|------|------|------|
| `openai/clip-vit-large-patch14` | ~1.7 GB | 图像特征提取 |
| `RE-N-Y/aesthetic-shadow-v2` | ~4 MB | 美学评分 |

**下载位置：** `~/.cache/huggingface/` 或 `C:\Users\用户名\.cache\huggingface\`

**网络问题解决：**
```powershell
# 使用镜像源（如果官方源慢）
$env:HF_ENDPOINT = "https://hf-mirror.com"

# 或者手动下载后指定本地路径
```

---

## 2. 项目结构

### 2.1 代码文件结构

```
D:\workspace\clip\
├── .venv/                      # Python 虚拟环境
├── agent/                      # (已存在的文件夹)
├── src/                        # 源代码目录
│   ├── __init__.py
│   ├── aesthetic_model.py      # 美学模型定义
│   ├── step1_generator.py      # 特征提取脚本
│   ├── step2_cleaner.py        # 清洗筛选脚本
│   ├── batch_process.py        # 批量处理脚本
│   └── utils.py                # 工具函数
├── config.py                   # 配置文件
├── PROJECT_WORKFLOW.md         # 工作流文档
├── IMPLEMENTATION_GUIDE.md     # 本文档
└── requirements.txt            # 依赖列表
```

### 2.2 数据文件结构

```
D:\workspace\gallery_data\                # 数据根目录（示例）
├── post_001_某图集名/
│   ├── 001.jpg
│   ├── 002.jpg
│   ├── ...
│   ├── 500.jpg
│   ├── vectors.npz             # [生成] CLIP 向量
│   ├── scores.json             # [生成] 美学评分
│   └── selected/               # [生成] 清洗结果
│       ├── 003.jpg
│       ├── 015.jpg
│       └── ...
├── post_002_另一个图集/
│   └── ...
└── ...
```

---

## 3. 代码实现详解

### 3.1 配置文件 (`config.py`)

```python
"""
全局配置文件
"""
from pathlib import Path

# ==================== 路径配置 ====================
# 数据根目录（包含所有 Post 文件夹）
DATA_ROOT = Path(r"D:\workspace\gallery_data")

# 输出子文件夹名称
OUTPUT_FOLDER_NAME = "selected"

# ==================== 模型配置 ====================
# CLIP 模型
CLIP_MODEL_NAME = "openai/clip-vit-large-patch14"

# 美学模型
AESTHETIC_MODEL_REPO = "RE-N-Y/aesthetic-shadow-v2"
AESTHETIC_MODEL_FILE = "model.safetensors"

# ==================== 处理配置 ====================
# 目标图片数量
TARGET_COUNT = 50

# 支持的图片格式
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# 批处理大小（根据显存调整，12GB 显存建议 16-32）
BATCH_SIZE = 16

# ==================== 元数据文件名 ====================
VECTORS_FILE = "vectors.npz"
SCORES_FILE = "scores.json"

# ==================== 设备配置 ====================
import torch
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
```

### 3.2 美学模型定义 (`src/aesthetic_model.py`)

```python
"""
Aesthetic Shadow V2 模型定义
基于 CLIP embedding 的美学评分模型
"""
import torch
import torch.nn as nn
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

class AestheticShadowV2(nn.Module):
    """
    美学评分模型
    输入: 768 维归一化 CLIP 向量
    输出: 0-10 的美学评分
    """
    
    def __init__(self, input_size: int = 768):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_size, 1024),
            nn.Dropout(0.2),
            nn.GELU(),
            nn.Linear(1024, 128),
            nn.Dropout(0.2),
            nn.GELU(),
            nn.Linear(128, 64),
            nn.Dropout(0.1),
            nn.GELU(),
            nn.Linear(64, 16),
            nn.Linear(16, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 形状为 (batch_size, 768) 的归一化 CLIP 向量
            
        Returns:
            形状为 (batch_size, 1) 的评分
        """
        return self.mlp(x)

    @classmethod
    def from_pretrained(cls, device: str = "cuda") -> "AestheticShadowV2":
        """
        从 HuggingFace 加载预训练权重
        
        Args:
            device: 运行设备 ("cuda" 或 "cpu")
            
        Returns:
            加载好权重的模型实例
        """
        # 自动下载权重文件
        model_path = hf_hub_download(
            repo_id="RE-N-Y/aesthetic-shadow-v2",
            filename="model.safetensors"
        )
        
        # 初始化模型
        model = cls()
        
        # 加载权重
        state_dict = load_file(model_path)
        model.load_state_dict(state_dict)
        
        # 移动到指定设备并设为评估模式
        model.to(device)
        model.eval()
        
        return model
```

### 3.3 工具函数 (`src/utils.py`)

```python
"""
工具函数集合
"""
import os
import json
import numpy as np
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from PIL import Image

import sys
sys.path.append(str(Path(__file__).parent.parent))
from config import IMAGE_EXTENSIONS, VECTORS_FILE, SCORES_FILE

def get_image_files(folder: Path, sorted_by_name: bool = True) -> List[Path]:
    """
    获取文件夹中的所有图片文件
    
    Args:
        folder: 文件夹路径
        sorted_by_name: 是否按文件名排序（情节顺序）
        
    Returns:
        图片文件路径列表
    """
    files = [
        f for f in folder.iterdir()
        if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
    ]
    
    if sorted_by_name:
        # 智能排序：支持数字排序（001, 002... 而不是 1, 10, 11, 2...）
        files.sort(key=lambda x: (
            # 尝试提取数字前缀进行排序
            int(''.join(filter(str.isdigit, x.stem)) or 0),
            x.stem
        ))
    
    return files

def load_existing_vectors(folder: Path) -> Dict[str, np.ndarray]:
    """
    加载已存在的向量文件
    
    Args:
        folder: Post 文件夹路径
        
    Returns:
        {文件名: 向量} 字典
    """
    npz_path = folder / VECTORS_FILE
    if not npz_path.exists():
        return {}
    
    with np.load(npz_path) as data:
        return {k: data[k] for k in data.files}

def load_existing_scores(folder: Path) -> Dict[str, float]:
    """
    加载已存在的评分文件
    
    Args:
        folder: Post 文件夹路径
        
    Returns:
        {文件名: 评分} 字典
    """
    json_path = folder / SCORES_FILE
    if not json_path.exists():
        return {}
    
    with open(json_path, 'r', encoding='utf-8') as f:
        return json.load(f)

def save_vectors(folder: Path, vectors: Dict[str, np.ndarray]) -> None:
    """
    保存向量到 npz 文件
    
    Args:
        folder: Post 文件夹路径
        vectors: {文件名: 向量} 字典
    """
    npz_path = folder / VECTORS_FILE
    np.savez_compressed(npz_path, **vectors)

def save_scores(folder: Path, scores: Dict[str, float]) -> None:
    """
    保存评分到 json 文件
    
    Args:
        folder: Post 文件夹路径
        scores: {文件名: 评分} 字典
    """
    json_path = folder / SCORES_FILE
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(scores, f, indent=2, ensure_ascii=False)

def safe_load_image(path: Path) -> Optional[Image.Image]:
    """
    安全加载图片，处理损坏文件
    
    Args:
        path: 图片路径
        
    Returns:
        PIL Image 对象，加载失败返回 None
    """
    try:
        img = Image.open(path)
        img.load()  # 强制加载，检测损坏
        
        # 转换为 RGB（处理 RGBA、灰度图等）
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
        Post 文件夹路径列表
    """
    return [
        f for f in data_root.iterdir()
        if f.is_dir() and not f.name.startswith('.')
    ]
```

### 3.4 特征提取脚本 (`src/step1_generator.py`)

```python
"""
Step 1: 特征提取与评分生成
GPU 密集型任务
"""
import sys
from pathlib import Path

# 添加项目根目录到路径
sys.path.append(str(Path(__file__).parent.parent))

import torch
import numpy as np
from PIL import Image
from tqdm import tqdm
from transformers import CLIPProcessor, CLIPModel

from config import CLIP_MODEL_NAME, DEVICE, BATCH_SIZE
from src.aesthetic_model import AestheticShadowV2
from src.utils import (
    get_image_files, 
    load_existing_vectors, 
    load_existing_scores,
    save_vectors, 
    save_scores,
    safe_load_image
)

class FeatureGenerator:
    """特征生成器"""
    
    def __init__(self):
        print("=" * 50)
        print(f"初始化特征生成器 (设备: {DEVICE})")
        print("=" * 50)
        
        # 加载 CLIP 模型
        print("📦 加载 CLIP 模型...")
        self.clip_model = CLIPModel.from_pretrained(CLIP_MODEL_NAME).to(DEVICE)
        self.processor = CLIPProcessor.from_pretrained(CLIP_MODEL_NAME)
        self.clip_model.eval()
        
        # 加载美学模型
        print("📦 加载 Aesthetic Shadow-v2 模型...")
        self.aes_model = AestheticShadowV2.from_pretrained(DEVICE)
        
        print("✅ 模型加载完成\n")
    
    def extract_features(self, images: list) -> torch.Tensor:
        """
        批量提取 CLIP 特征
        
        Args:
            images: PIL Image 列表
            
        Returns:
            归一化后的特征向量 (batch_size, 768)
        """
        inputs = self.processor(
            images=images, 
            return_tensors="pt", 
            padding=True
        ).to(DEVICE)
        
        with torch.no_grad():
            features = self.clip_model.get_image_features(**inputs)
            # 归一化（重要！）
            features = features / features.norm(p=2, dim=-1, keepdim=True)
            
        return features
    
    def compute_scores(self, features: torch.Tensor) -> torch.Tensor:
        """
        批量计算美学评分
        
        Args:
            features: 归一化后的 CLIP 特征
            
        Returns:
            评分向量 (batch_size,)
        """
        with torch.no_grad():
            scores = self.aes_model(features)
        return scores.squeeze(-1)
    
    def process_folder(self, folder: Path) -> dict:
        """
        处理单个 Post 文件夹
        
        Args:
            folder: Post 文件夹路径
            
        Returns:
            处理统计信息
        """
        print(f"\n📂 处理: {folder.name}")
        
        # 获取图片列表
        image_files = get_image_files(folder)
        if not image_files:
            print("   ⚠️ 未找到图片文件")
            return {"status": "skip", "reason": "no_images"}
        
        print(f"   找到 {len(image_files)} 张图片")
        
        # 加载已有数据（增量更新）
        existing_vectors = load_existing_vectors(folder)
        existing_scores = load_existing_scores(folder)
        
        # 筛选需要处理的图片
        to_process = []
        for img_path in image_files:
            fname = img_path.name
            if fname not in existing_vectors or fname not in existing_scores:
                to_process.append(img_path)
        
        if not to_process:
            print("   ✅ 所有图片已处理，跳过")
            return {"status": "skip", "reason": "all_processed"}
        
        print(f"   需处理 {len(to_process)} 张新图片")
        
        # 准备结果容器
        new_vectors = dict(existing_vectors)
        new_scores = dict(existing_scores)
        
        # 批量处理
        batch_images = []
        batch_names = []
        processed = 0
        failed = 0
        
        pbar = tqdm(to_process, desc="   提取特征", unit="张")
        
        for img_path in pbar:
            img = safe_load_image(img_path)
            if img is None:
                failed += 1
                continue
            
            batch_images.append(img)
            batch_names.append(img_path.name)
            
            # 达到批量大小或最后一批
            if len(batch_images) >= BATCH_SIZE:
                self._process_batch(
                    batch_images, batch_names, 
                    new_vectors, new_scores
                )
                processed += len(batch_images)
                batch_images = []
                batch_names = []
        
        # 处理剩余的
        if batch_images:
            self._process_batch(
                batch_images, batch_names, 
                new_vectors, new_scores
            )
            processed += len(batch_images)
        
        # 保存结果
        save_vectors(folder, new_vectors)
        save_scores(folder, new_scores)
        
        print(f"   ✅ 完成: 处理 {processed} 张, 失败 {failed} 张")
        
        return {
            "status": "success",
            "processed": processed,
            "failed": failed,
            "total_vectors": len(new_vectors)
        }
    
    def _process_batch(
        self, 
        images: list, 
        names: list, 
        vectors_dict: dict, 
        scores_dict: dict
    ) -> None:
        """处理单个批次"""
        try:
            # 提取特征
            features = self.extract_features(images)
            
            # 计算评分
            scores = self.compute_scores(features)
            
            # 存储结果
            features_np = features.cpu().numpy().astype(np.float16)
            scores_np = scores.cpu().numpy()
            
            for i, name in enumerate(names):
                vectors_dict[name] = features_np[i]
                scores_dict[name] = float(scores_np[i])
                
        except Exception as e:
            print(f"\n   ❌ 批处理错误: {e}")

def process_single_folder(folder_path: str) -> None:
    """处理单个文件夹的入口函数"""
    folder = Path(folder_path)
    if not folder.exists():
        print(f"❌ 文件夹不存在: {folder}")
        return
    
    generator = FeatureGenerator()
    generator.process_folder(folder)

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="提取图片特征和美学评分")
    parser.add_argument("folder", help="Post 文件夹路径")
    args = parser.parse_args()
    
    process_single_folder(args.folder)
```

### 3.5 清洗筛选脚本 (`src/step2_cleaner.py`)

```python
"""
Step 2: 聚类与清洗
CPU 任务，毫秒级完成
"""
import sys
from pathlib import Path
import shutil

sys.path.append(str(Path(__file__).parent.parent))

import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.neighbors import kneighbors_graph

from config import TARGET_COUNT, OUTPUT_FOLDER_NAME
from src.utils import (
    get_image_files,
    load_existing_vectors,
    load_existing_scores
)

class PostCleaner:
    """Post 清洗器"""
    
    def __init__(self, target_count: int = TARGET_COUNT):
        self.target_count = target_count
    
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
            处理结果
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
        print(f"   有效图片: {n_valid} 张")
        
        if n_valid <= self.target_count:
            print(f"   ✅ 图片数量 <= {self.target_count}，无需清洗")
            return {
                "status": "skip", 
                "reason": "below_target",
                "count": n_valid
            }
        
        # 构建向量矩阵
        X = np.vstack(valid_vectors)
        
        # 带时间约束的层次聚类
        print(f"   📊 聚类到 {self.target_count} 个分组...")
        selected_indices = self._cluster_and_select(X, valid_scores)
        
        # 获取选中的文件
        selected_files = [valid_files[i] for i in selected_indices]
        
        # 按文件名排序恢复情节顺序
        selected_files.sort(key=lambda x: x.name)
        
        print(f"   📋 选中 {len(selected_files)} 张图片")
        
        # 复制文件
        if copy_files and not dry_run:
            output_dir = folder / OUTPUT_FOLDER_NAME
            output_dir.mkdir(exist_ok=True)
            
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
            print("   选中的文件:")
            for f in selected_files[:10]:
                print(f"      - {f.name}")
            if len(selected_files) > 10:
                print(f"      ... 共 {len(selected_files)} 张")
        
        return {
            "status": "success",
            "original_count": n_valid,
            "selected_count": len(selected_files),
            "selected_files": [f.name for f in selected_files]
        }
    
    def _cluster_and_select(
        self, 
        X: np.ndarray, 
        scores: list
    ) -> list:
        """
        执行聚类并选择代表图片
        
        Args:
            X: 向量矩阵 (N, 768)
            scores: 美学评分列表
            
        Returns:
            选中的图片索引列表
        """
        N = len(X)
        
        # 构建连接矩阵（只允许相邻图片合并）
        connectivity = kneighbors_graph(
            np.array(range(N)).reshape(-1, 1),
            n_neighbors=2,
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
        
        # 每个聚类中选择美学评分最高的图片
        selected_indices = []
        
        for cluster_id in range(self.target_count):
            # 找到属于该聚类的所有图片
            member_indices = np.where(labels == cluster_id)[0]
            
            if len(member_indices) == 0:
                continue
            
            # 选择评分最高的
            best_idx = None
            best_score = -999.0
            
            for idx in member_indices:
                if scores[idx] > best_score:
                    best_score = scores[idx]
                    best_idx = idx
            
            if best_idx is not None:
                selected_indices.append(best_idx)
        
        return selected_indices

def clean_single_folder(folder_path: str, target: int = TARGET_COUNT) -> None:
    """清洗单个文件夹的入口函数"""
    folder = Path(folder_path)
    if not folder.exists():
        print(f"❌ 文件夹不存在: {folder}")
        return
    
    cleaner = PostCleaner(target_count=target)
    cleaner.clean_folder(folder)

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="清洗 Post 图片")
    parser.add_argument("folder", help="Post 文件夹路径")
    parser.add_argument("-n", "--target", type=int, default=TARGET_COUNT,
                        help=f"目标图片数量 (默认: {TARGET_COUNT})")
    parser.add_argument("--dry-run", action="store_true",
                        help="模拟运行，不复制文件")
    
    args = parser.parse_args()
    
    cleaner = PostCleaner(target_count=args.target)
    cleaner.clean_folder(Path(args.folder), dry_run=args.dry_run)
```

### 3.6 批量处理脚本 (`src/batch_process.py`)

```python
"""
批量处理所有 Post 文件夹
"""
import sys
from pathlib import Path
from datetime import datetime

sys.path.append(str(Path(__file__).parent.parent))

from config import DATA_ROOT, TARGET_COUNT
from src.step1_generator import FeatureGenerator
from src.step2_cleaner import PostCleaner
from src.utils import get_post_folders, get_image_files

def batch_process(
    data_root: Path = DATA_ROOT,
    target_count: int = TARGET_COUNT,
    skip_existing: bool = True,
    step: str = "all"  # "all", "generate", "clean"
) -> None:
    """
    批量处理所有 Post
    
    Args:
        data_root: 数据根目录
        target_count: 目标图片数量
        skip_existing: 是否跳过已处理的文件夹
        step: 执行步骤
    """
    print("=" * 60)
    print(f"批量处理开始: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"数据目录: {data_root}")
    print(f"目标数量: {target_count}")
    print("=" * 60)
    
    # 获取所有 Post 文件夹
    folders = get_post_folders(data_root)
    print(f"\n找到 {len(folders)} 个 Post 文件夹\n")
    
    if not folders:
        print("未找到任何 Post 文件夹")
        return
    
    # Step 1: 特征提取
    if step in ("all", "generate"):
        print("\n" + "=" * 60)
        print("📊 Step 1: 特征提取与评分")
        print("=" * 60)
        
        generator = FeatureGenerator()
        
        for i, folder in enumerate(folders, 1):
            print(f"\n[{i}/{len(folders)}]", end="")
            generator.process_folder(folder)
    
    # Step 2: 清洗
    if step in ("all", "clean"):
        print("\n" + "=" * 60)
        print("🧹 Step 2: 聚类与清洗")
        print("=" * 60)
        
        cleaner = PostCleaner(target_count=target_count)
        
        stats = {"success": 0, "skip": 0, "error": 0}
        
        for i, folder in enumerate(folders, 1):
            print(f"\n[{i}/{len(folders)}]", end="")
            result = cleaner.clean_folder(folder)
            stats[result.get("status", "error")] += 1
        
        print("\n" + "=" * 60)
        print("📈 处理统计:")
        print(f"   成功: {stats['success']}")
        print(f"   跳过: {stats['skip']}")
        print(f"   错误: {stats['error']}")
    
    print("\n" + "=" * 60)
    print(f"批量处理完成: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="批量处理所有 Post")
    parser.add_argument("-d", "--data-root", type=str, default=str(DATA_ROOT),
                        help="数据根目录")
    parser.add_argument("-n", "--target", type=int, default=TARGET_COUNT,
                        help="目标图片数量")
    parser.add_argument("-s", "--step", choices=["all", "generate", "clean"],
                        default="all", help="执行步骤")
    
    args = parser.parse_args()
    
    batch_process(
        data_root=Path(args.data_root),
        target_count=args.target,
        step=args.step
    )
```

---

## 4. 运行流程

### 4.1 单个 Post 处理

```powershell
# 激活虚拟环境
cd D:\workspace\clip
.\.venv\Scripts\Activate.ps1

# Step 1: 提取特征（GPU）
python -m src.step1_generator "D:\workspace\gallery_data\post_001_某图集"

# Step 2: 清洗筛选（CPU）
python -m src.step2_cleaner "D:\workspace\gallery_data\post_001_某图集"

# 可选：指定目标数量
python -m src.step2_cleaner "D:\workspace\gallery_data\post_001_某图集" -n 80

# 可选：模拟运行（不复制文件）
python -m src.step2_cleaner "D:\workspace\gallery_data\post_001_某图集" --dry-run
```

### 4.2 批量处理

```powershell
# 处理所有 Post（完整流程）
python -m src.batch_process

# 只执行特征提取
python -m src.batch_process -s generate

# 只执行清洗
python -m src.batch_process -s clean

# 指定数据目录和目标数量
python -m src.batch_process -d "D:\workspace\gallery_data" -n 60
```

### 4.3 运行时间预估

| Post 大小 | Step 1 (GPU) | Step 2 (CPU) | 总计 |
|-----------|-------------|--------------|------|
| 50 张 | ~3 秒 | <0.1 秒 | ~3 秒 |
| 200 张 | ~10 秒 | ~0.1 秒 | ~10 秒 |
| 500 张 | ~25 秒 | ~0.2 秒 | ~25 秒 |
| 1000 张 | ~50 秒 | ~0.5 秒 | ~50 秒 |

---

## 5. 常见问题与解决

### 5.1 CUDA 相关

**问题：`torch.cuda.is_available()` 返回 `False`**

```powershell
# 检查 PyTorch 版本
python -c "import torch; print(torch.__version__)"

# 如果是 cpu 版本（不含 +cu121），需要重装
pip uninstall torch torchvision
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

**问题：CUDA out of memory**

```python
# 在 config.py 中减小批处理大小
BATCH_SIZE = 8  # 从 16 减小到 8
```

### 5.2 模型下载

**问题：HuggingFace 下载慢或失败**

```powershell
# 方法 1：使用镜像
$env:HF_ENDPOINT = "https://hf-mirror.com"
python -m src.step1_generator "..."

# 方法 2：手动下载后放到缓存目录
# CLIP: ~/.cache/huggingface/hub/models--openai--clip-vit-large-patch14/
# Aesthetic: ~/.cache/huggingface/hub/models--RE-N-Y--aesthetic-shadow-v2/
```

### 5.3 图片问题

**问题：部分图片无法加载**

- 脚本会自动跳过损坏的图片
- 查看控制台的 `⚠️ 无法加载图片` 警告
- 检查原始文件是否完整

**问题：图片格式不支持**

```python
# 在 config.py 中添加格式
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}
```

### 5.4 聚类问题

**问题：选出的图片跳跃太大 / 情节不连贯**

```powershell
# 增加目标数量
python -m src.step2_cleaner "..." -n 80
```

**问题：太多相似图片被保留**

```powershell
# 减少目标数量
python -m src.step2_cleaner "..." -n 30
```

---

## 6. 性能优化建议

### 6.1 显存优化

```python
# 1. 减小批处理大小
BATCH_SIZE = 8

# 2. 使用半精度推理（在 step1_generator.py 中）
self.clip_model = self.clip_model.half()  # FP16

# 3. 及时清理显存
torch.cuda.empty_cache()
```

### 6.2 速度优化

```python
# 1. 增大批处理大小（显存允许时）
BATCH_SIZE = 32

# 2. 使用多进程加载图片（在 utils.py 中）
from concurrent.futures import ThreadPoolExecutor

def load_images_parallel(paths, max_workers=4):
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        return list(executor.map(safe_load_image, paths))
```

### 6.3 存储优化

```python
# 向量使用 float16 存储（默认已启用）
embedding = features.cpu().numpy().astype(np.float16)

# 每张图的向量大小：768 × 2 bytes = 1.5 KB
# 1000 张图：约 1.5 MB
```

---

## 7. 参数调优指南

### 7.1 目标数量 (`TARGET_COUNT`)

| 场景 | 建议值 | 说明 |
|------|--------|------|
| 高压缩率 | 30-40 | 只保留关键帧 |
| **默认** | **50** | 平衡压缩与完整性 |
| 保留更多细节 | 60-80 | 牺牲压缩率换完整性 |
| 轻微清洗 | 100+ | 只去除最冗余的 |

### 7.2 聚类参数

```python
# 在 step2_cleaner.py 中可调整

# linkage 方法
# 'ward': 最小化簇内方差（默认，推荐）
# 'complete': 最大距离
# 'average': 平均距离
# 'single': 最小距离

clustering = AgglomerativeClustering(
    n_clusters=self.target_count,
    connectivity=connectivity,
    linkage='ward'  # 可尝试其他方法
)
```

### 7.3 备选筛选策略

如果觉得美学评分不准确，可以切换到其他策略：

```python
# 策略 A：距离聚类中心最近（当前默认备选）
centroid = np.mean(X[member_indices], axis=0)
distances = np.linalg.norm(X[member_indices] - centroid, axis=1)
best_idx = member_indices[np.argmin(distances)]

# 策略 B：选取时间中点
mid = len(member_indices) // 2
best_idx = member_indices[mid]

# 策略 C：混合策略（评分 + 位置加权）
position_weight = 0.3
score_weight = 0.7
# ... 自定义逻辑
```

---

## 附录：完整文件创建清单

创建以下文件即可运行项目：

1. `config.py` - 配置文件
2. `src/__init__.py` - 空文件
3. `src/aesthetic_model.py` - 美学模型
4. `src/utils.py` - 工具函数
5. `src/step1_generator.py` - 特征提取
6. `src/step2_cleaner.py` - 清洗筛选
7. `src/batch_process.py` - 批量处理

---

*文档创建时间：2025-12-24*
