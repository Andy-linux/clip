"""
美学评分模块 - 可插拔接口设计

支持多种美学评分模型，也可以禁用美学评分：
1. LAION Aesthetic Predictor (推荐) - 基于 CLIP embedding 的轻量 MLP
2. shadowlilac/aesthetic-shadow - 完整 ViT 模型，直接输入图片
3. 禁用模式 - 不进行美学评分，使用几何中心策略

CLIP 向量是通用的：
- 使用 openai/clip-vit-large-patch14 提取的 768 维向量
- 可被多种下游模型复用（美学评分、相似度计算、聚类等）
"""
import os
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional, List, Union
import numpy as np

import torch
import torch.nn as nn


class BaseAestheticScorer(ABC):
    """美学评分器基类（抽象接口）"""
    
    @abstractmethod
    def score_from_embeddings(self, embeddings: torch.Tensor) -> torch.Tensor:
        """
        从 CLIP embedding 计算美学评分
        
        Args:
            embeddings: 归一化后的 CLIP 向量 (batch_size, embedding_dim)
            
        Returns:
            评分向量 (batch_size,)
        """
        pass
    
    @abstractmethod
    def score_from_images(self, images: list) -> torch.Tensor:
        """
        从图片直接计算美学评分
        
        Args:
            images: PIL Image 列表
            
        Returns:
            评分向量 (batch_size,)
        """
        pass
    
    @property
    @abstractmethod
    def uses_clip_embeddings(self) -> bool:
        """是否使用 CLIP embedding（而非直接处理图片）"""
        pass
    
    @property
    @abstractmethod
    def name(self) -> str:
        """模型名称"""
        pass


class DummyScorer(BaseAestheticScorer):
    """
    空评分器 - 不进行美学评分
    
    用于禁用美学评分功能时，返回固定分数。
    清洗时会使用几何中心策略替代。
    """
    
    def __init__(self, default_score: float = 5.0):
        self.default_score = default_score
    
    def score_from_embeddings(self, embeddings: torch.Tensor) -> torch.Tensor:
        return torch.full((embeddings.shape[0],), self.default_score, device=embeddings.device)
    
    def score_from_images(self, images: list) -> torch.Tensor:
        return torch.full((len(images),), self.default_score)
    
    @property
    def uses_clip_embeddings(self) -> bool:
        return True
    
    @property
    def name(self) -> str:
        return "disabled"


class LAIONAestheticPredictor(BaseAestheticScorer):
    """
    LAION Aesthetic Predictor
    
    轻量级 MLP 模型，输入 CLIP embedding 输出 0-10 评分。
    模型来源: https://github.com/christophschuhmann/improved-aesthetic-predictor
    
    优点:
    - 模型极小 (~1MB)
    - 推理极快（毫秒级）
    - 复用 CLIP embedding，无需重新编码图片
    
    缺点:
    - 针对真实照片训练，对动漫图可能不够准确
    """
    
    def __init__(self, model_path: str = None, device: str = "cuda"):
        """
        初始化 LAION 美学预测器
        
        Args:
            model_path: 模型权重路径。如果为 None，会自动下载。
            device: 运行设备
        """
        self.device = device
        
        # 模型结构（与官方一致）
        self.model = nn.Sequential(
            nn.Linear(768, 1024),
            nn.Dropout(0.2),
            nn.Linear(1024, 128),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.Dropout(0.1),
            nn.Linear(64, 16),
            nn.Linear(16, 1)
        )
        
        # 加载权重
        if model_path is None:
            model_path = self._download_weights()
        
        if model_path and os.path.exists(model_path):
            state_dict = torch.load(model_path, map_location=device, weights_only=True)
            # 处理完整模型的 state_dict（包含 vision_model + predictor layers）
            # 只提取 MLP 预测头的权重，并重新映射键名
            # "layers.0.weight" -> "0.weight"
            mlp_state_dict = {}
            for key, value in state_dict.items():
                if key.startswith("layers."):
                    # 移除 "layers." 前缀
                    new_key = key[len("layers."):]
                    mlp_state_dict[new_key] = value
            
            if mlp_state_dict:
                self.model.load_state_dict(mlp_state_dict)
                print(f"   ✅ 加载 LAION Aesthetic 权重: {model_path}")
            else:
                # 如果没有 layers. 前缀，尝试直接加载（旧格式）
                self.model.load_state_dict(state_dict)
                print(f"   ✅ 加载 LAION Aesthetic 权重 (旧格式): {model_path}")
        else:
            print(f"   ⚠️ 未找到权重文件，使用随机初始化")
        
        self.model.to(device)
        self.model.eval()
    
    def _download_weights(self) -> Optional[str]:
        """下载预训练权重"""
        try:
            from huggingface_hub import hf_hub_download
            # 使用社区上传的版本
            model_path = hf_hub_download(
                repo_id="shunk031/aesthetics-predictor-v2-sac-logos-ava1-l14-linearMSE",
                filename="pytorch_model.bin"
            )
            return model_path
        except Exception as e:
            print(f"   ⚠️ 自动下载失败: {e}")
            print("   请手动下载权重文件到项目目录")
            return None
    
    def score_from_embeddings(self, embeddings: torch.Tensor) -> torch.Tensor:
        embeddings = embeddings.to(self.device)
        with torch.no_grad():
            scores = self.model(embeddings)
        return scores.squeeze(-1)
    
    def score_from_images(self, images: list) -> torch.Tensor:
        raise NotImplementedError("此模型需要 CLIP embedding，请使用 score_from_embeddings")
    
    @property
    def uses_clip_embeddings(self) -> bool:
        return True
    
    @property
    def name(self) -> str:
        return "laion-aesthetic-v2"


class ShadowAestheticScorer(BaseAestheticScorer):
    """
    Aesthetic Shadow 模型
    
    完整的 ViT 模型，直接输入图片输出 hq/lq 分类概率。
    模型来源: https://huggingface.co/shadowlilac/aesthetic-shadow
    
    优点:
    - 专门针对动漫/插画训练
    - 不依赖外部 CLIP，独立运行
    
    缺点:
    - 模型较大 (~4.4GB)
    - 需要重新处理图片，不能复用 CLIP embedding
    - 输出是二分类概率，不是连续评分
    """
    
    def __init__(self, model_name: str = "shadowlilac/aesthetic-shadow", device: str = "cuda"):
        """
        初始化 Aesthetic Shadow 模型
        
        Args:
            model_name: HuggingFace 模型名称
            device: 运行设备
        """
        self.device = device
        self.model_name = model_name
        
        # 使用 transformers pipeline
        from transformers import pipeline
        
        print(f"   加载 {model_name}...")
        self.pipe = pipeline(
            "image-classification",
            model=model_name,
            device=0 if device == "cuda" else -1
        )
        print(f"   ✅ {model_name} 加载完成")
    
    def score_from_embeddings(self, embeddings: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("此模型不支持 embedding 输入，请使用 score_from_images")
    
    def score_from_images(self, images: list) -> torch.Tensor:
        """
        从图片计算评分
        
        返回 hq (high quality) 的概率作为评分
        """
        results = self.pipe(images=images)
        
        scores = []
        for result in results:
            # 提取 hq 概率
            hq_score = next((p['score'] for p in result if p['label'] == 'hq'), 0.5)
            # 转换为 0-10 分制
            scores.append(hq_score * 10)
        
        return torch.tensor(scores, dtype=torch.float32)
    
    @property
    def uses_clip_embeddings(self) -> bool:
        return False
    
    @property
    def name(self) -> str:
        return self.model_name


class SimpleMLP(nn.Module):
    """
    简单 MLP 结构，用于自定义评分模型
    
    可用于加载各种基于 CLIP embedding 的评分模型权重
    """
    
    def __init__(
        self, 
        input_dim: int = 768,
        hidden_dims: List[int] = [1024, 128, 64, 16],
        output_dim: int = 1,
        dropout: float = 0.2
    ):
        super().__init__()
        
        layers = []
        prev_dim = input_dim
        
        for i, hidden_dim in enumerate(hidden_dims):
            layers.append(nn.Linear(prev_dim, hidden_dim))
            if i < len(hidden_dims) - 1:  # 最后一层前不加 dropout
                layers.append(nn.Dropout(dropout if i == 0 else dropout / 2))
            prev_dim = hidden_dim
        
        layers.append(nn.Linear(prev_dim, output_dim))
        
        self.layers = nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class CustomMLPScorer(BaseAestheticScorer):
    """
    自定义 MLP 评分器
    
    支持加载任意基于 CLIP embedding 的 MLP 权重
    """
    
    def __init__(
        self,
        model_path: str,
        device: str = "cuda",
        input_dim: int = 768,
        hidden_dims: List[int] = [1024, 128, 64, 16],
        model_name: str = "custom-mlp"
    ):
        self.device = device
        self._name = model_name
        
        self.model = SimpleMLP(
            input_dim=input_dim,
            hidden_dims=hidden_dims
        )
        
        # 加载权重
        if os.path.exists(model_path):
            state_dict = torch.load(model_path, map_location=device)
            self.model.load_state_dict(state_dict)
            print(f"   ✅ 加载自定义模型权重: {model_path}")
        else:
            raise FileNotFoundError(f"权重文件不存在: {model_path}")
        
        self.model.to(device)
        self.model.eval()
    
    def score_from_embeddings(self, embeddings: torch.Tensor) -> torch.Tensor:
        embeddings = embeddings.to(self.device)
        with torch.no_grad():
            scores = self.model(embeddings)
        return scores.squeeze(-1)
    
    def score_from_images(self, images: list) -> torch.Tensor:
        raise NotImplementedError("此模型需要 CLIP embedding")
    
    @property
    def uses_clip_embeddings(self) -> bool:
        return True
    
    @property
    def name(self) -> str:
        return self._name


# ==================== 工厂函数 ====================

def create_scorer(
    scorer_type: str = "laion",
    device: str = "cuda",
    model_path: str = None
) -> BaseAestheticScorer:
    """
    创建美学评分器的工厂函数
    
    Args:
        scorer_type: 评分器类型
            - "laion": LAION Aesthetic Predictor (推荐，轻量)
            - "shadow": Aesthetic Shadow (完整 ViT，针对动漫)
            - "disabled" 或 "none": 禁用评分
            - "custom": 自定义 MLP (需要提供 model_path)
        device: 运行设备
        model_path: 自定义模型路径（仅 custom 类型需要）
        
    Returns:
        BaseAestheticScorer 实例
    """
    scorer_type = scorer_type.lower()
    
    if scorer_type in ("disabled", "none", "dummy"):
        print("📊 美学评分: 已禁用")
        return DummyScorer()
    
    elif scorer_type == "laion":
        print("📊 美学评分: LAION Aesthetic Predictor")
        return LAIONAestheticPredictor(model_path=model_path, device=device)
    
    elif scorer_type == "shadow":
        print("📊 美学评分: Aesthetic Shadow (完整 ViT)")
        return ShadowAestheticScorer(device=device)
    
    elif scorer_type == "custom":
        if not model_path:
            raise ValueError("custom 类型需要提供 model_path")
        print(f"📊 美学评分: 自定义模型 ({model_path})")
        return CustomMLPScorer(model_path=model_path, device=device)
    
    else:
        raise ValueError(f"未知的评分器类型: {scorer_type}")


# ==================== 测试 ====================

if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from config import DEVICE
    
    print("=" * 60)
    print("美学评分模块测试")
    print(f"设备: {DEVICE}")
    print("=" * 60)
    
    # 测试 DummyScorer
    print("\n1. 测试 DummyScorer (禁用模式)")
    scorer = create_scorer("disabled")
    dummy_emb = torch.randn(3, 768)
    scores = scorer.score_from_embeddings(dummy_emb)
    print(f"   评分: {scores.tolist()}")
    
    # 测试 LAION (如果权重存在)
    print("\n2. 测试 LAION Aesthetic Predictor")
    try:
        scorer = create_scorer("laion", device=DEVICE)
        dummy_emb = torch.randn(3, 768).to(DEVICE)
        # 归一化
        dummy_emb = dummy_emb / dummy_emb.norm(p=2, dim=-1, keepdim=True)
        scores = scorer.score_from_embeddings(dummy_emb)
        print(f"   评分: {scores.cpu().tolist()}")
    except Exception as e:
        print(f"   ⚠️ 加载失败: {e}")
    
    print("\n测试完成")
