# 美学评分模块使用说明

## 概述

本项目的美学评分模块采用**可插拔接口设计**，支持：
- 灵活切换不同的美学评分模型
- 完全禁用美学评分
- 自定义评分模型

## CLIP 向量的通用性

项目使用 `openai/clip-vit-large-patch14` 提取 768 维图像向量。这些向量是**通用的**，可被多种下游任务复用：

| 用途 | 说明 |
|------|------|
| 聚类去重 | 使用向量计算图片相似度 |
| 美学评分 | 部分模型直接输入 CLIP embedding |
| 相似度搜索 | 计算余弦相似度 |
| 分类 | 训练线性分类器 |

## 可用的美学评分器

### 1. LAION Aesthetic Predictor（推荐）

```python
AESTHETIC_SCORER_TYPE = "laion"
```

| 特性 | 说明 |
|------|------|
| 模型大小 | ~1MB（极小） |
| 输入 | CLIP embedding（复用已提取的向量） |
| 输出 | 0-10 连续评分 |
| 优点 | 快速、轻量 |
| 缺点 | 针对真实照片训练，动漫效果可能稍差 |

### 2. Aesthetic Shadow

```python
AESTHETIC_SCORER_TYPE = "shadow"
```

| 特性 | 说明 |
|------|------|
| 模型大小 | ~4.4GB |
| 输入 | 原始图片（需要额外处理） |
| 输出 | hq/lq 二分类概率 → 转换为 0-10 分 |
| 优点 | 专门针对动漫/插画训练 |
| 缺点 | 需要额外 4GB+ 显存，不能复用 CLIP embedding |

### 3. 禁用评分

```python
AESTHETIC_SCORER_TYPE = "disabled"
```

禁用美学评分时：
- 所有图片返回固定分数 5.0
- 清洗时自动使用 `centroid`（几何中心）策略
- 选择每个聚类中距离中心最近的图片

### 4. 自定义模型

```python
AESTHETIC_SCORER_TYPE = "custom"
AESTHETIC_MODEL_PATH = "/path/to/your/model.pt"
```

支持加载任意基于 CLIP embedding 的 MLP 权重文件。

## 配置示例

在 `config.py` 中设置：

```python
# 使用 LAION 评分器（推荐）
AESTHETIC_SCORER_TYPE = "laion"

# 或使用 Shadow 评分器
# AESTHETIC_SCORER_TYPE = "shadow"

# 或禁用评分
# AESTHETIC_SCORER_TYPE = "disabled"
```

## 选择策略

`step2_cleaner.py` 支持三种选择策略：

| 策略 | 说明 | 适用场景 |
|------|------|----------|
| `score` | 选择评分最高的 | 启用美学评分时使用 |
| `centroid` | 选择距离聚类中心最近的 | 禁用评分或评分不可靠时 |
| `middle` | 选择时间中点 | 保持均匀采样 |

## 接口设计

所有评分器都继承自 `BaseAestheticScorer` 抽象基类：

```python
class BaseAestheticScorer(ABC):
    @abstractmethod
    def score_from_embeddings(self, embeddings: torch.Tensor) -> torch.Tensor:
        """从 CLIP embedding 计算评分"""
        pass
    
    @abstractmethod
    def score_from_images(self, images: list) -> torch.Tensor:
        """从原始图片计算评分"""
        pass
    
    @property
    @abstractmethod
    def uses_clip_embeddings(self) -> bool:
        """是否使用 CLIP embedding"""
        pass
```

## 添加新模型

1. 创建新类继承 `BaseAestheticScorer`
2. 实现所有抽象方法
3. 在 `create_scorer()` 工厂函数中注册

示例：

```python
class MyCustomScorer(BaseAestheticScorer):
    def __init__(self, model_path, device="cuda"):
        self.model = load_my_model(model_path)
        self.device = device
    
    def score_from_embeddings(self, embeddings):
        return self.model(embeddings.to(self.device))
    
    def score_from_images(self, images):
        raise NotImplementedError()
    
    @property
    def uses_clip_embeddings(self):
        return True
    
    @property
    def name(self):
        return "my-custom-scorer"
```

## 注意事项

1. **显存管理**：使用 `shadow` 模型需要额外 ~4GB 显存
2. **批处理**：当前批处理对 embedding-based 模型优化较好
3. **评分范围**：所有模型输出都标准化为 0-10 范围
4. **缓存**：CLIP 向量保存在 `{PostID}_vectors.npz`，评分保存在 `{PostID}_scores.json`
5. **模型来源追溯**：评分文件包含 `_meta.model` 字段标识使用的模型

## 当前配置

```python
# config.py
AESTHETIC_SCORER_TYPE = "laion"  # 当前使用 LAION Aesthetic Predictor
```

## 评分文件格式

```json
{
  "_meta": {
    "model": "laion-aesthetic-v2",
    "version": "1.0"
  },
  "3463222_0.webp": 5.82,
  "3463222_1.webp": 6.15,
  ...
}
```
