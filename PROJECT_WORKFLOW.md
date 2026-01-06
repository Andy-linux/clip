# AI 图集图像精简项目工作流

## 📌 项目目标

将 Gallery AI 生成图集漫画（50-1000+ 张/Post）精简到最多 **50 张**，同时：
- **保留情节顺序**：确保故事流程完整
- **去除冗余图片**：AI 生成图高度同质化，需智能去重
- **保留高质量帧**：自动过滤手指崩坏、肢体穿模等废图
- **保持节奏均衡**：长情节压缩、短情节保留

---

## 🔧 技术方案概述

### 核心方法：CLIP 特征聚类 + 美学评分

```
原始图片 → CLIP 向量提取(GPU) → 层次聚类(CPU) → 美学评分筛选 → 输出精选图片
```

### 为什么选择这个方案？

| 对比项 | 简单相邻相似度切分 | CLIP 聚类 + 美学评分 |
|--------|-------------------|---------------------|
| 去重能力 | 容易受局部波动影响 | 全局最优，强制归纳为 K 个视觉特征组 |
| 代表图质量 | 随机保留，可能选中崩坏图 | 美学评分自动过滤崩坏帧 |
| 情节覆盖 | 可能丢失快速闪过的短情节 | 即使短情节，只要视觉特征独特就会被保留 |
| 计算复杂度 | 低 | 低（K-Means/层次聚类对几千向量极快） |

---

## 📋 工作流程详解

### 阶段一：特征与评分提取 (Generator - GPU 密集)

**输入：** 排序好的图片文件夹 (`DATA_ROOT` 下的 Post 文件夹)  
**输出：** `{PostID}_vectors.npz` + `{PostID}_scores.json` (输出到 `OUTPUT_ROOT`)

1. **加载模型**
   - CLIP 模型：`openai/clip-vit-large-patch14`
   - 美学模型：可插拔接口 (laion/shadow/disabled/custom)

2. **遍历图片**
   - 读取每张图片
   - 通过 CLIP 提取 768 维特征向量
   - 归一化向量（重要！）
   - 将归一化后的向量输入美学模型，获取评分

3. **存储结果** (输出到独立路径，不修改原始数据)
   - `{PostID}_vectors.npz`：以文件名为 key，向量为 value 的压缩归档
   - `{PostID}_scores.json`：带模型来源标识的评分文件
   
   评分文件格式:
   ```json
   {
     "_meta": {"model": "laion-aesthetic-v2", "version": "1.0"},
     "3463222_0.webp": 5.82,
     ...
   }
   ```

4. **增量更新**
   - 如果已存在数据，只计算新增图片
   - 支持删除/重命名后重新运行

### 阶段二：聚类与清洗 (Cleaner - CPU)

**输入：** `{PostID}_vectors.npz` + `{PostID}_scores.json` (from `OUTPUT_ROOT`)  
**输出：** 精选的 50 张图片 (复制到 `OUTPUT_ROOT/{PostID}/selected/`)

1. **读取当前文件列表**
   - 按文件名排序（决定情节顺序）

2. **加载元数据**
   - 从 `npz` 加载向量
   - 从 `json` 加载评分

3. **带时间约束的层次聚类**
   - 使用 `AgglomerativeClustering`
   - 构建连接矩阵：只允许相邻图片合并
   - 设置 `n_clusters=50`

4. **组内优选**
   - 遍历每个聚类组
   - 选择该组中美学评分最高的图片
   - 备选策略：选距离聚类中心最近的图片

5. **输出结果**
   - 按文件名排序恢复情节顺序
   - 复制精选图片到输出文件夹

---

## 🔑 关键算法解析

### 为什么用层次聚类而非 K-Means？

**K-Means 的问题：**
- 忽略时间维度
- 情节 A→B→A 时，可能将首尾两个 A 合并
- 导致情节丢失

**层次聚类 (Time-Constrained Agglomerative Clustering)：**
- 只允许时间相邻的图片合并
- 像"贪吃蛇"一样从 N 个片段逐步合并到 50 个
- 自动在视觉变化最大处切分

### 连接矩阵 (Connectivity Matrix)

```python
from sklearn.neighbors import kneighbors_graph

connectivity = kneighbors_graph(
    np.array(range(N)).reshape(-1, 1), 
    n_neighbors=2, 
    mode='connectivity', 
    include_self=False
)
```

这行代码的意思是：第 i 张图只能和 i-1 或 i+1 张图发生关系。

---

## 📁 文件结构设计

### 输入目录 (DATA_ROOT - 只读)

```
D:\workspace\vlm\restricted-interleave\gallery\data\1\
├── 3463222/
│   ├── 3463222_0.webp
│   ├── 3463222_1.webp
│   ├── ...
│   └── 3463222_74.webp
├── 3463223/
│   └── ...
└── ...
```

### 输出目录 (OUTPUT_ROOT)

```
D:\workspace\clip\1_emb\
├── 3463222/                         # Post ID
│   ├── 3463222_vectors.npz          # CLIP 768维向量
│   ├── 3463222_scores.json          # 美学评分 + 模型来源
│   └── 1_selected/                  # 精选图片
│       ├── 3463222_5.webp
│       ├── 3463222_12.webp
│       └── ... (最多50张)
├── 3463223/
│   └── ...
└── ...
```

### 存储方案选择

| 方案 | 优点 | 缺点 |
|------|------|------|
| 单图储存 (.jpg.npy) | 极高灵活性，随拷随走 | 文件夹凌乱 |
| **归档储存 (.npz)** ✓ | 整洁，读写快 | 改名后需重算 |

**推荐归档储存**：一个 Post 只有 2 个额外文件。

---

## 🛠️ 环境部署

### 依赖安装

```bash
# 1. 先安装 CUDA 版 PyTorch（重要！）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# 2. 安装其他依赖
pip install transformers pillow numpy scikit-learn huggingface_hub safetensors
```

### 验证 GPU

```python
import torch
print(f"CUDA Available: {torch.cuda.is_available()}")
print(f"Device Name: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
```

---

## ⚠️ 注意事项

### 1. 图片排序
- **必须确保按情节顺序命名**（001.jpg, 002.jpg...）
- 算法依赖文件名顺序

### 2. 向量归一化
```python
clip_features = clip_features / clip_features.norm(p=2, dim=-1, keepdim=True)
```
- 美学模型需要归一化后的输入
- 聚类计算也需要归一化

### 3. 768 维向量
- 来源于 CLIP ViT-L/14 的投影层
- 视觉部分 1024 维 → 投影到 768 维与文本对齐
- 一张图 = 768 个 float16 = ~1.5KB

### 4. 增量更新
- 生成器会跳过已计算的图片
- 删除图片后，旧数据不影响清洗结果
- 重命名图片需重新运行生成器

### 5. 参数调优
- `target_count=50`：可调整为 40-80
- 如果情节切太碎 → 减少 target_count
- 如果漏情节 → 增加 target_count

### 6. 备选策略
如果没有美学评分，可使用：
- **几何中心**：选距离聚类中心最近的图
- **时间中点**：选该片段中间的图

---

## 📊 算力与时间预估

| 阶段 | 设备 | 1000张图耗时 |
|------|------|-------------|
| CLIP 特征提取 | GPU | ~10-30 秒 |
| 美学评分 | GPU | ~1-2 秒（复用向量） |
| 层次聚类 | CPU | ~0.5 秒 |
| 总计 | - | **< 1 分钟** |

---

## 🚀 项目状态

### 已完成

- [x] 配置 Python 环境（CUDA 版 PyTorch）
- [x] 创建 `aesthetic_model.py` - 可插拔美学评分接口
- [x] 创建 `step1_generator.py` - 特征提取脚本
- [x] 创建 `step2_cleaner.py` - 清洗筛选脚本
- [x] 创建 `batch_process.py` - 批量处理脚本
- [x] 创建 `utils.py` - 工具函数
- [x] 配置输入/输出路径分离
- [x] 评分文件添加模型来源标识

### 待测试

- [ ] 测试单个 Post 效果
- [ ] 批量处理所有 Post
- [ ] 检查输出质量

### 运行命令

```powershell
# 验证配置
python config.py

# 处理单个 Post
python -m src.step1_generator "H:\...\data\1\某个Post"
python -m src.step2_cleaner "H:\...\data\1\某个Post"

# 批量处理
python -m src.batch_process
```

---

## 📚 参考资源

- CLIP 模型：`openai/clip-vit-large-patch14`
- 美学模型：https://huggingface.co/RE-N-Y/aesthetic-shadow-v2
- scikit-learn AgglomerativeClustering 文档

---

*文档创建时间：2025-12-24*
