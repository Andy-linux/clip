# AI 图集图像精简工具

使用 CLIP 向量聚类 + 美学评分，将每个 Post 的图片精简到目标数量。

## 快速开始

### 1. 环境配置

```powershell
# 激活虚拟环境
cd D:\workspace\clip
.\.venv\Scripts\Activate.ps1

# 安装 CUDA 版 PyTorch (必须用这个命令)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# 安装其他依赖
pip install transformers pillow numpy scikit-learn huggingface_hub tqdm
```

### 2. 验证配置

```powershell
python config.py
```

期望输出：
```
配置检查
==================================================
数据路径: D:\workspace\vlm\restricted-interleave\gallery\data\1
输出路径: D:\workspace\clip\1_emb
设备: cuda
GPU: NVIDIA GeForce RTX 4070 Ti SUPER
```

### 3. 运行

#### 方式一：批量处理所有 Post

```powershell
python -m src.batch_process
```

#### 方式二：处理单个 Post（测试用）

```powershell
# Step 1: 提取特征和评分
python -m src.step1_generator "D:\workspace\vlm\restricted-interleave\gallery\data\1\某个Post文件夹"

# Step 2: 聚类清洗
python -m src.step2_cleaner "D:\workspace\vlm\restricted-interleave\gallery\data\1\某个Post文件夹"
```

#### 方式三：仅模拟运行（不复制文件）

```powershell
python -m src.step2_cleaner "H:\...\某Post" --dry-run
```

---

## 输入输出

### 当前配置

| 配置项 | 值 |
|--------|-----|
| 输入路径 (只读) | `D:\workspace\vlm\restricted-interleave\gallery\data\1` |
| 输出路径 | `D:\workspace\clip\1_emb` |
| 美学评分模型 | `laion` (LAION Aesthetic Predictor) |
| 目标数量 | 50 张/Post |
| 批处理大小 | 32 |

### 输出目录结构

```
D:\workspace\clip\1_emb\
├── 3463222\                         # Post ID
│   ├── 3463222_vectors.npz          # CLIP 768维向量
│   ├── 3463222_scores.json          # 美学评分 + 模型来源
│   └── 1_selected\                  # 精选图片
│       ├── 3463222_5.webp
│       ├── 3463222_12.webp
│       └── ... (最多50张)
├── 3463223\
│   └── ...
```

### 评分文件格式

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

---

## 配置修改

编辑 `config.py`：

```python
# 修改输入路径
DATA_ROOT = Path(r"H:\你的数据路径")

# 修改输出路径
OUTPUT_ROOT = Path(r"F:\你的输出路径")

# 修改目标数量
TARGET_COUNT = 50

# 修改美学模型 (laion/shadow/disabled)
AESTHETIC_SCORER_TYPE = "laion"

# 修改批处理大小 (显存不够就调小)
BATCH_SIZE = 32
```

---

## 处理流程

```
┌─────────────────┐
│   原始图片      │  H:\...\data\1\3463222\*.webp
│  (50-2825张)    │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Step 1: 特征   │  CLIP ViT-L/14 提取 768维向量
│  提取 + 评分    │  LAION Aesthetic 计算评分
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  输出: 向量+评分 │  F:\...\1_emb\3463222\3463222_vectors.npz
│                 │  F:\...\1_emb\3463222\3463222_scores.json
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Step 2: 聚类   │  时间约束层次聚类
│  清洗筛选       │  每簇选评分最高
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  输出: 精选图片  │  F:\...\1_emb\3463222\1_selected\*.webp
│   (最多50张)    │  保持情节顺序
└─────────────────┘
```

---

## 常见问题

### CUDA 不可用

```powershell
# 卸载重装
pip uninstall torch torchvision
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

### 显存不足 (OOM)

修改 `config.py` 降低批处理大小：
```python
BATCH_SIZE = 16  # 或更小
```

### 模型下载慢

设置镜像：
```powershell
$env:HF_ENDPOINT = "https://hf-mirror.com"
```

---

## 文件说明

| 文件 | 说明 |
|------|------|
| `config.py` | 全局配置 |
| `src/step1_generator.py` | 特征提取 + 美学评分 |
| `src/step2_cleaner.py` | 聚类清洗 |
| `src/batch_process.py` | 批量处理 |
| `src/aesthetic_model.py` | 可插拔美学评分接口 |
| `src/utils.py` | 工具函数 |
