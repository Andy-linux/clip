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

# 安装项目依赖
pip install -r requirements.txt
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
python -m src.step1_generator "{DATA_ROOT}\某个Post文件夹"

# Step 2: 聚类清洗（默认使用 adaptive_v3 算法）
python -m src.step2_cleaner_adaptive_v3 "{DATA_ROOT}\某个Post文件夹"

# 其他可选算法：
python -m src.step2_cleaner "{DATA_ROOT}\某个Post文件夹"          # 层次聚类
python -m src.step2_cleaner_adaptive "{DATA_ROOT}\某个Post文件夹"  # 自适应聚类 v1
python -m src.step2_cleaner_adaptive_v2 "{DATA_ROOT}\某个Post文件夹" # 自适应聚类 v2
python -m src.step2_cleaner_spotlight "{DATA_ROOT}\某个Post文件夹"   # 聚光灯聚类
python -m src.step2_cleaner_kmeans "{DATA_ROOT}\某个Post文件夹"      # K-Means聚类
python -m src.step2_cleaner_twostage "{DATA_ROOT}\某个Post文件夹"    # 两阶段聚类

# Step 3: WebP格式优化（可选）
python -m src.step3_webp_optimize

# Step 4: 图像结构统计（可选）
python -m src.step4_image_structure
```

#### 方式三：仅模拟运行（不复制文件）

```powershell
python -m src.step2_cleaner_adaptive_v3 "{DATA_ROOT}\某个Post文件夹" --dry-run
```

---

## 输入输出

### 当前配置

所有配置均在 `config.py` 中定义，主要配置项包括：

| 配置项 | 说明 |
|--------|------|
| `DATA_ROOT` | 输入数据根目录（包含所有Post文件夹） |
| `SELECTED_OUTPUT_ROOT` | Step2输出路径（精选图片） |
| `STEP3_OUTPUT_ROOT` | Step3输出路径（优化后的WebP） |
| `STEP4_OUTPUT_FILE` | Step4输出文件（JSONL结构统计） |
| `AESTHETIC_SCORER_TYPE` | 美学评分模型（laion/shadow/disabled） |
| `TARGET_COUNT` | 目标图片数量（每个Post） |
| `BATCH_SIZE` | 批处理大小（根据显存调整） |
| `STEP3_MAX_SIZE` | Step3最大图像尺寸（最长边像素） |
| `STEP3_WEBP_QUALITY` | Step3 WebP压缩质量（0-100） |

### 输出目录结构

```
{SELECTED_OUTPUT_ROOT}/          # Step2 输出（精选图片）
├── {PostID}/                    # Post 文件夹
│   ├── {PostID}_vectors.npz     # CLIP 768维向量
│   ├── {PostID}_scores.json     # 美学评分 + 模型来源
│   └── 1_selected/              # 精选图片
│       ├── {PostID}_5.webp
│       ├── {PostID}_12.webp
│       └── ... (最多 TARGET_COUNT 张)
├── {PostID2}/
│   └── ...

{STEP3_OUTPUT_ROOT}/             # Step3 输出（优化后的WebP）
├── {PostID}/
│   └── 1_selected/
│       ├── {PostID}_5.webp (优化后)
│       ├── {PostID}_12.webp (优化后)
│       └── ...
├── {PostID2}/
│   └── ...

{STEP4_OUTPUT_FILE}              # Step4 输出（JSONL结构统计文件）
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
│  输出: 向量+评分 │  F:\...\output\3463222\3463222_vectors.npz
│                 │  F:\...\output\3463222\3463222_scores.json
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Step 2: 聚类   │  自适应密度聚类（adaptive_v3）
│  清洗筛选       │  三档密度感知，自动调整粒度
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  输出: 精选图片  │  F:\...\output\3463222\1_selected\*.webp
│   (最多50张)    │  保持情节顺序
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Step 3: WebP   │  图像尺寸优化
│  格式优化       │  WebP压缩
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  输出: 优化图片  │  F:\...\webp_output\3463222\1_selected\*.webp
│                 │  最长边≤1536px, 质量90
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Step 4: 结构   │  生成JSONL格式
│  统计           │  文件结构统计
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  输出: 结构文件  │  F:\...\structure_output\*.jsonl
│                 │  包含所有Post的图片结构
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

## 算法选择指南

### Step 2 聚类算法对比

| 算法文件 | 适用场景 | 特点 |
|----------|----------|------|
| `step2_cleaner_adaptive_v3.py` (默认) | 通用场景，自适应密度 | 三档密度感知，自动调整聚类粒度 |
| `step2_cleaner_adaptive_v2.py` | AI变体冗余多的内容 | 双层级清洗，强制合并相邻高相似图片 |
| `step2_cleaner_adaptive.py` | 动态变化多的内容 | 自适应聚类，自动决定天然分段长度 |
| `step2_cleaner.py` | 保持严格叙事顺序 | 时间约束层次聚类，保持原始图片顺序 |
| `step2_cleaner_spotlight.py` | 核心场景突出 | 聚焦关键场景，形成连贯叙事 |
| `step2_cleaner_kmeans.py` | 去重优先 | 全局K-Means聚类，适合去除重复内容 |
| `step2_cleaner_twostage.py` | 平衡场景覆盖 | 两阶段采样，平衡全局和局部覆盖 |
| `step2_cleaner_shot.py` | 镜头感知处理 | 基于镜头变化的聚类 |

### Step 3 和 Step 4（可选后处理）

- **Step 3 WebP优化**: 统一图像尺寸，优化WebP压缩
- **Step 4 结构统计**: 生成JSONL格式的文件结构统计

---

## 文件说明

| 文件 | 说明 |
|------|------|
| `config.py` | 全局配置 |
| `src/step1_generator.py` | Step 1: 特征提取 + 美学评分 |
| `src/step2_cleaner_adaptive_v3.py` | Step 2: 默认聚类算法（自适应v3） |
| `src/step2_cleaner_adaptive_v2.py` | Step 2: 自适应聚类算法 v2 |
| `src/step2_cleaner_adaptive.py` | Step 2: 自适应聚类算法 v1 |
| `src/step2_cleaner.py` | Step 2: 层次聚类算法 |
| `src/step2_cleaner_spotlight.py` | Step 2: 聚光灯聚类算法 |
| `src/step2_cleaner_kmeans.py` | Step 2: K-Means聚类算法 |
| `src/step2_cleaner_twostage.py` | Step 2: 两阶段聚类算法 |
| `src/step2_cleaner_shot.py` | Step 2: 镜头感知聚类算法 |
| `src/step3_webp_optimize.py` | Step 3: WebP格式优化 |
| `src/step4_image_structure.py` | Step 4: 图像结构统计 |
| `src/batch_process.py` | 批量处理所有Post |
| `src/aesthetic_model.py` | 可插拔美学评分接口 |
| `src/utils.py` | 工具函数 |
| `viz_tool/` | 可视化对比工具 |
