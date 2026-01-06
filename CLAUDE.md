# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 项目概览

AI 图集图像精简工具。该工具利用 CLIP (ViT-L/14) 提取特征，结合美学评分模型，将图像集精简到目标数量，同时保持原有的叙事逻辑。

## 开发命令

### 环境配置

- **安装依赖**:
  - `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121`
  - `pip install -r requirements.txt`
- **验证配置**: `python config.py`

### 运行流水线

- **全自动批量处理**: `python -m src.batch_process` (处理 `config.DATA_ROOT` 下的所有文件夹)
- **步骤 1 (特征与评分生成)**: `python -m src.step1_generator "路径/到/Post文件夹"`
  - 参数 `--force`: 强制重新计算所有图片。
- **步骤 2 (聚类与精选)**: `python -m src.step2_cleaner "路径/到/Post文件夹"`
  - 参数 `-n 50`: 指定目标图片数量。
  - 参数 `--strategy [score|centroid|middle]`: 选择精选策略。
  - 参数 `--dry-run`: 模拟运行，不复制文件。
- **聚光灯策略 (Spotlight)**: `python -m src.step2_cleaner_spotlight "路径/到/Post文件夹"`
- **动态叙事流 (Adaptive)**: `python -m src.step2_cleaner_adaptive "路径/到/Post文件夹"`
- **双层级叙事流 (Adaptive V2)**: `python -m src.step2_cleaner_adaptive_v2 "路径/到/Post文件夹"`

## 代码架构

### 核心流转

1. **配置层 (`config.py`)**: 集中管理所有算法超参数、模型选择（laion/shadow/disabled）及 I/O 路径。
2. **生成层 (`src/step1_generator.py`)**:
   - 采用多线程预加载 (`Queue` + `ThreadPoolExecutor`) 加速 IO。
   - 提取 768 维 CLIP 向量并调用 `src/aesthetic_model.py` 生成评分。
   - 输出增量元数据：`{PostID}_vectors.npz` (float16) 和 `{PostID}_scores.json`。
3. **清洗层 (`src/step2_cleaner.py` 及其变体)**:
   - **核心约束**: 所有算法均通过 `kneighbors_graph` 实现时间约束，确保图片只能按顺序合并。
   - **层次聚类**: 默认采用带连接约束的 `AgglomerativeClustering`。
   - **备选算法**:
     - `spotlight`: 牺牲全面性，通过评分和动态性（特征方差）锁定 3-5 个核心场景，形成高连贯敏感“连环画”。
     - `adaptive`: 动态叙事流 (V1)。放弃固定 K，使用 PELT+Elbow 自动决定天然长度，并对高动杰段落进行 Micro-Burst 连拍。
     - `adaptive_v2`: 双层级叙事流 (V2)。引入"红框清洗"漏斗，强制合并相邻高相似废片，专门解决 AI 变体冗余，叙事更紧致。
     - `kmeans`: 全局聚类，适合去重。
     - `twostage`: 分阶段采样，平衡场景覆盖与局部连贯。

### 关键组件

- **`src.aesthetic_model`**: 抽象工厂模式，支持多种美学模型插拔。
- **`src.utils`**: 统一处理图片加载（支持 OpenCV 加速）、路径转换及元数据读写。
- **`viz_tool/`**: 用于可视化对比不同算法结果的 HTML 生成工具。

## 注意事项

- 运行 Step 1 前请确保显存充足（Shadow 模型需额外 4.4GB）。
- 处理过程是增量的，若要重跑请清理元数据文件或使用 `--force` 参数。
