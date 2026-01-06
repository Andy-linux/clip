# 输入数据格式说明

## 数据源概述

本文档描述 Gallery AI 生成图集数据的通用格式规范。

### 当前配置

| 属性 | 值 | 说明 |
|------|--------|------|
| 输入路径 | `D:\workspace\vlm\restricted-interleave\gallery\data\1` | config.py 中的 DATA_ROOT |
| 输出路径 | `D:\workspace\clip\1_emb` | config.py 中的 OUTPUT_ROOT |
| Post 总数 | 待统计 | 运行时自动扫描 |
| 数据来源 | Gallery AI 生成图集 | 固定 |

### 数据路径命名规则

```
{存储根目录}\gallery\data\{batch_id}\
```

例如：
- `data\1` - 第 1 批数据
- `data\gallery_20250831` - 2025年8月31日的数据

---

## 目录结构

### 输入结构 (DATA_ROOT)

```
D:\workspace\vlm\restricted-interleave\gallery\data\1\
├── 3463222/                        # Post ID 作为文件夹名
│   ├── 3463222_0.webp              # 图片文件 (PostID_序号.格式)
│   ├── 3463222_1.webp
│   ├── 3463222_2.webp
│   ├── ...
│   ├── 3463222_74.webp             # 序号从 0 开始
│   ├── 3463222_cookies.json        # 下载 cookies (空文件)
│   ├── 3463222_metadata.csv        # 元数据文件
│   └── _SUCCESS.txt                # 下载完成标记
├── 3463224/
│   └── ...
└── ... (Post 数量因批次而异)
```

### 输出结构 (OUTPUT_ROOT)

```
D:\workspace\clip\1_emb\
├── 3463222/                         # Post ID
│   ├── 3463222_vectors.npz          # CLIP 768维向量
│   ├── 3463222_scores.json          # 美学评分 + 模型来源
│   └── 1_selected/                  # 精选图片
│       ├── 3463222_5.webp
│       └── ... (最多50张)
├── 3463224/
│   └── ...
└── ...
```

---

## 文件命名规范

### 图片文件

**格式：** `{PostID}_{序号}.{格式}`

| 组成部分 | 说明 | 示例 |
|---------|------|------|
| PostID | Gallery Gallery ID | `3463222` |
| 序号 | 从 0 开始的连续整数，代表情节顺序 | `0`, `1`, `2`, ... `74` |
| 格式 | 图片格式扩展名 | `.webp` (主要), `.jpg`, `.png` |

**示例：**
- `3463222_0.webp` - 第 1 张图 (序号 0)
- `3463222_74.webp` - 第 75 张图 (序号 74)
- `3463224_144.webp` - 第 145 张图 (序号 144)

### 排序注意事项

⚠️ **重要：** 文件名中的序号是 **字符串排序** 而非数字排序！

```
错误排序（默认字符串排序）:     正确排序（数字排序）:
3463222_0.webp                   3463222_0.webp
3463222_1.webp                   3463222_1.webp
3463222_10.webp    ❌            3463222_2.webp
3463222_11.webp                  3463222_3.webp
...                              ...
3463222_2.webp     ❌            3463222_10.webp
3463222_3.webp                   3463222_11.webp
```

**解决方案：** 代码中需要按数字提取排序：

```python
def sort_by_index(files):
    """按序号数字排序"""
    return sorted(files, key=lambda f: int(f.stem.split('_')[-1]))
```

---

## 图片格式

### 当前格式分布

| 格式 | 状态 | 说明 |
|------|------|------|
| `.webp` | ✅ 主要 | 已转换格式，当前主要使用 |
| `.jpg` / `.jpeg` | ⚠️ 可能存在 | 部分原始数据可能未转换 |
| `.png` | ⚠️ 可能存在 | 部分原始数据可能未转换 |

### 分辨率

根据 metadata.csv 分析，常见分辨率：

| 分辨率 | 宽高比 | 说明 |
|--------|--------|------|
| 1024 x 1536 | 2:3 (竖版) | AI 生成常用，适合人物特写 |
| 1280 x 853 | 3:2 (横版) | 横构图场景 |
| 其他 | 不定 | 可能存在其他尺寸 |

**平均文件大小：** 约 80-150 KB/张 (webp 格式)

---

## 元数据文件

### `{PostID}_metadata.csv`

CSV 格式的图片元数据，包含以下字段：

| 字段 | 类型 | 说明 | 示例 |
|------|------|------|------|
| `post_id` | int | Gallery ID | `3463222` |
| `total_images` | int | 该 Post 总图片数 | `75` |
| `page_number` | int | 页码 (从 1 开始) | `1`, `2`, ... |
| `original_name` | str | 原始文件名 | `ComfyUI_05468_.jpg` |
| `new_name` | str | 新文件名 (不含扩展名) | `3463222_0` |
| `resolution` | str | 分辨率 | `1024 x 1536` |
| `file_size` | str | 文件大小 | `109.3 KiB` |
| `page_url` | str | 页面链接 | `https://gallery.example.org/s/...` |
| `image_url` | str | 图片下载链接 | `https://...` |
| `downloaded` | bool | 是否下载成功 | `True` |

### `{PostID}_cookies.json`

空文件，可能用于记录下载时的 cookies 状态。

### `_SUCCESS.txt`

下载完成标记，内容为完成时间：
```
Completed on 2025-09-12T11:17:03.052418
```

---

## 图片数量分布

根据参考数据采样统计（前 30 个 Post），不同批次分布可能有所不同：

| Post ID | 图片数量 | 分类 |
|---------|---------|------|
| 3463248 | 18 | 小型 |
| 3463358 | 23 | 小型 |
| 3463405 | 33 | 小型 |
| 3463411 | 37 | 小型 |
| 3463222 | 75 | 中型 |
| 3463679 | 83 | 中型 |
| 3463266 | 106 | 中型 |
| 3463388 | 124 | 中型 |
| 3463224 | 145 | 中型 |
| 3463470 | 186 | 中型 |
| 3463437 | 229 | 大型 |
| 3463306 | 226 | 大型 |
| 3463260 | 285 | 大型 |
| 3463238 | 294 | 大型 |
| 3463307 | 379 | 大型 |
| 3463564 | 446 | 大型 |
| 3463427 | 590 | 超大型 |
| 3463371 | 872 | 超大型 |
| 3463460 | 2825 | 巨型 |

### 数量区间分布（估算）

| 区间 | 预估占比 | 处理策略 |
|------|---------|---------|
| 1-50 张 | ~15% | 可能无需清洗或轻度清洗 |
| 51-100 张 | ~20% | 标准清洗到 50 张 |
| 101-200 张 | ~25% | 标准清洗 |
| 201-500 张 | ~25% | 标准清洗 |
| 501-1000 张 | ~10% | 高压缩清洗 |
| 1000+ 张 | ~5% | 高压缩清洗，注意时间 |

---

## 数据特征

### AI 生成图像特征

1. **高同质化**
   - 连续多张图仅有微小变化（姿势、表情）
   - 同一场景可能持续数十到数百张

2. **无文字/分镜**
   - 每张图都是独立成品图
   - 没有漫画对话框、旁白等

3. **简单顺序叙事**
   - 按文件名序号即为情节顺序
   - 无复杂时间线跳跃

4. **可能存在崩坏帧**
   - 多指、断肢、面部扭曲等 AI 典型问题
   - 需要美学评分过滤

### 原始文件名特征

从 `original_name` 字段可见，原始文件名通常为：
- `ComfyUI_XXXXX_.jpg` - ComfyUI 生成
- 可能还有其他 AI 工具的命名模式

---

## 处理注意事项

### 1. 文件排序

```python
# ❌ 错误：直接 sorted() 会按字符串排序
files = sorted(folder.glob("*.webp"))

# ✅ 正确：提取序号数字排序
def get_index(path):
    return int(path.stem.split('_')[-1])

files = sorted(folder.glob("*.webp"), key=get_index)
```

### 2. 多格式支持

```python
# 支持所有可能的图片格式
IMAGE_EXTENSIONS = {".webp", ".jpg", ".jpeg", ".png"}

def get_image_files(folder):
    files = []
    for ext in IMAGE_EXTENSIONS:
        files.extend(folder.glob(f"*{ext}"))
    return sorted(files, key=get_index)
```

### 3. 跳过非图片文件

每个 Post 文件夹中包含非图片文件，需要过滤：
- `*_cookies.json`
- `*_metadata.csv`
- `_SUCCESS.txt`

### 4. 增量处理

利用 `_SUCCESS.txt` 判断 Post 是否完整下载。

### 5. 超大 Post 处理

对于 1000+ 张的 Post：
- 可能需要更多时间（单 Post 可能需要 1-2 分钟）
- 建议先处理小型 Post 测试效果

---

## 与项目代码的对接

### 配置更新 (`config.py`)

```python
# 数据路径 - 根据实际数据批次修改
DATA_ROOT = Path(r"D:\workspace\vlm\restricted-interleave\gallery\data\gallery_YYYYMMDD")

# 支持的图片格式
IMAGE_EXTENSIONS = {".webp", ".jpg", ".jpeg", ".png"}
```

### 排序函数更新 (`utils.py`)

```python
def get_image_files(folder: Path, sorted_by_name: bool = True) -> List[Path]:
    """
    获取文件夹中的所有图片文件，按情节顺序排序
    """
    files = [
        f for f in folder.iterdir()
        if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
    ]
    
    if sorted_by_name:
        # 按序号数字排序（而非字符串排序）
        def get_index(path):
            try:
                return int(path.stem.split('_')[-1])
            except ValueError:
                return 0
        
        files.sort(key=get_index)
    
    return files
```

---

## 硬件资源评估

### 当前配置

| 资源 | 规格 | 说明 |
|------|------|------|
| 内存 | 64 GB | 充足 |
| GPU | RTX 4070 Ti Super 16GB | 充足，可加大 batch_size |
| 存储 | 500 GB 可用 | 足够存储生成的元数据 |

### 预估资源消耗（以 ~7000 Post 为参考）

| 资源 | 预估值 | 计算方式 |
|------|--------|---------|
| 向量存储 | ~1.5-3 GB | Post 数 × 平均 200 张 × 1.5 KB/张 |
| 评分存储 | ~50 MB | JSON 格式，每张约 50 bytes |
| 处理时间 | ~20-40 小时 | 假设平均每 Post 10-20 秒 |

*注：实际消耗根据数据批次规模按比例调整*

### 推荐配置调整

```python
# config.py 针对 4070Ti Super 16GB 优化
BATCH_SIZE = 32  # 可以从 16 提升到 32
```

---

*文档创建时间：2025-12-24*
