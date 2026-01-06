"""
Adaptive V2 & V3 算法参数探索脚本
用于批量测试不同参数组合对精简结果的影响

测试算法:
- Adaptive V2 (双层级叙事流)
- Adaptive V3 (三档密度感知)

参数从 config.py 读取，可在此脚本中覆盖测试
"""
import sys
import json
import time
import base64
import io
# Force UTF-8 stdout for Windows
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

from pathlib import Path
from itertools import product
from PIL import Image

# 添加项目根目录到 path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.step2_cleaner_adaptive_v2 import AdaptiveV2Cleaner
from src.step2_cleaner_adaptive_v3 import AdaptiveV3Cleaner
from src import utils
import config

# ================= 配置区域 =================

# 1. 输入数据路径 (使用 test_data/3)
INPUT_ROOT = Path(r"D:\workspace\clip\test_data\3")

# 2. 探索输出根目录
EXPERIMENT_ROOT = Path(r"D:\workspace\clip\output\param_search")

# 3. 要测试的目标 Post (全部)
TARGET_POSTS = [d.name for d in INPUT_ROOT.iterdir() if d.is_dir()]
# 排除非数字命名的文件夹(如果需要)
TARGET_POSTS = [p for p in TARGET_POSTS if p.isdigit()]

# 4. 参数配置 - 从 config.py 读取默认值
# V2 和 V3 使用各自的默认参数
PARAM_GRID = {
    "v2_v3_comparison": [
        {
            "name": "V2_default",
            "version": "v2",
            "dedup": config.ADAPTIVE_V2_DEDUP_THRESHOLD,
            "burst": config.ADAPTIVE_V2_BURST_RATIO,
            "max_k": config.ADAPTIVE_MAX_K,
            "min_k": config.ADAPTIVE_MIN_K,
        },
        {
            "name": "V3_default",
            "version": "v3",
            "dedup": config.ADAPTIVE_V3_DEDUP_THRESHOLD,
            "burst": config.ADAPTIVE_V3_BURST_RATIO,
            "static": config.ADAPTIVE_V3_STATIC_RATIO,
            "max_k": config.ADAPTIVE_MAX_K,
            "min_k": config.ADAPTIVE_MIN_K,
        },
    ]
}

# ===========================================

def run_experiments():
    print(f"🚀 开始 Adaptive V2 & V3 参数探索")
    print(f"📂 输入: {INPUT_ROOT}")
    print(f"📂 输出: {EXPERIMENT_ROOT}")

    results_summary = {}

    experiments = []

    # 使用 Grid 中的 v2_v3_comparison
    for group_name in ["v2_v3_comparison"]:
        params_list = PARAM_GRID[group_name]
        for i, p in enumerate(params_list):
            experiments.append(p)

    total_runs = len(experiments) * len(TARGET_POSTS)
    current_run = 0

    for exp in experiments:
        exp_name = exp.get("name", "exp")
        version = exp.get("version", "v2")
        dedup = exp["dedup"]
        burst = exp["burst"]
        max_k = exp["max_k"]
        static = exp.get("static", None)  # 仅V3使用
        min_k = exp.get("min_k", 20)

        # 构造输出子目录名 - 简洁版本，只用算法名称
        run_id = exp_name  # 例如：V2_default, V3_default
        run_output_root = EXPERIMENT_ROOT / run_id

        print(f"\n🧪 [实验组] {run_id}")
        print(f"   版本: {version.upper()}")
        print(f"   参数 (从 config 动态读取):")
        if version == "v2":
            print(f"      Dedup={dedup}, Burst={burst}, MaxK={max_k}, MinK={min_k}")
        else:  # v3
            print(f"      Dedup={dedup}, Burst={burst}, MaxK={max_k}, Static={static}, MinK={min_k}")

        # === 核心黑魔法: 动态修改 utils.SELECTED_OUTPUT_ROOT ===
        # 这样 cleaner 就会把文件输出到我们需要的地方，而不需要修改 cleaner 代码
        utils.SELECTED_OUTPUT_ROOT = run_output_root

        # 初始化 Cleaner (根据版本选择)
        if version == "v2":
            cleaner = AdaptiveV2Cleaner(
                min_k=min_k,
                max_k=max_k,
                dedup_threshold=dedup,
                burst_threshold_ratio=burst
            )
            suffix = "adaptive_v2"
        else:  # v3
            cleaner = AdaptiveV3Cleaner(
                min_k=min_k,
                max_k=max_k,
                dedup_threshold=dedup,
                burst_threshold_ratio=burst,
                static_threshold_ratio=static
            )
            suffix = "adaptive_v3"

        for post_id in TARGET_POSTS:
            post_folder = INPUT_ROOT / post_id
            if not post_folder.exists():
                print(f"   ⚠️ 跳过不存在的 Post: {post_id}")
                continue

            current_run += 1
            print(f"   [{current_run}/{total_runs}] 处理 {post_id} ...")

            # 运行清洗
            result = cleaner.clean_folder(post_folder, copy_files=True)

            # 记录结果
            if post_id not in results_summary:
                results_summary[post_id] = []

            summary_entry = {
                "run_id": run_id,
                "version": version,
                "params": exp,
                "result": {
                    "selected": result.get("selected_count", 0),
                    "original": result.get("original_count", 0),
                    "cleaned": result.get("cleaned_count", 0),
                    "optimal_k": result.get("optimal_k", 0)
                },
                "output_path": str(run_output_root / f"{post_id}_{suffix}")
            }
            results_summary[post_id].append(summary_entry)

    # 生成报告
    generate_html_report(results_summary)

def image_to_base64(img_path, max_size=512, quality=40):
    """读取图片，缩放并压缩，转换为base64 (WebP)"""
    try:
        with Image.open(img_path) as img:
            # 转换为RGB
            if img.mode in ('RGBA', 'P'):
                img = img.convert('RGB')

            # 缩放
            if max(img.size) > max_size:
                ratio = max_size / max(img.size)
                new_size = (int(img.width * ratio), int(img.height * ratio))
                img = img.resize(new_size, Image.Resampling.LANCZOS)

            # 保存到内存
            buffer = io.BytesIO()
            # method=6 是最强压缩耗时最长，适合静态生成
            img.save(buffer, format="WEBP", quality=quality, method=6)
            img_str = base64.b64encode(buffer.getvalue()).decode('utf-8')
            return f"data:image/webp;base64,{img_str}"
    except Exception as e:
        print(f"Error processing image {img_path}: {e}")
        return ""

def generate_html_report(results):
    html_path = EXPERIMENT_ROOT / "exploration_report_embedded.html"
    print(f"\n📊 正在生成可视化报告 (Base64嵌入): {html_path}")

    # 获取所有 Post ID 用于下拉菜单
    all_post_ids = sorted(results.keys())

    html_content = f"""
<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <title>Adaptive V2 & V3 参数探索报告</title>
    <style>
        body {{ font-family: sans-serif; background: #f5f5f7; padding: 20px; }}
        .controls {{ position: sticky; top: 0; z-index: 100; background: rgba(245,245,247,0.95); padding: 10px 0; border-bottom: 1px solid #ddd; margin-bottom: 20px; }}
        select {{ padding: 8px; font-size: 16px; min-width: 200px; border-radius: 5px; border: 1px solid #ccc; }}

        .post-section {{ background: white; margin-bottom: 30px; padding: 20px; border-radius: 10px; box-shadow: 0 2px 10px rgba(0,0,0,0.05); }}
        .post-title {{ font-size: 20px; margin-bottom: 15px; border-bottom: 2px solid #eee; padding-bottom: 10px; }}
        .comparison-table {{ width: 100%; border-collapse: collapse; table-layout: fixed; }}
        .comparison-table th {{ text-align: left; padding: 10px; background: #f0f0f0; border-bottom: 1px solid #ddd; }}
        .comparison-table td {{ vertical-align: top; border-right: 1px solid #eee; padding: 0; }}
        .run-header {{ padding: 10px; background: #fafafa; border-bottom: 1px solid #eee; font-size: 13px; }}
        .param-tag {{ display: inline-block; background: #e1f0ff; color: #0066cc; padding: 2px 6px; border-radius: 4px; margin-right: 4px; font-size: 11px; }}
        .version-tag {{ display: inline-block; padding: 3px 8px; border-radius: 4px; font-size: 12px; font-weight: bold; margin-bottom: 5px; }}
        .version-v2 {{ background: #e3f2fd; color: #1976d2; }}
        .version-v3 {{ background: #f3e5f5; color: #7b1fa2; }}
        .stat-tag {{ display: inline-block; background: #e8f5e9; color: #2e7d32; padding: 2px 6px; border-radius: 4px; font-size: 11px; font-weight: bold; }}

        .img-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fill, 80px);
            gap: 4px;
            padding: 10px;
            max-height: 600px;
            overflow-y: auto;
            justify-content: start;
        }}
        .img-container {{
            width: 80px;
            height: 106px;
            background: #eee;
            overflow: hidden;
            cursor: pointer;
        }}
        .img-container img {{ width: 100%; height: 100%; object-fit: cover; transition: transform 0.2s; }}
        .img-container img:hover {{ transform: scale(1.05); }}

        .original-strip {{
            display: flex;
            overflow-x: auto;
            padding: 10px;
            background: #eee;
            margin-bottom: 10px;
            border-radius: 5px;
            height: 120px;
            align-items: center;
        }}
        .original-strip::-webkit-scrollbar {{ height: 8px; }}
        .original-strip::-webkit-scrollbar-thumb {{ background: #bbb; border-radius: 4px; }}
        .original-info {{
            min-width: 150px;
            margin-right: 20px;
            font-size: 14px;
            color: #333;
            font-weight: bold;
            padding: 10px;
            background: white;
            border-radius: 5px;
        }}
        .orig-img {{
            height: 100px;
            width: 75px;
            margin-right: 5px;
            object-fit: cover;
            border-radius: 3px;
            flex-shrink: 0;
        }}

        #lightbox {{
            display: none;
            position: fixed;
            z-index: 1000;
            top: 0;
            left: 0;
            width: 100%;
            height: 100%;
            background-color: rgba(0,0,0,0.9);
            flex-direction: column;
        }}
        #lightbox-content {{
            flex: 1;
            display: flex;
            align-items: center;
            justify-content: center;
            position: relative;
            overflow: hidden;
        }}
        #lightbox-img {{
            max-width: 95%;
            max-height: 90%;
            object-fit: contain;
        }}
        .lb-btn {{
            position: absolute;
            top: 50%;
            transform: translateY(-50%);
            background: rgba(255,255,255,0.2);
            color: white;
            border: none;
            font-size: 40px;
            padding: 20px;
            cursor: pointer;
            border-radius: 5px;
            user-select: none;
        }}
        .lb-btn:hover {{ background: rgba(255,255,255,0.4); }}
        .lb-prev {{ left: 20px; }}
        .lb-next {{ right: 20px; }}
        .lb-close {{
            position: absolute;
            top: 20px;
            right: 30px;
            color: white;
            font-size: 40px;
            cursor: pointer;
            z-index: 1001;
            user-select: none;
        }}

        #lightbox-strip {{
            height: 120px;
            background: #111;
            display: flex;
            align-items: center;
            overflow-x: auto;
            white-space: nowrap;
            padding: 0 20px;
            border-top: 1px solid #333;
        }}
        .strip-item {{
            height: 90px;
            width: 67px;
            margin-right: 10px;
            opacity: 0.5;
            cursor: pointer;
            border: 2px solid transparent;
            flex-shrink: 0;
            position: relative;
        }}
        .strip-item img {{
            width: 100%;
            height: 100%;
            object-fit: cover;
        }}
        .strip-item.active {{
            opacity: 1;
            border-color: #007bff;
            box-shadow: 0 0 10px rgba(0,123,255,0.5);
        }}
        #lightbox-strip::-webkit-scrollbar {{ height: 8px; }}
        #lightbox-strip::-webkit-scrollbar-track {{ background: #222; }}
        #lightbox-strip::-webkit-scrollbar-thumb {{ background: #555; border-radius: 4px; }}
    </style>
</head>
<body>
    <div class="controls">
        <label for="post-selector">选择 Post:</label>
        <select id="post-selector" onchange="filterPosts()">
            <option value="all">全部显示</option>
            {''.join([f'<option value="{pid}">{pid}</option>' for pid in all_post_ids])}
        </select>
        <h1>Adaptive V2 & V3 参数探索报告</h1>
    </div>

    <div id="lightbox">
        <span class="lb-close" onclick="closeLightbox()">&times;</span>
        <div id="lightbox-content">
            <button class="lb-btn lb-prev" onclick="changeImage(-1)">&#10094;</button>
            <img id="lightbox-img" src="">
            <button class="lb-btn lb-next" onclick="changeImage(1)">&#10095;</button>
        </div>
        <div id="lightbox-strip"></div>
    </div>

    <script>
        function filterPosts() {{
            const selected = document.getElementById('post-selector').value;
            const sections = document.querySelectorAll('.post-section');

            sections.forEach(section => {{
                if (selected === 'all' || section.id === 'post-' + selected) {{
                    section.style.display = 'block';
                }} else {{
                    section.style.display = 'none';
                }}
            }});
        }}

        let currentImages = [];
        let currentIndex = 0;

        function openLightbox(idx, imageArrayKey) {{
            currentImages = window[imageArrayKey];
            currentIndex = idx;
            document.getElementById('lightbox').style.display = 'flex';
            updateLightbox();
            generateStrip();
        }}

        function closeLightbox() {{
            document.getElementById('lightbox').style.display = 'none';
        }}

        function changeImage(dir) {{
            currentIndex += dir;
            if (currentIndex < 0) currentIndex = currentImages.length - 1;
            if (currentIndex >= currentImages.length) currentIndex = 0;
            updateLightbox();
            updateStripHighlight();
        }}

        function jumpToImage(index) {{
            currentIndex = index;
            updateLightbox();
            updateStripHighlight();
        }}

        function updateLightbox() {{
            const img = document.getElementById('lightbox-img');
            img.src = currentImages[currentIndex];
        }}

        function generateStrip() {{
            const strip = document.getElementById('lightbox-strip');
            strip.innerHTML = '';

            currentImages.forEach((url, idx) => {{
                const div = document.createElement('div');
                div.className = 'strip-item' + (idx === currentIndex ? ' active' : '');
                div.onclick = () => jumpToImage(idx);
                div.id = 'strip-item-' + idx;

                const img = document.createElement('img');
                img.src = url;
                div.appendChild(img);
                strip.appendChild(div);
            }});

            scrollToActive();
        }}

        function updateStripHighlight() {{
            document.querySelectorAll('.strip-item').forEach(el => el.classList.remove('active'));
            const activeEl = document.getElementById('strip-item-' + currentIndex);
            if (activeEl) {{
                activeEl.classList.add('active');
                scrollToActive();
            }}
        }}

        function scrollToActive() {{
             const activeEl = document.getElementById('strip-item-' + currentIndex);
             if (activeEl) {{
                 activeEl.scrollIntoView({{ behavior: 'smooth', block: 'nearest', inline: 'center' }});
             }}
        }}

        document.addEventListener('keydown', function(e) {{
            if (document.getElementById('lightbox').style.display === 'flex') {{
                if (e.key === 'ArrowLeft') changeImage(-1);
                if (e.key === 'ArrowRight') changeImage(1);
                if (e.key === 'Escape') closeLightbox();
            }}
        }});
    </script>
    """

    for post_id, runs in results.items():
        # 获取原始图片信息
        original_folder = INPUT_ROOT / post_id
        orig_images = []
        extensions = ["*.webp", "*.jpg", "*.jpeg", "*.png", "*.bmp"]
        if original_folder.exists():
            for ext in extensions:
                for f in original_folder.glob(ext):
                    orig_images.append(f)
                for f in original_folder.glob(ext.upper()):
                    orig_images.append(f)
            orig_images = sorted(list(set(orig_images)),
                               key=lambda x: int(x.name.split('_')[-1].split('.')[0]) if '_' in x.name and x.name.split('_')[-1].split('.')[0].isdigit() else x.name)

        orig_count = len(orig_images)
        preview_imgs = orig_images

        # 给 section 添加 ID
        html_content += f'<div id="post-{post_id}" class="post-section"><div class="post-title">Post: {post_id}</div>'

        # 生成原始图片的 Base64 数据
        orig_b64_list = []
        print(f"Processing original images for {post_id}...")
        for img_file in preview_imgs:
            b64_str = image_to_base64(img_file)
            orig_b64_list.append(b64_str)

        # 存储到 JS 变量
        orig_js_var = f"orig_{post_id}"
        html_content += f"<script>window['{orig_js_var}'] = {json.dumps(orig_b64_list)};</script>"

        html_content += f"""
        <div class="original-strip">
            <div class="original-info">
                <div>原始图片: {orig_count} 张</div>
                <div style="font-size:12px; color:#666; margin-top:5px;">ID: {post_id}</div>
            </div>
        """

        for idx, b64_src in enumerate(orig_b64_list):
            html_content += f'<img src="{b64_src}" class="orig-img" loading="lazy" onclick="openLightbox({idx}, \'{orig_js_var}\')" style="cursor:pointer" title="Original {idx}">'

        html_content += '</div>'

        html_content += '<div style="overflow-x: auto;"><table class="comparison-table"><thead><tr>'

        # 表头
        for run in runs:
            p = run['params']
            r = run['result']
            version = run.get('version', 'v2')
            version_class = f"version-{version}"
            ratio = (r['selected'] / r['original'] * 100) if r['original'] > 0 else 0
            
            # 构建参数标签 - V2不显示static, V3显示static
            param_tags = f"""
                    <span class="param-tag">D:{p['dedup']}</span>
                    <span class="param-tag">B:{p['burst']}</span>
                    <span class="param-tag">K:{p['max_k']}</span>
            """
            if version == 'v3':
                param_tags += f"""<span class="param-tag">S:{p.get('static', 'N/A')}</span>"""
            param_tags += f"""<span class="param-tag">mK:{p.get('min_k', 20)}</span>"""

            html_content += f"""
            <th>
                <div><span class="version-tag {version_class}">{version.upper()}</span></div>
                <div style="font-weight:bold; margin-bottom:5px;">{p.get('name', 'Run')}</div>
                <div style="margin-bottom:5px;">
                    {param_tags}
                </div>
                <div>
                    <span class="stat-tag">{r['selected']}图 ({ratio:.1f}%)</span>
                    <span style="font-size:11px; color:#666">Clean:{r['cleaned']} | OptK:{r['optimal_k']}</span>
                </div>
            </th>
            """
        html_content += '</tr></thead><tbody><tr>'

        # 图片内容
        for run_idx, run in enumerate(runs):
            output_dir = Path(run['output_path'])
            images = []
            extensions = ["*.webp", "*.jpg", "*.jpeg", "*.png", "*.bmp"]

            if output_dir.exists():
                for ext in extensions:
                    for f in output_dir.glob(ext):
                        images.append(f)
                    for f in output_dir.glob(ext.upper()):
                        images.append(f)

                images = sorted(list(set(images)),
                              key=lambda x: int(x.name.split('_')[-1].split('.')[0]) if '_' in x.name and x.name.split('_')[-1].split('.')[0].isdigit() else x.name)

            html_content += '<td><div class="img-grid">'

            # Base64 转换
            run_b64_list = []
            print(f"Processing result images for {post_id} - {run['params'].get('name')}...")
            for img_file in images:
                b64_str = image_to_base64(img_file)
                run_b64_list.append(b64_str)

            run_js_var = f"run_{post_id}_{run_idx}"
            html_content += f"<script>window['{run_js_var}'] = {json.dumps(run_b64_list)};</script>"

            for idx, b64_src in enumerate(run_b64_list):
                img_name = images[idx].name
                html_content += f'''
                <div class="img-container" onclick="openLightbox({idx}, '{run_js_var}')">
                    <img src="{b64_src}" loading="lazy" title="{img_name}">
                </div>
                '''

            html_content += '</div></td>'

        html_content += '</tr></tbody></table></div></div>'

    html_content += "</body></html>"

    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html_content)

    print(f"✅ 报告生成完毕: {html_path}")

if __name__ == "__main__":
    run_experiments()
