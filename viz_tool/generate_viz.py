import os
import base64
import json
import re
from pathlib import Path
from PIL import Image
import io
from tqdm import tqdm

# ==================== 配置 ====================
PROJECT_ROOT = Path(__file__).parent.parent
INPUT_ROOT = Path(r"D:\workspace\clip\test_data\3")
OUTPUT_ROOT = Path(r"D:\workspace\clip\output\3_selected")
HTML_OUTPUT_PATH = Path(__file__).parent / "visualization_3.html"

POST_IDS = [
    "3506546", "3509729", "3509809", "3510270", "3510359",
    "3510443", "3510580", "3510659", "3510792", "3510795"
]

STRATEGIES = {
    "Original": "",
    "Hierarchical": "",
    "K-Means": "_kmeans",
    "Shot-Aware": "_shot",
    "Spotlight": "_spotlight",
    "Two-Stage": "_twostage",
    "Adaptive": "_adaptive",
    "Adaptive V2": "_adaptive_v2"
}

# 图像处理配置 - 进一步微调以确保文件小于 100MB
MAX_SIDE = 480  
WEBP_QUALITY = 45 
IMAGE_EXTENSIONS = {".webp", ".jpg", ".jpeg", ".png", ".bmp"}

def natural_sort_key(s):
    return [int(text) if text.isdigit() else text.lower() for text in re.split('([0-9]+)', str(s))]

def image_to_base64(img_path, max_side=MAX_SIDE, quality=WEBP_QUALITY):
    try:
        with Image.open(img_path) as img:
            if img.mode in ("RGBA", "P"):
                img = img.convert("RGB")
            w, h = img.size
            if max(w, h) > max_side:
                scale = max_side / max(w, h)
                img = img.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
            buffer = io.BytesIO()
            img.save(buffer, format="WEBP", quality=quality)
            return base64.b64encode(buffer.getvalue()).decode("utf-8")
    except Exception:
        return None

def get_images_in_dir(directory):
    if not directory.exists(): return []
    files = [f for f in directory.iterdir() if f.suffix.lower() in IMAGE_EXTENSIONS and not f.name.startswith('.')]
    return sorted(files, key=lambda f: natural_sort_key(f.name))

def main():
    all_data = {}
    print(f"开始处理图像 (目标: {len(POST_IDS)} posts)...")
    for post_id in tqdm(POST_IDS, desc="Processing Posts"):
        post_data = {}
        for strategy_name, suffix in STRATEGIES.items():
            dir_path = INPUT_ROOT / post_id if strategy_name == "Original" else OUTPUT_ROOT / f"{post_id}{suffix}"
            img_files = get_images_in_dir(dir_path)
            encoded_images = [b64 for img_path in img_files if (b64 := image_to_base64(img_path))]
            post_data[strategy_name] = encoded_images
        all_data[post_id] = post_data

    print("正在生成 HTML 模板...")
    html_template = """
<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>CLIP 精简算法可视化对比</title>
    <style>
        :root { --bg-color: #f0f2f5; --card-bg: #ffffff; --primary-color: #007aff; --text-main: #1d1d1f; --text-sec: #86868b; --border-radius: 12px; }
        body { font-family: -apple-system, "SF Pro SC", "SF Pro Text", sans-serif; background-color: var(--bg-color); margin: 0; color: var(--text-main); display: flex; flex-direction: column; height: 100vh; overflow: hidden; }
        .top-bar { background: rgba(255, 255, 255, 0.8); backdrop-filter: blur(20px); padding: 12px 24px; display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid #d2d2d7; z-index: 100; }
        .logo { font-weight: 700; font-size: 20px; }
        select { padding: 8px 16px; border-radius: 8px; border: 1px solid #d2d2d7; background: white; cursor: pointer; }
        .main-content { flex: 1; overflow-y: auto; padding: 20px; scroll-behavior: smooth; }
        .section { background: var(--card-bg); border-radius: var(--border-radius); padding: 20px; margin-bottom: 20px; box-shadow: 0 4px 20px rgba(0,0,0,0.05); }
        .section-header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 16px; position: sticky; top: -20px; background: white; padding: 10px 0; z-index: 10; border-bottom: 2px solid var(--bg-color); }
        .section-title { font-size: 18px; font-weight: 600; }
        .badge { background: var(--bg-color); color: var(--text-sec); padding: 4px 10px; border-radius: 20px; font-size: 12px; }
        .image-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(90px, 1fr)); gap: 6px; }
        .img-container { aspect-ratio: 3/4; background: #eee; border-radius: 4px; overflow: hidden; cursor: zoom-in; transition: transform 0.1s; }
        .img-container:hover { transform: scale(1.05); z-index: 5; }
        .img-container img { width: 100%; height: 100%; object-fit: cover; display: block; }
        .strategy-results { max-height: 65vh; overflow-y: auto; border: 1px solid #eee; border-radius: 8px; padding: 12px; background: #fafafa; }
        #overlay { position: fixed; top: 0; left: 0; width: 100%; height: 100%; background: rgba(0,0,0,0.95); display: none; justify-content: center; align-items: center; z-index: 1000; }
        #overlay img { max-width: 95%; max-height: 95%; object-fit: contain; user-select: none; }
        .nav-btn { position: absolute; top: 50%; transform: translateY(-50%); background: rgba(255,255,255,0.1); color: white; border: none; padding: 30px 20px; cursor: pointer; font-size: 30px; border-radius: 8px; transition: 0.3s; }
        .nav-btn:hover { background: rgba(255,255,255,0.2); }
        .prev-btn { left: 20px; } .next-btn { right: 20px; }
        .close-btn { position: absolute; top: 20px; right: 20px; color: white; font-size: 40px; cursor: pointer; padding: 10px; z-index: 1001; }
    </style>
</head>
<body>
    <div class="top-bar">
        <div class="logo">精简算法可视化对比</div>
        <select id="post-select" onchange="renderPost()"></select>
    </div>
    <div class="main-content" id="main-scroll">
        <div class="section">
            <div class="section-header"><div class="section-title">原始输入 (Original)</div><div id="orig-count" class="badge">0</div></div>
            <div id="original-grid" class="image-grid"></div>
        </div>
        <div class="section">
            <div class="section-header"><div class="section-title">精简策略对比</div><div class="badge">5 Strategies</div></div>
            <div id="strategies-list" class="strategy-results"></div>
        </div>
    </div>
    <div id="overlay">
        <span class="close-btn" onclick="closeOverlay()">&times;</span>
        <button class="nav-btn prev-btn" onclick="prevImg(event)">&#10094;</button>
        <img id="overlay-img" src="" onclick="event.stopPropagation()">
        <button class="nav-btn next-btn" onclick="nextImg(event)">&#10095;</button>
    </div>
    <script>
        const data = %DATA_JSON%;
        const postSelect = document.getElementById('post-select');
        const originalGrid = document.getElementById('original-grid');
        const origCount = document.getElementById('orig-count');
        const strategiesList = document.getElementById('strategies-list');
        const overlay = document.getElementById('overlay');
        const overlayImg = document.getElementById('overlay-img');
        let currentImageList = [], currentIndex = 0;

        Object.keys(data).forEach(id => {
            const opt = document.createElement('option'); opt.value = id; opt.textContent = id; postSelect.appendChild(opt);
        });

        function openZoom(list, index) { currentImageList = list; currentIndex = index; updateOverlayImage(); overlay.style.display = 'flex'; }
        function closeOverlay() { overlay.style.display = 'none'; }
        function updateOverlayImage() { overlayImg.src = 'data:image/webp;base64,' + currentImageList[currentIndex]; }
        function prevImg(e) { e.stopPropagation(); if (currentIndex > 0) { currentIndex--; updateOverlayImage(); } }
        function nextImg(e) { e.stopPropagation(); if (currentIndex < currentImageList.length - 1) { currentIndex++; updateOverlayImage(); } }
        overlay.onclick = closeOverlay;
        document.addEventListener('keydown', (e) => {
            if (overlay.style.display === 'flex') {
                if (e.key === 'ArrowLeft') prevImg(e);
                if (e.key === 'ArrowRight') nextImg(e);
                if (e.key === 'Escape') closeOverlay();
            }
        });

        function createImg(b64, list, index) {
            const div = document.createElement('div'); div.className = 'img-container';
            div.onclick = () => openZoom(list, index);
            const img = document.createElement('img'); img.loading = 'lazy'; img.src = 'data:image/webp;base64,' + b64;
            div.appendChild(img); return div;
        }

        function renderPost() {
            const id = postSelect.value, post = data[id];
            originalGrid.innerHTML = '';
            const origs = post['Original'] || [];
            origCount.textContent = origs.length + ' images';
            origs.forEach((b64, idx) => originalGrid.appendChild(createImg(b64, origs, idx)));
            strategiesList.innerHTML = '';
            ['Hierarchical', 'K-Means', 'Shot-Aware', 'Spotlight', 'Two-Stage', 'Adaptive', 'Adaptive V2'].forEach(s => {
                const imgs = post[s] || [];
                const sDiv = document.createElement('div'); sDiv.style.marginBottom = '30px';
                sDiv.innerHTML = `<div class="section-header" style="position:static;"><div class="section-title" style="font-size:15px;">${s}</div><div class="badge">${imgs.length}</div></div>`;
                const grid = document.createElement('div'); grid.className = 'image-grid';
                imgs.forEach((b64, idx) => grid.appendChild(createImg(b64, imgs, idx)));
                sDiv.appendChild(grid); strategiesList.appendChild(sDiv);
            });
            document.getElementById('main-scroll').scrollTop = 0;
            strategiesList.scrollTop = 0;
        }
        renderPost();
    </script>
</body>
</html>
    """
    final_html = html_template.replace("%DATA_JSON%", json.dumps(all_data))
    with open(HTML_OUTPUT_PATH, "w", encoding="utf-8") as f: f.write(final_html)
    print(f"✅ 可视化文件已生成: {HTML_OUTPUT_PATH} ({os.path.getsize(HTML_OUTPUT_PATH)/1024/1024:.2f} MB)")

if __name__ == "__main__": main()
