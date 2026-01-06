"""
Step 1: 特征提取与评分生成
GPU 密集型任务

功能:
- 使用 CLIP 模型提取图片的 768 维特征向量
- 使用可插拔的美学评分模型计算评分（支持禁用）
- 支持增量更新（跳过已处理的图片）
- 保存为 vectors.npz 和 scores.json

CLIP 向量是通用的，可被多种下游任务复用：
- 聚类去重
- 美学评分（如果使用 embedding-based 模型）
- 相似度搜索
"""
import sys
from pathlib import Path

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import numpy as np
from PIL import Image
from tqdm import tqdm
from transformers import CLIPProcessor, CLIPModel
from concurrent.futures import ThreadPoolExecutor, as_completed
from queue import Queue
from threading import Thread

from config import (
    CLIP_MODEL_NAME, DEVICE, BATCH_SIZE, VERBOSE,
    AESTHETIC_SCORER_TYPE, AESTHETIC_MODEL_PATH, 
    PREFETCH_WORKERS, PREFETCH_QUEUE_SIZE
)
from src.aesthetic_model import create_scorer, BaseAestheticScorer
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
    
    def __init__(
        self, 
        device: str = DEVICE, 
        batch_size: int = BATCH_SIZE,
        scorer_type: str = AESTHETIC_SCORER_TYPE,
        scorer_path: str = AESTHETIC_MODEL_PATH
    ):
        """
        初始化特征生成器
        
        Args:
            device: 运行设备
            batch_size: 批处理大小
            scorer_type: 美学评分器类型 (laion/shadow/disabled/custom)
            scorer_path: 自定义评分器模型路径
        """
        self.device = device
        self.batch_size = batch_size
        
        print("=" * 60)
        print(f"初始化特征生成器")
        print(f"  设备: {device}")
        print(f"  批大小: {batch_size}")
        print("=" * 60)
        
        # 加载 CLIP 模型
        print("\n📦 加载 CLIP 模型...")
        self.clip_model = CLIPModel.from_pretrained(CLIP_MODEL_NAME).to(device)
        self.processor = CLIPProcessor.from_pretrained(CLIP_MODEL_NAME)
        self.clip_model.eval()
        print(f"   ✅ CLIP 模型已加载: {CLIP_MODEL_NAME}")
        
        # 加载美学模型（可插拔接口）
        print("\n📦 加载 Aesthetic 模型...")
        self.aes_scorer: BaseAestheticScorer = create_scorer(
            scorer_type=scorer_type,
            device=device,
            model_path=scorer_path
        )
        print(f"   ✅ 美学评分器已加载: {self.aes_scorer.name}")
        
        print("\n" + "=" * 60)
        print("✅ 初始化完成，准备处理图片")
        print("=" * 60 + "\n")
    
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
        ).to(self.device)
        
        with torch.no_grad():
            features = self.clip_model.get_image_features(**inputs)
            # 归一化（重要！美学模型需要归一化的输入）
            features = features / features.norm(p=2, dim=-1, keepdim=True)
            
        return features
    
    def compute_scores(self, features: torch.Tensor, images: list = None) -> torch.Tensor:
        """
        批量计算美学评分
        
        Args:
            features: 归一化后的 CLIP 特征
            images: 原始 PIL Image 列表（用于不支持 embedding 的模型）
            
        Returns:
            评分向量 (batch_size,)
        """
        if self.aes_scorer.uses_clip_embeddings:
            return self.aes_scorer.score_from_embeddings(features)
        else:
            # 某些模型（如 Shadow）需要原始图片
            if images is None:
                raise ValueError("此美学模型需要原始图片输入")
            return self.aes_scorer.score_from_images(images)
    
    def process_folder(self, folder: Path, force: bool = False) -> dict:
        """
        处理单个 Post 文件夹
        
        Args:
            folder: Post 文件夹路径
            force: 是否强制重新处理所有图片
            
        Returns:
            处理统计信息
        """
        print(f"\n📂 处理: {folder.name}")
        
        # 获取图片列表（按序号排序）
        image_files = get_image_files(folder)
        if not image_files:
            print("   ⚠️ 未找到图片文件")
            return {"status": "skip", "reason": "no_images"}
        
        print(f"   📸 找到 {len(image_files)} 张图片")
        
        # 加载已有数据（增量更新）
        if force:
            existing_vectors = {}
            existing_scores = {}
        else:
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
            return {"status": "skip", "reason": "all_processed", "total": len(image_files)}
        
        print(f"   🔄 需处理 {len(to_process)} 张图片")
        
        # 准备结果容器
        new_vectors = dict(existing_vectors)
        new_scores = dict(existing_scores)
        
        # 批量处理（使用异步预加载）
        processed = 0
        failed = 0
        
        # 创建进度条
        pbar = tqdm(
            total=len(to_process), 
            desc="   提取特征", 
            unit="张",
            disable=not VERBOSE
        )
        
        # 使用异步预加载器
        prefetch_queue = Queue(maxsize=PREFETCH_QUEUE_SIZE)
        
        def load_single_image(path):
            """加载单张图片（并行执行）"""
            img = safe_load_image(path)
            if img is not None:
                return (path.name, img)
            return None
        
        def prefetch_worker(path_batches):
            """预加载工作线程 - 使用线程池并行加载每个 batch 内的图片"""
            with ThreadPoolExecutor(max_workers=PREFETCH_WORKERS) as executor:
                for batch_paths in path_batches:
                    # 并行加载 batch 内的所有图片
                    futures = [executor.submit(load_single_image, p) for p in batch_paths]
                    
                    images = []
                    names = []
                    failed_count = 0
                    
                    for future in futures:
                        result = future.result()
                        if result is not None:
                            names.append(result[0])
                            images.append(result[1])
                        else:
                            failed_count += 1
                    
                    prefetch_queue.put((images, names, failed_count))
            prefetch_queue.put(None)  # 结束信号
        
        # 将图片路径分批
        path_batches = [
            to_process[i:i + self.batch_size] 
            for i in range(0, len(to_process), self.batch_size)
        ]
        
        # 启动预加载线程
        prefetch_thread = Thread(target=prefetch_worker, args=(path_batches,))
        prefetch_thread.start()
        
        # 消费预加载的 batch
        while True:
            batch_data = prefetch_queue.get()
            if batch_data is None:
                break
            
            batch_images, batch_names, batch_failed = batch_data
            failed += batch_failed
            
            if batch_images:
                success = self._process_batch(
                    batch_images, batch_names, 
                    new_vectors, new_scores
                )
                processed += success
            
            pbar.update(len(batch_names) + batch_failed)
        
        prefetch_thread.join()
        pbar.close()
        
        # 保存结果（评分文件带模型来源标识）
        save_vectors(folder, new_vectors)
        save_scores(folder, new_scores, model_name=self.aes_scorer.name)
        
        print(f"   ✅ 完成: 新处理 {processed} 张, 失败 {failed} 张, 总计 {len(new_vectors)} 张")
        print(f"   📊 评分模型: {self.aes_scorer.name}")
        
        return {
            "status": "success",
            "processed": processed,
            "failed": failed,
            "total_vectors": len(new_vectors),
            "total_scores": len(new_scores)
        }
    
    def _process_batch(
        self, 
        images: list, 
        names: list, 
        vectors_dict: dict, 
        scores_dict: dict
    ) -> int:
        """
        处理单个批次
        
        Returns:
            成功处理的数量
        """
        try:
            # 提取 CLIP 特征
            features = self.extract_features(images)
            
            # 计算美学评分（传递 images 以支持不同类型的评分器）
            scores = self.compute_scores(features, images)
            
            # 存储结果（使用 float16 节省空间）
            features_np = features.cpu().numpy().astype(np.float16)
            scores_np = scores.cpu().numpy() if torch.is_tensor(scores) else scores.numpy()
            
            for i, name in enumerate(names):
                vectors_dict[name] = features_np[i]
                scores_dict[name] = float(scores_np[i])
            
            return len(names)
                
        except Exception as e:
            print(f"\n   ❌ 批处理错误: {e}")
            return 0


def process_single_folder(folder_path: str, force: bool = False) -> None:
    """
    处理单个文件夹的入口函数
    
    Args:
        folder_path: Post 文件夹路径
        force: 是否强制重新处理
    """
    folder = Path(folder_path)
    if not folder.exists():
        print(f"❌ 文件夹不存在: {folder}")
        return
    
    if not folder.is_dir():
        print(f"❌ 不是文件夹: {folder}")
        return
    
    generator = FeatureGenerator()
    result = generator.process_folder(folder, force=force)
    
    print(f"\n处理结果: {result}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description="提取图片特征和美学评分",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python -m src.step1_generator "E:\\data\\post_001"
  python -m src.step1_generator "E:\\data\\post_001" --force
        """
    )
    parser.add_argument("folder", help="Post 文件夹路径")
    parser.add_argument("--force", "-f", action="store_true",
                        help="强制重新处理所有图片")
    
    args = parser.parse_args()
    
    process_single_folder(args.folder, force=args.force)
